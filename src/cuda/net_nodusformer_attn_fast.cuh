#pragma once

#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <mutex>
#include <vector>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace ferminet::cuda::nf_attn_fast {

namespace detail_attn {

constexpr unsigned int kFullMask = 0xffffffffu;
constexpr int kAttnWarpsPerCta = 4;
constexpr int kAttnThreads = kAttnWarpsPerCta * 32;  // 128
constexpr int kCoopJTile = 16;
constexpr int kMaxFastQk = 8;
constexpr int kMaxFastV = 16;

template <typename T>
__device__ __forceinline__ T af_fma(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>) return fmaf(a, b, c);
  else return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T af_exp(T x) {
  if constexpr (std::is_same_v<T, float>) return expf(x);
  else return exp(x);
}

template <typename T>
__device__ __forceinline__ T af_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>) return rsqrtf(x);
  else return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T af_neg_inf() {
  return static_cast<T>(-INFINITY);
}

template <typename T>
__device__ __forceinline__ T af_ldg(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <typename T>
__device__ __forceinline__ T warp_sum_af(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T warp_max_af(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const T other = __shfl_xor_sync(kFullMask, val, offset);
    if (other > val) val = other;
  }
  return val;
}

template <int KernelTag, typename T, typename KernelFn>
inline void configure_attn_kernel_smem(int device_id,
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

}  // namespace detail_attn

// Bijective upper-triangular index for `0 <= a < b < ne`:
__device__ __forceinline__ std::size_t upair_index_fast_dev(std::size_t a,
                                                            std::size_t b,
                                                            std::size_t ne) {
  return ((a * (2 * ne - 1 - a)) >> 1) + (b - a - 1);
}

// Fast integer-verified FP32 inverse mapping `0 <= p < ne*(ne-1)/2` -> `(i, j)` (`0 <= i < j < ne`).
// Uses zero FP64 `sqrt(double)` instructions and is 100% exact for all `2 <= ne <= 65536`.
__device__ __forceinline__ void unpack_upair_fast_dev(std::size_t p,
                                                      std::size_t ne,
                                                      std::size_t& i_out,
                                                      std::size_t& j_out) {
  const std::size_t n_up = (ne * (ne - 1)) >> 1;
  const std::size_t q = n_up - 1 - p;
  const float s = sqrtf(static_cast<float>((q << 3) + 1));
  std::size_t k = static_cast<std::size_t>(fmaxf((s - 1.0f) * 0.5f, 0.0f));
  while (((k + 1) * (k + 2)) >> 1 <= q) ++k;
  while ((k * (k + 1)) >> 1 > q) --k;
  const std::size_t i = ne - 2 - k;
  const std::size_t row_start = (i * (2 * ne - 1 - i)) >> 1;
  i_out = i;
  j_out = p - row_start + i + 1;
}

namespace detail_attn {

__device__ __forceinline__ int swap_bias_plane_dev(int pl) {
  if (pl >= 1 && pl <= 3) return pl + 3;
  if (pl >= 4 && pl <= 6) return pl - 3;
  return pl;
}

// Unpack upper-triangular tile index `0 <= ut < n_tiles*(n_tiles+1)/2` -> `(ti, tj)` with `0 <= ti <= tj < n_tiles`:
__device__ __forceinline__ void unpack_ut_tile_dev(std::size_t ut,
                                                   std::size_t n_tiles,
                                                   std::size_t& ti_out,
                                                   std::size_t& tj_out) {
  const std::size_t tot = (n_tiles * (n_tiles + 1)) >> 1;
  const std::size_t q = tot - 1 - ut;
  const float s = sqrtf(static_cast<float>((q << 3) + 1));
  std::size_t k = static_cast<std::size_t>(fmaxf((s - 1.0f) * 0.5f, 0.0f));
  while (((k + 1) * (k + 2)) >> 1 <= q) ++k;
  while ((k * (k + 1)) >> 1 > q) --k;
  const std::size_t ti = n_tiles - 1 - k;
  const std::size_t row_start = (ti * (2 * n_tiles + 1 - ti)) >> 1;
  ti_out = ti;
  tj_out = ut - row_start + ti;
}

// Coalesced 16x16 SMEM-transposing symmetrization of unordered 8-plane `b_8p_u_all` (`[B_c, 8, n_upairs, h_tot]`)
// into head-major `[B_c, h_tot, 8, ne, ne]`, swapping `d_i` (`1..3`) <-> `d_j` (`4..6`) for `row > col`!
template <typename T>
__global__ __launch_bounds__(256, 4) void symmetrize_bias_8p_head_major_kernel(
    std::size_t bh_offset,
    std::size_t bh_count,
    std::size_t ne,
    std::size_t n_tiles,
    std::size_t h_tot,
    ConstDeviceJetView<T> b_8p_u_all,
    T* __restrict__ b_hm_out) {
  const std::size_t bh_loc = static_cast<std::size_t>(blockIdx.y);
  if (bh_loc >= bh_count) return;
  const std::size_t bh = bh_offset + bh_loc;
  const std::size_t b = bh / h_tot;
  const std::size_t h_col = bh % h_tot;

  std::size_t ti = 0, tj = 0;
  unpack_ut_tile_dev(static_cast<std::size_t>(blockIdx.x), n_tiles, ti, tj);

  const int tx = static_cast<int>(threadIdx.x);  // 0..15 (col within tile)
  const int ty = static_cast<int>(threadIdx.y);  // 0..15 (row within tile)
  const std::size_t i = ti * 16 + static_cast<std::size_t>(ty);
  const std::size_t j = tj * 16 + static_cast<std::size_t>(tx);

  __shared__ T sh[8][16][17];

  if (i < ne && j < ne) {
    if (i == j) {
#pragma unroll
      for (int pl = 0; pl < 8; ++pl) sh[pl][ty][tx] = T(0);
    } else if (i < j) {
      const std::size_t col = upair_index_fast_dev(i, j, ne) * h_tot + h_col;
      sh[0][ty][tx] = b_8p_u_all.val_ptr(b)[col];
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        sh[1 + c][ty][tx] = b_8p_u_all.grad_ptr(b, static_cast<std::size_t>(c))[col];
        sh[4 + c][ty][tx] = b_8p_u_all.grad_ptr(b, static_cast<std::size_t>(3 + c))[col];
      }
      sh[7][ty][tx] = b_8p_u_all.lap_ptr(b)[col];
    }
  }
  __syncthreads();

  const std::size_t nn = ne * ne;
  T* dst_bh = b_hm_out + bh * (8 * nn);

  // 1. Coalesced write of `(ti, tj)` (`tx` varies along column `j`!):
  if (i < ne && j < ne) {
    const std::size_t ij = i * ne + j;
    if (ti < tj || ty <= tx) {
#pragma unroll
      for (int pl = 0; pl < 8; ++pl) {
        dst_bh[static_cast<std::size_t>(pl) * nn + ij] = sh[pl][ty][tx];
      }
    } else {
      // Lower triangle of diagonal tile `ti == tj` (`i > j`, i.e. `ty > tx`):
#pragma unroll
      for (int pl = 0; pl < 8; ++pl) {
        dst_bh[static_cast<std::size_t>(pl) * nn + ij] = sh[swap_bias_plane_dev(pl)][tx][ty];
      }
    }
  }

  // 2. Coalesced write of transposed off-diagonal tile `(tj, ti)` (`tx` varies along column `col_t`!):
  if (ti < tj) {
    const std::size_t row_t = tj * 16 + static_cast<std::size_t>(ty);
    const std::size_t col_t = ti * 16 + static_cast<std::size_t>(tx);
    if (row_t < ne && col_t < ne) {
      const std::size_t ji = row_t * ne + col_t;
#pragma unroll
      for (int pl = 0; pl < 8; ++pl) {
        dst_bh[static_cast<std::size_t>(pl) * nn + ji] = sh[swap_bias_plane_dev(pl)][tx][ty];
      }
    }
  }
}

template <typename T>
__device__ __forceinline__ void af_rbf_shell_params(int m, T& mu, T& inv_sig2) {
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

// Fused 3-sum Pair RBF + `pair_w_cat` projection + 16x16 SMEM-transposing symmetrization directly
// into head-major `b_hm_out` (`[B_c, h_tot, 8, ne, ne]`), eliminating `pair_rbf_8p_u`, `b_8p_u_all`,
// and the `pair_w` GEMM completely!
template <typename T, bool HasMetric>
__global__ __launch_bounds__(256, 2) void build_fused_bias_8p_head_major_kernel(
    std::size_t b0,
    std::size_t b_sub,
    std::size_t ne,
    std::size_t n_tiles,
    std::size_t h_tot,
    const T* __restrict__ d_R_c,
    const T* __restrict__ d_spins,
    const T* __restrict__ d_metric_c,
    const T* __restrict__ pair_w_cat,
    T* __restrict__ b_hm_out) {
  const std::size_t b_loc = static_cast<std::size_t>(blockIdx.y);
  if (b_loc >= b_sub) return;
  const std::size_t b = b0 + b_loc;

  std::size_t ti = 0, tj = 0;
  unpack_ut_tile_dev(static_cast<std::size_t>(blockIdx.x), n_tiles, ti, tj);

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = (ty << 4) | tx;
  const std::size_t i = ti * 16 + static_cast<std::size_t>(ty);
  const std::size_t j = tj * 16 + static_cast<std::size_t>(tx);
  const bool valid_ij = (i < ne && j < ne);
  const bool upper_strict = valid_ij && (i < j);

  constexpr int kHChunk = std::is_same_v<T, float> ? 12 : 6;
  __shared__ T sh[8][16][17];
  __shared__ T sh_w[32][kHChunk];

  T u = T(0);
  T du_i[3] = {T(0), T(0), T(0)};
  T du_j[3] = {T(0), T(0), T(0)};
  T du_lap = T(0);
  T du_sq = T(0);
  int spin_off = 0;

  if (upper_strict) {
    const T* ri = d_R_c + (b * ne + i) * 3;
    const T* rj = d_R_c + (b * ne + j) * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    u = vx * vx + vy * vy + vz * vz;
    spin_off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : 16;

    if constexpr (!HasMetric) {
      du_i[0] = T(-2) * vx;
      du_i[1] = T(-2) * vy;
      du_i[2] = T(-2) * vz;
      du_j[0] = T(2) * vx;
      du_j[1] = T(2) * vy;
      du_j[2] = T(2) * vz;
      du_lap = T(12);
      du_sq = T(8) * u;
    } else {
      const T* Li = d_metric_c + (b * ne + i) * 9;
      const T* Lj = d_metric_c + (b * ne + j) * 9;
      const T v[3] = {vx, vy, vz};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T gi = T(0), gj = T(0);
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          const T jia = -Li[a * 3 + c];
          const T jja = Lj[a * 3 + c];
          gi = af_fma(v[a], jia, gi);
          gj = af_fma(v[a], jja, gj);
          du_lap += T(2) * (jia * jia + jja * jja);
        }
        du_i[c] = T(2) * gi;
        du_j[c] = T(2) * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }
    }
  }

  const std::size_t nn = ne * ne;
  const std::size_t row_t = tj * 16 + static_cast<std::size_t>(ty);
  const std::size_t col_t = ti * 16 + static_cast<std::size_t>(tx);
  const bool valid_t = (ti < tj) && (row_t < ne && col_t < ne);

  for (std::size_t h0 = 0; h0 < h_tot; h0 += static_cast<std::size_t>(kHChunk)) {
    const int h_cnt = static_cast<int>(
        ((h_tot - h0) < static_cast<std::size_t>(kHChunk)) ? (h_tot - h0)
                                                           : static_cast<std::size_t>(kHChunk));
    for (int idx = tid; idx < 32 * h_cnt; idx += 256) {
      const int k_row = idx / h_cnt;
      const int hh = idx % h_cnt;
      sh_w[k_row][hh] = pair_w_cat[static_cast<std::size_t>(k_row) * h_tot + (h0 + hh)];
    }
    __syncthreads();

    T B0[kHChunk]{};
    T B1[kHChunk]{};
    T B2[kHChunk]{};

    if (upper_strict) {
      // k = 0: val = 1, d1 = 0, d2 = 0
#pragma unroll
      for (int hh = 0; hh < kHChunk; ++hh) {
        if (hh < h_cnt) B0[hh] = sh_w[spin_off][hh];
      }

      // k = 1..12: 12 smooth Gaussian shells sharing a single `rsqrt(u + 0.09)`!
      constexpr T kC2 = static_cast<T>(0.3 * 0.3);
      const T u_c2 = u + kC2;
      const T inv_s = af_rsqrt(u_c2);
      const T s = u_c2 * inv_s;
      const T s_prime = static_cast<T>(0.5) * inv_s;
      const T s_prime2 = s_prime * s_prime;
      const T s_dprime = static_cast<T>(-0.25) * (inv_s * inv_s * inv_s);

#pragma unroll 1
      for (int m = 0; m < 12; ++m) {
        T mu = T(0), inv_sig2 = T(0);
        af_rbf_shell_params<T>(m, mu, inv_sig2);
        const T ds = s - mu;
        const T g = af_exp(static_cast<T>(-0.5) * inv_sig2 * ds * ds);
        const T f_s = -inv_sig2 * ds * g;
        const T d1 = f_s * s_prime;
        const T f_ss = inv_sig2 * (inv_sig2 * ds * ds - T(1)) * g;
        const T d2 = f_ss * s_prime2 + f_s * s_dprime;
        const int wrow = spin_off + 1 + m;
#pragma unroll
        for (int hh = 0; hh < kHChunk; ++hh) {
          if (hh < h_cnt) {
            const T w = sh_w[wrow][hh];
            B0[hh] = af_fma(g, w, B0[hh]);
            B1[hh] = af_fma(d1, w, B1[hh]);
            B2[hh] = af_fma(d2, w, B2[hh]);
          }
        }
      }

      // k = 13, 14, 15: 3 inverse-power features
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        const T a = (m == 0) ? T(0.30) : ((m == 1) ? T(0.50) : T(1.00));
        const T q = u + a * a;
        T val = T(0), d1 = T(0), d2 = T(0);
        if (m == 1) {
          const T wq = T(1) / q;
          val = wq;
          d1 = -wq * wq;
          d2 = T(2) * wq * wq * wq;
        } else {
          const T ip = af_rsqrt(q);
          const T wq = ip * ip;
          val = ip;
          d1 = static_cast<T>(-0.5) * ip * wq;
          d2 = static_cast<T>(0.75) * ip * (wq * wq);
        }
        const int wrow = spin_off + 13 + m;
#pragma unroll
        for (int hh = 0; hh < kHChunk; ++hh) {
          if (hh < h_cnt) {
            const T w = sh_w[wrow][hh];
            B0[hh] = af_fma(val, w, B0[hh]);
            B1[hh] = af_fma(d1, w, B1[hh]);
            B2[hh] = af_fma(d2, w, B2[hh]);
          }
        }
      }
    }

    for (int hh = 0; hh < h_cnt; ++hh) {
      if (valid_ij) {
        if (i == j) {
#pragma unroll
          for (int pl = 0; pl < 8; ++pl) sh[pl][ty][tx] = T(0);
        } else if (i < j) {
          const T b0v = B0[hh];
          const T b1v = B1[hh];
          const T b2v = B2[hh];
          sh[0][ty][tx] = b0v;
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            sh[1 + c][ty][tx] = du_i[c] * b1v;
            sh[4 + c][ty][tx] = du_j[c] * b1v;
          }
          sh[7][ty][tx] = af_fma(b1v, du_lap, b2v * du_sq);
        }
      }
      __syncthreads();

      const std::size_t bh = b * h_tot + (h0 + static_cast<std::size_t>(hh));
      T* dst_bh = b_hm_out + bh * (8 * nn);

      if (valid_ij) {
        const std::size_t ij = i * ne + j;
        if (ti < tj || ty <= tx) {
#pragma unroll
          for (int pl = 0; pl < 8; ++pl) {
            dst_bh[static_cast<std::size_t>(pl) * nn + ij] = sh[pl][ty][tx];
          }
        } else {
#pragma unroll
          for (int pl = 0; pl < 8; ++pl) {
            dst_bh[static_cast<std::size_t>(pl) * nn + ij] = sh[swap_bias_plane_dev(pl)][tx][ty];
          }
        }
      }

      if (valid_t) {
        const std::size_t ji = row_t * ne + col_t;
#pragma unroll
        for (int pl = 0; pl < 8; ++pl) {
          dst_bh[static_cast<std::size_t>(pl) * nn + ji] = sh[swap_bias_plane_dev(pl)][tx][ty];
        }
      }
      __syncthreads();
    }
  }
}

// =============================================================================
// Layer-0 Sparse-QK Attention Jet (`2*ne + 48` per-warp SMEM, <=128 regs, 4+ CTAs/SM)
// =============================================================================

template <typename T, bool ExactQk8V16 = false>
__global__ __launch_bounds__(kAttnThreads, std::is_same_v<T, float> ? 4 : 2)
void sparse_qk_bias_attention_jet_fast_coop_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne_sz,
    std::size_t H_sz,
    std::size_t runtime_qk_dim,
    std::size_t runtime_v_dim,
    ConstDeviceJetView<T> q_5p,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    std::size_t warp_stride,
    T* __restrict__ saved_probs = nullptr) {
  const int qk_dim = ExactQk8V16 ? 8 : static_cast<int>(runtime_qk_dim);
  const int v_dim = ExactQk8V16 ? 16 : static_cast<int>(runtime_v_dim);
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 4;     // 0 or 1
  const int sub_lane = lane & 15;   // 0..15

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz) return;
  const std::size_t b = b_offset + (bh_sub / H_sz);
  const int h = static_cast<int>(bh_sub % H_sz);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int d_qk = H * qk_dim;
  const int d_v = H * v_dim;
  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * static_cast<std::size_t>(d_qk);
  const std::size_t v_flat = ne_sz * static_cast<std::size_t>(d_v);

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  // Per-warp SMEM (`2*ne + 48` scalars): `s_arr[ne] + inn_arr[ne] + qix_s[8] + qil_s[8] + qig_s[24] + k_bar[8]`
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;                         // [ne]
  T* inn_arr = s_arr + ne;                // [ne]
  T* qix_s = inn_arr + ne;                // [kMaxFastQk]
  T* qil_s = qix_s + kMaxFastQk;          // [kMaxFastQk]
  T* qig_s = qil_s + kMaxFastQk;          // [3 * kMaxFastQk]
  T* k_bar = qig_s + 3 * kMaxFastQk;      // [kMaxFastQk]

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;                                  // [kCoopJTile * kMaxFastQk]
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;            // [kCoopJTile * kMaxFastQk]
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;            // [kCoopJTile * kMaxFastV]
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;             // [kCoopJTile * kMaxFastV]

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row =
      (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row =
      (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  if (active_i && lane < qk_dim) {
    const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0 + lane);
    qix_s[lane] = q_5p.val_ptr(b)[qi_off];
    qil_s[lane] = q_5p.lap_ptr(b)[qi_off];
    const T* qg0 = q_5p.grad_ptr(b, 0) + qi_off;
    qig_s[0 * kMaxFastQk + lane] = qg0[0 * q_flat];
    qig_s[1 * kMaxFastQk + lane] = qg0[1 * q_flat];
    qig_s[2 * kMaxFastQk + lane] = qg0[2 * q_flat];
  }
  __syncwarp();

  // 1. Softmax logits + `lz[j]` initialization via cooperative `k_val` & `k_lap` 16-token tiling:
  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          lzj = af_fma(qil_s[m], kjx[m], lzj);
          lzj = af_fma(qxm, kjl[m], lzj);
        }
      }
      if (j == i) {
        const T* kig0 = k_grad0_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T* kig = kig0 + static_cast<std::size_t>(c) * q_flat;
          const T* qig = qig_s + c * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8V16 || m < qk_dim) {
              lzj = af_fma(T(2) * qig[m], af_ldg(kig + m), lzj);
            }
          }
        }
      }
      s_arr[j] = z;
      inn_arr[j] = lzj;
      if (z > max_z) max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs) {
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  // 2. Primal output `o_row_r` AND `k_bar[0..7]` in ONE cooperative `(k_val, v_val)` pass!
  T o_row_r = T(0);
  T k_bar_loc = T(0);
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          sh_k0[tl * kMaxFastQk + m] =
              af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] =
              af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] =
            af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      if (ExactQk8V16 || sub_lane < v_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          o_row_r = af_fma(s_arr[j0 + el], sh_v0[el * kMaxFastV + sub_lane], o_row_r);
        }
      }
      if (sub_lane < qk_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + sub_lane], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0);
  T* o_grad0_i = active_i ? (out.grad_ptr(b, 0) + oi_off) : nullptr;
  if (active_i) {
    o_row_r += __shfl_xor_sync(kFullMask, o_row_r, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      out.val_ptr(b)[oi_off + static_cast<std::size_t>(sub_lane)] = o_row_r;
    }
    if (sub_id == 0 && sub_lane < qk_dim) {
      k_bar[sub_lane] = k_bar_loc;
    }
  }
  __syncwarp();

  // 3. Outer loop over spatial axis `c = 0, 1, 2` (`#pragma unroll 1` prevents 3x register explosion!):
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t v_step_stride = 6 * v_flat;
  T sum_s2_qdk2 = T(0);
  T lap_vgrad_r = T(0);

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;
    const T* qig_c = qig_s + c * kMaxFastQk;

    T qdk_i = T(0);
    T mean_dq = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_dq = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_dq);
        }
        mean_dq = warp_sum_af<T>(mean_dq);
      }
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          qdk_i = af_fma(qix_s[m], af_ldg(kig + m), qdk_i);
          mean_dq = af_fma(qig_c[m], k_bar[m], mean_dq);
        }
      }
    }

    T dqc_v_r = T(0);
    T s2_q2_loc = T(0);
    T* og_ptr = active_i
                    ? (o_grad0_i + static_cast<std::size_t>(c + 3 * sub_id) * v_flat +
                       static_cast<std::size_t>(sub_lane))
                    : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      if constexpr (ExactQk8V16) {
        {
          const int tl = tid >> 3;
          const int m = tid & 7;
          if (tl < tile_n) {
            const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
            sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
            sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int idx = tid + u * kAttnThreads;
          const int tl = idx >> 4;
          const int d = idx & 15;
          if (tl < tile_n) {
            const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
            sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
            sh_v1[tl * kMaxFastV + d] = af_ldg(v_gradc_b + vo);
          }
        }
      } else {
        for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
          const int tl = idx / qk_dim;
          const int m = idx % qk_dim;
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
        }
        for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
          const int tl = idx / v_dim;
          const int d = idx % v_dim;
          const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kMaxFastV + d] = af_ldg(v_gradc_b + vo);
        }
      }
      __syncthreads();

      if (active_i) {
        const int n_steps = (tile_n + 1) >> 1;
        if constexpr (ExactQk8V16) {
          T tile_sc = T(0);
          T sie_sc = T(0);
          if (sub_lane < tile_n) {
            const int e_t = e0 + sub_lane;
            if (sub_id == 0) {
              T d_q = (b_di_row != nullptr) ? af_ldg(b_di_row + e_t) : T(0);
              const T* kex = sh_k0 + sub_lane * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m) d_q = af_fma(qig_c[m], kex[m], d_q);
              tile_sc = d_q - mean_dq;
              sie_sc = s_arr[e_t];
            } else {
              T d_k = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e_t) : T(0);
              const T* keg = sh_k1 + sub_lane * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m) d_k = af_fma(qix_s[m], keg[m], d_k);
              tile_sc = d_k;
            }
          }
#pragma unroll 2
          for (int step = 0; step < n_steps; ++step) {
            const int el = (step << 1) + sub_id;
            const bool active_e = (el < tile_n);
            const int el_s = active_e ? el : 0;
            const T dqc = __shfl_sync(kFullMask, tile_sc, el_s);
            const T d_k = __shfl_sync(kFullMask, tile_sc, 16 + el_s);
            const T sie = __shfl_sync(kFullMask, sie_sc, el_s);
            if (active_e) {
              const int e = e0 + el;
              const T s_q = sie * d_k;
              const T vex = sh_v0[el * kMaxFastV + sub_lane];
              const T veg = sh_v1[el * kMaxFastV + sub_lane];
              *og_ptr = af_fma(s_q, vex - o_row_r, sie * veg);
              dqc_v_r = af_fma(sie * dqc, vex, dqc_v_r);
              T cd = (T(1) - sie) * d_k;
              if (e == i) cd += dqc;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i);
                if (e == i) cross = af_fma(dqc, qdk_i, cross);
                inn_arr[e] += (T(1) - T(2) * sie) * (d_k * d_k) + dqc * dqc + T(2) * cross;
              }
            }
            og_ptr += v_step_stride;
          }
        } else {
#pragma unroll 2
          for (int step = 0; step < n_steps; ++step) {
            const int el = (step << 1) + sub_id;
            if (el < tile_n) {
              const int e = e0 + el;
              T d_q = (b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
              T d_k = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);
              const T sie = s_arr[e];
              const T* kex = sh_k0 + el * kMaxFastQk;
              const T* keg = sh_k1 + el * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < kMaxFastQk; ++m) {
                if (m < qk_dim) {
                  d_q = af_fma(qig_c[m], kex[m], d_q);
                  d_k = af_fma(qix_s[m], keg[m], d_k);
                }
              }
              const T dqc = d_q - mean_dq;
              const T s_q = sie * d_k;

              if (sub_lane < v_dim) {
                const T vex = sh_v0[el * kMaxFastV + sub_lane];
                const T veg = sh_v1[el * kMaxFastV + sub_lane];
                *og_ptr = af_fma(s_q, vex - o_row_r, sie * veg);
                dqc_v_r = af_fma(sie * dqc, vex, dqc_v_r);
                T cd = (T(1) - sie) * d_k;
                if (e == i) cd += dqc;
                lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              }
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i);
                if (e == i) cross = af_fma(dqc, qdk_i, cross);
                inn_arr[e] += (T(1) - T(2) * sie) * (d_k * d_k) + dqc * dqc + T(2) * cross;
              }
            }
            og_ptr += v_step_stride;
          }
        }
      }
      __syncthreads();
    }

    if (active_i) {
      dqc_v_r += __shfl_xor_sync(kFullMask, dqc_v_r, 16);
      if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
        o_grad0_i[static_cast<std::size_t>(3 * i + c) * v_flat +
                  static_cast<std::size_t>(sub_lane)] += dqc_v_r;
      }
      s2_q2_loc += __shfl_xor_sync(kFullMask, s2_q2_loc, 16);
      sum_s2_qdk2 += __shfl_sync(kFullMask, s2_q2_loc, 0);
    }
  }

  // 4. Finalize `ls[j]` in `inn_arr[j]` and accumulate `out.lap` via cooperative `(v_val, v_lap)` tiles:
  if (active_i) {
    T mean_in = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T inn = inn_arr[j] + sum_s2_qdk2;
      inn_arr[j] = inn;
      mean_in = af_fma(s_arr[j], inn, mean_in);
    }
    mean_in = warp_sum_af<T>(mean_in);
    for (int j = lane; j < ne; j += 32) {
      inn_arr[j] = s_arr[j] * (inn_arr[j] - mean_in);
    }
  }
  __syncwarp();

  T lap_acc = lap_vgrad_r;
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();

    if (active_i && (ExactQk8V16 || sub_lane < v_dim)) {
      for (int el = sub_id; el < tile_n; el += 2) {
        const int j = j0 + el;
        lap_acc = af_fma(inn_arr[j], sh_v0[el * kMaxFastV + sub_lane], lap_acc);
        lap_acc = af_fma(s_arr[j], sh_v1[el * kMaxFastV + sub_lane], lap_acc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lap_acc += __shfl_xor_sync(kFullMask, lap_acc, 16);
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      out.lap_ptr(b)[oi_off + static_cast<std::size_t>(sub_lane)] = lap_acc;
    }
  }
}

// Fallback general head-shape (`qk_dim > 8 || v_dim > 16`) Layer-0 Sparse-QK Attention Jet (`3*ne` SMEM):
template <typename T>
__global__ void sparse_qk_bias_attention_jet_fast_general_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne,
    std::size_t H,
    std::size_t qk_dim,
    std::size_t v_dim,
    ConstDeviceJetView<T> q_5p,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    std::size_t warp_stride,
    T* __restrict__ saved_probs = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H) return;
  const std::size_t b = b_offset + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kAttnWarpsPerCta +
                        static_cast<std::size_t>(wid);
  if (i >= ne) return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* qdk_cur = s_arr + ne;
  T* inn_arr = qdk_cur + ne;
  T* o_row = inn_arr + ne;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* qix = q_5p.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_5p.lap_ptr(b) + i * d_qk + qh0;

  T max_z = af_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    T z = (b_hm != nullptr) ? b_hm[0 * nn + i * ne + j] : T(0);
    T lzj = (b_hm != nullptr) ? b_hm[7 * nn + i * ne + j] : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = af_fma(qix[m], kjx[m], z);
      lzj = af_fma(qil[m], kjx[m], lzj);
      lzj = af_fma(qix[m], kjl[m], lzj);
    }
    if (j == i) {
      for (int c = 0; c < 3; ++c) {
        const T* qig = q_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
        const T* kig = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) lzj = af_fma(T(2) * qig[m], kig[m], lzj);
      }
    }
    s_arr[j] = z;
    inn_arr[j] = lzj;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_af<T>(max_z);
  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = af_exp(s_arr[j] - max_z);
    s_arr[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_af<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    s_arr[j] *= inv_s;
    if (saved_probs) saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
  }
  __syncwarp();

  T* out_v = out.val_ptr(b) + i * d_v + vh0;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    o_row[d] = acc;
    out_v[d] = acc;
  }
  T* l_dst = out.lap_ptr(b) + i * d_v + vh0;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) l_dst[d] = T(0);
  __syncwarp();

  const T s_ii = s_arr[i];
  T sum_s2_qdk2 = T(0);
#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* qig = q_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
    const T* b_di = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne) : nullptr;
    const T* b_dj = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne) : nullptr;
    T mean_dq = T(0), s2_loc = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T dq = (b_di != nullptr) ? b_di[j] : T(0);
      T dk = (b_dj != nullptr) ? b_dj[j] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        dq = af_fma(qig[m], kjx[m], dq);
        dk = af_fma(qix[m], kjg[m], dk);
      }
      qdk_cur[j] = dk;
      mean_dq = af_fma(s_arr[j], dq, mean_dq);
      s2_loc = af_fma(s_arr[j] * s_arr[j], dk * dk, s2_loc);
    }
    mean_dq = warp_sum_af<T>(mean_dq);
    sum_s2_qdk2 += warp_sum_af<T>(s2_loc);
    __syncwarp();
    const T qdk_i = qdk_cur[i];
    T dqc_i = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      T dq = (b_di != nullptr) ? b_di[j] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) dq = af_fma(qig[m], kjx[m], dq);
      const T dqc = dq - mean_dq;
      const T dk = qdk_cur[j];
      T cross = dqc * (-s_ii * qdk_i);
      if (j == i) cross = af_fma(dqc, qdk_i, cross);
      inn_arr[j] += (T(1) - T(2) * s_arr[j]) * dk * dk + dqc * dqc + T(2) * cross;
    }
    {
      const T* kix = k_5p.val_ptr(b) + i * d_qk + qh0;
      T dq_ii = (b_di != nullptr) ? b_di[i] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) dq_ii = af_fma(qig[m], kix[m], dq_ii);
      dqc_i = dq_ii - mean_dq;
    }
    for (std::size_t e = 0; e < ne; ++e) {
      const std::size_t ec = 3 * e + static_cast<std::size_t>(c);
      const T sie = s_arr[e];
      const T s_q = sie * qdk_cur[e];
      const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
      const T* veg = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + e * d_v + vh0;
      T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
      for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
        T acc = af_fma(s_q, vex[d] - o_row[d], sie * veg[d]);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
            T dq = (b_di != nullptr) ? b_di[j] : T(0);
            for (std::size_t m = 0; m < qk_dim; ++m) dq = af_fma(qig[m], kjx[m], dq);
            acc = af_fma(s_arr[j] * (dq - mean_dq), v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = (T(1) - sie) * qdk_cur[e];
        if (e == i) cd += dqc_i;
        l_dst[d] = af_fma(T(2) * sie * cd, veg[d], l_dst[d]);
      }
    }
    __syncwarp();
  }

  T mean_in = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T inn = inn_arr[j] + sum_s2_qdk2;
    inn_arr[j] = inn;
    mean_in = af_fma(s_arr[j], inn, mean_in);
  }
  mean_in = warp_sum_af<T>(mean_in);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    inn_arr[j] = s_arr[j] * (inn_arr[j] - mean_in);
  }
  __syncwarp();

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = l_dst[d];
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(inn_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
      acc = af_fma(s_arr[j], v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
    }
    l_dst[d] = acc;
  }
}

// =============================================================================
// Factored Dense-Q Attention Jet (`2*ne + 104` per-warp SMEM, <=128 regs, 4+ CTAs/SM, Overlapped DRAM Loads)
// =============================================================================

template <typename T, bool ExactQk8V16 = false>
__global__ __launch_bounds__(kAttnThreads, std::is_same_v<T, float> ? 4 : 2)
void factored_dense_q_bias_attention_jet_fast_coop_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne_sz,
    std::size_t H_sz,
    std::size_t runtime_qk_dim,
    std::size_t runtime_v_dim,
    ConstDeviceJetView<T> q_full,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    std::size_t warp_stride,
    T* __restrict__ saved_probs = nullptr) {
  const int qk_dim = ExactQk8V16 ? 8 : static_cast<int>(runtime_qk_dim);
  const int v_dim = ExactQk8V16 ? 16 : static_cast<int>(runtime_v_dim);
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 4;     // 0 or 1
  const int sub_lane = lane & 15;   // 0..15

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz) return;
  const std::size_t b = b_offset + (bh_sub / H_sz);
  const int h = static_cast<int>(bh_sub % H_sz);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int d_qk = H * qk_dim;
  const int d_v = H * v_dim;
  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * static_cast<std::size_t>(d_qk);
  const std::size_t v_flat = ne_sz * static_cast<std::size_t>(d_v);

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  // Per-warp SMEM (`2*ne + 104` scalars -> `14.0 KB` total CTA SMEM at `ne=300` FP32 -> 4 CTAs/SM on SM75 & SM80!):
  // `s_arr[ne] + ir_arr[ne] + qix_s[8] + k_bar[8] + qgi_s[8] + u_bar[8] + c_coeff[8] + g_cov[64]`
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;                                    // [ne]
  T* ir_arr = s_arr + ne;                            // [ne]
  T* qix_s = ir_arr + ne;                            // [kMaxFastQk]
  T* k_bar = qix_s + kMaxFastQk;                     // [kMaxFastQk]
  T* qgi_s = k_bar + kMaxFastQk;                     // [kMaxFastQk]
  T* u_bar = qgi_s + kMaxFastQk;                     // [kMaxFastQk]
  T* c_coeff = u_bar + kMaxFastQk;                   // [kMaxFastQk]
  T* g_cov = c_coeff + kMaxFastQk;                   // [kMaxFastQk * kMaxFastQk]

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row =
      (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row =
      (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0);
  const T* q_grad0_i = active_i ? (q_full.grad_ptr(b, 0) + qi_off) : nullptr;
  if (active_i && lane < qk_dim) {
    qix_s[lane] = q_full.val_ptr(b)[qi_off + static_cast<std::size_t>(lane)];
  }
  __syncwarp();

  // 1. Softmax logits + `q_kl + b_lap` init in `ir_arr[j]` via cooperative `(k_val, k_lap)` 16-token tiling:
  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T ir0 = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          ir0 = af_fma(qxm, kjl[m], ir0);
        }
      }
      s_arr[j] = z;
      ir_arr[j] = ir0;
      if (z > max_z) max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs) {
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  // 2. Cooperative `(k_val, v_val)` tile pass for `o_row_r`, `k_bar`, AND `m_cov_r[0..7]` in registers:
  T o_row_r = T(0);
  T k_bar_loc = T(0);
  T m_cov_r[kMaxFastQk]{};

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          sh_k0[tl * kMaxFastQk + m] =
              af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] =
              af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] =
            af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      if (ExactQk8V16 || sub_lane < v_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          const T sj = s_arr[j0 + el];
          const T vj = sh_v0[el * kMaxFastV + sub_lane];
          o_row_r = af_fma(sj, vj, o_row_r);
          const T* kj = sh_k0 + el * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8V16 || m < qk_dim) {
              m_cov_r[m] = af_fma(sj * kj[m], vj, m_cov_r[m]);
            }
          }
        }
      }
      if (sub_lane < qk_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + sub_lane], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0);
  T* o_grad0_i = active_i ? (out.grad_ptr(b, 0) + oi_off) : nullptr;
  if (active_i) {
    o_row_r += __shfl_xor_sync(kFullMask, o_row_r, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      m_cov_r[m] += __shfl_xor_sync(kFullMask, m_cov_r[m], 16);
    }
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      out.val_ptr(b)[oi_off + static_cast<std::size_t>(sub_lane)] += o_row_r;
    }
    if (sub_id == 0 && sub_lane < qk_dim) {
      k_bar[sub_lane] = k_bar_loc;
    }
  }
  __syncwarp();
  if (active_i && (ExactQk8V16 || sub_lane < v_dim)) {
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      if (ExactQk8V16 || m < qk_dim) {
        m_cov_r[m] -= k_bar[m] * o_row_r;
      }
    }
  }

  // 3. Single fused pass per axis `c = 0, 1, 2` (`#pragma unroll 1` prevents 3x register unrolling!):
  //    Issues all 4 independent global memory loads (`my_qg`, `dst_old`, `bi`, `bj0`) upfront per step
  //    with `#pragma unroll 2` to overlap DRAM latency across 4+ resident CTAs/SM!
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t q_step_stride = 6 * q_flat;
  const std::size_t v_step_stride = 6 * v_flat;
  T u_loc = T(0);
  T g_loc[4]{};
  T lap_vgrad_r = T(0);

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;

    T mean_bi = T(0);
    T bii = T(0);
    T qgi_kbar = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_bi = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_bi);
        }
        mean_bi = warp_sum_af<T>(mean_bi);
      }
      if (lane < qk_dim) {
        qgi_s[lane] = af_ldg(q_grad0_i + static_cast<std::size_t>(3 * i + c) * q_flat +
                             static_cast<std::size_t>(lane));
      }
    }
    __syncwarp();
    if (active_i) {
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          bii = af_fma(qix_s[m], af_ldg(kig + m), bii);
          qgi_kbar = af_fma(qgi_s[m], k_bar[m], qgi_kbar);
        }
      }
    }

    T ac_v_r = T(0);
    const T* qg_ptr = active_i
                          ? (q_grad0_i + static_cast<std::size_t>(c + 3 * sub_id) * q_flat +
                             static_cast<std::size_t>(sub_lane))
                          : nullptr;
    T* og_ptr = active_i
                    ? (o_grad0_i + static_cast<std::size_t>(c + 3 * sub_id) * v_flat +
                       static_cast<std::size_t>(sub_lane))
                    : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      if constexpr (ExactQk8V16) {
        {
          const int tl = tid >> 3;
          const int m = tid & 7;
          if (tl < tile_n) {
            const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
            sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
            sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int idx = tid + u * kAttnThreads;
          const int tl = idx >> 4;
          const int d = idx & 15;
          if (tl < tile_n) {
            const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
            sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
            sh_v1[tl * kMaxFastV + d] = af_ldg(v_gradc_b + vo);
          }
        }
      } else {
        for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
          const int tl = idx / qk_dim;
          const int m = idx % qk_dim;
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
        }
        for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
          const int tl = idx / v_dim;
          const int d = idx % v_dim;
          const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kMaxFastV + d] = af_ldg(v_gradc_b + vo);
        }
      }
      __syncthreads();

      if (active_i) {
        const int n_steps = (tile_n + 1) >> 1;
#pragma unroll 2
        for (int step = 0; step < n_steps; ++step) {
          const int el = (step << 1) + sub_id;
          const bool active_e = (el < tile_n);
          const int e = e0 + el;

          // Issue all 4 independent DRAM loads before `__shfl_sync` so MSHRs overlap their latencies!
          const T my_qg = (active_e && sub_lane < qk_dim) ? af_ldg(qg_ptr) : T(0);
          const T dst_old = (active_e && (ExactQk8V16 || sub_lane < v_dim)) ? *og_ptr : T(0);
          const T bi = (active_e && b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
          T bj = (active_e && b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);

          T qge_r[kMaxFastQk];
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            qge_r[m] = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | m);
          }

          if constexpr (ExactQk8V16) {
            const T qg_gn = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | (sub_lane & 7));
            if (active_e) {
              const bool hi_gm = (sub_lane >= 8);
              g_loc[0] = af_fma(hi_gm ? qge_r[1] : qge_r[0], qg_gn, g_loc[0]);
              g_loc[1] = af_fma(hi_gm ? qge_r[3] : qge_r[2], qg_gn, g_loc[1]);
              g_loc[2] = af_fma(hi_gm ? qge_r[5] : qge_r[4], qg_gn, g_loc[2]);
              g_loc[3] = af_fma(hi_gm ? qge_r[7] : qge_r[6], qg_gn, g_loc[3]);
            }
          } else {
            const int qk2 = qk_dim * qk_dim;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int mn = sub_lane + k * 16;
              const int gm = (mn < qk2) ? (mn / qk_dim) : 0;
              const int gn = (mn < qk2) ? (mn % qk_dim) : 0;
              const T qg_gm = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | gm);
              const T qg_gn = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | gn);
              if (active_e && mn < qk2) {
                g_loc[k] = af_fma(qg_gm, qg_gn, g_loc[k]);
              }
            }
          }

          if (active_e) {
            const T sie = s_arr[e];
            const T ac = bi - mean_bi;
            const T* kex = sh_k0 + el * kMaxFastQk;
            const T* keg = sh_k1 + el * kMaxFastQk;
            T qg_ke = T(0);
            T cqd = T(0);
            T cqi = -qgi_kbar;
#pragma unroll
            for (int m = 0; m < kMaxFastQk; ++m) {
              if (ExactQk8V16 || m < qk_dim) {
                const T kexm = kex[m];
                const T kegm = keg[m];
                const T qgem = qge_r[m];
                bj = af_fma(qix_s[m], kegm, bj);
                qg_ke = af_fma(qgem, kegm, qg_ke);
                cqd = af_fma(qgem, kexm - k_bar[m], cqd);
                cqi = af_fma(qgi_s[m], kexm, cqi);
              }
            }
            const T s_sm = sie * bj;

            if (ExactQk8V16 || sub_lane < v_dim) {
              const T vex = sh_v0[el * kMaxFastV + sub_lane];
              const T veg = sh_v1[el * kMaxFastV + sub_lane];
              T acc = dst_old + af_fma(s_sm, vex - o_row_r, sie * veg);
#pragma unroll
              for (int m = 0; m < kMaxFastQk; ++m) {
                if (ExactQk8V16 || m < qk_dim) acc = af_fma(qge_r[m], m_cov_r[m], acc);
              }
              *og_ptr = acc;
              ac_v_r = af_fma(sie * ac, vex, ac_v_r);
              T cd = cqd + (T(1) - sie) * bj;
              if (e == i) cd += ac;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
            }

            if (sub_lane < qk_dim) {
              u_loc = af_fma(s_sm, my_qg, u_loc);
            }

            if (sub_lane == 0) {
              T ac_bii = ac * (-s_ii * bii);
              if (e == i) ac_bii = af_fma(ac, bii, ac_bii);
              ir_arr[e] += T(2) * qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) +
                           ac * ac + T(2) * ac * cqi + T(2) * ac_bii;
            }
          }

          qg_ptr += q_step_stride;
          og_ptr += v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
      ac_v_r += __shfl_xor_sync(kFullMask, ac_v_r, 16);
      if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
        o_grad0_i[static_cast<std::size_t>(3 * i + c) * v_flat +
                  static_cast<std::size_t>(sub_lane)] += ac_v_r;
      }
    }
  }

  // 4. Reduce `u_bar` & `g_cov`, compute `c_coeff`, and add `g_k2` to `ir_arr[j]`:
  if (active_i) {
    u_loc += __shfl_xor_sync(kFullMask, u_loc, 16);
    if (sub_id == 0 && sub_lane < qk_dim) {
      u_bar[sub_lane] = u_loc;
    }
    const int qk2 = qk_dim * qk_dim;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const T g_sum = g_loc[k] + __shfl_xor_sync(kFullMask, g_loc[k], 16);
      const int mn = sub_lane + k * 16;
      if (sub_id == 0 && mn < qk2) {
        g_cov[mn] = g_sum;
      }
    }
  }
  __syncwarp();

  if (active_i && lane < qk_dim) {
    const T qil_m = af_ldg(q_full.lap_ptr(b) + qi_off + static_cast<std::size_t>(lane));
    T gk = T(0);
    for (int n = 0; n < qk_dim; ++n) {
      gk = af_fma(g_cov[lane * qk_dim + n], k_bar[n], gk);
    }
    c_coeff[lane] = qil_m - T(2) * gk - T(2) * u_bar[lane];
  }
  __syncwarp();

  // Add `g_k2(j) = kjx^T @ g_cov @ kjx` via cooperative `k_val` tile:
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      T g_k2 = T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          T gk = T(0);
#pragma unroll
          for (int n = 0; n < kMaxFastQk; ++n) {
            if (ExactQk8V16 || n < qk_dim) {
              gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
            }
          }
          g_k2 = af_fma(kjx[m], gk, g_k2);
        }
      }
      ir_arr[j] += g_k2;
    }
    __syncthreads();
  }

  if (active_i) {
    T mean_ir = T(0);
    for (int j = lane; j < ne; j += 32) {
      mean_ir = af_fma(s_arr[j], ir_arr[j], mean_ir);
    }
    mean_ir = warp_sum_af<T>(mean_ir);
    for (int j = lane; j < ne; j += 32) {
      ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
    }
  }
  __syncwarp();

  // 5. Final `out.lap` accumulation via cooperative `(v_val, v_lap)` tile:
  T lap_acc = lap_vgrad_r;
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();

    if (active_i && (ExactQk8V16 || sub_lane < v_dim)) {
      for (int el = sub_id; el < tile_n; el += 2) {
        const int j = j0 + el;
        lap_acc = af_fma(ir_arr[j], sh_v0[el * kMaxFastV + sub_lane], lap_acc);
        lap_acc = af_fma(s_arr[j], sh_v1[el * kMaxFastV + sub_lane], lap_acc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lap_acc += __shfl_xor_sync(kFullMask, lap_acc, 16);
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      T tot = out.lap_ptr(b)[oi_off + static_cast<std::size_t>(sub_lane)] + lap_acc;
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          tot = af_fma(c_coeff[m], m_cov_r[m], tot);
        }
      }
      out.lap_ptr(b)[oi_off + static_cast<std::size_t>(sub_lane)] = tot;
    }
  }
}

// Fallback general head-shape (`qk_dim > 8 || v_dim > 16`) Factored Dense-Q Attention Jet (`3*ne` SMEM):
template <typename T>
__global__ void factored_dense_q_bias_attention_jet_fast_general_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne,
    std::size_t H,
    std::size_t qk_dim,
    std::size_t v_dim,
    ConstDeviceJetView<T> q_full,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    std::size_t warp_stride,
    T* __restrict__ saved_probs = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H) return;
  const std::size_t b = b_offset + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kAttnWarpsPerCta +
                        static_cast<std::size_t>(wid);
  if (i >= ne) return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* bj_cur = s_arr + ne;
  T* ir_arr = bj_cur + ne;
  T* o_row = ir_arr + ne;
  T* k_bar = o_row + v_dim;
  T* m_cov = k_bar + qk_dim;
  T* g_cov = m_cov + qk_dim * v_dim;
  T* u_bar = g_cov + qk_dim * qk_dim;
  T* c_coeff = u_bar + qk_dim;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* qix = q_full.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_full.lap_ptr(b) + i * d_qk + qh0;

  T max_z = af_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    T z = (b_hm != nullptr) ? b_hm[0 * nn + i * ne + j] : T(0);
    T ir0 = (b_hm != nullptr) ? b_hm[7 * nn + i * ne + j] : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = af_fma(qix[m], kjx[m], z);
      ir0 = af_fma(qix[m], kjl[m], ir0);
    }
    s_arr[j] = z;
    ir_arr[j] = ir0;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_af<T>(max_z);
  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = af_exp(s_arr[j] - max_z);
    s_arr[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_af<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    s_arr[j] *= inv_s;
    if (saved_probs) saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
  }
  __syncwarp();

  T* out_v = out.val_ptr(b) + i * d_v + vh0;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    o_row[d] = acc;
    out_v[d] += acc;
  }
  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j], k_5p.val_ptr(b)[j * d_qk + qh0 + m], acc);
    }
    k_bar[m] = acc;
    u_bar[m] = T(0);
  }
  for (std::size_t mn = static_cast<std::size_t>(lane); mn < qk_dim * qk_dim; mn += 32) {
    g_cov[mn] = T(0);
  }
  __syncwarp();

  for (std::size_t md = static_cast<std::size_t>(lane); md < qk_dim * v_dim; md += 32) {
    const std::size_t m = md / v_dim;
    const std::size_t d = md % v_dim;
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j] * k_5p.val_ptr(b)[j * d_qk + qh0 + m],
                   v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    m_cov[md] = acc - k_bar[m] * o_row[d];
  }
  __syncwarp();

  const T s_ii = s_arr[i];
  T* l_dst = out.lap_ptr(b) + i * d_v + vh0;

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne) : nullptr;
    const T* b_dj = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne) : nullptr;
    T mean_bi = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T bi = (b_di != nullptr) ? b_di[j] : T(0);
      T bj = (b_dj != nullptr) ? b_dj[j] : T(0);
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      for (std::size_t m = 0; m < qk_dim; ++m) bj = af_fma(qix[m], kjg[m], bj);
      bj_cur[j] = bj;
      mean_bi = af_fma(s_arr[j], bi, mean_bi);
    }
    mean_bi = warp_sum_af<T>(mean_bi);
    __syncwarp();
    const T bii = bj_cur[i];
    const T* qgi = q_full.grad_ptr(b, 3 * i + static_cast<std::size_t>(c)) + i * d_qk + qh0;
    T qgi_kbar = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) qgi_kbar = af_fma(qgi[m], k_bar[m], qgi_kbar);

    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const std::size_t ec = 3 * j + static_cast<std::size_t>(c);
      const T* qgj = q_full.grad_ptr(b, ec) + i * d_qk + qh0;
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T qg_kj = T(0), cqd = T(0), cqi = -qgi_kbar;
      for (std::size_t m = 0; m < qk_dim; ++m) {
        qg_kj = af_fma(qgj[m], kjg[m], qg_kj);
        cqd = af_fma(qgj[m], kjx[m] - k_bar[m], cqd);
        cqi = af_fma(qgi[m], kjx[m], cqi);
      }
      const T bj = bj_cur[j];
      const T ac = ((b_di != nullptr) ? b_di[j] : T(0)) - mean_bi;
      T ac_bii = ac * (-s_ii * bii);
      if (j == i) ac_bii = af_fma(ac, bii, ac_bii);
      ir_arr[j] += T(2) * qg_kj + T(2) * bj * cqd + (T(1) - T(2) * s_arr[j]) * bj * bj +
                   ac * ac + T(2) * ac * cqi + T(2) * ac_bii;
    }

    for (std::size_t e = 0; e < ne; ++e) {
      const std::size_t ec = 3 * e + static_cast<std::size_t>(c);
      const T sie = s_arr[e];
      const T bj = bj_cur[e];
      const T s_sm = sie * bj;
      const T* qge = q_full.grad_ptr(b, ec) + i * d_qk + qh0;
      const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
      const T* veg = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + e * d_v + vh0;
      const T* kex = k_5p.val_ptr(b) + e * d_qk + qh0;
      T cqd = T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) cqd = af_fma(qge[m], kex[m] - k_bar[m], cqd);
      T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
      for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
        T acc = dst[d] + af_fma(s_sm, vex[d] - o_row[d], sie * veg[d]);
        for (std::size_t m = 0; m < qk_dim; ++m) acc = af_fma(qge[m], m_cov[m * v_dim + d], acc);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const T ac_j = ((b_di != nullptr) ? b_di[j] : T(0)) - mean_bi;
            acc = af_fma(s_arr[j] * ac_j, v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = cqd + (T(1) - sie) * bj;
        if (e == i) cd += ((b_di != nullptr) ? b_di[i] : T(0)) - mean_bi;
        l_dst[d] = af_fma(T(2) * sie * cd, veg[d], l_dst[d]);
      }
      for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
        u_bar[m] = af_fma(s_sm, qge[m], u_bar[m]);
      }
      for (std::size_t mn = static_cast<std::size_t>(lane); mn < qk_dim * qk_dim; mn += 32) {
        g_cov[mn] = af_fma(qge[mn / qk_dim], qge[mn % qk_dim], g_cov[mn]);
      }
    }
    __syncwarp();
  }

  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T gk = T(0);
    for (std::size_t n = 0; n < qk_dim; ++n) gk = af_fma(g_cov[m * qk_dim + n], k_bar[n], gk);
    c_coeff[m] = qil[m] - T(2) * gk - T(2) * u_bar[m];
  }
  __syncwarp();

  T mean_ir = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    T g_k2 = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      T gk = T(0);
      for (std::size_t n = 0; n < qk_dim; ++n) gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
      g_k2 = af_fma(kjx[m], gk, g_k2);
    }
    const T ir = ir_arr[j] + g_k2;
    ir_arr[j] = ir;
    mean_ir = af_fma(s_arr[j], ir, mean_ir);
  }
  mean_ir = warp_sum_af<T>(mean_ir);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
  }
  __syncwarp();

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = l_dst[d];
    for (std::size_t m = 0; m < qk_dim; ++m) acc = af_fma(c_coeff[m], m_cov[m * v_dim + d], acc);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(ir_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
      acc = af_fma(s_arr[j], v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
    }
    l_dst[d] = acc;
  }
}

// =============================================================================
// Wide (`v_dim > 16`, `qk_dim <= 8`) Cooperative Layer-0 Sparse-QK Attention Jet
// Full-warp 32-lane V-parallelism (`kVChunks` x 32 channels/slab, `grid.z` slabs for arbitrary `v_dim`).
// =============================================================================

template <typename T,
          int kVChunks,
          bool ExactQk8 = false,
          bool ExactVFull = false,
          bool TokenMajor = false>
__global__ __launch_bounds__(kAttnThreads, std::is_same_v<T, float> ? 4 : 2)
void sparse_qk_bias_attention_jet_fast_coop_wide_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne_sz,
    std::size_t H_sz,
    std::size_t runtime_qk_dim,
    std::size_t runtime_v_dim,
    ConstDeviceJetView<T> q_5p,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    T* __restrict__ a_tm,
    std::size_t warp_stride,
    T* __restrict__ saved_probs = nullptr,
    T* __restrict__ saved_out0 = nullptr) {
  static_assert(kVChunks == 1 || kVChunks == 2);
  constexpr int kVSlab = 32 * kVChunks;
  constexpr int kVShift = (kVChunks == 1) ? 5 : 6;
  constexpr int kVMask = kVSlab - 1;
  constexpr int kVLoadIters = (kCoopJTile * kVSlab) / kAttnThreads;

  const int qk_dim = ExactQk8 ? 8 : static_cast<int>(runtime_qk_dim);
  const int v_dim = static_cast<int>(runtime_v_dim);
  const int v_base = static_cast<int>(blockIdx.z) * kVSlab;
  const int v_len =
      ExactVFull ? kVSlab : ((v_base + kVSlab <= v_dim) ? kVSlab : (v_dim - v_base));
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz) return;
  const std::size_t b = b_offset + (bh_sub / H_sz);
  const int h = static_cast<int>(bh_sub % H_sz);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int d_qk = H * qk_dim;
  const int d_v = H * v_dim;
  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * static_cast<std::size_t>(d_qk);
  const std::size_t v_flat = ne_sz * static_cast<std::size_t>(d_v);

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* inn_arr = s_arr + ne;
  T* qix_s = inn_arr + ne;
  T* qil_s = qix_s + kMaxFastQk;
  T* qig_s = qil_s + kMaxFastQk;
  T* k_bar = qig_s + 3 * kMaxFastQk;

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kVSlab;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row =
      (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row =
      (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0 + v_base;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0 + v_base;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0 + v_base;

  if (active_i && lane < qk_dim) {
    const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0 + lane);
    qix_s[lane] = q_5p.val_ptr(b)[qi_off];
    qil_s[lane] = q_5p.lap_ptr(b)[qi_off];
    const T* qg0 = q_5p.grad_ptr(b, 0) + qi_off;
    qig_s[0 * kMaxFastQk + lane] = qg0[0 * q_flat];
    qig_s[1 * kMaxFastQk + lane] = qg0[1 * q_flat];
    qig_s[2 * kMaxFastQk + lane] = qg0[2 * q_flat];
  }
  __syncwarp();

  // 1. Softmax logits + `lz[j]` initialization via cooperative `(k_val, k_lap)` 16-token tiling:
  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8 || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          lzj = af_fma(qil_s[m], kjx[m], lzj);
          lzj = af_fma(qxm, kjl[m], lzj);
        }
      }
      if (j == i) {
        const T* kig0 = k_grad0_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T* kig = kig0 + static_cast<std::size_t>(c) * q_flat;
          const T* qig = qig_s + c * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8 || m < qk_dim) {
              lzj = af_fma(T(2) * qig[m], af_ldg(kig + m), lzj);
            }
          }
        }
      }
      s_arr[j] = z;
      inn_arr[j] = lzj;
      if (z > max_z) max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs && blockIdx.z == 0) {
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz +
                     static_cast<std::size_t>(i)) *
                        ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  // 2. Primal output `o_row_r[kVChunks]` AND `k_bar[0..7]` in ONE cooperative `(k_val, v_val)` pass:
  T o_row_r[kVChunks]{};
  T k_bar_loc = T(0);
  const int kb_g = lane >> 3;
  const int kb_m = lane & 7;

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    }
#pragma unroll 4
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl = idx >> kVShift;
      const int d = idx & kVMask;
      if (tl < tile_n && (ExactVFull || d < v_len)) {
        sh_v0[tl * kVSlab + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const T sj = s_arr[j0 + el];
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const int d = lane + k * 32;
          if (ExactVFull || d < v_len) {
            o_row_r[k] = af_fma(sj, sh_v0[el * kVSlab + d], o_row_r[k]);
          }
        }
      }
      if (ExactQk8 || kb_m < qk_dim) {
        for (int el = kb_g; el < tile_n; el += 4) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + kb_m], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const std::size_t n_pl = 3 * ne_sz + 2;
  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0 + v_base);
  const std::size_t o_plane_stride = TokenMajor ? static_cast<std::size_t>(d_v) : v_flat;
  T* a_base_tm = (TokenMajor && active_i)
                     ? (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) *
                                   static_cast<std::size_t>(d_v) +
                        static_cast<std::size_t>(vh0 + v_base))
                     : nullptr;
  T* o_val_i = active_i ? (TokenMajor ? a_base_tm : (out.val_ptr(b) + oi_off)) : nullptr;
  T* o_grad0_i = active_i
                     ? (TokenMajor ? (a_base_tm + static_cast<std::size_t>(d_v))
                                   : (out.grad_ptr(b, 0) + oi_off))
                     : nullptr;
  T* o_lap_i = active_i
                   ? (TokenMajor ? (a_base_tm + (3 * ne_sz + 1) * static_cast<std::size_t>(d_v))
                                 : (out.lap_ptr(b) + oi_off))
                   : nullptr;
  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        o_val_i[static_cast<std::size_t>(d)] = o_row_r[k];
        if (saved_out0) {
          saved_out0[(b * ne_sz + static_cast<std::size_t>(i)) * static_cast<std::size_t>(d_v) +
                     static_cast<std::size_t>(vh0 + v_base + d)] = o_row_r[k];
        }
      }
    }
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 8);
    if (lane < qk_dim) k_bar[lane] = k_bar_loc;
  }
  __syncwarp();

  // 3. Outer loop over spatial axis `c = 0, 1, 2`:
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t v_step_stride = 3 * o_plane_stride;
  T sum_s2_qdk2 = T(0);
  T lap_vgrad_r[kVChunks]{};

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;
    const T* qig_c = qig_s + c * kMaxFastQk;

    T qdk_i = T(0);
    T mean_dq = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_dq = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_dq);
        }
        mean_dq = warp_sum_af<T>(mean_dq);
      }
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8 || m < qk_dim) {
          qdk_i = af_fma(qix_s[m], af_ldg(kig + m), qdk_i);
          mean_dq = af_fma(qig_c[m], k_bar[m], mean_dq);
        }
      }
    }

    T dqc_v_r[kVChunks]{};
    T s2_q2_loc = T(0);
    T* og_ptr = active_i ? (o_grad0_i + static_cast<std::size_t>(c) * o_plane_stride +
                            static_cast<std::size_t>(lane))
                         : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      if constexpr (ExactQk8) {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
        }
      } else {
        for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
          const int tl = idx / qk_dim;
          const int m = idx % qk_dim;
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
        }
      }
#pragma unroll
      for (int u = 0; u < kVLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kVShift;
        const int d = idx & kVMask;
        if (tl < tile_n && (ExactVFull || d < v_len)) {
          const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
          sh_v0[tl * kVSlab + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kVSlab + d] = af_ldg(v_gradc_b + vo);
        }
      }
      __syncthreads();

      if (active_i) {
        T dqc_tile = T(0);
        T d_k_tile = T(0);
        if (lane < tile_n) {
          const int e = e0 + lane;
          T d_q = (b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
          T d_k = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);
          const T* kex = sh_k0 + lane * kMaxFastQk;
          const T* keg = sh_k1 + lane * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8 || m < qk_dim) {
              d_q = af_fma(qig_c[m], kex[m], d_q);
              d_k = af_fma(qix_s[m], keg[m], d_k);
            }
          }
          dqc_tile = d_q - mean_dq;
          d_k_tile = d_k;
          const T sie_t = s_arr[e];
          s2_q2_loc = af_fma(sie_t * sie_t, d_k * d_k, s2_q2_loc);
          T cross = dqc_tile * (-s_ii * qdk_i);
          if (e == i) cross = af_fma(dqc_tile, qdk_i, cross);
          inn_arr[e] += (T(1) - T(2) * sie_t) * (d_k * d_k) + dqc_tile * dqc_tile + T(2) * cross;
        }
#pragma unroll 2
        for (int el = 0; el < tile_n; ++el) {
          const int e = e0 + el;
          const T dqc = __shfl_sync(kFullMask, dqc_tile, el);
          const T d_k = __shfl_sync(kFullMask, d_k_tile, el);
          const T sie = s_arr[e];
          const T s_q = sie * d_k;
          T cd = (T(1) - sie) * d_k;
          if (e == i) cd += dqc;
          const T two_sie_cd = T(2) * sie * cd;
          const T sie_dqc = sie * dqc;

#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            const int d = lane + k * 32;
            if (ExactVFull || d < v_len) {
              const T vex = sh_v0[el * kVSlab + d];
              const T veg = sh_v1[el * kVSlab + d];
              og_ptr[k * 32] = af_fma(s_q, vex - o_row_r[k], sie * veg);
              dqc_v_r[k] = af_fma(sie_dqc, vex, dqc_v_r[k]);
              lap_vgrad_r[k] = af_fma(two_sie_cd, veg, lap_vgrad_r[k]);
            }
          }
          og_ptr += v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const int d = lane + k * 32;
        if (ExactVFull || d < v_len) {
          o_grad0_i[static_cast<std::size_t>(3 * i + c) * o_plane_stride +
                    static_cast<std::size_t>(d)] += dqc_v_r[k];
        }
      }
      sum_s2_qdk2 += warp_sum_af<T>(s2_q2_loc);
    }
  }

  // 4. Finalize `ls[j]` in `inn_arr[j]` and accumulate `out.lap` via cooperative `(v_val, v_lap)` tiles:
  if (active_i) {
    T mean_in = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T inn = inn_arr[j] + sum_s2_qdk2;
      inn_arr[j] = inn;
      mean_in = af_fma(s_arr[j], inn, mean_in);
    }
    mean_in = warp_sum_af<T>(mean_in);
    for (int j = lane; j < ne; j += 32) {
      inn_arr[j] = s_arr[j] * (inn_arr[j] - mean_in);
    }
  }
  __syncwarp();

  T lap_acc[kVChunks];
#pragma unroll
  for (int k = 0; k < kVChunks; ++k) lap_acc[k] = lap_vgrad_r[k];

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
#pragma unroll
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl = idx >> kVShift;
      const int d = idx & kVMask;
      if (tl < tile_n && (ExactVFull || d < v_len)) {
        const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
        sh_v0[tl * kVSlab + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kVSlab + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const int j = j0 + el;
        const T inj = inn_arr[j];
        const T sj = s_arr[j];
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const int d = lane + k * 32;
          if (ExactVFull || d < v_len) {
            lap_acc[k] = af_fma(inj, sh_v0[el * kVSlab + d], lap_acc[k]);
            lap_acc[k] = af_fma(sj, sh_v1[el * kVSlab + d], lap_acc[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        o_lap_i[static_cast<std::size_t>(d)] = lap_acc[k];
      }
    }
  }
}

// =============================================================================
// Wide (`v_dim > 16`, `qk_dim <= 8`) Cooperative Factored Dense-Q Attention Jet
// Full-warp 32-lane V-parallelism (`kVChunks` x 32 channels/slab, `grid.z` slabs for arbitrary `v_dim`).
// =============================================================================

template <typename T,
          int kVChunks,
          bool ExactQk8 = false,
          bool ExactVFull = false,
          bool TokenMajor = false>
__global__ __launch_bounds__(kAttnThreads, std::is_same_v<T, float> ? 4 : 2)
void factored_dense_q_bias_attention_jet_fast_coop_wide_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne_sz,
    std::size_t H_sz,
    std::size_t runtime_qk_dim,
    std::size_t runtime_v_dim,
    ConstDeviceJetView<T> q_full,
    const T* __restrict__ q_tm,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    T* __restrict__ a_tm,
    std::size_t warp_stride,
    T* __restrict__ saved_probs = nullptr) {
  static_assert(kVChunks == 1 || kVChunks == 2);
  constexpr int kVSlab = 32 * kVChunks;
  constexpr int kVShift = (kVChunks == 1) ? 5 : 6;
  constexpr int kVMask = kVSlab - 1;
  constexpr int kVLoadIters = (kCoopJTile * kVSlab) / kAttnThreads;

  const int qk_dim = ExactQk8 ? 8 : static_cast<int>(runtime_qk_dim);
  const int v_dim = static_cast<int>(runtime_v_dim);
  const int v_base = static_cast<int>(blockIdx.z) * kVSlab;
  const int v_len =
      ExactVFull ? kVSlab : ((v_base + kVSlab <= v_dim) ? kVSlab : (v_dim - v_base));
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz) return;
  const std::size_t b = b_offset + (bh_sub / H_sz);
  const int h = static_cast<int>(bh_sub % H_sz);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int d_qk = H * qk_dim;
  const int d_v = H * v_dim;
  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * static_cast<std::size_t>(d_qk);
  const std::size_t v_flat = ne_sz * static_cast<std::size_t>(d_v);

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* ir_arr = s_arr + ne;
  T* qix_s = ir_arr + ne;
  T* k_bar = qix_s + kMaxFastQk;
  T* qgi_s = k_bar + kMaxFastQk;
  T* u_bar = qgi_s + kMaxFastQk;
  T* c_coeff = u_bar + kMaxFastQk;
  T* g_cov = c_coeff + kMaxFastQk;

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kVSlab;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row =
      (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row =
      (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0 + v_base;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0 + v_base;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0 + v_base;

  const std::size_t n_pl = 3 * ne_sz + 2;
  const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0);
  const std::size_t q_plane_stride = TokenMajor ? static_cast<std::size_t>(d_qk) : q_flat;
  const T* q_base_tm = (TokenMajor && active_i)
                           ? (q_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) *
                                         static_cast<std::size_t>(d_qk) +
                              static_cast<std::size_t>(qh0))
                           : nullptr;
  const T* q_val_i = active_i ? (TokenMajor ? q_base_tm : (q_full.val_ptr(b) + qi_off)) : nullptr;
  const T* q_grad0_i = active_i
                           ? (TokenMajor ? (q_base_tm + static_cast<std::size_t>(d_qk))
                                         : (q_full.grad_ptr(b, 0) + qi_off))
                           : nullptr;
  const T* q_lap_i = active_i
                         ? (TokenMajor ? (q_base_tm + (3 * ne_sz + 1) * static_cast<std::size_t>(d_qk))
                                       : (q_full.lap_ptr(b) + qi_off))
                         : nullptr;
  if (active_i && lane < qk_dim) {
    qix_s[lane] = af_ldg(q_val_i + static_cast<std::size_t>(lane));
  }
  __syncwarp();

  // 1. Softmax logits + `q_kl + b_lap` init in `ir_arr[j]` via cooperative `(k_val, k_lap)` 16-token tiling:
  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T ir0 = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8 || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          ir0 = af_fma(qxm, kjl[m], ir0);
        }
      }
      s_arr[j] = z;
      ir_arr[j] = ir0;
      if (z > max_z) max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs && blockIdx.z == 0) {
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz +
                     static_cast<std::size_t>(i)) *
                        ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  // 2. Cooperative `(k_val, v_val)` tile pass for `o_row_r`, `k_bar`, AND `m_cov_r` in registers:
  T o_row_r[kVChunks]{};
  T k_bar_loc = T(0);
  T m_cov_r[kVChunks][kMaxFastQk]{};
  const int kb_g = lane >> 3;
  const int kb_m = lane & 7;

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    }
#pragma unroll 4
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl = idx >> kVShift;
      const int d = idx & kVMask;
      if (tl < tile_n && (ExactVFull || d < v_len)) {
        sh_v0[tl * kVSlab + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const T sj = s_arr[j0 + el];
        T vj[kVChunks];
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const int d = lane + k * 32;
          vj[k] = (ExactVFull || d < v_len) ? sh_v0[el * kVSlab + d] : T(0);
          if (ExactVFull || d < v_len) o_row_r[k] = af_fma(sj, vj[k], o_row_r[k]);
        }
        const T* kj = sh_k0 + el * kMaxFastQk;
#pragma unroll
        for (int m = 0; m < kMaxFastQk; ++m) {
          if (ExactQk8 || m < qk_dim) {
            const T sjk = sj * kj[m];
#pragma unroll
            for (int k = 0; k < kVChunks; ++k) {
              m_cov_r[k][m] = af_fma(sjk, vj[k], m_cov_r[k][m]);
            }
          }
        }
      }
      if (ExactQk8 || kb_m < qk_dim) {
        for (int el = kb_g; el < tile_n; el += 4) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + kb_m], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0 + v_base);
  const std::size_t o_plane_stride = TokenMajor ? static_cast<std::size_t>(d_v) : v_flat;
  T* a_base_tm = (TokenMajor && active_i)
                     ? (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) *
                                   static_cast<std::size_t>(d_v) +
                        static_cast<std::size_t>(vh0 + v_base))
                     : nullptr;
  T* o_val_i = active_i ? (TokenMajor ? a_base_tm : (out.val_ptr(b) + oi_off)) : nullptr;
  T* o_grad0_i = active_i
                     ? (TokenMajor ? (a_base_tm + static_cast<std::size_t>(d_v))
                                   : (out.grad_ptr(b, 0) + oi_off))
                     : nullptr;
  T* o_lap_i = active_i
                   ? (TokenMajor ? (a_base_tm + (3 * ne_sz + 1) * static_cast<std::size_t>(d_v))
                                 : (out.lap_ptr(b) + oi_off))
                   : nullptr;
  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        o_val_i[static_cast<std::size_t>(d)] += o_row_r[k];
      }
    }
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 8);
    if (lane < qk_dim) k_bar[lane] = k_bar_loc;
  }
  __syncwarp();
  if (active_i) {
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      if (ExactQk8 || m < qk_dim) {
        const T kbm = k_bar[m];
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          if (ExactVFull || (lane + k * 32) < v_len) {
            m_cov_r[k][m] -= kbm * o_row_r[k];
          }
        }
      }
    }
  }

  // 3. Single fused pass per axis `c = 0, 1, 2` with upfront overlapped DRAM loads:
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t q_step_stride = 3 * q_plane_stride;
  const std::size_t v_step_stride = 3 * o_plane_stride;
  const int qk2 = qk_dim * qk_dim;
  const int gm0_g = (!ExactQk8 && lane < qk2) ? (lane / qk_dim) : 0;
  const int gn0_g = (!ExactQk8 && lane < qk2) ? (lane % qk_dim) : 0;
  const int gm1_g = (!ExactQk8 && lane + 32 < qk2) ? ((lane + 32) / qk_dim) : 0;
  const int gn1_g = (!ExactQk8 && lane + 32 < qk2) ? ((lane + 32) % qk_dim) : 0;

  T u_loc = T(0);
  T g_loc[2]{};
  T lap_vgrad_r[kVChunks]{};

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;

    T mean_bi = T(0);
    T bii = T(0);
    T qgi_kbar = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_bi = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_bi);
        }
        mean_bi = warp_sum_af<T>(mean_bi);
      }
      if (lane < qk_dim) {
        qgi_s[lane] = af_ldg(q_grad0_i + static_cast<std::size_t>(3 * i + c) * q_plane_stride +
                             static_cast<std::size_t>(lane));
      }
    }
    __syncwarp();
    if (active_i) {
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8 || m < qk_dim) {
          bii = af_fma(qix_s[m], af_ldg(kig + m), bii);
          qgi_kbar = af_fma(qgi_s[m], k_bar[m], qgi_kbar);
        }
      }
    }

    T ac_v_r[kVChunks]{};
    const T* qg_ptr = active_i ? (q_grad0_i + static_cast<std::size_t>(c) * q_plane_stride +
                                  static_cast<std::size_t>(lane))
                               : nullptr;
    T* og_ptr = active_i ? (o_grad0_i + static_cast<std::size_t>(c) * o_plane_stride +
                            static_cast<std::size_t>(lane))
                         : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      if constexpr (ExactQk8) {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
        }
      } else {
        for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
          const int tl = idx / qk_dim;
          const int m = idx % qk_dim;
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
        }
      }
#pragma unroll 2
      for (int u = 0; u < kVLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kVShift;
        const int d = idx & kVMask;
        if (tl < tile_n && (ExactVFull || d < v_len)) {
          const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
          sh_v0[tl * kVSlab + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kVSlab + d] = af_ldg(v_gradc_b + vo);
        }
      }
      __syncthreads();

      if (active_i) {
        // Compute `ac`, `bj`, `cqi`, and Q-grad-independent `ir_arr[e]` in parallel across 16 lanes:
        T ac_tile = T(0);
        T bj_tile = T(0);
        if (lane < tile_n) {
          const int e = e0 + lane;
          const T bi = (b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
          T bj_t = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);
          T cqi_t = -qgi_kbar;
          const T* kex = sh_k0 + lane * kMaxFastQk;
          const T* keg = sh_k1 + lane * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8 || m < qk_dim) {
              bj_t = af_fma(qix_s[m], keg[m], bj_t);
              cqi_t = af_fma(qgi_s[m], kex[m], cqi_t);
            }
          }
          ac_tile = bi - mean_bi;
          bj_tile = bj_t;
          const T sie_t = s_arr[e];
          T ac_bii = ac_tile * (-s_ii * bii);
          if (e == i) ac_bii = af_fma(ac_tile, bii, ac_bii);
          ir_arr[e] += (T(1) - T(2) * sie_t) * (bj_t * bj_t) +
                       ac_tile * ac_tile + T(2) * ac_tile * cqi_t + T(2) * ac_bii;
        }
        // Order lane `el` SMEM stores to `ir_arr[e]` before lane `0` updates `ir_arr[e]` below.
        __syncwarp();

        const int lane_m = lane & 7;
        constexpr int kElUnroll = (kVChunks == 1 && std::is_same_v<T, float>) ? 2 : 1;
#pragma unroll kElUnroll
        for (int el = 0; el < tile_n; ++el) {
          const int e = e0 + el;

          const T my_qg = (lane < qk_dim) ? af_ldg(qg_ptr) : T(0);
          T dst_old[kVChunks];
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            dst_old[k] = (ExactVFull || (lane + k * 32) < v_len) ? og_ptr[k * 32] : T(0);
          }

          const T qg_m = __shfl_sync(kFullMask, my_qg, lane_m);
          if constexpr (ExactQk8) {
            const T qg_gm0 = __shfl_sync(kFullMask, my_qg, lane >> 3);
            const T qg_gm1 = __shfl_sync(kFullMask, my_qg, 4 + (lane >> 3));
            g_loc[0] = af_fma(qg_gm0, qg_m, g_loc[0]);
            g_loc[1] = af_fma(qg_gm1, qg_m, g_loc[1]);
          } else {
            const T qg_gm0 = __shfl_sync(kFullMask, my_qg, gm0_g);
            const T qg_gn0 = __shfl_sync(kFullMask, my_qg, gn0_g);
            const T qg_gm1 = __shfl_sync(kFullMask, my_qg, gm1_g);
            const T qg_gn1 = __shfl_sync(kFullMask, my_qg, gn1_g);
            if (lane < qk2) g_loc[0] = af_fma(qg_gm0, qg_gn0, g_loc[0]);
            if (lane + 32 < qk2) g_loc[1] = af_fma(qg_gm1, qg_gn1, g_loc[1]);
          }

          // Warp-parallel 8-lane dot products: lanes 0..7 -> `qg_ke`, lanes 8..15 -> `cqd`:
          T red_k = T(0);
          if (lane < 16 && (ExactQk8 || lane_m < qk_dim)) {
            const T k_term = (lane < 8) ? sh_k1[el * kMaxFastQk + lane_m]
                                        : (sh_k0[el * kMaxFastQk + lane_m] - k_bar[lane_m]);
            red_k = qg_m * k_term;
          }
          red_k += __shfl_xor_sync(kFullMask, red_k, 4);
          red_k += __shfl_xor_sync(kFullMask, red_k, 2);
          red_k += __shfl_xor_sync(kFullMask, red_k, 1);
          const T cqd = __shfl_sync(kFullMask, red_k, 8);

          const T sie = s_arr[e];
          const T ac = __shfl_sync(kFullMask, ac_tile, el);
          const T bj = __shfl_sync(kFullMask, bj_tile, el);
          const T s_sm = sie * bj;
          T cd = cqd + (T(1) - sie) * bj;
          if (e == i) cd += ac;
          const T two_sie_cd = T(2) * sie * cd;
          const T sie_ac = sie * ac;

          T acc[kVChunks];
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            const int d = lane + k * 32;
            if (ExactVFull || d < v_len) {
              const T vex = sh_v0[el * kVSlab + d];
              const T veg = sh_v1[el * kVSlab + d];
              acc[k] = dst_old[k] + af_fma(s_sm, vex - o_row_r[k], sie * veg);
              ac_v_r[k] = af_fma(sie_ac, vex, ac_v_r[k]);
              lap_vgrad_r[k] = af_fma(two_sie_cd, veg, lap_vgrad_r[k]);
            } else {
              acc[k] = T(0);
            }
          }
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8 || m < qk_dim) {
              const T qgem = __shfl_sync(kFullMask, my_qg, m);
#pragma unroll
              for (int k = 0; k < kVChunks; ++k) {
                acc[k] = af_fma(qgem, m_cov_r[k][m], acc[k]);
              }
            }
          }
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            if (ExactVFull || (lane + k * 32) < v_len) {
              og_ptr[k * 32] = acc[k];
            }
          }

          if (lane < qk_dim) {
            u_loc = af_fma(s_sm, my_qg, u_loc);
          }
          if (lane == 0) {
            ir_arr[e] += T(2) * af_fma(bj, cqd, red_k);
          }

          qg_ptr += q_step_stride;
          og_ptr += v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const int d = lane + k * 32;
        if (ExactVFull || d < v_len) {
          o_grad0_i[static_cast<std::size_t>(3 * i + c) * o_plane_stride +
                    static_cast<std::size_t>(d)] += ac_v_r[k];
        }
      }
    }
  }

  // 4. Write `u_bar` & `g_cov`, compute `c_coeff`, and add `g_k2` to `ir_arr[j]`:
  if (active_i) {
    if (lane < qk_dim) u_bar[lane] = u_loc;
    if (ExactQk8 || lane < qk2) g_cov[lane] = g_loc[0];
    if (ExactQk8 || lane + 32 < qk2) g_cov[lane + 32] = g_loc[1];
  }
  __syncwarp();

  if (active_i && lane < qk_dim) {
    const T qil_m = af_ldg(q_lap_i + static_cast<std::size_t>(lane));
    T gk = T(0);
    for (int n = 0; n < qk_dim; ++n) {
      gk = af_fma(g_cov[lane * qk_dim + n], k_bar[n], gk);
    }
    c_coeff[lane] = qil_m - T(2) * gk - T(2) * u_bar[lane];
  }
  __syncwarp();

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      T g_k2 = T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8 || m < qk_dim) {
          T gk = T(0);
#pragma unroll
          for (int n = 0; n < kMaxFastQk; ++n) {
            if (ExactQk8 || n < qk_dim) {
              gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
            }
          }
          g_k2 = af_fma(kjx[m], gk, g_k2);
        }
      }
      ir_arr[j] += g_k2;
    }
    __syncthreads();
  }

  if (active_i) {
    T mean_ir = T(0);
    for (int j = lane; j < ne; j += 32) {
      mean_ir = af_fma(s_arr[j], ir_arr[j], mean_ir);
    }
    mean_ir = warp_sum_af<T>(mean_ir);
    for (int j = lane; j < ne; j += 32) {
      ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
    }
  }
  __syncwarp();

  // 5. Final `out.lap` accumulation via cooperative `(v_val, v_lap)` tile:
  T lap_acc[kVChunks];
#pragma unroll
  for (int k = 0; k < kVChunks; ++k) lap_acc[k] = lap_vgrad_r[k];

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
#pragma unroll
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl = idx >> kVShift;
      const int d = idx & kVMask;
      if (tl < tile_n && (ExactVFull || d < v_len)) {
        const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
        sh_v0[tl * kVSlab + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kVSlab + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const int j = j0 + el;
        const T irj = ir_arr[j];
        const T sj = s_arr[j];
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const int d = lane + k * 32;
          if (ExactVFull || d < v_len) {
            lap_acc[k] = af_fma(irj, sh_v0[el * kVSlab + d], lap_acc[k]);
            lap_acc[k] = af_fma(sj, sh_v1[el * kVSlab + d], lap_acc[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        T tot = o_lap_i[static_cast<std::size_t>(d)] + lap_acc[k];
#pragma unroll
        for (int m = 0; m < kMaxFastQk; ++m) {
          if (ExactQk8 || m < qk_dim) {
            tot = af_fma(c_coeff[m], m_cov_r[k][m], tot);
          }
        }
        o_lap_i[static_cast<std::size_t>(d)] = tot;
      }
    }
  }
}

}  // namespace detail_attn

template <typename T>
inline void launch_symmetrize_bias_8p_head_major(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_upairs,
                                                 std::size_t h_tot,
                                                 ConstDeviceJetView<T> b_8p_u_all,
                                                 T* b_hm_out) {
  if (B_c == 0 || ne == 0 || h_tot == 0 || b_hm_out == nullptr) return;
  if (b_8p_u_all.empty() || ne < 2 || n_upairs == 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(b_hm_out, 0, B_c * h_tot * 8 * ne * ne * sizeof(T), ctx.stream()));
    return;
  }
  const std::size_t n_tiles = (ne + 15) / 16;
  const std::size_t n_ut_tiles = (n_tiles * (n_tiles + 1)) >> 1;
  const std::size_t bh_tot = B_c * h_tot;
  constexpr std::size_t kMaxGridY = 32768;
  const dim3 block(16, 16);
  for (std::size_t bh0 = 0; bh0 < bh_tot; bh0 += kMaxGridY) {
    const std::size_t bh_sub = std::min<std::size_t>(kMaxGridY, bh_tot - bh0);
    const dim3 grid(static_cast<unsigned int>(n_ut_tiles), static_cast<unsigned int>(bh_sub));
    detail_attn::symmetrize_bias_8p_head_major_kernel<T>
        <<<grid, block, 0, ctx.stream()>>>(bh0, bh_sub, ne, n_tiles, h_tot, b_8p_u_all, b_hm_out);
  }
}

template <typename T>
inline void launch_build_fused_bias_8p_head_major(CudaContext& ctx,
                                                  std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t h_tot,
                                                  const T* d_R_c,
                                                  const T* d_spins,
                                                  const T* d_metric_c,
                                                  const T* pair_w_cat,
                                                  T* b_hm_out) {
  if (B_c == 0 || ne == 0 || h_tot == 0 || b_hm_out == nullptr) return;
  if (ne < 2) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(b_hm_out, 0, B_c * h_tot * 8 * ne * ne * sizeof(T), ctx.stream()));
    return;
  }
  const std::size_t n_tiles = (ne + 15) / 16;
  const std::size_t n_ut_tiles = (n_tiles * (n_tiles + 1)) >> 1;
  constexpr std::size_t kMaxGridY = 32768;
  const dim3 block(16, 16);
  for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
    const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
    const dim3 grid(static_cast<unsigned int>(n_ut_tiles), static_cast<unsigned int>(b_sub));
    if (d_metric_c == nullptr) {
      detail_attn::build_fused_bias_8p_head_major_kernel<T, false>
          <<<grid, block, 0, ctx.stream()>>>(b0, b_sub, ne, n_tiles, h_tot, d_R_c, d_spins,
                                             nullptr, pair_w_cat, b_hm_out);
    } else {
      detail_attn::build_fused_bias_8p_head_major_kernel<T, true>
          <<<grid, block, 0, ctx.stream()>>>(b0, b_sub, ne, n_tiles, h_tot, d_R_c, d_spins,
                                             d_metric_c, pair_w_cat, b_hm_out);
    }
  }
}

template <typename T>
inline void launch_sparse_qk_bias_attention_jet_fast(CudaContext& ctx,
                                                     std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t H,
                                                     std::size_t qk_dim,
                                                     std::size_t v_dim,
                                                     ConstDeviceJetView<T> q_5p,
                                                     ConstDeviceJetView<T> k_5p,
                                                     ConstDeviceJetView<T> v_5p,
                                                     const T* b_hm_all,
                                                     std::size_t h_tot,
                                                     std::size_t bias_col0,
                                                     DeviceJetView<T> out,
                                                     T* saved_probs = nullptr) {
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0) return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) /
                                detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 0) ? ctx.props().shared_mem_per_block : (48 * 1024);
  const std::size_t max_smem =
      std::max(default_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t max_dyn_smem = (max_smem > 1024) ? (max_smem - 1024) : 0;

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t tile_elems =
        2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes =
        (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16) {
      detail_attn::configure_attn_kernel_smem<0, T>(
          ctx.device_id(), detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, true>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, true>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                warp_stride, saved_probs);
      }
    } else {
      detail_attn::configure_attn_kernel_smem<1, T>(
          ctx.device_id(), detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, false>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                warp_stride, saved_probs);
      }
    }
    return;
  }

  if (qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8 && smem_v64 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0) {
        detail_attn::configure_attn_kernel_smem<100, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true,
                                                                            false>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, nullptr, warp_stride, saved_probs, nullptr);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<101, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false,
                                                                            false>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, nullptr, warp_stride, saved_probs, nullptr);
        }
      }
      return;
    }
    if (smem_v32 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0) {
        detail_attn::configure_attn_kernel_smem<102, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true,
                                                                            false>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, nullptr, warp_stride, saved_probs, nullptr);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<103, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false,
                                                                            false>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, nullptr, warp_stride, saved_probs, nullptr);
        }
      }
      return;
    }
  }

  {
    const std::size_t warp_stride = 3 * ne + v_dim;
    const std::size_t smem_bytes = detail_attn::kAttnWarpsPerCta * warp_stride * sizeof(T);
    detail_attn::configure_attn_kernel_smem<2, T>(
        ctx.device_id(), detail_attn::sparse_qk_bias_attention_jet_fast_general_kernel<T>,
        smem_bytes, default_smem, ctx.stream());
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::sparse_qk_bias_attention_jet_fast_general_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
              warp_stride, saved_probs);
    }
  }
}

template <typename T>
inline void launch_factored_dense_q_bias_attention_jet_fast(CudaContext& ctx,
                                                            std::size_t B_c,
                                                            std::size_t ne,
                                                            std::size_t H,
                                                            std::size_t qk_dim,
                                                            std::size_t v_dim,
                                                            ConstDeviceJetView<T> q_full,
                                                            ConstDeviceJetView<T> k_5p,
                                                            ConstDeviceJetView<T> v_5p,
                                                            const T* b_hm_all,
                                                            std::size_t h_tot,
                                                            std::size_t bias_col0,
                                                            DeviceJetView<T> out,
                                                            T* saved_probs = nullptr) {
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0) return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) /
                                detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 0) ? ctx.props().shared_mem_per_block : (48 * 1024);
  const std::size_t max_smem =
      std::max(default_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t max_dyn_smem = (max_smem > 1024) ? (max_smem - 1024) : 0;

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride =
        2 * ne + 5 * detail_attn::kMaxFastQk +
        detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t tile_elems =
        2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes =
        (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16) {
      detail_attn::configure_attn_kernel_smem<3, T>(
          ctx.device_id(), detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, true>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, true>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                out, warp_stride, saved_probs);
      }
    } else {
      detail_attn::configure_attn_kernel_smem<4, T>(
          ctx.device_id(), detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, false>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                out, warp_stride, saved_probs);
      }
    }
    return;
  }

  if (qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride =
        2 * ne + 5 * detail_attn::kMaxFastQk +
        detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8 && smem_v64 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0) {
        detail_attn::configure_attn_kernel_smem<104, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true,
                                                                                   false>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true,
                                                                                 false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, out, nullptr, warp_stride, saved_probs);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<105, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true,
                                                                                   false, false>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false,
                                                                                 false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, out, nullptr, warp_stride, saved_probs);
        }
      }
      return;
    }
    if (smem_v32 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0) {
        detail_attn::configure_attn_kernel_smem<106, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true,
                                                                                   false>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true,
                                                                                 false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, out, nullptr, warp_stride, saved_probs);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<107, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false,
                                                                                   false, false>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false,
                                                                                 false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, out, nullptr, warp_stride, saved_probs);
        }
      }
      return;
    }
  }

  {
    const std::size_t warp_stride =
        3 * ne + v_dim + 3 * qk_dim + qk_dim * v_dim + qk_dim * qk_dim;
    const std::size_t smem_bytes = detail_attn::kAttnWarpsPerCta * warp_stride * sizeof(T);
    detail_attn::configure_attn_kernel_smem<5, T>(
        ctx.device_id(), detail_attn::factored_dense_q_bias_attention_jet_fast_general_kernel<T>,
        smem_bytes, default_smem, ctx.stream());
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::factored_dense_q_bias_attention_jet_fast_general_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
              warp_stride, saved_probs);
    }
  }
}

// =============================================================================
// Token-Major (`[B_c, ne, 3*ne + 2, C]`) Coalesced Attention, RMSNorm & Fused Dense MLP+RMSNorm
// =============================================================================
// Token-major layout places all `3*ne + 2` planes of token `(b, i)` contiguously in `[46 KB]`
// so every head warp streams linearly through L1/L2 with 100% cache-line utilization, 0 CTA barriers,
// <=128 regs in FP64 (2x occupancy), and spin-contiguous `[ns*(3*ne+2), d_a]` orbital GEMMs!

namespace detail_attn {

template <typename T>
__device__ __forceinline__ T af_tanh(T x) {
  if constexpr (std::is_same_v<T, float>) return tanhf(x);
  else return tanh(x);
}

// Layer-0 Sparse-QK Attention Jet writing directly to token-major `a_tm[B_c, ne, 3*ne+2, H*v_dim]`:
// Cooperative 4-warp (`4` tokens `i` sharing `(b, h)` SMEM `sh_k0, sh_k1, sh_v0, sh_v1`) + contiguous
// token-major `a_tm` writes (`v_step_stride = 6 * d_v` = 1.5 KB instead of 92 KB)!
template <typename T, bool ExactQk8V16 = false, bool HeadMajor = false>
__global__ __launch_bounds__(kAttnThreads, (ExactQk8V16 && std::is_same_v<T, float>) ? 8 : 4)
void sparse_qk_bias_attention_jet_tm_coop_kernel(std::size_t b_offset,
                                                 std::size_t B_sub,
                                                 std::size_t ne_sz,
                                                 std::size_t H_sz,
                                                 std::size_t runtime_qk_dim,
                                                 std::size_t runtime_v_dim,
                                                 ConstDeviceJetView<T> q_5p,
                                                 ConstDeviceJetView<T> k_5p,
                                                 ConstDeviceJetView<T> v_5p,
                                                 const T* __restrict__ b_hm_all,
                                                 std::size_t h_tot,
                                                 std::size_t bias_col0,
                                                 T* __restrict__ a_tm,
                                                 std::size_t warp_stride,
                                                 T* __restrict__ saved_probs = nullptr,
                                                 T* __restrict__ saved_out0 = nullptr) {
  const int qk_dim = ExactQk8V16 ? 8 : static_cast<int>(runtime_qk_dim);
  const int v_dim = ExactQk8V16 ? 16 : static_cast<int>(runtime_v_dim);
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 4;
  const int sub_lane = lane & 15;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz) return;
  const std::size_t b = b_offset + (bh_sub / H_sz);
  const int h = static_cast<int>(bh_sub % H_sz);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int d_qk = H * qk_dim;
  const int d_v = H * v_dim;
  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * static_cast<std::size_t>(d_qk);
  const std::size_t v_flat = ne_sz * static_cast<std::size_t>(d_v);
  const std::size_t n_pl = 3 * ne_sz + 2;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* inn_arr = s_arr + ne;
  T* qix_s = inn_arr + ne;
  T* qil_s = qix_s + kMaxFastQk;
  T* qig_s = qil_s + kMaxFastQk;
  T* k_bar = qig_s + 3 * kMaxFastQk;

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + 3 * kCoopJTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row =
      (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row =
      (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  if (active_i && lane < qk_dim) {
    const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0 + lane);
    qix_s[lane] = q_5p.val_ptr(b)[qi_off];
    qil_s[lane] = q_5p.lap_ptr(b)[qi_off];
    const T* qg0 = q_5p.grad_ptr(b, 0) + qi_off;
    qig_s[0 * kMaxFastQk + lane] = qg0[0 * q_flat];
    qig_s[1 * kMaxFastQk + lane] = qg0[1 * q_flat];
    qig_s[2 * kMaxFastQk + lane] = qg0[2 * q_flat];
  }
  __syncwarp();

  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          lzj = af_fma(qil_s[m], kjx[m], lzj);
          lzj = af_fma(qxm, kjl[m], lzj);
        }
      }
      if (j == i) {
        const T* kig0 = k_grad0_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T* kig = kig0 + static_cast<std::size_t>(c) * q_flat;
          const T* qig = qig_s + c * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8V16 || m < qk_dim) {
              lzj = af_fma(T(2) * qig[m], af_ldg(kig + m), lzj);
            }
          }
        }
      }
      s_arr[j] = z;
      inn_arr[j] = lzj;
      if (z > max_z) max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs) {
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  T o_row_r = T(0);
  T k_bar_loc = T(0);
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
      {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          sh_k0[tl * kMaxFastQk + m] =
              af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] =
              af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] =
            af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      if (ExactQk8V16 || sub_lane < v_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          o_row_r = af_fma(s_arr[j0 + el], sh_v0[el * kMaxFastV + sub_lane], o_row_r);
        }
      }
      if (sub_lane < qk_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + sub_lane], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const int v_pl_stride = HeadMajor ? v_dim : d_v;
  T* a_base =
      active_i
          ? (HeadMajor
                 ? (a_tm + (((b * ne_sz + static_cast<std::size_t>(i)) * H_sz +
                             static_cast<std::size_t>(h)) *
                            n_pl) *
                               static_cast<std::size_t>(v_dim))
                 : (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * d_v + vh0))
          : nullptr;
  if (active_i) {
    o_row_r += __shfl_xor_sync(kFullMask, o_row_r, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      a_base[static_cast<std::size_t>(sub_lane)] = o_row_r;
      if (saved_out0) {
        saved_out0[(b * ne_sz + static_cast<std::size_t>(i)) * static_cast<std::size_t>(d_v) +
                   static_cast<std::size_t>(vh0 + sub_lane)] = o_row_r;
      }
    }
    if (sub_id == 0 && sub_lane < qk_dim) {
      k_bar[sub_lane] = k_bar_loc;
    }
  }
  __syncwarp();

  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t v_step_stride = 6 * static_cast<std::size_t>(v_pl_stride);
  T sum_s2_qdk2 = T(0);
  T lap_vgrad_r = T(0);

  if constexpr (ExactQk8V16) {
    // `e0`-outer + `c=0,1,2` contiguous inner sweep: 3x fewer barriers, 3x fewer `sh_k0`/`sh_v0` loads,
    // 1 single linear sweep writing adjacent `a_tm` planes `(3*e+0, 3*e+1, 3*e+2)`!
    T qdk_i[3] = {T(0), T(0), T(0)};
    T mean_dq[3] = {T(0), T(0), T(0)};
    if (active_i) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T mdq = T(0);
        if (b_hm != nullptr) {
          const T* b_di_row = b_hm + static_cast<std::size_t>(1 + c) * nn +
                              static_cast<std::size_t>(i) * ne_sz;
          for (int j = lane; j < ne; j += 32) {
            mdq = af_fma(s_arr[j], af_ldg(b_di_row + j), mdq);
          }
          mdq = warp_sum_af<T>(mdq);
        }
        const T* kig = k_grad0_b + static_cast<std::size_t>(c) * q_flat +
                       static_cast<std::size_t>(i * d_qk);
        const T* qig_c = qig_s + c * kMaxFastQk;
        T qdi = T(0);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          qdi = af_fma(qix_s[m], af_ldg(kig + m), qdi);
          mdq = af_fma(qig_c[m], k_bar[m], mdq);
        }
        qdk_i[c] = qdi;
        mean_dq[c] = mdq;
      }
    }

    T dqc_v_r[3] = {T(0), T(0), T(0)};
    T s2_q2_loc = T(0);
    T* og_ptr = active_i
                    ? (a_base + static_cast<std::size_t>(1 + 3 * sub_id) * v_pl_stride +
                       static_cast<std::size_t>(sub_lane))
                    : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            sh_k1[(c * kCoopJTile + tl) * kMaxFastQk + m] =
                af_ldg(k_grad0_b + static_cast<std::size_t>(c) * q_flat + ko);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            sh_v1[(c * kCoopJTile + tl) * kMaxFastV + d] =
                af_ldg(v_grad0_b + static_cast<std::size_t>(c) * v_flat + vo);
          }
        }
      }
      __syncthreads();

      if (active_i) {
        const int n_steps = (tile_n + 1) >> 1;
        T tile_sc[3] = {T(0), T(0), T(0)};
        T sie_sc = T(0);
        if (sub_lane < tile_n) {
          const int e_t = e0 + sub_lane;
          if (sub_id == 0) {
            sie_sc = s_arr[e_t];
            const T* kex = sh_k0 + sub_lane * kMaxFastQk;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              T d_q = (b_hm != nullptr)
                          ? af_ldg(b_hm + static_cast<std::size_t>(1 + c) * nn +
                                   static_cast<std::size_t>(i) * ne_sz + e_t)
                          : T(0);
              const T* qig_c = qig_s + c * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m) d_q = af_fma(qig_c[m], kex[m], d_q);
              tile_sc[c] = d_q - mean_dq[c];
            }
          } else {
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              T d_k = (b_hm != nullptr)
                          ? af_ldg(b_hm + static_cast<std::size_t>(4 + c) * nn +
                                   static_cast<std::size_t>(i) * ne_sz + e_t)
                          : T(0);
              const T* keg = sh_k1 + (c * kCoopJTile + sub_lane) * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m) d_k = af_fma(qix_s[m], keg[m], d_k);
              tile_sc[c] = d_k;
            }
          }
        }

        for (int step = 0; step < n_steps; ++step) {
          const int el = (step << 1) + sub_id;
          const bool active_e = (el < tile_n);
          const int el_s = active_e ? el : 0;
          const T sie = __shfl_sync(kFullMask, sie_sc, el_s);
          const T vex = active_e ? sh_v0[el * kMaxFastV + sub_lane] : T(0);
          const T vex_mo = vex - o_row_r;
          const int e = e0 + el;
          T inn_add = T(0);

#pragma unroll
          for (int c = 0; c < 3; ++c) {
            const T dqc = __shfl_sync(kFullMask, tile_sc[c], el_s);
            const T d_k = __shfl_sync(kFullMask, tile_sc[c], 16 + el_s);
            if (active_e) {
              const T s_q = sie * d_k;
              const T veg = sh_v1[(c * kCoopJTile + el) * kMaxFastV + sub_lane];
              og_ptr[static_cast<std::size_t>(c) * static_cast<std::size_t>(v_pl_stride)] =
                  af_fma(s_q, vex_mo, sie * veg);
              dqc_v_r[c] = af_fma(sie * dqc, vex, dqc_v_r[c]);
              T cd = (T(1) - sie) * d_k;
              if (e == i) cd += dqc;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i[c]);
                if (e == i) cross = af_fma(dqc, qdk_i[c], cross);
                inn_add += (T(1) - T(2) * sie) * (d_k * d_k) + dqc * dqc + T(2) * cross;
              }
            }
          }
          if (active_e && sub_lane == 0) {
            inn_arr[e] += inn_add;
          }
          og_ptr += v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
      __syncwarp();
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        dqc_v_r[c] += __shfl_xor_sync(kFullMask, dqc_v_r[c], 16);
        if (sub_id == 0) {
          a_base[static_cast<std::size_t>(1 + 3 * i + c) * v_pl_stride +
                 static_cast<std::size_t>(sub_lane)] += dqc_v_r[c];
        }
      }
      s2_q2_loc += __shfl_xor_sync(kFullMask, s2_q2_loc, 16);
      sum_s2_qdk2 += __shfl_sync(kFullMask, s2_q2_loc, 0);
    }
  } else {
#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;
    const T* qig_c = qig_s + c * kMaxFastQk;

    T qdk_i = T(0);
    T mean_dq = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_dq = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_dq);
        }
        mean_dq = warp_sum_af<T>(mean_dq);
      }
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (m < qk_dim) {
          qdk_i = af_fma(qix_s[m], af_ldg(kig + m), qdk_i);
          mean_dq = af_fma(qig_c[m], k_bar[m], mean_dq);
        }
      }
    }

    T dqc_v_r = T(0);
    T s2_q2_loc = T(0);
    T* og_ptr = active_i
                    ? (a_base + static_cast<std::size_t>(1 + c + 3 * sub_id) * d_v +
                       static_cast<std::size_t>(sub_lane))
                    : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kMaxFastV + d] = af_ldg(v_gradc_b + vo);
      }
      __syncthreads();

      if (active_i) {
        const int n_steps = (tile_n + 1) >> 1;
#pragma unroll 2
        for (int step = 0; step < n_steps; ++step) {
          const int el = (step << 1) + sub_id;
          if (el < tile_n) {
            const int e = e0 + el;
            T d_q = (b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
            T d_k = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);
            const T sie = s_arr[e];
            const T* kex = sh_k0 + el * kMaxFastQk;
            const T* keg = sh_k1 + el * kMaxFastQk;
#pragma unroll
            for (int m = 0; m < kMaxFastQk; ++m) {
              if (m < qk_dim) {
                d_q = af_fma(qig_c[m], kex[m], d_q);
                d_k = af_fma(qix_s[m], keg[m], d_k);
              }
            }
            const T dqc = d_q - mean_dq;
            const T s_q = sie * d_k;

            if (sub_lane < v_dim) {
              const T vex = sh_v0[el * kMaxFastV + sub_lane];
              const T veg = sh_v1[el * kMaxFastV + sub_lane];
              *og_ptr = af_fma(s_q, vex - o_row_r, sie * veg);
              dqc_v_r = af_fma(sie * dqc, vex, dqc_v_r);
              T cd = (T(1) - sie) * d_k;
              if (e == i) cd += dqc;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
            }
            if (sub_lane == 0) {
              s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
              T cross = dqc * (-s_ii * qdk_i);
              if (e == i) cross = af_fma(dqc, qdk_i, cross);
              inn_arr[e] += (T(1) - T(2) * sie) * (d_k * d_k) + dqc * dqc + T(2) * cross;
            }
          }
          og_ptr += v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
      __syncwarp();
      dqc_v_r += __shfl_xor_sync(kFullMask, dqc_v_r, 16);
      if (sub_id == 0 && sub_lane < v_dim) {
        a_base[static_cast<std::size_t>(1 + 3 * i + c) * d_v +
               static_cast<std::size_t>(sub_lane)] += dqc_v_r;
      }
      s2_q2_loc += __shfl_xor_sync(kFullMask, s2_q2_loc, 16);
      sum_s2_qdk2 += __shfl_sync(kFullMask, s2_q2_loc, 0);
    }
  }
  }

  if (active_i) {
    T mean_in = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T inn = inn_arr[j] + sum_s2_qdk2;
      inn_arr[j] = inn;
      mean_in = af_fma(s_arr[j], inn, mean_in);
    }
    mean_in = warp_sum_af<T>(mean_in);
    for (int j = lane; j < ne; j += 32) {
      inn_arr[j] = s_arr[j] * (inn_arr[j] - mean_in);
    }
  }
  __syncwarp();

  T lap_acc = lap_vgrad_r;
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();

    if (active_i && (ExactQk8V16 || sub_lane < v_dim)) {
      for (int el = sub_id; el < tile_n; el += 2) {
        const int j = j0 + el;
        lap_acc = af_fma(inn_arr[j], sh_v0[el * kMaxFastV + sub_lane], lap_acc);
        lap_acc = af_fma(s_arr[j], sh_v1[el * kMaxFastV + sub_lane], lap_acc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lap_acc += __shfl_xor_sync(kFullMask, lap_acc, 16);
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      a_base[(3 * ne_sz + 1) * v_pl_stride + static_cast<std::size_t>(sub_lane)] = lap_acc;
    }
  }
}

// Fallback general-shape Layer-0 Sparse-QK Attention Jet writing token-major `a_tm`:
template <typename T>
__global__ void sparse_qk_bias_attention_jet_tm_general_kernel(std::size_t b0,
                                                               std::size_t B_sub,
                                                               std::size_t ne,
                                                               std::size_t H,
                                                               std::size_t qk_dim,
                                                               std::size_t v_dim,
                                                               ConstDeviceJetView<T> q_5p,
                                                               ConstDeviceJetView<T> k_5p,
                                                               ConstDeviceJetView<T> v_5p,
                                                               const T* __restrict__ b_hm_all,
                                                               std::size_t h_tot,
                                                               std::size_t bias_col0,
                                                               T* __restrict__ a_tm,
                                                               std::size_t warp_stride,
                                                               T* __restrict__ saved_probs = nullptr,
                                                               T* __restrict__ saved_out0 = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H) return;
  const std::size_t b = b0 + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kAttnWarpsPerCta +
                        static_cast<std::size_t>(wid);
  if (i >= ne) return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;
  const std::size_t n_pl = 3 * ne + 2;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* qdk_cur = s_arr + ne;
  T* inn_arr = qdk_cur + ne;
  T* o_row = inn_arr + ne;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* qix = q_5p.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_5p.lap_ptr(b) + i * d_qk + qh0;

  T max_z = af_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    T z = (b_hm != nullptr) ? b_hm[0 * nn + i * ne + j] : T(0);
    T lzj = (b_hm != nullptr) ? b_hm[7 * nn + i * ne + j] : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = af_fma(qix[m], kjx[m], z);
      lzj = af_fma(qil[m], kjx[m], lzj);
      lzj = af_fma(qix[m], kjl[m], lzj);
    }
    if (j == i) {
      for (int c = 0; c < 3; ++c) {
        const T* qig = q_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
        const T* kig = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
        for (std::size_t m = 0; m < qk_dim; ++m) lzj = af_fma(T(2) * qig[m], kig[m], lzj);
      }
    }
    s_arr[j] = z;
    inn_arr[j] = lzj;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_af<T>(max_z);
  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = af_exp(s_arr[j] - max_z);
    s_arr[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_af<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    s_arr[j] *= inv_s;
    if (saved_probs) saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
  }
  __syncwarp();

  T* a_base = a_tm + ((b * ne + i) * n_pl) * d_v + vh0;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    o_row[d] = acc;
    a_base[d] = acc;
    if (saved_out0) saved_out0[(b * ne + i) * d_v + vh0 + d] = acc;
  }
  T* l_dst = a_base + (3 * ne + 1) * d_v;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) l_dst[d] = T(0);
  __syncwarp();

  const T s_ii = s_arr[i];
  T sum_s2_qdk2 = T(0);
#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* qig = q_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
    const T* b_di = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne) : nullptr;
    const T* b_dj = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne) : nullptr;
    T mean_dq = T(0), s2_loc = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T dq = (b_di != nullptr) ? b_di[j] : T(0);
      T dk = (b_dj != nullptr) ? b_dj[j] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        dq = af_fma(qig[m], kjx[m], dq);
        dk = af_fma(qix[m], kjg[m], dk);
      }
      qdk_cur[j] = dk;
      mean_dq = af_fma(s_arr[j], dq, mean_dq);
      s2_loc = af_fma(s_arr[j] * s_arr[j], dk * dk, s2_loc);
    }
    mean_dq = warp_sum_af<T>(mean_dq);
    sum_s2_qdk2 += warp_sum_af<T>(s2_loc);
    __syncwarp();
    const T qdk_i = qdk_cur[i];
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      T dq = (b_di != nullptr) ? b_di[j] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) dq = af_fma(qig[m], kjx[m], dq);
      const T dqc = dq - mean_dq;
      const T dk = qdk_cur[j];
      T cross = dqc * (-s_ii * qdk_i);
      if (j == i) cross = af_fma(dqc, qdk_i, cross);
      inn_arr[j] += (T(1) - T(2) * s_arr[j]) * dk * dk + dqc * dqc + T(2) * cross;
    }
    T dqc_i = T(0);
    {
      const T* kix = k_5p.val_ptr(b) + i * d_qk + qh0;
      T dq_ii = (b_di != nullptr) ? b_di[i] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) dq_ii = af_fma(qig[m], kix[m], dq_ii);
      dqc_i = dq_ii - mean_dq;
    }
    for (std::size_t e = 0; e < ne; ++e) {
      const std::size_t ec = 3 * e + static_cast<std::size_t>(c);
      const T sie = s_arr[e];
      const T s_q = sie * qdk_cur[e];
      const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
      const T* veg = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + e * d_v + vh0;
      T* dst = a_base + (1 + ec) * d_v;
      for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
        T acc = af_fma(s_q, vex[d] - o_row[d], sie * veg[d]);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
            T dq = (b_di != nullptr) ? b_di[j] : T(0);
            for (std::size_t m = 0; m < qk_dim; ++m) dq = af_fma(qig[m], kjx[m], dq);
            acc = af_fma(s_arr[j] * (dq - mean_dq), v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = (T(1) - sie) * qdk_cur[e];
        if (e == i) cd += dqc_i;
        l_dst[d] = af_fma(T(2) * sie * cd, veg[d], l_dst[d]);
      }
    }
    __syncwarp();
  }

  T mean_in = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T inn = inn_arr[j] + sum_s2_qdk2;
    inn_arr[j] = inn;
    mean_in = af_fma(s_arr[j], inn, mean_in);
  }
  mean_in = warp_sum_af<T>(mean_in);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    inn_arr[j] = s_arr[j] * (inn_arr[j] - mean_in);
  }
  __syncwarp();

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = l_dst[d];
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(inn_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
      acc = af_fma(s_arr[j], v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
    }
    l_dst[d] = acc;
  }
}

// Factored Dense-Q Attention Jet on token-major `q_tm[B_c, ne, 3*ne+2, d_qk]` & `a_tm[B_c, ne, 3*ne+2, d_v]`:
// Cooperative 4-warp SMEM `sh_k0, sh_k1, sh_v0, sh_v1` (ZERO global `k/v` loads in inner loop!)
// + 60x smaller token-major strides (`q_step_stride = 6*d_qk`, `v_step_stride = 6*d_v`)
// + SMEM `s_qg` `LDS.128` broadcast & paired `cqd`/`p_qg_ke` reduction (`4` SHFLs/coord vs `16`!) -> hits 100% DRAM floor!
template <typename T, bool ExactQk8V16 = false, bool HeadMajor = false, int JTile = kCoopJTile>
__global__ __launch_bounds__(kAttnThreads, (ExactQk8V16 && std::is_same_v<T, float>) ? 6 : 4)
void factored_dense_q_bias_attention_jet_tm_coop_kernel(std::size_t b_offset,
                                                        std::size_t B_sub,
                                                        std::size_t ne_sz,
                                                        std::size_t H_sz,
                                                        std::size_t runtime_qk_dim,
                                                        std::size_t runtime_v_dim,
                                                        const T* __restrict__ q_tm,
                                                        ConstDeviceJetView<T> k_5p,
                                                        ConstDeviceJetView<T> v_5p,
                                                        const T* __restrict__ b_hm_all,
                                                        std::size_t h_tot,
                                                        std::size_t bias_col0,
                                                        T* __restrict__ a_tm,
                                                        std::size_t warp_stride,
                                                        T* __restrict__ saved_probs = nullptr) {
  const int qk_dim = ExactQk8V16 ? 8 : static_cast<int>(runtime_qk_dim);
  const int v_dim = ExactQk8V16 ? 16 : static_cast<int>(runtime_v_dim);
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 4;
  const int sub_lane = lane & 15;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz) return;
  const std::size_t b = b_offset + (bh_sub / H_sz);
  const int h = static_cast<int>(bh_sub % H_sz);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int d_qk = H * qk_dim;
  const int d_v = H * v_dim;
  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * static_cast<std::size_t>(d_qk);
  const std::size_t v_flat = ne_sz * static_cast<std::size_t>(d_v);
  const std::size_t n_pl = 3 * ne_sz + 2;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_qg = scr;                                     // 48 aligned (`[2 sub_id][3 c][8 m]`, 16B-aligned!)
  T* s_arr = s_qg + 48;
  T* ir_arr = s_arr + ne;
  T* qix_s = ir_arr + ne;
  T* k_bar = qix_s + kMaxFastQk;
  T* qgi_s = k_bar + kMaxFastQk;
  T* u_bar = qgi_s + 3 * kMaxFastQk;
  T* c_coeff = u_bar + kMaxFastQk;
  T* g_cov = c_coeff + kMaxFastQk;
  T* s_meta = g_cov + kMaxFastQk * kMaxFastQk;       // 16 scalars (`mean_bi[3], bii[3], qgi_kbar[3]`)
  T* s_tsc = s_meta + 16;                            // 3 * (2 * JTile) (`bj`, `cqi`)
  T* s_ac = s_tsc + 3 * (2 * JTile);                 // 3 * JTile (`ac`)

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + JTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + 3 * JTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + JTile * kMaxFastV;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row =
      (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row =
      (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  const int q_pl_stride = HeadMajor ? qk_dim : d_qk;
  const int v_pl_stride = HeadMajor ? v_dim : d_v;
  const T* q_base =
      active_i
          ? (HeadMajor
                 ? (q_tm + (((b * ne_sz + static_cast<std::size_t>(i)) * H_sz +
                             static_cast<std::size_t>(h)) *
                            n_pl) *
                               static_cast<std::size_t>(qk_dim))
                 : (q_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * d_qk + qh0))
          : nullptr;
  T* a_base =
      active_i
          ? (HeadMajor
                 ? (a_tm + (((b * ne_sz + static_cast<std::size_t>(i)) * H_sz +
                             static_cast<std::size_t>(h)) *
                            n_pl) *
                               static_cast<std::size_t>(v_dim))
                 : (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * d_v + vh0))
          : nullptr;
  if (active_i && lane < qk_dim) {
    qix_s[lane] = af_ldg(q_base + lane);
  }
  __syncwarp();

  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += JTile) {
    const int tile_n = (j0 + JTile <= ne) ? JTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < (JTile / 16); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 3;
        const int m = idx & 7;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T ir0 = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          ir0 = af_fma(qxm, kjl[m], ir0);
        }
      }
      s_arr[j] = z;
      ir_arr[j] = ir0;
      if (z > max_z) max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      s_arr[j] *= inv_s;
      if (saved_probs) {
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  T o_row_r = T(0);
  T k_bar_loc = T(0);
  T m_cov_r[kMaxFastQk]{};

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += JTile) {
    const int tile_n = (j0 + JTile <= ne) ? JTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < (JTile / 16); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 3;
        const int m = idx & 7;
        if (tl < tile_n) {
          sh_k0[tl * kMaxFastQk + m] =
              af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < (JTile / 8); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] =
              af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] =
            af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      if (ExactQk8V16 || sub_lane < v_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          const T sj = s_arr[j0 + el];
          const T vj = sh_v0[el * kMaxFastV + sub_lane];
          o_row_r = af_fma(sj, vj, o_row_r);
          const T* kj = sh_k0 + el * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (ExactQk8V16 || m < qk_dim) {
              m_cov_r[m] = af_fma(sj * kj[m], vj, m_cov_r[m]);
            }
          }
        }
      }
      if (sub_lane < qk_dim) {
        for (int el = sub_id; el < tile_n; el += 2) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + sub_lane], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  if (active_i) {
    o_row_r += __shfl_xor_sync(kFullMask, o_row_r, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      m_cov_r[m] += __shfl_xor_sync(kFullMask, m_cov_r[m], 16);
    }
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      a_base[static_cast<std::size_t>(sub_lane)] += o_row_r;
    }
    if (sub_id == 0 && sub_lane < qk_dim) {
      k_bar[sub_lane] = k_bar_loc;
    }
  }
  __syncwarp();
  if (active_i && (ExactQk8V16 || sub_lane < v_dim)) {
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      if (ExactQk8V16 || m < qk_dim) {
        m_cov_r[m] -= k_bar[m] * o_row_r;
      }
    }
  }

  const T kbar_m = (active_i && sub_lane < 8) ? k_bar[sub_lane] : T(0);
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t q_step_stride = 6 * static_cast<std::size_t>(q_pl_stride);
  const std::size_t v_step_stride = 6 * static_cast<std::size_t>(v_pl_stride);
  T u_loc = T(0);
  T g_loc[4]{};
  T lap_vgrad_r = T(0);

  if constexpr (ExactQk8V16) {
    // `e0`-outer + `c=0,1,2` contiguous inner sweep with SMEM `s_meta`/`s_tsc`/`s_ac`:
    if (active_i) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T mb = T(0);
        if (b_hm != nullptr) {
          const T* b_di_row = b_hm + static_cast<std::size_t>(1 + c) * nn +
                              static_cast<std::size_t>(i) * ne_sz;
          for (int j = lane; j < ne; j += 32) {
            mb = af_fma(s_arr[j], af_ldg(b_di_row + j), mb);
          }
          mb = warp_sum_af<T>(mb);
        }
        if (lane == 0) s_meta[c] = mb;
        if (lane < 8) {
          qgi_s[c * kMaxFastQk + lane] =
              af_ldg(q_base + static_cast<std::size_t>(1 + 3 * i + c) * q_pl_stride +
                     static_cast<std::size_t>(lane));
        }
      }
    }
    __syncwarp();
    if (active_i && lane < 3) {
      const int c = lane;
      const T* kig = k_grad0_b + static_cast<std::size_t>(c) * q_flat +
                     static_cast<std::size_t>(i * d_qk);
      T b_loc = T(0), qk_loc = T(0);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        b_loc = af_fma(qix_s[m], af_ldg(kig + m), b_loc);
        qk_loc = af_fma(qgi_s[c * kMaxFastQk + m], k_bar[m], qk_loc);
      }
      s_meta[3 + c] = b_loc;
      s_meta[6 + c] = qk_loc;
    }
    __syncwarp();

    T ac_v_r[3] = {T(0), T(0), T(0)};
    const int lane8 = sub_lane & 7;
    const bool hi_gm = (sub_lane >= 8);
    const T* qg_ptr = active_i
                          ? (q_base + static_cast<std::size_t>(1 + 3 * sub_id) * q_pl_stride +
                             static_cast<std::size_t>(lane8))
                          : nullptr;
    T* og_ptr = active_i
                    ? (a_base + static_cast<std::size_t>(1 + 3 * sub_id) * v_pl_stride +
                       static_cast<std::size_t>(sub_lane))
                    : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += JTile) {
      const int tile_n = (e0 + JTile <= ne) ? JTile : (ne - e0);
#pragma unroll
      for (int u = 0; u < (JTile / 16); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 3;
        const int m = idx & 7;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            sh_k1[(c * JTile + tl) * kMaxFastQk + m] =
                af_ldg(k_grad0_b + static_cast<std::size_t>(c) * q_flat + ko);
          }
        }
      }
#pragma unroll
      for (int u = 0; u < (JTile / 8); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            sh_v1[(c * JTile + tl) * kMaxFastV + d] =
                af_ldg(v_grad0_b + static_cast<std::size_t>(c) * v_flat + vo);
          }
        }
      }
      __syncthreads();

      if (active_i) {
        const int n_steps = (tile_n + 1) >> 1;
        for (int tl = sub_lane; tl < tile_n; tl += 16) {
          const int e_t = e0 + tl;
          if (sub_id == 0) {
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              T bj_e = (b_hm != nullptr)
                           ? af_ldg(b_hm + static_cast<std::size_t>(4 + c) * nn +
                                    static_cast<std::size_t>(i) * ne_sz + e_t)
                           : T(0);
              const T* keg_e = sh_k1 + (c * JTile + tl) * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m) bj_e = af_fma(qix_s[m], keg_e[m], bj_e);
              s_tsc[c * (2 * JTile) + tl] = bj_e;
              s_ac[c * JTile + tl] =
                  ((b_hm != nullptr)
                       ? af_ldg(b_hm + static_cast<std::size_t>(1 + c) * nn +
                                static_cast<std::size_t>(i) * ne_sz + e_t)
                       : T(0)) -
                  s_meta[c];
            }
          } else {
            const T* kex_e = sh_k0 + tl * kMaxFastQk;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              T cqi_e = -s_meta[6 + c];
              const T* qgi_c = qgi_s + c * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m) cqi_e = af_fma(qgi_c[m], kex_e[m], cqi_e);
              s_tsc[c * (2 * JTile) + JTile + tl] = cqi_e;
            }
          }
        }
        __syncwarp();

        // Prefetch `kPrefE = 2` electrons x 3 coords (`6` planes) + SMEM `s_qg` broadcast (`4` SHFLs/coord!):
        constexpr int kPrefE = 2;
        for (int b_step = 0; b_step < n_steps; b_step += kPrefE) {
          T qg_p[kPrefE][3];
          T dst_p[kPrefE][3];
#pragma unroll
          for (int p = 0; p < kPrefE; ++p) {
            const int step = b_step + p;
            const int el = (step << 1) + sub_id;
            const bool ae = (step < n_steps) && (el < tile_n);
            const T* q_e = qg_ptr + static_cast<std::size_t>(p) * q_step_stride;
            const T* o_e = og_ptr + static_cast<std::size_t>(p) * v_step_stride;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              qg_p[p][c] =
                  ae ? af_ldg(q_e + static_cast<std::size_t>(c) * static_cast<std::size_t>(q_pl_stride))
                     : T(0);
              dst_p[p][c] =
                  ae ? o_e[static_cast<std::size_t>(c) * static_cast<std::size_t>(v_pl_stride)] : T(0);
            }
          }

#pragma unroll
          for (int p = 0; p < kPrefE; ++p) {
            const int step = b_step + p;
            if (step >= n_steps) break;
            const int el = (step << 1) + sub_id;
            const bool active_e = (el < tile_n);
            const int e = e0 + el;

            if (!hi_gm) {
#pragma unroll
              for (int c = 0; c < 3; ++c) {
                s_qg[(sub_id * 3 + c) * 8 + lane8] = qg_p[p][c];
              }
            }
            __syncwarp();

            const T sie = active_e ? s_arr[e] : T(0);
            const T kv_mk = (active_e && !hi_gm) ? (sh_k0[el * kMaxFastQk + lane8] - kbar_m) : T(0);
            const T vex = active_e ? sh_v0[el * kMaxFastV + sub_lane] : T(0);
            const T vex_mo = vex - o_row_r;
            T* o_e = og_ptr + static_cast<std::size_t>(p) * v_step_stride;
            T ir_add = T(0);

#pragma unroll
            for (int c = 0; c < 3; ++c) {
              const T my_qg = qg_p[p][c];
              const T dst_old = dst_p[p][c];
              const T bj = active_e ? s_tsc[c * (2 * JTile) + el] : T(0);
              const T cqi = active_e ? s_tsc[c * (2 * JTile) + JTile + el] : T(0);
              const T ac = active_e ? s_ac[c * JTile + el] : T(0);

              // Paired 8-lane dot reduction: lo8 computes `cqd`, hi8 computes `p_qg_ke`, then 1 XOR(8) swap!
              const T kg_or_kv =
                  hi_gm ? (active_e ? sh_k1[(c * JTile + el) * kMaxFastQk + lane8] : T(0))
                        : kv_mk;
              T pv = my_qg * kg_or_kv;
              pv += __shfl_xor_sync(kFullMask, pv, 4);
              pv += __shfl_xor_sync(kFullMask, pv, 2);
              pv += __shfl_xor_sync(kFullMask, pv, 1);
              const T other = __shfl_xor_sync(kFullMask, pv, 8);
              const T cqd = hi_gm ? other : pv;
              const T p_qg_ke = other;

              const T* qgs = s_qg + (sub_id * 3 + c) * 8;
              T qv[8];
              if constexpr (std::is_same_v<T, float>) {
                const float4 q0 = *reinterpret_cast<const float4*>(qgs);
                const float4 q1 = *reinterpret_cast<const float4*>(qgs + 4);
                qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w;
                qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
              } else {
                const double2* q2 = reinterpret_cast<const double2*>(qgs);
                const double2 a0 = q2[0], a1 = q2[1], a2 = q2[2], a3 = q2[3];
                qv[0] = a0.x; qv[1] = a0.y; qv[2] = a1.x; qv[3] = a1.y;
                qv[4] = a2.x; qv[5] = a2.y; qv[6] = a3.x; qv[7] = a3.y;
              }

              if (active_e) {
                T m_acc = T(0);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  const int m0 = k << 1;
                  const int m1 = m0 + 1;
                  g_loc[k] = af_fma(hi_gm ? qv[m1] : qv[m0], my_qg, g_loc[k]);
                  m_acc = af_fma(qv[m0], m_cov_r[m0], m_acc);
                  m_acc = af_fma(qv[m1], m_cov_r[m1], m_acc);
                }
                const T s_sm = sie * bj;
                const T veg = sh_v1[(c * JTile + el) * kMaxFastV + sub_lane];
                o_e[static_cast<std::size_t>(c) * static_cast<std::size_t>(v_pl_stride)] =
                    (dst_old + af_fma(s_sm, vex_mo, sie * veg)) + m_acc;
                ac_v_r[c] = af_fma(sie * ac, vex, ac_v_r[c]);
                T cd = cqd + (T(1) - sie) * bj;
                if (e == i) cd += ac;
                lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
                if (!hi_gm) {
                  u_loc = af_fma(s_sm, my_qg, u_loc);
                }
                if (sub_lane == 0) {
                  const T bii_c = s_meta[3 + c];
                  T ac_bii = ac * (-s_ii * bii_c);
                  if (e == i) ac_bii = af_fma(ac, bii_c, ac_bii);
                  ir_add += T(2) * p_qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) +
                            ac * ac + T(2) * ac * cqi + T(2) * ac_bii;
                }
              }
            }
            if (active_e && sub_lane == 0) {
              ir_arr[e] += ir_add;
            }
          }

          qg_ptr += static_cast<std::size_t>(kPrefE) * q_step_stride;
          og_ptr += static_cast<std::size_t>(kPrefE) * v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
      __syncwarp();
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        ac_v_r[c] += __shfl_xor_sync(kFullMask, ac_v_r[c], 16);
        if (sub_id == 0) {
          a_base[static_cast<std::size_t>(1 + 3 * i + c) * v_pl_stride +
                 static_cast<std::size_t>(sub_lane)] += ac_v_r[c];
        }
      }
    }
  } else {
#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr)
            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;

    T mean_bi = T(0);
    T bii = T(0);
    T qgi_kbar = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_bi = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_bi);
        }
        mean_bi = warp_sum_af<T>(mean_bi);
      }
      if (lane < qk_dim) {
        qgi_s[lane] = af_ldg(q_base + static_cast<std::size_t>(1 + 3 * i + c) * d_qk +
                             static_cast<std::size_t>(lane));
      }
    }
    __syncwarp();
    if (active_i) {
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (m < qk_dim) {
          bii = af_fma(qix_s[m], af_ldg(kig + m), bii);
          qgi_kbar = af_fma(qgi_s[m], k_bar[m], qgi_kbar);
        }
      }
    }

    T ac_v_r = T(0);
    const T* qg_ptr = active_i
                          ? (q_base + static_cast<std::size_t>(1 + c + 3 * sub_id) * d_qk +
                             static_cast<std::size_t>(sub_lane))
                          : nullptr;
    T* og_ptr = active_i
                    ? (a_base + static_cast<std::size_t>(1 + c + 3 * sub_id) * d_v +
                       static_cast<std::size_t>(sub_lane))
                    : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + ko);
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        const std::size_t vo = static_cast<std::size_t>((e0 + tl) * d_v + d);
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kMaxFastV + d] = af_ldg(v_gradc_b + vo);
      }
      __syncthreads();

      if (active_i) {
        const int n_steps = (tile_n + 1) >> 1;
#pragma unroll 1
        for (int step = 0; step < n_steps; ++step) {
          const int el = (step << 1) + sub_id;
          const bool active_e = (el < tile_n);
          const int e = e0 + el;

          const T my_qg = (active_e && sub_lane < qk_dim) ? af_ldg(qg_ptr) : T(0);
          const T dst_old = (active_e && sub_lane < v_dim) ? *og_ptr : T(0);
          const T bi = (active_e && b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
          T bj = (active_e && b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);

          const T* kex = sh_k0 + el * kMaxFastQk;
          const T* keg = sh_k1 + el * kMaxFastQk;
          T qg_ke = T(0);
          T cqd = T(0);
          T cqi = -qgi_kbar;
          T m_acc = T(0);

          const int qk2 = qk_dim * qk_dim;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int mn = sub_lane + k * 16;
            const int gm = (mn < qk2) ? (mn / qk_dim) : 0;
            const int gn = (mn < qk2) ? (mn % qk_dim) : 0;
            const T qg_gm = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | gm);
            const T qg_gn = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | gn);
            if (active_e && mn < qk2) {
              g_loc[k] = af_fma(qg_gm, qg_gn, g_loc[k]);
            }
          }
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            const T qgm = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | m);
            if (active_e && m < qk_dim) {
              const T kvm = kex[m], kgm = keg[m];
              bj = af_fma(qix_s[m], kgm, bj);
              qg_ke = af_fma(qgm, kgm, qg_ke);
              cqd = af_fma(qgm, kvm - k_bar[m], cqd);
              cqi = af_fma(qgi_s[m], kvm, cqi);
              m_acc = af_fma(qgm, m_cov_r[m], m_acc);
            }
          }

          if (active_e) {
            const T sie = s_arr[e];
            const T ac = bi - mean_bi;
            const T s_sm = sie * bj;

            if (sub_lane < v_dim) {
              const T vex = sh_v0[el * kMaxFastV + sub_lane];
              const T veg = sh_v1[el * kMaxFastV + sub_lane];
              *og_ptr = (dst_old + af_fma(s_sm, vex - o_row_r, sie * veg)) + m_acc;
              ac_v_r = af_fma(sie * ac, vex, ac_v_r);
              T cd = cqd + (T(1) - sie) * bj;
              if (e == i) cd += ac;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
            }
            if (sub_lane < qk_dim) {
              u_loc = af_fma(s_sm, my_qg, u_loc);
            }
            if (sub_lane == 0) {
              T ac_bii = ac * (-s_ii * bii);
              if (e == i) ac_bii = af_fma(ac, bii, ac_bii);
              ir_arr[e] += T(2) * qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) +
                           ac * ac + T(2) * ac * cqi + T(2) * ac_bii;
            }
          }

          qg_ptr += q_step_stride;
          og_ptr += v_step_stride;
        }
      }
      __syncthreads();
    }

    if (active_i) {
      __syncwarp();
      ac_v_r += __shfl_xor_sync(kFullMask, ac_v_r, 16);
      if (sub_id == 0 && sub_lane < v_dim) {
        a_base[static_cast<std::size_t>(1 + 3 * i + c) * d_v +
               static_cast<std::size_t>(sub_lane)] += ac_v_r;
      }
    }
  }
  }

  if (active_i) {
    u_loc += __shfl_xor_sync(kFullMask, u_loc, 16);
    if (sub_id == 0 && sub_lane < qk_dim) {
      u_bar[sub_lane] = u_loc;
    }
    const int qk2 = qk_dim * qk_dim;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const T g_sum = g_loc[k] + __shfl_xor_sync(kFullMask, g_loc[k], 16);
      const int mn = sub_lane + k * 16;
      if (sub_id == 0 && mn < qk2) {
        g_cov[mn] = g_sum;
      }
    }
  }
  __syncwarp();

  if (active_i && lane < qk_dim) {
    const T qil_m = af_ldg(q_base + (3 * ne_sz + 1) * q_pl_stride + static_cast<std::size_t>(lane));
    T gk = T(0);
    for (int n = 0; n < qk_dim; ++n) {
      gk = af_fma(g_cov[lane * qk_dim + n], k_bar[n], gk);
    }
    c_coeff[lane] = qil_m - T(2) * gk - T(2) * u_bar[lane];
  }
  __syncwarp();

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += JTile) {
    const int tile_n = (j0 + JTile <= ne) ? JTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < (JTile / 16); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 3;
        const int m = idx & 7;
        if (tl < tile_n) {
          sh_k0[tl * kMaxFastQk + m] =
              af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] =
            af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      T g_k2 = T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          T gk = T(0);
#pragma unroll
          for (int n = 0; n < kMaxFastQk; ++n) {
            if (ExactQk8V16 || n < qk_dim) {
              gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
            }
          }
          g_k2 = af_fma(kjx[m], gk, g_k2);
        }
      }
      ir_arr[j] += g_k2;
    }
    __syncthreads();
  }

  if (active_i) {
    T mean_ir = T(0);
    for (int j = lane; j < ne; j += 32) {
      mean_ir = af_fma(s_arr[j], ir_arr[j], mean_ir);
    }
    mean_ir = warp_sum_af<T>(mean_ir);
    for (int j = lane; j < ne; j += 32) {
      ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
    }
  }
  __syncwarp();

  T lap_acc = lap_vgrad_r;
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += JTile) {
    const int tile_n = (j0 + JTile <= ne) ? JTile : (ne - j0);
    if constexpr (ExactQk8V16) {
#pragma unroll
      for (int u = 0; u < (JTile / 8); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
          sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        const std::size_t vo = static_cast<std::size_t>((j0 + tl) * d_v + d);
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kMaxFastV + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();

    if (active_i && (ExactQk8V16 || sub_lane < v_dim)) {
      for (int el = sub_id; el < tile_n; el += 2) {
        const int j = j0 + el;
        lap_acc = af_fma(ir_arr[j], sh_v0[el * kMaxFastV + sub_lane], lap_acc);
        lap_acc = af_fma(s_arr[j], sh_v1[el * kMaxFastV + sub_lane], lap_acc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lap_acc += __shfl_xor_sync(kFullMask, lap_acc, 16);
    if (sub_id == 0 && (ExactQk8V16 || sub_lane < v_dim)) {
      T tot = a_base[(3 * ne_sz + 1) * v_pl_stride + static_cast<std::size_t>(sub_lane)] + lap_acc;
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (ExactQk8V16 || m < qk_dim) {
          tot = af_fma(c_coeff[m], m_cov_r[m], tot);
        }
      }
      a_base[(3 * ne_sz + 1) * v_pl_stride + static_cast<std::size_t>(sub_lane)] = tot;
    }
  }
}

// Fallback general-shape Factored Dense-Q Attention Jet on token-major `q_tm`, `a_tm`:
template <typename T>
__global__ void factored_dense_q_bias_attention_jet_tm_general_kernel(std::size_t b0,
                                                                      std::size_t B_sub,
                                                                      std::size_t ne,
                                                                      std::size_t H,
                                                                      std::size_t qk_dim,
                                                                      std::size_t v_dim,
                                                                      const T* __restrict__ q_tm,
                                                                      ConstDeviceJetView<T> k_5p,
                                                                      ConstDeviceJetView<T> v_5p,
                                                                      const T* __restrict__ b_hm_all,
                                                                      std::size_t h_tot,
                                                                      std::size_t bias_col0,
                                                                      T* __restrict__ a_tm,
                                                                      std::size_t warp_stride,
                                                                      T* __restrict__ saved_probs = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H) return;
  const std::size_t b = b0 + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kAttnWarpsPerCta +
                        static_cast<std::size_t>(wid);
  if (i >= ne) return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;
  const std::size_t n_pl = 3 * ne + 2;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* bj_cur = s_arr + ne;
  T* ir_arr = bj_cur + ne;
  T* o_row = ir_arr + ne;
  T* k_bar = o_row + v_dim;
  T* m_cov = k_bar + qk_dim;
  T* g_cov = m_cov + qk_dim * v_dim;
  T* u_bar = g_cov + qk_dim * qk_dim;
  T* c_coeff = u_bar + qk_dim;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* q_base = q_tm + ((b * ne + i) * n_pl) * d_qk + qh0;
  T* a_base = a_tm + ((b * ne + i) * n_pl) * d_v + vh0;
  const T* qix = q_base;
  const T* qil = q_base + (3 * ne + 1) * d_qk;

  T max_z = af_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    T z = (b_hm != nullptr) ? b_hm[0 * nn + i * ne + j] : T(0);
    T ir0 = (b_hm != nullptr) ? b_hm[7 * nn + i * ne + j] : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = af_fma(qix[m], kjx[m], z);
      ir0 = af_fma(qix[m], kjl[m], ir0);
    }
    s_arr[j] = z;
    ir_arr[j] = ir0;
    if (z > max_z) max_z = z;
  }
  max_z = warp_max_af<T>(max_z);
  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = af_exp(s_arr[j] - max_z);
    s_arr[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_af<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    s_arr[j] *= inv_s;
    if (saved_probs) saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
  }
  __syncwarp();

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    o_row[d] = acc;
    a_base[d] += acc;
  }
  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j], k_5p.val_ptr(b)[j * d_qk + qh0 + m], acc);
    }
    k_bar[m] = acc;
    u_bar[m] = T(0);
  }
  for (std::size_t mn = static_cast<std::size_t>(lane); mn < qk_dim * qk_dim; mn += 32) {
    g_cov[mn] = T(0);
  }
  __syncwarp();

  for (std::size_t md = static_cast<std::size_t>(lane); md < qk_dim * v_dim; md += 32) {
    const std::size_t m = md / v_dim;
    const std::size_t d = md % v_dim;
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(s_arr[j] * k_5p.val_ptr(b)[j * d_qk + qh0 + m],
                   v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
    }
    m_cov[md] = acc - k_bar[m] * o_row[d];
  }
  __syncwarp();

  const T s_ii = s_arr[i];
  T* l_dst = a_base + (3 * ne + 1) * d_v;

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne) : nullptr;
    const T* b_dj = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne) : nullptr;
    T mean_bi = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T bi = (b_di != nullptr) ? b_di[j] : T(0);
      T bj = (b_dj != nullptr) ? b_dj[j] : T(0);
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      for (std::size_t m = 0; m < qk_dim; ++m) bj = af_fma(qix[m], kjg[m], bj);
      bj_cur[j] = bj;
      mean_bi = af_fma(s_arr[j], bi, mean_bi);
    }
    mean_bi = warp_sum_af<T>(mean_bi);
    __syncwarp();
    const T bii = bj_cur[i];
    const T* qgi = q_base + (1 + 3 * i + static_cast<std::size_t>(c)) * d_qk;
    T qgi_kbar = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) qgi_kbar = af_fma(qgi[m], k_bar[m], qgi_kbar);

    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const std::size_t ec = 3 * j + static_cast<std::size_t>(c);
      const T* qgj = q_base + (1 + ec) * d_qk;
      const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T qg_kj = T(0), cqd = T(0), cqi = -qgi_kbar;
      for (std::size_t m = 0; m < qk_dim; ++m) {
        qg_kj = af_fma(qgj[m], kjg[m], qg_kj);
        cqd = af_fma(qgj[m], kjx[m] - k_bar[m], cqd);
        cqi = af_fma(qgi[m], kjx[m], cqi);
      }
      const T bj = bj_cur[j];
      const T ac = ((b_di != nullptr) ? b_di[j] : T(0)) - mean_bi;
      T ac_bii = ac * (-s_ii * bii);
      if (j == i) ac_bii = af_fma(ac, bii, ac_bii);
      ir_arr[j] += T(2) * qg_kj + T(2) * bj * cqd + (T(1) - T(2) * s_arr[j]) * bj * bj +
                   ac * ac + T(2) * ac * cqi + T(2) * ac_bii;
    }

    for (std::size_t e = 0; e < ne; ++e) {
      const std::size_t ec = 3 * e + static_cast<std::size_t>(c);
      const T sie = s_arr[e];
      const T bj = bj_cur[e];
      const T s_sm = sie * bj;
      const T* qge = q_base + (1 + ec) * d_qk;
      const T* vex = v_5p.val_ptr(b) + e * d_v + vh0;
      const T* veg = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + e * d_v + vh0;
      const T* kex = k_5p.val_ptr(b) + e * d_qk + qh0;
      T cqd = T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) cqd = af_fma(qge[m], kex[m] - k_bar[m], cqd);
      T* dst = a_base + (1 + ec) * d_v;
      for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
        T acc = dst[d] + af_fma(s_sm, vex[d] - o_row[d], sie * veg[d]);
        for (std::size_t m = 0; m < qk_dim; ++m) acc = af_fma(qge[m], m_cov[m * v_dim + d], acc);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const T ac_j = ((b_di != nullptr) ? b_di[j] : T(0)) - mean_bi;
            acc = af_fma(s_arr[j] * ac_j, v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = cqd + (T(1) - sie) * bj;
        if (e == i) cd += ((b_di != nullptr) ? b_di[i] : T(0)) - mean_bi;
        l_dst[d] = af_fma(T(2) * sie * cd, veg[d], l_dst[d]);
      }
      for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
        u_bar[m] = af_fma(s_sm, qge[m], u_bar[m]);
      }
      for (std::size_t mn = static_cast<std::size_t>(lane); mn < qk_dim * qk_dim; mn += 32) {
        g_cov[mn] = af_fma(qge[mn / qk_dim], qge[mn % qk_dim], g_cov[mn]);
      }
    }
    __syncwarp();
  }

  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T gk = T(0);
    for (std::size_t n = 0; n < qk_dim; ++n) gk = af_fma(g_cov[m * qk_dim + n], k_bar[n], gk);
    c_coeff[m] = qil[m] - T(2) * gk - T(2) * u_bar[m];
  }
  __syncwarp();

  T mean_ir = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    T g_k2 = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      T gk = T(0);
      for (std::size_t n = 0; n < qk_dim; ++n) gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
      g_k2 = af_fma(kjx[m], gk, g_k2);
    }
    const T ir = ir_arr[j] + g_k2;
    ir_arr[j] = ir;
    mean_ir = af_fma(s_arr[j], ir, mean_ir);
  }
  mean_ir = warp_sum_af<T>(mean_ir);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
  }
  __syncwarp();

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = l_dst[d];
    for (std::size_t m = 0; m < qk_dim; ++m) acc = af_fma(c_coeff[m], m_cov[m * v_dim + d], acc);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = af_fma(ir_arr[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
      acc = af_fma(s_arr[j], v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
    }
    l_dst[d] = acc;
  }
}

// In-place RMSNorm Jet on token-major `a_tm[B_c, ne, D+2, C]` (linear contiguous streaming per warp!):
template <typename T, int kMaxPerLane>
__global__ void rmsnorm_jet_tm_kernel(std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t D,
                                      std::size_t C,
                                      const T* __restrict__ scale,
                                      T* __restrict__ a_tm,
                                      T* __restrict__ saved_pre = nullptr,
                                      T* __restrict__ saved_post = nullptr) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t n_pl = D + 2;
  const T inv_c = T(1) / static_cast<T>(C);
  constexpr T kEps = static_cast<T>(1e-5);

  T* base = a_tm + warp_id * n_pl * C;
  T* x_ptr = base;
  T* lx_ptr = base + (D + 1) * C;

  if constexpr (kMaxPerLane > 0) {
    T yu_reg[kMaxPerLane];
    T ly_reg[kMaxPerLane];
    T sc_reg[kMaxPerLane];

    T ms = T(0);
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        const T xv = x_ptr[c];
        if (saved_pre) saved_pre[warp_id * C + c] = xv;
        yu_reg[idx] = xv;
        sc_reg[idx] = scale[c];
        ms = af_fma(xv, xv, ms);
      } else {
        yu_reg[idx] = T(0);
        sc_reg[idx] = T(0);
      }
    }
    const T s = af_rsqrt(warp_sum_af<T>(ms) * inv_c + kEps);

    T beta_acc = T(0);
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        yu_reg[idx] *= s;
        const T lxc = lx_ptr[c];
        ly_reg[idx] = lxc;
        const T ox = sc_reg[idx] * yu_reg[idx];
        x_ptr[c] = ox;
        if (saved_post) saved_post[warp_id * C + c] = ox;
        beta_acc = af_fma(yu_reg[idx], lxc, beta_acc);
      } else {
        ly_reg[idx] = T(0);
      }
    }
    const T beta = warp_sum_af<T>(beta_acc) * inv_c;
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      ly_reg[idx] = s * (ly_reg[idx] - yu_reg[idx] * beta);
    }

    T sum_quad = T(0);
    const T s2 = s * s;
    for (std::size_t k = 0; k < D; ++k) {
      T* gk = base + (1 + k) * C;
      T g_reg[kMaxPerLane];
      T a_loc = T(0), g2_loc = T(0);
#pragma unroll
      for (int idx = 0; idx < kMaxPerLane; ++idx) {
        const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          const T g = gk[c];
          g_reg[idx] = g;
          a_loc = af_fma(yu_reg[idx], g, a_loc);
          g2_loc = af_fma(g, g, g2_loc);
        } else {
          g_reg[idx] = T(0);
        }
      }
      const T alpha = warp_sum_af<T>(a_loc) * inv_c;
      const T g2 = warp_sum_af<T>(g2_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - g2;
      const T neg_2s2_a = T(-2) * s2 * alpha;
#pragma unroll
      for (int idx = 0; idx < kMaxPerLane; ++idx) {
        const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          gk[c] = sc_reg[idx] * s * (g_reg[idx] - yu_reg[idx] * alpha);
          ly_reg[idx] = af_fma(neg_2s2_a, g_reg[idx], ly_reg[idx]);
        }
      }
    }

#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        lx_ptr[c] = sc_reg[idx] * af_fma(s2 * sum_quad, yu_reg[idx], ly_reg[idx]);
      }
    }
  } else {
    T ms = T(0);
    for (std::size_t c = lane; c < C; c += 32) {
      const T xv = x_ptr[c];
      if (saved_pre) saved_pre[warp_id * C + c] = xv;
      ms = af_fma(xv, xv, ms);
    }
    const T s = af_rsqrt(warp_sum_af<T>(ms) * inv_c + kEps);
    T beta_acc = T(0);
    for (std::size_t c = lane; c < C; c += 32) {
      const T yu = x_ptr[c] * s;
      beta_acc = af_fma(yu, lx_ptr[c], beta_acc);
    }
    const T beta = warp_sum_af<T>(beta_acc) * inv_c;
    // Save unscaled `yu` temporarily or compute from `x_ptr` before overwriting:
    T sum_quad = T(0);
    const T s2 = s * s;
    for (std::size_t c = lane; c < C; c += 32) {
      const T yu = x_ptr[c] * s;
      lx_ptr[c] = s * (lx_ptr[c] - yu * beta);
    }
    for (std::size_t k = 0; k < D; ++k) {
      T* gk = base + (1 + k) * C;
      T a_loc = T(0), g2_loc = T(0);
      for (std::size_t c = lane; c < C; c += 32) {
        const T yu = x_ptr[c] * s;
        const T g = gk[c];
        a_loc = af_fma(yu, g, a_loc);
        g2_loc = af_fma(g, g, g2_loc);
      }
      const T alpha = warp_sum_af<T>(a_loc) * inv_c;
      const T g2 = warp_sum_af<T>(g2_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - g2;
      for (std::size_t c = lane; c < C; c += 32) {
        const T yu = x_ptr[c] * s;
        const T g = gk[c];
        gk[c] = scale[c] * s * (g - yu * alpha);
        lx_ptr[c] = af_fma(T(-2) * s2 * alpha, g, lx_ptr[c]);
      }
    }
    for (std::size_t c = lane; c < C; c += 32) {
      const T yu = x_ptr[c] * s;
      const T ox = scale[c] * yu;
      x_ptr[c] = ox;
      if (saved_post) saved_post[warp_id * C + c] = ox;
      lx_ptr[c] = scale[c] * af_fma(s2 * sum_quad, yu, lx_ptr[c]);
    }
  }
}

// Fused `a_tm = rmsnorm_jet(a_tm + tanh_jet(ha_tm + sparse(hg_5p) + bias))` on token-major `a_tm`:
// Lets cuBLAS execute `ha_tm = a_tm @ W_aa` at peak SIMT/DMMA throughput while fusing tanh_res + RMSNorm
// in ONE contiguous linear pass (cutting 45.8 GB R+W traffic per dense layer)!
template <typename T, int kPerLane, bool UseNorm>
__global__ void fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel(std::size_t B_c,
                                                                std::size_t ne,
                                                                std::size_t D,
                                                                std::size_t C,
                                                                ConstDeviceJetView<T> hg_5p,
                                                                const T* __restrict__ bias_opt,
                                                                const T* __restrict__ ha_tm,
                                                                const T* __restrict__ norm_scale,
                                                                T* __restrict__ a_tm,
                                                                T* __restrict__ saved_attended = nullptr,
                                                                T* __restrict__ saved_tanh = nullptr,
                                                                T* __restrict__ saved_pre = nullptr,
                                                                T* __restrict__ saved_post = nullptr) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t b = warp_id / ne;
  const std::size_t i = warp_id % ne;
  const std::size_t n_pl = D + 2;
  const T inv_c = T(1) / static_cast<T>(C);
  constexpr T kEps = static_cast<T>(1e-5);

  const T* ha_base = ha_tm + warp_id * n_pl * C;
  T* a_base = a_tm + warp_id * n_pl * C;
  const std::size_t hg_off = i * C;

  T sc_reg[kPerLane];
  T dt_reg[kPerLane];
  T d2t_reg[kPerLane];
  T yu_reg[kPerLane];
  T g_norm2[kPerLane];
  T ly_acc[kPerLane];

  T ms = T(0);
#pragma unroll
  for (int p = 0; p < kPerLane; ++p) {
    const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
    g_norm2[p] = T(0);
    ly_acc[p] = T(0);
    if (c < C) {
      sc_reg[p] = (UseNorm && norm_scale != nullptr) ? norm_scale[c] : T(1);
      const T zv = ha_base[c] + hg_5p.val_ptr(b)[hg_off + c] +
                   (bias_opt != nullptr ? bias_opt[c] : T(0));
      const T tv = af_tanh(zv);
      if (saved_tanh) saved_tanh[warp_id * C + c] = tv;
      const T dt = T(1) - tv * tv;
      dt_reg[p] = dt;
      d2t_reg[p] = T(-2) * tv * dt;
      const T av = a_base[c];
      if (saved_attended) saved_attended[warp_id * C + c] = av;
      const T anew = av + tv;
      if (saved_pre) saved_pre[warp_id * C + c] = anew;
      yu_reg[p] = anew;
      if constexpr (UseNorm) {
        ms = af_fma(anew, anew, ms);
      } else {
        a_base[c] = anew;
        if (saved_post) saved_post[warp_id * C + c] = anew;
      }
    } else {
      sc_reg[p] = T(0);
      dt_reg[p] = T(0);
      d2t_reg[p] = T(0);
      yu_reg[p] = T(0);
    }
  }

  T s = T(1), s2 = T(1);
  if constexpr (UseNorm) {
    s = af_rsqrt(warp_sum_af<T>(ms) * inv_c + kEps);
    s2 = s * s;
#pragma unroll
    for (int p = 0; p < kPerLane; ++p) {
      const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
      yu_reg[p] *= s;
      if (c < C) {
        const T ox = sc_reg[p] * yu_reg[p];
        a_base[c] = ox;
        if (saved_post) saved_post[warp_id * C + c] = ox;
      }
    }
  }

  T hg_g[3][kPerLane];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const T* hga = hg_5p.grad_ptr(b, static_cast<std::size_t>(a)) + hg_off;
#pragma unroll
    for (int p = 0; p < kPerLane; ++p) {
      const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
      hg_g[a][p] = (c < C) ? hga[c] : T(0);
    }
  }

  const std::size_t ec_i0 = 3 * i;
  T sum_quad = T(0);

#pragma unroll 1
  for (std::size_t ec = 0; ec < D; ++ec) {
    const T* ha_row = ha_base + (1 + ec) * C;
    T* a_row = a_base + (1 + ec) * C;
    T gn[kPerLane];
    T a_loc = T(0), g2_loc = T(0);
#pragma unroll
    for (int p = 0; p < kPerLane; ++p) {
      const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        T zg = ha_row[c];
        if (ec == ec_i0) zg += hg_g[0][p];
        else if (ec == ec_i0 + 1) zg += hg_g[1][p];
        else if (ec == ec_i0 + 2) zg += hg_g[2][p];
        g_norm2[p] = af_fma(zg, zg, g_norm2[p]);
        const T g = af_fma(dt_reg[p], zg, a_row[c]);
        gn[p] = g;
        if constexpr (UseNorm) {
          a_loc = af_fma(yu_reg[p], g, a_loc);
          g2_loc = af_fma(g, g, g2_loc);
        } else {
          a_row[c] = g;
        }
      } else {
        gn[p] = T(0);
      }
    }

    if constexpr (UseNorm) {
      const T alpha = warp_sum_af<T>(a_loc) * inv_c;
      const T g2 = warp_sum_af<T>(g2_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - g2;
      const T neg_2s2_a = T(-2) * s2 * alpha;
#pragma unroll
      for (int p = 0; p < kPerLane; ++p) {
        const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          a_row[c] = sc_reg[p] * s * (gn[p] - yu_reg[p] * alpha);
          ly_acc[p] = af_fma(neg_2s2_a, gn[p], ly_acc[p]);
        }
      }
    }
  }

  const T* ha_lap = ha_base + (D + 1) * C;
  T* a_lap = a_base + (D + 1) * C;
  T anew_lap[kPerLane];
  T beta_acc = T(0);
#pragma unroll
  for (int p = 0; p < kPerLane; ++p) {
    const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
    if (c < C) {
      const T zlap = ha_lap[c] + hg_5p.lap_ptr(b)[hg_off + c];
      const T al = a_lap[c] + af_fma(dt_reg[p], zlap, d2t_reg[p] * g_norm2[p]);
      anew_lap[p] = al;
      if constexpr (UseNorm) {
        beta_acc = af_fma(yu_reg[p], al, beta_acc);
      } else {
        a_lap[c] = al;
      }
    } else {
      anew_lap[p] = T(0);
    }
  }

  if constexpr (UseNorm) {
    const T beta = warp_sum_af<T>(beta_acc) * inv_c;
#pragma unroll
    for (int p = 0; p < kPerLane; ++p) {
      const std::size_t c = static_cast<std::size_t>(p) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        const T ly_tot = ly_acc[p] + s * (anew_lap[p] - yu_reg[p] * beta);
        a_lap[c] = sc_reg[p] * af_fma(s2 * sum_quad, yu_reg[p], ly_tot);
      }
    }
  }
}

// Vectorized `float2`/`double2` + 2-`ec` pipelined RMSNorm Jet for `C == 64` on token-major `a_tm`:
template <typename T>
__global__ void rmsnorm_jet_tm_c64_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t D,
                                          const T* __restrict__ scale,
                                          T* __restrict__ a_tm,
                                          T* __restrict__ saved_pre = nullptr,
                                          T* __restrict__ saved_post = nullptr) {
  using Vec2 = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t n_pl = D + 2;
  constexpr T kInvC = T(1) / T(64);
  constexpr T kEps = static_cast<T>(1e-5);

  Vec2* base_v = reinterpret_cast<Vec2*>(a_tm + warp_id * n_pl * 64);
  const std::size_t c0 = static_cast<std::size_t>(lane) * 2;
  const T sc0 = af_ldg(scale + c0);
  const T sc1 = af_ldg(scale + c0 + 1);

  const Vec2 xv = base_v[lane];
  if (saved_pre) {
    saved_pre[warp_id * 64 + c0] = xv.x;
    saved_pre[warp_id * 64 + c0 + 1] = xv.y;
  }
  const T ms = af_fma(xv.x, xv.x, xv.y * xv.y);
  const T s = af_rsqrt(warp_sum_af<T>(ms) * kInvC + kEps);
  const T s2 = s * s;

  const T yu0 = xv.x * s;
  const T yu1 = xv.y * s;
  Vec2 out_x;
  out_x.x = sc0 * yu0;
  out_x.y = sc1 * yu1;
  base_v[lane] = out_x;
  if (saved_post) {
    saved_post[warp_id * 64 + c0] = out_x.x;
    saved_post[warp_id * 64 + c0 + 1] = out_x.y;
  }

  const Vec2 lxv = base_v[(D + 1) * 32 + lane];
  const T beta = warp_sum_af<T>(af_fma(yu0, lxv.x, yu1 * lxv.y)) * kInvC;
  T ly0 = s * (lxv.x - yu0 * beta);
  T ly1 = s * (lxv.y - yu1 * beta);
  T sum_quad = T(0);

  std::size_t k = 0;
  for (; k + 1 < D; k += 2) {
    Vec2* g0_ptr = base_v + (1 + k) * 32 + lane;
    Vec2* g1_ptr = base_v + (2 + k) * 32 + lane;
    const Vec2 gv0 = *g0_ptr;
    const Vec2 gv1 = *g1_ptr;
    T a0 = af_fma(yu0, gv0.x, yu1 * gv0.y);
    T q0 = af_fma(gv0.x, gv0.x, gv0.y * gv0.y);
    T a1 = af_fma(yu0, gv1.x, yu1 * gv1.y);
    T q1 = af_fma(gv1.x, gv1.x, gv1.y * gv1.y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a0 += __shfl_xor_sync(kFullMask, a0, off);
      q0 += __shfl_xor_sync(kFullMask, q0, off);
      a1 += __shfl_xor_sync(kFullMask, a1, off);
      q1 += __shfl_xor_sync(kFullMask, q1, off);
    }
    const T alpha0 = a0 * kInvC, g2_0 = q0 * kInvC;
    const T alpha1 = a1 * kInvC, g2_1 = q1 * kInvC;
    sum_quad += (T(3) * alpha0 * alpha0 - g2_0) + (T(3) * alpha1 * alpha1 - g2_1);
    const T n2a0 = T(-2) * s2 * alpha0;
    const T n2a1 = T(-2) * s2 * alpha1;
    Vec2 w0, w1;
    w0.x = sc0 * s * (gv0.x - yu0 * alpha0);
    w0.y = sc1 * s * (gv0.y - yu1 * alpha0);
    w1.x = sc0 * s * (gv1.x - yu0 * alpha1);
    w1.y = sc1 * s * (gv1.y - yu1 * alpha1);
    *g0_ptr = w0;
    *g1_ptr = w1;
    ly0 = af_fma(n2a1, gv1.x, af_fma(n2a0, gv0.x, ly0));
    ly1 = af_fma(n2a1, gv1.y, af_fma(n2a0, gv0.y, ly1));
  }
  if (k < D) {
    Vec2* g0_ptr = base_v + (1 + k) * 32 + lane;
    const Vec2 gv0 = *g0_ptr;
    const T alpha0 = warp_sum_af<T>(af_fma(yu0, gv0.x, yu1 * gv0.y)) * kInvC;
    const T g2_0 = warp_sum_af<T>(af_fma(gv0.x, gv0.x, gv0.y * gv0.y)) * kInvC;
    sum_quad += T(3) * alpha0 * alpha0 - g2_0;
    const T n2a0 = T(-2) * s2 * alpha0;
    Vec2 w0;
    w0.x = sc0 * s * (gv0.x - yu0 * alpha0);
    w0.y = sc1 * s * (gv0.y - yu1 * alpha0);
    *g0_ptr = w0;
    ly0 = af_fma(n2a0, gv0.x, ly0);
    ly1 = af_fma(n2a0, gv0.y, ly1);
  }

  Vec2 out_l;
  out_l.x = sc0 * af_fma(s2 * sum_quad, yu0, ly0);
  out_l.y = sc1 * af_fma(s2 * sum_quad, yu1, ly1);
  base_v[(D + 1) * 32 + lane] = out_l;
}

// Single-pass FP32 fused `W_aa` GEMM (`[n_pl, 64] x [64, 64]`) + `tanh_res` + `RMSNorm` Jet for `C == 64`:
// Keeps `W_aa[64][64]` resident in SMEM ONCE per token `(b, i)`, streams `64`-plane tiles through a `4x8` FFMA
// tile in registers, and eliminates 100% of `ha_tm` HBM writes & re-reads (`~1.66x` faster than cuBLAS + norm)!
template <bool UseNorm, bool WriteSpinEc = false>
__global__ __launch_bounds__(128, 4)
void fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    const float* __restrict__ w_aa,
    ConstDeviceJetView<float> hg_5p,
    const float* __restrict__ bias_opt,
    const float* __restrict__ norm_scale,
    float* __restrict__ a_tm,
    float* __restrict__ a_spin_ec_out = nullptr,
    std::size_t ns0 = 0,
    float* __restrict__ saved_attended = nullptr,
    float* __restrict__ saved_tanh = nullptr,
    float* __restrict__ saved_pre = nullptr,
    float* __restrict__ saved_post = nullptr) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int tr = tid >> 3;  // 0..15
  const int tc = tid & 7;   // 0..7
  const int c0 = tc * 4;
  const int c1 = 32 + c0;

  const std::size_t b = tok / ne;
  const std::size_t i = tok % ne;
  const std::size_t n_pl = D + 2;
  constexpr float kInvC = 1.0f / 64.0f;
  constexpr float kEps = 1.0e-5f;

  __shared__ alignas(16) float s_W[64 * 64];
  __shared__ alignas(16) float s_A[64 * 68];
  __shared__ alignas(16) float s_gn2[16 * 64];
  __shared__ alignas(16) float s_ly[16 * 64];
  __shared__ float s_hg[4 * 64];  // [0..2]: grad0..2, [3]: lap
  __shared__ float s_dt[64];
  __shared__ float s_d2t[64];
  __shared__ float s_yu[64];
  __shared__ float s_sc[64];
  __shared__ float s_sq[16];
  __shared__ float s_tmp2[4];

  // 1. Load `W_aa[64, 64]` ONCE per token (alignment-agnostic `__ldg`) + init accumulators:
  for (int idx = tid; idx < 64 * 64; idx += 128) {
    s_W[idx] = __ldg(w_aa + idx);
  }
  for (int idx = tid; idx < 16 * 64; idx += 128) {
    s_gn2[idx] = 0.0f;
    if constexpr (UseNorm) s_ly[idx] = 0.0f;
  }
  if (tid < 16) s_sq[tid] = 0.0f;

  float* a_tok = a_tm + tok * n_pl * 64;
  float* dst_base = a_tok;
  std::size_t dst_pl_stride = 64;
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 64) : 0;
    dst_base = a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * 64;
    dst_pl_stride = ns_ch * 64;
  }

  // Load `hg_5p` (`grad0..2`, `lap`) + `a_tm[tok, 0, 0..63]` into SMEM:
  if (tid < 64) {
    const std::size_t hg_off = i * 64 + static_cast<std::size_t>(tid);
    const float av = a_tok[tid];
    s_A[tid] = av;
    if (saved_attended) saved_attended[tok * 64 + static_cast<std::size_t>(tid)] = av;
    s_hg[0 * 64 + tid] = __ldg(hg_5p.grad_ptr(b, 0) + hg_off);
    s_hg[1 * 64 + tid] = __ldg(hg_5p.grad_ptr(b, 1) + hg_off);
    s_hg[2 * 64 + tid] = __ldg(hg_5p.grad_ptr(b, 2) + hg_off);
    s_hg[3 * 64 + tid] = __ldg(hg_5p.lap_ptr(b) + hg_off);
  }
  __syncthreads();

  // 2. Plane `pl = 0` (Value plane): `ha0 = a0 @ W_aa`, `tanh`, `RMSNorm`:
  if (tid < 64) {
    float ha0 = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) {
      ha0 = fmaf(s_A[kk], s_W[kk * 64 + tid], ha0);
    }
    const float b_v = (bias_opt != nullptr) ? __ldg(bias_opt + tid) : 0.0f;
    const float zv = ha0 + __ldg(hg_5p.val_ptr(b) + i * 64 + static_cast<std::size_t>(tid)) + b_v;
    const float tv = tanhf(zv);
    if (saved_tanh) saved_tanh[tok * 64 + static_cast<std::size_t>(tid)] = tv;
    const float dt = 1.0f - tv * tv;
    const float d2t = -2.0f * tv * dt;
    s_dt[tid] = dt;
    s_d2t[tid] = d2t;
    const float yu = s_A[tid] + tv;
    if (saved_pre) saved_pre[tok * 64 + static_cast<std::size_t>(tid)] = yu;
    s_yu[tid] = yu;
    if constexpr (UseNorm) {
      const float sc = (norm_scale != nullptr) ? __ldg(norm_scale + tid) : 1.0f;
      s_sc[tid] = sc;
      const float ms_w = warp_sum_af<float>(yu * yu);
      if (lane == 0) s_tmp2[wid] = ms_w;
    } else {
      dst_base[tid] = yu;
      if (saved_post) saved_post[tok * 64 + static_cast<std::size_t>(tid)] = yu;
    }
  }
  __syncthreads();

  float s_val = 1.0f;
  float s2_val = 1.0f;
  if constexpr (UseNorm) {
    s_val = rsqrtf((s_tmp2[0] + s_tmp2[1]) * kInvC + kEps);
    s2_val = s_val * s_val;
    if (tid < 64) {
      const float yu_n = s_yu[tid] * s_val;
      const float ox = s_sc[tid] * yu_n;
      s_yu[tid] = yu_n;
      dst_base[tid] = ox;
      if (saved_post) saved_post[tok * 64 + static_cast<std::size_t>(tid)] = ox;
    }
    __syncthreads();
  }

  // Hoist `dt`, `yu`, `sc * s` for this thread's 8 columns into registers ONCE across all tiles:
  float dt_r[8];
  float yu_r[8];
  float sc_s_r[8];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    dt_r[u] = s_dt[c0 + u];
    dt_r[u + 4] = s_dt[c1 + u];
    if constexpr (UseNorm) {
      yu_r[u] = s_yu[c0 + u];
      yu_r[u + 4] = s_yu[c1 + u];
      sc_s_r[u] = s_sc[c0 + u] * s_val;
      sc_s_r[u + 4] = s_sc[c1 + u] * s_val;
    }
  }

  // 3. Stream ALL `D` gradient planes (`pl = 1..D`) in 64-plane tiles (`4x8` FFMA + fused epilogue):
  const std::size_t ec_i0 = 3 * i;
  const int r0 = tr * 4;
  float sq_local = 0.0f;

  for (std::size_t p0 = 0; p0 < D; p0 += 64) {
    const int cur_p = static_cast<int>((p0 + 64 <= D) ? 64 : (D - p0));
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int f4_idx = tid + u * 128;
      const int r = f4_idx >> 4;
      const int c4 = (f4_idx & 15) * 4;
      const float4 v =
          (r < cur_p) ? *reinterpret_cast<const float4*>(a_tok + (1 + p0 + r) * 64 + c4)
                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(s_A + r * 68 + c4) = v;
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
    }

#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) {
      const float a0 = s_A[(r0 + 0) * 68 + kk];
      const float a1 = s_A[(r0 + 1) * 68 + kk];
      const float a2 = s_A[(r0 + 2) * 68 + kk];
      const float a3 = s_A[(r0 + 3) * 68 + kk];
      const float4 w0 = *reinterpret_cast<const float4*>(s_W + kk * 64 + c0);
      const float4 w1 = *reinterpret_cast<const float4*>(s_W + kk * 64 + c1);
      const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        acc[0][c] = fmaf(a0, wv[c], acc[0][c]);
        acc[1][c] = fmaf(a1, wv[c], acc[1][c]);
        acc[2][c] = fmaf(a2, wv[c], acc[2][c]);
        acc[3][c] = fmaf(a3, wv[c], acc[3][c]);
      }
    }

    float gn2_t[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ly_t[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      const bool valid = (row < cur_p);
      const std::size_t ec = p0 + static_cast<std::size_t>(row);
      float gx[8];
      float al_loc = 0.0f;
      float q_loc = 0.0f;

      if (valid) {
        const float4 ao0 = *reinterpret_cast<const float4*>(s_A + row * 68 + c0);
        const float4 ao1 = *reinterpret_cast<const float4*>(s_A + row * 68 + c1);
        const float a_old[8] = {ao0.x, ao0.y, ao0.z, ao0.w, ao1.x, ao1.y, ao1.z, ao1.w};

        float zg[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) zg[c] = acc[r][c];
        if (ec >= ec_i0 && ec < ec_i0 + 3) {
          const int hg_row = static_cast<int>(ec - ec_i0) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            zg[u] += s_hg[hg_row + c0 + u];
            zg[u + 4] += s_hg[hg_row + c1 + u];
          }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          gn2_t[c] = fmaf(zg[c], zg[c], gn2_t[c]);
          gx[c] = fmaf(dt_r[c], zg[c], a_old[c]);
          if constexpr (UseNorm) {
            al_loc = fmaf(yu_r[c], gx[c], al_loc);
            q_loc = fmaf(gx[c], gx[c], q_loc);
          }
        }
      }

      if constexpr (UseNorm) {
        // Unconditional 8-lane row reduction across `tc = 0..7` (warp-convergent!):
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 4);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 4);
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 2);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 2);
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 1);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 1);
        if (valid) {
          const float alpha = al_loc * kInvC;
          const float g2 = q_loc * kInvC;
          if (tc == 0) sq_local += 3.0f * alpha * alpha - g2;
          const float n2a = -2.0f * s2_val * alpha;
          float ov[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            ov[c] = sc_s_r[c] * (gx[c] - yu_r[c] * alpha);
            ly_t[c] = fmaf(n2a, gx[c], ly_t[c]);
          }
          float* dst_row = dst_base + (1 + ec) * dst_pl_stride;
          *reinterpret_cast<float4*>(dst_row + c0) = make_float4(ov[0], ov[1], ov[2], ov[3]);
          *reinterpret_cast<float4*>(dst_row + c1) = make_float4(ov[4], ov[5], ov[6], ov[7]);
        }
      } else {
        if (valid) {
          float* dst_row = dst_base + (1 + ec) * dst_pl_stride;
          *reinterpret_cast<float4*>(dst_row + c0) = make_float4(gx[0], gx[1], gx[2], gx[3]);
          *reinterpret_cast<float4*>(dst_row + c1) = make_float4(gx[4], gx[5], gx[6], gx[7]);
        }
      }
    }

    // Accumulate tile's `gn2_t` & `ly_t` into per-`tr` SMEM slots (ZERO live regs across tiles!):
    float* g_dst = s_gn2 + tr * 64;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      g_dst[c0 + u] += gn2_t[u];
      g_dst[c1 + u] += gn2_t[u + 4];
    }
    if constexpr (UseNorm) {
      float* l_dst = s_ly + tr * 64;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        l_dst[c0 + u] += ly_t[u];
        l_dst[c1 + u] += ly_t[u + 4];
      }
    }
    __syncthreads();
  }

  // 4. Reduce `s_gn2`, `s_ly`, `sq_local` across `tr = 0..15` & finalize Plane `pl = D + 1` (Laplacian):
  if constexpr (UseNorm) {
    if (tc == 0) s_sq[tr] = sq_local;
  }
  if (tid < 64) {
    s_A[tid] = a_tok[(D + 1) * 64 + tid];
  }
  __syncthreads();

  if (tid < 64) {
    float gn2_tot = 0.0f;
    float ly_tot = 0.0f;
#pragma unroll
    for (int t_r = 0; t_r < 16; ++t_r) {
      gn2_tot += s_gn2[t_r * 64 + tid];
      if constexpr (UseNorm) ly_tot += s_ly[t_r * 64 + tid];
    }
    float hal = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) {
      hal = fmaf(s_A[kk], s_W[kk * 64 + tid], hal);
    }
    const float zl = hal + s_hg[3 * 64 + tid];
    const float al = s_A[tid] + fmaf(s_dt[tid], zl, s_d2t[tid] * gn2_tot);
    if constexpr (UseNorm) {
      const float yu = s_yu[tid];
      const float b_w = warp_sum_af<float>(yu * al);
      if (lane == 0) s_tmp2[wid] = b_w;
      // Save `al` and `ly_tot` in `s_dt`/`s_d2t` (free now!) across the 2-warp barrier:
      s_dt[tid] = al;
      s_d2t[tid] = ly_tot;
    } else {
      dst_base[(D + 1) * dst_pl_stride + tid] = al;
    }
  }
  if constexpr (UseNorm) {
    __syncthreads();
    if (tid < 64) {
      const float beta = (s_tmp2[0] + s_tmp2[1]) * kInvC;
      float sq_tot = 0.0f;
#pragma unroll
      for (int t_r = 0; t_r < 16; ++t_r) sq_tot += s_sq[t_r];
      const float yu = s_yu[tid];
      const float al = s_dt[tid];
      const float ly_tot = s_d2t[tid];
      dst_base[(D + 1) * dst_pl_stride + tid] =
          s_sc[tid] * fmaf(s2_val * sq_tot, yu, ly_tot + s_val * (al - yu * beta));
    }
  }
}

// Vectorized `float2`/`double2` + 2-`ec` pipelined fused `tanh_res + RMSNorm` Jet for `C == 64`:
// When `WriteSpinEc == true`, writes final output directly in spin-separated `ec`-major layout
// `a_spin_ec_out[ch][B_c, D+2, ns_ch, 64]` so Step 4 `orbital_lr` runs as a giant flat GEMM with ZERO transpose pass!
template <typename T, bool UseNorm, bool WriteSpinEc = false>
__global__ void fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    ConstDeviceJetView<T> hg_5p,
    const T* __restrict__ bias_opt,
    const T* __restrict__ ha_tm,
    const T* __restrict__ norm_scale,
    T* __restrict__ a_tm,
    T* __restrict__ a_spin_ec_out = nullptr,
    std::size_t ns0 = 0,
    T* __restrict__ saved_attended = nullptr,
    T* __restrict__ saved_tanh = nullptr,
    T* __restrict__ saved_pre = nullptr,
    T* __restrict__ saved_post = nullptr) {
  using Vec2 = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t b = warp_id / ne;
  const std::size_t i = warp_id % ne;
  const std::size_t n_pl = D + 2;
  constexpr T kInvC = T(1) / T(64);
  constexpr T kEps = static_cast<T>(1e-5);

  const Vec2* ha_v = reinterpret_cast<const Vec2*>(ha_tm + warp_id * n_pl * 64);
  Vec2* a_v = reinterpret_cast<Vec2*>(a_tm + warp_id * n_pl * 64);
  Vec2* dst_v = a_v;
  std::size_t dst_pl_stride = 32;
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 64) : 0;
    dst_v = reinterpret_cast<Vec2*>(a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * 64);
    dst_pl_stride = ns_ch * 32;
  }
  const std::size_t c0 = static_cast<std::size_t>(lane) * 2;
  const std::size_t hg_off = i * 64 + c0;

  const T sc0 = (UseNorm && norm_scale != nullptr) ? af_ldg(norm_scale + c0) : T(1);
  const T sc1 = (UseNorm && norm_scale != nullptr) ? af_ldg(norm_scale + c0 + 1) : T(1);
  const T b0 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0) : T(0);
  const T b1 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 1) : T(0);

  const Vec2 hav0 = ha_v[lane];
  const Vec2 av0 = a_v[lane];
  if (saved_attended) {
    saved_attended[warp_id * 64 + c0] = av0.x;
    saved_attended[warp_id * 64 + c0 + 1] = av0.y;
  }
  const T zv0 = hav0.x + af_ldg(hg_5p.val_ptr(b) + hg_off) + b0;
  const T zv1 = hav0.y + af_ldg(hg_5p.val_ptr(b) + hg_off + 1) + b1;
  const T tv0 = af_tanh(zv0);
  const T tv1 = af_tanh(zv1);
  if (saved_tanh) {
    saved_tanh[warp_id * 64 + c0] = tv0;
    saved_tanh[warp_id * 64 + c0 + 1] = tv1;
  }
  const T dt0 = T(1) - tv0 * tv0;
  const T dt1 = T(1) - tv1 * tv1;
  const T d2t0 = T(-2) * tv0 * dt0;
  const T d2t1 = T(-2) * tv1 * dt1;

  T yu0 = av0.x + tv0;
  T yu1 = av0.y + tv1;
  if (saved_pre) {
    saved_pre[warp_id * 64 + c0] = yu0;
    saved_pre[warp_id * 64 + c0 + 1] = yu1;
  }
  T s = T(1), s2 = T(1);
  if constexpr (UseNorm) {
    s = af_rsqrt(warp_sum_af<T>(af_fma(yu0, yu0, yu1 * yu1)) * kInvC + kEps);
    s2 = s * s;
    yu0 *= s;
    yu1 *= s;
    Vec2 out_x;
    out_x.x = sc0 * yu0;
    out_x.y = sc1 * yu1;
    dst_v[lane] = out_x;
    if (saved_post) {
      saved_post[warp_id * 64 + c0] = out_x.x;
      saved_post[warp_id * 64 + c0 + 1] = out_x.y;
    }
  } else {
    Vec2 out_x;
    out_x.x = yu0;
    out_x.y = yu1;
    dst_v[lane] = out_x;
    if (saved_post) {
      saved_post[warp_id * 64 + c0] = out_x.x;
      saved_post[warp_id * 64 + c0 + 1] = out_x.y;
    }
  }

  const T* hg_g0p = hg_5p.grad_ptr(b, 0) + hg_off;
  const T* hg_g1p = hg_5p.grad_ptr(b, 1) + hg_off;
  const T* hg_g2p = hg_5p.grad_ptr(b, 2) + hg_off;
  const T hgx0 = af_ldg(hg_g0p), hgy0 = af_ldg(hg_g0p + 1);
  const T hgx1 = af_ldg(hg_g1p), hgy1 = af_ldg(hg_g1p + 1);
  const T hgx2 = af_ldg(hg_g2p), hgy2 = af_ldg(hg_g2p + 1);

  const std::size_t ec_i0 = 3 * i;
  T g_norm2_0 = T(0), g_norm2_1 = T(0);
  T ly0 = T(0), ly1 = T(0);
  T sum_quad = T(0);

  std::size_t ec = 0;
  for (; ec + 1 < D; ec += 2) {
    const Vec2 ha0 = ha_v[(1 + ec) * 32 + lane];
    const Vec2 ha1 = ha_v[(2 + ec) * 32 + lane];
    const Vec2 ao0 = a_v[(1 + ec) * 32 + lane];
    const Vec2 ao1 = a_v[(2 + ec) * 32 + lane];

    T zg0x = ha0.x, zg0y = ha0.y;
    if (ec == ec_i0) { zg0x += hgx0; zg0y += hgy0; }
    else if (ec == ec_i0 + 1) { zg0x += hgx1; zg0y += hgy1; }
    else if (ec == ec_i0 + 2) { zg0x += hgx2; zg0y += hgy2; }
    T zg1x = ha1.x, zg1y = ha1.y;
    const std::size_t ec1 = ec + 1;
    if (ec1 == ec_i0) { zg1x += hgx0; zg1y += hgy0; }
    else if (ec1 == ec_i0 + 1) { zg1x += hgx1; zg1y += hgy1; }
    else if (ec1 == ec_i0 + 2) { zg1x += hgx2; zg1y += hgy2; }

    g_norm2_0 = af_fma(zg1x, zg1x, af_fma(zg0x, zg0x, g_norm2_0));
    g_norm2_1 = af_fma(zg1y, zg1y, af_fma(zg0y, zg0y, g_norm2_1));
    const T g0x = af_fma(dt0, zg0x, ao0.x);
    const T g0y = af_fma(dt1, zg0y, ao0.y);
    const T g1x = af_fma(dt0, zg1x, ao1.x);
    const T g1y = af_fma(dt1, zg1y, ao1.y);

    if constexpr (UseNorm) {
      T al0 = af_fma(yu0, g0x, yu1 * g0y);
      T q0 = af_fma(g0x, g0x, g0y * g0y);
      T al1 = af_fma(yu0, g1x, yu1 * g1y);
      T q1 = af_fma(g1x, g1x, g1y * g1y);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        al0 += __shfl_xor_sync(kFullMask, al0, off);
        q0 += __shfl_xor_sync(kFullMask, q0, off);
        al1 += __shfl_xor_sync(kFullMask, al1, off);
        q1 += __shfl_xor_sync(kFullMask, q1, off);
      }
      const T alpha0 = al0 * kInvC, g2_0 = q0 * kInvC;
      const T alpha1 = al1 * kInvC, g2_1 = q1 * kInvC;
      sum_quad += (T(3) * alpha0 * alpha0 - g2_0) + (T(3) * alpha1 * alpha1 - g2_1);
      const T n2a0 = T(-2) * s2 * alpha0;
      const T n2a1 = T(-2) * s2 * alpha1;
      Vec2 w0, w1;
      w0.x = sc0 * s * (g0x - yu0 * alpha0);
      w0.y = sc1 * s * (g0y - yu1 * alpha0);
      w1.x = sc0 * s * (g1x - yu0 * alpha1);
      w1.y = sc1 * s * (g1y - yu1 * alpha1);
      dst_v[(1 + ec) * dst_pl_stride + lane] = w0;
      dst_v[(2 + ec) * dst_pl_stride + lane] = w1;
      ly0 = af_fma(n2a1, g1x, af_fma(n2a0, g0x, ly0));
      ly1 = af_fma(n2a1, g1y, af_fma(n2a0, g0y, ly1));
    } else {
      Vec2 w0, w1;
      w0.x = g0x;
      w0.y = g0y;
      w1.x = g1x;
      w1.y = g1y;
      dst_v[(1 + ec) * dst_pl_stride + lane] = w0;
      dst_v[(2 + ec) * dst_pl_stride + lane] = w1;
    }
  }
  if (ec < D) {
    const Vec2 ha0 = ha_v[(1 + ec) * 32 + lane];
    const Vec2 ao0 = a_v[(1 + ec) * 32 + lane];
    T zg0x = ha0.x, zg0y = ha0.y;
    if (ec == ec_i0) { zg0x += hgx0; zg0y += hgy0; }
    else if (ec == ec_i0 + 1) { zg0x += hgx1; zg0y += hgy1; }
    else if (ec == ec_i0 + 2) { zg0x += hgx2; zg0y += hgy2; }
    g_norm2_0 = af_fma(zg0x, zg0x, g_norm2_0);
    g_norm2_1 = af_fma(zg0y, zg0y, g_norm2_1);
    const T g0x = af_fma(dt0, zg0x, ao0.x);
    const T g0y = af_fma(dt1, zg0y, ao0.y);
    if constexpr (UseNorm) {
      const T alpha0 = warp_sum_af<T>(af_fma(yu0, g0x, yu1 * g0y)) * kInvC;
      const T g2_0 = warp_sum_af<T>(af_fma(g0x, g0x, g0y * g0y)) * kInvC;
      sum_quad += T(3) * alpha0 * alpha0 - g2_0;
      const T n2a0 = T(-2) * s2 * alpha0;
      Vec2 w0;
      w0.x = sc0 * s * (g0x - yu0 * alpha0);
      w0.y = sc1 * s * (g0y - yu1 * alpha0);
      dst_v[(1 + ec) * dst_pl_stride + lane] = w0;
      ly0 = af_fma(n2a0, g0x, ly0);
      ly1 = af_fma(n2a0, g0y, ly1);
    } else {
      Vec2 w0;
      w0.x = g0x;
      w0.y = g0y;
      dst_v[(1 + ec) * dst_pl_stride + lane] = w0;
    }
  }

  const Vec2 hal = ha_v[(D + 1) * 32 + lane];
  const Vec2 aol = a_v[(D + 1) * 32 + lane];
  const T zl0 = hal.x + af_ldg(hg_5p.lap_ptr(b) + hg_off);
  const T zl1 = hal.y + af_ldg(hg_5p.lap_ptr(b) + hg_off + 1);
  const T al0 = aol.x + af_fma(dt0, zl0, d2t0 * g_norm2_0);
  const T al1 = aol.y + af_fma(dt1, zl1, d2t1 * g_norm2_1);
  if constexpr (UseNorm) {
    const T beta = warp_sum_af<T>(af_fma(yu0, al0, yu1 * al1)) * kInvC;
    Vec2 out_l;
    out_l.x = sc0 * af_fma(s2 * sum_quad, yu0, ly0 + s * (al0 - yu0 * beta));
    out_l.y = sc1 * af_fma(s2 * sum_quad, yu1, ly1 + s * (al1 - yu1 * beta));
    dst_v[(D + 1) * dst_pl_stride + lane] = out_l;
  } else {
    Vec2 out_l;
    out_l.x = al0;
    out_l.y = al1;
    dst_v[(D + 1) * dst_pl_stride + lane] = out_l;
  }
}

// Fallback `d_a > 64`: fused `a_tm += tanh_jet(ha_tm + hg_5p + bias)` (followed by `rmsnorm_jet_tm`):
template <typename T>
__global__ void fused_sparse_add_tanh_res_jet_tm_kernel(std::size_t B_c,
                                                        std::size_t ne,
                                                        std::size_t D,
                                                        std::size_t C,
                                                        ConstDeviceJetView<T> hg_5p,
                                                        const T* __restrict__ bias_opt,
                                                        const T* __restrict__ ha_tm,
                                                        T* __restrict__ a_tm,
                                                        T* __restrict__ saved_attended = nullptr,
                                                        T* __restrict__ saved_tanh = nullptr,
                                                        T* __restrict__ saved_pre = nullptr,
                                                        T* __restrict__ saved_post = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const std::size_t n_pl = D + 2;
  const std::size_t base_off = (b * ne + i) * n_pl * C + c;
  const std::size_t hg_off = i * C + c;

  const T zv = ha_tm[base_off] + hg_5p.val_ptr(b)[hg_off] +
               (bias_opt != nullptr ? bias_opt[c] : T(0));
  const T tv = af_tanh(zv);
  if (saved_tanh) saved_tanh[idx] = tv;
  const T dt = T(1) - tv * tv;
  const T d2t = T(-2) * tv * dt;

  const T av = a_tm[base_off];
  if (saved_attended) saved_attended[idx] = av;
  const T anew = av + tv;
  a_tm[base_off] = anew;
  if (saved_pre) saved_pre[idx] = anew;
  if (saved_post) saved_post[idx] = anew;

  const T hg_g0 = hg_5p.grad_ptr(b, 0)[hg_off];
  const T hg_g1 = hg_5p.grad_ptr(b, 1)[hg_off];
  const T hg_g2 = hg_5p.grad_ptr(b, 2)[hg_off];
  const std::size_t ec_i0 = 3 * i;

  T g_norm2 = T(0);
  for (std::size_t ec = 0; ec < D; ++ec) {
    const std::size_t off = base_off + (1 + ec) * C;
    T zg = ha_tm[off];
    if (ec == ec_i0) zg += hg_g0;
    else if (ec == ec_i0 + 1) zg += hg_g1;
    else if (ec == ec_i0 + 2) zg += hg_g2;
    g_norm2 = af_fma(zg, zg, g_norm2);
    a_tm[off] = af_fma(dt, zg, a_tm[off]);
  }

  const std::size_t lap_off = base_off + (D + 1) * C;
  const T zlap = ha_tm[lap_off] + hg_5p.lap_ptr(b)[hg_off];
  a_tm[lap_off] += af_fma(dt, zlap, d2t * g_norm2);
}

template <typename T>
__global__ void sparse_dense_add_jet_tm_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t C,
                                               ConstDeviceJetView<T> s_5p,
                                               T* __restrict__ d_tm,
                                               T* __restrict__ saved_q = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const std::size_t n_pl = 3 * ne + 2;
  T* dst = d_tm + (b * ne + i) * n_pl * C + c;
  const std::size_t src_off = i * C + c;
  const T qv = dst[0] + s_5p.val_ptr(b)[src_off];
  dst[0] = qv;
  if (saved_q) saved_q[idx] = qv;
  dst[(3 * ne + 1) * C] += s_5p.lap_ptr(b)[src_off];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    dst[(1 + 3 * i + static_cast<std::size_t>(a)) * C] +=
        s_5p.grad_ptr(b, static_cast<std::size_t>(a))[src_off];
  }
}

// Head-Major (`[B_c, ne, H, n_pl, qk_dim]`) sparse-to-dense 5-plane addition:
__global__ void sparse_dense_add_jet_hm_fp32_kernel(std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t H,
                                                    std::size_t qk_dim,
                                                    ConstDeviceJetView<float> s_5p,
                                                    float* __restrict__ d_hm,
                                                    float* __restrict__ saved_q = nullptr) {
  const std::size_t d_qk = H * qk_dim;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_qk) return;
  const std::size_t c = idx % d_qk;
  std::size_t rem = idx / d_qk;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t h = c / qk_dim;
  const std::size_t m = c - h * qk_dim;

  const std::size_t n_pl = 3 * ne + 2;
  float* dst = d_hm + (((b * ne + i) * H + h) * n_pl) * qk_dim + m;
  const std::size_t src_off = i * d_qk + c;
  const float qv = dst[0] + s_5p.val_ptr(b)[src_off];
  dst[0] = qv;
  if (saved_q) saved_q[idx] = qv;
  dst[(3 * ne + 1) * qk_dim] += s_5p.lap_ptr(b)[src_off];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    dst[(1 + 3 * i + static_cast<std::size_t>(a)) * qk_dim] +=
        s_5p.grad_ptr(b, static_cast<std::size_t>(a))[src_off];
  }
}

// Layer-0 Head-Major (`H=4, v_dim=16, qk_dim=8, d_a=64`) fused RMSNorm (if `UseNorm`) + `q_hm = a_hm @ qwa_sc`:
// Reads/writes contiguous Head-Major `a_hm[B_c, ne, 4, n_pl, 16]` and writes Head-Major `q_hm[B_c, ne, 4, n_pl, 8]`!
template <bool UseNorm>
__global__ __launch_bounds__(128, 6)
void rmsnorm_qproj_jet_hm_c64_fp32_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t D,
                                          const float* __restrict__ norm_scale,
                                          const float* __restrict__ qwa_sc,
                                          float* __restrict__ a_hm,
                                          float* __restrict__ q_hm,
                                          float* __restrict__ saved_attended = nullptr,
                                          float* __restrict__ saved_post = nullptr) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int tr = tid >> 3;
  const int tc = tid & 7;
  const int c0 = tc * 4;
  const int c1 = 32 + c0;
  const int h_lo = tc >> 2;
  const int off_lo = (tc & 3) * 4;
  const int h_hi = 2 + h_lo;
  const int qh = tc >> 1;
  const int qoff = (tc & 1) * 4;
  const std::size_t n_pl = D + 2;
  constexpr float kInvC = 1.0f / 64.0f;
  constexpr float kEps = 1.0e-5f;

  __shared__ alignas(16) float s_Wq[64 * 32];
  __shared__ alignas(16) float s_A[64 * 68];
  __shared__ alignas(16) float s_ly[16 * 64];
  __shared__ float s_yu[64];
  __shared__ float s_sc[64];
  __shared__ float s_sq[16];
  __shared__ float s_tmp2[4];

  for (int idx = tid; idx < 64 * 32; idx += 128) s_Wq[idx] = __ldg(qwa_sc + idx);
  if constexpr (UseNorm) {
    for (int idx = tid; idx < 16 * 64; idx += 128) s_ly[idx] = 0.0f;
    if (tid < 16) s_sq[tid] = 0.0f;
  }

  float* a_tok = a_hm + tok * 4 * n_pl * 16;
  float* q_tok = q_hm + tok * 4 * n_pl * 8;

  // 1. Plane `pl = 0` (Value plane):
  if (tid < 64) {
    const int hh = tid >> 4;
    const int cc = tid & 15;
    const float xv = a_tok[(static_cast<std::size_t>(hh) * n_pl) * 16 + cc];
    s_A[tid] = xv;
    if (saved_attended) saved_attended[tok * 64 + static_cast<std::size_t>(tid)] = xv;
    if constexpr (UseNorm) {
      s_sc[tid] = (norm_scale != nullptr) ? __ldg(norm_scale + tid) : 1.0f;
      const float ms_w = warp_sum_af<float>(xv * xv);
      if (lane == 0) s_tmp2[wid] = ms_w;
    } else {
      if (saved_post) saved_post[tok * 64 + static_cast<std::size_t>(tid)] = xv;
    }
  }
  __syncthreads();

  float s_val = 1.0f;
  float s2_val = 1.0f;
  if constexpr (UseNorm) {
    s_val = rsqrtf((s_tmp2[0] + s_tmp2[1]) * kInvC + kEps);
    s2_val = s_val * s_val;
    if (tid < 64) {
      const int hh = tid >> 4;
      const int cc = tid & 15;
      const float yu = s_A[tid] * s_val;
      const float ox = s_sc[tid] * yu;
      s_yu[tid] = yu;
      s_A[tid] = ox;
      a_tok[(static_cast<std::size_t>(hh) * n_pl) * 16 + cc] = ox;
      if (saved_post) saved_post[tok * 64 + static_cast<std::size_t>(tid)] = ox;
    }
    __syncthreads();
  }
  if (tid < 32) {
    float q0 = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) q0 = fmaf(s_A[kk], s_Wq[kk * 32 + tid], q0);
    q_tok[(static_cast<std::size_t>(tid >> 3) * n_pl) * 8 + (tid & 7)] = q0;
  }
  __syncthreads();

  float yu_r[8], sc_s_r[8];
  if constexpr (UseNorm) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      yu_r[u] = s_yu[c0 + u];
      yu_r[u + 4] = s_yu[c1 + u];
      sc_s_r[u] = s_sc[c0 + u] * s_val;
      sc_s_r[u + 4] = s_sc[c1 + u] * s_val;
    }
  }

  // 2. Gradient planes `pl = 1..D` in 64-plane tiles:
  const int r0 = tr * 4;
  float sq_local = 0.0f;
  for (std::size_t p0 = 0; p0 < D; p0 += 64) {
    const int cur_p = static_cast<int>((p0 + 64 <= D) ? 64 : (D - p0));
    float* a_h = a_tok + (static_cast<std::size_t>(wid) * n_pl + (1 + p0)) * 16;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int f4 = lane + u * 32;
      const int r = f4 >> 2;
      const int c4 = (f4 & 3) * 4;
      const float4 v = (r < cur_p) ? *reinterpret_cast<const float4*>(a_h + r * 16 + c4)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(s_A + r * 68 + wid * 16 + c4) = v;
    }
    __syncthreads();

    if constexpr (UseNorm) {
      float ly_t[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = r0 + r;
        const bool valid = (row < cur_p);
        float gx[8];
        float al_loc = 0.0f, q_loc = 0.0f;
        if (valid) {
          const float4 v0 = *reinterpret_cast<const float4*>(s_A + row * 68 + c0);
          const float4 v1 = *reinterpret_cast<const float4*>(s_A + row * 68 + c1);
          gx[0] = v0.x; gx[1] = v0.y; gx[2] = v0.z; gx[3] = v0.w;
          gx[4] = v1.x; gx[5] = v1.y; gx[6] = v1.z; gx[7] = v1.w;
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            al_loc = fmaf(yu_r[c], gx[c], al_loc);
            q_loc = fmaf(gx[c], gx[c], q_loc);
          }
        }
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 4);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 4);
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 2);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 2);
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 1);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 1);
        if (valid) {
          const float alpha = al_loc * kInvC;
          const float g2 = q_loc * kInvC;
          if (tc == 0) sq_local += 3.0f * alpha * alpha - g2;
          const float n2a = -2.0f * s2_val * alpha;
          float ov[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            ov[c] = sc_s_r[c] * (gx[c] - yu_r[c] * alpha);
            ly_t[c] = fmaf(n2a, gx[c], ly_t[c]);
          }
          const float4 o0 = make_float4(ov[0], ov[1], ov[2], ov[3]);
          const float4 o1 = make_float4(ov[4], ov[5], ov[6], ov[7]);
          *reinterpret_cast<float4*>(s_A + row * 68 + c0) = o0;
          *reinterpret_cast<float4*>(s_A + row * 68 + c1) = o1;
          const std::size_t pl = 1 + p0 + static_cast<std::size_t>(row);
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_lo) * n_pl + pl) * 16 +
                                     off_lo) = o0;
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_hi) * n_pl + pl) * 16 +
                                     off_lo) = o1;
        }
      }
      float* l_dst = s_ly + tr * 64;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        l_dst[c0 + u] += ly_t[u];
        l_dst[c1 + u] += ly_t[u + 4];
      }
      __syncthreads();
    }

    float qacc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 4; ++c) qacc[r][c] = 0.0f;
    }
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) {
      const float a0 = s_A[(r0 + 0) * 68 + kk];
      const float a1 = s_A[(r0 + 1) * 68 + kk];
      const float a2 = s_A[(r0 + 2) * 68 + kk];
      const float a3 = s_A[(r0 + 3) * 68 + kk];
      const float4 w0 = *reinterpret_cast<const float4*>(s_Wq + kk * 32 + c0);
      qacc[0][0] = fmaf(a0, w0.x, qacc[0][0]); qacc[0][1] = fmaf(a0, w0.y, qacc[0][1]);
      qacc[0][2] = fmaf(a0, w0.z, qacc[0][2]); qacc[0][3] = fmaf(a0, w0.w, qacc[0][3]);
      qacc[1][0] = fmaf(a1, w0.x, qacc[1][0]); qacc[1][1] = fmaf(a1, w0.y, qacc[1][1]);
      qacc[1][2] = fmaf(a1, w0.z, qacc[1][2]); qacc[1][3] = fmaf(a1, w0.w, qacc[1][3]);
      qacc[2][0] = fmaf(a2, w0.x, qacc[2][0]); qacc[2][1] = fmaf(a2, w0.y, qacc[2][1]);
      qacc[2][2] = fmaf(a2, w0.z, qacc[2][2]); qacc[2][3] = fmaf(a2, w0.w, qacc[2][3]);
      qacc[3][0] = fmaf(a3, w0.x, qacc[3][0]); qacc[3][1] = fmaf(a3, w0.y, qacc[3][1]);
      qacc[3][2] = fmaf(a3, w0.z, qacc[3][2]); qacc[3][3] = fmaf(a3, w0.w, qacc[3][3]);
    }
    float* q_h = q_tok + (static_cast<std::size_t>(qh) * n_pl + (1 + p0)) * 8 + qoff;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      if (row < cur_p) {
        *reinterpret_cast<float4*>(q_h + row * 8) =
            make_float4(qacc[r][0], qacc[r][1], qacc[r][2], qacc[r][3]);
      }
    }
    __syncthreads();
  }

  // 3. Plane `pl = D + 1` (Laplacian plane):
  if constexpr (UseNorm) {
    if (tc == 0) s_sq[tr] = sq_local;
  }
  if (tid < 64) {
    const int hh = tid >> 4;
    const int cc = tid & 15;
    s_A[tid] = a_tok[(static_cast<std::size_t>(hh) * n_pl + (D + 1)) * 16 + cc];
  }
  __syncthreads();

  if constexpr (UseNorm) {
    if (tid < 64) {
      float ly_tot = 0.0f;
#pragma unroll
      for (int t_r = 0; t_r < 16; ++t_r) ly_tot += s_ly[t_r * 64 + tid];
      const float al = s_A[tid];
      const float b_w = warp_sum_af<float>(s_yu[tid] * al);
      if (lane == 0) s_tmp2[wid] = b_w;
      s_ly[tid] = ly_tot;
    }
    __syncthreads();
    if (tid < 64) {
      const float beta = (s_tmp2[0] + s_tmp2[1]) * kInvC;
      float sq_tot = 0.0f;
#pragma unroll
      for (int t_r = 0; t_r < 16; ++t_r) sq_tot += s_sq[t_r];
      const float out_l =
          s_sc[tid] * fmaf(s2_val * sq_tot, s_yu[tid], s_ly[tid] + s_val * (s_A[tid] - s_yu[tid] * beta));
      s_A[tid] = out_l;
      const int hh = tid >> 4;
      const int cc = tid & 15;
      a_tok[(static_cast<std::size_t>(hh) * n_pl + (D + 1)) * 16 + cc] = out_l;
    }
    __syncthreads();
  }
  if (tid < 32) {
    float ql = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) ql = fmaf(s_A[kk], s_Wq[kk * 32 + tid], ql);
    q_tok[(static_cast<std::size_t>(tid >> 3) * n_pl + (D + 1)) * 8 + (tid & 7)] = ql;
  }
}

// Head-Major FP32 fused `W_aa` GEMM + `tanh_res` + `RMSNorm` + optional `WriteSpinEc` / `FuseQ` (`C == 64`):
// Uses dynamic SMEM + `MaxShared` carveout (`4` CTAs/SM -> `13.6 ms/layer` noQ, `23.7 ms/layer` withQ)!
constexpr std::size_t kFusedWaaHmSmemNoQ = (4096 + 4352 + 1024 + 1024) * sizeof(float);
constexpr std::size_t kFusedWaaHmSmemWithQ = (4096 + 4352 + 1024 + 1024 + 2048) * sizeof(float);

template <bool UseNorm, bool WriteSpinEc, bool FuseQ>
__global__ __launch_bounds__(128, 4)
void fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    const float* __restrict__ w_aa,
    const float* __restrict__ qwa_next,
    ConstDeviceJetView<float> hg_5p,
    const float* __restrict__ bias_opt,
    const float* __restrict__ norm_scale,
    float* __restrict__ a_hm,
    float* __restrict__ q_hm_out,
    float* __restrict__ a_spin_ec_out,
    std::size_t ns0,
    float* __restrict__ saved_attended = nullptr,
    float* __restrict__ saved_tanh = nullptr,
    float* __restrict__ saved_pre = nullptr,
    float* __restrict__ saved_post = nullptr) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int tr = tid >> 3;
  const int tc = tid & 7;
  const int c0 = tc * 4;
  const int c1 = 32 + c0;
  const int h_lo = tc >> 2;
  const int off_lo = (tc & 3) * 4;
  const int h_hi = 2 + h_lo;
  const int qh = tc >> 1;
  const int qoff = (tc & 1) * 4;

  const std::size_t b = tok / ne;
  const std::size_t i = tok % ne;
  const std::size_t n_pl = D + 2;
  constexpr float kInvC = 1.0f / 64.0f;
  constexpr float kEps = 1.0e-5f;

  extern __shared__ unsigned char smem_raw[];
  float* s_W = reinterpret_cast<float*>(smem_raw);       // 4096
  float* s_A = s_W + 4096;                               // 4352
  float* s_gn2 = s_A + 4352;                             // 1024
  float* s_ly = s_gn2 + 1024;                            // 1024
  float* s_Wq = s_ly + 1024;                             // 2048 (only when FuseQ)
  __shared__ float s_hg[4 * 64];
  __shared__ float s_dt[64];
  __shared__ float s_d2t[64];
  __shared__ float s_yu[64];
  __shared__ float s_sc[64];
  __shared__ float s_sq[16];
  __shared__ float s_tmp2[4];

  for (int idx = tid; idx < 64 * 64; idx += 128) s_W[idx] = __ldg(w_aa + idx);
  if constexpr (FuseQ) {
    for (int idx = tid; idx < 64 * 32; idx += 128) s_Wq[idx] = __ldg(qwa_next + idx);
  }
  for (int idx = tid; idx < 16 * 64; idx += 128) {
    s_gn2[idx] = 0.0f;
    if constexpr (UseNorm) s_ly[idx] = 0.0f;
  }
  if (tid < 16) s_sq[tid] = 0.0f;

  float* a_tok = a_hm + tok * 4 * n_pl * 16;
  float* q_tok = FuseQ ? (q_hm_out + tok * 4 * n_pl * 8) : nullptr;
  float* spin_base = nullptr;
  std::size_t spin_pl_stride = 0;
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 64) : 0;
    spin_base = a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * 64;
    spin_pl_stride = ns_ch * 64;
  }

  if (tid < 64) {
    const int hh = tid >> 4;
    const int cc = tid & 15;
    const float av = a_tok[(static_cast<std::size_t>(hh) * n_pl) * 16 + cc];
    s_A[tid] = av;
    if (saved_attended) saved_attended[tok * 64 + static_cast<std::size_t>(tid)] = av;
    const std::size_t hg_off = i * 64 + static_cast<std::size_t>(tid);
    s_hg[0 * 64 + tid] = __ldg(hg_5p.grad_ptr(b, 0) + hg_off);
    s_hg[1 * 64 + tid] = __ldg(hg_5p.grad_ptr(b, 1) + hg_off);
    s_hg[2 * 64 + tid] = __ldg(hg_5p.grad_ptr(b, 2) + hg_off);
    s_hg[3 * 64 + tid] = __ldg(hg_5p.lap_ptr(b) + hg_off);
  }
  __syncthreads();

  // 1. Plane `pl = 0`:
  if (tid < 64) {
    float ha0 = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) ha0 = fmaf(s_A[kk], s_W[kk * 64 + tid], ha0);
    const float b_v = (bias_opt != nullptr) ? __ldg(bias_opt + tid) : 0.0f;
    const float zv = ha0 + __ldg(hg_5p.val_ptr(b) + i * 64 + static_cast<std::size_t>(tid)) + b_v;
    const float tv = tanhf(zv);
    if (saved_tanh) saved_tanh[tok * 64 + static_cast<std::size_t>(tid)] = tv;
    const float dt = 1.0f - tv * tv;
    const float d2t = -2.0f * tv * dt;
    s_dt[tid] = dt;
    s_d2t[tid] = d2t;
    const float yu = s_A[tid] + tv;
    if (saved_pre) saved_pre[tok * 64 + static_cast<std::size_t>(tid)] = yu;
    s_yu[tid] = yu;
    if constexpr (UseNorm) {
      s_sc[tid] = (norm_scale != nullptr) ? __ldg(norm_scale + tid) : 1.0f;
      const float ms_w = warp_sum_af<float>(yu * yu);
      if (lane == 0) s_tmp2[wid] = ms_w;
    } else {
      if constexpr (WriteSpinEc) {
        spin_base[tid] = yu;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl) * 16 + (tid & 15)] = yu;
      }
      if (saved_post) saved_post[tok * 64 + static_cast<std::size_t>(tid)] = yu;
    }
  }
  __syncthreads();

  float s_val = 1.0f;
  float s2_val = 1.0f;
  if constexpr (UseNorm) {
    s_val = rsqrtf((s_tmp2[0] + s_tmp2[1]) * kInvC + kEps);
    s2_val = s_val * s_val;
    if (tid < 64) {
      const float yu_n = s_yu[tid] * s_val;
      const float ox = s_sc[tid] * yu_n;
      s_yu[tid] = yu_n;
      if constexpr (WriteSpinEc) {
        spin_base[tid] = ox;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl) * 16 + (tid & 15)] = ox;
      }
      if (saved_post) saved_post[tok * 64 + static_cast<std::size_t>(tid)] = ox;
      if constexpr (FuseQ) s_A[tid] = ox;
    }
    __syncthreads();
  }
  if constexpr (FuseQ) {
    if (tid < 32) {
      const float* q_src = UseNorm ? s_A : s_yu;
      float q0 = 0.0f;
#pragma unroll 4
      for (int kk = 0; kk < 64; ++kk) q0 = fmaf(q_src[kk], s_Wq[kk * 32 + tid], q0);
      q_tok[(static_cast<std::size_t>(tid >> 3) * n_pl) * 8 + (tid & 7)] = q0;
    }
    __syncthreads();
  }

  float dt_r[8], yu_r[8], sc_s_r[8];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    dt_r[u] = s_dt[c0 + u];
    dt_r[u + 4] = s_dt[c1 + u];
    if constexpr (UseNorm) {
      yu_r[u] = s_yu[c0 + u];
      yu_r[u + 4] = s_yu[c1 + u];
      sc_s_r[u] = s_sc[c0 + u] * s_val;
      sc_s_r[u + 4] = s_sc[c1 + u] * s_val;
    }
  }

  // 2. Gradient planes `pl = 1..D`:
  const std::size_t ec_i0 = 3 * i;
  const int r0 = tr * 4;
  float sq_local = 0.0f;

  for (std::size_t p0 = 0; p0 < D; p0 += 64) {
    const int cur_p = static_cast<int>((p0 + 64 <= D) ? 64 : (D - p0));
    float* a_h = a_tok + (static_cast<std::size_t>(wid) * n_pl + (1 + p0)) * 16;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int f4 = lane + u * 32;
      const int r = f4 >> 2;
      const int c4 = (f4 & 3) * 4;
      const float4 v = (r < cur_p) ? *reinterpret_cast<const float4*>(a_h + r * 16 + c4)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(s_A + r * 68 + wid * 16 + c4) = v;
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
    }
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) {
      const float a0 = s_A[(r0 + 0) * 68 + kk];
      const float a1 = s_A[(r0 + 1) * 68 + kk];
      const float a2 = s_A[(r0 + 2) * 68 + kk];
      const float a3 = s_A[(r0 + 3) * 68 + kk];
      const float4 w0 = *reinterpret_cast<const float4*>(s_W + kk * 64 + c0);
      const float4 w1 = *reinterpret_cast<const float4*>(s_W + kk * 64 + c1);
      const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        acc[0][c] = fmaf(a0, wv[c], acc[0][c]);
        acc[1][c] = fmaf(a1, wv[c], acc[1][c]);
        acc[2][c] = fmaf(a2, wv[c], acc[2][c]);
        acc[3][c] = fmaf(a3, wv[c], acc[3][c]);
      }
    }
    if constexpr (FuseQ) __syncthreads();

    float gn2_t[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ly_t[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      const bool valid = (row < cur_p);
      const std::size_t ec = p0 + static_cast<std::size_t>(row);
      float gx[8];
      float al_loc = 0.0f, q_loc = 0.0f;

      if (valid) {
        const float4 ao0 = *reinterpret_cast<const float4*>(s_A + row * 68 + c0);
        const float4 ao1 = *reinterpret_cast<const float4*>(s_A + row * 68 + c1);
        const float a_old[8] = {ao0.x, ao0.y, ao0.z, ao0.w, ao1.x, ao1.y, ao1.z, ao1.w};
        float zg[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) zg[c] = acc[r][c];
        if (ec >= ec_i0 && ec < ec_i0 + 3) {
          const int hg_row = static_cast<int>(ec - ec_i0) * 64;
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            zg[u] += s_hg[hg_row + c0 + u];
            zg[u + 4] += s_hg[hg_row + c1 + u];
          }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          gn2_t[c] = fmaf(zg[c], zg[c], gn2_t[c]);
          gx[c] = fmaf(dt_r[c], zg[c], a_old[c]);
          if constexpr (UseNorm) {
            al_loc = fmaf(yu_r[c], gx[c], al_loc);
            q_loc = fmaf(gx[c], gx[c], q_loc);
          }
        }
      }

      if constexpr (UseNorm) {
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 4);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 4);
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 2);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 2);
        al_loc += __shfl_xor_sync(kFullMask, al_loc, 1);
        q_loc += __shfl_xor_sync(kFullMask, q_loc, 1);
      }

      if (valid) {
        float4 o0, o1;
        if constexpr (UseNorm) {
          const float alpha = al_loc * kInvC;
          const float g2 = q_loc * kInvC;
          if (tc == 0) sq_local += 3.0f * alpha * alpha - g2;
          const float n2a = -2.0f * s2_val * alpha;
          float ov[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            ov[c] = sc_s_r[c] * (gx[c] - yu_r[c] * alpha);
            ly_t[c] = fmaf(n2a, gx[c], ly_t[c]);
          }
          o0 = make_float4(ov[0], ov[1], ov[2], ov[3]);
          o1 = make_float4(ov[4], ov[5], ov[6], ov[7]);
        } else {
          o0 = make_float4(gx[0], gx[1], gx[2], gx[3]);
          o1 = make_float4(gx[4], gx[5], gx[6], gx[7]);
        }
        if constexpr (WriteSpinEc) {
          float* dst_row = spin_base + (1 + ec) * spin_pl_stride;
          *reinterpret_cast<float4*>(dst_row + c0) = o0;
          *reinterpret_cast<float4*>(dst_row + c1) = o1;
        } else {
          const std::size_t pl = 1 + ec;
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_lo) * n_pl + pl) * 16 +
                                     off_lo) = o0;
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_hi) * n_pl + pl) * 16 +
                                     off_lo) = o1;
        }
        if constexpr (FuseQ) {
          *reinterpret_cast<float4*>(s_A + row * 68 + c0) = o0;
          *reinterpret_cast<float4*>(s_A + row * 68 + c1) = o1;
        }
      }
    }

    float* g_dst = s_gn2 + tr * 64;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      g_dst[c0 + u] += gn2_t[u];
      g_dst[c1 + u] += gn2_t[u + 4];
    }
    if constexpr (UseNorm) {
      float* l_dst = s_ly + tr * 64;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        l_dst[c0 + u] += ly_t[u];
        l_dst[c1 + u] += ly_t[u + 4];
      }
    }

    if constexpr (FuseQ) {
      __syncthreads();
      float qacc[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) qacc[r][c] = 0.0f;
      }
#pragma unroll 4
      for (int kk = 0; kk < 64; ++kk) {
        const float a0 = s_A[(r0 + 0) * 68 + kk];
        const float a1 = s_A[(r0 + 1) * 68 + kk];
        const float a2 = s_A[(r0 + 2) * 68 + kk];
        const float a3 = s_A[(r0 + 3) * 68 + kk];
        const float4 w0 = *reinterpret_cast<const float4*>(s_Wq + kk * 32 + c0);
        qacc[0][0] = fmaf(a0, w0.x, qacc[0][0]); qacc[0][1] = fmaf(a0, w0.y, qacc[0][1]);
        qacc[0][2] = fmaf(a0, w0.z, qacc[0][2]); qacc[0][3] = fmaf(a0, w0.w, qacc[0][3]);
        qacc[1][0] = fmaf(a1, w0.x, qacc[1][0]); qacc[1][1] = fmaf(a1, w0.y, qacc[1][1]);
        qacc[1][2] = fmaf(a1, w0.z, qacc[1][2]); qacc[1][3] = fmaf(a1, w0.w, qacc[1][3]);
        qacc[2][0] = fmaf(a2, w0.x, qacc[2][0]); qacc[2][1] = fmaf(a2, w0.y, qacc[2][1]);
        qacc[2][2] = fmaf(a2, w0.z, qacc[2][2]); qacc[2][3] = fmaf(a2, w0.w, qacc[2][3]);
        qacc[3][0] = fmaf(a3, w0.x, qacc[3][0]); qacc[3][1] = fmaf(a3, w0.y, qacc[3][1]);
        qacc[3][2] = fmaf(a3, w0.z, qacc[3][2]); qacc[3][3] = fmaf(a3, w0.w, qacc[3][3]);
      }
      float* q_h = q_tok + (static_cast<std::size_t>(qh) * n_pl + (1 + p0)) * 8 + qoff;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = r0 + r;
        if (row < cur_p) {
          *reinterpret_cast<float4*>(q_h + row * 8) =
              make_float4(qacc[r][0], qacc[r][1], qacc[r][2], qacc[r][3]);
        }
      }
    }
    __syncthreads();
  }

  // 3. Plane `pl = D + 1` (Laplacian plane):
  if constexpr (UseNorm) {
    if (tc == 0) s_sq[tr] = sq_local;
  }
  if (tid < 64) {
    const int hh = tid >> 4;
    const int cc = tid & 15;
    s_A[tid] = a_tok[(static_cast<std::size_t>(hh) * n_pl + (D + 1)) * 16 + cc];
  }
  __syncthreads();

  if (tid < 64) {
    float gn2_tot = 0.0f, ly_tot = 0.0f;
#pragma unroll
    for (int t_r = 0; t_r < 16; ++t_r) {
      gn2_tot += s_gn2[t_r * 64 + tid];
      if constexpr (UseNorm) ly_tot += s_ly[t_r * 64 + tid];
    }
    float hal = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) hal = fmaf(s_A[kk], s_W[kk * 64 + tid], hal);
    const float zl = hal + s_hg[3 * 64 + tid];
    const float al = s_A[tid] + fmaf(s_dt[tid], zl, s_d2t[tid] * gn2_tot);
    if constexpr (UseNorm) {
      const float b_w = warp_sum_af<float>(s_yu[tid] * al);
      if (lane == 0) s_tmp2[wid] = b_w;
      s_dt[tid] = al;
      s_d2t[tid] = ly_tot;
    } else {
      if constexpr (WriteSpinEc) {
        spin_base[(D + 1) * spin_pl_stride + tid] = al;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl + (D + 1)) * 16 + (tid & 15)] = al;
      }
      if constexpr (FuseQ) s_dt[tid] = al;
    }
  }
  if constexpr (UseNorm) {
    __syncthreads();
    if (tid < 64) {
      const float beta = (s_tmp2[0] + s_tmp2[1]) * kInvC;
      float sq_tot = 0.0f;
#pragma unroll
      for (int t_r = 0; t_r < 16; ++t_r) sq_tot += s_sq[t_r];
      const float out_l =
          s_sc[tid] * fmaf(s2_val * sq_tot, s_yu[tid], s_d2t[tid] + s_val * (s_dt[tid] - s_yu[tid] * beta));
      if constexpr (WriteSpinEc) {
        spin_base[(D + 1) * spin_pl_stride + tid] = out_l;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl + (D + 1)) * 16 + (tid & 15)] = out_l;
      }
      if constexpr (FuseQ) s_A[tid] = out_l;
    }
  }
  if constexpr (FuseQ) {
    __syncthreads();
    if (tid < 32) {
      const float* ql_src = UseNorm ? s_A : s_dt;
      float ql = 0.0f;
#pragma unroll 4
      for (int kk = 0; kk < 64; ++kk) ql = fmaf(ql_src[kk], s_Wq[kk * 32 + tid], ql);
      q_tok[(static_cast<std::size_t>(tid >> 3) * n_pl + (D + 1)) * 8 + (tid & 7)] = ql;
    }
  }
}

}  // namespace detail_attn

inline void preconfigure_fp32_waa_hm_kernels(const CudaContext& ctx) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  auto cfg_carveout = [](auto fn) {
    FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
  };
  auto cfg_dyn = [&](auto fn, std::size_t bytes) {
    if (bytes > def_smem && bytes <= max_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    }
    cfg_carveout(fn);
  };
  cfg_carveout(detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<float, true, true, 32>);
  cfg_carveout(detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<float, true, true>);
  cfg_carveout(detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<float, true, false>);
  cfg_carveout(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<true, false>);
  cfg_carveout(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<false, false>);
  cfg_carveout(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<true, true>);
  cfg_carveout(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<false, true>);
  cfg_carveout(detail_attn::rmsnorm_qproj_jet_hm_c64_fp32_kernel<true>);
  cfg_carveout(detail_attn::rmsnorm_qproj_jet_hm_c64_fp32_kernel<false>);
  cfg_dyn(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<true, false, true>,
          detail_attn::kFusedWaaHmSmemWithQ);
  cfg_dyn(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<false, false, true>,
          detail_attn::kFusedWaaHmSmemWithQ);
  cfg_dyn(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<true, true, false>,
          detail_attn::kFusedWaaHmSmemNoQ);
  cfg_dyn(detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<false, true, false>,
          detail_attn::kFusedWaaHmSmemNoQ);
}

template <typename T>
inline void launch_sparse_qk_bias_attention_jet_tm(CudaContext& ctx,
                                                   std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t H,
                                                   std::size_t qk_dim,
                                                   std::size_t v_dim,
                                                   ConstDeviceJetView<T> q_5p,
                                                   ConstDeviceJetView<T> k_5p,
                                                   ConstDeviceJetView<T> v_5p,
                                                   const T* b_hm_all,
                                                   std::size_t h_tot,
                                                   std::size_t bias_col0,
                                                   T* a_tm,
                                                   bool head_major = false,
                                                   T* saved_probs = nullptr,
                                                   T* saved_out0 = nullptr) {
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0) return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) /
                                detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 0) ? ctx.props().shared_mem_per_block : (48 * 1024);
  const std::size_t max_smem =
      std::max(default_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t max_dyn_smem = (max_smem > 1024) ? (max_smem - 1024) : 0;

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t tile_elems =
        4 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes =
        (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16 && head_major) {
      if constexpr (std::is_same_v<T, float>) {
        detail_attn::configure_attn_kernel_smem<18, float>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<float, true, true>, smem_bytes,
            default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
          detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<float, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  a_tm, warp_stride, saved_probs, saved_out0);
        }
        return;
      }
    }
    if (exact_8_16) {
      detail_attn::configure_attn_kernel_smem<10, T>(
          ctx.device_id(), detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, true, false>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, true, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                a_tm, warp_stride, saved_probs, saved_out0);
      }
    } else {
      detail_attn::configure_attn_kernel_smem<11, T>(
          ctx.device_id(), detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, false, false>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, false, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                a_tm, warp_stride, saved_probs, saved_out0);
      }
    }
    return;
  }

  if (!head_major && qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8 && smem_v64 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0) {
        detail_attn::configure_attn_kernel_smem<110, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, true>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, saved_out0);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<111, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false,
                                                                            true>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, saved_out0);
        }
      }
      return;
    }
    if (smem_v32 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0) {
        detail_attn::configure_attn_kernel_smem<112, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, saved_out0);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<113, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false,
                                                                            true>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, saved_out0);
        }
      }
      return;
    }
  }

  {
    const std::size_t warp_stride = 3 * ne + v_dim;
    const std::size_t smem_bytes = detail_attn::kAttnWarpsPerCta * warp_stride * sizeof(T);
    detail_attn::configure_attn_kernel_smem<13, T>(
        ctx.device_id(), detail_attn::sparse_qk_bias_attention_jet_tm_general_kernel<T>,
        smem_bytes, default_smem, ctx.stream());
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::sparse_qk_bias_attention_jet_tm_general_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, a_tm,
              warp_stride, saved_probs, saved_out0);
    }
  }
}

template <typename T>
inline void launch_factored_dense_q_bias_attention_jet_tm(CudaContext& ctx,
                                                          std::size_t B_c,
                                                          std::size_t ne,
                                                          std::size_t H,
                                                          std::size_t qk_dim,
                                                          std::size_t v_dim,
                                                          const T* q_tm,
                                                          ConstDeviceJetView<T> k_5p,
                                                          ConstDeviceJetView<T> v_5p,
                                                          const T* b_hm_all,
                                                          std::size_t h_tot,
                                                          std::size_t bias_col0,
                                                          T* a_tm,
                                                          bool head_major = false,
                                                          T* saved_probs = nullptr) {
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0) return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) /
                                detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 0) ? ctx.props().shared_mem_per_block : (48 * 1024);
  const std::size_t max_smem =
      std::max(default_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t max_dyn_smem = (max_smem > 1024) ? (max_smem - 1024) : 0;

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride =
        (2 * ne + 7 * detail_attn::kMaxFastQk +
         detail_attn::kMaxFastQk * detail_attn::kMaxFastQk + 208 + 3) &
        ~std::size_t(3);
    const std::size_t tile_elems =
        4 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes =
        (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16 && head_major) {
      if constexpr (std::is_same_v<T, float>) {
        constexpr int kHmJTile = 32;
        const std::size_t ws32 =
            (2 * ne + 7 * detail_attn::kMaxFastQk +
             detail_attn::kMaxFastQk * detail_attn::kMaxFastQk + 64 + 3 * 3 * kHmJTile + 3) &
            ~std::size_t(3);
        const std::size_t te32 =
            4 * kHmJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
        const std::size_t sm32 =
            (detail_attn::kAttnWarpsPerCta * ws32 + te32) * sizeof(float);
        detail_attn::configure_attn_kernel_smem<19, float>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<float, true, true,
                                                                            kHmJTile>,
            sm32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
          detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<float, true, true,
                                                                          kHmJTile>
              <<<grid, detail_attn::kAttnThreads, sm32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  a_tm, ws32, saved_probs);
        }
        return;
      }
    }
    if (exact_8_16) {
      detail_attn::configure_attn_kernel_smem<14, T>(
          ctx.device_id(),
          detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, true, false>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, true, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                a_tm, warp_stride, saved_probs);
      }
    } else {
      detail_attn::configure_attn_kernel_smem<15, T>(
          ctx.device_id(),
          detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, false, false>,
          smem_bytes, default_smem, ctx.stream());
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, false, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                a_tm, warp_stride, saved_probs);
      }
    }
    return;
  }

  if (!head_major && qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride =
        2 * ne + 5 * detail_attn::kMaxFastQk +
        detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride +
         2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8 && smem_v64 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0) {
        detail_attn::configure_attn_kernel_smem<114, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true,
                                                                                   true>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true,
                                                                                 true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p,
                  b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<115, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true,
                                                                                   false, true>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false,
                                                                                 true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p,
                  b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs);
        }
      }
      return;
    }
    if (smem_v32 <= max_dyn_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0) {
        detail_attn::configure_attn_kernel_smem<116, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true,
                                                                                   true>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true,
                                                                                 true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p,
                  b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<117, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false,
                                                                                   false, true>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false,
                                                                                 true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p,
                  b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs);
        }
      }
      return;
    }
  }

  {
    const std::size_t warp_stride =
        3 * ne + v_dim + 3 * qk_dim + qk_dim * v_dim + qk_dim * qk_dim;
    const std::size_t smem_bytes = detail_attn::kAttnWarpsPerCta * warp_stride * sizeof(T);
    detail_attn::configure_attn_kernel_smem<17, T>(
        ctx.device_id(), detail_attn::factored_dense_q_bias_attention_jet_tm_general_kernel<T>,
        smem_bytes, default_smem, ctx.stream());
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::factored_dense_q_bias_attention_jet_tm_general_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0, a_tm,
              warp_stride, saved_probs);
    }
  }
}

inline void launch_sparse_dense_add_jet_hm_fp32(CudaContext& ctx,
                                                std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t H,
                                                std::size_t qk_dim,
                                                ConstDeviceJetView<float> s_5p,
                                                float* d_hm,
                                                float* saved_q = nullptr) {
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0) return;
  detail_attn::sparse_dense_add_jet_hm_fp32_kernel
      <<<static_cast<unsigned int>((B_c * ne * H * qk_dim + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, H, qk_dim, s_5p, d_hm, saved_q);
}

inline void launch_rmsnorm_qproj_jet_hm_c64_fp32(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t D,
                                                 const float* norm_scale_opt,
                                                 const float* qwa_sc,
                                                 float* a_hm,
                                                 float* q_hm,
                                                 float* saved_attended = nullptr,
                                                 float* saved_post = nullptr) {
  const std::size_t toks = B_c * ne;
  if (toks == 0) return;
  if (norm_scale_opt != nullptr) {
    detail_attn::rmsnorm_qproj_jet_hm_c64_fp32_kernel<true>
        <<<static_cast<unsigned int>(toks), 128, 0, ctx.stream()>>>(
            B_c, ne, D, norm_scale_opt, qwa_sc, a_hm, q_hm, saved_attended, saved_post);
  } else {
    detail_attn::rmsnorm_qproj_jet_hm_c64_fp32_kernel<false>
        <<<static_cast<unsigned int>(toks), 128, 0, ctx.stream()>>>(
            B_c, ne, D, nullptr, qwa_sc, a_hm, q_hm, saved_attended, saved_post);
  }
}

inline void launch_fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32(
    CudaContext& ctx,
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    const float* w_aa,
    const float* qwa_next_opt,
    ConstDeviceJetView<float> hg_5p,
    const float* bias_opt,
    const float* norm_scale_opt,
    float* a_hm,
    float* q_hm_out,
    float* a_spin_ec_out,
    std::size_t ns0,
    float* saved_attended = nullptr,
    float* saved_tanh = nullptr,
    float* saved_pre = nullptr,
    float* saved_post = nullptr) {
  const std::size_t toks = B_c * ne;
  if (toks == 0) return;
  const bool use_norm = (norm_scale_opt != nullptr);
  const unsigned int blks = static_cast<unsigned int>(toks);
  if (a_spin_ec_out != nullptr) {
    if (use_norm) {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<true, true, false>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemNoQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, nullptr, hg_5p, bias_opt, norm_scale_opt, a_hm, nullptr,
              a_spin_ec_out, ns0, saved_attended, saved_tanh, saved_pre, saved_post);
    } else {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<false, true, false>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemNoQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, nullptr, hg_5p, bias_opt, nullptr, a_hm, nullptr, a_spin_ec_out,
              ns0, saved_attended, saved_tanh, saved_pre, saved_post);
    }
  } else {
    if (use_norm) {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<true, false, true>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemWithQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, qwa_next_opt, hg_5p, bias_opt, norm_scale_opt, a_hm, q_hm_out,
              nullptr, ns0, saved_attended, saved_tanh, saved_pre, saved_post);
    } else {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<false, false, true>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemWithQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, qwa_next_opt, hg_5p, bias_opt, nullptr, a_hm, q_hm_out, nullptr,
              ns0, saved_attended, saved_tanh, saved_pre, saved_post);
    }
  }
}

template <typename T>
inline void launch_rmsnorm_jet_tm(CudaContext& ctx,
                                  std::size_t B_c,
                                  std::size_t ne,
                                  std::size_t D,
                                  std::size_t C,
                                  const T* scale,
                                  T* a_tm,
                                  T* saved_pre = nullptr,
                                  T* saved_post = nullptr) {
  const std::size_t warps = B_c * ne;
  if (warps == 0 || C == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  if (C == 64 && (reinterpret_cast<std::uintptr_t>(a_tm) % (2 * sizeof(T)) == 0)) {
    detail_attn::rmsnorm_jet_tm_c64_kernel<T><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, scale, a_tm, saved_pre, saved_post);
  } else if (C <= 32) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 1><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post);
  } else if (C <= 64) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 2><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post);
  } else if (C <= 128) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 4><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post);
  } else if (C <= 256) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 8><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post);
  } else if (C <= 512) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post);
  } else {
    detail_attn::rmsnorm_jet_tm_kernel<T, 0><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post);
  }
}

template <typename T>
inline bool launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm(
    CudaContext& ctx,
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    std::size_t C,
    const T* w_aa,
    ConstDeviceJetView<T> hg_5p,
    const T* bias_opt,
    const T* norm_scale_opt,
    T* a_tm,
    T* ha_tm,
    T* a_spin_ec_out = nullptr,
    std::size_t ns0 = 0,
    T* saved_attended = nullptr,
    T* saved_tanh = nullptr,
    T* saved_pre = nullptr,
    T* saved_post = nullptr) {
  const std::size_t warps = B_c * ne;
  if (warps == 0 || C == 0) return (a_spin_ec_out != nullptr);
  const bool use_norm = (norm_scale_opt != nullptr);

  // Fast-path FP32 single-pass fused `W_aa` GEMM + `tanh_res` + `RMSNorm` (+ optional `spin_ec` write) for `C == 64`:
  if constexpr (std::is_same_v<T, float>) {
    const bool a_al16 = (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u);
    const bool spin_al16 =
        (a_spin_ec_out == nullptr) || (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % 16u == 0u);
    if (C == 64 && a_al16 && spin_al16) {
      const unsigned int tok_blks = static_cast<unsigned int>(warps);
      if (a_spin_ec_out != nullptr) {
        if (use_norm) {
          detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<true, true>
              <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt,
                                                   norm_scale_opt, a_tm, a_spin_ec_out, ns0,
                                                   saved_attended, saved_tanh, saved_pre,
                                                   saved_post);
        } else {
          detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<false, true>
              <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, nullptr, a_tm,
                                                   a_spin_ec_out, ns0, saved_attended, saved_tanh,
                                                   saved_pre, saved_post);
        }
        return true;
      }
      if (use_norm) {
        detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<true, false>
            <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, norm_scale_opt,
                                                 a_tm, nullptr, 0, saved_attended, saved_tanh,
                                                 saved_pre, saved_post);
      } else {
        detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<false, false>
            <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, nullptr, a_tm,
                                                 nullptr, 0, saved_attended, saved_tanh, saved_pre,
                                                 saved_post);
      }
      return false;
    }
  }

  // 1. Peak-throughput cuBLAS SIMT/DMMA GEMM `ha_tm = a_tm @ W_aa` (aligning `w_aa` for FP32 align4!):
  const std::size_t rows = B_c * ne * (D + 2);
  {
    DeviceArenaScope w_scope(ctx.arena());
    const T* w_use = w_aa;
    std::size_t w_ld = C;
    if constexpr (std::is_same_v<T, float>) {
      const bool w_al4 =
          (reinterpret_cast<std::uintptr_t>(w_aa) % 16u == 0u) && (C % 4u == 0u);
      const bool a_al4 =
          (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u) && (C % 4u == 0u);
      const bool h_al4 =
          (reinterpret_cast<std::uintptr_t>(ha_tm) % 16u == 0u) && (C % 4u == 0u);
      if (rows >= 64 && C * C >= 128 && a_al4 && h_al4 && !w_al4) {
        w_ld = (C + 3u) & ~std::size_t(3u);
        float* w_tmp = ctx.arena().alloc<float>(C * w_ld);
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(w_tmp, w_ld * sizeof(float), w_aa, C * sizeof(float),
                                              C * sizeof(float), C, cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
        w_use = w_tmp;
      }
    }
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows, C, C, T(1),
                  a_tm, C, w_use, w_ld, T(0), ha_tm, C);
  }

  // 2. Single-pass fused `tanh_res + RMSNorm` Jet streaming linearly through `ha_tm` & `a_tm`:
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  if (C == 64 && (reinterpret_cast<std::uintptr_t>(a_tm) % (2 * sizeof(T)) == 0) &&
      (reinterpret_cast<std::uintptr_t>(ha_tm) % (2 * sizeof(T)) == 0)) {
    if (a_spin_ec_out != nullptr &&
        (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % (2 * sizeof(T)) == 0)) {
      if (use_norm) {
        detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, true, true>
            <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt,
                                               a_tm, a_spin_ec_out, ns0, saved_attended, saved_tanh,
                                               saved_pre, saved_post);
      } else {
        detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, false, true>
            <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm,
                                               a_spin_ec_out, ns0, saved_attended, saved_tanh,
                                               saved_pre, saved_post);
      }
      return true;
    }
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, true, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt,
                                             a_tm, nullptr, 0, saved_attended, saved_tanh,
                                             saved_pre, saved_post);
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, false, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm,
                                             nullptr, 0, saved_attended, saved_tanh, saved_pre,
                                             saved_post);
    }
    return false;
  } else if (C <= 32) {
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 1, true>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, norm_scale_opt,
                                             a_tm, saved_attended, saved_tanh, saved_pre,
                                             saved_post);
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 1, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, nullptr, a_tm,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
    }
  } else if (C <= 64) {
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 2, true>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, norm_scale_opt,
                                             a_tm, saved_attended, saved_tanh, saved_pre,
                                             saved_post);
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 2, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, nullptr, a_tm,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
    }
  } else if (C <= 128) {
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 4, true>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, norm_scale_opt,
                                             a_tm, saved_attended, saved_tanh, saved_pre,
                                             saved_post);
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 4, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, nullptr, a_tm,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
    }
  } else {
    detail_attn::fused_sparse_add_tanh_res_jet_tm_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, D, C, hg_5p, bias_opt, ha_tm, a_tm, saved_attended, saved_tanh, saved_pre,
            use_norm ? nullptr : saved_post);
    if (use_norm) {
      launch_rmsnorm_jet_tm<T>(ctx, B_c, ne, D, C, norm_scale_opt, a_tm, nullptr, saved_post);
    }
  }
  return false;
}

template <typename T>
inline void launch_sparse_dense_add_jet_tm(CudaContext& ctx,
                                           std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t C,
                                           ConstDeviceJetView<T> s_5p,
                                           T* d_tm,
                                           T* saved_q = nullptr) {
  if (B_c == 0 || ne == 0 || C == 0) return;
  detail_attn::sparse_dense_add_jet_tm_kernel<T>
      <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, C, s_5p, d_tm, saved_q);
}

}  // namespace ferminet::cuda::nf_attn_fast
