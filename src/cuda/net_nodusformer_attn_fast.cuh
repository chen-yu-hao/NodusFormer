#pragma once

#include "ferminet/net/pair_rbf.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/ozaki_fp64.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <mutex>
#include <vector>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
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
  if constexpr (std::is_same_v<T, float>)
    return fmaf(a, b, c);
  else
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T af_exp(T x) {
  if constexpr (std::is_same_v<T, float>)
    return expf(x);
  else
    return exp(x);
}

template <typename T>
__device__ __forceinline__ T af_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return rsqrtf(x);
  else
    return rsqrt(x);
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
    if (other > val)
      val = other;
  }
  return val;
}

inline bool env_flag_enabled(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (v == nullptr || v[0] == '\0')
    return false;
  if (v[0] == '0' && v[1] == '\0')
    return false;
  if (std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
      std::strcmp(v, "OFF") == 0 || std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0) {
    return false;
  }
  return true;
}

inline bool disable_fast_dense_v() noexcept {
  static const bool kDisabled = env_flag_enabled("FERMINET_DISABLE_FAST_DENSE_V");
  return kDisabled;
}

template <typename KernelFn>
inline std::size_t static_smem_bytes(int device_id, KernelFn kernel) {
  int cur_dev = -1;
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != device_id) {
    FERMINET_CUDA_CHECK(cudaSetDevice(device_id));
  }
  cudaFuncAttributes attr{};
  FERMINET_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
  return static_cast<std::size_t>(attr.sharedSizeBytes);
}

template <typename KernelFn>
inline std::size_t max_legal_dyn_smem(int device_id, KernelFn kernel, std::size_t max_total_smem) {
  const std::size_t st = static_smem_bytes(device_id, kernel);
  return (max_total_smem > st) ? (max_total_smem - st) : 0;
}

template <int KernelTag, typename T, typename KernelFn>
inline bool configure_attn_kernel_smem(const CudaContext& ctx, KernelFn kernel, std::size_t smem_bytes) {
  return configure_kernel_smem(ctx, kernel, smem_bytes, true);
}

template <int KernelTag, typename T, typename KernelFn, typename LaunchFn>
inline void launch_general_attn_with_fallback(CudaContext& ctx,
                                              std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t H,
                                              std::size_t warp_stride,
                                              std::size_t max_b_sub,
                                              KernelFn kernel,
                                              LaunchFn&& launch_fn) {
  int chosen_warps = 0;
  std::size_t chosen_smem = 0;
  for (int w = kAttnWarpsPerCta; w >= 1; w >>= 1) {
    const std::size_t smem_bytes = static_cast<std::size_t>(w) * warp_stride * sizeof(T);
    if (configure_attn_kernel_smem<KernelTag, T>(ctx, kernel, smem_bytes)) {
      chosen_warps = w;
      chosen_smem = smem_bytes;
      break;
    }
  }
  if (chosen_warps > 0) {
    const unsigned int i_blocks = static_cast<unsigned int>((ne + static_cast<std::size_t>(chosen_warps) - 1) /
                                                            static_cast<std::size_t>(chosen_warps));
    const unsigned int threads = static_cast<unsigned int>(chosen_warps * 32);
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      launch_fn(grid, threads, chosen_smem, b0, b_sub, static_cast<T*>(nullptr));
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // Global-scratch fallback when even 1 warp/CTA exceeds max legal dynamic shared memory.
  const std::size_t per_b_elems = H * ne * warp_stride;
  const std::size_t per_b_bytes = per_b_elems * sizeof(T);
  const std::size_t max_b_gscr =
      std::min(max_b_sub, std::max<std::size_t>(1, (64ULL << 20) / std::max<std::size_t>(1, per_b_bytes)));
  const std::size_t b_step = std::min(B_c, max_b_gscr);
  DeviceArenaScope g_scope(ctx.arena());
  T* g_scr = ctx.arena().alloc<T>(b_step * per_b_elems);
  const unsigned int i_blocks = static_cast<unsigned int>((ne + kAttnWarpsPerCta - 1) / kAttnWarpsPerCta);
  for (std::size_t b0 = 0; b0 < B_c; b0 += b_step) {
    const std::size_t b_sub = std::min<std::size_t>(b_step, B_c - b0);
    const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
    launch_fn(grid, kAttnThreads, 0, b0, b_sub, g_scr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

}  // namespace detail_attn

// Bijective upper-triangular index for `0 <= a < b < ne`:
__device__ __forceinline__ std::size_t upair_index_fast_dev(std::size_t a, std::size_t b, std::size_t ne) {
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
  while (((k + 1) * (k + 2)) >> 1 <= q)
    ++k;
  while ((k * (k + 1)) >> 1 > q)
    --k;
  const std::size_t i = ne - 2 - k;
  const std::size_t row_start = (i * (2 * ne - 1 - i)) >> 1;
  i_out = i;
  j_out = p - row_start + i + 1;
}

namespace detail_attn {

__device__ __forceinline__ int swap_bias_plane_dev(int pl) {
  if (pl >= 1 && pl <= 3)
    return pl + 3;
  if (pl >= 4 && pl <= 6)
    return pl - 3;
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
  while (((k + 1) * (k + 2)) >> 1 <= q)
    ++k;
  while ((k * (k + 1)) >> 1 > q)
    --k;
  const std::size_t ti = n_tiles - 1 - k;
  const std::size_t row_start = (ti * (2 * n_tiles + 1 - ti)) >> 1;
  ti_out = ti;
  tj_out = ut - row_start + ti;
}

// Coalesced 16x16 SMEM-transposing symmetrization of unordered 8-plane `b_8p_u_all` (`[B_c, 8, n_upairs, h_tot]`)
// into head-major `[B_c, h_tot, 8, ne, ne]`, swapping `d_i` (`1..3`) <-> `d_j` (`4..6`) for `row > col`!
template <typename T>
__global__ __launch_bounds__(256, 4) void symmetrize_bias_8p_head_major_kernel(std::size_t bh_offset,
                                                                               std::size_t bh_count,
                                                                               std::size_t ne,
                                                                               std::size_t n_tiles,
                                                                               std::size_t h_tot,
                                                                               ConstDeviceJetView<T> b_8p_u_all,
                                                                               T* __restrict__ b_hm_out) {
  const std::size_t bh_loc = static_cast<std::size_t>(blockIdx.y);
  if (bh_loc >= bh_count)
    return;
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
      for (int pl = 0; pl < 8; ++pl)
        sh[pl][ty][tx] = T(0);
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

template <typename T, bool CoreRbf = false>
__device__ __forceinline__ void af_rbf_shell_params(int m, T& mu, T& inv_sig2) {
  net::rbf_shell_params_hd<T, CoreRbf>(m, mu, inv_sig2);
}

// Fused 3-sum Pair RBF + `pair_w_cat` projection + 16x16 SMEM-transposing symmetrization directly
// into head-major `b_hm_out` (`[B_c, h_tot, 8, ne, ne]`), eliminating `pair_rbf_8p_u`, `b_8p_u_all`,
// and the `pair_w` GEMM completely!
template <typename T, bool HasMetric, bool CoreRbf = false>
__global__ __launch_bounds__(256, 2) void build_fused_bias_8p_head_major_kernel(std::size_t b0,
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
  if (b_loc >= b_sub)
    return;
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

  constexpr int kHChunk = std::is_same_v<T, float> ? 16 : 8;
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
        ((h_tot - h0) < static_cast<std::size_t>(kHChunk)) ? (h_tot - h0) : static_cast<std::size_t>(kHChunk));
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
        if (hh < h_cnt)
          B0[hh] = sh_w[spin_off][hh];
      }

      // k = 1..12: 12 smooth Gaussian shells sharing a single `rsqrt(u + c^2)`!
      constexpr T kC2 = net::rbf_core_c_sq<T, CoreRbf>();
      const T u_c2 = u + kC2;
      const T inv_s = af_rsqrt(u_c2);
      const T s = u_c2 * inv_s;
      const T s_prime = static_cast<T>(0.5) * inv_s;
      const T s_prime2 = s_prime * s_prime;
      const T s_dprime = static_cast<T>(-0.25) * (inv_s * inv_s * inv_s);

#pragma unroll 1
      for (int m = 0; m < 12; ++m) {
        T mu = T(0), inv_sig2 = T(0);
        af_rbf_shell_params<T, CoreRbf>(m, mu, inv_sig2);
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
        const T a = net::rbf_inv_pow_a<T, CoreRbf>(m);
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
          for (int pl = 0; pl < 8; ++pl)
            sh[pl][ty][tx] = T(0);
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
__global__ __launch_bounds__(
    kAttnThreads,
    std::is_same_v<T, float>
        ? 4
        : 2) void sparse_qk_bias_attention_jet_fast_coop_kernel(std::size_t b_offset,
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
  const int sub_id = lane >> 4;    // 0 or 1
  const int sub_lane = lane & 15;  // 0..15

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz)
    return;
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
  T* s_arr = scr;                     // [ne]
  T* inn_arr = s_arr + ne;            // [ne]
  T* qix_s = inn_arr + ne;            // [kMaxFastQk]
  T* qil_s = qix_s + kMaxFastQk;      // [kMaxFastQk]
  T* qig_s = qil_s + kMaxFastQk;      // [3 * kMaxFastQk]
  T* k_bar = qig_s + 3 * kMaxFastQk;  // [kMaxFastQk]

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;                        // [kCoopJTile * kMaxFastQk]
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;  // [kCoopJTile * kMaxFastQk]
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;  // [kCoopJTile * kMaxFastV]
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;   // [kCoopJTile * kMaxFastV]

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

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
      if (z > max_z)
        max_z = z;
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
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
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
    const T* b_di_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* b_dj_row = (active_i && b_hm != nullptr)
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
    T* og_ptr =
        active_i ? (o_grad0_i + static_cast<std::size_t>(c + 3 * sub_id) * v_flat + static_cast<std::size_t>(sub_lane))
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
              for (int m = 0; m < 8; ++m)
                d_q = af_fma(qig_c[m], kex[m], d_q);
              tile_sc = d_q - mean_dq;
              sie_sc = s_arr[e_t];
            } else {
              T d_k = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e_t) : T(0);
              const T* keg = sh_k1 + sub_lane * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m)
                d_k = af_fma(qix_s[m], keg[m], d_k);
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
              if (e == i)
                cd += dqc;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i);
                if (e == i)
                  cross = af_fma(dqc, qdk_i, cross);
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
                if (e == i)
                  cd += dqc;
                lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              }
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i);
                if (e == i)
                  cross = af_fma(dqc, qdk_i, cross);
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
        o_grad0_i[static_cast<std::size_t>(3 * i + c) * v_flat + static_cast<std::size_t>(sub_lane)] += dqc_v_r;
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
__global__ void sparse_qk_bias_attention_jet_fast_general_kernel(std::size_t b_offset,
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
                                                                 T* __restrict__ saved_probs = nullptr,
                                                                 T* __restrict__ global_scr = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H)
    return;
  const std::size_t b = b_offset + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t warps_per_cta = static_cast<std::size_t>(blockDim.x) >> 5;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * warps_per_cta + static_cast<std::size_t>(wid);
  if (i >= ne)
    return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  T* scr = (global_scr != nullptr) ? (global_scr + (bh_sub * ne + i) * warp_stride)
                                   : (reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride);
  T* s_arr = scr;
  T* qdk_cur = s_arr + ne;
  T* inn_arr = qdk_cur + ne;
  T* o_row = inn_arr + ne;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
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
        for (std::size_t m = 0; m < qk_dim; ++m)
          lzj = af_fma(T(2) * qig[m], kig[m], lzj);
      }
    }
    s_arr[j] = z;
    inn_arr[j] = lzj;
    if (z > max_z)
      max_z = z;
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
    if (saved_probs)
      saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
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
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32)
    l_dst[d] = T(0);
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        dq = af_fma(qig[m], kjx[m], dq);
      const T dqc = dq - mean_dq;
      const T dk = qdk_cur[j];
      T cross = dqc * (-s_ii * qdk_i);
      if (j == i)
        cross = af_fma(dqc, qdk_i, cross);
      inn_arr[j] += (T(1) - T(2) * s_arr[j]) * dk * dk + dqc * dqc + T(2) * cross;
    }
    {
      const T* kix = k_5p.val_ptr(b) + i * d_qk + qh0;
      T dq_ii = (b_di != nullptr) ? b_di[i] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m)
        dq_ii = af_fma(qig[m], kix[m], dq_ii);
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
            for (std::size_t m = 0; m < qk_dim; ++m)
              dq = af_fma(qig[m], kjx[m], dq);
            acc = af_fma(s_arr[j] * (dq - mean_dq), v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = (T(1) - sie) * qdk_cur[e];
        if (e == i)
          cd += dqc_i;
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
__global__ __launch_bounds__(
    kAttnThreads,
    std::is_same_v<T, float>
        ? 4
        : 2) void factored_dense_q_bias_attention_jet_fast_coop_kernel(std::size_t b_offset,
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
  const int sub_id = lane >> 4;    // 0 or 1
  const int sub_lane = lane & 15;  // 0..15

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz)
    return;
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
  T* s_arr = scr;                   // [ne]
  T* ir_arr = s_arr + ne;           // [ne]
  T* qix_s = ir_arr + ne;           // [kMaxFastQk]
  T* k_bar = qix_s + kMaxFastQk;    // [kMaxFastQk]
  T* qgi_s = k_bar + kMaxFastQk;    // [kMaxFastQk]
  T* u_bar = qgi_s + kMaxFastQk;    // [kMaxFastQk]
  T* c_coeff = u_bar + kMaxFastQk;  // [kMaxFastQk]
  T* g_cov = c_coeff + kMaxFastQk;  // [kMaxFastQk * kMaxFastQk]

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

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
      if (z > max_z)
        max_z = z;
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
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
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
    const T* b_di_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* b_dj_row = (active_i && b_hm != nullptr)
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
        qgi_s[lane] = af_ldg(q_grad0_i + static_cast<std::size_t>(3 * i + c) * q_flat + static_cast<std::size_t>(lane));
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
    const T* qg_ptr =
        active_i ? (q_grad0_i + static_cast<std::size_t>(c + 3 * sub_id) * q_flat + static_cast<std::size_t>(sub_lane))
                 : nullptr;
    T* og_ptr =
        active_i ? (o_grad0_i + static_cast<std::size_t>(c + 3 * sub_id) * v_flat + static_cast<std::size_t>(sub_lane))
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
                if (ExactQk8V16 || m < qk_dim)
                  acc = af_fma(qge_r[m], m_cov_r[m], acc);
              }
              *og_ptr = acc;
              ac_v_r = af_fma(sie * ac, vex, ac_v_r);
              T cd = cqd + (T(1) - sie) * bj;
              if (e == i)
                cd += ac;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
            }

            if (sub_lane < qk_dim) {
              u_loc = af_fma(s_sm, my_qg, u_loc);
            }

            if (sub_lane == 0) {
              T ac_bii = ac * (-s_ii * bii);
              if (e == i)
                ac_bii = af_fma(ac, bii, ac_bii);
              ir_arr[e] += T(2) * qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) + ac * ac +
                           T(2) * ac * cqi + T(2) * ac_bii;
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
        o_grad0_i[static_cast<std::size_t>(3 * i + c) * v_flat + static_cast<std::size_t>(sub_lane)] += ac_v_r;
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
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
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
__global__ void factored_dense_q_bias_attention_jet_fast_general_kernel(std::size_t b_offset,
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
                                                                        T* __restrict__ saved_probs = nullptr,
                                                                        T* __restrict__ global_scr = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H)
    return;
  const std::size_t b = b_offset + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t warps_per_cta = static_cast<std::size_t>(blockDim.x) >> 5;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * warps_per_cta + static_cast<std::size_t>(wid);
  if (i >= ne)
    return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  T* scr = (global_scr != nullptr) ? (global_scr + (bh_sub * ne + i) * warp_stride)
                                   : (reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride);
  T* s_arr = scr;
  T* bj_cur = s_arr + ne;
  T* ir_arr = bj_cur + ne;
  T* o_row = ir_arr + ne;
  T* k_bar = o_row + v_dim;
  T* m_cov = k_bar + qk_dim;
  T* g_cov = m_cov + qk_dim * v_dim;
  T* u_bar = g_cov + qk_dim * qk_dim;
  T* c_coeff = u_bar + qk_dim;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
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
    if (z > max_z)
      max_z = z;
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
    if (saved_probs)
      saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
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
      acc = af_fma(s_arr[j] * k_5p.val_ptr(b)[j * d_qk + qh0 + m], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        bj = af_fma(qix[m], kjg[m], bj);
      bj_cur[j] = bj;
      mean_bi = af_fma(s_arr[j], bi, mean_bi);
    }
    mean_bi = warp_sum_af<T>(mean_bi);
    __syncwarp();
    const T bii = bj_cur[i];
    const T* qgi = q_full.grad_ptr(b, 3 * i + static_cast<std::size_t>(c)) + i * d_qk + qh0;
    T qgi_kbar = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m)
      qgi_kbar = af_fma(qgi[m], k_bar[m], qgi_kbar);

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
      if (j == i)
        ac_bii = af_fma(ac, bii, ac_bii);
      ir_arr[j] += T(2) * qg_kj + T(2) * bj * cqd + (T(1) - T(2) * s_arr[j]) * bj * bj + ac * ac + T(2) * ac * cqi +
                   T(2) * ac_bii;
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        cqd = af_fma(qge[m], kex[m] - k_bar[m], cqd);
      T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
      for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
        T acc = dst[d] + af_fma(s_sm, vex[d] - o_row[d], sie * veg[d]);
        for (std::size_t m = 0; m < qk_dim; ++m)
          acc = af_fma(qge[m], m_cov[m * v_dim + d], acc);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const T ac_j = ((b_di != nullptr) ? b_di[j] : T(0)) - mean_bi;
            acc = af_fma(s_arr[j] * ac_j, v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = cqd + (T(1) - sie) * bj;
        if (e == i)
          cd += ((b_di != nullptr) ? b_di[i] : T(0)) - mean_bi;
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
    for (std::size_t n = 0; n < qk_dim; ++n)
      gk = af_fma(g_cov[m * qk_dim + n], k_bar[n], gk);
    c_coeff[m] = qil[m] - T(2) * gk - T(2) * u_bar[m];
  }
  __syncwarp();

  T mean_ir = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    T g_k2 = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      T gk = T(0);
      for (std::size_t n = 0; n < qk_dim; ++n)
        gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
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
    for (std::size_t m = 0; m < qk_dim; ++m)
      acc = af_fma(c_coeff[m], m_cov[m * v_dim + d], acc);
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
          bool ExactQk = false,
          bool ExactVFull = false,
          bool TokenMajor = false,
          int MaxQk = kMaxFastQk>
__global__ __launch_bounds__(
    kAttnThreads,
    std::is_same_v<T, float>
        ? 4
        : 2) void sparse_qk_bias_attention_jet_fast_coop_wide_kernel(std::size_t b_offset,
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
  static_assert(MaxQk == 8 || MaxQk == 16);
  constexpr int kVSlab = 32 * kVChunks;
  constexpr int kVShift = (kVChunks == 1) ? 5 : 6;
  constexpr int kVMask = kVSlab - 1;
  constexpr int kVLoadIters = (kCoopJTile * kVSlab) / kAttnThreads;
  constexpr int kQkShift = (MaxQk == 8) ? 3 : 4;
  constexpr int kQkMask = MaxQk - 1;
  constexpr int kQkLoadIters = (kCoopJTile * MaxQk) / kAttnThreads;
  constexpr int kKbStep = 32 / MaxQk;

  const int qk_dim = ExactQk ? MaxQk : static_cast<int>(runtime_qk_dim);
  const int v_dim = static_cast<int>(runtime_v_dim);
  const int v_base = static_cast<int>(blockIdx.z) * kVSlab;
  const int v_len = ExactVFull ? kVSlab : ((v_base + kVSlab <= v_dim) ? kVSlab : (v_dim - v_base));
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz)
    return;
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
  T* qil_s = qix_s + MaxQk;
  T* qig_s = qil_s + MaxQk;
  T* k_bar = qig_s + 3 * MaxQk;

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * MaxQk;
  T* sh_v0 = sh_k1 + kCoopJTile * MaxQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kVSlab;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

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
    qig_s[0 * MaxQk + lane] = qg0[0 * q_flat];
    qig_s[1 * MaxQk + lane] = qg0[1 * q_flat];
    qig_s[2 * MaxQk + lane] = qg0[2 * q_flat];
  }
  __syncwarp();

  // 1. Softmax logits + `lz[j]` initialization via cooperative `(k_val, k_lap)` 16-token tiling:
  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk) {
#pragma unroll
      for (int u = 0; u < kQkLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kQkShift;
        const int m = idx & kQkMask;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * MaxQk + m] = af_ldg(k_lap_b + ko);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * MaxQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * MaxQk;
      const T* kjl = sh_k1 + lane * MaxQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < MaxQk; ++m) {
        if (ExactQk || m < qk_dim) {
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
          const T* qig = qig_s + c * MaxQk;
#pragma unroll
          for (int m = 0; m < MaxQk; ++m) {
            if (ExactQk || m < qk_dim) {
              lzj = af_fma(T(2) * qig[m], af_ldg(kig + m), lzj);
            }
          }
        }
      }
      s_arr[j] = z;
      inn_arr[j] = lzj;
      if (z > max_z)
        max_z = z;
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
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  // 2. Primal output `o_row_r[kVChunks]` AND `k_bar[0..MaxQk-1]` in ONE cooperative `(k_val, v_val)` pass:
  T o_row_r[kVChunks]{};
  T k_bar_loc = T(0);
  const int kb_g = lane >> kQkShift;
  const int kb_m = lane & kQkMask;

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk) {
#pragma unroll
      for (int u = 0; u < kQkLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kQkShift;
        const int m = idx & kQkMask;
        if (tl < tile_n) {
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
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
      if (ExactQk || kb_m < qk_dim) {
        for (int el = kb_g; el < tile_n; el += kKbStep) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * MaxQk + kb_m], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const std::size_t n_pl = 3 * ne_sz + 2;
  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0 + v_base);
  const std::size_t o_plane_stride = TokenMajor ? static_cast<std::size_t>(d_v) : v_flat;
  T* a_base_tm = (TokenMajor && active_i)
                     ? (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * static_cast<std::size_t>(d_v) +
                        static_cast<std::size_t>(vh0 + v_base))
                     : nullptr;
  T* o_val_i = active_i ? (TokenMajor ? a_base_tm : (out.val_ptr(b) + oi_off)) : nullptr;
  T* o_grad0_i =
      active_i ? (TokenMajor ? (a_base_tm + static_cast<std::size_t>(d_v)) : (out.grad_ptr(b, 0) + oi_off)) : nullptr;
  T* o_lap_i = active_i ? (TokenMajor ? (a_base_tm + (3 * ne_sz + 1) * static_cast<std::size_t>(d_v))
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
    if constexpr (MaxQk == 8) {
      k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 8);
    }
    if (lane < qk_dim)
      k_bar[lane] = k_bar_loc;
  }
  __syncwarp();

  // 3. Outer loop over spatial axis `c = 0, 1, 2`:
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t v_step_stride = 3 * o_plane_stride;
  T sum_s2_qdk2 = T(0);
  T lap_vgrad_r[kVChunks]{};

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* b_dj_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;
    const T* qig_c = qig_s + c * MaxQk;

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
      for (int m = 0; m < MaxQk; ++m) {
        if (ExactQk || m < qk_dim) {
          qdk_i = af_fma(qix_s[m], af_ldg(kig + m), qdk_i);
          mean_dq = af_fma(qig_c[m], k_bar[m], mean_dq);
        }
      }
    }

    T dqc_v_r[kVChunks]{};
    T s2_q2_loc = T(0);
    T* og_ptr = active_i ? (o_grad0_i + static_cast<std::size_t>(c) * o_plane_stride + static_cast<std::size_t>(lane))
                         : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      if constexpr (ExactQk) {
#pragma unroll
        for (int u = 0; u < kQkLoadIters; ++u) {
          const int idx = tid + u * kAttnThreads;
          const int tl = idx >> kQkShift;
          const int m = idx & kQkMask;
          if (tl < tile_n) {
            const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
            sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
            sh_k1[tl * MaxQk + m] = af_ldg(k_gradc_b + ko);
          }
        }
      } else {
        for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
          const int tl = idx / qk_dim;
          const int m = idx % qk_dim;
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * MaxQk + m] = af_ldg(k_gradc_b + ko);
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
          const T* kex = sh_k0 + lane * MaxQk;
          const T* keg = sh_k1 + lane * MaxQk;
#pragma unroll
          for (int m = 0; m < MaxQk; ++m) {
            if (ExactQk || m < qk_dim) {
              d_q = af_fma(qig_c[m], kex[m], d_q);
              d_k = af_fma(qix_s[m], keg[m], d_k);
            }
          }
          dqc_tile = d_q - mean_dq;
          d_k_tile = d_k;
          const T sie_t = s_arr[e];
          s2_q2_loc = af_fma(sie_t * sie_t, d_k * d_k, s2_q2_loc);
          T cross = dqc_tile * (-s_ii * qdk_i);
          if (e == i)
            cross = af_fma(dqc_tile, qdk_i, cross);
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
          if (e == i)
            cd += dqc;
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
          o_grad0_i[static_cast<std::size_t>(3 * i + c) * o_plane_stride + static_cast<std::size_t>(d)] += dqc_v_r[k];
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
  for (int k = 0; k < kVChunks; ++k)
    lap_acc[k] = lap_vgrad_r[k];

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
          bool ExactQk = false,
          bool ExactVFull = false,
          bool TokenMajor = false,
          int MaxQk = kMaxFastQk>
__global__ __launch_bounds__(
    kAttnThreads,
    std::is_same_v<T, float>
        ? 4
        : 2) void factored_dense_q_bias_attention_jet_fast_coop_wide_kernel(std::size_t b_offset,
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
                                                                            T* __restrict__ saved_probs = nullptr,
                                                                            bool overwrite = false) {
  static_assert(kVChunks == 1 || kVChunks == 2);
  static_assert(MaxQk == 8 || MaxQk == 16);
  constexpr int kVSlab = 32 * kVChunks;
  constexpr int kVShift = (kVChunks == 1) ? 5 : 6;
  constexpr int kVMask = kVSlab - 1;
  constexpr int kVLoadIters = (kCoopJTile * kVSlab) / kAttnThreads;
  constexpr int kQkShift = (MaxQk == 8) ? 3 : 4;
  constexpr int kQkMask = MaxQk - 1;
  constexpr int kQkLoadIters = (kCoopJTile * MaxQk) / kAttnThreads;
  constexpr int kKbStep = 32 / MaxQk;
  constexpr int kGSlots = (MaxQk * MaxQk) / 32;

  const int qk_dim = ExactQk ? MaxQk : static_cast<int>(runtime_qk_dim);
  const int v_dim = static_cast<int>(runtime_v_dim);
  const int v_base = static_cast<int>(blockIdx.z) * kVSlab;
  const int v_len = ExactVFull ? kVSlab : ((v_base + kVSlab <= v_dim) ? kVSlab : (v_dim - v_base));
  const int ne = static_cast<int>(ne_sz);
  const int H = static_cast<int>(H_sz);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz)
    return;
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
  T* k_bar = qix_s + MaxQk;
  T* qgi_s = k_bar + MaxQk;
  T* u_bar = qgi_s + MaxQk;
  T* c_coeff = u_bar + MaxQk;
  T* g_cov = c_coeff + MaxQk;

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * MaxQk;
  T* sh_v0 = sh_k1 + kCoopJTile * MaxQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kVSlab;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0 + v_base;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0 + v_base;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0 + v_base;

  const std::size_t n_pl = 3 * ne_sz + 2;
  const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0);
  const std::size_t q_plane_stride = TokenMajor ? static_cast<std::size_t>(d_qk) : q_flat;
  const T* q_base_tm =
      (TokenMajor && active_i)
          ? (q_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * static_cast<std::size_t>(d_qk) +
             static_cast<std::size_t>(qh0))
          : nullptr;
  const T* q_val_i = active_i ? (TokenMajor ? q_base_tm : (q_full.val_ptr(b) + qi_off)) : nullptr;
  const T* q_grad0_i =
      active_i ? (TokenMajor ? (q_base_tm + static_cast<std::size_t>(d_qk)) : (q_full.grad_ptr(b, 0) + qi_off))
               : nullptr;
  const T* q_lap_i = active_i ? (TokenMajor ? (q_base_tm + (3 * ne_sz + 1) * static_cast<std::size_t>(d_qk))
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
    if constexpr (ExactQk) {
#pragma unroll
      for (int u = 0; u < kQkLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kQkShift;
        const int m = idx & kQkMask;
        if (tl < tile_n) {
          const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * MaxQk + m] = af_ldg(k_lap_b + ko);
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
        sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * MaxQk + m] = af_ldg(k_lap_b + ko);
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * MaxQk;
      const T* kjl = sh_k1 + lane * MaxQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T ir0 = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int m = 0; m < MaxQk; ++m) {
        if (ExactQk || m < qk_dim) {
          const T qxm = qix_s[m];
          z = af_fma(qxm, kjx[m], z);
          ir0 = af_fma(qxm, kjl[m], ir0);
        }
      }
      s_arr[j] = z;
      ir_arr[j] = ir0;
      if (z > max_z)
        max_z = z;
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
        saved_probs[((b * H_sz + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = s_arr[j];
      }
    }
  }
  __syncwarp();

  // 2. Cooperative `(k_val, v_val)` tile pass for `o_row_r`, `k_bar`, AND `m_cov_r` in registers:
  T o_row_r[kVChunks]{};
  T k_bar_loc = T(0);
  T m_cov_r[kVChunks][MaxQk]{};
  const int kb_g = lane >> kQkShift;
  const int kb_m = lane & kQkMask;

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if constexpr (ExactQk) {
#pragma unroll
      for (int u = 0; u < kQkLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kQkShift;
        const int m = idx & kQkMask;
        if (tl < tile_n) {
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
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
          if (ExactVFull || d < v_len)
            o_row_r[k] = af_fma(sj, vj[k], o_row_r[k]);
        }
        const T* kj = sh_k0 + el * MaxQk;
#pragma unroll
        for (int m = 0; m < MaxQk; ++m) {
          if (ExactQk || m < qk_dim) {
            const T sjk = sj * kj[m];
#pragma unroll
            for (int k = 0; k < kVChunks; ++k) {
              m_cov_r[k][m] = af_fma(sjk, vj[k], m_cov_r[k][m]);
            }
          }
        }
      }
      if (ExactQk || kb_m < qk_dim) {
        for (int el = kb_g; el < tile_n; el += kKbStep) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * MaxQk + kb_m], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0 + v_base);
  const std::size_t o_plane_stride = TokenMajor ? static_cast<std::size_t>(d_v) : v_flat;
  T* a_base_tm = (TokenMajor && active_i)
                     ? (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * static_cast<std::size_t>(d_v) +
                        static_cast<std::size_t>(vh0 + v_base))
                     : nullptr;
  T* o_val_i = active_i ? (TokenMajor ? a_base_tm : (out.val_ptr(b) + oi_off)) : nullptr;
  T* o_grad0_i =
      active_i ? (TokenMajor ? (a_base_tm + static_cast<std::size_t>(d_v)) : (out.grad_ptr(b, 0) + oi_off)) : nullptr;
  T* o_lap_i = active_i ? (TokenMajor ? (a_base_tm + (3 * ne_sz + 1) * static_cast<std::size_t>(d_v))
                                      : (out.lap_ptr(b) + oi_off))
                        : nullptr;
  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        o_val_i[d] = overwrite ? o_row_r[k] : o_val_i[d] + o_row_r[k];
      }
    }
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    if constexpr (MaxQk == 8) {
      k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 8);
    }
    if (lane < qk_dim)
      k_bar[lane] = k_bar_loc;
  }
  __syncwarp();
  if (active_i) {
#pragma unroll
    for (int m = 0; m < MaxQk; ++m) {
      if (ExactQk || m < qk_dim) {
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
  int gm_g[kGSlots];
  int gn_g[kGSlots];
  if constexpr (!ExactQk) {
#pragma unroll
    for (int s = 0; s < kGSlots; ++s) {
      const int idx = lane + s * 32;
      gm_g[s] = (idx < qk2) ? (idx / qk_dim) : 0;
      gn_g[s] = (idx < qk2) ? (idx % qk_dim) : 0;
    }
  }

  T u_loc = T(0);
  T g_loc[kGSlots]{};
  T lap_vgrad_r[kVChunks]{};

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* b_dj_row = (active_i && b_hm != nullptr)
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
        qgi_s[lane] =
            af_ldg(q_grad0_i + static_cast<std::size_t>(3 * i + c) * q_plane_stride + static_cast<std::size_t>(lane));
      }
    }
    __syncwarp();
    if (active_i) {
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int m = 0; m < MaxQk; ++m) {
        if (ExactQk || m < qk_dim) {
          bii = af_fma(qix_s[m], af_ldg(kig + m), bii);
          qgi_kbar = af_fma(qgi_s[m], k_bar[m], qgi_kbar);
        }
      }
    }

    T ac_v_r[kVChunks]{};
    const T* qg_ptr = active_i
                          ? (q_grad0_i + static_cast<std::size_t>(c) * q_plane_stride + static_cast<std::size_t>(lane))
                          : nullptr;
    T* og_ptr = active_i ? (o_grad0_i + static_cast<std::size_t>(c) * o_plane_stride + static_cast<std::size_t>(lane))
                         : nullptr;

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      if constexpr (ExactQk) {
#pragma unroll
        for (int u = 0; u < kQkLoadIters; ++u) {
          const int idx = tid + u * kAttnThreads;
          const int tl = idx >> kQkShift;
          const int m = idx & kQkMask;
          if (tl < tile_n) {
            const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
            sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
            sh_k1[tl * MaxQk + m] = af_ldg(k_gradc_b + ko);
          }
        }
      } else {
        for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
          const int tl = idx / qk_dim;
          const int m = idx % qk_dim;
          const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + ko);
          sh_k1[tl * MaxQk + m] = af_ldg(k_gradc_b + ko);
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
          const T* kex = sh_k0 + lane * MaxQk;
          const T* keg = sh_k1 + lane * MaxQk;
#pragma unroll
          for (int m = 0; m < MaxQk; ++m) {
            if (ExactQk || m < qk_dim) {
              bj_t = af_fma(qix_s[m], keg[m], bj_t);
              cqi_t = af_fma(qgi_s[m], kex[m], cqi_t);
            }
          }
          ac_tile = bi - mean_bi;
          bj_tile = bj_t;
          const T sie_t = s_arr[e];
          T ac_bii = ac_tile * (-s_ii * bii);
          if (e == i)
            ac_bii = af_fma(ac_tile, bii, ac_bii);
          ir_arr[e] +=
              (T(1) - T(2) * sie_t) * (bj_t * bj_t) + ac_tile * ac_tile + T(2) * ac_tile * cqi_t + T(2) * ac_bii;
        }
        // Order lane `el` SMEM stores to `ir_arr[e]` before lane `0` updates `ir_arr[e]` below.
        __syncwarp();

        const int lane_m = lane & kQkMask;
        constexpr int kElUnroll = (kVChunks == 1 && MaxQk == 8 && std::is_same_v<T, float>) ? 2 : 1;
#pragma unroll kElUnroll
        for (int el = 0; el < tile_n; ++el) {
          const int e = e0 + el;

          const T my_qg = (lane < qk_dim) ? af_ldg(qg_ptr) : T(0);
          T dst_old[kVChunks];
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            dst_old[k] = (!overwrite && (ExactVFull || (lane + k * 32) < v_len)) ? og_ptr[k * 32] : T(0);
          }

          const T qg_m = __shfl_sync(kFullMask, my_qg, lane_m);
          if constexpr (ExactQk) {
            constexpr int kRowsPerSlot = 32 / MaxQk;
            const int r_base = lane >> kQkShift;
#pragma unroll
            for (int s = 0; s < kGSlots; ++s) {
              const T qg_gm = __shfl_sync(kFullMask, my_qg, s * kRowsPerSlot + r_base);
              g_loc[s] = af_fma(qg_gm, qg_m, g_loc[s]);
            }
          } else {
#pragma unroll
            for (int s = 0; s < kGSlots; ++s) {
              const T qg_gm = __shfl_sync(kFullMask, my_qg, gm_g[s]);
              const T qg_gn = __shfl_sync(kFullMask, my_qg, gn_g[s]);
              if (lane + s * 32 < qk2)
                g_loc[s] = af_fma(qg_gm, qg_gn, g_loc[s]);
            }
          }

          // Warp-parallel `MaxQk`-lane dot products: lanes `0..MaxQk-1` -> `qg_ke`, `MaxQk..2*MaxQk-1` -> `cqd`:
          T red_k = T(0);
          if (lane < 2 * MaxQk && (ExactQk || lane_m < qk_dim)) {
            const T k_term = (lane < MaxQk) ? sh_k1[el * MaxQk + lane_m] : (sh_k0[el * MaxQk + lane_m] - k_bar[lane_m]);
            red_k = qg_m * k_term;
          }
          if constexpr (MaxQk == 16)
            red_k += __shfl_xor_sync(kFullMask, red_k, 8);
          red_k += __shfl_xor_sync(kFullMask, red_k, 4);
          red_k += __shfl_xor_sync(kFullMask, red_k, 2);
          red_k += __shfl_xor_sync(kFullMask, red_k, 1);
          const T cqd = __shfl_sync(kFullMask, red_k, MaxQk);

          const T sie = s_arr[e];
          const T ac = __shfl_sync(kFullMask, ac_tile, el);
          const T bj = __shfl_sync(kFullMask, bj_tile, el);
          const T s_sm = sie * bj;
          T cd = cqd + (T(1) - sie) * bj;
          if (e == i)
            cd += ac;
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
          for (int m = 0; m < MaxQk; ++m) {
            if (ExactQk || m < qk_dim) {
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
          o_grad0_i[static_cast<std::size_t>(3 * i + c) * o_plane_stride + static_cast<std::size_t>(d)] += ac_v_r[k];
        }
      }
    }
  }

  // 4. Write `u_bar` & `g_cov`, compute `c_coeff`, and add `g_k2` to `ir_arr[j]`:
  if (active_i) {
    if (lane < qk_dim)
      u_bar[lane] = u_loc;
#pragma unroll
    for (int s = 0; s < kGSlots; ++s) {
      if (ExactQk || lane + s * 32 < qk2)
        g_cov[lane + s * 32] = g_loc[s];
    }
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
    if constexpr (ExactQk) {
#pragma unroll
      for (int u = 0; u < kQkLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> kQkShift;
        const int m = idx & kQkMask;
        if (tl < tile_n) {
          sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * MaxQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * MaxQk;
      T g_k2 = T(0);
#pragma unroll
      for (int m = 0; m < MaxQk; ++m) {
        if (ExactQk || m < qk_dim) {
          T gk = T(0);
#pragma unroll
          for (int n = 0; n < MaxQk; ++n) {
            if (ExactQk || n < qk_dim) {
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
  for (int k = 0; k < kVChunks; ++k)
    lap_acc[k] = lap_vgrad_r[k];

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
        T tot = overwrite ? lap_acc[k] : o_lap_i[d] + lap_acc[k];
#pragma unroll
        for (int m = 0; m < MaxQk; ++m) {
          if (ExactQk || m < qk_dim) {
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
  if (B_c == 0 || ne == 0 || h_tot == 0 || b_hm_out == nullptr)
    return;
  if (b_8p_u_all.empty() || ne < 2 || n_upairs == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(b_hm_out, 0, B_c * h_tot * 8 * ne * ne * sizeof(T), ctx.stream()));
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
    FERMINET_CUDA_LAUNCH_CHECK();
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
                                                  T* b_hm_out,
                                                  bool core_rbf = false) {
  if (B_c == 0 || ne == 0 || h_tot == 0 || b_hm_out == nullptr)
    return;
  if (ne < 2) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(b_hm_out, 0, B_c * h_tot * 8 * ne * ne * sizeof(T), ctx.stream()));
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
      if (core_rbf) {
        detail_attn::build_fused_bias_8p_head_major_kernel<T, false, true><<<grid, block, 0, ctx.stream()>>>(
            b0, b_sub, ne, n_tiles, h_tot, d_R_c, d_spins, nullptr, pair_w_cat, b_hm_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_attn::build_fused_bias_8p_head_major_kernel<T, false, false><<<grid, block, 0, ctx.stream()>>>(
            b0, b_sub, ne, n_tiles, h_tot, d_R_c, d_spins, nullptr, pair_w_cat, b_hm_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (core_rbf) {
        detail_attn::build_fused_bias_8p_head_major_kernel<T, true, true><<<grid, block, 0, ctx.stream()>>>(
            b0, b_sub, ne, n_tiles, h_tot, d_R_c, d_spins, d_metric_c, pair_w_cat, b_hm_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_attn::build_fused_bias_8p_head_major_kernel<T, true, false><<<grid, block, 0, ctx.stream()>>>(
            b0, b_sub, ne, n_tiles, h_tot, d_R_c, d_spins, d_metric_c, pair_w_cat, b_hm_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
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
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0)
    return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t tile_elems = 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes = (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16 && detail_attn::configure_attn_kernel_smem<0, T>(
                          ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, true>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, true>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            warp_stride, saved_probs);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (!exact_8_16 &&
               detail_attn::configure_attn_kernel_smem<1, T>(
                   ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, false>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            warp_stride, saved_probs);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }

  if (qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0 &&
          detail_attn::configure_attn_kernel_smem<100, T>(
              ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, false>,
              smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            nullptr, warp_stride, saved_probs, nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (v_dim % 64 != 0 &&
                 detail_attn::configure_attn_kernel_smem<101, T>(
                     ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, false>,
                     smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            nullptr, warp_stride, saved_probs, nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
    {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0 &&
          detail_attn::configure_attn_kernel_smem<102, T>(
              ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, false>,
              smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            nullptr, warp_stride, saved_probs, nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (!(qk_dim == 8 && v_dim % 32 == 0) &&
                 detail_attn::configure_attn_kernel_smem<103, T>(
                     ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, false>,
                     smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            nullptr, warp_stride, saved_probs, nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
  }

  {
    const std::size_t warp_stride = 3 * ne + v_dim;
    detail_attn::launch_general_attn_with_fallback<2, T>(
        ctx, B_c, ne, H, warp_stride, max_b_sub, detail_attn::sparse_qk_bias_attention_jet_fast_general_kernel<T>,
        [&](dim3 grid, unsigned int threads, std::size_t smem_bytes, std::size_t b0, std::size_t b_sub, T* g_scr) {
          detail_attn::sparse_qk_bias_attention_jet_fast_general_kernel<T>
              <<<grid, threads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all,
                                                            h_tot, bias_col0, out, warp_stride, saved_probs, g_scr);
        });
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
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0)
    return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride =
        2 * ne + 5 * detail_attn::kMaxFastQk + detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t tile_elems = 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes = (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16 &&
        detail_attn::configure_attn_kernel_smem<3, T>(
            ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, true>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, true>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_full,
                                                                            k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            warp_stride, saved_probs);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (!exact_8_16 &&
               detail_attn::configure_attn_kernel_smem<4, T>(
                   ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, false>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_full,
                                                                            k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                                                                            warp_stride, saved_probs);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }

  if (qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride =
        2 * ne + 5 * detail_attn::kMaxFastQk + detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0 &&
          detail_attn::configure_attn_kernel_smem<104, T>(
              ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, false>,
              smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                  nullptr, warp_stride, saved_probs);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (v_dim % 64 != 0 &&
                 detail_attn::configure_attn_kernel_smem<105, T>(
                     ctx,
                     detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, false>,
                     smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                  nullptr, warp_stride, saved_probs);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
    {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0 &&
          detail_attn::configure_attn_kernel_smem<106, T>(
              ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, false>,
              smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                  nullptr, warp_stride, saved_probs);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (!(qk_dim == 8 && v_dim % 32 == 0) &&
                 detail_attn::configure_attn_kernel_smem<107, T>(
                     ctx,
                     detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, false>,
                     smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, nullptr, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
                  nullptr, warp_stride, saved_probs);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
  }

  {
    const std::size_t warp_stride = 3 * ne + v_dim + 3 * qk_dim + qk_dim * v_dim + qk_dim * qk_dim;
    detail_attn::launch_general_attn_with_fallback<5, T>(
        ctx, B_c, ne, H, warp_stride, max_b_sub,
        detail_attn::factored_dense_q_bias_attention_jet_fast_general_kernel<T>,
        [&](dim3 grid, unsigned int threads, std::size_t smem_bytes, std::size_t b0, std::size_t b_sub, T* g_scr) {
          detail_attn::factored_dense_q_bias_attention_jet_fast_general_kernel<T>
              <<<grid, threads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p,
                                                            b_hm_all, h_tot, bias_col0, out, warp_stride, saved_probs,
                                                            g_scr);
        });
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
  if constexpr (std::is_same_v<T, float>)
    return tanhf(x);
  else
    return tanh(x);
}

// Layer-0 Sparse-QK Attention Jet writing directly to token-major `a_tm[B_c, ne, 3*ne+2, H*v_dim]`:
// Cooperative 4-warp (`4` tokens `i` sharing `(b, h)` SMEM `sh_k0, sh_k1, sh_v0, sh_v1`) + contiguous
// token-major `a_tm` writes (`v_step_stride = 6 * d_v` = 1.5 KB instead of 92 KB)!
template <typename T, bool ExactQk8V16 = false, bool HeadMajor = false>
__global__ __launch_bounds__(
    kAttnThreads,
    (ExactQk8V16 && std::is_same_v<T, float>)
        ? 8
        : 4) void sparse_qk_bias_attention_jet_tm_coop_kernel(std::size_t b_offset,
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
  if (bh_sub >= B_sub * H_sz)
    return;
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

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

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
      if (z > max_z)
        max_z = z;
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
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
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
                 ? (a_tm + (((b * ne_sz + static_cast<std::size_t>(i)) * H_sz + static_cast<std::size_t>(h)) * n_pl) *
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
          const T* b_di_row = b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz;
          for (int j = lane; j < ne; j += 32) {
            mdq = af_fma(s_arr[j], af_ldg(b_di_row + j), mdq);
          }
          mdq = warp_sum_af<T>(mdq);
        }
        const T* kig = k_grad0_b + static_cast<std::size_t>(c) * q_flat + static_cast<std::size_t>(i * d_qk);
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
    T* og_ptr =
        active_i
            ? (a_base + static_cast<std::size_t>(1 + 3 * sub_id) * v_pl_stride + static_cast<std::size_t>(sub_lane))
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
              T d_q =
                  (b_hm != nullptr)
                      ? af_ldg(b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz + e_t)
                      : T(0);
              const T* qig_c = qig_s + c * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m)
                d_q = af_fma(qig_c[m], kex[m], d_q);
              tile_sc[c] = d_q - mean_dq[c];
            }
          } else {
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              T d_k =
                  (b_hm != nullptr)
                      ? af_ldg(b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz + e_t)
                      : T(0);
              const T* keg = sh_k1 + (c * kCoopJTile + sub_lane) * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m)
                d_k = af_fma(qix_s[m], keg[m], d_k);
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
              if (e == i)
                cd += dqc;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i[c]);
                if (e == i)
                  cross = af_fma(dqc, qdk_i[c], cross);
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
          a_base[static_cast<std::size_t>(1 + 3 * i + c) * v_pl_stride + static_cast<std::size_t>(sub_lane)] +=
              dqc_v_r[c];
        }
      }
      s2_q2_loc += __shfl_xor_sync(kFullMask, s2_q2_loc, 16);
      sum_s2_qdk2 += __shfl_sync(kFullMask, s2_q2_loc, 0);
    }
  } else {
#pragma unroll 1
    for (int c = 0; c < 3; ++c) {
      const T* b_di_row = (active_i && b_hm != nullptr)
                              ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                              : nullptr;
      const T* b_dj_row = (active_i && b_hm != nullptr)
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
      T* og_ptr =
          active_i ? (a_base + static_cast<std::size_t>(1 + c + 3 * sub_id) * d_v + static_cast<std::size_t>(sub_lane))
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
                if (e == i)
                  cd += dqc;
                lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              }
              if (sub_lane == 0) {
                s2_q2_loc = af_fma(sie * sie, d_k * d_k, s2_q2_loc);
                T cross = dqc * (-s_ii * qdk_i);
                if (e == i)
                  cross = af_fma(dqc, qdk_i, cross);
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
          a_base[static_cast<std::size_t>(1 + 3 * i + c) * d_v + static_cast<std::size_t>(sub_lane)] += dqc_v_r;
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
                                                               T* __restrict__ saved_out0 = nullptr,
                                                               T* __restrict__ global_scr = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H)
    return;
  const std::size_t b = b0 + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t warps_per_cta = static_cast<std::size_t>(blockDim.x) >> 5;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * warps_per_cta + static_cast<std::size_t>(wid);
  if (i >= ne)
    return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;
  const std::size_t n_pl = 3 * ne + 2;

  extern __shared__ unsigned char smem_raw[];
  T* scr = (global_scr != nullptr) ? (global_scr + (bh_sub * ne + i) * warp_stride)
                                   : (reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride);
  T* s_arr = scr;
  T* qdk_cur = s_arr + ne;
  T* inn_arr = qdk_cur + ne;
  T* o_row = inn_arr + ne;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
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
        for (std::size_t m = 0; m < qk_dim; ++m)
          lzj = af_fma(T(2) * qig[m], kig[m], lzj);
      }
    }
    s_arr[j] = z;
    inn_arr[j] = lzj;
    if (z > max_z)
      max_z = z;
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
    if (saved_probs)
      saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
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
    if (saved_out0)
      saved_out0[(b * ne + i) * d_v + vh0 + d] = acc;
  }
  T* l_dst = a_base + (3 * ne + 1) * d_v;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32)
    l_dst[d] = T(0);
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        dq = af_fma(qig[m], kjx[m], dq);
      const T dqc = dq - mean_dq;
      const T dk = qdk_cur[j];
      T cross = dqc * (-s_ii * qdk_i);
      if (j == i)
        cross = af_fma(dqc, qdk_i, cross);
      inn_arr[j] += (T(1) - T(2) * s_arr[j]) * dk * dk + dqc * dqc + T(2) * cross;
    }
    T dqc_i = T(0);
    {
      const T* kix = k_5p.val_ptr(b) + i * d_qk + qh0;
      T dq_ii = (b_di != nullptr) ? b_di[i] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m)
        dq_ii = af_fma(qig[m], kix[m], dq_ii);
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
            for (std::size_t m = 0; m < qk_dim; ++m)
              dq = af_fma(qig[m], kjx[m], dq);
            acc = af_fma(s_arr[j] * (dq - mean_dq), v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = (T(1) - sie) * qdk_cur[e];
        if (e == i)
          cd += dqc_i;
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

// Specialized cooperative SMEM-tiled Layer-0 Sparse-QK Attention Jet for compile-time
// `(kQk, kVDim)` in `{(32, 32), (48, 48), (64, 64)}`, arbitrary `H` and `ne`.
// Caches per-warp `Q` (val/lap/grad) in SMEM, cooperatively tiles `K`/`V` across all 4 warps,
// precomputes `k_bar` in registers for O(kQk) `mean_dq`, and computes `do_q_i` in a single pass.
template <typename T, int kQk, int kVDim>
__global__ __launch_bounds__(
    kAttnThreads,
    std::is_same_v<T, float>
        ? 4
        : 2) void sparse_qk_bias_attention_jet_tm_spec_kernel(std::size_t b0,
                                                              std::size_t B_sub,
                                                              std::size_t ne_sz,
                                                              std::size_t H,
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
  static_assert(kQk == 32 || kQk == 48 || kQk == 64);
  static_assert(kVDim == 32 || kVDim == 48 || kVDim == 64);
  constexpr int kQkStride = kQk + 1;
  constexpr int kVStride = kVDim + 1;
  constexpr int kQkChunks = (kQk + 31) / 32;
  constexpr int kVChunks = (kVDim + 31) / 32;
  constexpr int kJTile = kCoopJTile;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H)
    return;

  const int ne = static_cast<int>(ne_sz);
  const std::size_t b = b0 + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const std::size_t d_qk = H * static_cast<std::size_t>(kQk);
  const std::size_t d_v = H * static_cast<std::size_t>(kVDim);
  const std::size_t qh0 = h * static_cast<std::size_t>(kQk);
  const std::size_t vh0 = h * static_cast<std::size_t>(kVDim);
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t n_pl = 3 * ne_sz + 2;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* inn_arr = s_arr + ne;
  T* qix_s = inn_arr + ne;
  T* qil_s = qix_s + kQkStride;
  T* qig_s = qil_s + kQkStride;  // 3 * kQkStride

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kJTile * kQkStride;
  T* sh_v0 = sh_k1 + kJTile * kQkStride;
  T* sh_v1 = sh_v0 + kJTile * kVStride;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  if (active_i) {
    const std::size_t qi_off = static_cast<std::size_t>(i) * d_qk + qh0;
    const T* qv = q_5p.val_ptr(b) + qi_off;
    const T* ql = q_5p.lap_ptr(b) + qi_off;
    const T* qg0 = q_5p.grad_ptr(b, 0) + qi_off;
    const T* qg1 = q_5p.grad_ptr(b, 1) + qi_off;
    const T* qg2 = q_5p.grad_ptr(b, 2) + qi_off;
#pragma unroll
    for (int k = 0; k < kQkChunks; ++k) {
      const int m = lane + 32 * k;
      if (m < kQk) {
        qix_s[m] = af_ldg(qv + m);
        qil_s[m] = af_ldg(ql + m);
        qig_s[0 * kQkStride + m] = af_ldg(qg0 + m);
        qig_s[1 * kQkStride + m] = af_ldg(qg1 + m);
        qig_s[2 * kQkStride + m] = af_ldg(qg2 + m);
      }
    }
  }
  __syncwarp();

  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kJTile) {
    const int tile_n = (j0 + kJTile <= ne) ? kJTile : (ne - j0);
    for (int idx = tid; idx < tile_n * kQk; idx += kAttnThreads) {
      const int tl = idx / kQk;
      const int m = idx % kQk;
      const std::size_t ko = static_cast<std::size_t>(j0 + tl) * d_qk + static_cast<std::size_t>(m);
      sh_k0[tl * kQkStride + m] = af_ldg(k_val_b + ko);
      sh_k1[tl * kQkStride + m] = af_ldg(k_lap_b + ko);
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kQkStride;
      const T* kjl = sh_k1 + lane * kQkStride;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll 8
      for (int mm = 0; mm < kQk; ++mm) {
        const T qxm = qix_s[mm];
        z = af_fma(qxm, kjx[mm], z);
        lzj = af_fma(qil_s[mm], kjx[mm], lzj);
        lzj = af_fma(qxm, kjl[mm], lzj);
      }
      if (j == i) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T* kig = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + static_cast<std::size_t>(i) * d_qk + qh0;
          const T* qig = qig_s + c * kQkStride;
#pragma unroll 8
          for (int mm = 0; mm < kQk; ++mm) {
            lzj = af_fma(T(2) * qig[mm], af_ldg(kig + mm), lzj);
          }
        }
      }
      s_arr[j] = z;
      inn_arr[j] = lzj;
      if (z > max_z)
        max_z = z;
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
    T* p_dst = (saved_probs != nullptr) ? (saved_probs + ((b * H + h) * ne_sz + static_cast<std::size_t>(i)) * ne_sz)
                                        : nullptr;
    for (int j = lane; j < ne; j += 32) {
      const T sj = s_arr[j] * inv_s;
      s_arr[j] = sj;
      if (p_dst != nullptr)
        p_dst[j] = sj;
    }
  }
  __syncwarp();
  const T s_ii = active_i ? s_arr[i] : T(0);

  T o_r[kVChunks]{};
  T l_r[kVChunks]{};
  T kb_r[kQkChunks]{};
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kJTile) {
    const int tile_n = (j0 + kJTile <= ne) ? kJTile : (ne - j0);
    for (int idx = tid; idx < tile_n * kQk; idx += kAttnThreads) {
      const int tl = idx / kQk;
      const int m = idx % kQk;
      sh_k0[tl * kQkStride + m] =
          af_ldg(k_val_b + static_cast<std::size_t>(j0 + tl) * d_qk + static_cast<std::size_t>(m));
    }
    for (int idx = tid; idx < tile_n * kVDim; idx += kAttnThreads) {
      const int tl = idx / kVDim;
      const int d = idx % kVDim;
      const std::size_t vo = static_cast<std::size_t>(j0 + tl) * d_v + static_cast<std::size_t>(d);
      sh_v0[tl * kVStride + d] = af_ldg(v_val_b + vo);
      sh_v1[tl * kVStride + d] = af_ldg(v_lap_b + vo);
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const T sj = s_arr[j0 + el];
        const T* vel = sh_v0 + el * kVStride;
        const T* vle = sh_v1 + el * kVStride;
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const int d = lane + 32 * k;
          if (d < kVDim) {
            o_r[k] = af_fma(sj, vel[d], o_r[k]);
            l_r[k] = af_fma(sj, vle[d], l_r[k]);
          }
        }
        const T* kel = sh_k0 + el * kQkStride;
#pragma unroll
        for (int k = 0; k < kQkChunks; ++k) {
          const int m = lane + 32 * k;
          if (m < kQk) {
            kb_r[k] = af_fma(sj, kel[m], kb_r[k]);
          }
        }
      }
    }
    __syncthreads();
  }

  T* a_base = active_i ? (a_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * d_v + vh0) : nullptr;
  if (active_i) {
    T* out0_dst =
        (saved_out0 != nullptr) ? (saved_out0 + (b * ne_sz + static_cast<std::size_t>(i)) * d_v + vh0) : nullptr;
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + 32 * k;
      if (d < kVDim) {
        a_base[d] = o_r[k];
        if (out0_dst != nullptr)
          out0_dst[d] = o_r[k];
      }
    }
  }

  T sum_s2_qdk2 = T(0);
#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di = (b_hm != nullptr)
                        ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                        : nullptr;
    const T* b_dj = (b_hm != nullptr)
                        ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                        : nullptr;
    const T* k_gradc_b = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + qh0;
    const T* v_gradc_b = v_5p.grad_ptr(b, static_cast<std::size_t>(c)) + vh0;
    const T* qig_c = qig_s + c * kQkStride;

    T mean_dq = T(0);
    T qdk_i = T(0);
    T dqc_i = T(0);
    if (active_i) {
      T mdq = T(0);
#pragma unroll
      for (int k = 0; k < kQkChunks; ++k) {
        const int m = lane + 32 * k;
        if (m < kQk)
          mdq = af_fma(qig_c[m], kb_r[k], mdq);
      }
      if (b_di != nullptr) {
        for (int j = lane; j < ne; j += 32)
          mdq = af_fma(s_arr[j], af_ldg(b_di + j), mdq);
      }
      mean_dq = warp_sum_af<T>(mdq);

      T qdk_part = (lane == 0 && b_dj != nullptr) ? af_ldg(b_dj + i) : T(0);
      T dqii_part = (lane == 0 && b_di != nullptr) ? af_ldg(b_di + i) : T(0);
      const T* kix_g = k_val_b + static_cast<std::size_t>(i) * d_qk;
      const T* kig_g = k_gradc_b + static_cast<std::size_t>(i) * d_qk;
#pragma unroll
      for (int k = 0; k < kQkChunks; ++k) {
        const int m = lane + 32 * k;
        if (m < kQk) {
          qdk_part = af_fma(qix_s[m], af_ldg(kig_g + m), qdk_part);
          dqii_part = af_fma(qig_c[m], af_ldg(kix_g + m), dqii_part);
        }
      }
      qdk_i = warp_sum_af<T>(qdk_part);
      dqc_i = warp_sum_af<T>(dqii_part) - mean_dq;
    }

    T doq_r[kVChunks]{};
#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kJTile) {
      const int tile_n = (e0 + kJTile <= ne) ? kJTile : (ne - e0);
      for (int idx = tid; idx < tile_n * kQk; idx += kAttnThreads) {
        const int tl = idx / kQk;
        const int m = idx % kQk;
        const std::size_t ko = static_cast<std::size_t>(e0 + tl) * d_qk + static_cast<std::size_t>(m);
        sh_k0[tl * kQkStride + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kQkStride + m] = af_ldg(k_gradc_b + ko);
      }
      for (int idx = tid; idx < tile_n * kVDim; idx += kAttnThreads) {
        const int tl = idx / kVDim;
        const int d = idx % kVDim;
        const std::size_t vo = static_cast<std::size_t>(e0 + tl) * d_v + static_cast<std::size_t>(d);
        sh_v0[tl * kVStride + d] = af_ldg(v_val_b + vo);
        sh_v1[tl * kVStride + d] = af_ldg(v_gradc_b + vo);
      }
      __syncthreads();

      if (active_i) {
        T s_e_lane = T(0);
        T dk_lane = T(0);
        T sdq_lane = T(0);
        if (lane < tile_n) {
          const int e = e0 + lane;
          T dq = (b_di != nullptr) ? af_ldg(b_di + e) : T(0);
          T dk = (b_dj != nullptr) ? af_ldg(b_dj + e) : T(0);
          const T* kex = sh_k0 + lane * kQkStride;
          const T* keg = sh_k1 + lane * kQkStride;
#pragma unroll 8
          for (int mm = 0; mm < kQk; ++mm) {
            dq = af_fma(qig_c[mm], kex[mm], dq);
            dk = af_fma(qix_s[mm], keg[mm], dk);
          }
          const T se = s_arr[e];
          const T dqc = dq - mean_dq;
          T cross = dqc * (-s_ii * qdk_i);
          if (e == i)
            cross = af_fma(dqc, qdk_i, cross);
          inn_arr[e] += (T(1) - T(2) * se) * dk * dk + dqc * dqc + T(2) * cross;
          sum_s2_qdk2 = af_fma(se * se, dk * dk, sum_s2_qdk2);
          s_e_lane = se;
          dk_lane = dk;
          sdq_lane = se * dqc;
        }
        for (int el = 0; el < tile_n; ++el) {
          const int e = e0 + el;
          const T se = __shfl_sync(kFullMask, s_e_lane, el);
          const T dk = __shfl_sync(kFullMask, dk_lane, el);
          const T sdq = __shfl_sync(kFullMask, sdq_lane, el);
          const T sq = se * dk;
          const T c_lap = T(2) * se * ((T(1) - se) * dk + ((e == i) ? dqc_i : T(0)));
          T* dst = a_base + (1 + static_cast<std::size_t>(3 * e + c)) * d_v;
          const T* ve_v = sh_v0 + el * kVStride;
          const T* ve_g = sh_v1 + el * kVStride;
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            const int d = lane + 32 * k;
            if (d < kVDim) {
              const T vval = ve_v[d];
              const T vgrad = ve_g[d];
              doq_r[k] = af_fma(sdq, vval, doq_r[k]);
              dst[d] = af_fma(sq, vval - o_r[k], se * vgrad);
              l_r[k] = af_fma(c_lap, vgrad, l_r[k]);
            }
          }
        }
      }
      __syncthreads();
    }

    if (active_i) {
      T* diag_dst = a_base + (1 + static_cast<std::size_t>(3 * i + c)) * d_v;
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const int d = lane + 32 * k;
        if (d < kVDim)
          diag_dst[d] += doq_r[k];
      }
    }
  }

  if (active_i) {
    sum_s2_qdk2 = warp_sum_af<T>(sum_s2_qdk2);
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

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kJTile) {
    const int tile_n = (j0 + kJTile <= ne) ? kJTile : (ne - j0);
    for (int idx = tid; idx < tile_n * kVDim; idx += kAttnThreads) {
      const int tl = idx / kVDim;
      const int d = idx % kVDim;
      sh_v0[tl * kVStride + d] =
          af_ldg(v_val_b + static_cast<std::size_t>(j0 + tl) * d_v + static_cast<std::size_t>(d));
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const T w_in = inn_arr[j0 + el];
        const T* vel = sh_v0 + el * kVStride;
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const int d = lane + 32 * k;
          if (d < kVDim)
            l_r[k] = af_fma(w_in, vel[d], l_r[k]);
        }
      }
    }
    __syncthreads();
  }

  if (active_i) {
    T* l_dst = a_base + (3 * ne_sz + 1) * d_v;
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + 32 * k;
      if (d < kVDim)
        l_dst[d] = l_r[k];
    }
  }
}

// Factored Dense-Q Attention Jet on token-major `q_tm[B_c, ne, 3*ne+2, d_qk]` & `a_tm[B_c, ne, 3*ne+2, d_v]`:
// Cooperative 4-warp SMEM `sh_k0, sh_k1, sh_v0, sh_v1` (ZERO global `k/v` loads in inner loop!)
// + 60x smaller token-major strides (`q_step_stride = 6*d_qk`, `v_step_stride = 6*d_v`)
// + SMEM `s_qg` `LDS.128` broadcast & paired `cqd`/`p_qg_ke` reduction (`4` SHFLs/coord vs `16`!) -> hits 100% DRAM
// floor!
template <typename T, bool ExactQk8V16 = false, bool HeadMajor = false, int JTile = kCoopJTile>
__global__ __launch_bounds__(
    kAttnThreads,
    (ExactQk8V16 && std::is_same_v<T, float>)
        ? 6
        : 4) void factored_dense_q_bias_attention_jet_tm_coop_kernel(std::size_t b_offset,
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
  if (bh_sub >= B_sub * H_sz)
    return;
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
  T* s_qg = scr;  // 48 aligned (`[2 sub_id][3 c][8 m]`, 16B-aligned!)
  T* s_arr = s_qg + 48;
  T* ir_arr = s_arr + ne;
  T* qix_s = ir_arr + ne;
  T* k_bar = qix_s + kMaxFastQk;
  T* qgi_s = k_bar + kMaxFastQk;
  T* u_bar = qgi_s + 3 * kMaxFastQk;
  T* c_coeff = u_bar + kMaxFastQk;
  T* g_cov = c_coeff + kMaxFastQk;
  T* s_meta = g_cov + kMaxFastQk * kMaxFastQk;  // 16 scalars (`mean_bi[3], bii[3], qgi_kbar[3]`)
  T* s_tsc = s_meta + 16;                       // 3 * (2 * JTile) (`bj`, `cqi`)
  T* s_ac = s_tsc + 3 * (2 * JTile);            // 3 * JTile (`ac`)

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + JTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + 3 * JTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + JTile * kMaxFastV;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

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
                 ? (q_tm + (((b * ne_sz + static_cast<std::size_t>(i)) * H_sz + static_cast<std::size_t>(h)) * n_pl) *
                               static_cast<std::size_t>(qk_dim))
                 : (q_tm + ((b * ne_sz + static_cast<std::size_t>(i)) * n_pl) * d_qk + qh0))
          : nullptr;
  T* a_base =
      active_i
          ? (HeadMajor
                 ? (a_tm + (((b * ne_sz + static_cast<std::size_t>(i)) * H_sz + static_cast<std::size_t>(h)) * n_pl) *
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
      if (z > max_z)
        max_z = z;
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
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
#pragma unroll
      for (int u = 0; u < (JTile / 8); ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl = idx >> 4;
        const int d = idx & 15;
        if (tl < tile_n) {
          sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      for (int idx = tid; idx < tile_n * v_dim; idx += kAttnThreads) {
        const int tl = idx / v_dim;
        const int d = idx % v_dim;
        sh_v0[tl * kMaxFastV + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl) * d_v + d));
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
          const T* b_di_row = b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz;
          for (int j = lane; j < ne; j += 32) {
            mb = af_fma(s_arr[j], af_ldg(b_di_row + j), mb);
          }
          mb = warp_sum_af<T>(mb);
        }
        if (lane == 0)
          s_meta[c] = mb;
        if (lane < 8) {
          qgi_s[c * kMaxFastQk + lane] =
              af_ldg(q_base + static_cast<std::size_t>(1 + 3 * i + c) * q_pl_stride + static_cast<std::size_t>(lane));
        }
      }
    }
    __syncwarp();
    if (active_i && lane < 3) {
      const int c = lane;
      const T* kig = k_grad0_b + static_cast<std::size_t>(c) * q_flat + static_cast<std::size_t>(i * d_qk);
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
    const T* qg_ptr =
        active_i ? (q_base + static_cast<std::size_t>(1 + 3 * sub_id) * q_pl_stride + static_cast<std::size_t>(lane8))
                 : nullptr;
    T* og_ptr =
        active_i
            ? (a_base + static_cast<std::size_t>(1 + 3 * sub_id) * v_pl_stride + static_cast<std::size_t>(sub_lane))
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
            sh_k1[(c * JTile + tl) * kMaxFastQk + m] = af_ldg(k_grad0_b + static_cast<std::size_t>(c) * q_flat + ko);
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
            sh_v1[(c * JTile + tl) * kMaxFastV + d] = af_ldg(v_grad0_b + static_cast<std::size_t>(c) * v_flat + vo);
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
              T bj_e =
                  (b_hm != nullptr)
                      ? af_ldg(b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz + e_t)
                      : T(0);
              const T* keg_e = sh_k1 + (c * JTile + tl) * kMaxFastQk;
#pragma unroll
              for (int m = 0; m < 8; ++m)
                bj_e = af_fma(qix_s[m], keg_e[m], bj_e);
              s_tsc[c * (2 * JTile) + tl] = bj_e;
              s_ac[c * JTile + tl] =
                  ((b_hm != nullptr)
                       ? af_ldg(b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz + e_t)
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
              for (int m = 0; m < 8; ++m)
                cqi_e = af_fma(qgi_c[m], kex_e[m], cqi_e);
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
                  ae ? af_ldg(q_e + static_cast<std::size_t>(c) * static_cast<std::size_t>(q_pl_stride)) : T(0);
              dst_p[p][c] = ae ? o_e[static_cast<std::size_t>(c) * static_cast<std::size_t>(v_pl_stride)] : T(0);
            }
          }

#pragma unroll
          for (int p = 0; p < kPrefE; ++p) {
            const int step = b_step + p;
            if (step >= n_steps)
              break;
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
              const T kg_or_kv = hi_gm ? (active_e ? sh_k1[(c * JTile + el) * kMaxFastQk + lane8] : T(0)) : kv_mk;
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
                qv[0] = q0.x;
                qv[1] = q0.y;
                qv[2] = q0.z;
                qv[3] = q0.w;
                qv[4] = q1.x;
                qv[5] = q1.y;
                qv[6] = q1.z;
                qv[7] = q1.w;
              } else {
                const double2* q2 = reinterpret_cast<const double2*>(qgs);
                const double2 a0 = q2[0], a1 = q2[1], a2 = q2[2], a3 = q2[3];
                qv[0] = a0.x;
                qv[1] = a0.y;
                qv[2] = a1.x;
                qv[3] = a1.y;
                qv[4] = a2.x;
                qv[5] = a2.y;
                qv[6] = a3.x;
                qv[7] = a3.y;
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
                if (e == i)
                  cd += ac;
                lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
                if (!hi_gm) {
                  u_loc = af_fma(s_sm, my_qg, u_loc);
                }
                if (sub_lane == 0) {
                  const T bii_c = s_meta[3 + c];
                  T ac_bii = ac * (-s_ii * bii_c);
                  if (e == i)
                    ac_bii = af_fma(ac, bii_c, ac_bii);
                  ir_add += T(2) * p_qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) + ac * ac +
                            T(2) * ac * cqi + T(2) * ac_bii;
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
          a_base[static_cast<std::size_t>(1 + 3 * i + c) * v_pl_stride + static_cast<std::size_t>(sub_lane)] +=
              ac_v_r[c];
        }
      }
    }
  } else {
#pragma unroll 1
    for (int c = 0; c < 3; ++c) {
      const T* b_di_row = (active_i && b_hm != nullptr)
                              ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                              : nullptr;
      const T* b_dj_row = (active_i && b_hm != nullptr)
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
          qgi_s[lane] =
              af_ldg(q_base + static_cast<std::size_t>(1 + 3 * i + c) * d_qk + static_cast<std::size_t>(lane));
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
      const T* qg_ptr =
          active_i ? (q_base + static_cast<std::size_t>(1 + c + 3 * sub_id) * d_qk + static_cast<std::size_t>(sub_lane))
                   : nullptr;
      T* og_ptr =
          active_i ? (a_base + static_cast<std::size_t>(1 + c + 3 * sub_id) * d_v + static_cast<std::size_t>(sub_lane))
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
                if (e == i)
                  cd += ac;
                lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
              }
              if (sub_lane < qk_dim) {
                u_loc = af_fma(s_sm, my_qg, u_loc);
              }
              if (sub_lane == 0) {
                T ac_bii = ac * (-s_ii * bii);
                if (e == i)
                  ac_bii = af_fma(ac, bii, ac_bii);
                ir_arr[e] += T(2) * qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) + ac * ac +
                             T(2) * ac * cqi + T(2) * ac_bii;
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
          a_base[static_cast<std::size_t>(1 + 3 * i + c) * d_v + static_cast<std::size_t>(sub_lane)] += ac_v_r;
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
          sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
        }
      }
    } else {
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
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
                                                                      T* __restrict__ saved_probs = nullptr,
                                                                      T* __restrict__ global_scr = nullptr) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H)
    return;
  const std::size_t b = b0 + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t warps_per_cta = static_cast<std::size_t>(blockDim.x) >> 5;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * warps_per_cta + static_cast<std::size_t>(wid);
  if (i >= ne)
    return;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;
  const std::size_t n_pl = 3 * ne + 2;

  extern __shared__ unsigned char smem_raw[];
  T* scr = (global_scr != nullptr) ? (global_scr + (bh_sub * ne + i) * warp_stride)
                                   : (reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * warp_stride);
  T* s_arr = scr;
  T* bj_cur = s_arr + ne;
  T* ir_arr = bj_cur + ne;
  T* o_row = ir_arr + ne;
  T* k_bar = o_row + v_dim;
  T* m_cov = k_bar + qk_dim;
  T* g_cov = m_cov + qk_dim * v_dim;
  T* u_bar = g_cov + qk_dim * qk_dim;
  T* c_coeff = u_bar + qk_dim;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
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
    if (z > max_z)
      max_z = z;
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
    if (saved_probs)
      saved_probs[((b * H + h) * ne + i) * ne + j] = s_arr[j];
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
      acc = af_fma(s_arr[j] * k_5p.val_ptr(b)[j * d_qk + qh0 + m], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        bj = af_fma(qix[m], kjg[m], bj);
      bj_cur[j] = bj;
      mean_bi = af_fma(s_arr[j], bi, mean_bi);
    }
    mean_bi = warp_sum_af<T>(mean_bi);
    __syncwarp();
    const T bii = bj_cur[i];
    const T* qgi = q_base + (1 + 3 * i + static_cast<std::size_t>(c)) * d_qk;
    T qgi_kbar = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m)
      qgi_kbar = af_fma(qgi[m], k_bar[m], qgi_kbar);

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
      if (j == i)
        ac_bii = af_fma(ac, bii, ac_bii);
      ir_arr[j] += T(2) * qg_kj + T(2) * bj * cqd + (T(1) - T(2) * s_arr[j]) * bj * bj + ac * ac + T(2) * ac * cqi +
                   T(2) * ac_bii;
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        cqd = af_fma(qge[m], kex[m] - k_bar[m], cqd);
      T* dst = a_base + (1 + ec) * d_v;
      for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
        T acc = dst[d] + af_fma(s_sm, vex[d] - o_row[d], sie * veg[d]);
        for (std::size_t m = 0; m < qk_dim; ++m)
          acc = af_fma(qge[m], m_cov[m * v_dim + d], acc);
        if (e == i) {
          for (std::size_t j = 0; j < ne; ++j) {
            const T ac_j = ((b_di != nullptr) ? b_di[j] : T(0)) - mean_bi;
            acc = af_fma(s_arr[j] * ac_j, v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
          }
        }
        dst[d] = acc;
        T cd = cqd + (T(1) - sie) * bj;
        if (e == i)
          cd += ((b_di != nullptr) ? b_di[i] : T(0)) - mean_bi;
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
    for (std::size_t n = 0; n < qk_dim; ++n)
      gk = af_fma(g_cov[m * qk_dim + n], k_bar[n], gk);
    c_coeff[m] = qil[m] - T(2) * gk - T(2) * u_bar[m];
  }
  __syncwarp();

  T mean_ir = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    T g_k2 = T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      T gk = T(0);
      for (std::size_t n = 0; n < qk_dim; ++n)
        gk = af_fma(g_cov[m * qk_dim + n], kjx[n], gk);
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
    for (std::size_t m = 0; m < qk_dim; ++m)
      acc = af_fma(c_coeff[m], m_cov[m * v_dim + d], acc);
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
                                      T* __restrict__ saved_post = nullptr,
                                      T* __restrict__ s_val_out = nullptr,
                                      T* __restrict__ alpha_out = nullptr,
                                      T* __restrict__ y_val_out = nullptr,
                                      T* __restrict__ y_lap_out = nullptr) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne)
    return;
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
        if (saved_pre)
          saved_pre[warp_id * C + c] = xv;
        yu_reg[idx] = xv;
        sc_reg[idx] = scale[c];
        ms = af_fma(xv, xv, ms);
      } else {
        yu_reg[idx] = T(0);
        sc_reg[idx] = T(0);
      }
    }
    const T s = af_rsqrt(warp_sum_af<T>(ms) * inv_c + kEps);
    if (s_val_out && lane == 0)
      s_val_out[warp_id] = s;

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
        if (saved_post)
          saved_post[warp_id * C + c] = ox;
        if (y_val_out)
          y_val_out[warp_id * C + c] = ox;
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
      if (alpha_out && lane == 0)
        alpha_out[warp_id * D + k] = alpha;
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
        const T lout = sc_reg[idx] * af_fma(s2 * sum_quad, yu_reg[idx], ly_reg[idx]);
        lx_ptr[c] = lout;
        if (y_lap_out)
          y_lap_out[warp_id * C + c] = lout;
      }
    }
  } else {
    T ms = T(0);
    for (std::size_t c = lane; c < C; c += 32) {
      const T xv = x_ptr[c];
      if (saved_pre)
        saved_pre[warp_id * C + c] = xv;
      ms = af_fma(xv, xv, ms);
    }
    const T s = af_rsqrt(warp_sum_af<T>(ms) * inv_c + kEps);
    if (s_val_out && lane == 0)
      s_val_out[warp_id] = s;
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
      if (alpha_out && lane == 0)
        alpha_out[warp_id * D + k] = alpha;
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
      if (saved_post)
        saved_post[warp_id * C + c] = ox;
      if (y_val_out)
        y_val_out[warp_id * C + c] = ox;
      const T lout = scale[c] * af_fma(s2 * sum_quad, yu, lx_ptr[c]);
      lx_ptr[c] = lout;
      if (y_lap_out)
        y_lap_out[warp_id * C + c] = lout;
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
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne)
    return;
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
      const T zv = ha_base[c] + hg_5p.val_ptr(b)[hg_off + c] + (bias_opt != nullptr ? bias_opt[c] : T(0));
      const T tv = af_tanh(zv);
      if (saved_tanh)
        saved_tanh[warp_id * C + c] = tv;
      const T dt = T(1) - tv * tv;
      dt_reg[p] = dt;
      d2t_reg[p] = T(-2) * tv * dt;
      const T av = a_base[c];
      if (saved_attended)
        saved_attended[warp_id * C + c] = av;
      const T anew = av + tv;
      if (saved_pre)
        saved_pre[warp_id * C + c] = anew;
      yu_reg[p] = anew;
      if constexpr (UseNorm) {
        ms = af_fma(anew, anew, ms);
      } else {
        a_base[c] = anew;
        if (saved_post)
          saved_post[warp_id * C + c] = anew;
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
        if (saved_post)
          saved_post[warp_id * C + c] = ox;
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
        if (ec == ec_i0)
          zg += hg_g[0][p];
        else if (ec == ec_i0 + 1)
          zg += hg_g[1][p];
        else if (ec == ec_i0 + 2)
          zg += hg_g[2][p];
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
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne)
    return;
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
__global__ __launch_bounds__(128, 4) void fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel(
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
  if (tok >= B_c * ne)
    return;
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
    if constexpr (UseNorm)
      s_ly[idx] = 0.0f;
  }
  if (tid < 16)
    s_sq[tid] = 0.0f;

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
    if (saved_attended)
      saved_attended[tok * 64 + static_cast<std::size_t>(tid)] = av;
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
    if (saved_tanh)
      saved_tanh[tok * 64 + static_cast<std::size_t>(tid)] = tv;
    const float dt = 1.0f - tv * tv;
    const float d2t = -2.0f * tv * dt;
    s_dt[tid] = dt;
    s_d2t[tid] = d2t;
    const float yu = s_A[tid] + tv;
    if (saved_pre)
      saved_pre[tok * 64 + static_cast<std::size_t>(tid)] = yu;
    s_yu[tid] = yu;
    if constexpr (UseNorm) {
      const float sc = (norm_scale != nullptr) ? __ldg(norm_scale + tid) : 1.0f;
      s_sc[tid] = sc;
      const float ms_w = warp_sum_af<float>(yu * yu);
      if (lane == 0)
        s_tmp2[wid] = ms_w;
    } else {
      dst_base[tid] = yu;
      if (saved_post)
        saved_post[tok * 64 + static_cast<std::size_t>(tid)] = yu;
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
      if (saved_post)
        saved_post[tok * 64 + static_cast<std::size_t>(tid)] = ox;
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
      const float4 v = (r < cur_p) ? *reinterpret_cast<const float4*>(a_tok + (1 + p0 + r) * 64 + c4)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(s_A + r * 68 + c4) = v;
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 8; ++c)
        acc[r][c] = 0.0f;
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
        for (int c = 0; c < 8; ++c)
          zg[c] = acc[r][c];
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
          if (tc == 0)
            sq_local += 3.0f * alpha * alpha - g2;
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
    if (tc == 0)
      s_sq[tr] = sq_local;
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
      if constexpr (UseNorm)
        ly_tot += s_ly[t_r * 64 + tid];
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
      if (lane == 0)
        s_tmp2[wid] = b_w;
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
      for (int t_r = 0; t_r < 16; ++t_r)
        sq_tot += s_sq[t_r];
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
__global__ void fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel(std::size_t B_c,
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
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne)
    return;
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
    if (ec == ec_i0) {
      zg0x += hgx0;
      zg0y += hgy0;
    } else if (ec == ec_i0 + 1) {
      zg0x += hgx1;
      zg0y += hgy1;
    } else if (ec == ec_i0 + 2) {
      zg0x += hgx2;
      zg0y += hgy2;
    }
    T zg1x = ha1.x, zg1y = ha1.y;
    const std::size_t ec1 = ec + 1;
    if (ec1 == ec_i0) {
      zg1x += hgx0;
      zg1y += hgy0;
    } else if (ec1 == ec_i0 + 1) {
      zg1x += hgx1;
      zg1y += hgy1;
    } else if (ec1 == ec_i0 + 2) {
      zg1x += hgx2;
      zg1y += hgy2;
    }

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
    if (ec == ec_i0) {
      zg0x += hgx0;
      zg0y += hgy0;
    } else if (ec == ec_i0 + 1) {
      zg0x += hgx1;
      zg0y += hgy1;
    } else if (ec == ec_i0 + 2) {
      zg0x += hgx2;
      zg0y += hgy2;
    }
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

// 4-warp (128-thread, 2-channel/thread `Vec2`) fused `tanh_res + RMSNorm` Jet for `C == 256`:
// Pipelined 2-`ec` loop halves CTA barriers, keeps registers ultra-lean in both FP32 & FP64,
// and optionally writes final output directly in spin-separated `ec`-major layout (`WriteSpinEc`).
template <typename T, bool UseNorm, bool WriteSpinEc = false>
__global__ __launch_bounds__(128, 4) void fused_sparse_add_tanh_res_rmsnorm_jet_tm_c256_kernel(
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
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t b = tok / ne;
  const std::size_t i = tok % ne;
  const std::size_t n_pl = D + 2;
  constexpr T kInvC = T(1) / T(256);
  constexpr T kEps = static_cast<T>(1e-5);

  __shared__ T s_red[4][4];  // [metric 0..3][warp 0..3]

  const Vec2* ha_v = reinterpret_cast<const Vec2*>(ha_tm + tok * n_pl * 256);
  Vec2* a_v = reinterpret_cast<Vec2*>(a_tm + tok * n_pl * 256);
  Vec2* dst_v = a_v;
  std::size_t dst_pl_stride = 128;
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 256) : 0;
    dst_v = reinterpret_cast<Vec2*>(a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * 256);
    dst_pl_stride = ns_ch * 128;
  }

  const std::size_t c0 = static_cast<std::size_t>(tid) * 2;
  const std::size_t hg_off = i * 256 + c0;

  const T sc0 = (UseNorm && norm_scale != nullptr) ? af_ldg(norm_scale + c0) : T(1);
  const T sc1 = (UseNorm && norm_scale != nullptr) ? af_ldg(norm_scale + c0 + 1) : T(1);
  const T b0 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0) : T(0);
  const T b1 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 1) : T(0);

  const Vec2 hav0 = ha_v[tid];
  const Vec2 av0 = a_v[tid];
  if (saved_attended) {
    saved_attended[tok * 256 + c0] = av0.x;
    saved_attended[tok * 256 + c0 + 1] = av0.y;
  }
  const T zv0 = hav0.x + af_ldg(hg_5p.val_ptr(b) + hg_off) + b0;
  const T zv1 = hav0.y + af_ldg(hg_5p.val_ptr(b) + hg_off + 1) + b1;
  const T tv0 = af_tanh(zv0);
  const T tv1 = af_tanh(zv1);
  if (saved_tanh) {
    saved_tanh[tok * 256 + c0] = tv0;
    saved_tanh[tok * 256 + c0 + 1] = tv1;
  }
  const T dt0 = T(1) - tv0 * tv0;
  const T dt1 = T(1) - tv1 * tv1;
  const T d2t0 = T(-2) * tv0 * dt0;
  const T d2t1 = T(-2) * tv1 * dt1;

  T yu0 = av0.x + tv0;
  T yu1 = av0.y + tv1;
  if (saved_pre) {
    saved_pre[tok * 256 + c0] = yu0;
    saved_pre[tok * 256 + c0 + 1] = yu1;
  }

  T s = T(1), s2 = T(1);
  if constexpr (UseNorm) {
    const T w_ms = warp_sum_af<T>(af_fma(yu0, yu0, yu1 * yu1));
    if (lane == 0)
      s_red[0][wid] = w_ms;
    __syncthreads();
    const T tot_ms = (s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3]);
    __syncthreads();
    s = af_rsqrt(tot_ms * kInvC + kEps);
    s2 = s * s;
    yu0 *= s;
    yu1 *= s;
    Vec2 out_x;
    out_x.x = sc0 * yu0;
    out_x.y = sc1 * yu1;
    dst_v[tid] = out_x;
    if (saved_post) {
      saved_post[tok * 256 + c0] = out_x.x;
      saved_post[tok * 256 + c0 + 1] = out_x.y;
    }
  } else {
    Vec2 out_x;
    out_x.x = yu0;
    out_x.y = yu1;
    dst_v[tid] = out_x;
    if (saved_post) {
      saved_post[tok * 256 + c0] = out_x.x;
      saved_post[tok * 256 + c0 + 1] = out_x.y;
    }
  }

  const T* hg_g0p = hg_5p.grad_ptr(b, 0) + hg_off;
  const T* hg_g1p = hg_5p.grad_ptr(b, 1) + hg_off;
  const T* hg_g2p = hg_5p.grad_ptr(b, 2) + hg_off;
  const T hgx0 = af_ldg(hg_g0p), hgy0 = af_ldg(hg_g0p + 1);
  const T hgx1 = af_ldg(hg_g1p), hgy1 = af_ldg(hg_g1p + 1);
  const T hgx2 = af_ldg(hg_g2p), hgy2 = af_ldg(hg_g2p + 1);
  const T sc0_s = sc0 * s;
  const T sc1_s = sc1 * s;

  const std::size_t ec_i0 = 3 * i;
  T g_norm2_0 = T(0), g_norm2_1 = T(0);
  T ly0 = T(0), ly1 = T(0);
  T sum_quad = T(0);

  std::size_t ec = 0;
  for (; ec + 1 < D; ec += 2) {
    const Vec2 ha0 = ha_v[(1 + ec) * 128 + tid];
    const Vec2 ha1 = ha_v[(2 + ec) * 128 + tid];
    const Vec2 ao0 = a_v[(1 + ec) * 128 + tid];
    const Vec2 ao1 = a_v[(2 + ec) * 128 + tid];

    T zg0x = ha0.x, zg0y = ha0.y;
    if (ec == ec_i0) {
      zg0x += hgx0;
      zg0y += hgy0;
    } else if (ec == ec_i0 + 1) {
      zg0x += hgx1;
      zg0y += hgy1;
    } else if (ec == ec_i0 + 2) {
      zg0x += hgx2;
      zg0y += hgy2;
    }
    T zg1x = ha1.x, zg1y = ha1.y;
    const std::size_t ec1 = ec + 1;
    if (ec1 == ec_i0) {
      zg1x += hgx0;
      zg1y += hgy0;
    } else if (ec1 == ec_i0 + 1) {
      zg1x += hgx1;
      zg1y += hgy1;
    } else if (ec1 == ec_i0 + 2) {
      zg1x += hgx2;
      zg1y += hgy2;
    }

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
      if (lane == 0) {
        s_red[0][wid] = al0;
        s_red[1][wid] = q0;
        s_red[2][wid] = al1;
        s_red[3][wid] = q1;
      }
      __syncthreads();
      const T alpha0 = ((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) * kInvC;
      const T g2_0 = ((s_red[1][0] + s_red[1][1]) + (s_red[1][2] + s_red[1][3])) * kInvC;
      const T alpha1 = ((s_red[2][0] + s_red[2][1]) + (s_red[2][2] + s_red[2][3])) * kInvC;
      const T g2_1 = ((s_red[3][0] + s_red[3][1]) + (s_red[3][2] + s_red[3][3])) * kInvC;
      __syncthreads();
      sum_quad += (T(3) * alpha0 * alpha0 - g2_0) + (T(3) * alpha1 * alpha1 - g2_1);
      const T n2a0 = T(-2) * s2 * alpha0;
      const T n2a1 = T(-2) * s2 * alpha1;
      Vec2 w0, w1;
      w0.x = sc0_s * (g0x - yu0 * alpha0);
      w0.y = sc1_s * (g0y - yu1 * alpha0);
      w1.x = sc0_s * (g1x - yu0 * alpha1);
      w1.y = sc1_s * (g1y - yu1 * alpha1);
      dst_v[(1 + ec) * dst_pl_stride + tid] = w0;
      dst_v[(2 + ec) * dst_pl_stride + tid] = w1;
      ly0 = af_fma(n2a1, g1x, af_fma(n2a0, g0x, ly0));
      ly1 = af_fma(n2a1, g1y, af_fma(n2a0, g0y, ly1));
    } else {
      Vec2 w0, w1;
      w0.x = g0x;
      w0.y = g0y;
      w1.x = g1x;
      w1.y = g1y;
      dst_v[(1 + ec) * dst_pl_stride + tid] = w0;
      dst_v[(2 + ec) * dst_pl_stride + tid] = w1;
    }
  }
  if (ec < D) {
    const Vec2 ha0 = ha_v[(1 + ec) * 128 + tid];
    const Vec2 ao0 = a_v[(1 + ec) * 128 + tid];
    T zg0x = ha0.x, zg0y = ha0.y;
    if (ec == ec_i0) {
      zg0x += hgx0;
      zg0y += hgy0;
    } else if (ec == ec_i0 + 1) {
      zg0x += hgx1;
      zg0y += hgy1;
    } else if (ec == ec_i0 + 2) {
      zg0x += hgx2;
      zg0y += hgy2;
    }
    g_norm2_0 = af_fma(zg0x, zg0x, g_norm2_0);
    g_norm2_1 = af_fma(zg0y, zg0y, g_norm2_1);
    const T g0x = af_fma(dt0, zg0x, ao0.x);
    const T g0y = af_fma(dt1, zg0y, ao0.y);
    if constexpr (UseNorm) {
      T al0 = warp_sum_af<T>(af_fma(yu0, g0x, yu1 * g0y));
      T q0 = warp_sum_af<T>(af_fma(g0x, g0x, g0y * g0y));
      if (lane == 0) {
        s_red[0][wid] = al0;
        s_red[1][wid] = q0;
      }
      __syncthreads();
      const T alpha0 = ((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) * kInvC;
      const T g2_0 = ((s_red[1][0] + s_red[1][1]) + (s_red[1][2] + s_red[1][3])) * kInvC;
      __syncthreads();
      sum_quad += T(3) * alpha0 * alpha0 - g2_0;
      const T n2a0 = T(-2) * s2 * alpha0;
      Vec2 w0;
      w0.x = sc0_s * (g0x - yu0 * alpha0);
      w0.y = sc1_s * (g0y - yu1 * alpha0);
      dst_v[(1 + ec) * dst_pl_stride + tid] = w0;
      ly0 = af_fma(n2a0, g0x, ly0);
      ly1 = af_fma(n2a0, g0y, ly1);
    } else {
      Vec2 w0;
      w0.x = g0x;
      w0.y = g0y;
      dst_v[(1 + ec) * dst_pl_stride + tid] = w0;
    }
  }

  const Vec2 hal = ha_v[(D + 1) * 128 + tid];
  const Vec2 aol = a_v[(D + 1) * 128 + tid];
  const T zl0 = hal.x + af_ldg(hg_5p.lap_ptr(b) + hg_off);
  const T zl1 = hal.y + af_ldg(hg_5p.lap_ptr(b) + hg_off + 1);
  const T al0 = aol.x + af_fma(dt0, zl0, d2t0 * g_norm2_0);
  const T al1 = aol.y + af_fma(dt1, zl1, d2t1 * g_norm2_1);
  if constexpr (UseNorm) {
    const T b_w = warp_sum_af<T>(af_fma(yu0, al0, yu1 * al1));
    if (lane == 0)
      s_red[0][wid] = b_w;
    __syncthreads();
    const T beta = ((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) * kInvC;
    Vec2 out_l;
    out_l.x = sc0 * af_fma(s2 * sum_quad, yu0, ly0 + s * (al0 - yu0 * beta));
    out_l.y = sc1 * af_fma(s2 * sum_quad, yu1, ly1 + s * (al1 - yu1 * beta));
    dst_v[(D + 1) * dst_pl_stride + tid] = out_l;
  } else {
    Vec2 out_l;
    out_l.x = al0;
    out_l.y = al1;
    dst_v[(D + 1) * dst_pl_stride + tid] = out_l;
  }
}

// 1-warp (32-thread, `float4` 128-bit) fused `tanh_res + RMSNorm` Jet for FP32 `C == 96` or `128`:
// Zero `__syncthreads()`, on-demand sparse `hg_g` loads (lean registers), full 128-bit coalescing,
// and optional direct `WriteSpinEc` output!
template <int C_FIXED, bool UseNorm, bool WriteSpinEc = false>
__global__ __launch_bounds__(128, 4) void fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp32_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    ConstDeviceJetView<float> hg_5p,
    const float* __restrict__ bias_opt,
    const float* __restrict__ ha_tm,
    const float* __restrict__ norm_scale,
    float* __restrict__ a_tm,
    float* __restrict__ a_spin_ec_out = nullptr,
    std::size_t ns0 = 0,
    float* __restrict__ saved_attended = nullptr,
    float* __restrict__ saved_tanh = nullptr,
    float* __restrict__ saved_pre = nullptr,
    float* __restrict__ saved_post = nullptr) {
  static_assert(C_FIXED == 96 || C_FIXED == 128);
  constexpr int kVecs = C_FIXED / 4;
  constexpr float kInvC = 1.0f / static_cast<float>(C_FIXED);
  constexpr float kEps = 1.0e-5f;

  const std::size_t tok = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (tok >= B_c * ne)
    return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const bool active = (lane < kVecs);
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t n_pl = D + 2;

  const float4* ha_v = reinterpret_cast<const float4*>(ha_tm + tok * n_pl * C_FIXED);
  float4* a_v = reinterpret_cast<float4*>(a_tm + tok * n_pl * C_FIXED);
  float4* dst_v = a_v;
  std::size_t dst_pl_stride = static_cast<std::size_t>(kVecs);
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * C_FIXED) : 0;
    dst_v = reinterpret_cast<float4*>(a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * C_FIXED);
    dst_pl_stride = ns_ch * static_cast<std::size_t>(kVecs);
  }

  const std::size_t c0 = static_cast<std::size_t>(lane) * 4;
  const std::size_t hg_off = i * C_FIXED + c0;

  float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
  float dt0 = 0.0f, dt1 = 0.0f, dt2 = 0.0f, dt3 = 0.0f;
  float d2t0 = 0.0f, d2t1 = 0.0f, d2t2 = 0.0f, d2t3 = 0.0f;
  float yu0 = 0.0f, yu1 = 0.0f, yu2 = 0.0f, yu3 = 0.0f;
  float ms = 0.0f;

  if (active) {
    if constexpr (UseNorm) {
      if (norm_scale != nullptr) {
        sc0 = af_ldg(norm_scale + c0 + 0);
        sc1 = af_ldg(norm_scale + c0 + 1);
        sc2 = af_ldg(norm_scale + c0 + 2);
        sc3 = af_ldg(norm_scale + c0 + 3);
      } else {
        sc0 = sc1 = sc2 = sc3 = 1.0f;
      }
    }
    const float b0 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 0) : 0.0f;
    const float b1 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 1) : 0.0f;
    const float b2 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 2) : 0.0f;
    const float b3 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 3) : 0.0f;

    const float4 hav0 = ha_v[lane];
    const float4 av0 = a_v[lane];
    if (saved_attended) {
      saved_attended[tok * C_FIXED + c0 + 0] = av0.x;
      saved_attended[tok * C_FIXED + c0 + 1] = av0.y;
      saved_attended[tok * C_FIXED + c0 + 2] = av0.z;
      saved_attended[tok * C_FIXED + c0 + 3] = av0.w;
    }
    const float* hgv = hg_5p.val_ptr(b) + hg_off;
    const float tv0 = af_tanh(hav0.x + af_ldg(hgv + 0) + b0);
    const float tv1 = af_tanh(hav0.y + af_ldg(hgv + 1) + b1);
    const float tv2 = af_tanh(hav0.z + af_ldg(hgv + 2) + b2);
    const float tv3 = af_tanh(hav0.w + af_ldg(hgv + 3) + b3);
    if (saved_tanh) {
      saved_tanh[tok * C_FIXED + c0 + 0] = tv0;
      saved_tanh[tok * C_FIXED + c0 + 1] = tv1;
      saved_tanh[tok * C_FIXED + c0 + 2] = tv2;
      saved_tanh[tok * C_FIXED + c0 + 3] = tv3;
    }
    dt0 = 1.0f - tv0 * tv0;
    dt1 = 1.0f - tv1 * tv1;
    dt2 = 1.0f - tv2 * tv2;
    dt3 = 1.0f - tv3 * tv3;
    d2t0 = -2.0f * tv0 * dt0;
    d2t1 = -2.0f * tv1 * dt1;
    d2t2 = -2.0f * tv2 * dt2;
    d2t3 = -2.0f * tv3 * dt3;

    yu0 = av0.x + tv0;
    yu1 = av0.y + tv1;
    yu2 = av0.z + tv2;
    yu3 = av0.w + tv3;
    if (saved_pre) {
      saved_pre[tok * C_FIXED + c0 + 0] = yu0;
      saved_pre[tok * C_FIXED + c0 + 1] = yu1;
      saved_pre[tok * C_FIXED + c0 + 2] = yu2;
      saved_pre[tok * C_FIXED + c0 + 3] = yu3;
    }
    if constexpr (UseNorm) {
      ms = af_fma(yu0, yu0, af_fma(yu1, yu1, af_fma(yu2, yu2, yu3 * yu3)));
    } else {
      dst_v[lane] = make_float4(yu0, yu1, yu2, yu3);
      if (saved_post) {
        saved_post[tok * C_FIXED + c0 + 0] = yu0;
        saved_post[tok * C_FIXED + c0 + 1] = yu1;
        saved_post[tok * C_FIXED + c0 + 2] = yu2;
        saved_post[tok * C_FIXED + c0 + 3] = yu3;
      }
    }
  }

  float s = 1.0f, s2 = 1.0f;
  if constexpr (UseNorm) {
    s = af_rsqrt(warp_sum_af<float>(ms) * kInvC + kEps);
    s2 = s * s;
    if (active) {
      yu0 *= s;
      yu1 *= s;
      yu2 *= s;
      yu3 *= s;
      const float4 ox = make_float4(sc0 * yu0, sc1 * yu1, sc2 * yu2, sc3 * yu3);
      dst_v[lane] = ox;
      if (saved_post) {
        saved_post[tok * C_FIXED + c0 + 0] = ox.x;
        saved_post[tok * C_FIXED + c0 + 1] = ox.y;
        saved_post[tok * C_FIXED + c0 + 2] = ox.z;
        saved_post[tok * C_FIXED + c0 + 3] = ox.w;
      }
    }
  }

  const float sc0_s = sc0 * s, sc1_s = sc1 * s, sc2_s = sc2 * s, sc3_s = sc3 * s;
  const std::size_t ec_i0 = 3 * i;
  float gn2_0 = 0.0f, gn2_1 = 0.0f, gn2_2 = 0.0f, gn2_3 = 0.0f;
  float ly0 = 0.0f, ly1 = 0.0f, ly2 = 0.0f, ly3 = 0.0f;
  float sum_quad = 0.0f;

#pragma unroll 1
  for (std::size_t ec = 0; ec < D; ++ec) {
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float a_loc = 0.0f, g2_loc = 0.0f;
    if (active) {
      const float4 ha = ha_v[(1 + ec) * kVecs + lane];
      const float4 ao = a_v[(1 + ec) * kVecs + lane];
      float z0 = ha.x, z1 = ha.y, z2 = ha.z, z3 = ha.w;
      if (ec >= ec_i0 && ec < ec_i0 + 3) {
        const float* hgg = hg_5p.grad_ptr(b, ec - ec_i0) + hg_off;
        z0 += af_ldg(hgg + 0);
        z1 += af_ldg(hgg + 1);
        z2 += af_ldg(hgg + 2);
        z3 += af_ldg(hgg + 3);
      }
      gn2_0 = af_fma(z0, z0, gn2_0);
      gn2_1 = af_fma(z1, z1, gn2_1);
      gn2_2 = af_fma(z2, z2, gn2_2);
      gn2_3 = af_fma(z3, z3, gn2_3);
      g0 = af_fma(dt0, z0, ao.x);
      g1 = af_fma(dt1, z1, ao.y);
      g2 = af_fma(dt2, z2, ao.z);
      g3 = af_fma(dt3, z3, ao.w);
      if constexpr (UseNorm) {
        a_loc = af_fma(yu0, g0, af_fma(yu1, g1, af_fma(yu2, g2, yu3 * g3)));
        g2_loc = af_fma(g0, g0, af_fma(g1, g1, af_fma(g2, g2, g3 * g3)));
      } else {
        dst_v[(1 + ec) * dst_pl_stride + lane] = make_float4(g0, g1, g2, g3);
      }
    }
    if constexpr (UseNorm) {
      const float alpha = warp_sum_af<float>(a_loc) * kInvC;
      const float g2v = warp_sum_af<float>(g2_loc) * kInvC;
      sum_quad += 3.0f * alpha * alpha - g2v;
      if (active) {
        const float neg_2s2_a = -2.0f * s2 * alpha;
        dst_v[(1 + ec) * dst_pl_stride + lane] = make_float4(sc0_s * (g0 - yu0 * alpha), sc1_s * (g1 - yu1 * alpha),
                                                             sc2_s * (g2 - yu2 * alpha), sc3_s * (g3 - yu3 * alpha));
        ly0 = af_fma(neg_2s2_a, g0, ly0);
        ly1 = af_fma(neg_2s2_a, g1, ly1);
        ly2 = af_fma(neg_2s2_a, g2, ly2);
        ly3 = af_fma(neg_2s2_a, g3, ly3);
      }
    }
  }

  float al0 = 0.0f, al1 = 0.0f, al2 = 0.0f, al3 = 0.0f;
  float beta_loc = 0.0f;
  if (active) {
    const float4 hal = ha_v[(D + 1) * kVecs + lane];
    const float4 aol = a_v[(D + 1) * kVecs + lane];
    const float* hgl = hg_5p.lap_ptr(b) + hg_off;
    al0 = aol.x + af_fma(dt0, hal.x + af_ldg(hgl + 0), d2t0 * gn2_0);
    al1 = aol.y + af_fma(dt1, hal.y + af_ldg(hgl + 1), d2t1 * gn2_1);
    al2 = aol.z + af_fma(dt2, hal.z + af_ldg(hgl + 2), d2t2 * gn2_2);
    al3 = aol.w + af_fma(dt3, hal.w + af_ldg(hgl + 3), d2t3 * gn2_3);
    if constexpr (UseNorm) {
      beta_loc = af_fma(yu0, al0, af_fma(yu1, al1, af_fma(yu2, al2, yu3 * al3)));
    } else {
      dst_v[(D + 1) * dst_pl_stride + lane] = make_float4(al0, al1, al2, al3);
    }
  }
  if constexpr (UseNorm) {
    const float beta = warp_sum_af<float>(beta_loc) * kInvC;
    if (active) {
      const float s2q = s2 * sum_quad;
      dst_v[(D + 1) * dst_pl_stride + lane] = make_float4(
          sc0 * af_fma(s2q, yu0, ly0 + s * (al0 - yu0 * beta)), sc1 * af_fma(s2q, yu1, ly1 + s * (al1 - yu1 * beta)),
          sc2 * af_fma(s2q, yu2, ly2 + s * (al2 - yu2 * beta)), sc3 * af_fma(s2q, yu3, ly3 + s * (al3 - yu3 * beta)));
    }
  }
}

// 2-warp (64-thread, `double2` 128-bit) pipelined 2-`ec` fused `tanh_res + RMSNorm` Jet for FP64
// `C == 96` or `128`: cuts register count ~3.6x vs generic 1-warp kernel, eliminates spills, and
// uses 100% 128-bit `LDG.128`/`STG.128` with optional `WriteSpinEc`!
template <int C_FIXED, bool UseNorm, bool WriteSpinEc = false>
__global__ __launch_bounds__(64, 6) void fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp64_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t D,
    ConstDeviceJetView<double> hg_5p,
    const double* __restrict__ bias_opt,
    const double* __restrict__ ha_tm,
    const double* __restrict__ norm_scale,
    double* __restrict__ a_tm,
    double* __restrict__ a_spin_ec_out = nullptr,
    std::size_t ns0 = 0,
    double* __restrict__ saved_attended = nullptr,
    double* __restrict__ saved_tanh = nullptr,
    double* __restrict__ saved_pre = nullptr,
    double* __restrict__ saved_post = nullptr) {
  static_assert(C_FIXED == 96 || C_FIXED == 128);
  constexpr int kVecs = C_FIXED / 2;
  constexpr double kInvC = 1.0 / static_cast<double>(C_FIXED);
  constexpr double kEps = 1.0e-5;

  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const bool active = (tid < kVecs);
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t n_pl = D + 2;

  __shared__ double s_red[4][2];

  const double2* ha_v = reinterpret_cast<const double2*>(ha_tm + tok * n_pl * C_FIXED);
  double2* a_v = reinterpret_cast<double2*>(a_tm + tok * n_pl * C_FIXED);
  double2* dst_v = a_v;
  std::size_t dst_pl_stride = static_cast<std::size_t>(kVecs);
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * C_FIXED) : 0;
    dst_v = reinterpret_cast<double2*>(a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * C_FIXED);
    dst_pl_stride = ns_ch * static_cast<std::size_t>(kVecs);
  }

  const std::size_t c0 = static_cast<std::size_t>(tid) * 2;
  const std::size_t hg_off = i * C_FIXED + c0;

  double sc0 = 0.0, sc1 = 0.0;
  double dt0 = 0.0, dt1 = 0.0;
  double d2t0 = 0.0, d2t1 = 0.0;
  double yu0 = 0.0, yu1 = 0.0;
  double ms = 0.0;

  if (active) {
    if constexpr (UseNorm) {
      sc0 = (norm_scale != nullptr) ? af_ldg(norm_scale + c0 + 0) : 1.0;
      sc1 = (norm_scale != nullptr) ? af_ldg(norm_scale + c0 + 1) : 1.0;
    }
    const double b0 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 0) : 0.0;
    const double b1 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0 + 1) : 0.0;

    const double2 hav0 = ha_v[tid];
    const double2 av0 = a_v[tid];
    if (saved_attended) {
      saved_attended[tok * C_FIXED + c0 + 0] = av0.x;
      saved_attended[tok * C_FIXED + c0 + 1] = av0.y;
    }
    const double* hgv = hg_5p.val_ptr(b) + hg_off;
    const double tv0 = af_tanh(hav0.x + af_ldg(hgv + 0) + b0);
    const double tv1 = af_tanh(hav0.y + af_ldg(hgv + 1) + b1);
    if (saved_tanh) {
      saved_tanh[tok * C_FIXED + c0 + 0] = tv0;
      saved_tanh[tok * C_FIXED + c0 + 1] = tv1;
    }
    dt0 = 1.0 - tv0 * tv0;
    dt1 = 1.0 - tv1 * tv1;
    d2t0 = -2.0 * tv0 * dt0;
    d2t1 = -2.0 * tv1 * dt1;

    yu0 = av0.x + tv0;
    yu1 = av0.y + tv1;
    if (saved_pre) {
      saved_pre[tok * C_FIXED + c0 + 0] = yu0;
      saved_pre[tok * C_FIXED + c0 + 1] = yu1;
    }
    if constexpr (UseNorm) {
      ms = af_fma(yu0, yu0, yu1 * yu1);
    } else {
      dst_v[tid] = make_double2(yu0, yu1);
      if (saved_post) {
        saved_post[tok * C_FIXED + c0 + 0] = yu0;
        saved_post[tok * C_FIXED + c0 + 1] = yu1;
      }
    }
  }

  double s = 1.0, s2 = 1.0;
  if constexpr (UseNorm) {
    const double w_ms = warp_sum_af<double>(ms);
    if (lane == 0)
      s_red[0][wid] = w_ms;
    __syncthreads();
    s = af_rsqrt((s_red[0][0] + s_red[0][1]) * kInvC + kEps);
    __syncthreads();
    s2 = s * s;
    if (active) {
      yu0 *= s;
      yu1 *= s;
      const double2 ox = make_double2(sc0 * yu0, sc1 * yu1);
      dst_v[tid] = ox;
      if (saved_post) {
        saved_post[tok * C_FIXED + c0 + 0] = ox.x;
        saved_post[tok * C_FIXED + c0 + 1] = ox.y;
      }
    }
  }

  const double sc0_s = sc0 * s, sc1_s = sc1 * s;
  const std::size_t ec_i0 = 3 * i;
  double gn2_0 = 0.0, gn2_1 = 0.0;
  double ly0 = 0.0, ly1 = 0.0;
  double sum_quad = 0.0;

  std::size_t ec = 0;
  for (; ec + 1 < D; ec += 2) {
    double g0x = 0.0, g0y = 0.0, g1x = 0.0, g1y = 0.0;
    double a0_loc = 0.0, g20_loc = 0.0, a1_loc = 0.0, g21_loc = 0.0;
    if (active) {
      const double2 ha0 = ha_v[(1 + ec) * kVecs + tid];
      const double2 ha1 = ha_v[(2 + ec) * kVecs + tid];
      const double2 ao0 = a_v[(1 + ec) * kVecs + tid];
      const double2 ao1 = a_v[(2 + ec) * kVecs + tid];
      double z0x = ha0.x, z0y = ha0.y;
      double z1x = ha1.x, z1y = ha1.y;
      if (ec >= ec_i0 && ec < ec_i0 + 3) {
        const double* hgg = hg_5p.grad_ptr(b, ec - ec_i0) + hg_off;
        z0x += af_ldg(hgg + 0);
        z0y += af_ldg(hgg + 1);
      }
      if (ec + 1 >= ec_i0 && ec + 1 < ec_i0 + 3) {
        const double* hgg = hg_5p.grad_ptr(b, ec + 1 - ec_i0) + hg_off;
        z1x += af_ldg(hgg + 0);
        z1y += af_ldg(hgg + 1);
      }
      gn2_0 = af_fma(z0x, z0x, af_fma(z1x, z1x, gn2_0));
      gn2_1 = af_fma(z0y, z0y, af_fma(z1y, z1y, gn2_1));
      g0x = af_fma(dt0, z0x, ao0.x);
      g0y = af_fma(dt1, z0y, ao0.y);
      g1x = af_fma(dt0, z1x, ao1.x);
      g1y = af_fma(dt1, z1y, ao1.y);
      if constexpr (UseNorm) {
        a0_loc = af_fma(yu0, g0x, yu1 * g0y);
        g20_loc = af_fma(g0x, g0x, g0y * g0y);
        a1_loc = af_fma(yu0, g1x, yu1 * g1y);
        g21_loc = af_fma(g1x, g1x, g1y * g1y);
      } else {
        dst_v[(1 + ec) * dst_pl_stride + tid] = make_double2(g0x, g0y);
        dst_v[(2 + ec) * dst_pl_stride + tid] = make_double2(g1x, g1y);
      }
    }
    if constexpr (UseNorm) {
      const double wa0 = warp_sum_af<double>(a0_loc);
      const double wg0 = warp_sum_af<double>(g20_loc);
      const double wa1 = warp_sum_af<double>(a1_loc);
      const double wg1 = warp_sum_af<double>(g21_loc);
      if (lane == 0) {
        s_red[0][wid] = wa0;
        s_red[1][wid] = wg0;
        s_red[2][wid] = wa1;
        s_red[3][wid] = wg1;
      }
      __syncthreads();
      const double alpha0 = (s_red[0][0] + s_red[0][1]) * kInvC;
      const double g20 = (s_red[1][0] + s_red[1][1]) * kInvC;
      const double alpha1 = (s_red[2][0] + s_red[2][1]) * kInvC;
      const double g21 = (s_red[3][0] + s_red[3][1]) * kInvC;
      sum_quad += (3.0 * alpha0 * alpha0 - g20) + (3.0 * alpha1 * alpha1 - g21);
      if (active) {
        dst_v[(1 + ec) * dst_pl_stride + tid] =
            make_double2(sc0_s * (g0x - yu0 * alpha0), sc1_s * (g0y - yu1 * alpha0));
        dst_v[(2 + ec) * dst_pl_stride + tid] =
            make_double2(sc0_s * (g1x - yu0 * alpha1), sc1_s * (g1y - yu1 * alpha1));
        const double n20 = -2.0 * s2 * alpha0;
        const double n21 = -2.0 * s2 * alpha1;
        ly0 = af_fma(n20, g0x, af_fma(n21, g1x, ly0));
        ly1 = af_fma(n20, g0y, af_fma(n21, g1y, ly1));
      }
      __syncthreads();
    }
  }
  if (ec < D) {
    double g0x = 0.0, g0y = 0.0;
    double a0_loc = 0.0, g20_loc = 0.0;
    if (active) {
      const double2 ha0 = ha_v[(1 + ec) * kVecs + tid];
      const double2 ao0 = a_v[(1 + ec) * kVecs + tid];
      double z0x = ha0.x, z0y = ha0.y;
      if (ec >= ec_i0 && ec < ec_i0 + 3) {
        const double* hgg = hg_5p.grad_ptr(b, ec - ec_i0) + hg_off;
        z0x += af_ldg(hgg + 0);
        z0y += af_ldg(hgg + 1);
      }
      gn2_0 = af_fma(z0x, z0x, gn2_0);
      gn2_1 = af_fma(z0y, z0y, gn2_1);
      g0x = af_fma(dt0, z0x, ao0.x);
      g0y = af_fma(dt1, z0y, ao0.y);
      if constexpr (UseNorm) {
        a0_loc = af_fma(yu0, g0x, yu1 * g0y);
        g20_loc = af_fma(g0x, g0x, g0y * g0y);
      } else {
        dst_v[(1 + ec) * dst_pl_stride + tid] = make_double2(g0x, g0y);
      }
    }
    if constexpr (UseNorm) {
      const double wa0 = warp_sum_af<double>(a0_loc);
      const double wg0 = warp_sum_af<double>(g20_loc);
      if (lane == 0) {
        s_red[0][wid] = wa0;
        s_red[1][wid] = wg0;
      }
      __syncthreads();
      const double alpha0 = (s_red[0][0] + s_red[0][1]) * kInvC;
      const double g20 = (s_red[1][0] + s_red[1][1]) * kInvC;
      sum_quad += 3.0 * alpha0 * alpha0 - g20;
      if (active) {
        dst_v[(1 + ec) * dst_pl_stride + tid] =
            make_double2(sc0_s * (g0x - yu0 * alpha0), sc1_s * (g0y - yu1 * alpha0));
        const double n20 = -2.0 * s2 * alpha0;
        ly0 = af_fma(n20, g0x, ly0);
        ly1 = af_fma(n20, g0y, ly1);
      }
      __syncthreads();
    }
  }

  double al0 = 0.0, al1 = 0.0;
  double beta_loc = 0.0;
  if (active) {
    const double2 hal = ha_v[(D + 1) * kVecs + tid];
    const double2 aol = a_v[(D + 1) * kVecs + tid];
    const double* hgl = hg_5p.lap_ptr(b) + hg_off;
    al0 = aol.x + af_fma(dt0, hal.x + af_ldg(hgl + 0), d2t0 * gn2_0);
    al1 = aol.y + af_fma(dt1, hal.y + af_ldg(hgl + 1), d2t1 * gn2_1);
    if constexpr (UseNorm) {
      beta_loc = af_fma(yu0, al0, yu1 * al1);
    } else {
      dst_v[(D + 1) * dst_pl_stride + tid] = make_double2(al0, al1);
    }
  }
  if constexpr (UseNorm) {
    const double wb = warp_sum_af<double>(beta_loc);
    if (lane == 0)
      s_red[0][wid] = wb;
    __syncthreads();
    const double beta = (s_red[0][0] + s_red[0][1]) * kInvC;
    if (active) {
      const double s2q = s2 * sum_quad;
      dst_v[(D + 1) * dst_pl_stride + tid] = make_double2(sc0 * af_fma(s2q, yu0, ly0 + s * (al0 - yu0 * beta)),
                                                          sc1 * af_fma(s2q, yu1, ly1 + s * (al1 - yu1 * beta)));
    }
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
  if (idx >= B_c * ne * C)
    return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const std::size_t n_pl = D + 2;
  const std::size_t base_off = (b * ne + i) * n_pl * C + c;
  const std::size_t hg_off = i * C + c;

  const T zv = ha_tm[base_off] + hg_5p.val_ptr(b)[hg_off] + (bias_opt != nullptr ? bias_opt[c] : T(0));
  const T tv = af_tanh(zv);
  if (saved_tanh)
    saved_tanh[idx] = tv;
  const T dt = T(1) - tv * tv;
  const T d2t = T(-2) * tv * dt;

  const T av = a_tm[base_off];
  if (saved_attended)
    saved_attended[idx] = av;
  const T anew = av + tv;
  a_tm[base_off] = anew;
  if (saved_pre)
    saved_pre[idx] = anew;
  if (saved_post)
    saved_post[idx] = anew;

  const T hg_g0 = hg_5p.grad_ptr(b, 0)[hg_off];
  const T hg_g1 = hg_5p.grad_ptr(b, 1)[hg_off];
  const T hg_g2 = hg_5p.grad_ptr(b, 2)[hg_off];
  const std::size_t ec_i0 = 3 * i;

  T g_norm2 = T(0);
  for (std::size_t ec = 0; ec < D; ++ec) {
    const std::size_t off = base_off + (1 + ec) * C;
    T zg = ha_tm[off];
    if (ec == ec_i0)
      zg += hg_g0;
    else if (ec == ec_i0 + 1)
      zg += hg_g1;
    else if (ec == ec_i0 + 2)
      zg += hg_g2;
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
  if (idx >= B_c * ne * C)
    return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const std::size_t n_pl = 3 * ne + 2;
  T* dst = d_tm + (b * ne + i) * n_pl * C + c;
  const std::size_t src_off = i * C + c;
  const T qv = dst[0] + s_5p.val_ptr(b)[src_off];
  dst[0] = qv;
  if (saved_q)
    saved_q[idx] = qv;
  dst[(3 * ne + 1) * C] += s_5p.lap_ptr(b)[src_off];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    dst[(1 + 3 * i + static_cast<std::size_t>(a)) * C] += s_5p.grad_ptr(b, static_cast<std::size_t>(a))[src_off];
  }
}

// Head-Major (`[B_c, ne, H, n_pl, qk_dim]`) sparse-to-dense 5-plane addition:
static __global__ void sparse_dense_add_jet_hm_fp32_kernel(std::size_t B_c,
                                                           std::size_t ne,
                                                           std::size_t H,
                                                           std::size_t qk_dim,
                                                           ConstDeviceJetView<float> s_5p,
                                                           float* __restrict__ d_hm,
                                                           float* __restrict__ saved_q = nullptr) {
  const std::size_t d_qk = H * qk_dim;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_qk)
    return;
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
  if (saved_q)
    saved_q[idx] = qv;
  dst[(3 * ne + 1) * qk_dim] += s_5p.lap_ptr(b)[src_off];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    dst[(1 + 3 * i + static_cast<std::size_t>(a)) * qk_dim] += s_5p.grad_ptr(b, static_cast<std::size_t>(a))[src_off];
  }
}

// Layer-0 Head-Major (`H=4, v_dim=16, qk_dim=8, d_a=64`) fused RMSNorm (if `UseNorm`) + `q_hm = a_hm @ qwa_sc`:
// Reads/writes contiguous Head-Major `a_hm[B_c, ne, 4, n_pl, 16]` and writes Head-Major `q_hm[B_c, ne, 4, n_pl, 8]`!
template <bool UseNorm>
__global__ __launch_bounds__(128,
                             6) void rmsnorm_qproj_jet_hm_c64_fp32_kernel(std::size_t B_c,
                                                                          std::size_t ne,
                                                                          std::size_t D,
                                                                          const float* __restrict__ norm_scale,
                                                                          const float* __restrict__ qwa_sc,
                                                                          float* __restrict__ a_hm,
                                                                          float* __restrict__ q_hm,
                                                                          float* __restrict__ saved_attended = nullptr,
                                                                          float* __restrict__ saved_post = nullptr) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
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

  for (int idx = tid; idx < 64 * 32; idx += 128)
    s_Wq[idx] = __ldg(qwa_sc + idx);
  if constexpr (UseNorm) {
    for (int idx = tid; idx < 16 * 64; idx += 128)
      s_ly[idx] = 0.0f;
    if (tid < 16)
      s_sq[tid] = 0.0f;
  }

  float* a_tok = a_hm + tok * 4 * n_pl * 16;
  float* q_tok = q_hm + tok * 4 * n_pl * 8;

  // 1. Plane `pl = 0` (Value plane):
  if (tid < 64) {
    const int hh = tid >> 4;
    const int cc = tid & 15;
    const float xv = a_tok[(static_cast<std::size_t>(hh) * n_pl) * 16 + cc];
    s_A[tid] = xv;
    if (saved_attended)
      saved_attended[tok * 64 + static_cast<std::size_t>(tid)] = xv;
    if constexpr (UseNorm) {
      s_sc[tid] = (norm_scale != nullptr) ? __ldg(norm_scale + tid) : 1.0f;
      const float ms_w = warp_sum_af<float>(xv * xv);
      if (lane == 0)
        s_tmp2[wid] = ms_w;
    } else {
      if (saved_post)
        saved_post[tok * 64 + static_cast<std::size_t>(tid)] = xv;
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
      if (saved_post)
        saved_post[tok * 64 + static_cast<std::size_t>(tid)] = ox;
    }
    __syncthreads();
  }
  if (tid < 32) {
    float q0 = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk)
      q0 = fmaf(s_A[kk], s_Wq[kk * 32 + tid], q0);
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
      const float4 v =
          (r < cur_p) ? *reinterpret_cast<const float4*>(a_h + r * 16 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
          gx[0] = v0.x;
          gx[1] = v0.y;
          gx[2] = v0.z;
          gx[3] = v0.w;
          gx[4] = v1.x;
          gx[5] = v1.y;
          gx[6] = v1.z;
          gx[7] = v1.w;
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
          if (tc == 0)
            sq_local += 3.0f * alpha * alpha - g2;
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
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_lo) * n_pl + pl) * 16 + off_lo) = o0;
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_hi) * n_pl + pl) * 16 + off_lo) = o1;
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
      for (int c = 0; c < 4; ++c)
        qacc[r][c] = 0.0f;
    }
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk) {
      const float a0 = s_A[(r0 + 0) * 68 + kk];
      const float a1 = s_A[(r0 + 1) * 68 + kk];
      const float a2 = s_A[(r0 + 2) * 68 + kk];
      const float a3 = s_A[(r0 + 3) * 68 + kk];
      const float4 w0 = *reinterpret_cast<const float4*>(s_Wq + kk * 32 + c0);
      qacc[0][0] = fmaf(a0, w0.x, qacc[0][0]);
      qacc[0][1] = fmaf(a0, w0.y, qacc[0][1]);
      qacc[0][2] = fmaf(a0, w0.z, qacc[0][2]);
      qacc[0][3] = fmaf(a0, w0.w, qacc[0][3]);
      qacc[1][0] = fmaf(a1, w0.x, qacc[1][0]);
      qacc[1][1] = fmaf(a1, w0.y, qacc[1][1]);
      qacc[1][2] = fmaf(a1, w0.z, qacc[1][2]);
      qacc[1][3] = fmaf(a1, w0.w, qacc[1][3]);
      qacc[2][0] = fmaf(a2, w0.x, qacc[2][0]);
      qacc[2][1] = fmaf(a2, w0.y, qacc[2][1]);
      qacc[2][2] = fmaf(a2, w0.z, qacc[2][2]);
      qacc[2][3] = fmaf(a2, w0.w, qacc[2][3]);
      qacc[3][0] = fmaf(a3, w0.x, qacc[3][0]);
      qacc[3][1] = fmaf(a3, w0.y, qacc[3][1]);
      qacc[3][2] = fmaf(a3, w0.z, qacc[3][2]);
      qacc[3][3] = fmaf(a3, w0.w, qacc[3][3]);
    }
    float* q_h = q_tok + (static_cast<std::size_t>(qh) * n_pl + (1 + p0)) * 8 + qoff;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int row = r0 + r;
      if (row < cur_p) {
        *reinterpret_cast<float4*>(q_h + row * 8) = make_float4(qacc[r][0], qacc[r][1], qacc[r][2], qacc[r][3]);
      }
    }
    __syncthreads();
  }

  // 3. Plane `pl = D + 1` (Laplacian plane):
  if constexpr (UseNorm) {
    if (tc == 0)
      s_sq[tr] = sq_local;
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
      for (int t_r = 0; t_r < 16; ++t_r)
        ly_tot += s_ly[t_r * 64 + tid];
      const float al = s_A[tid];
      const float b_w = warp_sum_af<float>(s_yu[tid] * al);
      if (lane == 0)
        s_tmp2[wid] = b_w;
      s_ly[tid] = ly_tot;
    }
    __syncthreads();
    if (tid < 64) {
      const float beta = (s_tmp2[0] + s_tmp2[1]) * kInvC;
      float sq_tot = 0.0f;
#pragma unroll
      for (int t_r = 0; t_r < 16; ++t_r)
        sq_tot += s_sq[t_r];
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
    for (int kk = 0; kk < 64; ++kk)
      ql = fmaf(s_A[kk], s_Wq[kk * 32 + tid], ql);
    q_tok[(static_cast<std::size_t>(tid >> 3) * n_pl + (D + 1)) * 8 + (tid & 7)] = ql;
  }
}

// Head-Major FP32 fused `W_aa` GEMM + `tanh_res` + `RMSNorm` + optional `WriteSpinEc` / `FuseQ` (`C == 64`):
// Uses dynamic SMEM + `MaxShared` carveout (`4` CTAs/SM -> `13.6 ms/layer` noQ, `23.7 ms/layer` withQ)!
constexpr std::size_t kFusedWaaHmSmemNoQ = (4096 + 4352 + 1024 + 1024) * sizeof(float);
constexpr std::size_t kFusedWaaHmSmemWithQ = (4096 + 4352 + 1024 + 1024 + 2048) * sizeof(float);

template <bool UseNorm, bool WriteSpinEc, bool FuseQ>
__global__ __launch_bounds__(128, 4) void fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel(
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
  if (tok >= B_c * ne)
    return;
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
  float* s_W = reinterpret_cast<float*>(smem_raw);  // 4096
  float* s_A = s_W + 4096;                          // 4352
  float* s_gn2 = s_A + 4352;                        // 1024
  float* s_ly = s_gn2 + 1024;                       // 1024
  float* s_Wq = s_ly + 1024;                        // 2048 (only when FuseQ)
  __shared__ float s_hg[4 * 64];
  __shared__ float s_dt[64];
  __shared__ float s_d2t[64];
  __shared__ float s_yu[64];
  __shared__ float s_sc[64];
  __shared__ float s_sq[16];
  __shared__ float s_tmp2[4];

  for (int idx = tid; idx < 64 * 64; idx += 128)
    s_W[idx] = __ldg(w_aa + idx);
  if constexpr (FuseQ) {
    for (int idx = tid; idx < 64 * 32; idx += 128)
      s_Wq[idx] = __ldg(qwa_next + idx);
  }
  for (int idx = tid; idx < 16 * 64; idx += 128) {
    s_gn2[idx] = 0.0f;
    if constexpr (UseNorm)
      s_ly[idx] = 0.0f;
  }
  if (tid < 16)
    s_sq[tid] = 0.0f;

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
    if (saved_attended)
      saved_attended[tok * 64 + static_cast<std::size_t>(tid)] = av;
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
    for (int kk = 0; kk < 64; ++kk)
      ha0 = fmaf(s_A[kk], s_W[kk * 64 + tid], ha0);
    const float b_v = (bias_opt != nullptr) ? __ldg(bias_opt + tid) : 0.0f;
    const float zv = ha0 + __ldg(hg_5p.val_ptr(b) + i * 64 + static_cast<std::size_t>(tid)) + b_v;
    const float tv = tanhf(zv);
    if (saved_tanh)
      saved_tanh[tok * 64 + static_cast<std::size_t>(tid)] = tv;
    const float dt = 1.0f - tv * tv;
    const float d2t = -2.0f * tv * dt;
    s_dt[tid] = dt;
    s_d2t[tid] = d2t;
    const float yu = s_A[tid] + tv;
    if (saved_pre)
      saved_pre[tok * 64 + static_cast<std::size_t>(tid)] = yu;
    s_yu[tid] = yu;
    if constexpr (UseNorm) {
      s_sc[tid] = (norm_scale != nullptr) ? __ldg(norm_scale + tid) : 1.0f;
      const float ms_w = warp_sum_af<float>(yu * yu);
      if (lane == 0)
        s_tmp2[wid] = ms_w;
    } else {
      if constexpr (WriteSpinEc) {
        spin_base[tid] = yu;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl) * 16 + (tid & 15)] = yu;
      }
      if (saved_post)
        saved_post[tok * 64 + static_cast<std::size_t>(tid)] = yu;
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
      if (saved_post)
        saved_post[tok * 64 + static_cast<std::size_t>(tid)] = ox;
      if constexpr (FuseQ)
        s_A[tid] = ox;
    }
    __syncthreads();
  }
  if constexpr (FuseQ) {
    if (tid < 32) {
      const float* q_src = UseNorm ? s_A : s_yu;
      float q0 = 0.0f;
#pragma unroll 4
      for (int kk = 0; kk < 64; ++kk)
        q0 = fmaf(q_src[kk], s_Wq[kk * 32 + tid], q0);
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
      const float4 v =
          (r < cur_p) ? *reinterpret_cast<const float4*>(a_h + r * 16 + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(s_A + r * 68 + wid * 16 + c4) = v;
    }
    __syncthreads();

    float acc[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int c = 0; c < 8; ++c)
        acc[r][c] = 0.0f;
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
    if constexpr (FuseQ)
      __syncthreads();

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
        for (int c = 0; c < 8; ++c)
          zg[c] = acc[r][c];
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
          if (tc == 0)
            sq_local += 3.0f * alpha * alpha - g2;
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
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_lo) * n_pl + pl) * 16 + off_lo) = o0;
          *reinterpret_cast<float4*>(a_tok + (static_cast<std::size_t>(h_hi) * n_pl + pl) * 16 + off_lo) = o1;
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
        for (int c = 0; c < 4; ++c)
          qacc[r][c] = 0.0f;
      }
#pragma unroll 4
      for (int kk = 0; kk < 64; ++kk) {
        const float a0 = s_A[(r0 + 0) * 68 + kk];
        const float a1 = s_A[(r0 + 1) * 68 + kk];
        const float a2 = s_A[(r0 + 2) * 68 + kk];
        const float a3 = s_A[(r0 + 3) * 68 + kk];
        const float4 w0 = *reinterpret_cast<const float4*>(s_Wq + kk * 32 + c0);
        qacc[0][0] = fmaf(a0, w0.x, qacc[0][0]);
        qacc[0][1] = fmaf(a0, w0.y, qacc[0][1]);
        qacc[0][2] = fmaf(a0, w0.z, qacc[0][2]);
        qacc[0][3] = fmaf(a0, w0.w, qacc[0][3]);
        qacc[1][0] = fmaf(a1, w0.x, qacc[1][0]);
        qacc[1][1] = fmaf(a1, w0.y, qacc[1][1]);
        qacc[1][2] = fmaf(a1, w0.z, qacc[1][2]);
        qacc[1][3] = fmaf(a1, w0.w, qacc[1][3]);
        qacc[2][0] = fmaf(a2, w0.x, qacc[2][0]);
        qacc[2][1] = fmaf(a2, w0.y, qacc[2][1]);
        qacc[2][2] = fmaf(a2, w0.z, qacc[2][2]);
        qacc[2][3] = fmaf(a2, w0.w, qacc[2][3]);
        qacc[3][0] = fmaf(a3, w0.x, qacc[3][0]);
        qacc[3][1] = fmaf(a3, w0.y, qacc[3][1]);
        qacc[3][2] = fmaf(a3, w0.z, qacc[3][2]);
        qacc[3][3] = fmaf(a3, w0.w, qacc[3][3]);
      }
      float* q_h = q_tok + (static_cast<std::size_t>(qh) * n_pl + (1 + p0)) * 8 + qoff;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int row = r0 + r;
        if (row < cur_p) {
          *reinterpret_cast<float4*>(q_h + row * 8) = make_float4(qacc[r][0], qacc[r][1], qacc[r][2], qacc[r][3]);
        }
      }
    }
    __syncthreads();
  }

  // 3. Plane `pl = D + 1` (Laplacian plane):
  if constexpr (UseNorm) {
    if (tc == 0)
      s_sq[tr] = sq_local;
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
      if constexpr (UseNorm)
        ly_tot += s_ly[t_r * 64 + tid];
    }
    float hal = 0.0f;
#pragma unroll 4
    for (int kk = 0; kk < 64; ++kk)
      hal = fmaf(s_A[kk], s_W[kk * 64 + tid], hal);
    const float zl = hal + s_hg[3 * 64 + tid];
    const float al = s_A[tid] + fmaf(s_dt[tid], zl, s_d2t[tid] * gn2_tot);
    if constexpr (UseNorm) {
      const float b_w = warp_sum_af<float>(s_yu[tid] * al);
      if (lane == 0)
        s_tmp2[wid] = b_w;
      s_dt[tid] = al;
      s_d2t[tid] = ly_tot;
    } else {
      if constexpr (WriteSpinEc) {
        spin_base[(D + 1) * spin_pl_stride + tid] = al;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl + (D + 1)) * 16 + (tid & 15)] = al;
      }
      if constexpr (FuseQ)
        s_dt[tid] = al;
    }
  }
  if constexpr (UseNorm) {
    __syncthreads();
    if (tid < 64) {
      const float beta = (s_tmp2[0] + s_tmp2[1]) * kInvC;
      float sq_tot = 0.0f;
#pragma unroll
      for (int t_r = 0; t_r < 16; ++t_r)
        sq_tot += s_sq[t_r];
      const float out_l =
          s_sc[tid] * fmaf(s2_val * sq_tot, s_yu[tid], s_d2t[tid] + s_val * (s_dt[tid] - s_yu[tid] * beta));
      if constexpr (WriteSpinEc) {
        spin_base[(D + 1) * spin_pl_stride + tid] = out_l;
      } else {
        a_tok[(static_cast<std::size_t>(tid >> 4) * n_pl + (D + 1)) * 16 + (tid & 15)] = out_l;
      }
      if constexpr (FuseQ)
        s_A[tid] = out_l;
    }
  }
  if constexpr (FuseQ) {
    __syncthreads();
    if (tid < 32) {
      const float* ql_src = UseNorm ? s_A : s_dt;
      float ql = 0.0f;
#pragma unroll 4
      for (int kk = 0; kk < 64; ++kk)
        ql = fmaf(ql_src[kk], s_Wq[kk * 32 + tid], ql);
      q_tok[(static_cast<std::size_t>(tid >> 3) * n_pl + (D + 1)) * 8 + (tid & 7)] = ql;
    }
  }
}

}  // namespace detail_attn

inline void preconfigure_fp32_waa_hm_kernels(const CudaContext& ctx) {
  auto cfg_carveout = [&](auto fn) { (void)configure_kernel_smem(ctx, fn, 0, true); };
  auto cfg_dyn = [&](auto fn, std::size_t bytes) { (void)configure_kernel_smem(ctx, fn, bytes, true); };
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
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0)
    return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t tile_elems = 4 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes = (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16 && head_major) {
      if constexpr (std::is_same_v<T, float>) {
        if (detail_attn::configure_attn_kernel_smem<18, float>(
                ctx, detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<float, true, true>, smem_bytes)) {
          for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
            const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
            const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
            detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<float, true, true>
                <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                    b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, a_tm, warp_stride,
                    saved_probs, saved_out0);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          return;
        }
      }
    }
    if (exact_8_16 && detail_attn::configure_attn_kernel_smem<10, T>(
                          ctx, detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, true, false>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, true, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, a_tm,
                                                                            warp_stride, saved_probs, saved_out0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (!exact_8_16 &&
               detail_attn::configure_attn_kernel_smem<11, T>(
                   ctx, detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, false, false>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_tm_coop_kernel<T, false, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, a_tm,
                                                                            warp_stride, saved_probs, saved_out0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }

  if (!head_major && qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride = 2 * ne + 6 * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0 &&
          detail_attn::configure_attn_kernel_smem<110, T>(
              ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, true>, smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{},
                  a_tm, warp_stride, saved_probs, saved_out0);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (v_dim % 64 != 0 &&
                 detail_attn::configure_attn_kernel_smem<111, T>(
                     ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, true>,
                     smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{},
                  a_tm, warp_stride, saved_probs, saved_out0);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
    {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0 &&
          detail_attn::configure_attn_kernel_smem<112, T>(
              ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true>, smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{},
                  a_tm, warp_stride, saved_probs, saved_out0);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (!(qk_dim == 8 && v_dim % 32 == 0) &&
                 detail_attn::configure_attn_kernel_smem<113, T>(
                     ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true>,
                     smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{},
                  a_tm, warp_stride, saved_probs, saved_out0);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
  }

  if (!detail_attn::disable_fast_dense_v() && !head_major && qk_dim > detail_attn::kMaxFastQk && qk_dim <= 16) {
    constexpr int kMaxQk16 = 16;
    const std::size_t warp_stride = 2 * ne + 6 * kMaxQk16;
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (kMaxQk16 + 32)) * sizeof(T);
    const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
    if (qk_dim == 16 && v_dim % 32 == 0 &&
        detail_attn::configure_attn_kernel_smem<140, T>(
            ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true, 16>,
            smem_v32)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true, 16>
            <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm,
                warp_stride, saved_probs, saved_out0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (qk_dim == 16 && v_dim % 32 != 0 &&
               detail_attn::configure_attn_kernel_smem<141, T>(
                   ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, false, true, 16>,
                   smem_v32)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, false, true, 16>
            <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm,
                warp_stride, saved_probs, saved_out0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (qk_dim != 16 &&
               detail_attn::configure_attn_kernel_smem<142, T>(
                   ctx, detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true, 16>,
                   smem_v32)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
        detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true, 16>
            <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, DeviceJetView<T>{}, a_tm,
                warp_stride, saved_probs, saved_out0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }

  if (!head_major &&
      ((qk_dim == 32 && v_dim == 32) || (qk_dim == 48 && v_dim == 48) || (qk_dim == 64 && v_dim == 64))) {
    auto launch_spec = [&](auto qk_tag, auto v_tag, auto cid_tag) -> bool {
      constexpr int kQk = decltype(qk_tag)::value;
      constexpr int kVd = decltype(v_tag)::value;
      constexpr int kCid = decltype(cid_tag)::value;
      constexpr std::size_t kQkS = static_cast<std::size_t>(kQk + 1);
      constexpr std::size_t kVS = static_cast<std::size_t>(kVd + 1);
      const std::size_t warp_stride = 2 * ne + 5 * kQkS;
      const std::size_t smem_bytes =
          (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (kQkS + kVS)) * sizeof(T);
      if (!detail_attn::configure_attn_kernel_smem<kCid, T>(
              ctx, detail_attn::sparse_qk_bias_attention_jet_tm_spec_kernel<T, kQk, kVd>, smem_bytes)) {
        return false;
      }
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::sparse_qk_bias_attention_jet_tm_spec_kernel<T, kQk, kVd>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, q_5p, k_5p, v_5p,
                                                                            b_hm_all, h_tot, bias_col0, a_tm,
                                                                            warp_stride, saved_probs, saved_out0);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return true;
    };
    if (qk_dim == 32 && launch_spec(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{},
                                    std::integral_constant<int, 120>{})) {
      return;
    }
    if (qk_dim == 48 && launch_spec(std::integral_constant<int, 48>{}, std::integral_constant<int, 48>{},
                                    std::integral_constant<int, 121>{})) {
      return;
    }
    if (qk_dim == 64 && launch_spec(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                                    std::integral_constant<int, 122>{})) {
      return;
    }
  }

  {
    const std::size_t warp_stride = 3 * ne + v_dim;
    detail_attn::launch_general_attn_with_fallback<13, T>(
        ctx, B_c, ne, H, warp_stride, max_b_sub, detail_attn::sparse_qk_bias_attention_jet_tm_general_kernel<T>,
        [&](dim3 grid, unsigned int threads, std::size_t smem_bytes, std::size_t b0, std::size_t b_sub, T* g_scr) {
          detail_attn::sparse_qk_bias_attention_jet_tm_general_kernel<T><<<grid, threads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, a_tm, warp_stride,
              saved_probs, saved_out0, g_scr);
        });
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
                                                          T* saved_probs = nullptr,
                                                          bool overwrite = false) {
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0 || v_dim == 0)
    return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);

  // Narrow and generic kernels add a residual; only the wide kernel can
  // write a projected attention Jet directly without first clearing all D+2 planes.
  auto clear_for_projection = [&]() {
    if (overwrite) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(a_tm, 0, B_c * ne * (3 * ne + 2) * H * v_dim * sizeof(T), ctx.stream()));
    }
  };
  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    clear_for_projection();
    const std::size_t warp_stride =
        (2 * ne + 7 * detail_attn::kMaxFastQk + detail_attn::kMaxFastQk * detail_attn::kMaxFastQk + 208 + 3) &
        ~std::size_t(3);
    const std::size_t tile_elems = 4 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes = (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16 && head_major) {
      if constexpr (std::is_same_v<T, float>) {
        constexpr int kHmJTile = 32;
        const std::size_t ws32 = (2 * ne + 7 * detail_attn::kMaxFastQk +
                                  detail_attn::kMaxFastQk * detail_attn::kMaxFastQk + 64 + 3 * 3 * kHmJTile + 3) &
                                 ~std::size_t(3);
        const std::size_t te32 = 4 * kHmJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
        const std::size_t sm32 = (detail_attn::kAttnWarpsPerCta * ws32 + te32) * sizeof(float);
        if (detail_attn::configure_attn_kernel_smem<19, float>(
                ctx, detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<float, true, true, kHmJTile>,
                sm32)) {
          for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
            const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
            const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
            detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<float, true, true, kHmJTile>
                <<<grid, detail_attn::kAttnThreads, sm32, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p,
                                                                          v_5p, b_hm_all, h_tot, bias_col0, a_tm, ws32,
                                                                          saved_probs);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          return;
        }
      }
    }
    if (exact_8_16 &&
        detail_attn::configure_attn_kernel_smem<14, T>(
            ctx, detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, true, false>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, true, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, a_tm,
                                                                            warp_stride, saved_probs);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (!exact_8_16 &&
               detail_attn::configure_attn_kernel_smem<15, T>(
                   ctx, detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, false, false>, smem_bytes)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_tm_coop_kernel<T, false, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p,
                                                                            v_5p, b_hm_all, h_tot, bias_col0, a_tm,
                                                                            warp_stride, saved_probs);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }

  if (!head_major && qk_dim <= detail_attn::kMaxFastQk) {
    const std::size_t warp_stride =
        2 * ne + 5 * detail_attn::kMaxFastQk + detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t smem_v64 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 64)) *
        sizeof(T);
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + 32)) *
        sizeof(T);
    if (v_dim > 32 && qk_dim == 8) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0 &&
          detail_attn::configure_attn_kernel_smem<114, T>(
              ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, true>,
              smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (v_dim % 64 != 0 &&
                 detail_attn::configure_attn_kernel_smem<115, T>(
                     ctx,
                     detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, true>,
                     smem_v64)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
    {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0 &&
          detail_attn::configure_attn_kernel_smem<116, T>(
              ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true>,
              smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      } else if (!(qk_dim == 8 && v_dim % 32 == 0) &&
                 detail_attn::configure_attn_kernel_smem<117, T>(
                     ctx,
                     detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true>,
                     smem_v32)) {
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                  bias_col0, DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return;
      }
    }
  }

  if (!detail_attn::disable_fast_dense_v() && !head_major && qk_dim > detail_attn::kMaxFastQk && qk_dim <= 16) {
    constexpr int kMaxQk16 = 16;
    const std::size_t warp_stride = 2 * ne + 5 * kMaxQk16 + kMaxQk16 * kMaxQk16;
    const std::size_t smem_v32 =
        (detail_attn::kAttnWarpsPerCta * warp_stride + 2 * detail_attn::kCoopJTile * (kMaxQk16 + 32)) * sizeof(T);
    const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
    if (qk_dim == 16 && v_dim % 32 == 0 &&
        detail_attn::configure_attn_kernel_smem<143, T>(
            ctx, detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true, 16>,
            smem_v32)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true, true, 16>
            <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (qk_dim == 16 && v_dim % 32 != 0 &&
               detail_attn::configure_attn_kernel_smem<144, T>(
                   ctx,
                   detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, false, true, 16>,
                   smem_v32)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, false, true, 16>
            <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    } else if (qk_dim != 16 &&
               detail_attn::configure_attn_kernel_smem<145, T>(
                   ctx,
                   detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true, 16>,
                   smem_v32)) {
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false, true, 16>
            <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, ConstDeviceJetView<T>{}, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                DeviceJetView<T>{}, a_tm, warp_stride, saved_probs, overwrite);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return;
    }
  }

  {
    clear_for_projection();
    const std::size_t warp_stride = 3 * ne + v_dim + 3 * qk_dim + qk_dim * v_dim + qk_dim * qk_dim;
    detail_attn::launch_general_attn_with_fallback<17, T>(
        ctx, B_c, ne, H, warp_stride, max_b_sub, detail_attn::factored_dense_q_bias_attention_jet_tm_general_kernel<T>,
        [&](dim3 grid, unsigned int threads, std::size_t smem_bytes, std::size_t b0, std::size_t b_sub, T* g_scr) {
          detail_attn::factored_dense_q_bias_attention_jet_tm_general_kernel<T>
              <<<grid, threads, smem_bytes, ctx.stream()>>>(b0, b_sub, ne, H, qk_dim, v_dim, q_tm, k_5p, v_5p, b_hm_all,
                                                            h_tot, bias_col0, a_tm, warp_stride, saved_probs, g_scr);
        });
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
  if (B_c == 0 || ne == 0 || H == 0 || qk_dim == 0)
    return;
  detail_attn::sparse_dense_add_jet_hm_fp32_kernel<<<static_cast<unsigned int>((B_c * ne * H * qk_dim + 255) / 256),
                                                     256, 0, ctx.stream()>>>(B_c, ne, H, qk_dim, s_5p, d_hm, saved_q);
  FERMINET_CUDA_LAUNCH_CHECK();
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
  if (toks == 0)
    return;
  if (norm_scale_opt != nullptr) {
    detail_attn::rmsnorm_qproj_jet_hm_c64_fp32_kernel<true><<<static_cast<unsigned int>(toks), 128, 0, ctx.stream()>>>(
        B_c, ne, D, norm_scale_opt, qwa_sc, a_hm, q_hm, saved_attended, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    detail_attn::rmsnorm_qproj_jet_hm_c64_fp32_kernel<false><<<static_cast<unsigned int>(toks), 128, 0, ctx.stream()>>>(
        B_c, ne, D, nullptr, qwa_sc, a_hm, q_hm, saved_attended, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

inline void launch_fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32(CudaContext& ctx,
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
  if (toks == 0)
    return;
  const bool use_norm = (norm_scale_opt != nullptr);
  const unsigned int blks = static_cast<unsigned int>(toks);
  if (a_spin_ec_out != nullptr) {
    if (use_norm) {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<true, true, false>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemNoQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, nullptr, hg_5p, bias_opt, norm_scale_opt, a_hm, nullptr, a_spin_ec_out, ns0,
              saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<false, true, false>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemNoQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, nullptr, hg_5p, bias_opt, nullptr, a_hm, nullptr, a_spin_ec_out, ns0, saved_attended,
              saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else {
    if (use_norm) {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<true, false, true>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemWithQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, qwa_next_opt, hg_5p, bias_opt, norm_scale_opt, a_hm, q_hm_out, nullptr, ns0,
              saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32_kernel<false, false, true>
          <<<blks, 128, detail_attn::kFusedWaaHmSmemWithQ, ctx.stream()>>>(
              B_c, ne, D, w_aa, qwa_next_opt, hg_5p, bias_opt, nullptr, a_hm, q_hm_out, nullptr, ns0, saved_attended,
              saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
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
                                  T* saved_post = nullptr,
                                  T* s_val_out = nullptr,
                                  T* alpha_out = nullptr,
                                  T* y_val_out = nullptr,
                                  T* y_lap_out = nullptr) {
  const std::size_t warps = B_c * ne;
  if (warps == 0 || C == 0)
    return;
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  const bool extra_out =
      (s_val_out != nullptr) || (alpha_out != nullptr) || (y_val_out != nullptr) || (y_lap_out != nullptr);
  if (!extra_out && C == 64 && (reinterpret_cast<std::uintptr_t>(a_tm) % (2 * sizeof(T)) == 0)) {
    detail_attn::rmsnorm_jet_tm_c64_kernel<T>
        <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, scale, a_tm, saved_pre, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 32) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 1><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post, s_val_out, alpha_out, y_val_out, y_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 64) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 2><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post, s_val_out, alpha_out, y_val_out, y_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 128) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 4><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post, s_val_out, alpha_out, y_val_out, y_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 256) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 8><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post, s_val_out, alpha_out, y_val_out, y_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 512) {
    detail_attn::rmsnorm_jet_tm_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post, s_val_out, alpha_out, y_val_out, y_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    detail_attn::rmsnorm_jet_tm_kernel<T, 0><<<blocks, 128, 0, ctx.stream()>>>(
        B_c, ne, D, C, scale, a_tm, saved_pre, saved_post, s_val_out, alpha_out, y_val_out, y_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline bool linear_tc(CudaContext& ctx,
                      std::size_t M,
                      std::size_t N,
                      std::size_t K,
                      const T* A,
                      std::size_t ldA,
                      const T* W,
                      std::size_t ldW,
                      T* C,
                      std::size_t ldC,
                      T beta = T(0));

template <typename T>
inline bool launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm(CudaContext& ctx,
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
  if (warps == 0 || C == 0)
    return (a_spin_ec_out != nullptr);
  const bool use_norm = (norm_scale_opt != nullptr);

  // Fast-path FP32 single-pass fused `W_aa` GEMM + `tanh_res` + `RMSNorm` (+ optional `spin_ec` write) for `C == 64`:
  if constexpr (std::is_same_v<T, float>) {
    const bool a_al16 = (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u);
    const bool spin_al16 = (a_spin_ec_out == nullptr) || (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % 16u == 0u);
    if (C == 64 && a_al16 && spin_al16) {
      const unsigned int tok_blks = static_cast<unsigned int>(warps);
      if (a_spin_ec_out != nullptr) {
        if (use_norm) {
          detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<true, true>
              <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, norm_scale_opt, a_tm,
                                                   a_spin_ec_out, ns0, saved_attended, saved_tanh, saved_pre,
                                                   saved_post);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<false, true>
              <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, nullptr, a_tm, a_spin_ec_out, ns0,
                                                   saved_attended, saved_tanh, saved_pre, saved_post);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        return true;
      }
      if (use_norm) {
        detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<true, false>
            <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, norm_scale_opt, a_tm, nullptr, 0,
                                                 saved_attended, saved_tanh, saved_pre, saved_post);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_attn::fused_dense_waa_tanh_res_rmsnorm_jet_tm_c64_fp32_kernel<false, false>
            <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, w_aa, hg_5p, bias_opt, nullptr, a_tm, nullptr, 0,
                                                 saved_attended, saved_tanh, saved_pre, saved_post);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return false;
    }
  }

  // 1. Exact TC (`3x-FP16` / `Ozaki-II`) or cuBLAS SIMT/DMMA GEMM `ha_tm = a_tm @ W_aa`:
  const std::size_t rows = B_c * ne * (D + 2);
  if (!linear_tc<T>(ctx, rows, C, C, a_tm, C, w_aa, C, ha_tm, C)) {
    DeviceArenaScope w_scope(ctx.arena());
    const T* w_use = w_aa;
    std::size_t w_ld = C;
    if constexpr (std::is_same_v<T, float>) {
      const bool w_al4 = (reinterpret_cast<std::uintptr_t>(w_aa) % 16u == 0u) && (C % 4u == 0u);
      const bool a_al4 = (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u) && (C % 4u == 0u);
      const bool h_al4 = (reinterpret_cast<std::uintptr_t>(ha_tm) % 16u == 0u) && (C % 4u == 0u);
      if (rows >= 64 && C * C >= 128 && a_al4 && h_al4 && !w_al4) {
        w_ld = (C + 3u) & ~std::size_t(3u);
        float* w_tmp = ctx.arena().alloc<float>(C * w_ld);
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(w_tmp, w_ld * sizeof(float), w_aa, C * sizeof(float), C * sizeof(float),
                                              C, cudaMemcpyDeviceToDevice, ctx.stream()));
        w_use = w_tmp;
      }
    }
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows, C, C, T(1), a_tm, C, w_use, w_ld,
                  T(0), ha_tm, C);
  }

  // 2. Single-pass fused `tanh_res + RMSNorm` Jet streaming linearly through `ha_tm` & `a_tm`:
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  if (C == 64 && (reinterpret_cast<std::uintptr_t>(a_tm) % (2 * sizeof(T)) == 0) &&
      (reinterpret_cast<std::uintptr_t>(ha_tm) % (2 * sizeof(T)) == 0)) {
    if (a_spin_ec_out != nullptr && (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % (2 * sizeof(T)) == 0)) {
      if (use_norm) {
        detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, true, true>
            <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm, a_spin_ec_out,
                                               ns0, saved_attended, saved_tanh, saved_pre, saved_post);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, false, true>
            <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, a_spin_ec_out, ns0,
                                               saved_attended, saved_tanh, saved_pre, saved_post);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return true;
    }
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, true, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm, nullptr, 0,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c64_kernel<T, false, false>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, nullptr, 0,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return false;
  } else if (C <= 32) {
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 1, true>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 1, false><<<blocks, 128, 0, ctx.stream()>>>(
          B_c, ne, D, C, hg_5p, bias_opt, ha_tm, nullptr, a_tm, saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else if (C <= 64) {
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 2, true>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 2, false><<<blocks, 128, 0, ctx.stream()>>>(
          B_c, ne, D, C, hg_5p, bias_opt, ha_tm, nullptr, a_tm, saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else if (C <= 128) {
    const bool al16 =
        (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u) && (reinterpret_cast<std::uintptr_t>(ha_tm) % 16u == 0u);
    const bool spin_al16 = (a_spin_ec_out != nullptr) && (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % 16u == 0u);
    if (!detail_attn::disable_fast_dense_v() && (C == 96 || C == 128) && al16) {
      auto run_cvec = [&](auto tag_c) -> bool {
        constexpr int kCFix = decltype(tag_c)::value;
        if constexpr (std::is_same_v<T, float>) {
          if (spin_al16) {
            if (use_norm) {
              detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp32_kernel<kCFix, true, true>
                  <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm,
                                                     a_spin_ec_out, ns0, saved_attended, saved_tanh, saved_pre,
                                                     saved_post);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp32_kernel<kCFix, false, true>
                  <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, a_spin_ec_out,
                                                     ns0, saved_attended, saved_tanh, saved_pre, saved_post);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
            return true;
          }
          if (use_norm) {
            detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp32_kernel<kCFix, true, false>
                <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm, nullptr, 0,
                                                   saved_attended, saved_tanh, saved_pre, saved_post);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp32_kernel<kCFix, false, false>
                <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, nullptr, 0,
                                                   saved_attended, saved_tanh, saved_pre, saved_post);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          return false;
        } else {
          const unsigned int tok_blks = static_cast<unsigned int>(warps);
          if (spin_al16) {
            if (use_norm) {
              detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp64_kernel<kCFix, true, true>
                  <<<tok_blks, 64, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm,
                                                      a_spin_ec_out, ns0, saved_attended, saved_tanh, saved_pre,
                                                      saved_post);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp64_kernel<kCFix, false, true>
                  <<<tok_blks, 64, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, a_spin_ec_out,
                                                      ns0, saved_attended, saved_tanh, saved_pre, saved_post);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
            return true;
          }
          if (use_norm) {
            detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp64_kernel<kCFix, true, false>
                <<<tok_blks, 64, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm, nullptr,
                                                    0, saved_attended, saved_tanh, saved_pre, saved_post);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_cvec_fp64_kernel<kCFix, false, false>
                <<<tok_blks, 64, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, nullptr, 0,
                                                    saved_attended, saved_tanh, saved_pre, saved_post);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          return false;
        }
      };
      if (C == 96)
        return run_cvec(std::integral_constant<int, 96>{});
      return run_cvec(std::integral_constant<int, 128>{});
    }
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 4, true>
          <<<blocks, 128, 0, ctx.stream()>>>(B_c, ne, D, C, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm,
                                             saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_kernel<T, 4, false><<<blocks, 128, 0, ctx.stream()>>>(
          B_c, ne, D, C, hg_5p, bias_opt, ha_tm, nullptr, a_tm, saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else if (C == 256 && (reinterpret_cast<std::uintptr_t>(a_tm) % (2 * sizeof(T)) == 0) &&
             (reinterpret_cast<std::uintptr_t>(ha_tm) % (2 * sizeof(T)) == 0)) {
    const unsigned int tok_blks = static_cast<unsigned int>(warps);
    if (a_spin_ec_out != nullptr && (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % (2 * sizeof(T)) == 0)) {
      if (use_norm) {
        detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c256_kernel<T, true, true>
            <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm,
                                                 a_spin_ec_out, ns0, saved_attended, saved_tanh, saved_pre, saved_post);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c256_kernel<T, false, true>
            <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, a_spin_ec_out, ns0,
                                                 saved_attended, saved_tanh, saved_pre, saved_post);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return true;
    }
    if (use_norm) {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c256_kernel<T, true, false>
          <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, norm_scale_opt, a_tm, nullptr, 0,
                                               saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_attn::fused_sparse_add_tanh_res_rmsnorm_jet_tm_c256_kernel<T, false, false>
          <<<tok_blks, 128, 0, ctx.stream()>>>(B_c, ne, D, hg_5p, bias_opt, ha_tm, nullptr, a_tm, nullptr, 0,
                                               saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return false;
  } else {
    detail_attn::fused_sparse_add_tanh_res_jet_tm_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, D, C, hg_5p, bias_opt, ha_tm, a_tm, saved_attended, saved_tanh, saved_pre,
            use_norm ? nullptr : saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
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
  if (B_c == 0 || ne == 0 || C == 0)
    return;
  detail_attn::sparse_dense_add_jet_tm_kernel<T>
      <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(B_c, ne, C, s_5p, d_tm,
                                                                                        saved_q);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// =============================================================================
// Exact Factored Layer 0 + Compact Dense Attention + Factored Dense Step 0
// Specialized for default wide NodusFormer (`H = 4, qk_dim = 8, heads_dim = 64, d_a = 256`).
// Eliminates `a_0` HBM, `RMSNorm(a_0)` HBM, `W_qa[0]` GEMM, `a_1` HBM, `ha_1` HBM, and cuts
// Dense Step 0 `W_aa[0]` FLOPs by up to 3.4x — algebraically EXACT in both FP32 and FP64!
// =============================================================================

template <typename T>
struct CompactL0State {
  T* s0 = nullptr;      // [B_c, ne, ne, 4]
  T* gamma0 = nullptr;  // [B_c, ne, D, 4]
  T* o0 = nullptr;      // [B_c, ne, 256]
  T* lo0 = nullptr;     // [B_c, ne, 256]
  T* d0 = nullptr;      // [B_c, ne, 3, 256]
  T* s0_val = nullptr;  // [B_c, ne]
  T* alpha0 = nullptr;  // [B_c, ne, D]
  T* y0_val = nullptr;  // [B_c, ne, 256]
  T* y0_lap = nullptr;  // [B_c, ne, 256]
  // Head-outermost `[4, ...]` basis copies for zero-repack strided-batched GEMMs:
  T* o0_hm = nullptr;   // [4, B_c * ne, 64]
  T* v0_hm = nullptr;   // [4, B_c * ne, 64]
  T* dv0_hm = nullptr;  // [4, B_c * D, 64]  (row b*D + 3*e + c)
  T* d0_hm = nullptr;   // [4, B_c * D, 64]  (row b*D + 3*i + c)
};

template <typename T>
struct CompactDenseState {
  T* s_d = nullptr;      // [B_c, ne, ne, 4]
  T* gamma_d = nullptr;  // [B_c, ne, D, 4]
  T* o_d = nullptr;      // [B_c, ne, 256]
  T* lo_d = nullptr;     // [B_c, ne, 256]
  T* d_d = nullptr;      // [B_c, ne, 3, 256]
  T* M_hm = nullptr;     // [4, B_c * ne * 8, 64]  (head h, row (b*ne + i)*8 + m, col d)
};

namespace detail_attn {

template <typename T, int qk_dim = 8>
__global__ __launch_bounds__(kAttnThreads, std::is_same_v<T, float> ? 4 : 2) void sparse_qk_compact_l0_c256_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne_sz,
    ConstDeviceJetView<T> q_5p,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    T* __restrict__ s0_out,
    T* __restrict__ gamma0_out,
    T* __restrict__ o0_out,
    T* __restrict__ lo0_out,
    T* __restrict__ d0_out,
    std::size_t warp_stride,
    T* __restrict__ saved_probs,
    T* __restrict__ saved_out0) {
  constexpr int kVChunks = 2;
  constexpr int kVSlab = 64;
  constexpr int kVLoadIters = (kCoopJTile * kVSlab) / kAttnThreads;  // 8
  static_assert(qk_dim == 8 || qk_dim == 64);
  constexpr int kStride = qk_dim == 64 ? 65 : 8;  // Pad the wide K tile for column reads.
  constexpr int v_dim = 64;
  constexpr int d_qk = 4 * qk_dim;
  constexpr int d_v = 256;

  const int ne = static_cast<int>(ne_sz);
  const std::size_t D = 3 * ne_sz;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * 4)
    return;
  const std::size_t b = b_offset + (bh_sub >> 2);
  const int h = static_cast<int>(bh_sub & 3);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * d_qk;
  const std::size_t v_flat = ne_sz * d_v;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* inn_arr = s_arr + ne;
  T* qix_s = inn_arr + ne;
  T* qil_s = qix_s + kStride;
  T* qig_s = qil_s + kStride;
  T* k_bar = qig_s + 3 * kStride;

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kStride;
  T* sh_v0 = sh_k1 + kCoopJTile * kStride;
  T* sh_v1 = sh_v0 + kCoopJTile * kVSlab;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  for (int m = lane; active_i && m < qk_dim; m += 32) {
    const std::size_t qi_off = static_cast<std::size_t>(i * d_qk + qh0 + m);
    qix_s[m] = q_5p.val_ptr(b)[qi_off];
    qil_s[m] = q_5p.lap_ptr(b)[qi_off];
    const T* qg0 = q_5p.grad_ptr(b, 0) + qi_off;
    qig_s[0 * kStride + m] = qg0[0 * q_flat];
    qig_s[1 * kStride + m] = qg0[1 * q_flat];
    qig_s[2 * kStride + m] = qg0[2 * q_flat];
  }
  __syncwarp();

  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
      const int tl = idx / qk_dim;
      const int m = idx % qk_dim;
      const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
      sh_k0[tl * kStride + m] = af_ldg(k_val_b + ko);
      sh_k1[tl * kStride + m] = af_ldg(k_lap_b + ko);
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kStride;
      const T* kjl = sh_k1 + lane * kStride;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll 8
      for (int mm = 0; mm < qk_dim; ++mm) {
        const T qxm = qix_s[mm];
        z = af_fma(qxm, kjx[mm], z);
        lzj = af_fma(qil_s[mm], kjx[mm], lzj);
        lzj = af_fma(qxm, kjl[mm], lzj);
      }
      if (j == i) {
        const T* kig0 = k_grad0_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T* kig = kig0 + static_cast<std::size_t>(c) * q_flat;
          const T* qig = qig_s + c * kStride;
#pragma unroll 8
          for (int mm = 0; mm < qk_dim; ++mm) {
            lzj = af_fma(T(2) * qig[mm], af_ldg(kig + mm), lzj);
          }
        }
      }
      s_arr[j] = z;
      inn_arr[j] = lzj;
      if (z > max_z)
        max_z = z;
    }
    __syncthreads();
  }

  const std::size_t tok = b * ne_sz + static_cast<std::size_t>(i);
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
      const T sj = s_arr[j] * inv_s;
      s_arr[j] = sj;
      s0_out[(tok * ne_sz + static_cast<std::size_t>(j)) * 4 + h] = sj;
      if (saved_probs) {
        saved_probs[((b * 4 + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = sj;
      }
    }
  }
  __syncwarp();

  T o_row_r[kVChunks]{};
  constexpr int kCols = qk_dim == 64 ? 2 : 1;
  T k_bar_loc[kCols]{};

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
      const int tl = idx / qk_dim;
      const int m = idx % qk_dim;
      sh_k0[tl * kStride + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
    }
#pragma unroll 4
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl_v = idx >> 6;
      const int d = idx & 63;
      if (tl_v < tile_n) {
        sh_v0[tl_v * kVSlab + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl_v) * d_v + d));
      }
    }
    __syncthreads();

    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const T sj = s_arr[j0 + el];
        o_row_r[0] = af_fma(sj, sh_v0[el * kVSlab + lane], o_row_r[0]);
        o_row_r[1] = af_fma(sj, sh_v0[el * kVSlab + lane + 32], o_row_r[1]);
      }
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        const int m = qk_dim == 64 ? lane + 32 * c : lane % 8;
        for (int el = (qk_dim == 64 ? 0 : lane / 8); el < tile_n; el += (qk_dim == 64 ? 1 : 4)) {
          k_bar_loc[c] = af_fma(s_arr[j0 + el], sh_k0[el * kStride + m], k_bar_loc[c]);
        }
      }
    }
    __syncthreads();
  }

  if (active_i) {
    o0_out[tok * d_v + vh0 + lane] = o_row_r[0];
    o0_out[tok * d_v + vh0 + lane + 32] = o_row_r[1];
    if (saved_out0) {
      saved_out0[tok * d_v + vh0 + lane] = o_row_r[0];
      saved_out0[tok * d_v + vh0 + lane + 32] = o_row_r[1];
    }
    if constexpr (qk_dim == 64) {
      k_bar[lane] = k_bar_loc[0];
      k_bar[lane + 32] = k_bar_loc[1];
    } else {
      k_bar_loc[0] += __shfl_xor_sync(kFullMask, k_bar_loc[0], 16);
      k_bar_loc[0] += __shfl_xor_sync(kFullMask, k_bar_loc[0], 8);
      if (lane < 8)
        k_bar[lane] = k_bar_loc[0];
    }
  }
  __syncwarp();

  const T s_ii = active_i ? s_arr[i] : T(0);
  T sum_s2_qdk2 = T(0);
  T lap_vgrad_r[kVChunks]{};

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* b_dj_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;
    const T* qig_c = qig_s + c * kStride;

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
#pragma unroll 8
      for (int mm = 0; mm < qk_dim; ++mm) {
        qdk_i = af_fma(qix_s[mm], af_ldg(kig + mm), qdk_i);
        mean_dq = af_fma(qig_c[mm], k_bar[mm], mean_dq);
      }
    }

    T dqc_v_r[kVChunks]{};
    T s2_q2_loc = T(0);

#pragma unroll 1
    for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      for (int idx = tid; idx < tile_n * qk_dim; idx += kAttnThreads) {
        const int tl = idx / qk_dim;
        const int m = idx % qk_dim;
        const std::size_t ko = static_cast<std::size_t>((e0 + tl) * d_qk + m);
        sh_k0[tl * kStride + m] = af_ldg(k_val_b + ko);
        sh_k1[tl * kStride + m] = af_ldg(k_gradc_b + ko);
      }
#pragma unroll
      for (int u = 0; u < kVLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl_v = idx >> 6;
        const int d = idx & 63;
        if (tl_v < tile_n) {
          const std::size_t vo = static_cast<std::size_t>((e0 + tl_v) * d_v + d);
          sh_v0[tl_v * kVSlab + d] = af_ldg(v_val_b + vo);
          sh_v1[tl_v * kVSlab + d] = af_ldg(v_gradc_b + vo);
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
          const T* kex = sh_k0 + lane * kStride;
          const T* keg = sh_k1 + lane * kStride;
#pragma unroll 8
          for (int mm = 0; mm < qk_dim; ++mm) {
            d_q = af_fma(qig_c[mm], kex[mm], d_q);
            d_k = af_fma(qix_s[mm], keg[mm], d_k);
          }
          dqc_tile = d_q - mean_dq;
          d_k_tile = d_k;
          const T sie_t = s_arr[e];
          gamma0_out[(tok * D + static_cast<std::size_t>(3 * e + c)) * 4 + h] = sie_t * d_k;
          s2_q2_loc = af_fma(sie_t * sie_t, d_k * d_k, s2_q2_loc);
          T cross = dqc_tile * (-s_ii * qdk_i);
          if (e == i)
            cross = af_fma(dqc_tile, qdk_i, cross);
          inn_arr[e] += (T(1) - T(2) * sie_t) * (d_k * d_k) + dqc_tile * dqc_tile + T(2) * cross;
        }
#pragma unroll 2
        for (int el = 0; el < tile_n; ++el) {
          const int e = e0 + el;
          const T dqc = __shfl_sync(kFullMask, dqc_tile, el);
          const T d_k = __shfl_sync(kFullMask, d_k_tile, el);
          const T sie = s_arr[e];
          T cd = (T(1) - sie) * d_k;
          if (e == i)
            cd += dqc;
          const T two_sie_cd = T(2) * sie * cd;
          const T sie_dqc = sie * dqc;
          dqc_v_r[0] = af_fma(sie_dqc, sh_v0[el * kVSlab + lane], dqc_v_r[0]);
          dqc_v_r[1] = af_fma(sie_dqc, sh_v0[el * kVSlab + lane + 32], dqc_v_r[1]);
          lap_vgrad_r[0] = af_fma(two_sie_cd, sh_v1[el * kVSlab + lane], lap_vgrad_r[0]);
          lap_vgrad_r[1] = af_fma(two_sie_cd, sh_v1[el * kVSlab + lane + 32], lap_vgrad_r[1]);
        }
      }
      __syncthreads();
    }

    if (active_i) {
      d0_out[(tok * 3 + static_cast<std::size_t>(c)) * d_v + vh0 + lane] = dqc_v_r[0];
      d0_out[(tok * 3 + static_cast<std::size_t>(c)) * d_v + vh0 + lane + 32] = dqc_v_r[1];
      sum_s2_qdk2 += warp_sum_af<T>(s2_q2_loc);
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

  T lap_acc[kVChunks] = {lap_vgrad_r[0], lap_vgrad_r[1]};
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
#pragma unroll
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl_v = idx >> 6;
      const int d = idx & 63;
      if (tl_v < tile_n) {
        const std::size_t vo = static_cast<std::size_t>((j0 + tl_v) * d_v + d);
        sh_v0[tl_v * kVSlab + d] = af_ldg(v_val_b + vo);
        sh_v1[tl_v * kVSlab + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();
    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const int j = j0 + el;
        const T inj = inn_arr[j];
        const T sj = s_arr[j];
        lap_acc[0] = af_fma(sj, sh_v1[el * kVSlab + lane], af_fma(inj, sh_v0[el * kVSlab + lane], lap_acc[0]));
        lap_acc[1] =
            af_fma(sj, sh_v1[el * kVSlab + lane + 32], af_fma(inj, sh_v0[el * kVSlab + lane + 32], lap_acc[1]));
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lo0_out[tok * d_v + vh0 + lane] = lap_acc[0];
    lo0_out[tok * d_v + vh0 + lane + 32] = lap_acc[1];
  }
}

template <typename T, bool UseNorm>
__global__ __launch_bounds__(128) void l0_compact_norms_and_pack_kernel(std::size_t B_c,
                                                                        std::size_t ne,
                                                                        ConstDeviceJetView<T> v0_5p,
                                                                        const T* __restrict__ o0,
                                                                        const T* __restrict__ lo0,
                                                                        const T* __restrict__ d0,
                                                                        const T* __restrict__ norm_scale,
                                                                        T* __restrict__ s0_val,
                                                                        T* __restrict__ beta0_base,
                                                                        T* __restrict__ y0_val,
                                                                        T* __restrict__ y0_lap_if_nonorm,
                                                                        T* __restrict__ saved_post,
                                                                        T* __restrict__ o0_hm,
                                                                        T* __restrict__ v0_hm,
                                                                        T* __restrict__ dv0_hm,
                                                                        T* __restrict__ d0_hm,
                                                                        T* __restrict__ oo_out,
                                                                        T* __restrict__ vv_out,
                                                                        T* __restrict__ vdv_out,
                                                                        T* __restrict__ dvdv_out,
                                                                        T* __restrict__ diag_dots) {
  // 1 CTA = 128 threads = 4 warps (warp wid = head h in 0..3) per token (b, i)
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok % ne;
  const std::size_t D = 3 * ne;
  const int tid = static_cast<int>(threadIdx.x);
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int d0_i = lane;
  const int d1_i = lane + 32;
  const int c0 = h * 64 + d0_i;
  const int c1 = h * 64 + d1_i;

  const T ox0 = af_ldg(o0 + tok * 256 + c0);
  const T ox1 = af_ldg(o0 + tok * 256 + c1);
  const T lx0 = af_ldg(lo0 + tok * 256 + c0);
  const T lx1 = af_ldg(lo0 + tok * 256 + c1);
  const T vx0 = af_ldg(v0_5p.val_ptr(b) + i * 256 + c0);
  const T vx1 = af_ldg(v0_5p.val_ptr(b) + i * 256 + c1);

  const std::size_t hm_tok = static_cast<std::size_t>(h) * (B_c * ne) + tok;
  o0_hm[hm_tok * 64 + d0_i] = ox0;
  o0_hm[hm_tok * 64 + d1_i] = ox1;
  v0_hm[hm_tok * 64 + d0_i] = vx0;
  v0_hm[hm_tok * 64 + d1_i] = vx1;

  __shared__ T s_oo[4];
  __shared__ T s_olo[4];

  if constexpr (UseNorm) {
    const T oo_h = warp_sum_af<T>(af_fma(ox0, ox0, ox1 * ox1));
    const T olo_h = warp_sum_af<T>(af_fma(ox0, lx0, ox1 * lx1));
    const T vv_h = warp_sum_af<T>(af_fma(vx0, vx0, vx1 * vx1));
    if (lane == 0) {
      s_oo[h] = oo_h;
      s_olo[h] = olo_h;
      oo_out[hm_tok] = oo_h;
      vv_out[hm_tok] = vv_h;
    }
    __syncthreads();
    constexpr T kInvC = T(1) / T(256);
    constexpr T kEps = static_cast<T>(1e-5);
    const T tot_oo = (s_oo[0] + s_oo[1]) + (s_oo[2] + s_oo[3]);
    const T sv = af_rsqrt(tot_oo * kInvC + kEps);
    if (tid == 0) {
      s0_val[tok] = sv;
      const T tot_olo = (s_olo[0] + s_olo[1]) + (s_olo[2] + s_olo[3]);
      beta0_base[tok] = sv * tot_olo * kInvC;
    }
    const T sc0 = (norm_scale != nullptr) ? af_ldg(norm_scale + c0) : T(1);
    const T sc1 = (norm_scale != nullptr) ? af_ldg(norm_scale + c1) : T(1);
    const T yv0 = sc0 * sv * ox0;
    const T yv1 = sc1 * sv * ox1;
    y0_val[tok * 256 + c0] = yv0;
    y0_val[tok * 256 + c1] = yv1;
    if (saved_post) {
      saved_post[tok * 256 + c0] = yv0;
      saved_post[tok * 256 + c1] = yv1;
    }
  } else {
    if (tid == 0) {
      s0_val[tok] = T(1);
      beta0_base[tok] = T(0);
    }
    y0_val[tok * 256 + c0] = ox0;
    y0_val[tok * 256 + c1] = ox1;
    y0_lap_if_nonorm[tok * 256 + c0] = lx0;
    y0_lap_if_nonorm[tok * 256 + c1] = lx1;
    if (saved_post) {
      saved_post[tok * 256 + c0] = ox0;
      saved_post[tok * 256 + c1] = ox1;
    }
  }

  for (int c = 0; c < 3; ++c) {
    const T dv0 = af_ldg(v0_5p.grad_ptr(b, c) + i * 256 + c0);
    const T dv1 = af_ldg(v0_5p.grad_ptr(b, c) + i * 256 + c1);
    const T dd0 = af_ldg(d0 + (tok * 3 + c) * 256 + c0);
    const T dd1 = af_ldg(d0 + (tok * 3 + c) * 256 + c1);
    const std::size_t hm_ec = static_cast<std::size_t>(h) * (B_c * D) + b * D + i * 3 + c;
    dv0_hm[hm_ec * 64 + d0_i] = dv0;
    dv0_hm[hm_ec * 64 + d1_i] = dv1;
    d0_hm[hm_ec * 64 + d0_i] = dd0;
    d0_hm[hm_ec * 64 + d1_i] = dd1;
    if constexpr (UseNorm) {
      const T vdv_h = warp_sum_af<T>(af_fma(vx0, dv0, vx1 * dv1));
      const T dvdv_h = warp_sum_af<T>(af_fma(dv0, dv0, dv1 * dv1));
      const T od_h = warp_sum_af<T>(af_fma(ox0, dd0, ox1 * dd1));
      const T vd_h = warp_sum_af<T>(af_fma(vx0, dd0, vx1 * dd1));
      const T dvd_h = warp_sum_af<T>(af_fma(dv0, dd0, dv1 * dd1));
      const T dd_h = warp_sum_af<T>(af_fma(dd0, dd0, dd1 * dd1));
      if (lane == 0) {
        vdv_out[hm_ec] = vdv_h;
        dvdv_out[hm_ec] = dvdv_h;
        const std::size_t diag_off = ((tok * 3 + c) * 4 + static_cast<std::size_t>(h)) * 4;
        diag_dots[diag_off + 0] = od_h;
        diag_dots[diag_off + 1] = vd_h;
        diag_dots[diag_off + 2] = dvd_h;
        diag_dots[diag_off + 3] = dd_h;
      }
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void l0_compact_alpha_and_lap_kernel(std::size_t B_c,
                                                                       std::size_t ne,
                                                                       const T* __restrict__ s0,
                                                                       const T* __restrict__ gamma0,
                                                                       const T* __restrict__ o0,
                                                                       const T* __restrict__ lo0,
                                                                       const T* __restrict__ d0,
                                                                       const T* __restrict__ v0_hm,
                                                                       const T* __restrict__ dv0_hm,
                                                                       const T* __restrict__ norm_scale,
                                                                       const T* __restrict__ s0_val,
                                                                       const T* __restrict__ beta0_base,
                                                                       const T* __restrict__ oo,
                                                                       const T* __restrict__ vv,
                                                                       const T* __restrict__ vdv,
                                                                       const T* __restrict__ dvdv,
                                                                       const T* __restrict__ diag_dots,
                                                                       const T* __restrict__ ov,
                                                                       const T* __restrict__ odv,
                                                                       T* __restrict__ alpha0_out,
                                                                       T* __restrict__ y0_lap_out) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok % ne;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const int tid = static_cast<int>(threadIdx.x);
  const int h_me = tid >> 5;
  const int lane = tid & 31;
  constexpr T kInvC = T(1) / T(256);

  const T sv = s0_val[tok];
  const T sv2 = sv * sv;

  // Pass 1: compute exact `alpha0[tok, ec]` and `sum_quad` across all D planes
  T sq_loc = T(0);
  for (std::size_t ec = static_cast<std::size_t>(tid); ec < D; ec += 128) {
    const std::size_t e = ec / 3;
    const std::size_t c = ec - e * 3;
    T dot_oa = T(0);
    T norm2_a = T(0);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const std::size_t bh = static_cast<std::size_t>(h) * B_c + b;
      const T g0 = af_ldg(gamma0 + (tok * D + ec) * 4 + h);
      const T s0h = af_ldg(s0 + (tok * ne + e) * 4 + h);
      const T ooh = af_ldg(oo + bh * ne + i);
      const T vvh = af_ldg(vv + bh * ne + e);
      const T ovh = af_ldg(ov + bh * nn + i * ne + e);
      const T odvh = af_ldg(odv + bh * (ne * D) + i * D + ec);
      const T vdvh = af_ldg(vdv + bh * D + ec);
      const T dvdvh = af_ldg(dvdv + bh * D + ec);

      dot_oa = af_fma(g0, ovh - ooh, af_fma(s0h, odvh, dot_oa));
      const T vmo2 = vvh - T(2) * ovh + ooh;
      norm2_a = af_fma(g0 * g0, vmo2, af_fma(s0h * s0h, dvdvh, af_fma(T(2) * g0 * s0h, vdvh - odvh, norm2_a)));
      if (e == i) {
        const std::size_t doff = ((tok * 3 + c) * 4 + static_cast<std::size_t>(h)) * 4;
        const T od = af_ldg(diag_dots + doff + 0);
        const T vd = af_ldg(diag_dots + doff + 1);
        const T dvd = af_ldg(diag_dots + doff + 2);
        const T dd = af_ldg(diag_dots + doff + 3);
        dot_oa += od;
        norm2_a += dd + T(2) * af_fma(g0, vd - od, s0h * dvd);
      }
    }
    const T alpha = (sv * dot_oa) * kInvC;
    const T g2 = norm2_a * kInvC;
    alpha0_out[tok * D + ec] = alpha;
    sq_loc += T(3) * alpha * alpha - g2;
  }

  __shared__ T s_sq[4];
  const T sq_w = warp_sum_af<T>(sq_loc);
  if (lane == 0)
    s_sq[h_me] = sq_w;
  __syncthreads();
  const T sum_quad = (s_sq[0] + s_sq[1]) + (s_sq[2] + s_sq[3]);

  // Pass 2: warp `h_me` accumulates `ly` for head `h_me` (`d0 = lane, d1 = lane + 32`)
  const int d0_i = lane;
  const int d1_i = lane + 32;
  const int c0 = h_me * 64 + d0_i;
  const int c1 = h_me * 64 + d1_i;
  const T ox0 = af_ldg(o0 + tok * 256 + c0);
  const T ox1 = af_ldg(o0 + tok * 256 + c1);
  const std::size_t bh_me = static_cast<std::size_t>(h_me) * B_c + b;
  const T* v_base = v0_hm + bh_me * ne * 64;
  const T* dv_base = dv0_hm + bh_me * D * 64;
  const T* al_row = alpha0_out + tok * D;
  const T* g0_row = gamma0 + tok * D * 4;
  const T* s0_row = s0 + tok * ne * 4;
  const T n2_sv2 = T(-2) * sv2;

  T ly0 = T(0), ly1 = T(0);
  T sum_wg_tot = T(0);
  for (std::size_t e = 0; e < ne; ++e) {
    const T s0h = af_ldg(s0_row + e * 4 + h_me);
    T sum_wg_e = T(0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const std::size_t ec = e * 3 + c;
      const T w_ec = n2_sv2 * al_row[ec];
      sum_wg_e = af_fma(w_ec, af_ldg(g0_row + ec * 4 + h_me), sum_wg_e);
      const T ws = w_ec * s0h;
      ly0 = af_fma(ws, af_ldg(dv_base + ec * 64 + d0_i), ly0);
      ly1 = af_fma(ws, af_ldg(dv_base + ec * 64 + d1_i), ly1);
    }
    sum_wg_tot += sum_wg_e;
    ly0 = af_fma(sum_wg_e, af_ldg(v_base + e * 64 + d0_i), ly0);
    ly1 = af_fma(sum_wg_e, af_ldg(v_base + e * 64 + d1_i), ly1);
  }
  ly0 = af_fma(-sum_wg_tot, ox0, ly0);
  ly1 = af_fma(-sum_wg_tot, ox1, ly1);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const T w_ic = n2_sv2 * al_row[i * 3 + c];
    ly0 = af_fma(w_ic, af_ldg(d0 + (tok * 3 + c) * 256 + c0), ly0);
    ly1 = af_fma(w_ic, af_ldg(d0 + (tok * 3 + c) * 256 + c1), ly1);
  }

  const T lx0 = af_ldg(lo0 + tok * 256 + c0);
  const T lx1 = af_ldg(lo0 + tok * 256 + c1);
  const T sc0 = (norm_scale != nullptr) ? af_ldg(norm_scale + c0) : T(1);
  const T sc1 = (norm_scale != nullptr) ? af_ldg(norm_scale + c1) : T(1);
  const T yu0 = sv * ox0;
  const T yu1 = sv * ox1;
  const T beta = beta0_base[tok];
  y0_lap_out[tok * 256 + c0] = sc0 * af_fma(sv2 * sum_quad, yu0, ly0 + sv * (lx0 - yu0 * beta));
  y0_lap_out[tok * 256 + c1] = sc1 * af_fma(sv2 * sum_quad, yu1, ly1 + sv * (lx1 - yu1 * beta));
}

template <typename T>
__global__ void scale_rows_matrix_kernel(std::size_t rows,
                                         std::size_t cols,
                                         const T* __restrict__ w_in,
                                         const T* __restrict__ row_scale_opt,
                                         T* __restrict__ w_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const std::size_t r = idx / cols;
  const T sc = (row_scale_opt != nullptr) ? af_ldg(row_scale_opt + r) : T(1);
  w_out[idx] = sc * af_ldg(w_in + idx);
}

template <typename T>
__global__ __launch_bounds__(128) void assemble_q1_compact_c256_kernel(std::size_t B_c,
                                                                       std::size_t ne,
                                                                       const T* __restrict__ s0,
                                                                       const T* __restrict__ gamma0,
                                                                       const T* __restrict__ s0_val,
                                                                       const T* __restrict__ alpha0,
                                                                       const T* __restrict__ V0Q,   // [4, B_c * ne, 32]
                                                                       const T* __restrict__ DV0Q,  // [4, B_c * D, 32]
                                                                       const T* __restrict__ O0Q,   // [4, B_c * ne, 32]
                                                                       const T* __restrict__ D0Q,   // [4, B_c * D, 32]
                                                                       const T* __restrict__ q1_val,  // [B_c * ne, 32]
                                                                       const T* __restrict__ q1_lap,  // [B_c * ne, 32]
                                                                       ConstDeviceJetView<T> q_5p,
                                                                       T* __restrict__ q_tm_out,
                                                                       T* __restrict__ saved_q) {
  // 1 warp (32 lanes = 32 cols of q_1) per (tok, pl)!
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (row >= B_c * ne * n_pl)
    return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t tok = row / n_pl;
  const std::size_t pl = row - tok * n_pl;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;

  T qv = T(0);
  if (pl == 0) {
    qv = af_ldg(q1_val + tok * 32 + lane) + af_ldg(q_5p.val_ptr(b) + i * 32 + lane);
    if (saved_q)
      saved_q[tok * 32 + lane] = qv;
  } else if (pl == D + 1) {
    qv = af_ldg(q1_lap + tok * 32 + lane) + af_ldg(q_5p.lap_ptr(b) + i * 32 + lane);
  } else {
    const std::size_t ec = pl - 1;
    const std::size_t e = ec / 3;
    const std::size_t c = ec - e * 3;
    const T sv = af_ldg(s0_val + tok);
    const T al = (alpha0 != nullptr) ? af_ldg(alpha0 + tok * D + ec) : T(0);
    const std::size_t bn_stride = B_c * ne;
    const std::size_t bd_stride = B_c * D;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const T g0h = af_ldg(gamma0 + (tok * D + ec) * 4 + h);
      const T s0h = af_ldg(s0 + (tok * ne + e) * 4 + h);
      const T co0 = sv * (g0h + sv * al);
      const std::size_t h_e = (static_cast<std::size_t>(h) * bn_stride + b * ne + e) * 32 + lane;
      const std::size_t h_i = (static_cast<std::size_t>(h) * bn_stride + tok) * 32 + lane;
      const std::size_t h_ec = (static_cast<std::size_t>(h) * bd_stride + b * D + ec) * 32 + lane;
      qv = af_fma(sv * s0h, af_ldg(DV0Q + h_ec), qv);
      qv = af_fma(sv * g0h, af_ldg(V0Q + h_e), qv);
      qv = af_fma(-co0, af_ldg(O0Q + h_i), qv);
      if (e == i) {
        qv = af_fma(sv, af_ldg(D0Q + h_ec), qv);
      }
    }
    if (e == i) {
      qv += af_ldg(q_5p.grad_ptr(b, c) + i * 32 + lane);
    }
  }
  q_tm_out[row * 32 + lane] = qv;
}

template <typename T>
__global__ __launch_bounds__(128) void assemble_a0_and_v0_compact_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    const T* __restrict__ s0,
    const T* __restrict__ gamma0,
    const T* __restrict__ s0_val,
    const T* __restrict__ alpha0,
    const T* __restrict__ norm0_scale,
    const T* __restrict__ v0_hm,   // [4, B_c * ne, 64]
    const T* __restrict__ dv0_hm,  // [4, B_c * D, 64]
    const T* __restrict__ o0_hm,   // [4, B_c * ne, 64]
    const T* __restrict__ d0_hm,   // [4, B_c * D, 64]
    const T* __restrict__ y0_val,  // [B_c * ne, 256]
    const T* __restrict__ y0_lap,  // [B_c * ne, 256]
    const T* __restrict__ V0V,     // [4, B_c * ne, 256]
    const T* __restrict__ DV0V,    // [4, B_c * D, 256]
    const T* __restrict__ O0V,     // [4, B_c * ne, 256]
    const T* __restrict__ D0V,     // [4, B_c * D, 256]
    const T* __restrict__ v0_val,  // [B_c * ne, 256]
    const T* __restrict__ v0_lap,  // [B_c * ne, 256]
    T* __restrict__ a_tm_out,
    T* __restrict__ v_a_tm_out) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int c0 = tid * 2;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t bn_stride = B_c * ne;
  const std::size_t bd_stride = B_c * D;
  const int hc = c0 >> 6;
  const int d0 = c0 & 63;

  T* a_base = a_tm_out + tok * n_pl * 256 + c0;
  T* v_base = v_a_tm_out + tok * n_pl * 256 + c0;

  if constexpr (std::is_same_v<T, float>) {
    *reinterpret_cast<float2*>(a_base) = __ldg(reinterpret_cast<const float2*>(y0_val + tok * 256 + c0));
    *reinterpret_cast<float2*>(v_base) = __ldg(reinterpret_cast<const float2*>(v0_val + tok * 256 + c0));
    *reinterpret_cast<float2*>(a_base + (D + 1) * 256) =
        __ldg(reinterpret_cast<const float2*>(y0_lap + tok * 256 + c0));
    *reinterpret_cast<float2*>(v_base + (D + 1) * 256) =
        __ldg(reinterpret_cast<const float2*>(v0_lap + tok * 256 + c0));

    const float sv = __ldg(s0_val + tok);
    const float sc0 = (norm0_scale != nullptr) ? __ldg(norm0_scale + c0) : 1.0f;
    const float sc1 = (norm0_scale != nullptr) ? __ldg(norm0_scale + c0 + 1) : 1.0f;
    const float2 o_hc =
        __ldg(reinterpret_cast<const float2*>(o0_hm + (static_cast<std::size_t>(hc) * bn_stride + tok) * 64 + d0));
    float2 O0V_reg[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      O0V_reg[h] =
          __ldg(reinterpret_cast<const float2*>(O0V + (static_cast<std::size_t>(h) * bn_stride + tok) * 256 + c0));
    }
    const float* s0_tok = s0 + tok * ne * 4;
    const float* g0_tok = gamma0 + tok * D * 4;
    const float* al_tok = (alpha0 != nullptr) ? (alpha0 + tok * D) : nullptr;

    for (std::size_t e = 0; e < ne; ++e) {
      const float s0_0 = __ldg(s0_tok + e * 4 + 0);
      const float s0_1 = __ldg(s0_tok + e * 4 + 1);
      const float s0_2 = __ldg(s0_tok + e * 4 + 2);
      const float s0_3 = __ldg(s0_tok + e * 4 + 3);
      const float s0_hc = (hc == 0) ? s0_0 : ((hc == 1) ? s0_1 : ((hc == 2) ? s0_2 : s0_3));
      const float2 v_hc = __ldg(
          reinterpret_cast<const float2*>(v0_hm + (static_cast<std::size_t>(hc) * bn_stride + b * ne + e) * 64 + d0));
      float2 V0V_e[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        V0V_e[h] = __ldg(
            reinterpret_cast<const float2*>(V0V + (static_cast<std::size_t>(h) * bn_stride + b * ne + e) * 256 + c0));
      }
      const bool is_diag = (e == i);
      const float s0_arr[4] = {s0_0, s0_1, s0_2, s0_3};
#pragma unroll
      for (std::size_t ax = 0; ax < 3; ++ax) {
        const std::size_t ec = e * 3 + ax;
        const float al = (al_tok != nullptr) ? __ldg(al_tok + ec) : 0.0f;
        const float4 g4 = __ldg(reinterpret_cast<const float4*>(g0_tok + ec * 4));
        const float g_arr[4] = {g4.x, g4.y, g4.z, g4.w};
        const float g_hc = g_arr[hc];
        const float co_hc = sv * (g_hc + sv * al);
        const std::size_t hc_ec = (static_cast<std::size_t>(hc) * bd_stride + b * D + ec) * 64 + d0;
        const float2 dv_hc = __ldg(reinterpret_cast<const float2*>(dv0_hm + hc_ec));
        float ax_v = fmaf(sv * s0_hc, dv_hc.x, fmaf(sv * g_hc, v_hc.x, -co_hc * o_hc.x));
        float ay_v = fmaf(sv * s0_hc, dv_hc.y, fmaf(sv * g_hc, v_hc.y, -co_hc * o_hc.y));
        if (is_diag) {
          const float2 d_hc = __ldg(reinterpret_cast<const float2*>(d0_hm + hc_ec));
          ax_v = fmaf(sv, d_hc.x, ax_v);
          ay_v = fmaf(sv, d_hc.y, ay_v);
        }
        *reinterpret_cast<float2*>(a_base + (1 + ec) * 256) = make_float2(ax_v * sc0, ay_v * sc1);

        float vx = 0.0f, vy = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float g0h = g_arr[h];
          const float s0h = s0_arr[h];
          const float co0 = sv * (g0h + sv * al);
          const std::size_t h_ec = (static_cast<std::size_t>(h) * bd_stride + b * D + ec) * 256 + c0;
          const float2 dv_h = __ldg(reinterpret_cast<const float2*>(DV0V + h_ec));
          vx = fmaf(sv * s0h, dv_h.x, vx);
          vx = fmaf(sv * g0h, V0V_e[h].x, vx);
          vx = fmaf(-co0, O0V_reg[h].x, vx);
          vy = fmaf(sv * s0h, dv_h.y, vy);
          vy = fmaf(sv * g0h, V0V_e[h].y, vy);
          vy = fmaf(-co0, O0V_reg[h].y, vy);
          if (is_diag) {
            const float2 d_h = __ldg(reinterpret_cast<const float2*>(D0V + h_ec));
            vx = fmaf(sv, d_h.x, vx);
            vy = fmaf(sv, d_h.y, vy);
          }
        }
        *reinterpret_cast<float2*>(v_base + (1 + ec) * 256) = make_float2(vx, vy);
      }
    }
  } else {
    a_base[0] = af_ldg(y0_val + tok * 256 + c0);
    a_base[1] = af_ldg(y0_val + tok * 256 + c0 + 1);
    v_base[0] = af_ldg(v0_val + tok * 256 + c0);
    v_base[1] = af_ldg(v0_val + tok * 256 + c0 + 1);
    a_base[(D + 1) * 256] = af_ldg(y0_lap + tok * 256 + c0);
    a_base[(D + 1) * 256 + 1] = af_ldg(y0_lap + tok * 256 + c0 + 1);
    v_base[(D + 1) * 256] = af_ldg(v0_lap + tok * 256 + c0);
    v_base[(D + 1) * 256 + 1] = af_ldg(v0_lap + tok * 256 + c0 + 1);

    const T sv = af_ldg(s0_val + tok);
    const T sc0 = (norm0_scale != nullptr) ? af_ldg(norm0_scale + c0) : T(1);
    const T sc1 = (norm0_scale != nullptr) ? af_ldg(norm0_scale + c0 + 1) : T(1);
    for (std::size_t ec = 0; ec < D; ++ec) {
      const std::size_t e = ec / 3;
      const T al = (alpha0 != nullptr) ? af_ldg(alpha0 + tok * D + ec) : T(0);
      T ax = T(0), ay = T(0), vx = T(0), vy = T(0);
      {
        const T g0h = af_ldg(gamma0 + (tok * D + ec) * 4 + hc);
        const T s0h = af_ldg(s0 + (tok * ne + e) * 4 + hc);
        const T co0 = sv * (g0h + sv * al);
        const std::size_t h_e = (static_cast<std::size_t>(hc) * bn_stride + b * ne + e) * 64 + d0;
        const std::size_t h_i = (static_cast<std::size_t>(hc) * bn_stride + tok) * 64 + d0;
        const std::size_t h_ec = (static_cast<std::size_t>(hc) * bd_stride + b * D + ec) * 64 + d0;
        ax = af_fma(sv * s0h, af_ldg(dv0_hm + h_ec), ax);
        ax = af_fma(sv * g0h, af_ldg(v0_hm + h_e), ax);
        ax = af_fma(-co0, af_ldg(o0_hm + h_i), ax);
        ay = af_fma(sv * s0h, af_ldg(dv0_hm + h_ec + 1), ay);
        ay = af_fma(sv * g0h, af_ldg(v0_hm + h_e + 1), ay);
        ay = af_fma(-co0, af_ldg(o0_hm + h_i + 1), ay);
        if (e == i) {
          ax = af_fma(sv, af_ldg(d0_hm + h_ec), ax);
          ay = af_fma(sv, af_ldg(d0_hm + h_ec + 1), ay);
        }
        a_base[(1 + ec) * 256] = ax * sc0;
        a_base[(1 + ec) * 256 + 1] = ay * sc1;
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const T g0h = af_ldg(gamma0 + (tok * D + ec) * 4 + h);
        const T s0h = af_ldg(s0 + (tok * ne + e) * 4 + h);
        const T co0 = sv * (g0h + sv * al);
        const std::size_t h_e = (static_cast<std::size_t>(h) * bn_stride + b * ne + e) * 256 + c0;
        const std::size_t h_i = (static_cast<std::size_t>(h) * bn_stride + tok) * 256 + c0;
        const std::size_t h_ec = (static_cast<std::size_t>(h) * bd_stride + b * D + ec) * 256 + c0;
        vx = af_fma(sv * s0h, af_ldg(DV0V + h_ec), vx);
        vx = af_fma(sv * g0h, af_ldg(V0V + h_e), vx);
        vx = af_fma(-co0, af_ldg(O0V + h_i), vx);
        vy = af_fma(sv * s0h, af_ldg(DV0V + h_ec + 1), vy);
        vy = af_fma(sv * g0h, af_ldg(V0V + h_e + 1), vy);
        vy = af_fma(-co0, af_ldg(O0V + h_i + 1), vy);
        if (e == i) {
          vx = af_fma(sv, af_ldg(D0V + h_ec), vx);
          vy = af_fma(sv, af_ldg(D0V + h_ec + 1), vy);
        }
      }
      v_base[(1 + ec) * 256] = vx;
      v_base[(1 + ec) * 256 + 1] = vy;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void assemble_l0_proj_compact_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    const T* __restrict__ s0,
    const T* __restrict__ gamma0,
    const T* __restrict__ s0_val_opt,  // nullptr for raw `O_0 @ W_o0`, non-null for `a_0 @ W_va0`
    const T* __restrict__ alpha0_opt,  // non-null when RMSNorm active on `Y_0`
    const T* __restrict__ V0M,         // [4, B_c * ne, 256]
    const T* __restrict__ DV0M,        // [4, B_c * D, 256]
    const T* __restrict__ O0M,         // [4, B_c * ne, 256]
    const T* __restrict__ D0M,         // [4, B_c * D, 256]
    const T* __restrict__ out_val,     // [B_c * ne, 256]
    const T* __restrict__ out_lap,     // [B_c * ne, 256]
    T* __restrict__ tm_out,
    T* __restrict__ saved_val_opt) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const int c0 = tid * 2;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t bn_stride = B_c * ne;
  const std::size_t bd_stride = B_c * D;
  T* out_base = tm_out + tok * n_pl * 256 + c0;

  if constexpr (std::is_same_v<T, float>) {
    const float2 ov = __ldg(reinterpret_cast<const float2*>(out_val + tok * 256 + c0));
    *reinterpret_cast<float2*>(out_base) = ov;
    if (saved_val_opt != nullptr) {
      *reinterpret_cast<float2*>(saved_val_opt + tok * 256 + c0) = ov;
    }
    *reinterpret_cast<float2*>(out_base + (D + 1) * 256) =
        __ldg(reinterpret_cast<const float2*>(out_lap + tok * 256 + c0));

    const float sv = (s0_val_opt != nullptr) ? __ldg(s0_val_opt + tok) : 1.0f;
    float2 O0M_reg[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      O0M_reg[h] =
          __ldg(reinterpret_cast<const float2*>(O0M + (static_cast<std::size_t>(h) * bn_stride + tok) * 256 + c0));
    }
    const float* s0_tok = s0 + tok * ne * 4;
    const float* g0_tok = gamma0 + tok * D * 4;
    const float* al_tok = (alpha0_opt != nullptr) ? (alpha0_opt + tok * D) : nullptr;

    for (std::size_t e = 0; e < ne; ++e) {
      const float4 s4 = __ldg(reinterpret_cast<const float4*>(s0_tok + e * 4));
      const float s_arr[4] = {s4.x, s4.y, s4.z, s4.w};
      float2 V0M_e[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 v_he = __ldg(
            reinterpret_cast<const float2*>(V0M + (static_cast<std::size_t>(h) * bn_stride + b * ne + e) * 256 + c0));
        V0M_e[h] = make_float2(v_he.x - O0M_reg[h].x, v_he.y - O0M_reg[h].y);
      }
      const bool is_diag = (e == i);
#pragma unroll
      for (std::size_t ax = 0; ax < 3; ++ax) {
        const std::size_t ec = e * 3 + ax;
        const float4 g4 = __ldg(reinterpret_cast<const float4*>(g0_tok + ec * 4));
        const float g_arr[4] = {g4.x, g4.y, g4.z, g4.w};
        float vx = 0.0f, vy = 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const std::size_t h_ec = (static_cast<std::size_t>(h) * bd_stride + b * D + ec) * 256 + c0;
          const float2 dv_h = __ldg(reinterpret_cast<const float2*>(DV0M + h_ec));
          vx = fmaf(s_arr[h], dv_h.x, fmaf(g_arr[h], V0M_e[h].x, vx));
          vy = fmaf(s_arr[h], dv_h.y, fmaf(g_arr[h], V0M_e[h].y, vy));
          if (is_diag) {
            const float2 d_h = __ldg(reinterpret_cast<const float2*>(D0M + h_ec));
            vx += d_h.x;
            vy += d_h.y;
          }
        }
        vx *= sv;
        vy *= sv;
        if (al_tok != nullptr) {
          const float sal = sv * __ldg(al_tok + ec);
          vx = fmaf(-sal, ov.x, vx);
          vy = fmaf(-sal, ov.y, vy);
        }
        *reinterpret_cast<float2*>(out_base + (1 + ec) * 256) = make_float2(vx, vy);
      }
    }
  } else {
    const T ov0 = af_ldg(out_val + tok * 256 + c0);
    const T ov1 = af_ldg(out_val + tok * 256 + c0 + 1);
    out_base[0] = ov0;
    out_base[1] = ov1;
    if (saved_val_opt != nullptr) {
      saved_val_opt[tok * 256 + c0] = ov0;
      saved_val_opt[tok * 256 + c0 + 1] = ov1;
    }
    out_base[(D + 1) * 256] = af_ldg(out_lap + tok * 256 + c0);
    out_base[(D + 1) * 256 + 1] = af_ldg(out_lap + tok * 256 + c0 + 1);

    const T sv = (s0_val_opt != nullptr) ? af_ldg(s0_val_opt + tok) : T(1);
    for (std::size_t ec = 0; ec < D; ++ec) {
      const std::size_t e = ec / 3;
      T vx = T(0), vy = T(0);
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const T g0h = af_ldg(gamma0 + (tok * D + ec) * 4 + h);
        const T s0h = af_ldg(s0 + (tok * ne + e) * 4 + h);
        const std::size_t h_e = (static_cast<std::size_t>(h) * bn_stride + b * ne + e) * 256 + c0;
        const std::size_t h_i = (static_cast<std::size_t>(h) * bn_stride + tok) * 256 + c0;
        const std::size_t h_ec = (static_cast<std::size_t>(h) * bd_stride + b * D + ec) * 256 + c0;
        vx = af_fma(s0h, af_ldg(DV0M + h_ec), vx);
        vx = af_fma(g0h, af_ldg(V0M + h_e) - af_ldg(O0M + h_i), vx);
        vy = af_fma(s0h, af_ldg(DV0M + h_ec + 1), vy);
        vy = af_fma(g0h, af_ldg(V0M + h_e + 1) - af_ldg(O0M + h_i + 1), vy);
        if (e == i) {
          vx += af_ldg(D0M + h_ec);
          vy += af_ldg(D0M + h_ec + 1);
        }
      }
      vx *= sv;
      vy *= sv;
      if (alpha0_opt != nullptr) {
        const T sal = sv * af_ldg(alpha0_opt + tok * D + ec);
        vx = af_fma(-sal, ov0, vx);
        vy = af_fma(-sal, ov1, vy);
      }
      out_base[(1 + ec) * 256] = vx;
      out_base[(1 + ec) * 256 + 1] = vy;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(kAttnThreads, 2) void factored_dense_q_compact_c256_kernel(std::size_t b_offset,
                                                                                        std::size_t B_sub,
                                                                                        std::size_t B_total,
                                                                                        std::size_t ne_sz,
                                                                                        const T* __restrict__ q_tm,
                                                                                        ConstDeviceJetView<T> k_5p,
                                                                                        ConstDeviceJetView<T> v_5p,
                                                                                        const T* __restrict__ b_hm_all,
                                                                                        std::size_t h_tot,
                                                                                        std::size_t bias_col0,
                                                                                        T* __restrict__ s_out,
                                                                                        T* __restrict__ gamma_out,
                                                                                        T* __restrict__ o_out,
                                                                                        T* __restrict__ lo_out,
                                                                                        T* __restrict__ d_out,
                                                                                        T* __restrict__ M_hm_out,
                                                                                        std::size_t warp_stride,
                                                                                        T* __restrict__ saved_probs) {
  constexpr int kVChunks = 2;
  constexpr int kVSlab = 64;
  constexpr int kVLoadIters = (kCoopJTile * kVSlab) / kAttnThreads;
  constexpr int qk_dim = 8;
  constexpr int v_dim = 64;
  constexpr int d_qk = 32;
  constexpr int d_v = 256;

  const int ne = static_cast<int>(ne_sz);
  const std::size_t D = 3 * ne_sz;
  const std::size_t n_pl = D + 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * 4)
    return;
  const std::size_t b = b_offset + (bh_sub >> 2);
  const int h = static_cast<int>(bh_sub & 3);
  const int i = static_cast<int>(blockIdx.x) * kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);

  const int qh0 = h * qk_dim;
  const int vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + static_cast<std::size_t>(h);
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t q_flat = ne_sz * d_qk;
  const std::size_t v_flat = ne_sz * d_v;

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

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;

  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_grad0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;
  const T* v_val_b = v_5p.val_ptr(b) + vh0;
  const T* v_grad0_b = v_5p.grad_ptr(b, 0) + vh0;
  const T* v_lap_b = v_5p.lap_ptr(b) + vh0;

  const std::size_t tok = b * ne_sz + static_cast<std::size_t>(i);
  const T* q_base_tm = active_i ? (q_tm + (tok * n_pl) * d_qk + qh0) : nullptr;
  const T* q_grad0_i = active_i ? (q_base_tm + d_qk) : nullptr;
  const T* q_lap_i = active_i ? (q_base_tm + (D + 1) * d_qk) : nullptr;
  if (active_i && lane < 8) {
    qix_s[lane] = af_ldg(q_base_tm + lane);
  }
  __syncwarp();

  T max_z = af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    const int tl = tid >> 3;
    const int m = tid & 7;
    if (tl < tile_n) {
      const std::size_t ko = static_cast<std::size_t>((j0 + tl) * d_qk + m);
      sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + ko);
      sh_k1[tl * kMaxFastQk + m] = af_ldg(k_lap_b + ko);
    }
    __syncthreads();
    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? af_ldg(b_val_row + j) : T(0);
      T ir0 = (b_lap_row != nullptr) ? af_ldg(b_lap_row + j) : T(0);
#pragma unroll
      for (int mm = 0; mm < 8; ++mm) {
        const T qxm = qix_s[mm];
        z = af_fma(qxm, kjx[mm], z);
        ir0 = af_fma(qxm, kjl[mm], ir0);
      }
      s_arr[j] = z;
      ir_arr[j] = ir0;
      if (z > max_z)
        max_z = z;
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
      const T sj = s_arr[j] * inv_s;
      s_arr[j] = sj;
      s_out[(tok * ne_sz + static_cast<std::size_t>(j)) * 4 + h] = sj;
      if (saved_probs) {
        saved_probs[((b * 4 + static_cast<std::size_t>(h)) * ne_sz + static_cast<std::size_t>(i)) * ne_sz +
                    static_cast<std::size_t>(j)] = sj;
      }
    }
  }
  __syncwarp();

  T o_row_r[kVChunks]{};
  T k_bar_loc = T(0);
  T m_cov_r[kVChunks][8]{};
  const int kb_g = lane >> 3;
  const int kb_m = lane & 7;

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    const int tl = tid >> 3;
    const int m = tid & 7;
    if (tl < tile_n) {
      sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
    }
#pragma unroll 4
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl_v = idx >> 6;
      const int d = idx & 63;
      if (tl_v < tile_n) {
        sh_v0[tl_v * kVSlab + d] = af_ldg(v_val_b + static_cast<std::size_t>((j0 + tl_v) * d_v + d));
      }
    }
    __syncthreads();
    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const T sj = s_arr[j0 + el];
        const T vj0 = sh_v0[el * kVSlab + lane];
        const T vj1 = sh_v0[el * kVSlab + lane + 32];
        o_row_r[0] = af_fma(sj, vj0, o_row_r[0]);
        o_row_r[1] = af_fma(sj, vj1, o_row_r[1]);
        const T* kj = sh_k0 + el * kMaxFastQk;
#pragma unroll
        for (int mm = 0; mm < 8; ++mm) {
          const T sjk = sj * kj[mm];
          m_cov_r[0][mm] = af_fma(sjk, vj0, m_cov_r[0][mm]);
          m_cov_r[1][mm] = af_fma(sjk, vj1, m_cov_r[1][mm]);
        }
      }
      for (int el = kb_g; el < tile_n; el += 4) {
        k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + kb_m], k_bar_loc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    o_out[tok * d_v + vh0 + lane] = o_row_r[0];
    o_out[tok * d_v + vh0 + lane + 32] = o_row_r[1];
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 8);
    if (lane < 8)
      k_bar[lane] = k_bar_loc;
  }
  __syncwarp();
  if (active_i) {
    T* m_dst = M_hm_out + (static_cast<std::size_t>(h) * (B_total * ne_sz) + tok) * (8 * 64);
#pragma unroll
    for (int mm = 0; mm < 8; ++mm) {
      const T kbm = k_bar[mm];
      m_cov_r[0][mm] -= kbm * o_row_r[0];
      m_cov_r[1][mm] -= kbm * o_row_r[1];
      m_dst[mm * 64 + lane] = m_cov_r[0][mm];
      m_dst[mm * 64 + lane + 32] = m_cov_r[1][mm];
    }
  }

  const T s_ii = active_i ? s_arr[i] : T(0);
  T u_loc = T(0);
  T g_loc[2]{};
  T lap_vgrad_r[kVChunks]{};
  T ac_v_r[3][kVChunks]{};

  // Precompute per-coordinate `mean_bi`, `bii`, `qgi_kbar` & `qgi` ONCE before the `e0` loop!
  T mean_bi_arr[3]{}, bii_arr[3]{}, qgi_kbar_arr[3]{};
  T qgi_reg[3]{};
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const T* b_di_row = (active_i && b_hm != nullptr)
                            ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                            : nullptr;
    const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
    T mean_bi = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (int j = lane; j < ne; j += 32) {
          mean_bi = af_fma(s_arr[j], af_ldg(b_di_row + j), mean_bi);
        }
        mean_bi = warp_sum_af<T>(mean_bi);
      }
      if (lane < 8) {
        qgi_reg[c] = af_ldg(q_grad0_i + static_cast<std::size_t>(3 * i + c) * d_qk + lane);
        qgi_s[lane] = qgi_reg[c];
      }
    }
    __syncwarp();
    T bii = T(0), qgi_kbar = T(0);
    if (active_i) {
      const T* kig = k_gradc_b + static_cast<std::size_t>(i * d_qk);
#pragma unroll
      for (int mm = 0; mm < 8; ++mm) {
        bii = af_fma(qix_s[mm], af_ldg(kig + mm), bii);
        qgi_kbar = af_fma(qgi_s[mm], k_bar[mm], qgi_kbar);
      }
    }
    mean_bi_arr[c] = mean_bi;
    bii_arr[c] = bii;
    qgi_kbar_arr[c] = qgi_kbar;
  }

  // Flip `e0` outer / `c = 0,1,2` inner: load `k_val` & `v_val` ONCE per `e0` tile (and ZERO reloads
  // when `ne <= kCoopJTile`, since Pass 2 ALREADY left all `sh_k0` & `sh_v0` in SMEM!)
  const bool need_kv_reload = (ne > kCoopJTile);
  const int lane_m = lane & 7;
  const int lane_c24 = lane >> 3;  // 0, 1, 2 for lane < 24 -> coalesced 3-coord q_tm load!

#pragma unroll 1
  for (int e0 = 0; e0 < ne; e0 += kCoopJTile) {
    const int tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
    if (need_kv_reload) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((e0 + tl) * d_qk + m));
      }
#pragma unroll 4
      for (int u = 0; u < kVLoadIters; ++u) {
        const int idx = tid + u * kAttnThreads;
        const int tl_v = idx >> 6;
        const int d = idx & 63;
        if (tl_v < tile_n) {
          sh_v0[tl_v * kVSlab + d] = af_ldg(v_val_b + static_cast<std::size_t>((e0 + tl_v) * d_v + d));
        }
      }
      __syncthreads();
    }

#pragma unroll 1
    for (int c = 0; c < 3; ++c) {
      const T* b_di_row = (active_i && b_hm != nullptr)
                              ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                              : nullptr;
      const T* b_dj_row = (active_i && b_hm != nullptr)
                              ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                              : nullptr;
      const T* k_gradc_b = k_grad0_b + static_cast<std::size_t>(c) * q_flat;
      const T* v_gradc_b = v_grad0_b + static_cast<std::size_t>(c) * v_flat;

      {
        const int tl = tid >> 3;
        const int m = tid & 7;
        if (tl < tile_n) {
          sh_k1[tl * kMaxFastQk + m] = af_ldg(k_gradc_b + static_cast<std::size_t>((e0 + tl) * d_qk + m));
        }
#pragma unroll 4
        for (int u = 0; u < kVLoadIters; ++u) {
          const int idx = tid + u * kAttnThreads;
          const int tl_v = idx >> 6;
          const int d = idx & 63;
          if (tl_v < tile_n) {
            sh_v1[tl_v * kVSlab + d] = af_ldg(v_gradc_b + static_cast<std::size_t>((e0 + tl_v) * d_v + d));
          }
        }
      }
      if (active_i && lane < 8)
        qgi_s[lane] = qgi_reg[c];
      __syncthreads();

      if (active_i) {
        T ac_tile = T(0);
        T bj_tile = T(0);
        if (lane < tile_n) {
          const int e = e0 + lane;
          const T bi = (b_di_row != nullptr) ? af_ldg(b_di_row + e) : T(0);
          T bj_t = (b_dj_row != nullptr) ? af_ldg(b_dj_row + e) : T(0);
          T cqi_t = -qgi_kbar_arr[c];
          const T* kex = sh_k0 + lane * kMaxFastQk;
          const T* keg = sh_k1 + lane * kMaxFastQk;
#pragma unroll
          for (int mm = 0; mm < 8; ++mm) {
            bj_t = af_fma(qix_s[mm], keg[mm], bj_t);
            cqi_t = af_fma(qgi_s[mm], kex[mm], cqi_t);
          }
          ac_tile = bi - mean_bi_arr[c];
          bj_tile = bj_t;
          const T sie_t = s_arr[e];
          gamma_out[(tok * D + static_cast<std::size_t>(3 * e + c)) * 4 + h] = sie_t * bj_t;
          T ac_bii = ac_tile * (-s_ii * bii_arr[c]);
          if (e == i)
            ac_bii = af_fma(ac_tile, bii_arr[c], ac_bii);
          ir_arr[e] +=
              (T(1) - T(2) * sie_t) * (bj_t * bj_t) + ac_tile * ac_tile + T(2) * ac_tile * cqi_t + T(2) * ac_bii;
        }
        __syncwarp();

        const T* qg_ptr = q_grad0_i + static_cast<std::size_t>(3 * e0 + c) * d_qk + lane;
        const std::size_t q_step_stride = 3 * d_qk;
        for (int el = 0; el < tile_n; ++el) {
          const int e = e0 + el;
          const T my_qg = (lane < 8) ? af_ldg(qg_ptr) : T(0);
          const T qg_m = __shfl_sync(kFullMask, my_qg, lane_m);
          const T qg_gm0 = __shfl_sync(kFullMask, my_qg, lane >> 3);
          const T qg_gm1 = __shfl_sync(kFullMask, my_qg, 4 + (lane >> 3));
          g_loc[0] = af_fma(qg_gm0, qg_m, g_loc[0]);
          g_loc[1] = af_fma(qg_gm1, qg_m, g_loc[1]);

          T red_k = T(0);
          if (lane < 16) {
            const T k_term =
                (lane < 8) ? sh_k1[el * kMaxFastQk + lane_m] : (sh_k0[el * kMaxFastQk + lane_m] - k_bar[lane_m]);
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
          if (e == i)
            cd += ac;
          const T two_sie_cd = T(2) * sie * cd;
          const T sie_ac = sie * ac;

          ac_v_r[c][0] = af_fma(sie_ac, sh_v0[el * kVSlab + lane], ac_v_r[c][0]);
          ac_v_r[c][1] = af_fma(sie_ac, sh_v0[el * kVSlab + lane + 32], ac_v_r[c][1]);
          lap_vgrad_r[0] = af_fma(two_sie_cd, sh_v1[el * kVSlab + lane], lap_vgrad_r[0]);
          lap_vgrad_r[1] = af_fma(two_sie_cd, sh_v1[el * kVSlab + lane + 32], lap_vgrad_r[1]);

          if (lane < 8)
            u_loc = af_fma(s_sm, my_qg, u_loc);
          if (lane == 0)
            ir_arr[e] += T(2) * af_fma(bj, cqd, red_k);
          qg_ptr += q_step_stride;
        }
      }
      __syncthreads();
    }
  }
  (void)lane_c24;

  if (active_i) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      d_out[(tok * 3 + static_cast<std::size_t>(c)) * d_v + vh0 + lane] = ac_v_r[c][0];
      d_out[(tok * 3 + static_cast<std::size_t>(c)) * d_v + vh0 + lane + 32] = ac_v_r[c][1];
    }
    if (lane < 8)
      u_bar[lane] = u_loc;
    g_cov[lane] = g_loc[0];
    g_cov[lane + 32] = g_loc[1];
  }
  __syncwarp();
  if (active_i && lane < 8) {
    const T qil_m = af_ldg(q_lap_i + lane);
    T gk = T(0);
#pragma unroll
    for (int n = 0; n < 8; ++n)
      gk = af_fma(g_cov[lane * 8 + n], k_bar[n], gk);
    c_coeff[lane] = qil_m - T(2) * gk - T(2) * u_bar[lane];
  }
  __syncwarp();

#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    if (need_kv_reload) {
      const int tl = tid >> 3;
      const int m = tid & 7;
      if (tl < tile_n) {
        sh_k0[tl * kMaxFastQk + m] = af_ldg(k_val_b + static_cast<std::size_t>((j0 + tl) * d_qk + m));
      }
      __syncthreads();
    }
    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      T g_k2 = T(0);
#pragma unroll
      for (int mm = 0; mm < 8; ++mm) {
        T gk = T(0);
#pragma unroll
        for (int n = 0; n < 8; ++n)
          gk = af_fma(g_cov[mm * 8 + n], kjx[n], gk);
        g_k2 = af_fma(kjx[mm], gk, g_k2);
      }
      ir_arr[j] += g_k2;
    }
    if (need_kv_reload)
      __syncthreads();
  }

  if (active_i) {
    T mean_ir = T(0);
    for (int j = lane; j < ne; j += 32)
      mean_ir = af_fma(s_arr[j], ir_arr[j], mean_ir);
    mean_ir = warp_sum_af<T>(mean_ir);
    for (int j = lane; j < ne; j += 32)
      ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
  }
  __syncwarp();

  T lap_acc[kVChunks] = {lap_vgrad_r[0], lap_vgrad_r[1]};
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const int tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
#pragma unroll
    for (int u = 0; u < kVLoadIters; ++u) {
      const int idx = tid + u * kAttnThreads;
      const int tl_v = idx >> 6;
      const int d = idx & 63;
      if (tl_v < tile_n) {
        const std::size_t vo = static_cast<std::size_t>((j0 + tl_v) * d_v + d);
        if (need_kv_reload)
          sh_v0[tl_v * kVSlab + d] = af_ldg(v_val_b + vo);
        sh_v1[tl_v * kVSlab + d] = af_ldg(v_lap_b + vo);
      }
    }
    __syncthreads();
    if (active_i) {
      for (int el = 0; el < tile_n; ++el) {
        const int j = j0 + el;
        const T irj = ir_arr[j];
        const T sj = s_arr[j];
        lap_acc[0] = af_fma(sj, sh_v1[el * kVSlab + lane], af_fma(irj, sh_v0[el * kVSlab + lane], lap_acc[0]));
        lap_acc[1] =
            af_fma(sj, sh_v1[el * kVSlab + lane + 32], af_fma(irj, sh_v0[el * kVSlab + lane + 32], lap_acc[1]));
      }
    }
    __syncthreads();
  }

  if (active_i) {
    T t0 = lap_acc[0], t1 = lap_acc[1];
#pragma unroll
    for (int mm = 0; mm < 8; ++mm) {
      const T cc = c_coeff[mm];
      t0 = af_fma(cc, m_cov_r[0][mm], t0);
      t1 = af_fma(cc, m_cov_r[1][mm], t1);
    }
    lo_out[tok * d_v + vh0 + lane] = t0;
    lo_out[tok * d_v + vh0 + lane + 32] = t1;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void pack_d1_basis_hm_kernel(std::size_t B_c,
                                                               std::size_t ne,
                                                               ConstDeviceJetView<T> v1_5p,
                                                               const T* __restrict__ o1,
                                                               const T* __restrict__ d1,
                                                               const T* __restrict__ y0_lap,
                                                               const T* __restrict__ lo1,
                                                               T* __restrict__ o1_hm,
                                                               T* __restrict__ v1_hm,
                                                               T* __restrict__ dv1_hm,
                                                               T* __restrict__ d1_hm,
                                                               T* __restrict__ a1_lap_out) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t D = 3 * ne;
  const int tid = static_cast<int>(threadIdx.x);
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int d0_i = lane, d1_i = lane + 32;
  const int c0 = h * 64 + d0_i, c1 = h * 64 + d1_i;
  const std::size_t hm_tok = static_cast<std::size_t>(h) * (B_c * ne) + tok;

  o1_hm[hm_tok * 64 + d0_i] = af_ldg(o1 + tok * 256 + c0);
  o1_hm[hm_tok * 64 + d1_i] = af_ldg(o1 + tok * 256 + c1);
  v1_hm[hm_tok * 64 + d0_i] = af_ldg(v1_5p.val_ptr(b) + i * 256 + c0);
  v1_hm[hm_tok * 64 + d1_i] = af_ldg(v1_5p.val_ptr(b) + i * 256 + c1);
  a1_lap_out[tok * 256 + c0] = af_ldg(y0_lap + tok * 256 + c0) + af_ldg(lo1 + tok * 256 + c0);
  a1_lap_out[tok * 256 + c1] = af_ldg(y0_lap + tok * 256 + c1) + af_ldg(lo1 + tok * 256 + c1);
  for (int c = 0; c < 3; ++c) {
    const std::size_t hm_ec = static_cast<std::size_t>(h) * (B_c * D) + b * D + i * 3 + c;
    dv1_hm[hm_ec * 64 + d0_i] = af_ldg(v1_5p.grad_ptr(b, c) + i * 256 + c0);
    dv1_hm[hm_ec * 64 + d1_i] = af_ldg(v1_5p.grad_ptr(b, c) + i * 256 + c1);
    d1_hm[hm_ec * 64 + d0_i] = af_ldg(d1 + (tok * 3 + c) * 256 + c0);
    d1_hm[hm_ec * 64 + d1_i] = af_ldg(d1 + (tok * 3 + c) * 256 + c1);
  }
}

template <typename T, bool UseNorm, bool WriteSpinEc>
__global__ __launch_bounds__(128, 2) void fused_d0_factored_waa_tanh_rmsnorm_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    const T* __restrict__ s0,
    const T* __restrict__ gamma0,
    const T* __restrict__ s0_val,
    const T* __restrict__ alpha0,
    const T* __restrict__ norm0_scale,
    const T* __restrict__ y0_val,
    const T* __restrict__ o0,
    const T* __restrict__ d0,
    const T* __restrict__ v0_hm,
    const T* __restrict__ dv0_hm,
    const T* __restrict__ s1,
    const T* __restrict__ gamma1,
    const T* __restrict__ o1,
    const T* __restrict__ d1,
    const T* __restrict__ v1_hm,
    const T* __restrict__ dv1_hm,
    const T* __restrict__ M1_hm,
    const T* __restrict__ q1_tm,
    const T* __restrict__ V0W,   // [4, B_c * ne, 256]
    const T* __restrict__ DV0W,  // [4, B_c * D, 256]
    const T* __restrict__ O0W,   // [4, B_c * ne, 256]
    const T* __restrict__ D0W,   // [4, B_c * D, 256]
    const T* __restrict__ V1W,   // [4, B_c * ne, 256]
    const T* __restrict__ DV1W,  // [4, B_c * D, 256]
    const T* __restrict__ O1W,   // [4, B_c * ne, 256]
    const T* __restrict__ D1W,   // [4, B_c * D, 256]
    const T* __restrict__ M1W,   // [4, B_c * ne * 8, 256]
    const T* __restrict__ a1_lap,
    const T* __restrict__ ha1_lap,
    ConstDeviceJetView<T> hg_5p,
    const T* __restrict__ bias_opt,
    const T* __restrict__ norm1_scale,
    T* __restrict__ a_tm_out,
    T* __restrict__ a_spin_ec_out,
    std::size_t ns0,
    T* __restrict__ saved_attended,
    T* __restrict__ saved_tanh,
    T* __restrict__ saved_pre,
    T* __restrict__ saved_post) {
  using Vec2 = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
  // Grid: (ne, B_c) so all `ne` tokens of walker `b` share `V0W/DV0W/V1W/DV1W` in L2!
  // Dynamic SMEM caches `M1W[4][8][256]` ONCE per token (32 KB FP32 / 64 KB FP64 -> ZERO L2 traffic!).
  // Outer loop processes `e = 0..ne-1` (ALL 3 coords `c = 0,1,2` at once -> 3x reuse of V/VW/M1W & 6x fewer barriers!).
  extern __shared__ unsigned char smem_raw[];
  Vec2* s_m1w = reinterpret_cast<Vec2*>(smem_raw);  // [32][128] Vec2

  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (i >= ne || b >= B_c)
    return;

  const std::size_t tok = b * ne + i;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bn_stride = B_c * ne;
  const std::size_t bd_stride = B_c * D;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 2;
  const int c1 = c0 + 1;
  const int h_me = c0 >> 6;  // 0..3
  const int d_me = c0 & 63;  // 0,2,...,62
  constexpr T kInvC = T(1) / T(256);
  constexpr T kEps = static_cast<T>(1e-5);

  __shared__ T s_red[6][4];
  __shared__ T s_sc_e[132];  // [s0(4), s1(4), g0(12), g1(12), al0(3), q1(96)]

  // Cache this token's `M1W[h][mm]` into SMEM once (each thread owns column pair `tid` exclusively!).
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const Vec2* m1w_h =
        reinterpret_cast<const Vec2*>(M1W + ((static_cast<std::size_t>(h) * bn_stride + tok) * 8) * 256) + tid;
#pragma unroll
    for (int mm = 0; mm < 8; ++mm) {
      s_m1w[(h * 8 + mm) * 128 + tid] = m1w_h[mm * 128];
    }
  }

  Vec2* dst_v = reinterpret_cast<Vec2*>(a_tm_out + tok * n_pl * 256);
  std::size_t dst_pl_stride = 128;
  if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 256) : 0;
    dst_v = reinterpret_cast<Vec2*>(a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * 256);
    dst_pl_stride = ns_ch * 128;
  }

  const T sv0 = af_ldg(s0_val + tok);
  const T sc0_0 = (norm0_scale != nullptr) ? af_ldg(norm0_scale + c0) : T(1);
  const T sc0_1 = (norm0_scale != nullptr) ? af_ldg(norm0_scale + c1) : T(1);
  const T sc1_0 = (UseNorm && norm1_scale != nullptr) ? af_ldg(norm1_scale + c0) : T(1);
  const T sc1_1 = (UseNorm && norm1_scale != nullptr) ? af_ldg(norm1_scale + c1) : T(1);
  const T b0 = (bias_opt != nullptr) ? af_ldg(bias_opt + c0) : T(0);
  const T b1 = (bias_opt != nullptr) ? af_ldg(bias_opt + c1) : T(0);

  // Hoist i-constant vectors into registers ONCE across all D planes!
  Vec2 o0w_r[4], o1w_r[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const std::size_t hi = (static_cast<std::size_t>(h) * bn_stride + tok) * 128 + tid;
    o0w_r[h] = *reinterpret_cast<const Vec2*>(O0W + hi * 2);
    o1w_r[h] = *reinterpret_cast<const Vec2*>(O1W + hi * 2);
  }
  const T o0_0 = af_ldg(o0 + tok * 256 + c0), o0_1 = af_ldg(o0 + tok * 256 + c1);
  const T o1_0 = af_ldg(o1 + tok * 256 + c0), o1_1 = af_ldg(o1 + tok * 256 + c1);
  Vec2 m1_me[8];
  {
    const T* m1_base = M1_hm + (static_cast<std::size_t>(h_me) * bn_stride + tok) * (8 * 64) + d_me;
#pragma unroll
    for (int mm = 0; mm < 8; ++mm) {
      m1_me[mm] = *reinterpret_cast<const Vec2*>(m1_base + mm * 64);
    }
  }

  // 1. Value plane `pl = 0`
  const T av0 = af_ldg(y0_val + tok * 256 + c0) + o1_0;
  const T av1 = af_ldg(y0_val + tok * 256 + c1) + o1_1;
  if (saved_attended) {
    saved_attended[tok * 256 + c0] = av0;
    saved_attended[tok * 256 + c1] = av1;
  }
  T hav0 = T(0), hav1 = T(0);
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    hav0 = af_fma(sv0, o0w_r[h].x, hav0) + o1w_r[h].x;
    hav1 = af_fma(sv0, o0w_r[h].y, hav1) + o1w_r[h].y;
  }
  const std::size_t hg_off = i * 256 + c0;
  const T zv0 = hav0 + af_ldg(hg_5p.val_ptr(b) + hg_off) + b0;
  const T zv1 = hav1 + af_ldg(hg_5p.val_ptr(b) + hg_off + 1) + b1;
  const T tv0 = af_tanh(zv0);
  const T tv1 = af_tanh(zv1);
  if (saved_tanh) {
    saved_tanh[tok * 256 + c0] = tv0;
    saved_tanh[tok * 256 + c1] = tv1;
  }
  const T dt0 = T(1) - tv0 * tv0, dt1 = T(1) - tv1 * tv1;
  const T d2t0 = T(-2) * tv0 * dt0, d2t1 = T(-2) * tv1 * dt1;

  T yu0 = av0 + tv0, yu1 = av1 + tv1;
  if (saved_pre) {
    saved_pre[tok * 256 + c0] = yu0;
    saved_pre[tok * 256 + c1] = yu1;
  }
  T s = T(1), s2 = T(1);
  if constexpr (UseNorm) {
    const T w_ms = warp_sum_af<T>(af_fma(yu0, yu0, yu1 * yu1));
    if (lane == 0)
      s_red[0][wid] = w_ms;
    __syncthreads();
    s = af_rsqrt(((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) * kInvC + kEps);
    s2 = s * s;
    yu0 *= s;
    yu1 *= s;
    Vec2 out_x;
    out_x.x = sc1_0 * yu0;
    out_x.y = sc1_1 * yu1;
    dst_v[tid] = out_x;
    if (saved_post) {
      saved_post[tok * 256 + c0] = out_x.x;
      saved_post[tok * 256 + c1] = out_x.y;
    }
  } else {
    Vec2 out_x;
    out_x.x = yu0;
    out_x.y = yu1;
    dst_v[tid] = out_x;
    if (saved_post) {
      saved_post[tok * 256 + c0] = out_x.x;
      saved_post[tok * 256 + c1] = out_x.y;
    }
  }
  const T sc1_s0 = sc1_0 * s, sc1_s1 = sc1_1 * s;
  const T sc0_sv0 = sc0_0 * sv0, sc0_sv1 = sc0_1 * sv0;

  const T* v0_me_b = v0_hm + (static_cast<std::size_t>(h_me) * bn_stride + b * ne) * 64 + d_me;
  const T* dv0_me_b = dv0_hm + (static_cast<std::size_t>(h_me) * bd_stride + b * D) * 64 + d_me;
  const T* v1_me_b = v1_hm + (static_cast<std::size_t>(h_me) * bn_stride + b * ne) * 64 + d_me;
  const T* dv1_me_b = dv1_hm + (static_cast<std::size_t>(h_me) * bd_stride + b * D) * 64 + d_me;
  const T* q1_tok = q1_tm + tok * n_pl * 32;

  T g_norm2_0 = T(0), g_norm2_1 = T(0);
  T ly0 = T(0), ly1 = T(0);
  T sum_quad = T(0);

  // 2. Stream all `ne` electrons (3 coords `c = 0,1,2` fused per iteration!):
  for (std::size_t e = 0; e < ne; ++e) {
    const std::size_t ec0 = 3 * e;
    if (tid < 4)
      s_sc_e[tid] = af_ldg(s0 + (tok * ne + e) * 4 + tid);
    else if (tid < 8)
      s_sc_e[tid] = af_ldg(s1 + (tok * ne + e) * 4 + (tid - 4));
    else if (tid < 20)
      s_sc_e[tid] = af_ldg(gamma0 + (tok * D + ec0) * 4 + (tid - 8));
    else if (tid < 32)
      s_sc_e[tid] = af_ldg(gamma1 + (tok * D + ec0) * 4 + (tid - 20));
    else if (tid < 35)
      s_sc_e[tid] = (alpha0 != nullptr) ? af_ldg(alpha0 + tok * D + ec0 + (tid - 32)) : T(0);
    else
      s_sc_e[tid] = af_ldg(q1_tok + (1 + ec0) * 32 + (tid - 35));
    if (tid < 3) {
      s_sc_e[128 + tid] = af_ldg(q1_tok + (1 + ec0) * 32 + (93 + tid));
    }
    __syncthreads();

    const T s0_me = s_sc_e[h_me];
    const T s1_me = s_sc_e[4 + h_me];
    const Vec2 v0v = *reinterpret_cast<const Vec2*>(v0_me_b + e * 64);
    const Vec2 v1v = *reinterpret_cast<const Vec2*>(v1_me_b + e * 64);

    T a1_0[3], a1_1[3], ha0[3], ha1[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T g0_me = s_sc_e[8 + c * 4 + h_me];
      const T g1_me = s_sc_e[20 + c * 4 + h_me];
      const T al0 = s_sc_e[32 + c];
      const Vec2 dv0v = *reinterpret_cast<const Vec2*>(dv0_me_b + (ec0 + c) * 64);
      const Vec2 dv1v = *reinterpret_cast<const Vec2*>(dv1_me_b + (ec0 + c) * 64);
      const T co0_me = g0_me + sv0 * al0;
      T r0 = sc0_sv0 * (af_fma(s0_me, dv0v.x, af_fma(g0_me, v0v.x, -co0_me * o0_0))) +
             af_fma(s1_me, dv1v.x, g1_me * (v1v.x - o1_0));
      T r1 = sc0_sv1 * (af_fma(s0_me, dv0v.y, af_fma(g0_me, v0v.y, -co0_me * o0_1))) +
             af_fma(s1_me, dv1v.y, g1_me * (v1v.y - o1_1));
      const T* q1_me = s_sc_e + 35 + c * 32 + h_me * 8;
#pragma unroll
      for (int mm = 0; mm < 8; ++mm) {
        const T qm = q1_me[mm];
        r0 = af_fma(qm, m1_me[mm].x, r0);
        r1 = af_fma(qm, m1_me[mm].y, r1);
      }
      if (e == i) {
        r0 += sc0_sv0 * af_ldg(d0 + (tok * 3 + c) * 256 + c0) + af_ldg(d1 + (tok * 3 + c) * 256 + c0);
        r1 += sc0_sv1 * af_ldg(d0 + (tok * 3 + c) * 256 + c1) + af_ldg(d1 + (tok * 3 + c) * 256 + c1);
      }
      a1_0[c] = r0;
      a1_1[c] = r1;
      ha0[c] = T(0);
      ha1[c] = T(0);
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const T s0h = s_sc_e[h];
      const T s1h = s_sc_e[4 + h];
      const T c_dv0 = sv0 * s0h;
      const std::size_t h_e = (static_cast<std::size_t>(h) * bn_stride + b * ne + e) * 128 + tid;
      const Vec2 v0w = *reinterpret_cast<const Vec2*>(V0W + h_e * 2);
      const Vec2 v1w = *reinterpret_cast<const Vec2*>(V1W + h_e * 2);
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T g0h = s_sc_e[8 + c * 4 + h];
        const T g1h = s_sc_e[20 + c * 4 + h];
        const T al0 = s_sc_e[32 + c];
        const T co0h = sv0 * (g0h + sv0 * al0);
        const T c_v0 = sv0 * g0h;
        const std::size_t h_ec = (static_cast<std::size_t>(h) * bd_stride + b * D + ec0 + c) * 128 + tid;
        const Vec2 dv0w = *reinterpret_cast<const Vec2*>(DV0W + h_ec * 2);
        const Vec2 dv1w = *reinterpret_cast<const Vec2*>(DV1W + h_ec * 2);
        T x0 = af_fma(-co0h, o0w_r[h].x, af_fma(-g1h, o1w_r[h].x, ha0[c]));
        T x1 = af_fma(-co0h, o0w_r[h].y, af_fma(-g1h, o1w_r[h].y, ha1[c]));
        x0 = af_fma(c_v0, v0w.x, af_fma(c_dv0, dv0w.x, af_fma(g1h, v1w.x, af_fma(s1h, dv1w.x, x0))));
        x1 = af_fma(c_v0, v0w.y, af_fma(c_dv0, dv0w.y, af_fma(g1h, v1w.y, af_fma(s1h, dv1w.y, x1))));
        if (e == i) {
          const Vec2 d0w = *reinterpret_cast<const Vec2*>(D0W + h_ec * 2);
          const Vec2 d1w = *reinterpret_cast<const Vec2*>(D1W + h_ec * 2);
          x0 = af_fma(sv0, d0w.x, x0) + d1w.x;
          x1 = af_fma(sv0, d0w.y, x1) + d1w.y;
        }
        ha0[c] = x0;
        ha1[c] = x1;
      }
      // 3x reuse of SMEM `s_m1w` across `c = 0, 1, 2`!
      const T* q_h0 = s_sc_e + 35 + h * 8;
      const T* q_h1 = q_h0 + 32;
      const T* q_h2 = q_h0 + 64;
#pragma unroll
      for (int mm = 0; mm < 8; ++mm) {
        const Vec2 mw = s_m1w[(h * 8 + mm) * 128 + tid];
        const T q0 = q_h0[mm], q1 = q_h1[mm], q2 = q_h2[mm];
        ha0[0] = af_fma(q0, mw.x, ha0[0]);
        ha1[0] = af_fma(q0, mw.y, ha1[0]);
        ha0[1] = af_fma(q1, mw.x, ha0[1]);
        ha1[1] = af_fma(q1, mw.y, ha1[1]);
        ha0[2] = af_fma(q2, mw.x, ha0[2]);
        ha1[2] = af_fma(q2, mw.y, ha1[2]);
      }
    }

    T gx[3], gy[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      if (e == i) {
        ha0[c] += af_ldg(hg_5p.grad_ptr(b, c) + hg_off);
        ha1[c] += af_ldg(hg_5p.grad_ptr(b, c) + hg_off + 1);
      }
      g_norm2_0 = af_fma(ha0[c], ha0[c], g_norm2_0);
      g_norm2_1 = af_fma(ha1[c], ha1[c], g_norm2_1);
      gx[c] = af_fma(dt0, ha0[c], a1_0[c]);
      gy[c] = af_fma(dt1, ha1[c], a1_1[c]);
    }

    if constexpr (UseNorm) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T al_loc = warp_sum_af<T>(af_fma(yu0, gx[c], yu1 * gy[c]));
        const T q_loc = warp_sum_af<T>(af_fma(gx[c], gx[c], gy[c] * gy[c]));
        if (lane == 0) {
          s_red[2 * c][wid] = al_loc;
          s_red[2 * c + 1][wid] = q_loc;
        }
      }
      __syncthreads();
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T alpha = ((s_red[2 * c][0] + s_red[2 * c][1]) + (s_red[2 * c][2] + s_red[2 * c][3])) * kInvC;
        const T g2 =
            ((s_red[2 * c + 1][0] + s_red[2 * c + 1][1]) + (s_red[2 * c + 1][2] + s_red[2 * c + 1][3])) * kInvC;
        sum_quad += T(3) * alpha * alpha - g2;
        const T n2a = T(-2) * s2 * alpha;
        Vec2 w0;
        w0.x = sc1_s0 * (gx[c] - yu0 * alpha);
        w0.y = sc1_s1 * (gy[c] - yu1 * alpha);
        dst_v[(1 + ec0 + c) * dst_pl_stride + tid] = w0;
        ly0 = af_fma(n2a, gx[c], ly0);
        ly1 = af_fma(n2a, gy[c], ly1);
      }
      __syncthreads();
    } else {
      __syncthreads();
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        Vec2 w0;
        w0.x = gx[c];
        w0.y = gy[c];
        dst_v[(1 + ec0 + c) * dst_pl_stride + tid] = w0;
      }
    }
  }

  // 3. Laplacian plane `pl = D + 1`
  const T aol0 = af_ldg(a1_lap + tok * 256 + c0), aol1 = af_ldg(a1_lap + tok * 256 + c1);
  const T zl0 = af_ldg(ha1_lap + tok * 256 + c0) + af_ldg(hg_5p.lap_ptr(b) + hg_off);
  const T zl1 = af_ldg(ha1_lap + tok * 256 + c1) + af_ldg(hg_5p.lap_ptr(b) + hg_off + 1);
  const T al0 = aol0 + af_fma(dt0, zl0, d2t0 * g_norm2_0);
  const T al1 = aol1 + af_fma(dt1, zl1, d2t1 * g_norm2_1);
  if constexpr (UseNorm) {
    const T b_w = warp_sum_af<T>(af_fma(yu0, al0, yu1 * al1));
    if (lane == 0)
      s_red[0][wid] = b_w;
    __syncthreads();
    const T beta = ((s_red[0][0] + s_red[0][1]) + (s_red[0][2] + s_red[0][3])) * kInvC;
    Vec2 out_l;
    out_l.x = sc1_0 * af_fma(s2 * sum_quad, yu0, ly0 + s * (al0 - yu0 * beta));
    out_l.y = sc1_1 * af_fma(s2 * sum_quad, yu1, ly1 + s * (al1 - yu1 * beta));
    dst_v[(D + 1) * dst_pl_stride + tid] = out_l;
  } else {
    Vec2 out_l;
    out_l.x = al0;
    out_l.y = al1;
    dst_v[(D + 1) * dst_pl_stride + tid] = out_l;
  }
}

}  // namespace detail_attn

template <typename T>
inline std::size_t compact_c256_attn_smem_bytes(std::size_t ne) {
  const std::size_t l0_ws = 2 * ne + 6 * detail_attn::kMaxFastQk;
  const std::size_t dn_ws = 2 * ne + 5 * detail_attn::kMaxFastQk + 64;
  const std::size_t ws = std::max(l0_ws, dn_ws);
  const std::size_t tile_elems =
      2 * detail_attn::kCoopJTile * detail_attn::kMaxFastQk + 2 * detail_attn::kCoopJTile * 64;
  return (detail_attn::kAttnWarpsPerCta * ws + tile_elems) * sizeof(T);
}

template <typename T, int Qk>
inline std::size_t compact_l0_smem_bytes(std::size_t ne) {
  constexpr int stride = Qk == 64 ? 65 : 8;
  return (detail_attn::kAttnWarpsPerCta * (2 * ne + 6 * stride) + 2 * detail_attn::kCoopJTile * (stride + 64)) *
         sizeof(T);
}

template <typename T, int Qk = 8>
inline void launch_sparse_qk_compact_l0_c256(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t ne,
                                             ConstDeviceJetView<T> q_5p,
                                             ConstDeviceJetView<T> k_5p,
                                             ConstDeviceJetView<T> v_5p,
                                             const T* b_hm_all,
                                             std::size_t h_tot,
                                             std::size_t bias_col0,
                                             const T* norm0_scale_opt,
                                             CompactL0State<T>& st,
                                             T* saved_probs,
                                             T* saved_att,
                                             T* saved_post) {
  const std::size_t D = 3 * ne;
  st.s0 = ctx.arena().alloc<T>(B_c * ne * ne * 4);
  st.gamma0 = ctx.arena().alloc<T>(B_c * ne * D * 4);
  st.o0 = ctx.arena().alloc<T>(B_c * ne * 256);
  st.lo0 = ctx.arena().alloc<T>(B_c * ne * 256);
  st.d0 = ctx.arena().alloc<T>(B_c * ne * 3 * 256);
  st.s0_val = ctx.arena().alloc<T>(B_c * ne);
  st.alpha0 = (norm0_scale_opt != nullptr) ? ctx.arena().alloc<T>(B_c * ne * D) : nullptr;
  st.y0_val = ctx.arena().alloc<T>(B_c * ne * 256);
  st.y0_lap = ctx.arena().alloc<T>(B_c * ne * 256);
  st.o0_hm = ctx.arena().alloc<T>(4 * B_c * ne * 64);
  st.v0_hm = ctx.arena().alloc<T>(4 * B_c * ne * 64);
  st.dv0_hm = ctx.arena().alloc<T>(4 * B_c * D * 64);
  st.d0_hm = ctx.arena().alloc<T>(4 * B_c * D * 64);

  const std::size_t ws = 2 * ne + 6 * (Qk == 64 ? 65 : 8);
  const std::size_t smem_bytes = compact_l0_smem_bytes<T, Qk>(ne);
  if (!configure_kernel_smem(ctx, detail_attn::sparse_qk_compact_l0_c256_kernel<T, Qk>, smem_bytes)) {
    throw std::runtime_error("sparse_qk_compact_l0_c256_kernel exceeds max shared memory");
  }

  const unsigned int i_blks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / 4);
  const bool use_norm = (norm0_scale_opt != nullptr);
  for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
    const std::size_t b_sub = std::min(max_b_sub, B_c - b0);
    const dim3 grid(i_blks, static_cast<unsigned int>(b_sub * 4), 1);
    detail_attn::sparse_qk_compact_l0_c256_kernel<T, Qk><<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
        b0, b_sub, ne, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, st.s0, st.gamma0, st.o0, st.lo0, st.d0, ws,
        saved_probs, use_norm ? saved_att : saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceArenaScope tmp_scope(ctx.arena());
  T* beta0_base = ctx.arena().alloc<T>(B_c * ne);
  T* oo = use_norm ? ctx.arena().alloc<T>(4 * B_c * ne) : nullptr;
  T* vv = use_norm ? ctx.arena().alloc<T>(4 * B_c * ne) : nullptr;
  T* vdv = use_norm ? ctx.arena().alloc<T>(4 * B_c * D) : nullptr;
  T* dvdv = use_norm ? ctx.arena().alloc<T>(4 * B_c * D) : nullptr;
  T* diag_dots = use_norm ? ctx.arena().alloc<T>(B_c * ne * 3 * 4 * 4) : nullptr;

  if (use_norm) {
    detail_attn::l0_compact_norms_and_pack_kernel<T, true>
        <<<static_cast<unsigned int>(B_c * ne), 128, 0, ctx.stream()>>>(
            B_c, ne, v_5p, st.o0, st.lo0, st.d0, norm0_scale_opt, st.s0_val, beta0_base, st.y0_val, nullptr, saved_post,
            st.o0_hm, st.v0_hm, st.dv0_hm, st.d0_hm, oo, vv, vdv, dvdv, diag_dots);
    FERMINET_CUDA_LAUNCH_CHECK();

    T* ov = ctx.arena().alloc<T>(4 * B_c * ne * ne);
    T* odv = ctx.arena().alloc<T>(4 * B_c * ne * D);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, 64, T(1), st.o0_hm,
                                  64, static_cast<long long>(ne * 64), st.v0_hm, 64, static_cast<long long>(ne * 64),
                                  T(0), ov, ne, static_cast<long long>(ne * ne), 4 * B_c);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, D, 64, T(1), st.o0_hm,
                                  64, static_cast<long long>(ne * 64), st.dv0_hm, 64, static_cast<long long>(D * 64),
                                  T(0), odv, D, static_cast<long long>(ne * D), 4 * B_c);

    detail_attn::l0_compact_alpha_and_lap_kernel<T><<<static_cast<unsigned int>(B_c * ne), 128, 0, ctx.stream()>>>(
        B_c, ne, st.s0, st.gamma0, st.o0, st.lo0, st.d0, st.v0_hm, st.dv0_hm, norm0_scale_opt, st.s0_val, beta0_base,
        oo, vv, vdv, dvdv, diag_dots, ov, odv, st.alpha0, st.y0_lap);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    detail_attn::l0_compact_norms_and_pack_kernel<T, false>
        <<<static_cast<unsigned int>(B_c * ne), 128, 0, ctx.stream()>>>(
            B_c, ne, v_5p, st.o0, st.lo0, st.d0, nullptr, st.s0_val, beta0_base, st.y0_val, st.y0_lap, nullptr,
            st.o0_hm, st.v0_hm, st.dv0_hm, st.d0_hm, nullptr, nullptr, nullptr, nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline void launch_assemble_q1_compact_c256(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            const CompactL0State<T>& l0,
                                            const T* norm0_scale_opt,
                                            const T* qwa_sc0,
                                            ConstDeviceJetView<T> q_5p,
                                            T* q_tm_out,
                                            T* saved_q) {
  DeviceArenaScope tmp_scope(ctx.arena());
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bn = B_c * ne;
  const std::size_t bd = B_c * D;

  T* w_q0_sc = ctx.arena().alloc<T>(256 * 32);
  detail_attn::scale_rows_matrix_kernel<T><<<static_cast<unsigned int>((256 * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
      256, 32, qwa_sc0, norm0_scale_opt, w_q0_sc);
  FERMINET_CUDA_LAUNCH_CHECK();

  T* V0Q = ctx.arena().alloc<T>(4 * bn * 32);
  T* DV0Q = ctx.arena().alloc<T>(4 * bd * 32);
  T* O0Q = ctx.arena().alloc<T>(4 * bn * 32);
  T* D0Q = ctx.arena().alloc<T>(4 * bd * 32);
  T* q1_val = ctx.arena().alloc<T>(bn * 32);
  T* q1_lap = ctx.arena().alloc<T>(bn * 32);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 32, 64, T(1), l0.v0_hm,
                                64, static_cast<long long>(bn * 64), w_q0_sc, 32, static_cast<long long>(64 * 32), T(0),
                                V0Q, 32, static_cast<long long>(bn * 32), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 32, 64, T(1), l0.dv0_hm,
                                64, static_cast<long long>(bd * 64), w_q0_sc, 32, static_cast<long long>(64 * 32), T(0),
                                DV0Q, 32, static_cast<long long>(bd * 32), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 32, 64, T(1), l0.o0_hm,
                                64, static_cast<long long>(bn * 64), w_q0_sc, 32, static_cast<long long>(64 * 32), T(0),
                                O0Q, 32, static_cast<long long>(bn * 32), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 32, 64, T(1), l0.d0_hm,
                                64, static_cast<long long>(bd * 64), w_q0_sc, 32, static_cast<long long>(64 * 32), T(0),
                                D0Q, 32, static_cast<long long>(bd * 32), 4);

  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 32, 256, T(1), l0.y0_val, 256, qwa_sc0,
                32, T(0), q1_val, 32);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 32, 256, T(1), l0.y0_lap, 256, qwa_sc0,
                32, T(0), q1_lap, 32);

  const std::size_t rows = bn * n_pl;
  detail_attn::assemble_q1_compact_c256_kernel<T><<<static_cast<unsigned int>((rows + 3) / 4), 128, 0, ctx.stream()>>>(
      B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, V0Q, DV0Q, O0Q, D0Q, q1_val, q1_lap, q_5p, q_tm_out, saved_q);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
inline void launch_assemble_a0_and_v0_compact_c256(CudaContext& ctx,
                                                   std::size_t B_c,
                                                   std::size_t ne,
                                                   const CompactL0State<T>& l0,
                                                   const T* norm0_scale_opt,
                                                   const T* vwa0,
                                                   T* a_tm_out,
                                                   T* v_a_tm_out) {
  DeviceArenaScope tmp_scope(ctx.arena());
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bn = B_c * ne;
  const std::size_t bd = B_c * D;

  T* w_v0_sc = ctx.arena().alloc<T>(256 * 256);
  detail_attn::scale_rows_matrix_kernel<T>
      <<<static_cast<unsigned int>((256 * 256 + 255) / 256), 256, 0, ctx.stream()>>>(256, 256, vwa0, norm0_scale_opt,
                                                                                     w_v0_sc);
  FERMINET_CUDA_LAUNCH_CHECK();

  T* V0V = ctx.arena().alloc<T>(4 * bn * 256);
  T* DV0V = ctx.arena().alloc<T>(4 * bd * 256);
  T* O0V = ctx.arena().alloc<T>(4 * bn * 256);
  T* D0V = ctx.arena().alloc<T>(4 * bd * 256);
  T* v0_val = ctx.arena().alloc<T>(bn * 256);
  T* v0_lap = ctx.arena().alloc<T>(bn * 256);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 64, T(1), l0.v0_hm,
                                64, static_cast<long long>(bn * 64), w_v0_sc, 256, static_cast<long long>(64 * 256),
                                T(0), V0V, 256, static_cast<long long>(bn * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 256, 64, T(1), l0.dv0_hm,
                                64, static_cast<long long>(bd * 64), w_v0_sc, 256, static_cast<long long>(64 * 256),
                                T(0), DV0V, 256, static_cast<long long>(bd * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 64, T(1), l0.o0_hm,
                                64, static_cast<long long>(bn * 64), w_v0_sc, 256, static_cast<long long>(64 * 256),
                                T(0), O0V, 256, static_cast<long long>(bn * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 256, 64, T(1), l0.d0_hm,
                                64, static_cast<long long>(bd * 64), w_v0_sc, 256, static_cast<long long>(64 * 256),
                                T(0), D0V, 256, static_cast<long long>(bd * 256), 4);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 256, T(1), l0.y0_val, 256, vwa0,
                256, T(0), v0_val, 256);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 256, T(1), l0.y0_lap, 256, vwa0,
                256, T(0), v0_lap, 256);

  detail_attn::assemble_a0_and_v0_compact_c256_kernel<T><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
      B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, norm0_scale_opt, l0.v0_hm, l0.dv0_hm, l0.o0_hm, l0.d0_hm,
      l0.y0_val, l0.y0_lap, V0V, DV0V, O0V, D0V, v0_val, v0_lap, a_tm_out, v_a_tm_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// The value/Laplacian GEMMs are small relative to the derivative projection.
// Keep their reduction order stable when the derivative chunk is widened.
template <typename T>
inline void project_jet_planes(CudaContext& ctx,
                               std::size_t walkers,
                               std::size_t rows_per_walker,
                               const T* x,
                               const T* w,
                               T* y,
                               std::size_t k = 256,
                               std::size_t n = 256) {
  const bool tiled =
      std::is_same_v<T, float> && (ctx.props().major > 8 || (ctx.props().major == 8 && ctx.props().minor >= 6));
  const auto tile = tiled ? std::size_t(16) : walkers;
  for (std::size_t first = 0; first < walkers; first += tile) {
    const auto rows = std::min(walkers - first, tile) * rows_per_walker;
    const auto offset = first * rows_per_walker;
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows, n, k, T(1), x + offset * k, k, w, n,
                  T(0), y + offset * n, n);
  }
}

template <typename T>
inline void launch_sparse_qk_compact_l0_wo_c256(CudaContext& ctx,
                                                std::size_t B_c,
                                                std::size_t ne,
                                                ConstDeviceJetView<T> q_5p,
                                                ConstDeviceJetView<T> k_5p,
                                                ConstDeviceJetView<T> v_5p,
                                                const T* b_hm_all,
                                                std::size_t h_tot,
                                                std::size_t bias_col0,
                                                const T* w_o0,
                                                const T* norm0_scale_opt,
                                                CompactL0State<T>& st,
                                                T* a_tm_out,
                                                T* saved_probs,
                                                T* saved_attn_out,
                                                T* saved_att,
                                                T* saved_post) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bn = B_c * ne;
  const std::size_t bd = B_c * D;
  const bool use_norm = (norm0_scale_opt != nullptr);

  st.s0 = ctx.arena().alloc<T>(B_c * ne * ne * 4);
  st.gamma0 = ctx.arena().alloc<T>(B_c * ne * D * 4);
  st.o0 = ctx.arena().alloc<T>(bn * 256);
  st.lo0 = ctx.arena().alloc<T>(bn * 256);
  st.d0 = ctx.arena().alloc<T>(bn * 3 * 256);
  st.s0_val = ctx.arena().alloc<T>(bn);
  st.alpha0 = use_norm ? ctx.arena().alloc<T>(bn * D) : nullptr;
  st.y0_val = ctx.arena().alloc<T>(bn * 256);
  st.y0_lap = ctx.arena().alloc<T>(bn * 256);
  st.o0_hm = ctx.arena().alloc<T>(4 * bn * 64);
  st.v0_hm = ctx.arena().alloc<T>(4 * bn * 64);
  st.dv0_hm = ctx.arena().alloc<T>(4 * bd * 64);
  st.d0_hm = ctx.arena().alloc<T>(4 * bd * 64);

  const std::size_t ws = 2 * ne + 6 * detail_attn::kMaxFastQk;
  const std::size_t tile_elems =
      2 * detail_attn::kCoopJTile * detail_attn::kMaxFastQk + 2 * detail_attn::kCoopJTile * 64;
  const std::size_t smem_bytes = (detail_attn::kAttnWarpsPerCta * ws + tile_elems) * sizeof(T);
  if (!configure_kernel_smem(ctx, detail_attn::sparse_qk_compact_l0_c256_kernel<T>, smem_bytes)) {
    throw std::runtime_error("sparse_qk_compact_l0_c256_kernel exceeds max shared memory");
  }
  const unsigned int i_blks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / 4);
  for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
    const std::size_t b_sub = std::min(max_b_sub, B_c - b0);
    const dim3 grid(i_blks, static_cast<unsigned int>(b_sub * 4), 1);
    detail_attn::sparse_qk_compact_l0_c256_kernel<T><<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
        b0, b_sub, ne, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, st.s0, st.gamma0, st.o0, st.lo0, st.d0, ws,
        saved_probs, saved_attn_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceArenaScope tmp_scope(ctx.arena());
  T* beta0_base = ctx.arena().alloc<T>(bn);
  detail_attn::l0_compact_norms_and_pack_kernel<T, false><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
      B_c, ne, v_5p, st.o0, st.lo0, st.d0, nullptr, st.s0_val, beta0_base, st.y0_val, st.y0_lap, nullptr, st.o0_hm,
      st.v0_hm, st.dv0_hm, st.d0_hm, nullptr, nullptr, nullptr, nullptr, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();

  T* V0W = ctx.arena().alloc<T>(4 * bn * 256);
  T* DV0W = ctx.arena().alloc<T>(4 * bd * 256);
  T* O0W = ctx.arena().alloc<T>(4 * bn * 256);
  T* D0W = ctx.arena().alloc<T>(4 * bd * 256);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 64, T(1), st.v0_hm,
                                64, static_cast<long long>(bn * 64), w_o0, 256, static_cast<long long>(64 * 256), T(0),
                                V0W, 256, static_cast<long long>(bn * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 256, 64, T(1), st.dv0_hm,
                                64, static_cast<long long>(bd * 64), w_o0, 256, static_cast<long long>(64 * 256), T(0),
                                DV0W, 256, static_cast<long long>(bd * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 64, T(1), st.o0_hm,
                                64, static_cast<long long>(bn * 64), w_o0, 256, static_cast<long long>(64 * 256), T(0),
                                O0W, 256, static_cast<long long>(bn * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 256, 64, T(1), st.d0_hm,
                                64, static_cast<long long>(bd * 64), w_o0, 256, static_cast<long long>(64 * 256), T(0),
                                D0W, 256, static_cast<long long>(bd * 256), 4);
  project_jet_planes(ctx, B_c, ne, st.o0, w_o0, st.y0_val);
  project_jet_planes(ctx, B_c, ne, st.lo0, w_o0, st.y0_lap);

  detail_attn::assemble_l0_proj_compact_c256_kernel<T><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
      B_c, ne, st.s0, st.gamma0, nullptr, nullptr, V0W, DV0W, O0W, D0W, st.y0_val, st.y0_lap, a_tm_out,
      use_norm ? nullptr : saved_post);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (use_norm) {
    launch_rmsnorm_jet_tm<T>(ctx, B_c, ne, D, 256, norm0_scale_opt, a_tm_out, saved_att, saved_post, st.s0_val,
                             st.alpha0, st.y0_val, st.y0_lap);
  }
}

// Projected local derivatives have only three axes per electron. The global
// Jacobian is represented by per-head bases and scalar attention coefficients.
template <typename T>
struct ProjectedV {
  const T *s, *gamma, *norm, *alpha;
  const T *value, *lap, *v, *dv, *o, *diagonal;
};

template <typename T>
inline void launch_assemble_v0_from_l0_wo_compact_c256(CudaContext& ctx,
                                                       std::size_t B_c,
                                                       std::size_t ne,
                                                       const CompactL0State<T>& l0,
                                                       const T* w_o0,
                                                       const T* norm0_scale_opt,
                                                       const T* vwa0,
                                                       T* v_a_tm_out,
                                                       ProjectedV<T>* factors) {
  const std::size_t D = 3 * ne;
  const std::size_t bn = B_c * ne;
  const std::size_t bd = B_c * D;
  // Keep this allocation alive after the helper returns; the fused consumer
  // reads it after the helper's temporary scope is released.
  T* factor_storage = factors ? ctx.arena().alloc<T>(10 * bn * 256 + 8 * bd * 256) : nullptr;
  DeviceArenaScope tmp_scope(ctx.arena());

  T* w_v0_sc = ctx.arena().alloc<T>(256 * 256);
  detail_attn::scale_rows_matrix_kernel<T>
      <<<static_cast<unsigned int>((256 * 256 + 255) / 256), 256, 0, ctx.stream()>>>(256, 256, vwa0, norm0_scale_opt,
                                                                                     w_v0_sc);
  FERMINET_CUDA_LAUNCH_CHECK();
  T* M0 = ctx.arena().alloc<T>(256 * 256);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 256, 256, 256, T(1), w_o0, 256, w_v0_sc, 256,
                T(0), M0, 256);

  // Keep structured factors disjoint from a_tm: the fused consumer writes
  // coordinate planes into a_tm while reading these head-major arrays.
  T* V0M = factors ? factor_storage : ctx.arena().alloc<T>(34 * bn * 256);
  T* DV0M = V0M + 4 * bn * 256;
  T* O0M = DV0M + 4 * bd * 256;
  T* D0M = O0M + 4 * bn * 256;
  T* v0_val = D0M + 4 * bd * 256;
  T* v0_lap = v0_val + bn * 256;

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 64, T(1), l0.v0_hm,
                                64, static_cast<long long>(bn * 64), M0, 256, static_cast<long long>(64 * 256), T(0),
                                V0M, 256, static_cast<long long>(bn * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 256, 64, T(1), l0.dv0_hm,
                                64, static_cast<long long>(bd * 64), M0, 256, static_cast<long long>(64 * 256), T(0),
                                DV0M, 256, static_cast<long long>(bd * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 64, T(1), l0.o0_hm,
                                64, static_cast<long long>(bn * 64), M0, 256, static_cast<long long>(64 * 256), T(0),
                                O0M, 256, static_cast<long long>(bn * 256), 4);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bd, 256, 64, T(1), l0.d0_hm,
                                64, static_cast<long long>(bd * 64), M0, 256, static_cast<long long>(64 * 256), T(0),
                                D0M, 256, static_cast<long long>(bd * 256), 4);
  project_jet_planes(ctx, B_c, ne, l0.y0_val, vwa0, v0_val);
  project_jet_planes(ctx, B_c, ne, l0.y0_lap, vwa0, v0_lap);

  if (factors) {
    *factors = {l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, v0_val, v0_lap, V0M, DV0M, O0M, D0M};
    return;
  }

  detail_attn::assemble_l0_proj_compact_c256_kernel<T><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
      B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, V0M, DV0M, O0M, D0M, v0_val, v0_lap, v_a_tm_out, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
inline void launch_factored_dense_q_compact_c256(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t ne,
                                                 const T* q_tm,
                                                 ConstDeviceJetView<T> k_5p,
                                                 ConstDeviceJetView<T> v_5p,
                                                 const T* b_hm_all,
                                                 std::size_t h_tot,
                                                 std::size_t bias_col0,
                                                 CompactDenseState<T>& st,
                                                 T* saved_probs) {
  const std::size_t D = 3 * ne;
  st.s_d = ctx.arena().alloc<T>(B_c * ne * ne * 4);
  st.gamma_d = ctx.arena().alloc<T>(B_c * ne * D * 4);
  // A projected layer multiplies the value and trace together, never all D+2 planes.
  st.o_d = ctx.arena().alloc<T>(2 * B_c * ne * 256);
  st.lo_d = st.o_d + B_c * ne * 256;
  st.d_d = ctx.arena().alloc<T>(B_c * ne * 3 * 256);
  st.M_hm = ctx.arena().alloc<T>(4 * B_c * ne * 8 * 64);

  const std::size_t ws = 2 * ne + 5 * detail_attn::kMaxFastQk + 64;
  const std::size_t tile_elems =
      2 * detail_attn::kCoopJTile * detail_attn::kMaxFastQk + 2 * detail_attn::kCoopJTile * 64;
  const std::size_t smem_bytes = (detail_attn::kAttnWarpsPerCta * ws + tile_elems) * sizeof(T);
  if (!configure_kernel_smem(ctx, detail_attn::factored_dense_q_compact_c256_kernel<T>, smem_bytes)) {
    throw std::runtime_error("factored_dense_q_compact_c256_kernel exceeds max shared memory");
  }

  const unsigned int i_blks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / 4);
  for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
    const std::size_t b_sub = std::min(max_b_sub, B_c - b0);
    const dim3 grid(i_blks, static_cast<unsigned int>(b_sub * 4), 1);
    detail_attn::factored_dense_q_compact_c256_kernel<T><<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
        b0, b_sub, B_c, ne, q_tm, k_5p, v_5p, b_hm_all, h_tot, bias_col0, st.s_d, st.gamma_d, st.o_d, st.lo_d, st.d_d,
        st.M_hm, ws, saved_probs);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline bool launch_fused_d0_factored_waa_tanh_rmsnorm_c256(CudaContext& ctx,
                                                           std::size_t B_c,
                                                           std::size_t ne,
                                                           const CompactL0State<T>& l0,
                                                           const CompactDenseState<T>& d0_st,
                                                           ConstDeviceJetView<T> v1_5p,
                                                           const T* q1_tm,
                                                           const T* norm0_scale_opt,
                                                           const T* w_aa0,
                                                           ConstDeviceJetView<T> hg_5p,
                                                           const T* bias_opt,
                                                           const T* norm1_scale_opt,
                                                           T* a_tm_out,
                                                           T* a_spin_ec_out,
                                                           std::size_t ns0,
                                                           T* saved_attended,
                                                           T* saved_tanh,
                                                           T* saved_pre,
                                                           T* saved_post) {
  DeviceArenaScope tmp_scope(ctx.arena());
  const std::size_t D = 3 * ne;
  const std::size_t bn = B_c * ne;
  const std::size_t bd = B_c * D;

  // Aligned `w_aa0` and `w_aa0_sc = diag(sc0) @ w_aa0`
  T* w_aa0_al = ctx.arena().alloc<T>(256 * 256);
  T* w_aa0_sc = ctx.arena().alloc<T>(256 * 256);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(w_aa0_al, w_aa0, 256 * 256 * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  detail_attn::scale_rows_matrix_kernel<T>
      <<<static_cast<unsigned int>((256 * 256 + 255) / 256), 256, 0, ctx.stream()>>>(256, 256, w_aa0_al,
                                                                                     norm0_scale_opt, w_aa0_sc);
  FERMINET_CUDA_LAUNCH_CHECK();

  T* o1_hm = ctx.arena().alloc<T>(4 * bn * 64);
  T* v1_hm = ctx.arena().alloc<T>(4 * bn * 64);
  T* dv1_hm = ctx.arena().alloc<T>(4 * bd * 64);
  T* d1_hm = ctx.arena().alloc<T>(4 * bd * 64);
  T* a1_lap = ctx.arena().alloc<T>(bn * 256);
  T* ha1_lap = ctx.arena().alloc<T>(bn * 256);
  detail_attn::pack_d1_basis_hm_kernel<T><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
      B_c, ne, v1_5p, d0_st.o_d, d0_st.d_d, l0.y0_lap, d0_st.lo_d, o1_hm, v1_hm, dv1_hm, d1_hm, a1_lap);
  FERMINET_CUDA_LAUNCH_CHECK();

  // Exact O(B_c * ne) basis pre-multiplies by `W_aa[0]`!
  T* V0W = ctx.arena().alloc<T>(4 * bn * 256);
  T* DV0W = ctx.arena().alloc<T>(4 * bd * 256);
  T* O0W = ctx.arena().alloc<T>(4 * bn * 256);
  T* D0W = ctx.arena().alloc<T>(4 * bd * 256);
  T* V1W = ctx.arena().alloc<T>(4 * bn * 256);
  T* DV1W = ctx.arena().alloc<T>(4 * bd * 256);
  T* O1W = ctx.arena().alloc<T>(4 * bn * 256);
  T* D1W = ctx.arena().alloc<T>(4 * bd * 256);
  T* M1W = ctx.arena().alloc<T>(4 * bn * 8 * 256);

  auto proj4 = [&](const T* src, std::size_t rows, const T* w_mat, T* dst) {
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows, 256, 64, T(1), src,
                                  64, static_cast<long long>(rows * 64), w_mat, 256, static_cast<long long>(64 * 256),
                                  T(0), dst, 256, static_cast<long long>(rows * 256), 4);
  };
  proj4(l0.v0_hm, bn, w_aa0_sc, V0W);
  proj4(l0.dv0_hm, bd, w_aa0_sc, DV0W);
  proj4(l0.o0_hm, bn, w_aa0_sc, O0W);
  proj4(l0.d0_hm, bd, w_aa0_sc, D0W);
  proj4(v1_hm, bn, w_aa0_al, V1W);
  proj4(dv1_hm, bd, w_aa0_al, DV1W);
  proj4(o1_hm, bn, w_aa0_al, O1W);
  proj4(d1_hm, bd, w_aa0_al, D1W);
  proj4(d0_st.M_hm, bn * 8, w_aa0_al, M1W);
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, bn, 256, 256, T(1), a1_lap, 256, w_aa0_al,
                256, T(0), ha1_lap, 256);

  const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
  const bool use_norm = (norm1_scale_opt != nullptr);
  const bool write_spin =
      (a_spin_ec_out != nullptr) && (reinterpret_cast<std::uintptr_t>(a_spin_ec_out) % (2 * sizeof(T)) == 0);
  const std::size_t m1w_smem = 32 * 256 * sizeof(T);
  if (write_spin) {
    if (use_norm) {
      auto kern = detail_attn::fused_d0_factored_waa_tanh_rmsnorm_c256_kernel<T, true, true>;
      if (!configure_kernel_smem(ctx, kern, m1w_smem))
        return false;
      kern<<<grid, 128, m1w_smem, ctx.stream()>>>(
          B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, norm0_scale_opt, l0.y0_val, l0.o0, l0.d0, l0.v0_hm,
          l0.dv0_hm, d0_st.s_d, d0_st.gamma_d, d0_st.o_d, d0_st.d_d, v1_hm, dv1_hm, d0_st.M_hm, q1_tm, V0W, DV0W, O0W,
          D0W, V1W, DV1W, O1W, D1W, M1W, a1_lap, ha1_lap, hg_5p, bias_opt, norm1_scale_opt, a_tm_out, a_spin_ec_out,
          ns0, saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      auto kern = detail_attn::fused_d0_factored_waa_tanh_rmsnorm_c256_kernel<T, false, true>;
      if (!configure_kernel_smem(ctx, kern, m1w_smem))
        return false;
      kern<<<grid, 128, m1w_smem, ctx.stream()>>>(
          B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, norm0_scale_opt, l0.y0_val, l0.o0, l0.d0, l0.v0_hm,
          l0.dv0_hm, d0_st.s_d, d0_st.gamma_d, d0_st.o_d, d0_st.d_d, v1_hm, dv1_hm, d0_st.M_hm, q1_tm, V0W, DV0W, O0W,
          D0W, V1W, DV1W, O1W, D1W, M1W, a1_lap, ha1_lap, hg_5p, bias_opt, nullptr, a_tm_out, a_spin_ec_out, ns0,
          saved_attended, saved_tanh, saved_pre, saved_post);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return true;
  }
  if (use_norm) {
    auto kern = detail_attn::fused_d0_factored_waa_tanh_rmsnorm_c256_kernel<T, true, false>;
    if (!configure_kernel_smem(ctx, kern, m1w_smem))
      return false;
    kern<<<grid, 128, m1w_smem, ctx.stream()>>>(
        B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, norm0_scale_opt, l0.y0_val, l0.o0, l0.d0, l0.v0_hm, l0.dv0_hm,
        d0_st.s_d, d0_st.gamma_d, d0_st.o_d, d0_st.d_d, v1_hm, dv1_hm, d0_st.M_hm, q1_tm, V0W, DV0W, O0W, D0W, V1W,
        DV1W, O1W, D1W, M1W, a1_lap, ha1_lap, hg_5p, bias_opt, norm1_scale_opt, a_tm_out, nullptr, 0, saved_attended,
        saved_tanh, saved_pre, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    auto kern = detail_attn::fused_d0_factored_waa_tanh_rmsnorm_c256_kernel<T, false, false>;
    if (!configure_kernel_smem(ctx, kern, m1w_smem))
      return false;
    kern<<<grid, 128, m1w_smem, ctx.stream()>>>(
        B_c, ne, l0.s0, l0.gamma0, l0.s0_val, l0.alpha0, norm0_scale_opt, l0.y0_val, l0.o0, l0.d0, l0.v0_hm, l0.dv0_hm,
        d0_st.s_d, d0_st.gamma_d, d0_st.o_d, d0_st.d_d, v1_hm, dv1_hm, d0_st.M_hm, q1_tm, V0W, DV0W, O0W, D0W, V1W,
        DV1W, O1W, D1W, M1W, a1_lap, ha1_lap, hg_5p, bias_opt, nullptr, a_tm_out, nullptr, 0, saved_attended,
        saved_tanh, saved_pre, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  return false;
}

// =============================================================================
// Exact Tensor Core Engine (`3x-FP16` IEEE-FP32 & `Ozaki-II` 16-Mod IEEE-FP64)
// + Fused `W_aa + tanh_res + RMSNorm (+ W_olr)` Mega-Kernels for `d_a = 256`
// + Wide `hd = 64` SMEM Attention Backward
// =============================================================================
namespace detail_tc {

using ferminet::cuda::ozaki::kOzCrtQ;
using ferminet::cuda::ozaki::kOzInvQ64;
using ferminet::cuda::ozaki::kOzMHi;
using ferminet::cuda::ozaki::kOzMLo;
using ferminet::cuda::ozaki::kOzMod;
using ferminet::cuda::ozaki::kOzMu;
using ferminet::cuda::ozaki::kOzNanExp;
using ferminet::cuda::ozaki::kOzNumMod;
using ferminet::cuda::ozaki::kOzPow30;
using ferminet::cuda::ozaki::kOzScaleBits;
using ferminet::cuda::ozaki::kOzZeroExp;
using ferminet::cuda::ozaki::oz_fast_mod_u32;
using ferminet::cuda::ozaki::oz_i64_to_centered_mod;
using ferminet::cuda::ozaki::oz_max_exp_f64_checked;
using ferminet::cuda::ozaki::oz_u64_to_f64;

__device__ static constexpr std::uint64_t kOzInvQ96Hi[kOzNumMod] = {
    72057594037927936ULL, 73493004277727297ULL, 75912527052302681ULL,  76542506529915151ULL,
    77183029597111094ULL, 79170575423646144ULL, 80553467570784068ULL,  81263189752024456ULL,
    82720825442643729ULL, 87425327363552377ULL, 92697206400550510ULL,  93638294790403815ULL,
    95578984837873324ULL, 96579811904238490ULL, 101915713114417412ULL, 103054436165975148ULL};
__device__ static constexpr std::uint32_t kOzInvQ96Lo[kOzNumMod] = {
    0u,         1180688221u, 2350743417u, 4009824239u, 2695586169u, 1179733506u, 825233891u,  1967738321u,
    943737209u, 1404515372u, 2719426529u, 1329913731u, 1869312191u, 584655234u,  1044080448u, 2975284607u};

__device__ __forceinline__ double oz_u96_to_f64(std::uint64_t u_hi,
                                                std::uint32_t u_lo,
                                                int ea,
                                                int eb,
                                                int scale_bits = kOzScaleBits) noexcept {
  if (ea == kOzNanExp || eb == kOzNanExp)
    return NAN;
  if (ea == kOzZeroExp || eb == kOzZeroExp)
    return 0.0;
  const std::int64_t f = static_cast<std::int64_t>(u_hi);
  const std::int64_t f_hi_i = f & ~0xFFFFFLL;
  const std::uint64_t f_lo_20 = static_cast<std::uint64_t>(f & 0xFFFFFLL);
  const double fhi = static_cast<double>(f_hi_i);
  const double flo = ldexp(static_cast<double>((f_lo_20 << 32) | static_cast<std::uint64_t>(u_lo)), -32);
  const double sv = fma(fhi, kOzMHi, fma(flo, kOzMHi, fhi * kOzMLo));
  return ldexp(sv, ea + eb - 2 * scale_bits - 64);
}

__device__ __forceinline__ void exact_pow2_scale_f32_checked(float mx, bool any_bad, float& scale, float& inv_scale) {
  if (any_bad || !isfinite(mx)) {
    scale = NAN;
    inv_scale = 0.0f;
    return;
  }
  if (!(mx > 0.0f)) {
    scale = 0.0f;
    inv_scale = 0.0f;
    return;
  }
  const uint32_t bits = __float_as_uint(mx);
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 126;
  if (exp < -118)
    exp = -118;
  if (exp > 118)
    exp = 118;
  scale = ldexpf(1.0f, exp);
  inv_scale = ldexpf(1.0f, -exp);
}

__device__ __forceinline__ void split_f32_to_2xf16(float x, float inv_scale, __half& hi, __half& lo) {
  const float u = x * inv_scale;
  hi = __float2half(u);
  lo = __float2half((u - __half2float(hi)) * 2048.0f);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(float& d0,
                                                     float& d1,
                                                     float& d2,
                                                     float& d3,
                                                     uint32_t a0,
                                                     uint32_t a1,
                                                     uint32_t a2,
                                                     uint32_t a3,
                                                     uint32_t b0,
                                                     uint32_t b1,
                                                     float c0,
                                                     float c1,
                                                     float c2,
                                                     float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8(int32_t& d0,
                                                    int32_t& d1,
                                                    int32_t& d2,
                                                    int32_t& d3,
                                                    uint32_t a0,
                                                    uint32_t a1,
                                                    uint32_t a2,
                                                    uint32_t a3,
                                                    uint32_t b0,
                                                    uint32_t b1,
                                                    int32_t c0,
                                                    int32_t c1,
                                                    int32_t c2,
                                                    int32_t c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0,
                                            uint32_t& r1,
                                            uint32_t& r2,
                                            uint32_t& r3,
                                            const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
#endif

// --- Weight & Activation Quantizers (NaN/Inf-safe) ---

static __global__ __launch_bounds__(128) void split_weights_3xfp16_kernel(int K,
                                                                          int K_pad,
                                                                          int N,
                                                                          const float* __restrict__ W,
                                                                          int ldW,
                                                                          __half* __restrict__ B_hi_T,
                                                                          __half* __restrict__ B_lo_T,
                                                                          float* __restrict__ scaleB) {
  const int j = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (j >= N)
    return;
  float mx = 0.0f;
  bool bad = false;
  for (int k = lane; k < K; k += 32) {
    const float v = detail_attn::af_ldg(W + static_cast<std::size_t>(k) * ldW + j);
    if (!isfinite(v))
      bad = true;
    else
      mx = fmaxf(mx, fabsf(v));
  }
  const bool any_bad = (__any_sync(detail_attn::kFullMask, bad) != 0);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
  float sc, inv_sc;
  exact_pow2_scale_f32_checked(mx, any_bad, sc, inv_sc);
  if (lane == 0)
    scaleB[j] = sc;
  __half* bh = B_hi_T + static_cast<std::size_t>(j) * K_pad;
  __half* bl = B_lo_T + static_cast<std::size_t>(j) * K_pad;
  const __half z = __float2half(0.0f);
  for (int k = lane; k < K_pad; k += 32) {
    __half h = z, l = z;
    if (k < K && !any_bad) {
      const float v = detail_attn::af_ldg(W + static_cast<std::size_t>(k) * ldW + j);
      split_f32_to_2xf16(v, inv_sc, h, l);
    }
    bh[k] = h;
    bl[k] = l;
  }
}

static __global__ __launch_bounds__(256) void split_activations_3xfp16_kernel(std::size_t M,
                                                                              int K,
                                                                              int K_pad,
                                                                              const float* __restrict__ A,
                                                                              int ldA,
                                                                              __half* __restrict__ A_hi,
                                                                              __half* __restrict__ A_lo,
                                                                              float* __restrict__ scaleA) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= M)
    return;
  const float* a_row = A + row * static_cast<std::size_t>(ldA);
  float mx = 0.0f;
  bool bad = false;
  for (int k = lane; k < K; k += 32) {
    const float v = detail_attn::af_ldg(a_row + k);
    if (!isfinite(v))
      bad = true;
    else
      mx = fmaxf(mx, fabsf(v));
  }
  const bool any_bad = (__any_sync(detail_attn::kFullMask, bad) != 0);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
  float sc, inv_sc;
  exact_pow2_scale_f32_checked(mx, any_bad, sc, inv_sc);
  if (lane == 0)
    scaleA[row] = sc;
  __half* ah = A_hi + row * static_cast<std::size_t>(K_pad);
  __half* al = A_lo + row * static_cast<std::size_t>(K_pad);
  const __half z = __float2half(0.0f);
  for (int k = lane; k < K_pad; k += 32) {
    __half h = z, l = z;
    if (k < K && !any_bad) {
      split_f32_to_2xf16(detail_attn::af_ldg(a_row + k), inv_sc, h, l);
    }
    ah[k] = h;
    al[k] = l;
  }
}

static __global__ __launch_bounds__(256) void split_activations_3xfp16_c256_kernel(std::size_t M,
                                                                                   const float* __restrict__ A,
                                                                                   __half* __restrict__ A_hi,
                                                                                   __half* __restrict__ A_lo,
                                                                                   float* __restrict__ scaleA) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= M)
    return;
  const float4* ar4 = reinterpret_cast<const float4*>(A + row * 256);
  const float4 v0 = __ldg(ar4 + lane * 2);
  const float4 v1 = __ldg(ar4 + lane * 2 + 1);
  const bool bad = !isfinite(v0.x) || !isfinite(v0.y) || !isfinite(v0.z) || !isfinite(v0.w) || !isfinite(v1.x) ||
                   !isfinite(v1.y) || !isfinite(v1.z) || !isfinite(v1.w);
  float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
  mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
  const bool any_bad = (__any_sync(detail_attn::kFullMask, bad) != 0);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
  float sc, inv_sc;
  exact_pow2_scale_f32_checked(mx, any_bad, sc, inv_sc);
  if (lane == 0)
    scaleA[row] = sc;
  __half hh[8], ll[8];
  if (any_bad) {
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      hh[u] = __float2half(0.0f);
      ll[u] = hh[u];
    }
  } else {
    split_f32_to_2xf16(v0.x, inv_sc, hh[0], ll[0]);
    split_f32_to_2xf16(v0.y, inv_sc, hh[1], ll[1]);
    split_f32_to_2xf16(v0.z, inv_sc, hh[2], ll[2]);
    split_f32_to_2xf16(v0.w, inv_sc, hh[3], ll[3]);
    split_f32_to_2xf16(v1.x, inv_sc, hh[4], ll[4]);
    split_f32_to_2xf16(v1.y, inv_sc, hh[5], ll[5]);
    split_f32_to_2xf16(v1.z, inv_sc, hh[6], ll[6]);
    split_f32_to_2xf16(v1.w, inv_sc, hh[7], ll[7]);
  }
  *reinterpret_cast<int4*>(A_hi + row * 256 + lane * 8) = *reinterpret_cast<const int4*>(hh);
  *reinterpret_cast<int4*>(A_lo + row * 256 + lane * 8) = *reinterpret_cast<const int4*>(ll);
}

static __global__ __launch_bounds__(128) void preencode_b_t_ozaki_kernel(int K,
                                                                         int K_pad,
                                                                         int N,
                                                                         const double* __restrict__ W,
                                                                         int ldW,
                                                                         int8_t* __restrict__ B_mod_T,
                                                                         int* __restrict__ expB,
                                                                         int scale_bits = kOzScaleBits) {
  const int j = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (j >= N)
    return;
  double mx = 0.0;
  bool bad = false;
  for (int k = lane; k < K; k += 32) {
    const double v = detail_attn::af_ldg(W + static_cast<std::size_t>(k) * ldW + j);
    if (!isfinite(v))
      bad = true;
    else
      mx = fmax(mx, fabs(v));
  }
  const bool any_bad = (__any_sync(detail_attn::kFullMask, bad) != 0);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    mx = fmax(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
  const int eb = oz_max_exp_f64_checked(mx, any_bad);
  if (lane == 0)
    expB[j] = eb;
  const bool skip = (eb == kOzZeroExp || eb == kOzNanExp);
  const double sc = skip ? 0.0 : ldexp(1.0, scale_bits - eb);
  for (int k = lane; k < K_pad; k += 32) {
    const bool valid = (k < K) && !skip;
    const int64_t iv = valid ? llrint(detail_attn::af_ldg(W + static_cast<std::size_t>(k) * ldW + j) * sc) : 0LL;
#pragma unroll
    for (int s = 0; s < kOzNumMod; ++s) {
      B_mod_T[(static_cast<std::size_t>(s) * N + j) * K_pad + k] = valid ? oz_i64_to_centered_mod(iv, s) : int8_t(0);
    }
  }
}

static __global__ __launch_bounds__(128) void encode_a_ozaki_kernel(std::size_t M,
                                                                    int K,
                                                                    int K_pad,
                                                                    const double* __restrict__ A,
                                                                    int ldA,
                                                                    int8_t* __restrict__ A_mod,
                                                                    int* __restrict__ expA,
                                                                    int scale_bits) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= M)
    return;
  const double* a_row = A + row * static_cast<std::size_t>(ldA);
  double mx = 0.0;
  bool bad = false;
  for (int k = lane; k < K; k += 32) {
    const double v = detail_attn::af_ldg(a_row + k);
    if (!isfinite(v))
      bad = true;
    else
      mx = fmax(mx, fabs(v));
  }
  const bool any_bad = (__any_sync(detail_attn::kFullMask, bad) != 0);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    mx = fmax(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
  const int ea = oz_max_exp_f64_checked(mx, any_bad);
  if (lane == 0)
    expA[row] = ea;
  const bool skip = (ea == kOzZeroExp || ea == kOzNanExp);
  const double sc = skip ? 0.0 : ldexp(1.0, scale_bits - ea);
  const std::size_t stride_s = M * static_cast<std::size_t>(K_pad);
  for (int k = lane; k < K_pad; k += 32) {
    const bool valid = (k < K) && !skip;
    const int64_t iv = valid ? llrint(detail_attn::af_ldg(a_row + k) * sc) : 0LL;
#pragma unroll
    for (int s = 0; s < kOzNumMod; ++s) {
      A_mod[static_cast<std::size_t>(s) * stride_s + row * static_cast<std::size_t>(K_pad) + k] =
          valid ? oz_i64_to_centered_mod(iv, s) : int8_t(0);
    }
  }
}

static __global__ __launch_bounds__(128) void encode_a_ozaki_c256_kernel(std::size_t M,
                                                                         const double* __restrict__ A,
                                                                         int8_t* __restrict__ A_mod,
                                                                         int* __restrict__ expA) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= M)
    return;
  const double2* a_row2 = reinterpret_cast<const double2*>(A + row * 256);
  double v[8];
  double mx = 0.0;
  bool bad = false;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const double2 d2 = __ldg(a_row2 + lane + u * 32);
    v[2 * u] = d2.x;
    v[2 * u + 1] = d2.y;
    if (!isfinite(d2.x) || !isfinite(d2.y))
      bad = true;
    else
      mx = fmax(mx, fmax(fabs(d2.x), fabs(d2.y)));
  }
  const bool any_bad = (__any_sync(detail_attn::kFullMask, bad) != 0);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    mx = fmax(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
  const int ea = oz_max_exp_f64_checked(mx, any_bad);
  if (lane == 0)
    expA[row] = ea;
  const bool skip = (ea == kOzZeroExp || ea == kOzNanExp);
  const double sc = skip ? 0.0 : ldexp(1.0, kOzScaleBits - ea);
  int64_t iv[8];
#pragma unroll
  for (int u = 0; u < 8; ++u)
    iv[u] = skip ? 0LL : llrint(v[u] * sc);
  const std::size_t stride_s = M * 256;
#pragma unroll
  for (int s = 0; s < kOzNumMod; ++s) {
    int8_t* dst = A_mod + static_cast<std::size_t>(s) * stride_s + row * 256;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = (lane + u * 32) * 2;
      const char2 p = make_char2(oz_i64_to_centered_mod(iv[2 * u], s), oz_i64_to_centered_mod(iv[2 * u + 1], s));
      *reinterpret_cast<char2*>(dst + c) = p;
    }
  }
}

// --- General Exact GEMM Kernels (arbitrary `K_pad`, any `N > 0`, 3-stage `cp.async`!) ---

template <bool AccumC = false>
__global__ __launch_bounds__(256, 2) void gemm_3xfp16_sm80_64x128_kernel(std::size_t M,
                                                                         int N,
                                                                         int K_pad,
                                                                         const __half* __restrict__ A_hi,
                                                                         const __half* __restrict__ A_lo,
                                                                         const float* __restrict__ scaleA,
                                                                         const __half* __restrict__ B_hi_T,
                                                                         const __half* __restrict__ B_lo_T,
                                                                         const float* __restrict__ scaleB,
                                                                         float* __restrict__ C,
                                                                         int ldC) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const std::size_t bm = static_cast<std::size_t>(blockIdx.x) * 64;
  const int bn = static_cast<int>(blockIdx.y) * 128;
  if (bm >= M || bn >= N)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 1;  // 0..3 -> 16 rows
  const int wn = wid & 1;   // 0..1 -> 64 cols = 8 tiles

  // 3-stage cp.async pipeline (`36 KB` SMEM -> 2 CTAs/SM on L4, 4 CTAs/SM on A100, 0 spills!)
  __shared__ alignas(16) __half s_Ahi[3][64][16];
  __shared__ alignas(16) __half s_Alo[3][64][16];
  __shared__ alignas(16) __half s_Bhi[3][128][16];
  __shared__ alignas(16) __half s_Blo[3][128][16];

  float chi[8][4], clo[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      chi[j][t] = 0.0f;
      clo[j][t] = 0.0f;
    }
  }

  const int a_is_lo = tid >> 7;  // 0 or 1
  const int a_idx = tid & 127;
  const int ar = a_idx >> 1;  // 0..63
  const int ac = a_idx & 1;   // 0..1
  const int a_swz = (ac ^ ((ar >> 2) & 1)) << 3;
  const bool a_ok = (bm + ar < M);

  const int br = tid >> 1;  // 0..127
  const int bc = tid & 1;   // 0..1
  const int b_swz = (bc ^ ((br >> 2) & 1)) << 3;
  const bool b_ok = (bn + br < N);

  const std::size_t k_stride = static_cast<std::size_t>(K_pad);
  const int ks_tot = K_pad >> 4;

  auto load_stage = [&](int ks, int st) {
    const int k0 = ks * 16;
    if (a_is_lo == 0) {
      const __half* src = a_ok ? (A_hi + (bm + ar) * k_stride + k0 + (ac << 3)) : A_hi;
      cp_async_cg_16_z(&s_Ahi[st][ar][a_swz], src, a_ok);
    } else {
      const __half* src = a_ok ? (A_lo + (bm + ar) * k_stride + k0 + (ac << 3)) : A_lo;
      cp_async_cg_16_z(&s_Alo[st][ar][a_swz], src, a_ok);
    }
    const __half* src_bh = b_ok ? (B_hi_T + static_cast<std::size_t>(bn + br) * k_stride + k0 + (bc << 3)) : B_hi_T;
    const __half* src_bl = b_ok ? (B_lo_T + static_cast<std::size_t>(bn + br) * k_stride + k0 + (bc << 3)) : B_lo_T;
    cp_async_cg_16_z(&s_Bhi[st][br][b_swz], src_bh, b_ok);
    cp_async_cg_16_z(&s_Blo[st][br][b_swz], src_bl, b_ok);
    cp_async_commit();
  };

  load_stage(0, 0);
  if (ks_tot > 1)
    load_stage(1, 1);

  const int ldm_a_row = wm * 16 + (lane & 15);
  const int ldm_a_c = (lane >> 4);
  const int ldm_a_swz = (ldm_a_c ^ ((ldm_a_row >> 2) & 1)) << 3;
  const int ldm_b_sub = lane & 7;
  const int ldm_b_c = (lane >> 3) & 1;
  const int ldm_b_t = (lane >> 4) & 1;

#pragma unroll 1
  for (int ks = 0; ks < ks_tot; ++ks) {
    const int st = ks % 3;
    if (ks + 1 < ks_tot)
      cp_async_wait<1>();
    else
      cp_async_wait<0>();
    __syncthreads();
    if (ks + 2 < ks_tot)
      load_stage(ks + 2, (ks + 2) % 3);

    uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
    ldmatrix_x4(ah0, ah1, ah2, ah3, &s_Ahi[st][ldm_a_row][ldm_a_swz]);
    ldmatrix_x4(al0, al1, al2, al3, &s_Alo[st][ldm_a_row][ldm_a_swz]);
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int br_l = wn * 64 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
      const int bc_swz = (ldm_b_c ^ ((br_l >> 2) & 1)) << 3;
      uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
      ldmatrix_x4(bh0, bh1, bh2, bh3, &s_Bhi[st][br_l][bc_swz]);
      ldmatrix_x4(bl0, bl1, bl2, bl3, &s_Blo[st][br_l][bc_swz]);
      const int j0 = np * 2, j1 = j0 + 1;
      mma_m16n8k16_f32_f16(chi[j0][0], chi[j0][1], chi[j0][2], chi[j0][3], ah0, ah1, ah2, ah3, bh0, bh1, chi[j0][0],
                           chi[j0][1], chi[j0][2], chi[j0][3]);
      mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], ah0, ah1, ah2, ah3, bl0, bl1, clo[j0][0],
                           clo[j0][1], clo[j0][2], clo[j0][3]);
      mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], al0, al1, al2, al3, bh0, bh1, clo[j0][0],
                           clo[j0][1], clo[j0][2], clo[j0][3]);
      mma_m16n8k16_f32_f16(chi[j1][0], chi[j1][1], chi[j1][2], chi[j1][3], ah0, ah1, ah2, ah3, bh2, bh3, chi[j1][0],
                           chi[j1][1], chi[j1][2], chi[j1][3]);
      mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], ah0, ah1, ah2, ah3, bl2, bl3, clo[j1][0],
                           clo[j1][1], clo[j1][2], clo[j1][3]);
      mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], al0, al1, al2, al3, bh2, bh3, clo[j1][0],
                           clo[j1][1], clo[j1][2], clo[j1][3]);
    }
  }

  const int gid = lane >> 2;
  const int tidg = lane & 3;
  const std::size_t r0 = bm + wm * 16 + gid;
  const std::size_t r1 = r0 + 8;
  const std::size_t c_stride = static_cast<std::size_t>(ldC);
  const bool vec2_c = ((ldC & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(C) & 7u) == 0u);
  const float sa0 = (r0 < M) ? __ldg(scaleA + r0) : 0.0f;
  const float sa1 = (r1 < M) ? __ldg(scaleA + r1) : 0.0f;
  constexpr float kInv2048 = 1.0f / 2048.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c0 = bn + wn * 64 + j * 8 + tidg * 2;
    if (c0 < N) {
      const float sb0 = __ldg(scaleB + c0);
      const bool c1_ok = (c0 + 1 < N);
      const float sb1 = c1_ok ? __ldg(scaleB + c0 + 1) : 0.0f;
      if (r0 < M) {
        const float v0 = fmaf(clo[j][0], kInv2048, chi[j][0]) * (sa0 * sb0);
        if (c1_ok) {
          const float v1 = fmaf(clo[j][1], kInv2048, chi[j][1]) * (sa0 * sb1);
          if (vec2_c) {
            float2* dst = reinterpret_cast<float2*>(C + r0 * c_stride + c0);
            if constexpr (AccumC) {
              const float2 prev = *dst;
              *dst = make_float2(prev.x + v0, prev.y + v1);
            } else {
              *dst = make_float2(v0, v1);
            }
          } else {
            if constexpr (AccumC) {
              C[r0 * c_stride + c0] += v0;
              C[r0 * c_stride + c0 + 1] += v1;
            } else {
              C[r0 * c_stride + c0] = v0;
              C[r0 * c_stride + c0 + 1] = v1;
            }
          }
        } else {
          if constexpr (AccumC) {
            C[r0 * c_stride + c0] += v0;
          } else {
            C[r0 * c_stride + c0] = v0;
          }
        }
      }
      if (r1 < M) {
        const float v0 = fmaf(clo[j][2], kInv2048, chi[j][2]) * (sa1 * sb0);
        if (c1_ok) {
          const float v1 = fmaf(clo[j][3], kInv2048, chi[j][3]) * (sa1 * sb1);
          if (vec2_c) {
            float2* dst = reinterpret_cast<float2*>(C + r1 * c_stride + c0);
            if constexpr (AccumC) {
              const float2 prev = *dst;
              *dst = make_float2(prev.x + v0, prev.y + v1);
            } else {
              *dst = make_float2(v0, v1);
            }
          } else {
            if constexpr (AccumC) {
              C[r1 * c_stride + c0] += v0;
              C[r1 * c_stride + c0 + 1] += v1;
            } else {
              C[r1 * c_stride + c0] = v0;
              C[r1 * c_stride + c0 + 1] = v1;
            }
          }
        } else {
          if constexpr (AccumC) {
            C[r1 * c_stride + c0] += v0;
          } else {
            C[r1 * c_stride + c0] = v0;
          }
        }
      }
    }
  }
#else
  (void)M;
  (void)N;
  (void)K_pad;
  (void)A_hi;
  (void)A_lo;
  (void)scaleA;
  (void)B_hi_T;
  (void)B_lo_T;
  (void)scaleB;
  (void)C;
  (void)ldC;
#endif
}

static __global__ __launch_bounds__(512, 1) void gemm_ozaki_sm80_64x128_kernel(std::size_t M,
                                                                               int N,
                                                                               int K_pad,
                                                                               int scale_bits,
                                                                               const int8_t* __restrict__ A_mod,
                                                                               const int* __restrict__ expA,
                                                                               const int8_t* __restrict__ B_mod_T,
                                                                               const int* __restrict__ expB,
                                                                               double* __restrict__ C,
                                                                               int ldC) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const std::size_t bm = static_cast<std::size_t>(blockIdx.x) * 64;
  const int bn = static_cast<int>(blockIdx.y) * 128;
  if (bm >= M || bn >= N)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 2;  // 0..3 -> 16 rows
  const int wn = wid & 3;   // 0..3 -> 32 cols = 4 tiles (ZERO spills!)

  __shared__ alignas(16) int8_t s_A8[64][64];
  __shared__ alignas(16) int8_t s_B8[128][64];

  uint64_t u_q64[4][4];
  uint32_t u_q32_lo[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      u_q64[j][t] = 0ULL;
      u_q32_lo[j][t] = 0u;
    }
  }

  const int ar = tid >> 2;
  const int ac_ch = tid & 3;
  const int ac16 = ac_ch << 4;
  const int swz_ac = (ac_ch ^ (ar & 3)) << 4;
  const bool a_ok = (tid < 256) && (bm + ar < M);

  const int br = tid >> 2;  // 0..127
  const int swz_bc = (ac_ch ^ (br & 3)) << 4;
  const bool b_ok = (bn + br < N);

  const int ldm_a_row = wm * 16 + (lane & 15);
  const int ldm_a_c16 = (lane >> 4);
  const int ldm_b_sub = lane & 7;
  const int ldm_b_k16 = (lane >> 3) & 1;
  const int ldm_b_t = (lane >> 4) & 1;
  const std::size_t k_stride = static_cast<std::size_t>(K_pad);

  for (int s = 0; s < kOzNumMod; ++s) {
    const int8_t* As = A_mod + static_cast<std::size_t>(s) * M * k_stride;
    const int8_t* Bs = B_mod_T + static_cast<std::size_t>(s) * N * k_stride;
    int32_t acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int t = 0; t < 4; ++t)
        acc[j][t] = 0;
    }

    int4 ra = a_ok ? __ldg(reinterpret_cast<const int4*>(As + (bm + ar) * k_stride + ac16)) : make_int4(0, 0, 0, 0);
    int4 rb = b_ok ? __ldg(reinterpret_cast<const int4*>(Bs + static_cast<std::size_t>(bn + br) * k_stride + ac16))
                   : make_int4(0, 0, 0, 0);
    if (tid < 256)
      *reinterpret_cast<int4*>(&s_A8[ar][swz_ac]) = ra;
    *reinterpret_cast<int4*>(&s_B8[br][swz_bc]) = rb;
    __syncthreads();

    for (int k0 = 0; k0 < K_pad; k0 += 64) {
      if (k0 + 64 < K_pad) {
        if (a_ok) {
          ra = __ldg(reinterpret_cast<const int4*>(As + (bm + ar) * k_stride + k0 + 64 + ac16));
        }
        if (b_ok) {
          rb = __ldg(reinterpret_cast<const int4*>(Bs + static_cast<std::size_t>(bn + br) * k_stride + k0 + 64 + ac16));
        }
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int ac_swz = ((kk * 2 + ldm_a_c16) ^ (ldm_a_row & 3)) << 4;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &s_A8[ldm_a_row][ac_swz]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int br_l = wn * 32 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
          const int bc_swz = ((kk * 2 + ldm_b_k16) ^ (br_l & 3)) << 4;
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, &s_B8[br_l][bc_swz]);
          const int j0 = np * 2, j1 = j0 + 1;
          mma_m16n8k32_s32_s8(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a0, a1, a2, a3, b0, b1, acc[j0][0],
                              acc[j0][1], acc[j0][2], acc[j0][3]);
          mma_m16n8k32_s32_s8(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a0, a1, a2, a3, b2, b3, acc[j1][0],
                              acc[j1][1], acc[j1][2], acc[j1][3]);
        }
      }
      if (k0 + 64 < K_pad) {
        __syncthreads();
        if (tid < 256)
          *reinterpret_cast<int4*>(&s_A8[ar][swz_ac]) = ra;
        *reinterpret_cast<int4*>(&s_B8[br][swz_bc]) = rb;
        __syncthreads();
      }
    }

    const int32_t m_val = kOzMod[s];
    const uint32_t mu = kOzMu[s];
    const int32_t qs = kOzCrtQ[s];
    const uint64_t iq_hi = kOzInvQ96Hi[s];
    const uint32_t iq_lo = kOzInvQ96Lo[s];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int32_t v = acc[j][t];
        int32_t w;
        if (s == 0) {
          w = (qs * (v & 255)) & 255;
        } else {
          // `m_val << 17` guarantees `uv >= 0` for all `K <= 2048` (`2048 * 125^2 < 251 << 17`).
          const uint32_t uv = static_cast<uint32_t>(v + (m_val << 17));
          const int32_t rem = oz_fast_mod_u32(uv, m_val, mu);
          w = oz_fast_mod_u32(static_cast<uint32_t>(qs) * static_cast<uint32_t>(rem), m_val, mu);
        }
        const uint64_t wu = static_cast<uint64_t>(w);
        const uint64_t sum_lo = static_cast<uint64_t>(u_q32_lo[j][t]) + wu * iq_lo;
        u_q32_lo[j][t] = static_cast<uint32_t>(sum_lo);
        u_q64[j][t] += wu * iq_hi + (sum_lo >> 32);
      }
    }
    __syncthreads();
  }

  const int gid = lane >> 2;
  const int tidg = lane & 3;
  const std::size_t r0 = bm + wm * 16 + gid;
  const std::size_t r1 = r0 + 8;
  const std::size_t c_stride = static_cast<std::size_t>(ldC);
  const int ea0 = (r0 < M) ? __ldg(expA + r0) : kOzZeroExp;
  const int ea1 = (r1 < M) ? __ldg(expA + r1) : kOzZeroExp;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = bn + wn * 32 + j * 8 + tidg * 2;
    if (c0 < N) {
      const int eb0 = __ldg(expB + c0);
      const bool c1_ok = (c0 + 1 < N);
      const int eb1 = c1_ok ? __ldg(expB + c0 + 1) : kOzZeroExp;
      if (r0 < M) {
        C[r0 * c_stride + c0] = oz_u96_to_f64(u_q64[j][0], u_q32_lo[j][0], ea0, eb0, scale_bits);
        if (c1_ok) {
          C[r0 * c_stride + c0 + 1] = oz_u96_to_f64(u_q64[j][1], u_q32_lo[j][1], ea0, eb1, scale_bits);
        }
      }
      if (r1 < M) {
        C[r1 * c_stride + c0] = oz_u96_to_f64(u_q64[j][2], u_q32_lo[j][2], ea1, eb0, scale_bits);
        if (c1_ok) {
          C[r1 * c_stride + c0 + 1] = oz_u96_to_f64(u_q64[j][3], u_q32_lo[j][3], ea1, eb1, scale_bits);
        }
      }
    }
  }
#else
  (void)M;
  (void)N;
  (void)K_pad;
  (void)scale_bits;
  (void)A_mod;
  (void)expA;
  (void)B_mod_T;
  (void)expB;
  (void)C;
  (void)ldC;
#endif
}

// --- Fused Dense-Step Prep / Reconstruct+Encode / TC Mega-Kernels / Lap Finalize ---

template <typename T, bool FromL0D0>
__global__ __launch_bounds__(128) void waa_val_lap_prep_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    const T* __restrict__ a_tm,
    const T* __restrict__ y0_val,
    const T* __restrict__ y0_lap,
    const T* __restrict__ o_d,
    const T* __restrict__ lo_d,
    T* __restrict__ a_val_lap_out,  // [2 * B_c * ne, 256]
    T* __restrict__ saved_attended) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  const std::size_t bn = B_c * ne;
  if (tok >= bn)
    return;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int c0 = tid * 2, c1 = c0 + 1;

  T av0, av1, al0, al1;
  if constexpr (FromL0D0) {
    av0 = detail_attn::af_ldg(y0_val + tok * 256 + c0) + detail_attn::af_ldg(o_d + tok * 256 + c0);
    av1 = detail_attn::af_ldg(y0_val + tok * 256 + c1) + detail_attn::af_ldg(o_d + tok * 256 + c1);
    al0 = detail_attn::af_ldg(y0_lap + tok * 256 + c0) + detail_attn::af_ldg(lo_d + tok * 256 + c0);
    al1 = detail_attn::af_ldg(y0_lap + tok * 256 + c1) + detail_attn::af_ldg(lo_d + tok * 256 + c1);
  } else {
    const T* at = a_tm + tok * n_pl * 256;
    av0 = detail_attn::af_ldg(at + c0) + detail_attn::af_ldg(o_d + tok * 256 + c0);
    av1 = detail_attn::af_ldg(at + c1) + detail_attn::af_ldg(o_d + tok * 256 + c1);
    al0 = detail_attn::af_ldg(at + (D + 1) * 256 + c0) + detail_attn::af_ldg(lo_d + tok * 256 + c0);
    al1 = detail_attn::af_ldg(at + (D + 1) * 256 + c1) + detail_attn::af_ldg(lo_d + tok * 256 + c1);
  }
  a_val_lap_out[tok * 256 + c0] = av0;
  a_val_lap_out[tok * 256 + c1] = av1;
  a_val_lap_out[(bn + tok) * 256 + c0] = al0;
  a_val_lap_out[(bn + tok) * 256 + c1] = al1;
  if (saved_attended) {
    saved_attended[tok * 256 + c0] = av0;
    saved_attended[tok * 256 + c1] = av1;
  }
}

template <typename T, bool UseNorm, bool WriteSpinEc>
__global__ __launch_bounds__(128) void waa_val_tanh_rmsnorm_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    const T* __restrict__ a_val_lap,
    const T* __restrict__ ha_val_lap,
    ConstDeviceJetView<T> hg_5p,
    const T* __restrict__ bias_opt,
    const T* __restrict__ norm_scale,
    T* __restrict__ tok_dt,
    T* __restrict__ tok_d2t,
    T* __restrict__ tok_yu,
    T* __restrict__ tok_s_val,
    T* __restrict__ tok_gn2,
    T* __restrict__ tok_ly,
    T* __restrict__ tok_sum_quad,
    T* __restrict__ a_tm_out,
    T* __restrict__ a_spin_ec_out,
    T* __restrict__ y_val_lap_out,  // optional [2 * B_c * ne, 256] when fusing W_olr
    std::size_t ns0,
    T* __restrict__ saved_tanh,
    T* __restrict__ saved_pre,
    T* __restrict__ saved_post) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  const std::size_t bn = B_c * ne;
  if (tok >= bn)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 2, c1 = c0 + 1;
  constexpr T kInvC = T(1) / T(256);
  constexpr T kEps = static_cast<T>(1e-5);
  __shared__ T s_red[4];

  const T av0 = detail_attn::af_ldg(a_val_lap + tok * 256 + c0);
  const T av1 = detail_attn::af_ldg(a_val_lap + tok * 256 + c1);
  const T hav0 = detail_attn::af_ldg(ha_val_lap + tok * 256 + c0);
  const T hav1 = detail_attn::af_ldg(ha_val_lap + tok * 256 + c1);
  const T b0 = (bias_opt != nullptr) ? detail_attn::af_ldg(bias_opt + c0) : T(0);
  const T b1 = (bias_opt != nullptr) ? detail_attn::af_ldg(bias_opt + c1) : T(0);
  const T zv0 = hav0 + detail_attn::af_ldg(hg_5p.val_ptr(b) + i * 256 + c0) + b0;
  const T zv1 = hav1 + detail_attn::af_ldg(hg_5p.val_ptr(b) + i * 256 + c1) + b1;
  const T tv0 = detail_attn::af_tanh(zv0);
  const T tv1 = detail_attn::af_tanh(zv1);
  if (saved_tanh) {
    saved_tanh[tok * 256 + c0] = tv0;
    saved_tanh[tok * 256 + c1] = tv1;
  }
  const T dt0 = T(1) - tv0 * tv0, dt1 = T(1) - tv1 * tv1;
  tok_dt[tok * 256 + c0] = dt0;
  tok_dt[tok * 256 + c1] = dt1;
  tok_d2t[tok * 256 + c0] = T(-2) * tv0 * dt0;
  tok_d2t[tok * 256 + c1] = T(-2) * tv1 * dt1;

  T yu0 = av0 + tv0, yu1 = av1 + tv1;
  if (saved_pre) {
    saved_pre[tok * 256 + c0] = yu0;
    saved_pre[tok * 256 + c1] = yu1;
  }
  T s = T(1), out0 = yu0, out1 = yu1;
  if constexpr (UseNorm) {
    const T w_ms = detail_attn::warp_sum_af<T>(detail_attn::af_fma(yu0, yu0, yu1 * yu1));
    if (lane == 0)
      s_red[wid] = w_ms;
    __syncthreads();
    s = detail_attn::af_rsqrt(((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * kInvC + kEps);
    yu0 *= s;
    yu1 *= s;
    const T sc0 = (norm_scale != nullptr) ? detail_attn::af_ldg(norm_scale + c0) : T(1);
    const T sc1 = (norm_scale != nullptr) ? detail_attn::af_ldg(norm_scale + c1) : T(1);
    out0 = sc0 * yu0;
    out1 = sc1 * yu1;
  }
  tok_yu[tok * 256 + c0] = yu0;
  tok_yu[tok * 256 + c1] = yu1;
  if (tid == 0) {
    tok_s_val[tok] = s;
    tok_sum_quad[tok] = T(0);
  }
  tok_gn2[tok * 256 + c0] = T(0);
  tok_gn2[tok * 256 + c1] = T(0);
  tok_ly[tok * 256 + c0] = T(0);
  tok_ly[tok * 256 + c1] = T(0);

  if (saved_post) {
    saved_post[tok * 256 + c0] = out0;
    saved_post[tok * 256 + c1] = out1;
  }
  if (y_val_lap_out != nullptr) {
    y_val_lap_out[tok * 256 + c0] = out0;
    y_val_lap_out[tok * 256 + c1] = out1;
  } else if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 256) : 0;
    T* dst = a_spin_ec_out + ch_off + (b * n_pl * ns_ch + il) * 256;
    dst[c0] = out0;
    dst[c1] = out1;
  } else {
    a_tm_out[tok * n_pl * 256 + c0] = out0;
    a_tm_out[tok * n_pl * 256 + c1] = out1;
  }
}

template <typename T, bool FromL0D0, bool ProjectOnly = false>
__global__ __launch_bounds__(128, 2) void reconstruct_grad_and_encode_c256_kernel(std::size_t B_c,
                                                                                  std::size_t ne,
                                                                                  std::size_t ns0,
                                                                                  const T* __restrict__ s0,
                                                                                  const T* __restrict__ gamma0,
                                                                                  const T* __restrict__ s0_val,
                                                                                  const T* __restrict__ alpha0,
                                                                                  const T* __restrict__ norm0_scale,
                                                                                  const T* __restrict__ o0,
                                                                                  const T* __restrict__ d0,
                                                                                  const T* __restrict__ v0_hm,
                                                                                  const T* __restrict__ dv0_hm,
                                                                                  const T* __restrict__ s_d,
                                                                                  const T* __restrict__ gamma_d,
                                                                                  const T* __restrict__ o_d,
                                                                                  const T* __restrict__ d_d,
                                                                                  const T* __restrict__ M_hm,
                                                                                  ConstDeviceJetView<T> v_d_5p,
                                                                                  const T* __restrict__ q_tm,
                                                                                  T* __restrict__ a_tm,
                                                                                  void* __restrict__ enc_hi_or_mod,
                                                                                  void* __restrict__ enc_lo_opt,
                                                                                  void* __restrict__ enc_scale_or_exp) {
  // 1 CTA per token `tok = (b, i)` (128 threads = Vec2 per thread):
  // Hoists `M_hm`, `o_d` (and `o0`) ONCE across all `D` planes (180x fewer reads!) and loops `e = 0..ne-1`
  // processing all 3 coordinates `c = 0,1,2` together. Encodes in spin-grouped flat row order
  // (`ch0: [0 .. B_c*ns0*D)`, `ch1: [B_c*ns0*D .. B_c*ne*D)`) with explicit IEEE NaN/Inf propagation!
  using Vec2 = std::conditional_t<std::is_same_v<T, float>, float2, double2>;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (i >= ne || b >= B_c)
    return;

  const std::size_t tok = b * ne + i;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bn = B_c * ne;
  const std::size_t bd = B_c * D;
  const std::size_t M_tot = bn * D;

  const bool is_ch1 = (i >= ns0);
  const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
  const std::size_t il = is_ch1 ? (i - ns0) : i;
  const std::size_t row_base_flat = (is_ch1 ? (B_c * ns0 * D) : 0) + (b * ns_ch + il) * D;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 2;
  const int c1 = c0 + 1;
  const int h_me = c0 >> 6;  // 0..3
  const int d_me = c0 & 63;  // 0,2,...,62

  __shared__ T s_sc_e[132];  // [s0(4), s_d(4), g0(12), g_d(12), al0(3), q(96)]
  __shared__ T s_mx[3][4];
  __shared__ int s_bad[3][4];

  const T od_0 = detail_attn::af_ldg(o_d + tok * 256 + c0);
  const T od_1 = detail_attn::af_ldg(o_d + tok * 256 + c1);
  Vec2 m_me[8];
  {
    const T* m_base = M_hm + (static_cast<std::size_t>(h_me) * bn + tok) * (8 * 64) + d_me;
#pragma unroll
    for (int mm = 0; mm < 8; ++mm)
      m_me[mm] = *reinterpret_cast<const Vec2*>(m_base + mm * 64);
  }

  T sv0 = T(1), sc0_sv0 = T(1), sc0_sv1 = T(1), o0_0 = T(0), o0_1 = T(0);
  const T* v0_me_b = nullptr;
  const T* dv0_me_b = nullptr;
  if constexpr (FromL0D0) {
    sv0 = detail_attn::af_ldg(s0_val + tok);
    const T sc0_0 = (norm0_scale != nullptr) ? detail_attn::af_ldg(norm0_scale + c0) : T(1);
    const T sc0_1 = (norm0_scale != nullptr) ? detail_attn::af_ldg(norm0_scale + c1) : T(1);
    sc0_sv0 = sc0_0 * sv0;
    sc0_sv1 = sc0_1 * sv0;
    o0_0 = detail_attn::af_ldg(o0 + tok * 256 + c0);
    o0_1 = detail_attn::af_ldg(o0 + tok * 256 + c1);
    v0_me_b = v0_hm + (static_cast<std::size_t>(h_me) * bn + b * ne) * 64 + d_me;
    dv0_me_b = dv0_hm + (static_cast<std::size_t>(h_me) * bd + b * D) * 64 + d_me;
  }

  const T* q_tok = q_tm + tok * n_pl * 32;
  Vec2* a_tok_v = reinterpret_cast<Vec2*>(a_tm + tok * n_pl * 256);
  const bool do_encode = (enc_hi_or_mod != nullptr && enc_scale_or_exp != nullptr);

  for (std::size_t e = 0; e < ne; ++e) {
    const std::size_t ec0 = 3 * e;
    if (tid < 4) {
      s_sc_e[tid] = FromL0D0 ? detail_attn::af_ldg(s0 + (tok * ne + e) * 4 + tid) : T(0);
    } else if (tid < 8) {
      s_sc_e[tid] = detail_attn::af_ldg(s_d + (tok * ne + e) * 4 + (tid - 4));
    } else if (tid < 20) {
      s_sc_e[tid] = FromL0D0 ? detail_attn::af_ldg(gamma0 + (tok * D + ec0) * 4 + (tid - 8)) : T(0);
    } else if (tid < 32) {
      s_sc_e[tid] = detail_attn::af_ldg(gamma_d + (tok * D + ec0) * 4 + (tid - 20));
    } else if (tid < 35) {
      s_sc_e[tid] = (FromL0D0 && alpha0 != nullptr) ? detail_attn::af_ldg(alpha0 + tok * D + ec0 + (tid - 32)) : T(0);
    } else {
      s_sc_e[tid] = detail_attn::af_ldg(q_tok + (1 + ec0) * 32 + (tid - 35));
    }
    if (tid < 3) {
      s_sc_e[128 + tid] = detail_attn::af_ldg(q_tok + (1 + ec0) * 32 + (93 + tid));
    }
    __syncthreads();

    const T sd_me = s_sc_e[4 + h_me];
    const Vec2 vd_v = *reinterpret_cast<const Vec2*>(v_d_5p.val_ptr(b) + e * 256 + c0);
    T s0_me = T(0);
    Vec2 v0_v{};
    if constexpr (FromL0D0) {
      s0_me = s_sc_e[h_me];
      v0_v = *reinterpret_cast<const Vec2*>(v0_me_b + e * 64);
    }

    T out0[3], out1[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T gd_me = s_sc_e[20 + c * 4 + h_me];
      const Vec2 dvd_v = *reinterpret_cast<const Vec2*>(v_d_5p.grad_ptr(b, c) + e * 256 + c0);
      T r0, r1;
      if constexpr (FromL0D0) {
        const T g0_me = s_sc_e[8 + c * 4 + h_me];
        const T al0 = s_sc_e[32 + c];
        const T co0_me = g0_me + sv0 * al0;
        const Vec2 dv0_v = *reinterpret_cast<const Vec2*>(dv0_me_b + (ec0 + c) * 64);
        r0 = sc0_sv0 * detail_attn::af_fma(s0_me, dv0_v.x, detail_attn::af_fma(g0_me, v0_v.x, -co0_me * o0_0));
        r1 = sc0_sv1 * detail_attn::af_fma(s0_me, dv0_v.y, detail_attn::af_fma(g0_me, v0_v.y, -co0_me * o0_1));
        if (e == i) {
          r0 += sc0_sv0 * detail_attn::af_ldg(d0 + (tok * 3 + c) * 256 + c0);
          r1 += sc0_sv1 * detail_attn::af_ldg(d0 + (tok * 3 + c) * 256 + c1);
        }
      } else if constexpr (ProjectOnly) {
        // The fused output projection adds the residual after W_o.
        r0 = r1 = T(0);
      } else {
        const Vec2 prev = a_tok_v[(1 + ec0 + c) * 128 + tid];
        r0 = prev.x;
        r1 = prev.y;
      }
      r0 = detail_attn::af_fma(sd_me, dvd_v.x, detail_attn::af_fma(gd_me, vd_v.x - od_0, r0));
      r1 = detail_attn::af_fma(sd_me, dvd_v.y, detail_attn::af_fma(gd_me, vd_v.y - od_1, r1));
      const T* q_me = s_sc_e + 35 + c * 32 + h_me * 8;
#pragma unroll
      for (int mm = 0; mm < 8; ++mm) {
        const T qm = q_me[mm];
        r0 = detail_attn::af_fma(qm, m_me[mm].x, r0);
        r1 = detail_attn::af_fma(qm, m_me[mm].y, r1);
      }
      if (e == i) {
        r0 += detail_attn::af_ldg(d_d + (tok * 3 + c) * 256 + c0);
        r1 += detail_attn::af_ldg(d_d + (tok * 3 + c) * 256 + c1);
      }
      Vec2 wv;
      wv.x = r0;
      wv.y = r1;
      if constexpr (!ProjectOnly)
        a_tok_v[(1 + ec0 + c) * 128 + tid] = wv;
      out0[c] = r0;
      out1[c] = r1;

      if (do_encode) {
        const bool bad = !isfinite(r0) || !isfinite(r1);
        const int w_bad = (__any_sync(detail_attn::kFullMask, bad) != 0) ? 1 : 0;
        T mx = bad ? T(0)
                   : (std::is_same_v<T, float> ? fmaxf(fabsf(static_cast<float>(r0)), fabsf(static_cast<float>(r1)))
                                               : fmax(fabs(static_cast<double>(r0)), fabs(static_cast<double>(r1))));
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
          const T o = __shfl_xor_sync(detail_attn::kFullMask, mx, d);
          if (o > mx)
            mx = o;
        }
        if (lane == 0) {
          s_mx[c][wid] = mx;
          s_bad[c][wid] = w_bad;
        }
      }
    }
    if (do_encode) {
      __syncthreads();
      if constexpr (std::is_same_v<T, float>) {
        __half* a_hi = reinterpret_cast<__half*>(enc_hi_or_mod);
        __half* a_lo = reinterpret_cast<__half*>(enc_lo_opt);
        float* sc_out = reinterpret_cast<float*>(enc_scale_or_exp);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const bool row_bad = (s_bad[c][0] | s_bad[c][1] | s_bad[c][2] | s_bad[c][3]) != 0;
          const float row_mx = fmaxf(fmaxf(s_mx[c][0], s_mx[c][1]), fmaxf(s_mx[c][2], s_mx[c][3]));
          float sc, inv_sc;
          exact_pow2_scale_f32_checked(row_mx, row_bad, sc, inv_sc);
          const std::size_t row = row_base_flat + ec0 + c;
          if (tid == 0)
            sc_out[row] = sc;
          __half h0, l0, h1, l1;
          if (row_bad) {
            h0 = __float2half(0.0f);
            l0 = h0;
            h1 = h0;
            l1 = h0;
          } else {
            split_f32_to_2xf16(out0[c], inv_sc, h0, l0);
            split_f32_to_2xf16(out1[c], inv_sc, h1, l1);
          }
          *reinterpret_cast<__half2*>(a_hi + row * 256 + c0) = __halves2half2(h0, h1);
          *reinterpret_cast<__half2*>(a_lo + row * 256 + c0) = __halves2half2(l0, l1);
        }
      } else {
        int8_t* a_mod = reinterpret_cast<int8_t*>(enc_hi_or_mod);
        int* exp_out = reinterpret_cast<int*>(enc_scale_or_exp);
        const std::size_t stride_s = M_tot * 256;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const bool row_bad = (s_bad[c][0] | s_bad[c][1] | s_bad[c][2] | s_bad[c][3]) != 0;
          const double row_mx = fmax(fmax(s_mx[c][0], s_mx[c][1]), fmax(s_mx[c][2], s_mx[c][3]));
          const int ea = oz_max_exp_f64_checked(row_mx, row_bad);
          const std::size_t row = row_base_flat + ec0 + c;
          if (tid == 0)
            exp_out[row] = ea;
          const bool skip = (ea == kOzZeroExp || ea == kOzNanExp);
          const double sc = skip ? 0.0 : ldexp(1.0, kOzScaleBits - ea);
          const int64_t iv0 = skip ? 0LL : llrint(out0[c] * sc);
          const int64_t iv1 = skip ? 0LL : llrint(out1[c] * sc);
#pragma unroll
          for (int s = 0; s < kOzNumMod; ++s) {
            int8_t* dst = a_mod + static_cast<std::size_t>(s) * stride_s + row * 256;
            dst[c0] = oz_i64_to_centered_mod(iv0, s);
            dst[c1] = oz_i64_to_centered_mod(iv1, s);
          }
        }
      }
    }
    __syncthreads();
  }
}

// 3-Stage `cp.async` Flattened `64x256` Exact `3x-FP16` Mega-Kernel (`61440 B` dynamic SMEM):
// - Zero padding waste across ANY `D` (spin-grouped flat rows: `ch0` then `ch1`)
// - `OutMode == 0`: write `a_tm`
// - `OutMode == 1`: write `a_tm` AND fused `a_d @ W_qa[d+1] -> q_tm_next` (`32` cols!)
// - `OutMode == 2`: write `a_spin_ec`
// - `OutMode == 3`: fused `a_d @ W_olr[ch] -> p_raw_tm` (ANY `N_olr` multiple of `128`, e.g. `128, 256`!)
constexpr std::size_t kFusedWaa3xFp16V2SmemBytes = 61440;
constexpr std::size_t kFusedWaaWo3xFp16V2SmemBytes = 98304;  // 64 KB sAtt + 32 KB 2-stage sB

template <bool UseNorm, int OutMode, bool HasWo = false>
__global__ __launch_bounds__(512, 1) void fused_waa_tanh_rmsnorm_3xfp16_v2_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t ns0,
    std::size_t tiles0,
    const __half* __restrict__ A_hi,
    const __half* __restrict__ A_lo,
    const float* __restrict__ scaleA,
    const __half* __restrict__ B_hi_T,
    const __half* __restrict__ B_lo_T,
    const float* __restrict__ scaleB,
    ConstDeviceJetView<float> hg_5p,
    const float* __restrict__ norm_scale,
    const float* __restrict__ tok_dt,
    const float* __restrict__ tok_yu,
    const float* __restrict__ tok_s_val,
    float* __restrict__ tok_gn2,
    float* __restrict__ tok_ly,
    float* __restrict__ tok_sum_quad,
    float* __restrict__ a_tm,
    float* __restrict__ a_spin_ec_out,
    const __half* __restrict__ W_ep0_hi,
    const __half* __restrict__ W_ep0_lo,
    const float* __restrict__ scaleW0,
    const __half* __restrict__ W_ep1_hi,
    const __half* __restrict__ W_ep1_lo,
    const float* __restrict__ scaleW1,
    int ep_cols,
    float* __restrict__ ep_out,
    const __half* __restrict__ Wo_hi_T = nullptr,
    const __half* __restrict__ Wo_lo_T = nullptr,
    const float* __restrict__ scaleWo = nullptr,
    bool read_res_from_A = false) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t ne32 = static_cast<uint32_t>(ne);
  const uint32_t D = 3u * ne32;
  const uint32_t n_pl = D + 2u;
  const bool is_ch1 = (static_cast<std::size_t>(blockIdx.x) >= tiles0);
  const uint32_t ns_ch = static_cast<uint32_t>(is_ch1 ? (ne - ns0) : ns0);
  const uint32_t s0_ch = static_cast<uint32_t>(is_ch1 ? ns0 : 0);
  const std::size_t ch_row_off = is_ch1 ? (B_c * ns0 * static_cast<std::size_t>(D)) : 0;
  const uint32_t M_ch = static_cast<uint32_t>(B_c) * ns_ch * D;
  const uint32_t local_bm = static_cast<uint32_t>(static_cast<std::size_t>(blockIdx.x) - (is_ch1 ? tiles0 : 0)) * 64u;
  if (local_bm >= M_ch)
    return;
  const std::size_t global_bm = ch_row_off + static_cast<std::size_t>(local_bm);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 2;  // 0..3 -> 16 rows
  const int wn = wid & 3;   // 0..3 -> 64 cols = 8 tiles

  const int gid = lane >> 2;
  const int tidg = lane & 3;
  const int r0_loc = wm * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const uint32_t u0 = local_bm + static_cast<uint32_t>(r0_loc);
  const uint32_t u1 = local_bm + static_cast<uint32_t>(r1_loc);
  const bool r0_ok = (u0 < M_ch);
  const bool r1_ok = (u1 < M_ch);

  const uint32_t tok_ch0 = r0_ok ? (u0 / D) : 0u;
  const uint32_t ec0 = r0_ok ? (u0 - tok_ch0 * D) : 0u;
  const uint32_t b0 = r0_ok ? (tok_ch0 / ns_ch) : 0u;
  const uint32_t il0 = r0_ok ? (tok_ch0 - b0 * ns_ch) : 0u;
  const uint32_t i0 = s0_ch + il0;
  const uint32_t tok0 = b0 * ne32 + i0;

  const uint32_t tok_ch1 = r1_ok ? (u1 / D) : 0u;
  const uint32_t ec1 = r1_ok ? (u1 - tok_ch1 * D) : 0u;
  const uint32_t b1 = r1_ok ? (tok_ch1 / ns_ch) : 0u;
  const uint32_t il1 = r1_ok ? (tok_ch1 - b1 * ns_ch) : 0u;
  const uint32_t i1 = s0_ch + il1;
  const uint32_t tok1 = b1 * ne32 + i1;

  float* a_tok0 = a_tm + tok0 * n_pl * 256;
  float* a_tok1 = a_tm + tok1 * n_pl * 256;
  constexpr float kInv2048 = 1.0f / 2048.0f;
  constexpr float kInvC = 1.0f / 256.0f;

  extern __shared__ unsigned char sm_raw[];
  __shared__ float s_scaleA_hold[HasWo ? 64 : 1];

  float chi[8][4], clo[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      chi[j][t] = 0.0f;
      clo[j][t] = 0.0f;
    }
  }

  const int a_idx = tid & 127;
  const int ar = a_idx >> 1;  // 0..63
  const int ac = a_idx & 1;   // 0..1
  const int a_swz = (ac ^ ((ar >> 2) & 1)) << 3;
  const bool a_ok = (local_bm + ar < M_ch);

  const int br = tid >> 1;  // 0..255
  const int bc = tid & 1;   // 0..1
  const int b_swz = (bc ^ ((br >> 2) & 1)) << 3;

  const int ldm_a_row = wm * 16 + (lane & 15);
  const int ldm_a_c = (lane >> 4);
  const int ldm_a_swz = (ldm_a_c ^ ((ldm_a_row >> 2) & 1)) << 3;
  const int ldm_b_sub = lane & 7;
  const int ldm_b_c = (lane >> 3) & 1;
  const int ldm_b_t = (lane >> 4) & 1;

  if constexpr (HasWo) {
    // Phase 0: Fused `O @ W_o + a_tm -> sAttHi/sAttLo` in SMEM (ZERO `A_hi/lo` or `a_tm` DRAM round-trip!)
    auto* sAhi = reinterpret_cast<__half(*)[64][16]>(sm_raw);
    auto* sAlo = reinterpret_cast<__half(*)[64][16]>(sm_raw + 3 * 2048);
    auto* sBhi = reinterpret_cast<__half(*)[256][16]>(sm_raw + 3 * 4096);
    auto* sBlo = reinterpret_cast<__half(*)[256][16]>(sm_raw + 3 * 4096 + 3 * 8192);
    auto load_stage_wo = [&](int ks, int st) {
      const int k0 = ks * 16;
      if (tid < 128) {
        const __half* src = a_ok ? (A_hi + (global_bm + ar) * 256 + k0 + (ac << 3)) : A_hi;
        cp_async_cg_16_z(&sAhi[st][ar][a_swz], src, a_ok);
      } else if (tid < 256) {
        const __half* src = a_ok ? (A_lo + (global_bm + ar) * 256 + k0 + (ac << 3)) : A_lo;
        cp_async_cg_16_z(&sAlo[st][ar][a_swz], src, a_ok);
      }
      cp_async_cg_16_z(&sBhi[st][br][b_swz], Wo_hi_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
      cp_async_cg_16_z(&sBlo[st][br][b_swz], Wo_lo_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
      cp_async_commit();
    };
    load_stage_wo(0, 0);
    load_stage_wo(1, 1);
#pragma unroll 1
    for (int ks = 0; ks < 16; ++ks) {
      const int st = ks % 3;
      if (ks < 15)
        cp_async_wait<1>();
      else
        cp_async_wait<0>();
      __syncthreads();
      if (ks + 2 < 16)
        load_stage_wo(ks + 2, (ks + 2) % 3);
      uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
      ldmatrix_x4(ah0, ah1, ah2, ah3, &sAhi[st][ldm_a_row][ldm_a_swz]);
      ldmatrix_x4(al0, al1, al2, al3, &sAlo[st][ldm_a_row][ldm_a_swz]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br_l = wn * 64 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
        const int bc_swz = (ldm_b_c ^ ((br_l >> 2) & 1)) << 3;
        uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
        ldmatrix_x4(bh0, bh1, bh2, bh3, &sBhi[st][br_l][bc_swz]);
        ldmatrix_x4(bl0, bl1, bl2, bl3, &sBlo[st][br_l][bc_swz]);
        const int j0 = np * 2, j1 = j0 + 1;
        mma_m16n8k16_f32_f16(chi[j0][0], chi[j0][1], chi[j0][2], chi[j0][3], ah0, ah1, ah2, ah3, bh0, bh1, chi[j0][0],
                             chi[j0][1], chi[j0][2], chi[j0][3]);
        mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], ah0, ah1, ah2, ah3, bl0, bl1, clo[j0][0],
                             clo[j0][1], clo[j0][2], clo[j0][3]);
        mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], al0, al1, al2, al3, bh0, bh1, clo[j0][0],
                             clo[j0][1], clo[j0][2], clo[j0][3]);
        mma_m16n8k16_f32_f16(chi[j1][0], chi[j1][1], chi[j1][2], chi[j1][3], ah0, ah1, ah2, ah3, bh2, bh3, chi[j1][0],
                             chi[j1][1], chi[j1][2], chi[j1][3]);
        mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], ah0, ah1, ah2, ah3, bl2, bl3, clo[j1][0],
                             clo[j1][1], clo[j1][2], clo[j1][3]);
        mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], al0, al1, al2, al3, bh2, bh3, clo[j1][0],
                             clo[j1][1], clo[j1][2], clo[j1][3]);
      }
    }
    __syncthreads();

    const float so0 = r0_ok ? __ldg(scaleA + global_bm + r0_loc) : 0.0f;
    const float so1 = r1_ok ? __ldg(scaleA + global_bm + r1_loc) : 0.0f;
    float mx0 = 0.0f, mx1 = 0.0f;
    bool bad0 = false, bad1 = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = wn * 64 + j * 8 + tidg * 2;
      const float swo0 = __ldg(scaleWo + c0);
      const float swo1 = __ldg(scaleWo + c0 + 1);
      if (r0_ok) {
        const float2 a0 = *reinterpret_cast<const float2*>(a_tok0 + (1 + ec0) * 256 + c0);
        const float v0x = fmaf(clo[j][0], kInv2048, chi[j][0]) * (so0 * swo0) + a0.x;
        const float v0y = fmaf(clo[j][1], kInv2048, chi[j][1]) * (so0 * swo1) + a0.y;
        chi[j][0] = v0x;
        chi[j][1] = v0y;
        if (!isfinite(v0x) || !isfinite(v0y))
          bad0 = true;
        else
          mx0 = fmaxf(mx0, fmaxf(fabsf(v0x), fabsf(v0y)));
      }
      if (r1_ok) {
        const float2 a1 = *reinterpret_cast<const float2*>(a_tok1 + (1 + ec1) * 256 + c0);
        const float v1x = fmaf(clo[j][2], kInv2048, chi[j][2]) * (so1 * swo0) + a1.x;
        const float v1y = fmaf(clo[j][3], kInv2048, chi[j][3]) * (so1 * swo1) + a1.y;
        chi[j][2] = v1x;
        chi[j][3] = v1y;
        if (!isfinite(v1x) || !isfinite(v1y))
          bad1 = true;
        else
          mx1 = fmaxf(mx1, fmaxf(fabsf(v1x), fabsf(v1y)));
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(detail_attn::kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(detail_attn::kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(detail_attn::kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(detail_attn::kFullMask, mx1, 2));
    int ibad0 = bad0 ? 1 : 0, ibad1 = bad1 ? 1 : 0;
    ibad0 |= __shfl_xor_sync(detail_attn::kFullMask, ibad0, 1);
    ibad0 |= __shfl_xor_sync(detail_attn::kFullMask, ibad0, 2);
    ibad1 |= __shfl_xor_sync(detail_attn::kFullMask, ibad1, 1);
    ibad1 |= __shfl_xor_sync(detail_attn::kFullMask, ibad1, 2);

    auto* red0_a = reinterpret_cast<float(*)[4]>(sm_raw + 65536);
    auto* red0_b = reinterpret_cast<int(*)[4]>(sm_raw + 65536 + 64 * 4 * sizeof(float));
    if (tidg == 0) {
      red0_a[r0_loc][wn] = mx0;
      red0_a[r1_loc][wn] = mx1;
      red0_b[r0_loc][wn] = ibad0;
      red0_b[r1_loc][wn] = ibad1;
    }
    __syncthreads();
    const float row_mx0 =
        fmaxf(fmaxf(red0_a[r0_loc][0], red0_a[r0_loc][1]), fmaxf(red0_a[r0_loc][2], red0_a[r0_loc][3]));
    const float row_mx1 =
        fmaxf(fmaxf(red0_a[r1_loc][0], red0_a[r1_loc][1]), fmaxf(red0_a[r1_loc][2], red0_a[r1_loc][3]));
    const bool any_bad0 = (red0_b[r0_loc][0] | red0_b[r0_loc][1] | red0_b[r0_loc][2] | red0_b[r0_loc][3]) != 0;
    const bool any_bad1 = (red0_b[r1_loc][0] | red0_b[r1_loc][1] | red0_b[r1_loc][2] | red0_b[r1_loc][3]) != 0;
    float sa0_f, inv_sa0, sa1_f, inv_sa1;
    exact_pow2_scale_f32_checked(row_mx0, any_bad0, sa0_f, inv_sa0);
    exact_pow2_scale_f32_checked(row_mx1, any_bad1, sa1_f, inv_sa1);
    if (wn == 0 && tidg == 0) {
      s_scaleA_hold[r0_loc] = sa0_f;
      s_scaleA_hold[r1_loc] = sa1_f;
    }
    auto* sAttHi = reinterpret_cast<__half(*)[256]>(sm_raw);
    auto* sAttLo = reinterpret_cast<__half(*)[256]>(sm_raw + 32768);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = wn * 64 + j * 8 + tidg * 2;
      const int ch8 = col >> 3;
      const int off = col & 7;
      const int swz0 = ((ch8 ^ (r0_loc & 3)) << 3) | off;
      const int swz1 = ((ch8 ^ (r1_loc & 3)) << 3) | off;
      __half h0, l0, h1, l1;
      if (r0_ok && !any_bad0) {
        split_f32_to_2xf16(chi[j][0], inv_sa0, h0, l0);
        split_f32_to_2xf16(chi[j][1], inv_sa0, h1, l1);
      } else {
        h0 = __float2half(0.0f);
        l0 = h0;
        h1 = h0;
        l1 = h0;
      }
      sAttHi[r0_loc][swz0] = h0;
      sAttHi[r0_loc][swz0 + 1] = h1;
      sAttLo[r0_loc][swz0] = l0;
      sAttLo[r0_loc][swz0 + 1] = l1;
      if (r1_ok && !any_bad1) {
        split_f32_to_2xf16(chi[j][2], inv_sa1, h0, l0);
        split_f32_to_2xf16(chi[j][3], inv_sa1, h1, l1);
      } else {
        h0 = __float2half(0.0f);
        l0 = h0;
        h1 = h0;
        l1 = h0;
      }
      sAttHi[r1_loc][swz1] = h0;
      sAttHi[r1_loc][swz1 + 1] = h1;
      sAttLo[r1_loc][swz1] = l0;
      sAttLo[r1_loc][swz1 + 1] = l1;
    }
    __syncthreads();

    // Phase 1 (`HasWo == true`): 2-stage `cp.async` `W_aa` directly from SMEM `sAttHi/sAttLo`!
#pragma unroll
    for (int j = 0; j < 8; ++j) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        chi[j][t] = 0.0f;
        clo[j][t] = 0.0f;
      }
    }
    auto* sBhi2 = reinterpret_cast<__half(*)[256][16]>(sm_raw + 65536);
    auto* sBlo2 = reinterpret_cast<__half(*)[256][16]>(sm_raw + 65536 + 2 * 8192);
    auto load_b2 = [&](int ks, int st) {
      const int k0 = ks * 16;
      cp_async_cg_16_z(&sBhi2[st][br][b_swz], B_hi_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
      cp_async_cg_16_z(&sBlo2[st][br][b_swz], B_lo_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
      cp_async_commit();
    };
    load_b2(0, 0);
#pragma unroll 1
    for (int ks = 0; ks < 16; ++ks) {
      const int st = ks & 1;
      cp_async_wait<0>();
      __syncthreads();
      if (ks + 1 < 16)
        load_b2(ks + 1, (ks + 1) & 1);
      const int att_swz = (((ks * 2) + ldm_a_c) ^ (ldm_a_row & 3)) << 3;
      uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
      ldmatrix_x4(ah0, ah1, ah2, ah3, &sAttHi[ldm_a_row][att_swz]);
      ldmatrix_x4(al0, al1, al2, al3, &sAttLo[ldm_a_row][att_swz]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br_l = wn * 64 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
        const int bc_swz = (ldm_b_c ^ ((br_l >> 2) & 1)) << 3;
        uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
        ldmatrix_x4(bh0, bh1, bh2, bh3, &sBhi2[st][br_l][bc_swz]);
        ldmatrix_x4(bl0, bl1, bl2, bl3, &sBlo2[st][br_l][bc_swz]);
        const int j0 = np * 2, j1 = j0 + 1;
        mma_m16n8k16_f32_f16(chi[j0][0], chi[j0][1], chi[j0][2], chi[j0][3], ah0, ah1, ah2, ah3, bh0, bh1, chi[j0][0],
                             chi[j0][1], chi[j0][2], chi[j0][3]);
        mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], ah0, ah1, ah2, ah3, bl0, bl1, clo[j0][0],
                             clo[j0][1], clo[j0][2], clo[j0][3]);
        mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], al0, al1, al2, al3, bh0, bh1, clo[j0][0],
                             clo[j0][1], clo[j0][2], clo[j0][3]);
        mma_m16n8k16_f32_f16(chi[j1][0], chi[j1][1], chi[j1][2], chi[j1][3], ah0, ah1, ah2, ah3, bh2, bh3, chi[j1][0],
                             chi[j1][1], chi[j1][2], chi[j1][3]);
        mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], ah0, ah1, ah2, ah3, bl2, bl3, clo[j1][0],
                             clo[j1][1], clo[j1][2], clo[j1][3]);
        mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], al0, al1, al2, al3, bh2, bh3, clo[j1][0],
                             clo[j1][1], clo[j1][2], clo[j1][3]);
      }
    }
    __syncthreads();
  } else {
    // Phase 1 layout: 3 stages x (Ahi[64][16] + Alo[64][16] + Bhi[256][16] + Blo[256][16]) = 61440 B
    auto* sAhi = reinterpret_cast<__half(*)[64][16]>(sm_raw);
    auto* sAlo = reinterpret_cast<__half(*)[64][16]>(sm_raw + 3 * 2048);
    auto* sBhi = reinterpret_cast<__half(*)[256][16]>(sm_raw + 3 * 4096);
    auto* sBlo = reinterpret_cast<__half(*)[256][16]>(sm_raw + 3 * 4096 + 3 * 8192);

    auto load_stage = [&](int ks, int st) {
      const int k0 = ks * 16;
      if (tid < 128) {
        const __half* src = a_ok ? (A_hi + (global_bm + ar) * 256 + k0 + (ac << 3)) : A_hi;
        cp_async_cg_16_z(&sAhi[st][ar][a_swz], src, a_ok);
      } else if (tid < 256) {
        const __half* src = a_ok ? (A_lo + (global_bm + ar) * 256 + k0 + (ac << 3)) : A_lo;
        cp_async_cg_16_z(&sAlo[st][ar][a_swz], src, a_ok);
      }
      cp_async_cg_16_z(&sBhi[st][br][b_swz], B_hi_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
      cp_async_cg_16_z(&sBlo[st][br][b_swz], B_lo_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
      cp_async_commit();
    };

    load_stage(0, 0);
    load_stage(1, 1);

#pragma unroll 1
    for (int ks = 0; ks < 16; ++ks) {
      const int st = ks % 3;
      if (ks < 15)
        cp_async_wait<1>();
      else
        cp_async_wait<0>();
      __syncthreads();
      if (ks + 2 < 16)
        load_stage(ks + 2, (ks + 2) % 3);

      uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
      ldmatrix_x4(ah0, ah1, ah2, ah3, &sAhi[st][ldm_a_row][ldm_a_swz]);
      ldmatrix_x4(al0, al1, al2, al3, &sAlo[st][ldm_a_row][ldm_a_swz]);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int br_l = wn * 64 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
        const int bc_swz = (ldm_b_c ^ ((br_l >> 2) & 1)) << 3;
        uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
        ldmatrix_x4(bh0, bh1, bh2, bh3, &sBhi[st][br_l][bc_swz]);
        ldmatrix_x4(bl0, bl1, bl2, bl3, &sBlo[st][br_l][bc_swz]);
        const int j0 = np * 2, j1 = j0 + 1;
        mma_m16n8k16_f32_f16(chi[j0][0], chi[j0][1], chi[j0][2], chi[j0][3], ah0, ah1, ah2, ah3, bh0, bh1, chi[j0][0],
                             chi[j0][1], chi[j0][2], chi[j0][3]);
        mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], ah0, ah1, ah2, ah3, bl0, bl1, clo[j0][0],
                             clo[j0][1], clo[j0][2], clo[j0][3]);
        mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], al0, al1, al2, al3, bh0, bh1, clo[j0][0],
                             clo[j0][1], clo[j0][2], clo[j0][3]);
        mma_m16n8k16_f32_f16(chi[j1][0], chi[j1][1], chi[j1][2], chi[j1][3], ah0, ah1, ah2, ah3, bh2, bh3, chi[j1][0],
                             chi[j1][1], chi[j1][2], chi[j1][3]);
        mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], ah0, ah1, ah2, ah3, bl2, bl3, clo[j1][0],
                             clo[j1][1], clo[j1][2], clo[j1][3]);
        mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], al0, al1, al2, al3, bh2, bh3, clo[j1][0],
                             clo[j1][1], clo[j1][2], clo[j1][3]);
      }
    }
    __syncthreads();  // Done with Phase 1 SMEM!
  }

  // Phase 2: Fused `hg_5p + tanh_res + RMSNorm` directly in registers (32-bit index math -> 0 spills!)
  const uint32_t tok_ref = __shfl_sync(detail_attn::kFullMask, tok0, 0);
  const bool same_tok_warp =
      (__all_sync(detail_attn::kFullMask, r0_ok && r1_ok && (tok0 == tok_ref) && (tok1 == tok_ref)) != 0);

  const bool r0_self = r0_ok && (ec0 >= i0 * 3u) && (ec0 < i0 * 3u + 3u);
  const bool r1_self = r1_ok && (ec1 >= i1 * 3u) && (ec1 < i1 * 3u + 3u);
  const uint32_t c0_self = r0_self ? (ec0 - i0 * 3u) : 0u;
  const uint32_t c1_self = r1_self ? (ec1 - i1 * 3u) : 0u;

  const float sa0 = r0_ok ? (HasWo ? s_scaleA_hold[r0_loc] : __ldg(scaleA + global_bm + r0_loc)) : 0.0f;
  const float sa1 = r1_ok ? (HasWo ? s_scaleA_hold[r1_loc] : __ldg(scaleA + global_bm + r1_loc)) : 0.0f;
  const float s_val0 = r0_ok ? __ldg(tok_s_val + tok0) : 1.0f;
  const float s_val1 = r1_ok ? __ldg(tok_s_val + tok1) : 1.0f;
  const float s2_0 = s_val0 * s_val0;
  const float s2_1 = s_val1 * s_val1;

  const float* dt0_tok = tok_dt + tok0 * 256;
  const float* dt1_tok = tok_dt + tok1 * 256;
  const float* yu0_tok = tok_yu + tok0 * 256;
  const float* yu1_tok = tok_yu + tok1 * 256;
  auto* sAttHi_p2 = reinterpret_cast<const __half(*)[256]>(sm_raw);
  auto* sAttLo_p2 = reinterpret_cast<const __half(*)[256]>(sm_raw + 32768);

  float al0_loc = 0.0f, q0_loc = 0.0f;
  float al1_loc = 0.0f, q1_loc = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c0 = wn * 64 + j * 8 + tidg * 2;
    const float sb0 = __ldg(scaleB + c0);
    const float sb1 = __ldg(scaleB + c0 + 1);

    float gn2_x = 0.0f, gn2_y = 0.0f;
    if (r0_ok) {
      float h0x = fmaf(clo[j][0], kInv2048, chi[j][0]) * (sa0 * sb0);
      float h0y = fmaf(clo[j][1], kInv2048, chi[j][1]) * (sa0 * sb1);
      if (r0_self) {
        const float2 hg = *reinterpret_cast<const float2*>(hg_5p.grad_ptr(b0, c0_self) + i0 * 256 + c0);
        h0x += hg.x;
        h0y += hg.y;
      }
      if (same_tok_warp) {
        gn2_x += h0x * h0x;
        gn2_y += h0y * h0y;
      } else {
        atomicAdd(tok_gn2 + tok0 * 256 + c0, h0x * h0x);
        atomicAdd(tok_gn2 + tok0 * 256 + c0 + 1, h0y * h0y);
      }
      const float2 dt_v = *reinterpret_cast<const float2*>(dt0_tok + c0);
      float a0x, a0y;
      if constexpr (HasWo) {
        const int swz0 = (((c0 >> 3) ^ (r0_loc & 3)) << 3) | (c0 & 7);
        a0x = fmaf(__half2float(sAttLo_p2[r0_loc][swz0]), kInv2048, __half2float(sAttHi_p2[r0_loc][swz0])) * sa0;
        a0y =
            fmaf(__half2float(sAttLo_p2[r0_loc][swz0 + 1]), kInv2048, __half2float(sAttHi_p2[r0_loc][swz0 + 1])) * sa0;
      } else if (read_res_from_A) {
        const float2 hf =
            __half22float2(__ldg(reinterpret_cast<const __half2*>(A_hi + (global_bm + r0_loc) * 256 + c0)));
        const float2 lf =
            __half22float2(__ldg(reinterpret_cast<const __half2*>(A_lo + (global_bm + r0_loc) * 256 + c0)));
        a0x = fmaf(lf.x, kInv2048, hf.x) * sa0;
        a0y = fmaf(lf.y, kInv2048, hf.y) * sa0;
      } else {
        const float2 a0 = *reinterpret_cast<const float2*>(a_tok0 + (1 + ec0) * 256 + c0);
        a0x = a0.x;
        a0y = a0.y;
      }
      const float g0x = fmaf(dt_v.x, h0x, a0x);
      const float g0y = fmaf(dt_v.y, h0y, a0y);
      chi[j][0] = g0x;
      chi[j][1] = g0y;
      if constexpr (UseNorm) {
        const float2 yu_v = *reinterpret_cast<const float2*>(yu0_tok + c0);
        al0_loc = fmaf(yu_v.x, g0x, fmaf(yu_v.y, g0y, al0_loc));
        q0_loc = fmaf(g0x, g0x, fmaf(g0y, g0y, q0_loc));
      }
    }
    if (r1_ok) {
      float h1x = fmaf(clo[j][2], kInv2048, chi[j][2]) * (sa1 * sb0);
      float h1y = fmaf(clo[j][3], kInv2048, chi[j][3]) * (sa1 * sb1);
      if (r1_self) {
        const float2 hg = *reinterpret_cast<const float2*>(hg_5p.grad_ptr(b1, c1_self) + i1 * 256 + c0);
        h1x += hg.x;
        h1y += hg.y;
      }
      if (same_tok_warp) {
        gn2_x += h1x * h1x;
        gn2_y += h1y * h1y;
      } else {
        atomicAdd(tok_gn2 + tok1 * 256 + c0, h1x * h1x);
        atomicAdd(tok_gn2 + tok1 * 256 + c0 + 1, h1y * h1y);
      }
      const float2 dt_v = *reinterpret_cast<const float2*>(dt1_tok + c0);
      float a1x, a1y;
      if constexpr (HasWo) {
        const int swz1 = (((c0 >> 3) ^ (r1_loc & 3)) << 3) | (c0 & 7);
        a1x = fmaf(__half2float(sAttLo_p2[r1_loc][swz1]), kInv2048, __half2float(sAttHi_p2[r1_loc][swz1])) * sa1;
        a1y =
            fmaf(__half2float(sAttLo_p2[r1_loc][swz1 + 1]), kInv2048, __half2float(sAttHi_p2[r1_loc][swz1 + 1])) * sa1;
      } else if (read_res_from_A) {
        const float2 hf =
            __half22float2(__ldg(reinterpret_cast<const __half2*>(A_hi + (global_bm + r1_loc) * 256 + c0)));
        const float2 lf =
            __half22float2(__ldg(reinterpret_cast<const __half2*>(A_lo + (global_bm + r1_loc) * 256 + c0)));
        a1x = fmaf(lf.x, kInv2048, hf.x) * sa1;
        a1y = fmaf(lf.y, kInv2048, hf.y) * sa1;
      } else {
        const float2 a1 = *reinterpret_cast<const float2*>(a_tok1 + (1 + ec1) * 256 + c0);
        a1x = a1.x;
        a1y = a1.y;
      }
      const float g1x = fmaf(dt_v.x, h1x, a1x);
      const float g1y = fmaf(dt_v.y, h1y, a1y);
      chi[j][2] = g1x;
      chi[j][3] = g1y;
      if constexpr (UseNorm) {
        const float2 yu_v = *reinterpret_cast<const float2*>(yu1_tok + c0);
        al1_loc = fmaf(yu_v.x, g1x, fmaf(yu_v.y, g1y, al1_loc));
        q1_loc = fmaf(g1x, g1x, fmaf(g1y, g1y, q1_loc));
      }
    }
    if (same_tok_warp) {
      gn2_x += __shfl_xor_sync(detail_attn::kFullMask, gn2_x, 4);
      gn2_x += __shfl_xor_sync(detail_attn::kFullMask, gn2_x, 8);
      gn2_x += __shfl_xor_sync(detail_attn::kFullMask, gn2_x, 16);
      gn2_y += __shfl_xor_sync(detail_attn::kFullMask, gn2_y, 4);
      gn2_y += __shfl_xor_sync(detail_attn::kFullMask, gn2_y, 8);
      gn2_y += __shfl_xor_sync(detail_attn::kFullMask, gn2_y, 16);
      if (gid == 0) {
        atomicAdd(tok_gn2 + tok_ref * 256 + c0, gn2_x);
        atomicAdd(tok_gn2 + tok_ref * 256 + c0 + 1, gn2_y);
      }
    }
  }

  constexpr std::size_t kRedOff = HasWo ? 65536 : 0;
  auto* red_a = reinterpret_cast<float(*)[4]>(sm_raw + kRedOff);
  auto* red_q = reinterpret_cast<float(*)[4]>(sm_raw + kRedOff + 64 * 4 * sizeof(float));
  if constexpr (UseNorm) {
    al0_loc += __shfl_xor_sync(detail_attn::kFullMask, al0_loc, 1);
    al0_loc += __shfl_xor_sync(detail_attn::kFullMask, al0_loc, 2);
    q0_loc += __shfl_xor_sync(detail_attn::kFullMask, q0_loc, 1);
    q0_loc += __shfl_xor_sync(detail_attn::kFullMask, q0_loc, 2);
    al1_loc += __shfl_xor_sync(detail_attn::kFullMask, al1_loc, 1);
    al1_loc += __shfl_xor_sync(detail_attn::kFullMask, al1_loc, 2);
    q1_loc += __shfl_xor_sync(detail_attn::kFullMask, q1_loc, 1);
    q1_loc += __shfl_xor_sync(detail_attn::kFullMask, q1_loc, 2);
    if (tidg == 0) {
      red_a[r0_loc][wn] = al0_loc;
      red_q[r0_loc][wn] = q0_loc;
      red_a[r1_loc][wn] = al1_loc;
      red_q[r1_loc][wn] = q1_loc;
    }
    __syncthreads();

    const float alpha0 = ((red_a[r0_loc][0] + red_a[r0_loc][1]) + (red_a[r0_loc][2] + red_a[r0_loc][3])) * kInvC;
    const float g2_0 = ((red_q[r0_loc][0] + red_q[r0_loc][1]) + (red_q[r0_loc][2] + red_q[r0_loc][3])) * kInvC;
    const float alpha1 = ((red_a[r1_loc][0] + red_a[r1_loc][1]) + (red_a[r1_loc][2] + red_a[r1_loc][3])) * kInvC;
    const float g2_1 = ((red_q[r1_loc][0] + red_q[r1_loc][1]) + (red_q[r1_loc][2] + red_q[r1_loc][3])) * kInvC;

    if (wn == 0) {
      if (same_tok_warp) {
        float sq = 0.0f;
        if (tidg == 0) {
          sq += (3.0f * alpha0 * alpha0 - g2_0) + (3.0f * alpha1 * alpha1 - g2_1);
        }
        sq = detail_attn::warp_sum_af<float>(sq);
        if (lane == 0)
          atomicAdd(tok_sum_quad + tok_ref, sq);
      } else if (tidg == 0) {
        if (r0_ok)
          atomicAdd(tok_sum_quad + tok0, 3.0f * alpha0 * alpha0 - g2_0);
        if (r1_ok)
          atomicAdd(tok_sum_quad + tok1, 3.0f * alpha1 * alpha1 - g2_1);
      }
    }

    const float n2a0 = -2.0f * s2_0 * alpha0;
    const float n2a1 = -2.0f * s2_1 * alpha1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = wn * 64 + j * 8 + tidg * 2;
      const float sc0 = (norm_scale != nullptr) ? __ldg(norm_scale + c0) : 1.0f;
      const float sc1 = (norm_scale != nullptr) ? __ldg(norm_scale + c0 + 1) : 1.0f;
      float ly_x = 0.0f, ly_y = 0.0f;
      if (r0_ok) {
        const float2 yu_v = *reinterpret_cast<const float2*>(yu0_tok + c0);
        const float g0x = chi[j][0], g0y = chi[j][1];
        if (same_tok_warp) {
          ly_x = fmaf(n2a0, g0x, ly_x);
          ly_y = fmaf(n2a0, g0y, ly_y);
        } else {
          atomicAdd(tok_ly + tok0 * 256 + c0, n2a0 * g0x);
          atomicAdd(tok_ly + tok0 * 256 + c0 + 1, n2a0 * g0y);
        }
        chi[j][0] = (sc0 * s_val0) * (g0x - yu_v.x * alpha0);
        chi[j][1] = (sc1 * s_val0) * (g0y - yu_v.y * alpha0);
      }
      if (r1_ok) {
        const float2 yu_v = *reinterpret_cast<const float2*>(yu1_tok + c0);
        const float g1x = chi[j][2], g1y = chi[j][3];
        if (same_tok_warp) {
          ly_x = fmaf(n2a1, g1x, ly_x);
          ly_y = fmaf(n2a1, g1y, ly_y);
        } else {
          atomicAdd(tok_ly + tok1 * 256 + c0, n2a1 * g1x);
          atomicAdd(tok_ly + tok1 * 256 + c0 + 1, n2a1 * g1y);
        }
        chi[j][2] = (sc0 * s_val1) * (g1x - yu_v.x * alpha1);
        chi[j][3] = (sc1 * s_val1) * (g1y - yu_v.y * alpha1);
      }
      if (same_tok_warp) {
        ly_x += __shfl_xor_sync(detail_attn::kFullMask, ly_x, 4);
        ly_x += __shfl_xor_sync(detail_attn::kFullMask, ly_x, 8);
        ly_x += __shfl_xor_sync(detail_attn::kFullMask, ly_x, 16);
        ly_y += __shfl_xor_sync(detail_attn::kFullMask, ly_y, 4);
        ly_y += __shfl_xor_sync(detail_attn::kFullMask, ly_y, 8);
        ly_y += __shfl_xor_sync(detail_attn::kFullMask, ly_y, 16);
        if (gid == 0) {
          atomicAdd(tok_ly + tok_ref * 256 + c0, ly_x);
          atomicAdd(tok_ly + tok_ref * 256 + c0 + 1, ly_y);
        }
      }
    }
  }

  // Phase 3: Output / Fused `W_qa` (`OutMode == 1`) / Fused `W_olr` (`OutMode == 3`) / Fused `W_va` (`OutMode == 4`)
  if constexpr (OutMode == 0 || OutMode == 1 || OutMode == 4) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = wn * 64 + j * 8 + tidg * 2;
      if (r0_ok) {
        *reinterpret_cast<float2*>(a_tok0 + (1 + ec0) * 256 + c0) = make_float2(chi[j][0], chi[j][1]);
      }
      if (r1_ok) {
        *reinterpret_cast<float2*>(a_tok1 + (1 + ec1) * 256 + c0) = make_float2(chi[j][2], chi[j][3]);
      }
    }
  } else if constexpr (OutMode == 2) {
    float* dst_ch = a_spin_ec_out + (is_ch1 ? (ns0 * B_c * n_pl * 256) : 0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c0 = wn * 64 + j * 8 + tidg * 2;
      if (r0_ok) {
        *reinterpret_cast<float2*>(dst_ch + ((b0 * n_pl + (1 + ec0)) * ns_ch + il0) * 256 + c0) =
            make_float2(chi[j][0], chi[j][1]);
      }
      if (r1_ok) {
        *reinterpret_cast<float2*>(dst_ch + ((b1 * n_pl + (1 + ec1)) * ns_ch + il1) * 256 + c0) =
            make_float2(chi[j][2], chi[j][3]);
      }
    }
  }

  if constexpr (OutMode == 1 || OutMode == 3 || OutMode == 4) {
    __shared__ float s_scaleY_hold[64];
    float mx0 = 0.0f, mx1 = 0.0f;
    bool bad0 = false, bad1 = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (r0_ok) {
        if (!isfinite(chi[j][0]) || !isfinite(chi[j][1]))
          bad0 = true;
        else
          mx0 = fmaxf(mx0, fmaxf(fabsf(chi[j][0]), fabsf(chi[j][1])));
      }
      if (r1_ok) {
        if (!isfinite(chi[j][2]) || !isfinite(chi[j][3]))
          bad1 = true;
        else
          mx1 = fmaxf(mx1, fmaxf(fabsf(chi[j][2]), fabsf(chi[j][3])));
      }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(detail_attn::kFullMask, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(detail_attn::kFullMask, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(detail_attn::kFullMask, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(detail_attn::kFullMask, mx1, 2));
    int ibad0 = bad0 ? 1 : 0, ibad1 = bad1 ? 1 : 0;
    ibad0 |= __shfl_xor_sync(detail_attn::kFullMask, ibad0, 1);
    ibad0 |= __shfl_xor_sync(detail_attn::kFullMask, ibad0, 2);
    ibad1 |= __shfl_xor_sync(detail_attn::kFullMask, ibad1, 1);
    ibad1 |= __shfl_xor_sync(detail_attn::kFullMask, ibad1, 2);
    __syncthreads();
    auto* red_b = reinterpret_cast<int(*)[4]>(sm_raw + kRedOff + 64 * 4 * sizeof(float));
    if (tidg == 0) {
      red_a[r0_loc][wn] = mx0;
      red_a[r1_loc][wn] = mx1;
      red_b[r0_loc][wn] = ibad0;
      red_b[r1_loc][wn] = ibad1;
    }
    __syncthreads();
    const float row_mx0 = fmaxf(fmaxf(red_a[r0_loc][0], red_a[r0_loc][1]), fmaxf(red_a[r0_loc][2], red_a[r0_loc][3]));
    const float row_mx1 = fmaxf(fmaxf(red_a[r1_loc][0], red_a[r1_loc][1]), fmaxf(red_a[r1_loc][2], red_a[r1_loc][3]));
    const bool any_bad0 = (red_b[r0_loc][0] | red_b[r0_loc][1] | red_b[r0_loc][2] | red_b[r0_loc][3]) != 0;
    const bool any_bad1 = (red_b[r1_loc][0] | red_b[r1_loc][1] | red_b[r1_loc][2] | red_b[r1_loc][3]) != 0;
    float sy0, inv_sy0, sy1, inv_sy1;
    exact_pow2_scale_f32_checked(row_mx0, any_bad0, sy0, inv_sy0);
    exact_pow2_scale_f32_checked(row_mx1, any_bad1, sy1, inv_sy1);
    if (wn == 0 && tidg == 0) {
      s_scaleY_hold[r0_loc] = sy0;
      s_scaleY_hold[r1_loc] = sy1;
    }

    auto* sYhi = reinterpret_cast<__half(*)[256]>(sm_raw);
    auto* sYlo = reinterpret_cast<__half(*)[256]>(sm_raw + 16384);

    if (OutMode == 1 || (OutMode == 3 && ep_cols == 64)) {
      // Project the live derivative tile directly to Q or the spin-resolved low-rank orbitals.
      constexpr int cols = OutMode == 1 ? 32 : 64;
      auto* sWhi = reinterpret_cast<__half(*)[cols][16]>(sm_raw + 32768);
      auto* sWlo = reinterpret_cast<__half(*)[cols][16]>(sm_raw + 32768 + 3 * cols * 32);
      const bool second = OutMode == 3 && is_ch1;
      const __half* W_hi = second ? W_ep1_hi : W_ep0_hi;
      const __half* W_lo = second ? W_ep1_lo : W_ep0_lo;
      const float* scW = second ? scaleW1 : scaleW0;
      const int m_w = wid / (cols / 8);
      const int n_w = wid % (cols / 8);
      const int ldm_y_row = m_w * 16 + (lane & 15);
      const int ldm_y_c16 = (lane >> 4);
      const int wr_q = (tid % (2 * cols)) >> 1;
      const int wc_q = tid & 1;
      const int w_swz_q = (wc_q ^ ((wr_q >> 2) & 1)) << 3;

      auto load_wq = [&](int ks, int st) {
        const int k0 = ks * 16;
        if (tid < 2 * cols) {
          cp_async_cg_16_z(&sWhi[st][wr_q][w_swz_q], W_hi + static_cast<std::size_t>(wr_q) * 256 + k0 + (wc_q << 3),
                           true);
        } else if (tid < 4 * cols) {
          cp_async_cg_16_z(&sWlo[st][wr_q][w_swz_q], W_lo + static_cast<std::size_t>(wr_q) * 256 + k0 + (wc_q << 3),
                           true);
        }
        cp_async_commit();
      };

#pragma unroll 1
      for (int half_id = 0; half_id < 2; ++half_id) {
        __syncthreads();
        if ((wm >> 1) == half_id) {
          const int r0_sub = (wm & 1) * 16 + gid;
          const int r1_sub = r0_sub + 8;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col = wn * 64 + j * 8 + tidg * 2;
            const int ch8 = col >> 3;
            const int off = col & 7;
            const int swz0 = ((ch8 ^ (r0_sub & 3)) << 3) | off;
            const int swz1 = ((ch8 ^ (r1_sub & 3)) << 3) | off;
            __half h0, l0, h1, l1;
            if (r0_ok && !any_bad0) {
              split_f32_to_2xf16(chi[j][0], inv_sy0, h0, l0);
              split_f32_to_2xf16(chi[j][1], inv_sy0, h1, l1);
            } else {
              h0 = __float2half(0.0f);
              l0 = h0;
              h1 = h0;
              l1 = h0;
            }
            sYhi[r0_sub][swz0] = h0;
            sYhi[r0_sub][swz0 + 1] = h1;
            sYlo[r0_sub][swz0] = l0;
            sYlo[r0_sub][swz0 + 1] = l1;
            if (r1_ok && !any_bad1) {
              split_f32_to_2xf16(chi[j][2], inv_sy1, h0, l0);
              split_f32_to_2xf16(chi[j][3], inv_sy1, h1, l1);
            } else {
              h0 = __float2half(0.0f);
              l0 = h0;
              h1 = h0;
              l1 = h0;
            }
            sYhi[r1_sub][swz1] = h0;
            sYhi[r1_sub][swz1 + 1] = h1;
            sYlo[r1_sub][swz1] = l0;
            sYlo[r1_sub][swz1 + 1] = l1;
          }
        }
        load_wq(0, 0);
        load_wq(1, 1);

        float phi[4] = {}, plo[4] = {};
#pragma unroll 1
        for (int ks = 0; ks < 16; ++ks) {
          const int st = ks % 3;
          if (ks < 15)
            cp_async_wait<1>();
          else
            cp_async_wait<0>();
          __syncthreads();
          if (ks + 2 < 16)
            load_wq(ks + 2, (ks + 2) % 3);
          if (wid < cols / 4) {
            const int yc_swz = (((ks * 2) + ldm_y_c16) ^ (ldm_y_row & 3)) << 3;
            uint32_t yh0, yh1, yh2, yh3, yl0, yl1, yl2, yl3;
            ldmatrix_x4(yh0, yh1, yh2, yh3, &sYhi[ldm_y_row][yc_swz]);
            ldmatrix_x4(yl0, yl1, yl2, yl3, &sYlo[ldm_y_row][yc_swz]);
            const int br_w = n_w * 8 + ldm_b_sub;
            const int swz_w = (ldm_b_c ^ ((br_w >> 2) & 1)) << 3;
            uint32_t wh0, wh1, wl0, wl1;
            ldmatrix_x2(wh0, wh1, &sWhi[st][br_w][swz_w]);
            ldmatrix_x2(wl0, wl1, &sWlo[st][br_w][swz_w]);
            mma_m16n8k16_f32_f16(phi[0], phi[1], phi[2], phi[3], yh0, yh1, yh2, yh3, wh0, wh1, phi[0], phi[1], phi[2],
                                 phi[3]);
            mma_m16n8k16_f32_f16(plo[0], plo[1], plo[2], plo[3], yh0, yh1, yh2, yh3, wl0, wl1, plo[0], plo[1], plo[2],
                                 plo[3]);
            mma_m16n8k16_f32_f16(plo[0], plo[1], plo[2], plo[3], yl0, yl1, yl2, yl3, wh0, wh1, plo[0], plo[1], plo[2],
                                 plo[3]);
          }
        }
        if (wid < cols / 4) {
          const int pr0_sub = m_w * 16 + gid;
          const int pr1_sub = pr0_sub + 8;
          const uint32_t pu0 = local_bm + static_cast<uint32_t>(half_id * 32 + pr0_sub);
          const uint32_t pu1 = local_bm + static_cast<uint32_t>(half_id * 32 + pr1_sub);
          const float psy0 = s_scaleY_hold[half_id * 32 + pr0_sub];
          const float psy1 = s_scaleY_hold[half_id * 32 + pr1_sub];
          const int pcol = n_w * 8 + tidg * 2;
          const float sw0 = __ldg(scW + pcol);
          const float sw1 = __ldg(scW + pcol + 1);
          if (pu0 < M_ch) {
            const uint32_t pt = pu0 / D, pec = pu0 - pt * D;
            const uint32_t pb = pt / ns_ch, pil = pt - pb * ns_ch;
            const std::size_t row = OutMode == 1 ? (static_cast<std::size_t>(pb) * ne + s0_ch + pil) * n_pl + 1u + pec
                                                 : (s0_ch * B_c + pb * ns_ch) * n_pl + (1u + pec) * ns_ch + pil;
            float* dst0 = ep_out + row * cols + pcol;
            *reinterpret_cast<float2*>(dst0) = make_float2(fmaf(plo[0], kInv2048, phi[0]) * (psy0 * sw0),
                                                           fmaf(plo[1], kInv2048, phi[1]) * (psy0 * sw1));
          }
          if (pu1 < M_ch) {
            const uint32_t pt = pu1 / D, pec = pu1 - pt * D;
            const uint32_t pb = pt / ns_ch, pil = pt - pb * ns_ch;
            const std::size_t row = OutMode == 1 ? (static_cast<std::size_t>(pb) * ne + s0_ch + pil) * n_pl + 1u + pec
                                                 : (s0_ch * B_c + pb * ns_ch) * n_pl + (1u + pec) * ns_ch + pil;
            float* dst1 = ep_out + row * cols + pcol;
            *reinterpret_cast<float2*>(dst1) = make_float2(fmaf(plo[2], kInv2048, phi[2]) * (psy1 * sw0),
                                                           fmaf(plo[3], kInv2048, phi[3]) * (psy1 * sw1));
          }
        }
      }
    } else {
      // `OutMode == 3`: Fused `W_olr[ch]` (`ep_cols` multiple of `128`, spin-ec layout)
      // `OutMode == 4`: Fused `W_va[d+1]` (`ep_cols == 256`, shared weight, token-major `v_a_tm`)
      auto* sWhi = reinterpret_cast<__half(*)[128][16]>(sm_raw + 32768);
      auto* sWlo = reinterpret_cast<__half(*)[128][16]>(sm_raw + 32768 + 3 * 4096);
      const __half* W_hi = (OutMode == 3 && is_ch1) ? W_ep1_hi : W_ep0_hi;
      const __half* W_lo = (OutMode == 3 && is_ch1) ? W_ep1_lo : W_ep0_lo;
      const float* scW = (OutMode == 3 && is_ch1) ? scaleW1 : scaleW0;
      float* p_ch =
          (OutMode == 3) ? (ep_out + (is_ch1 ? (ns0 * B_c * n_pl * static_cast<std::size_t>(ep_cols)) : 0)) : ep_out;

      const int m_w = wid >> 3;  // 0..1 -> 16 rows
      const int n_w = wid & 7;   // 0..7 -> 16 cols
      const int ldm_y_row = m_w * 16 + (lane & 15);
      const int ldm_y_c16 = (lane >> 4);
      const int wr_o = (tid & 255) >> 1;  // 0..127
      const int wc_o = tid & 1;
      const int w_swz_o = (wc_o ^ ((wr_o >> 2) & 1)) << 3;

#pragma unroll 1
      for (int half_id = 0; half_id < 2; ++half_id) {
        __syncthreads();
        if ((wm >> 1) == half_id) {
          const int r0_sub = (wm & 1) * 16 + gid;
          const int r1_sub = r0_sub + 8;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int col = wn * 64 + j * 8 + tidg * 2;
            const int ch8 = col >> 3;
            const int off = col & 7;
            const int swz0 = ((ch8 ^ (r0_sub & 3)) << 3) | off;
            const int swz1 = ((ch8 ^ (r1_sub & 3)) << 3) | off;
            __half h0, l0, h1, l1;
            if (r0_ok && !any_bad0) {
              split_f32_to_2xf16(chi[j][0], inv_sy0, h0, l0);
              split_f32_to_2xf16(chi[j][1], inv_sy0, h1, l1);
            } else {
              h0 = __float2half(0.0f);
              l0 = h0;
              h1 = h0;
              l1 = h0;
            }
            sYhi[r0_sub][swz0] = h0;
            sYhi[r0_sub][swz0 + 1] = h1;
            sYlo[r0_sub][swz0] = l0;
            sYlo[r0_sub][swz0 + 1] = l1;
            if (r1_ok && !any_bad1) {
              split_f32_to_2xf16(chi[j][2], inv_sy1, h0, l0);
              split_f32_to_2xf16(chi[j][3], inv_sy1, h1, l1);
            } else {
              h0 = __float2half(0.0f);
              l0 = h0;
              h1 = h0;
              l1 = h0;
            }
            sYhi[r1_sub][swz1] = h0;
            sYhi[r1_sub][swz1 + 1] = h1;
            sYlo[r1_sub][swz1] = l0;
            sYlo[r1_sub][swz1 + 1] = l1;
          }
        }

        const int pr0_sub = m_w * 16 + gid;
        const int pr1_sub = pr0_sub + 8;
        const uint32_t pu0 = local_bm + static_cast<uint32_t>(half_id * 32 + pr0_sub);
        const uint32_t pu1 = local_bm + static_cast<uint32_t>(half_id * 32 + pr1_sub);
        const bool pu0_ok = (pu0 < M_ch);
        const bool pu1_ok = (pu1 < M_ch);
        const uint32_t pt0 = pu0_ok ? (pu0 / D) : 0u, pec0 = pu0_ok ? (pu0 - pt0 * D) : 0u;
        const uint32_t pb0 = pu0_ok ? (pt0 / ns_ch) : 0u, pil0 = pu0_ok ? (pt0 - pb0 * ns_ch) : 0u;
        const uint32_t pt1 = pu1_ok ? (pu1 / D) : 0u, pec1 = pu1_ok ? (pu1 - pt1 * D) : 0u;
        const uint32_t pb1 = pu1_ok ? (pt1 / ns_ch) : 0u, pil1 = pu1_ok ? (pt1 - pb1 * ns_ch) : 0u;
        const float psy0 = s_scaleY_hold[half_id * 32 + pr0_sub];
        const float psy1 = s_scaleY_hold[half_id * 32 + pr1_sub];

#pragma unroll 1
        for (int n0 = 0; n0 < ep_cols; n0 += 128) {
          if (n0 > 0)
            __syncthreads();
          auto load_wo = [&](int ks, int st) {
            const int k0 = ks * 16;
            if (tid < 256) {
              cp_async_cg_16_z(&sWhi[st][wr_o][w_swz_o],
                               W_hi + static_cast<std::size_t>(n0 + wr_o) * 256 + k0 + (wc_o << 3), true);
            } else {
              cp_async_cg_16_z(&sWlo[st][wr_o][w_swz_o],
                               W_lo + static_cast<std::size_t>(n0 + wr_o) * 256 + k0 + (wc_o << 3), true);
            }
            cp_async_commit();
          };
          load_wo(0, 0);
          load_wo(1, 1);

          float phi[2][4] = {}, plo[2][4] = {};
#pragma unroll 1
          for (int ks = 0; ks < 16; ++ks) {
            const int st = ks % 3;
            if (ks < 15)
              cp_async_wait<1>();
            else
              cp_async_wait<0>();
            __syncthreads();
            if (ks + 2 < 16)
              load_wo(ks + 2, (ks + 2) % 3);

            const int yc_swz = (((ks * 2) + ldm_y_c16) ^ (ldm_y_row & 3)) << 3;
            uint32_t yh0, yh1, yh2, yh3, yl0, yl1, yl2, yl3;
            ldmatrix_x4(yh0, yh1, yh2, yh3, &sYhi[ldm_y_row][yc_swz]);
            ldmatrix_x4(yl0, yl1, yl2, yl3, &sYlo[ldm_y_row][yc_swz]);
            const int br_w = n_w * 16 + ldm_b_t * 8 + ldm_b_sub;
            const int swz_w = (ldm_b_c ^ ((br_w >> 2) & 1)) << 3;
            uint32_t wh0, wh1, wh2, wh3, wl0, wl1, wl2, wl3;
            ldmatrix_x4(wh0, wh1, wh2, wh3, &sWhi[st][br_w][swz_w]);
            ldmatrix_x4(wl0, wl1, wl2, wl3, &sWlo[st][br_w][swz_w]);
            mma_m16n8k16_f32_f16(phi[0][0], phi[0][1], phi[0][2], phi[0][3], yh0, yh1, yh2, yh3, wh0, wh1, phi[0][0],
                                 phi[0][1], phi[0][2], phi[0][3]);
            mma_m16n8k16_f32_f16(plo[0][0], plo[0][1], plo[0][2], plo[0][3], yh0, yh1, yh2, yh3, wl0, wl1, plo[0][0],
                                 plo[0][1], plo[0][2], plo[0][3]);
            mma_m16n8k16_f32_f16(plo[0][0], plo[0][1], plo[0][2], plo[0][3], yl0, yl1, yl2, yl3, wh0, wh1, plo[0][0],
                                 plo[0][1], plo[0][2], plo[0][3]);
            mma_m16n8k16_f32_f16(phi[1][0], phi[1][1], phi[1][2], phi[1][3], yh0, yh1, yh2, yh3, wh2, wh3, phi[1][0],
                                 phi[1][1], phi[1][2], phi[1][3]);
            mma_m16n8k16_f32_f16(plo[1][0], plo[1][1], plo[1][2], plo[1][3], yh0, yh1, yh2, yh3, wl2, wl3, plo[1][0],
                                 plo[1][1], plo[1][2], plo[1][3]);
            mma_m16n8k16_f32_f16(plo[1][0], plo[1][1], plo[1][2], plo[1][3], yl0, yl1, yl2, yl3, wh2, wh3, plo[1][0],
                                 plo[1][1], plo[1][2], plo[1][3]);
          }
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int pcol = n0 + n_w * 16 + jj * 8 + tidg * 2;
            const float sw0 = __ldg(scW + pcol);
            const float sw1 = __ldg(scW + pcol + 1);
            if (pu0_ok) {
              float* dst0 =
                  (OutMode == 3)
                      ? (p_ch +
                         ((static_cast<std::size_t>(pb0) * n_pl + (1u + pec0)) * ns_ch + pil0) *
                             static_cast<std::size_t>(ep_cols) +
                         pcol)
                      : (p_ch + ((static_cast<std::size_t>(pb0) * ne + (s0_ch + pil0)) * n_pl + (1u + pec0)) * 256u +
                         pcol);
              *reinterpret_cast<float2*>(dst0) = make_float2(fmaf(plo[jj][0], kInv2048, phi[jj][0]) * (psy0 * sw0),
                                                             fmaf(plo[jj][1], kInv2048, phi[jj][1]) * (psy0 * sw1));
            }
            if (pu1_ok) {
              float* dst1 =
                  (OutMode == 3)
                      ? (p_ch +
                         ((static_cast<std::size_t>(pb1) * n_pl + (1u + pec1)) * ns_ch + pil1) *
                             static_cast<std::size_t>(ep_cols) +
                         pcol)
                      : (p_ch + ((static_cast<std::size_t>(pb1) * ne + (s0_ch + pil1)) * n_pl + (1u + pec1)) * 256u +
                         pcol);
              *reinterpret_cast<float2*>(dst1) = make_float2(fmaf(plo[jj][2], kInv2048, phi[jj][2]) * (psy1 * sw0),
                                                             fmaf(plo[jj][3], kInv2048, phi[jj][3]) * (psy1 * sw1));
            }
          }
        }
      }
    }
  }
#else
  (void)B_c;
  (void)ne;
  (void)ns0;
  (void)tiles0;
  (void)A_hi;
  (void)A_lo;
  (void)scaleA;
  (void)B_hi_T;
  (void)B_lo_T;
  (void)scaleB;
  (void)hg_5p;
  (void)norm_scale;
  (void)tok_dt;
  (void)tok_yu;
  (void)tok_s_val;
  (void)tok_gn2;
  (void)tok_ly;
  (void)tok_sum_quad;
  (void)a_tm;
  (void)a_spin_ec_out;
  (void)W_ep0_hi;
  (void)W_ep0_lo;
  (void)scaleW0;
  (void)W_ep1_hi;
  (void)W_ep1_lo;
  (void)scaleW1;
  (void)ep_cols;
  (void)ep_out;
  (void)Wo_hi_T;
  (void)Wo_lo_T;
  (void)scaleWo;
  (void)read_res_from_A;
#endif
}

// Fused `W_o` 3x-FP16 TC GEMM (`64x256`, 3-stage `cp.async`) + residual `a_tm += O @ W_o` +
// direct `3x-FP16` re-encode `(A_hi, A_lo, scA)` for `W_aa` in ONE DRAM pass (safe in-place when `A == O`)!
static __global__ __launch_bounds__(512, 1) void gemm_3xfp16_sm80_64x256_add_encode_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t ns0,
    std::size_t tiles0,
    const __half* O_hi,
    const __half* O_lo,
    const float* scaleO,
    const __half* __restrict__ Wo_hi_T,
    const __half* __restrict__ Wo_lo_T,
    const float* __restrict__ scaleWo,
    float* __restrict__ a_tm,
    __half* A_hi,
    __half* A_lo,
    float* scaleA) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const uint32_t ne32 = static_cast<uint32_t>(ne);
  const uint32_t D = 3u * ne32;
  const uint32_t n_pl = D + 2u;
  const bool is_ch1 = (static_cast<std::size_t>(blockIdx.x) >= tiles0);
  const uint32_t ns_ch = static_cast<uint32_t>(is_ch1 ? (ne - ns0) : ns0);
  const uint32_t s0_ch = static_cast<uint32_t>(is_ch1 ? ns0 : 0);
  const std::size_t ch_row_off = is_ch1 ? (B_c * ns0 * static_cast<std::size_t>(D)) : 0;
  const uint32_t M_ch = static_cast<uint32_t>(B_c) * ns_ch * D;
  const uint32_t local_bm = static_cast<uint32_t>(static_cast<std::size_t>(blockIdx.x) - (is_ch1 ? tiles0 : 0)) * 64u;
  if (local_bm >= M_ch)
    return;
  const std::size_t global_bm = ch_row_off + static_cast<std::size_t>(local_bm);

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 2;
  const int wn = wid & 3;

  extern __shared__ unsigned char sm_raw[];
  auto* sAhi = reinterpret_cast<__half(*)[64][16]>(sm_raw);
  auto* sAlo = reinterpret_cast<__half(*)[64][16]>(sm_raw + 3 * 2048);
  auto* sBhi = reinterpret_cast<__half(*)[256][16]>(sm_raw + 3 * 4096);
  auto* sBlo = reinterpret_cast<__half(*)[256][16]>(sm_raw + 3 * 4096 + 3 * 8192);

  float chi[8][4], clo[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      chi[j][t] = 0.0f;
      clo[j][t] = 0.0f;
    }
  }

  const int a_idx = tid & 127;
  const int ar = a_idx >> 1;
  const int ac = a_idx & 1;
  const int a_swz = (ac ^ ((ar >> 2) & 1)) << 3;
  const bool a_ok = (local_bm + ar < M_ch);

  const int br = tid >> 1;
  const int bc = tid & 1;
  const int b_swz = (bc ^ ((br >> 2) & 1)) << 3;

  auto load_stage = [&](int ks, int st) {
    const int k0 = ks * 16;
    if (tid < 128) {
      const __half* src = a_ok ? (O_hi + (global_bm + ar) * 256 + k0 + (ac << 3)) : O_hi;
      cp_async_cg_16_z(&sAhi[st][ar][a_swz], src, a_ok);
    } else if (tid < 256) {
      const __half* src = a_ok ? (O_lo + (global_bm + ar) * 256 + k0 + (ac << 3)) : O_lo;
      cp_async_cg_16_z(&sAlo[st][ar][a_swz], src, a_ok);
    }
    cp_async_cg_16_z(&sBhi[st][br][b_swz], Wo_hi_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
    cp_async_cg_16_z(&sBlo[st][br][b_swz], Wo_lo_T + static_cast<std::size_t>(br) * 256 + k0 + (bc << 3), true);
    cp_async_commit();
  };
  load_stage(0, 0);
  load_stage(1, 1);

  const int ldm_a_row = wm * 16 + (lane & 15);
  const int ldm_a_c = (lane >> 4);
  const int ldm_a_swz = (ldm_a_c ^ ((ldm_a_row >> 2) & 1)) << 3;
  const int ldm_b_sub = lane & 7;
  const int ldm_b_c = (lane >> 3) & 1;
  const int ldm_b_t = (lane >> 4) & 1;

#pragma unroll 1
  for (int ks = 0; ks < 16; ++ks) {
    const int st = ks % 3;
    if (ks < 15)
      cp_async_wait<1>();
    else
      cp_async_wait<0>();
    __syncthreads();
    if (ks + 2 < 16)
      load_stage(ks + 2, (ks + 2) % 3);

    uint32_t ah0, ah1, ah2, ah3, al0, al1, al2, al3;
    ldmatrix_x4(ah0, ah1, ah2, ah3, &sAhi[st][ldm_a_row][ldm_a_swz]);
    ldmatrix_x4(al0, al1, al2, al3, &sAlo[st][ldm_a_row][ldm_a_swz]);
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int br_l = wn * 64 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
      const int bc_swz = (ldm_b_c ^ ((br_l >> 2) & 1)) << 3;
      uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
      ldmatrix_x4(bh0, bh1, bh2, bh3, &sBhi[st][br_l][bc_swz]);
      ldmatrix_x4(bl0, bl1, bl2, bl3, &sBlo[st][br_l][bc_swz]);
      const int j0 = np * 2, j1 = j0 + 1;
      mma_m16n8k16_f32_f16(chi[j0][0], chi[j0][1], chi[j0][2], chi[j0][3], ah0, ah1, ah2, ah3, bh0, bh1, chi[j0][0],
                           chi[j0][1], chi[j0][2], chi[j0][3]);
      mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], ah0, ah1, ah2, ah3, bl0, bl1, clo[j0][0],
                           clo[j0][1], clo[j0][2], clo[j0][3]);
      mma_m16n8k16_f32_f16(clo[j0][0], clo[j0][1], clo[j0][2], clo[j0][3], al0, al1, al2, al3, bh0, bh1, clo[j0][0],
                           clo[j0][1], clo[j0][2], clo[j0][3]);
      mma_m16n8k16_f32_f16(chi[j1][0], chi[j1][1], chi[j1][2], chi[j1][3], ah0, ah1, ah2, ah3, bh2, bh3, chi[j1][0],
                           chi[j1][1], chi[j1][2], chi[j1][3]);
      mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], ah0, ah1, ah2, ah3, bl2, bl3, clo[j1][0],
                           clo[j1][1], clo[j1][2], clo[j1][3]);
      mma_m16n8k16_f32_f16(clo[j1][0], clo[j1][1], clo[j1][2], clo[j1][3], al0, al1, al2, al3, bh2, bh3, clo[j1][0],
                           clo[j1][1], clo[j1][2], clo[j1][3]);
    }
  }
  __syncthreads();

  const int gid = lane >> 2;
  const int tidg = lane & 3;
  const int r0_loc = wm * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const uint32_t u0 = local_bm + static_cast<uint32_t>(r0_loc);
  const uint32_t u1 = local_bm + static_cast<uint32_t>(r1_loc);
  const bool r0_ok = (u0 < M_ch);
  const bool r1_ok = (u1 < M_ch);

  const uint32_t tok_ch0 = r0_ok ? (u0 / D) : 0u;
  const uint32_t ec0 = r0_ok ? (u0 - tok_ch0 * D) : 0u;
  const uint32_t b0 = r0_ok ? (tok_ch0 / ns_ch) : 0u;
  const uint32_t il0 = r0_ok ? (tok_ch0 - b0 * ns_ch) : 0u;
  const uint32_t tok0 = b0 * ne32 + (s0_ch + il0);

  const uint32_t tok_ch1 = r1_ok ? (u1 / D) : 0u;
  const uint32_t ec1 = r1_ok ? (u1 - tok_ch1 * D) : 0u;
  const uint32_t b1 = r1_ok ? (tok_ch1 / ns_ch) : 0u;
  const uint32_t il1 = r1_ok ? (tok_ch1 - b1 * ns_ch) : 0u;
  const uint32_t tok1 = b1 * ne32 + (s0_ch + il1);

  const float so0 = r0_ok ? __ldg(scaleO + global_bm + r0_loc) : 0.0f;
  const float so1 = r1_ok ? __ldg(scaleO + global_bm + r1_loc) : 0.0f;
  constexpr float kInv2048 = 1.0f / 2048.0f;
  float* a_row0 = a_tm + (static_cast<std::size_t>(tok0) * n_pl + (1u + ec0)) * 256u;
  float* a_row1 = a_tm + (static_cast<std::size_t>(tok1) * n_pl + (1u + ec1)) * 256u;

  float mx0 = 0.0f, mx1 = 0.0f;
  bool bad0 = false, bad1 = false;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c0 = wn * 64 + j * 8 + tidg * 2;
    const float sb0 = __ldg(scaleWo + c0);
    const float sb1 = __ldg(scaleWo + c0 + 1);
    if (r0_ok) {
      const float2 a0 = *reinterpret_cast<const float2*>(a_row0 + c0);
      const float v0x = fmaf(clo[j][0], kInv2048, chi[j][0]) * (so0 * sb0) + a0.x;
      const float v0y = fmaf(clo[j][1], kInv2048, chi[j][1]) * (so0 * sb1) + a0.y;
      *reinterpret_cast<float2*>(a_row0 + c0) = make_float2(v0x, v0y);
      chi[j][0] = v0x;
      chi[j][1] = v0y;
      if (!isfinite(v0x) || !isfinite(v0y))
        bad0 = true;
      else
        mx0 = fmaxf(mx0, fmaxf(fabsf(v0x), fabsf(v0y)));
    }
    if (r1_ok) {
      const float2 a1 = *reinterpret_cast<const float2*>(a_row1 + c0);
      const float v1x = fmaf(clo[j][2], kInv2048, chi[j][2]) * (so1 * sb0) + a1.x;
      const float v1y = fmaf(clo[j][3], kInv2048, chi[j][3]) * (so1 * sb1) + a1.y;
      *reinterpret_cast<float2*>(a_row1 + c0) = make_float2(v1x, v1y);
      chi[j][2] = v1x;
      chi[j][3] = v1y;
      if (!isfinite(v1x) || !isfinite(v1y))
        bad1 = true;
      else
        mx1 = fmaxf(mx1, fmaxf(fabsf(v1x), fabsf(v1y)));
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(detail_attn::kFullMask, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(detail_attn::kFullMask, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(detail_attn::kFullMask, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(detail_attn::kFullMask, mx1, 2));
  int ibad0 = bad0 ? 1 : 0, ibad1 = bad1 ? 1 : 0;
  ibad0 |= __shfl_xor_sync(detail_attn::kFullMask, ibad0, 1);
  ibad0 |= __shfl_xor_sync(detail_attn::kFullMask, ibad0, 2);
  ibad1 |= __shfl_xor_sync(detail_attn::kFullMask, ibad1, 1);
  ibad1 |= __shfl_xor_sync(detail_attn::kFullMask, ibad1, 2);

  auto* red_a = reinterpret_cast<float(*)[4]>(sm_raw);
  auto* red_b = reinterpret_cast<int(*)[4]>(sm_raw + 64 * 4 * sizeof(float));
  if (tidg == 0) {
    red_a[r0_loc][wn] = mx0;
    red_a[r1_loc][wn] = mx1;
    red_b[r0_loc][wn] = ibad0;
    red_b[r1_loc][wn] = ibad1;
  }
  __syncthreads();
  const float row_mx0 = fmaxf(fmaxf(red_a[r0_loc][0], red_a[r0_loc][1]), fmaxf(red_a[r0_loc][2], red_a[r0_loc][3]));
  const float row_mx1 = fmaxf(fmaxf(red_a[r1_loc][0], red_a[r1_loc][1]), fmaxf(red_a[r1_loc][2], red_a[r1_loc][3]));
  const bool any_bad0 = (red_b[r0_loc][0] | red_b[r0_loc][1] | red_b[r0_loc][2] | red_b[r0_loc][3]) != 0;
  const bool any_bad1 = (red_b[r1_loc][0] | red_b[r1_loc][1] | red_b[r1_loc][2] | red_b[r1_loc][3]) != 0;
  float sc0, inv_sc0, sc1, inv_sc1;
  exact_pow2_scale_f32_checked(row_mx0, any_bad0, sc0, inv_sc0);
  exact_pow2_scale_f32_checked(row_mx1, any_bad1, sc1, inv_sc1);
  if (wn == 0 && tidg == 0) {
    if (r0_ok)
      scaleA[global_bm + r0_loc] = sc0;
    if (r1_ok)
      scaleA[global_bm + r1_loc] = sc1;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int c0 = wn * 64 + j * 8 + tidg * 2;
    if (r0_ok) {
      __half h0, l0, h1, l1;
      if (any_bad0) {
        h0 = __float2half(0.0f);
        l0 = h0;
        h1 = h0;
        l1 = h0;
      } else {
        split_f32_to_2xf16(chi[j][0], inv_sc0, h0, l0);
        split_f32_to_2xf16(chi[j][1], inv_sc0, h1, l1);
      }
      *reinterpret_cast<__half2*>(A_hi + (global_bm + r0_loc) * 256 + c0) = __halves2half2(h0, h1);
      *reinterpret_cast<__half2*>(A_lo + (global_bm + r0_loc) * 256 + c0) = __halves2half2(l0, l1);
    }
    if (r1_ok) {
      __half h0, l0, h1, l1;
      if (any_bad1) {
        h0 = __float2half(0.0f);
        l0 = h0;
        h1 = h0;
        l1 = h0;
      } else {
        split_f32_to_2xf16(chi[j][2], inv_sc1, h0, l0);
        split_f32_to_2xf16(chi[j][3], inv_sc1, h1, l1);
      }
      *reinterpret_cast<__half2*>(A_hi + (global_bm + r1_loc) * 256 + c0) = __halves2half2(h0, h1);
      *reinterpret_cast<__half2*>(A_lo + (global_bm + r1_loc) * 256 + c0) = __halves2half2(l0, l1);
    }
  }
#else
  (void)B_c;
  (void)ne;
  (void)ns0;
  (void)tiles0;
  (void)O_hi;
  (void)O_lo;
  (void)scaleO;
  (void)Wo_hi_T;
  (void)Wo_lo_T;
  (void)scaleWo;
  (void)a_tm;
  (void)A_hi;
  (void)A_lo;
  (void)scaleA;
#endif
}

template <bool UseNorm, bool WriteSpinEc>
__global__ __launch_bounds__(512,
                             1) void fused_waa_tanh_rmsnorm_ozaki_c256_kernel(std::size_t B_c,
                                                                              std::size_t ne,
                                                                              std::size_t ns0,
                                                                              std::size_t tiles0,
                                                                              const int8_t* __restrict__ A_mod,
                                                                              const int* __restrict__ expA,
                                                                              const int8_t* __restrict__ B_mod_T,
                                                                              const int* __restrict__ expB,
                                                                              ConstDeviceJetView<double> hg_5p,
                                                                              const double* __restrict__ norm_scale,
                                                                              const double* __restrict__ tok_dt,
                                                                              const double* __restrict__ tok_yu,
                                                                              const double* __restrict__ tok_s_val,
                                                                              double* __restrict__ tok_gn2,
                                                                              double* __restrict__ tok_ly,
                                                                              double* __restrict__ tok_sum_quad,
                                                                              double* __restrict__ a_tm,
                                                                              double* __restrict__ a_spin_ec_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t M_tot = B_c * ne * D;
  const bool is_ch1 = (static_cast<std::size_t>(blockIdx.x) >= tiles0);
  const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
  const std::size_t s0_ch = is_ch1 ? ns0 : 0;
  const std::size_t ch_row_off = is_ch1 ? (B_c * ns0 * D) : 0;
  const std::size_t M_ch = B_c * ns_ch * D;
  const std::size_t local_bm = (static_cast<std::size_t>(blockIdx.x) - (is_ch1 ? tiles0 : 0)) * 32;
  if (local_bm >= M_ch)
    return;
  const std::size_t global_bm = ch_row_off + local_bm;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid >> 3;  // 0..1 -> 16 rows
  const int wn = wid & 7;   // 0..7 -> 32 cols = 4 tiles (ZERO spills!)

  union SharedOz {
    struct {
      alignas(16) int8_t A8[32][64];
      alignas(16) int8_t B8[256][64];
    } g;
    struct {
      double red_a[32][8];
      double red_q[32][8];
    } r;
  };
  __shared__ SharedOz smem;

  uint64_t u_q64[4][4];
  uint32_t u_q32_lo[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      u_q64[j][t] = 0ULL;
      u_q32_lo[j][t] = 0u;
    }
  }

  const int ar = tid >> 2;  // 0..31 for tid < 128
  const int ac_ch = tid & 3;
  const int ac16 = ac_ch << 4;
  const int swz_ac = (ac_ch ^ (ar & 3)) << 4;
  const bool a_ok = (tid < 128) && (local_bm + ar < M_ch);

  const int br0 = tid >> 2;  // 0..127
  const int br1 = br0 + 128;
  const int swz_bc0 = (ac_ch ^ (br0 & 3)) << 4;
  const int swz_bc1 = (ac_ch ^ (br1 & 3)) << 4;

  const int ldm_a_row = wm * 16 + (lane & 15);
  const int ldm_a_c16 = (lane >> 4);
  const int ldm_b_sub = lane & 7;
  const int ldm_b_k16 = (lane >> 3) & 1;
  const int ldm_b_t = (lane >> 4) & 1;

  for (int s = 0; s < kOzNumMod; ++s) {
    const int8_t* As = A_mod + static_cast<std::size_t>(s) * M_tot * 256;
    const int8_t* Bs = B_mod_T + static_cast<std::size_t>(s) * 256 * 256;
    int32_t acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int t = 0; t < 4; ++t)
        acc[j][t] = 0;
    }

    int4 ra = a_ok ? __ldg(reinterpret_cast<const int4*>(As + (global_bm + ar) * 256 + ac16)) : make_int4(0, 0, 0, 0);
    int4 rb0 = __ldg(reinterpret_cast<const int4*>(Bs + static_cast<std::size_t>(br0) * 256 + ac16));
    int4 rb1 = __ldg(reinterpret_cast<const int4*>(Bs + static_cast<std::size_t>(br1) * 256 + ac16));
    if (tid < 128)
      *reinterpret_cast<int4*>(&smem.g.A8[ar][swz_ac]) = ra;
    *reinterpret_cast<int4*>(&smem.g.B8[br0][swz_bc0]) = rb0;
    *reinterpret_cast<int4*>(&smem.g.B8[br1][swz_bc1]) = rb1;
    __syncthreads();

    for (int k0 = 0; k0 < 256; k0 += 64) {
      if (k0 + 64 < 256) {
        if (a_ok)
          ra = __ldg(reinterpret_cast<const int4*>(As + (global_bm + ar) * 256 + k0 + 64 + ac16));
        rb0 = __ldg(reinterpret_cast<const int4*>(Bs + static_cast<std::size_t>(br0) * 256 + k0 + 64 + ac16));
        rb1 = __ldg(reinterpret_cast<const int4*>(Bs + static_cast<std::size_t>(br1) * 256 + k0 + 64 + ac16));
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int ac_swz = ((kk * 2 + ldm_a_c16) ^ (ldm_a_row & 3)) << 4;
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, &smem.g.A8[ldm_a_row][ac_swz]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int br = wn * 32 + (np * 2 + ldm_b_t) * 8 + ldm_b_sub;
          const int bc_swz = ((kk * 2 + ldm_b_k16) ^ (br & 3)) << 4;
          uint32_t b0, b1, b2, b3;
          ldmatrix_x4(b0, b1, b2, b3, &smem.g.B8[br][bc_swz]);
          const int j0 = np * 2, j1 = j0 + 1;
          mma_m16n8k32_s32_s8(acc[j0][0], acc[j0][1], acc[j0][2], acc[j0][3], a0, a1, a2, a3, b0, b1, acc[j0][0],
                              acc[j0][1], acc[j0][2], acc[j0][3]);
          mma_m16n8k32_s32_s8(acc[j1][0], acc[j1][1], acc[j1][2], acc[j1][3], a0, a1, a2, a3, b2, b3, acc[j1][0],
                              acc[j1][1], acc[j1][2], acc[j1][3]);
        }
      }
      if (k0 + 64 < 256) {
        __syncthreads();
        if (tid < 128)
          *reinterpret_cast<int4*>(&smem.g.A8[ar][swz_ac]) = ra;
        *reinterpret_cast<int4*>(&smem.g.B8[br0][swz_bc0]) = rb0;
        *reinterpret_cast<int4*>(&smem.g.B8[br1][swz_bc1]) = rb1;
        __syncthreads();
      }
    }

    const int32_t m_val = kOzMod[s];
    const uint32_t mu = kOzMu[s];
    const int32_t qs = kOzCrtQ[s];
    const uint64_t iq_hi = kOzInvQ96Hi[s];
    const uint32_t iq_lo = kOzInvQ96Lo[s];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int32_t v = acc[j][t];
        int32_t w;
        if (s == 0) {
          w = (qs * (v & 255)) & 255;
        } else {
          const uint32_t uv = static_cast<uint32_t>(v + (m_val << 15));
          const int32_t rem = oz_fast_mod_u32(uv, m_val, mu);
          w = oz_fast_mod_u32(static_cast<uint32_t>(qs) * static_cast<uint32_t>(rem), m_val, mu);
        }
        const uint64_t wu = static_cast<uint64_t>(w);
        const uint64_t sum_lo = static_cast<uint64_t>(u_q32_lo[j][t]) + wu * iq_lo;
        u_q32_lo[j][t] = static_cast<uint32_t>(sum_lo);
        u_q64[j][t] += wu * iq_hi + (sum_lo >> 32);
      }
    }
    __syncthreads();
  }

  // Phase 2: Reconstruct exact double `ha` + fused `hg_5p + tanh_res + RMSNorm` (token-crossing safe!)
  const int gid = lane >> 2;
  const int tidg = lane & 3;
  const int r0_loc = wm * 16 + gid;
  const int r1_loc = r0_loc + 8;
  const std::size_t u0 = local_bm + r0_loc;
  const std::size_t u1 = local_bm + r1_loc;
  const bool r0_ok = (u0 < M_ch);
  const bool r1_ok = (u1 < M_ch);

  const std::size_t tok_ch0 = r0_ok ? (u0 / D) : 0;
  const std::size_t ec0 = r0_ok ? (u0 - tok_ch0 * D) : 0;
  const std::size_t b0 = r0_ok ? (tok_ch0 / ns_ch) : 0;
  const std::size_t il0 = r0_ok ? (tok_ch0 - b0 * ns_ch) : 0;
  const std::size_t i0 = s0_ch + il0;
  const std::size_t tok0 = b0 * ne + i0;

  const std::size_t tok_ch1 = r1_ok ? (u1 / D) : 0;
  const std::size_t ec1 = r1_ok ? (u1 - tok_ch1 * D) : 0;
  const std::size_t b1 = r1_ok ? (tok_ch1 / ns_ch) : 0;
  const std::size_t il1 = r1_ok ? (tok_ch1 - b1 * ns_ch) : 0;
  const std::size_t i1 = s0_ch + il1;
  const std::size_t tok1 = b1 * ne + i1;

  const std::size_t tok_ref = __shfl_sync(detail_attn::kFullMask, tok0, 0);
  const bool same_tok_warp =
      (__all_sync(detail_attn::kFullMask, r0_ok && r1_ok && (tok0 == tok_ref) && (tok1 == tok_ref)) != 0);

  const bool r0_self = r0_ok && ((ec0 / 3) == i0);
  const bool r1_self = r1_ok && ((ec1 / 3) == i1);
  const std::size_t c0_self = r0_self ? (ec0 - i0 * 3) : 0;
  const std::size_t c1_self = r1_self ? (ec1 - i1 * 3) : 0;

  const int ea0 = r0_ok ? __ldg(expA + global_bm + r0_loc) : kOzZeroExp;
  const int ea1 = r1_ok ? __ldg(expA + global_bm + r1_loc) : kOzZeroExp;
  const double s_val0 = r0_ok ? __ldg(tok_s_val + tok0) : 1.0;
  const double s_val1 = r1_ok ? __ldg(tok_s_val + tok1) : 1.0;
  const double s2_0 = s_val0 * s_val0;
  const double s2_1 = s_val1 * s_val1;
  constexpr double kInvC = 1.0 / 256.0;

  double* a_tok0 = a_tm + tok0 * n_pl * 256;
  double* a_tok1 = a_tm + tok1 * n_pl * 256;
  const double* dt0_tok = tok_dt + tok0 * 256;
  const double* dt1_tok = tok_dt + tok1 * 256;
  const double* yu0_tok = tok_yu + tok0 * 256;
  const double* yu1_tok = tok_yu + tok1 * 256;

  double g_reg[4][4];
  double al0_loc = 0.0, q0_loc = 0.0;
  double al1_loc = 0.0, q1_loc = 0.0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c0 = wn * 32 + j * 8 + tidg * 2;
    const int eb0 = __ldg(expB + c0);
    const int eb1 = __ldg(expB + c0 + 1);
    double gn2_x = 0.0, gn2_y = 0.0;
    if (r0_ok) {
      double h0x = oz_u96_to_f64(u_q64[j][0], u_q32_lo[j][0], ea0, eb0);
      double h0y = oz_u96_to_f64(u_q64[j][1], u_q32_lo[j][1], ea0, eb1);
      if (r0_self) {
        const double2 hg = *reinterpret_cast<const double2*>(hg_5p.grad_ptr(b0, c0_self) + i0 * 256 + c0);
        h0x += hg.x;
        h0y += hg.y;
      }
      if (same_tok_warp) {
        gn2_x += h0x * h0x;
        gn2_y += h0y * h0y;
      } else {
        atomicAdd(tok_gn2 + tok0 * 256 + c0, h0x * h0x);
        atomicAdd(tok_gn2 + tok0 * 256 + c0 + 1, h0y * h0y);
      }
      const double2 dt_v = *reinterpret_cast<const double2*>(dt0_tok + c0);
      const double2 a0 = *reinterpret_cast<const double2*>(a_tok0 + (1 + ec0) * 256 + c0);
      const double g0x = fma(dt_v.x, h0x, a0.x);
      const double g0y = fma(dt_v.y, h0y, a0.y);
      g_reg[j][0] = g0x;
      g_reg[j][1] = g0y;
      if constexpr (UseNorm) {
        const double2 yu_v = *reinterpret_cast<const double2*>(yu0_tok + c0);
        al0_loc = fma(yu_v.x, g0x, fma(yu_v.y, g0y, al0_loc));
        q0_loc = fma(g0x, g0x, fma(g0y, g0y, q0_loc));
      }
    }
    if (r1_ok) {
      double h1x = oz_u96_to_f64(u_q64[j][2], u_q32_lo[j][2], ea1, eb0);
      double h1y = oz_u96_to_f64(u_q64[j][3], u_q32_lo[j][3], ea1, eb1);
      if (r1_self) {
        const double2 hg = *reinterpret_cast<const double2*>(hg_5p.grad_ptr(b1, c1_self) + i1 * 256 + c0);
        h1x += hg.x;
        h1y += hg.y;
      }
      if (same_tok_warp) {
        gn2_x += h1x * h1x;
        gn2_y += h1y * h1y;
      } else {
        atomicAdd(tok_gn2 + tok1 * 256 + c0, h1x * h1x);
        atomicAdd(tok_gn2 + tok1 * 256 + c0 + 1, h1y * h1y);
      }
      const double2 dt_v = *reinterpret_cast<const double2*>(dt1_tok + c0);
      const double2 a1 = *reinterpret_cast<const double2*>(a_tok1 + (1 + ec1) * 256 + c0);
      const double g1x = fma(dt_v.x, h1x, a1.x);
      const double g1y = fma(dt_v.y, h1y, a1.y);
      g_reg[j][2] = g1x;
      g_reg[j][3] = g1y;
      if constexpr (UseNorm) {
        const double2 yu_v = *reinterpret_cast<const double2*>(yu1_tok + c0);
        al1_loc = fma(yu_v.x, g1x, fma(yu_v.y, g1y, al1_loc));
        q1_loc = fma(g1x, g1x, fma(g1y, g1y, q1_loc));
      }
    }
    if (same_tok_warp) {
      gn2_x += __shfl_xor_sync(detail_attn::kFullMask, gn2_x, 4);
      gn2_x += __shfl_xor_sync(detail_attn::kFullMask, gn2_x, 8);
      gn2_x += __shfl_xor_sync(detail_attn::kFullMask, gn2_x, 16);
      gn2_y += __shfl_xor_sync(detail_attn::kFullMask, gn2_y, 4);
      gn2_y += __shfl_xor_sync(detail_attn::kFullMask, gn2_y, 8);
      gn2_y += __shfl_xor_sync(detail_attn::kFullMask, gn2_y, 16);
      if (gid == 0) {
        atomicAdd(tok_gn2 + tok_ref * 256 + c0, gn2_x);
        atomicAdd(tok_gn2 + tok_ref * 256 + c0 + 1, gn2_y);
      }
    }
  }

  if constexpr (UseNorm) {
    al0_loc += __shfl_xor_sync(detail_attn::kFullMask, al0_loc, 1);
    al0_loc += __shfl_xor_sync(detail_attn::kFullMask, al0_loc, 2);
    q0_loc += __shfl_xor_sync(detail_attn::kFullMask, q0_loc, 1);
    q0_loc += __shfl_xor_sync(detail_attn::kFullMask, q0_loc, 2);
    al1_loc += __shfl_xor_sync(detail_attn::kFullMask, al1_loc, 1);
    al1_loc += __shfl_xor_sync(detail_attn::kFullMask, al1_loc, 2);
    q1_loc += __shfl_xor_sync(detail_attn::kFullMask, q1_loc, 1);
    q1_loc += __shfl_xor_sync(detail_attn::kFullMask, q1_loc, 2);
    if (tidg == 0) {
      smem.r.red_a[r0_loc][wn] = al0_loc;
      smem.r.red_q[r0_loc][wn] = q0_loc;
      smem.r.red_a[r1_loc][wn] = al1_loc;
      smem.r.red_q[r1_loc][wn] = q1_loc;
    }
    __syncthreads();

    double sum_a0 = 0.0, sum_q0 = 0.0, sum_a1 = 0.0, sum_q1 = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      sum_a0 += smem.r.red_a[r0_loc][w];
      sum_q0 += smem.r.red_q[r0_loc][w];
      sum_a1 += smem.r.red_a[r1_loc][w];
      sum_q1 += smem.r.red_q[r1_loc][w];
    }
    const double alpha0 = sum_a0 * kInvC, g2_0 = sum_q0 * kInvC;
    const double alpha1 = sum_a1 * kInvC, g2_1 = sum_q1 * kInvC;
    if (wn == 0) {
      if (same_tok_warp) {
        double sq = 0.0;
        if (tidg == 0)
          sq += (3.0 * alpha0 * alpha0 - g2_0) + (3.0 * alpha1 * alpha1 - g2_1);
        sq = detail_attn::warp_sum_af<double>(sq);
        if (lane == 0)
          atomicAdd(tok_sum_quad + tok_ref, sq);
      } else if (tidg == 0) {
        if (r0_ok)
          atomicAdd(tok_sum_quad + tok0, 3.0 * alpha0 * alpha0 - g2_0);
        if (r1_ok)
          atomicAdd(tok_sum_quad + tok1, 3.0 * alpha1 * alpha1 - g2_1);
      }
    }

    const double n2a0 = -2.0 * s2_0 * alpha0;
    const double n2a1 = -2.0 * s2_1 * alpha1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = wn * 32 + j * 8 + tidg * 2;
      const double sc0 = (norm_scale != nullptr) ? __ldg(norm_scale + c0) : 1.0;
      const double sc1 = (norm_scale != nullptr) ? __ldg(norm_scale + c0 + 1) : 1.0;
      double ly_x = 0.0, ly_y = 0.0;
      if (r0_ok) {
        const double2 yu_v = *reinterpret_cast<const double2*>(yu0_tok + c0);
        const double g0x = g_reg[j][0], g0y = g_reg[j][1];
        if (same_tok_warp) {
          ly_x = fma(n2a0, g0x, ly_x);
          ly_y = fma(n2a0, g0y, ly_y);
        } else {
          atomicAdd(tok_ly + tok0 * 256 + c0, n2a0 * g0x);
          atomicAdd(tok_ly + tok0 * 256 + c0 + 1, n2a0 * g0y);
        }
        g_reg[j][0] = (sc0 * s_val0) * (g0x - yu_v.x * alpha0);
        g_reg[j][1] = (sc1 * s_val0) * (g0y - yu_v.y * alpha0);
      }
      if (r1_ok) {
        const double2 yu_v = *reinterpret_cast<const double2*>(yu1_tok + c0);
        const double g1x = g_reg[j][2], g1y = g_reg[j][3];
        if (same_tok_warp) {
          ly_x = fma(n2a1, g1x, ly_x);
          ly_y = fma(n2a1, g1y, ly_y);
        } else {
          atomicAdd(tok_ly + tok1 * 256 + c0, n2a1 * g1x);
          atomicAdd(tok_ly + tok1 * 256 + c0 + 1, n2a1 * g1y);
        }
        g_reg[j][2] = (sc0 * s_val1) * (g1x - yu_v.x * alpha1);
        g_reg[j][3] = (sc1 * s_val1) * (g1y - yu_v.y * alpha1);
      }
      if (same_tok_warp) {
        ly_x += __shfl_xor_sync(detail_attn::kFullMask, ly_x, 4);
        ly_x += __shfl_xor_sync(detail_attn::kFullMask, ly_x, 8);
        ly_x += __shfl_xor_sync(detail_attn::kFullMask, ly_x, 16);
        ly_y += __shfl_xor_sync(detail_attn::kFullMask, ly_y, 4);
        ly_y += __shfl_xor_sync(detail_attn::kFullMask, ly_y, 8);
        ly_y += __shfl_xor_sync(detail_attn::kFullMask, ly_y, 16);
        if (gid == 0) {
          atomicAdd(tok_ly + tok_ref * 256 + c0, ly_x);
          atomicAdd(tok_ly + tok_ref * 256 + c0 + 1, ly_y);
        }
      }
    }
  }

  if constexpr (WriteSpinEc) {
    double* dst_ch = a_spin_ec_out + (is_ch1 ? (ns0 * B_c * n_pl * 256) : 0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = wn * 32 + j * 8 + tidg * 2;
      if (r0_ok) {
        *reinterpret_cast<double2*>(dst_ch + ((b0 * n_pl + (1 + ec0)) * ns_ch + il0) * 256 + c0) =
            make_double2(g_reg[j][0], g_reg[j][1]);
      }
      if (r1_ok) {
        *reinterpret_cast<double2*>(dst_ch + ((b1 * n_pl + (1 + ec1)) * ns_ch + il1) * 256 + c0) =
            make_double2(g_reg[j][2], g_reg[j][3]);
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = wn * 32 + j * 8 + tidg * 2;
      if (r0_ok) {
        *reinterpret_cast<double2*>(a_tok0 + (1 + ec0) * 256 + c0) = make_double2(g_reg[j][0], g_reg[j][1]);
      }
      if (r1_ok) {
        *reinterpret_cast<double2*>(a_tok1 + (1 + ec1) * 256 + c0) = make_double2(g_reg[j][2], g_reg[j][3]);
      }
    }
  }
#else
  (void)B_c;
  (void)ne;
  (void)ns0;
  (void)tiles0;
  (void)A_mod;
  (void)expA;
  (void)B_mod_T;
  (void)expB;
  (void)hg_5p;
  (void)norm_scale;
  (void)tok_dt;
  (void)tok_yu;
  (void)tok_s_val;
  (void)tok_gn2;
  (void)tok_ly;
  (void)tok_sum_quad;
  (void)a_tm;
  (void)a_spin_ec_out;
#endif
}

template <typename T, bool UseNorm, bool WriteSpinEc>
__global__ __launch_bounds__(128) void finalize_lap_c256_kernel(std::size_t B_c,
                                                                std::size_t ne,
                                                                const T* __restrict__ a_val_lap,
                                                                const T* __restrict__ ha_val_lap,
                                                                ConstDeviceJetView<T> hg_5p,
                                                                const T* __restrict__ norm_scale,
                                                                const T* __restrict__ tok_dt,
                                                                const T* __restrict__ tok_d2t,
                                                                const T* __restrict__ tok_yu,
                                                                const T* __restrict__ tok_s_val,
                                                                const T* __restrict__ tok_gn2,
                                                                const T* __restrict__ tok_ly,
                                                                const T* __restrict__ tok_sum_quad,
                                                                T* __restrict__ a_tm_out,
                                                                T* __restrict__ a_spin_ec_out,
                                                                T* __restrict__ y_val_lap_out,
                                                                std::size_t ns0) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  const std::size_t bn = B_c * ne;
  if (tok >= bn)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 2, c1 = c0 + 1;
  constexpr T kInvC = T(1) / T(256);
  __shared__ T s_red[4];

  const T aol0 = detail_attn::af_ldg(a_val_lap + (bn + tok) * 256 + c0);
  const T aol1 = detail_attn::af_ldg(a_val_lap + (bn + tok) * 256 + c1);
  const T zl0 =
      detail_attn::af_ldg(ha_val_lap + (bn + tok) * 256 + c0) + detail_attn::af_ldg(hg_5p.lap_ptr(b) + i * 256 + c0);
  const T zl1 =
      detail_attn::af_ldg(ha_val_lap + (bn + tok) * 256 + c1) + detail_attn::af_ldg(hg_5p.lap_ptr(b) + i * 256 + c1);
  const T dt0 = detail_attn::af_ldg(tok_dt + tok * 256 + c0);
  const T dt1 = detail_attn::af_ldg(tok_dt + tok * 256 + c1);
  const T d2t0 = detail_attn::af_ldg(tok_d2t + tok * 256 + c0);
  const T d2t1 = detail_attn::af_ldg(tok_d2t + tok * 256 + c1);
  const T al0 = aol0 + detail_attn::af_fma(dt0, zl0, d2t0 * detail_attn::af_ldg(tok_gn2 + tok * 256 + c0));
  const T al1 = aol1 + detail_attn::af_fma(dt1, zl1, d2t1 * detail_attn::af_ldg(tok_gn2 + tok * 256 + c1));

  T out0 = al0, out1 = al1;
  if constexpr (UseNorm) {
    const T yu0 = detail_attn::af_ldg(tok_yu + tok * 256 + c0);
    const T yu1 = detail_attn::af_ldg(tok_yu + tok * 256 + c1);
    const T b_w = detail_attn::warp_sum_af<T>(detail_attn::af_fma(yu0, al0, yu1 * al1));
    if (lane == 0)
      s_red[wid] = b_w;
    __syncthreads();
    const T beta = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * kInvC;
    const T s = detail_attn::af_ldg(tok_s_val + tok);
    const T s2 = s * s;
    const T sq = detail_attn::af_ldg(tok_sum_quad + tok);
    const T sc0 = (norm_scale != nullptr) ? detail_attn::af_ldg(norm_scale + c0) : T(1);
    const T sc1 = (norm_scale != nullptr) ? detail_attn::af_ldg(norm_scale + c1) : T(1);
    const T ly0 = detail_attn::af_ldg(tok_ly + tok * 256 + c0);
    const T ly1 = detail_attn::af_ldg(tok_ly + tok * 256 + c1);
    out0 = sc0 * detail_attn::af_fma(s2 * sq, yu0, ly0 + s * (al0 - yu0 * beta));
    out1 = sc1 * detail_attn::af_fma(s2 * sq, yu1, ly1 + s * (al1 - yu1 * beta));
  }

  if (y_val_lap_out != nullptr) {
    y_val_lap_out[(bn + tok) * 256 + c0] = out0;
    y_val_lap_out[(bn + tok) * 256 + c1] = out1;
  } else if constexpr (WriteSpinEc) {
    const bool is_ch1 = (i >= ns0);
    const std::size_t ns_ch = is_ch1 ? (ne - ns0) : ns0;
    const std::size_t il = is_ch1 ? (i - ns0) : i;
    const std::size_t ch_off = is_ch1 ? (ns0 * B_c * n_pl * 256) : 0;
    T* dst = a_spin_ec_out + ch_off + ((b * n_pl + (D + 1)) * ns_ch + il) * 256;
    dst[c0] = out0;
    dst[c1] = out1;
  } else {
    a_tm_out[(tok * n_pl + (D + 1)) * 256 + c0] = out0;
    a_tm_out[(tok * n_pl + (D + 1)) * 256 + c1] = out1;
  }
}

static __global__ __launch_bounds__(128) void pack_y_val_lap_spin_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t ns,
    std::size_t s0,
    const float* __restrict__ y_val_lap,  // [2 * B_c * ne, 256]
    float* __restrict__ y_ch_out) {       // [B_c * 2 * ns, 256]
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= B_c * 2 * ns)
    return;
  const std::size_t b = row / (2 * ns);
  const std::size_t rem = row - b * (2 * ns);
  const std::size_t is_lap = rem / ns;
  const std::size_t il = rem - is_lap * ns;
  const std::size_t tok = b * ne + (s0 + il);
  const int tid = static_cast<int>(threadIdx.x);
  const float2 v = *reinterpret_cast<const float2*>(y_val_lap + (is_lap * (B_c * ne) + tok) * 256 + tid * 2);
  *reinterpret_cast<float2*>(y_ch_out + row * 256 + tid * 2) = v;
}

static __global__ __launch_bounds__(128) void scatter_p_val_lap_spin_kernel(
    std::size_t B_c,
    std::size_t D,
    std::size_t ns,
    std::size_t n_olr,
    const float* __restrict__ p_ch_vl,    // [B_c * 2 * ns, n_olr]
    const float* __restrict__ b_olr_opt,  // [n_olr] optional orbital bias (pl == 0 ONLY!)
    float* __restrict__ p_ch_dst) {       // [B_c * (D+2) * ns, n_olr]
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= B_c * 2 * ns)
    return;
  const std::size_t b = row / (2 * ns);
  const std::size_t rem = row - b * (2 * ns);
  const std::size_t is_lap = rem / ns;
  const std::size_t il = rem - is_lap * ns;
  const std::size_t pl = is_lap ? (D + 1) : 0;
  float* dst = p_ch_dst + ((b * (D + 2) + pl) * ns + il) * n_olr;
  const float* src = p_ch_vl + row * n_olr;
  for (std::size_t c = static_cast<std::size_t>(threadIdx.x); c < n_olr; c += 128) {
    float v = src[c];
    if (is_lap == 0 && b_olr_opt != nullptr)
      v += b_olr_opt[c];
    dst[c] = v;
  }
}

static __global__ __launch_bounds__(128) void scatter_q_val_lap_kernel(
    std::size_t bn,
    std::size_t D,
    const float* __restrict__ q_vl,  // [2 * bn, 32]
    float* __restrict__ q_tm_dst) {  // [bn, D + 2, 32]
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 128 + threadIdx.x;
  if (idx >= 2 * bn * 32)
    return;
  const std::size_t row = idx >> 5;
  const std::size_t c = idx & 31;
  const std::size_t is_lap = row / bn;
  const std::size_t tok = row - is_lap * bn;
  const std::size_t pl = is_lap ? (D + 1) : 0;
  q_tm_dst[(tok * (D + 2) + pl) * 32 + c] = q_vl[idx];
}

// --- Wide `hd = 64` Coalesced SMEM Attention Backward ---

template <typename T>
__global__ __launch_bounds__(128) void attn_bwd_wide_c64_p1_kernel(std::size_t B_c,
                                                                   std::size_t ne_sz,
                                                                   std::size_t H,
                                                                   std::size_t qk_dim,
                                                                   const T* __restrict__ K,
                                                                   const T* __restrict__ V,
                                                                   const T* __restrict__ probs,
                                                                   const T* __restrict__ dO,
                                                                   T inv_sqrt_qk,
                                                                   T* __restrict__ dQ,
                                                                   T* __restrict__ dB_hm,
                                                                   T* __restrict__ dB_ord) {
  constexpr int kTileJ = 16;
  const int ne = static_cast<int>(ne_sz);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t bh = static_cast<std::size_t>(blockIdx.y);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const std::size_t h = bh - b * H;
  const int i = static_cast<int>(blockIdx.x) * 4 + wid;
  const bool active = (i < ne);

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * 64;
  const T* K_bh = K + b * ne_sz * d_qk + h * qk_dim;
  const T* V_bh = V + b * ne_sz * d_v + h * 64;
  const T* P_bhi = probs + (bh * ne_sz + static_cast<std::size_t>(active ? i : 0)) * ne_sz;
  const T* dO_bhi = dO + (b * ne_sz + static_cast<std::size_t>(active ? i : 0)) * d_v + h * 64;

  __shared__ T sh_v[kTileJ][64];
  __shared__ T sh_k[kTileJ][16];
  extern __shared__ unsigned char smem_ds_raw[];
  T* sh_ds = reinterpret_cast<T*>(smem_ds_raw) + static_cast<std::size_t>(wid) * ne_sz;

  const T do0 = active ? detail_attn::af_ldg(dO_bhi + lane) : T(0);
  const T do1 = active ? detail_attn::af_ldg(dO_bhi + lane + 32) : T(0);

  T dot_i = T(0);
  for (int j0 = 0; j0 < ne; j0 += kTileJ) {
    const int tile_n = (j0 + kTileJ <= ne) ? kTileJ : (ne - j0);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + u * 128;
      const int jl = idx >> 6;
      const int d = idx & 63;
      if (jl < tile_n)
        sh_v[jl][d] = detail_attn::af_ldg(V_bh + static_cast<std::size_t>(j0 + jl) * d_v + d);
    }
    __syncthreads();
    if (active) {
      for (int jl = 0; jl < tile_n; ++jl) {
        const T ds = detail_attn::warp_sum_af<T>(detail_attn::af_fma(do0, sh_v[jl][lane], do1 * sh_v[jl][lane + 32]));
        if (lane == 0) {
          sh_ds[j0 + jl] = ds;
          dot_i = detail_attn::af_fma(detail_attn::af_ldg(P_bhi + j0 + jl), ds, dot_i);
        }
      }
    }
    __syncthreads();
  }
  dot_i = __shfl_sync(detail_attn::kFullMask, dot_i, 0);

  T dq_acc = T(0);
  for (int j0 = 0; j0 < ne; j0 += kTileJ) {
    const int tile_n = (j0 + kTileJ <= ne) ? kTileJ : (ne - j0);
    for (int idx = tid; idx < tile_n * static_cast<int>(qk_dim); idx += 128) {
      const int jl = idx / static_cast<int>(qk_dim);
      const int m = idx - jl * static_cast<int>(qk_dim);
      sh_k[jl][m] = detail_attn::af_ldg(K_bh + static_cast<std::size_t>(j0 + jl) * d_qk + m);
    }
    __syncthreads();
    if (active) {
      if (lane < tile_n) {
        const int j = j0 + lane;
        const T pij = detail_attn::af_ldg(P_bhi + j);
        const T db = pij * (sh_ds[j] - dot_i);
        sh_ds[j] = db;
        dB_hm[(bh * ne_sz + i) * ne_sz + j] = db;
        if (dB_ord != nullptr) {
          dB_ord[(b * ne_sz * ne_sz + static_cast<std::size_t>(i) * ne_sz + j) * H + h] = db;
        }
      }
      __syncwarp();
      if (lane < static_cast<int>(qk_dim)) {
        for (int jl = 0; jl < tile_n; ++jl) {
          dq_acc = detail_attn::af_fma(sh_ds[j0 + jl], sh_k[jl][lane], dq_acc);
        }
      }
    }
    __syncthreads();
  }
  if (active && lane < static_cast<int>(qk_dim)) {
    dQ[(b * ne_sz + i) * d_qk + h * qk_dim + lane] = dq_acc * inv_sqrt_qk;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void attn_bwd_wide_c64_p2_kernel(std::size_t B_c,
                                                                   std::size_t ne_sz,
                                                                   std::size_t n_upairs,
                                                                   std::size_t H,
                                                                   std::size_t qk_dim,
                                                                   const T* __restrict__ Q,
                                                                   const T* __restrict__ probs,
                                                                   const T* __restrict__ dO,
                                                                   const T* __restrict__ dB_hm,
                                                                   T inv_sqrt_qk,
                                                                   T* __restrict__ dK,
                                                                   T* __restrict__ dV,
                                                                   T* __restrict__ dB_sym_u) {
  constexpr int kTileI = 16;
  const int ne = static_cast<int>(ne_sz);
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t bh = static_cast<std::size_t>(blockIdx.y);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const std::size_t h = bh - b * H;
  const int j = static_cast<int>(blockIdx.x) * 4 + wid;
  const bool active = (j < ne);

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * 64;
  const T* Q_bh = Q + b * ne_sz * d_qk + h * qk_dim;
  const T* dO_bh = dO + b * ne_sz * d_v + h * 64;
  const T* P_bh = probs + bh * ne_sz * ne_sz;
  const T* dB_bh = dB_hm + bh * ne_sz * ne_sz;

  __shared__ T sh_q[kTileI][16];
  __shared__ T sh_do[kTileI][64];

  T dk_acc = T(0);
  T dv0 = T(0), dv1 = T(0);
  for (int i0 = 0; i0 < ne; i0 += kTileI) {
    const int tile_n = (i0 + kTileI <= ne) ? kTileI : (ne - i0);
    for (int idx = tid; idx < tile_n * static_cast<int>(qk_dim); idx += 128) {
      const int il = idx / static_cast<int>(qk_dim);
      const int m = idx - il * static_cast<int>(qk_dim);
      sh_q[il][m] = detail_attn::af_ldg(Q_bh + static_cast<std::size_t>(i0 + il) * d_qk + m);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int idx = tid + u * 128;
      const int il = idx >> 6;
      const int d = idx & 63;
      if (il < tile_n)
        sh_do[il][d] = detail_attn::af_ldg(dO_bh + static_cast<std::size_t>(i0 + il) * d_v + d);
    }
    __syncthreads();
    if (active) {
      for (int il = 0; il < tile_n; ++il) {
        const int ii = i0 + il;
        const T db = detail_attn::af_ldg(dB_bh + static_cast<std::size_t>(ii) * ne_sz + j);
        const T pij = detail_attn::af_ldg(P_bh + static_cast<std::size_t>(ii) * ne_sz + j);
        if (lane < static_cast<int>(qk_dim)) {
          dk_acc = detail_attn::af_fma(db, sh_q[il][lane], dk_acc);
        }
        dv0 = detail_attn::af_fma(pij, sh_do[il][lane], dv0);
        dv1 = detail_attn::af_fma(pij, sh_do[il][lane + 32], dv1);
      }
    }
    __syncthreads();
  }

  (void)inv_sqrt_qk;  // Q is already pre-scaled by inv_sqrt_qk at all eval_param_grad_chunk call sites.
  if (active) {
    if (lane < static_cast<int>(qk_dim)) {
      dK[(b * ne_sz + j) * d_qk + h * qk_dim + lane] = dk_acc;
    }
    dV[(b * ne_sz + j) * d_v + h * 64 + lane] = dv0;
    dV[(b * ne_sz + j) * d_v + h * 64 + lane + 32] = dv1;
    if (dB_sym_u != nullptr) {
      for (int ii = lane; ii < j; ii += 32) {
        const std::size_t pair_idx = static_cast<std::size_t>(ii) * ne_sz -
                                     (static_cast<std::size_t>(ii) * (ii + 1)) / 2 +
                                     static_cast<std::size_t>(j - ii - 1);
        const T sym = detail_attn::af_ldg(dB_bh + static_cast<std::size_t>(ii) * ne_sz + j) +
                      detail_attn::af_ldg(dB_bh + static_cast<std::size_t>(j) * ne_sz + ii);
        dB_sym_u[(b * n_upairs + pair_idx) * H + h] = sym;
      }
    }
  }
}

}  // namespace detail_tc

// =============================================================================
// Public Launchers for Exact TC GEMM, Fused Dense Steps, and Wide Attn Bwd
// =============================================================================

template <typename T>
inline bool is_non_dmma_sm80_plus(const CudaContext& ctx) {
  return ctx.props().major == 8 && ctx.props().minor >= 6;
}

template <typename T>
inline bool can_use_exact_tc(const CudaContext& ctx) {
  if (ctx.props().major < 8)
    return false;
  if constexpr (std::is_same_v<T, float>) {
    // The three products omit lo(A)*lo(B); this is not an IEEE FP32 FMA.
    return ctx.matmul_precision() != MatmulPrecision::kPedanticFp32;
  } else {
    // Exact 16-mod Ozaki-II INT8 TC wins hugely on non-DMMA sm_86/sm_89 (RTX 4090 / L4),
    // while DMMA datacenter GPUs (A100 sm_80, H100 sm_90) use native IEEE-FP64 DMMA (19.5/67 TFLOP/s)!
    return is_non_dmma_sm80_plus<double>(ctx);
  }
}

template <typename T>
inline bool can_use_exact_tc_c256(const CudaContext& ctx) {
  return can_use_exact_tc<T>(ctx);
}

template <typename T>
inline bool linear_tc(CudaContext& ctx,
                      std::size_t M,
                      std::size_t N,
                      std::size_t K,
                      const T* A,
                      std::size_t ldA,
                      const T* W,
                      std::size_t ldW,
                      T* C,
                      std::size_t ldC,
                      T beta) {
  if (!can_use_exact_tc<T>(ctx) || M == 0 || N == 0 || K == 0)
    return false;
  if (ldA < K || ldW < N || ldC < N)
    return false;
  const std::size_t max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (N > std::size_t(65535) * 128u || K > (std::size_t(1) << 20) || ldA > max_int || ldW > max_int || ldC > max_int) {
    return false;
  }
  if constexpr (std::is_same_v<T, float>) {
    if (beta != 0.0f && beta != 1.0f)
      return false;
    // 3-stage `cp.async` `64x128` exact `3x-FP16` TC beats cuBLAS SGEMM on sm_80+ once compute
    // dominates quantizer traffic (`K * N >= 4096`, `K >= 32`, `N >= 32`, `M >= 512`).
    // On Hopper (sm_90, 67 TFLOP/s FP32 FFMA), SGEMM is already memory-bound for narrow `K`/`N`
    // (`K <= 128`), so skipping the extra 3x-FP16 activation split HBM pass is strictly faster.
    if (M < 512 || N < 32 || K < 32 || K * N < 4096)
      return false;
    if (!detail_attn::disable_fast_dense_v() && ctx.props().major >= 9 && K <= 128 && N <= 128) {
      return false;
    }
    const std::size_t K_pad = (K + 15u) & ~std::size_t(15u);
    DeviceArenaScope sc(ctx.arena());
    __half* A_hi = ctx.arena().alloc<__half>(M * K_pad);
    __half* A_lo = ctx.arena().alloc<__half>(M * K_pad);
    float* scA = ctx.arena().alloc<float>(M);
    __half* B_hi = ctx.arena().alloc<__half>(N * K_pad);
    __half* B_lo = ctx.arena().alloc<__half>(N * K_pad);
    float* scB = ctx.arena().alloc<float>(N);
    if (K == 256 && ldA == 256 && (reinterpret_cast<std::uintptr_t>(A) % 16u == 0u)) {
      detail_tc::split_activations_3xfp16_c256_kernel<<<static_cast<unsigned int>((M + 7) / 8), 256, 0, ctx.stream()>>>(
          M, A, A_hi, A_lo, scA);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_tc::split_activations_3xfp16_kernel<<<static_cast<unsigned int>((M + 7) / 8), 256, 0, ctx.stream()>>>(
          M, static_cast<int>(K), static_cast<int>(K_pad), A, static_cast<int>(ldA), A_hi, A_lo, scA);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    detail_tc::split_weights_3xfp16_kernel<<<static_cast<unsigned int>((N + 3) / 4), 128, 0, ctx.stream()>>>(
        static_cast<int>(K), static_cast<int>(K_pad), static_cast<int>(N), W, static_cast<int>(ldW), B_hi, B_lo, scB);
    FERMINET_CUDA_LAUNCH_CHECK();
    const dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((N + 127) / 128));
    if (beta == 1.0f) {
      detail_tc::gemm_3xfp16_sm80_64x128_kernel<true><<<grid, 256, 0, ctx.stream()>>>(
          M, static_cast<int>(N), static_cast<int>(K_pad), A_hi, A_lo, scA, B_hi, B_lo, scB, C, static_cast<int>(ldC));
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_tc::gemm_3xfp16_sm80_64x128_kernel<false><<<grid, 256, 0, ctx.stream()>>>(
          M, static_cast<int>(N), static_cast<int>(K_pad), A_hi, A_lo, scA, B_hi, B_lo, scB, C, static_cast<int>(ldC));
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return true;
  } else {
    if (beta != 0.0)
      return false;
    if (!is_non_dmma_sm80_plus<T>(ctx))
      return false;
    // Exact 16-mod Ozaki-II INT8 TC on non-DMMA sm_86/sm_89:
    // `scale_bits = 57` is CRT-exact for `K <= 512`; `56` extends exactness up to `K <= 2048`.
    // Narrow, ill-conditioned projections (`N < 32`, < 1 warp column in `64x128`) amplify
    // Ozaki row quantization in Jet/VJP.
    if (M < 128 || N < 32 || K < 128 || K > 2048)
      return false;
    const std::size_t K_pad = (K + 63u) & ~std::size_t(63u);
    const int scale_bits = (K <= 512) ? detail_tc::kOzScaleBits : (detail_tc::kOzScaleBits - 1);
    DeviceArenaScope sc(ctx.arena());
    int8_t* A_mod = ctx.arena().alloc<int8_t>(static_cast<std::size_t>(detail_tc::kOzNumMod) * M * K_pad);
    int* expA = ctx.arena().alloc<int>(M);
    int8_t* B_mod = ctx.arena().alloc<int8_t>(static_cast<std::size_t>(detail_tc::kOzNumMod) * N * K_pad);
    int* expB = ctx.arena().alloc<int>(N);
    if (K == 256 && ldA == 256 && scale_bits == detail_tc::kOzScaleBits &&
        (reinterpret_cast<std::uintptr_t>(A) % 16u == 0u)) {
      detail_tc::encode_a_ozaki_c256_kernel<<<static_cast<unsigned int>((M + 3) / 4), 128, 0, ctx.stream()>>>(
          M, A, A_mod, expA);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_tc::encode_a_ozaki_kernel<<<static_cast<unsigned int>((M + 3) / 4), 128, 0, ctx.stream()>>>(
          M, static_cast<int>(K), static_cast<int>(K_pad), A, static_cast<int>(ldA), A_mod, expA, scale_bits);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    detail_tc::preencode_b_t_ozaki_kernel<<<static_cast<unsigned int>((N + 3) / 4), 128, 0, ctx.stream()>>>(
        static_cast<int>(K), static_cast<int>(K_pad), static_cast<int>(N), W, static_cast<int>(ldW), B_mod, expB,
        scale_bits);
    FERMINET_CUDA_LAUNCH_CHECK();
    const dim3 grid(static_cast<unsigned int>((M + 63) / 64), static_cast<unsigned int>((N + 127) / 128));
    detail_tc::gemm_ozaki_sm80_64x128_kernel<<<grid, 512, 0, ctx.stream()>>>(
        M, static_cast<int>(N), static_cast<int>(K_pad), scale_bits, A_mod, expA, B_mod, expB, C,
        static_cast<int>(ldC));
    FERMINET_CUDA_LAUNCH_CHECK();
    return true;
  }
}

template <typename T>
inline bool
linear_tc_c256(CudaContext& ctx, std::size_t M, std::size_t N, const T* A, const T* W, std::size_t ldW, T* C) {
  return linear_tc<T>(ctx, M, N, 256, A, 256, W, ldW, C, N);
}

// Reconstruct `a_tm = a_prev + o_d` in-place (val + grad + lap) for DMMA GPUs (`A100/H100 FP64`)
// so `d_idx >= 1` uses fast Compact Dense Attention v2 + native DMMA `W_aa` + `Vec2` fused norm!
template <typename T>
inline void launch_reconstruct_dense_attn_inplace_c256(CudaContext& ctx,
                                                       std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t ns0,
                                                       const CompactDenseState<T>& dn_st,
                                                       ConstDeviceJetView<T> v_d_5p,
                                                       const T* q_tm,
                                                       T* a_tm) {
  const std::size_t bn = B_c * ne;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  // Add `o_d` and `lo_d` to `pl = 0` and `pl = D + 1`, then reconstruct `pl = 1..D`!
  DeviceArenaScope sc(ctx.arena());
  T* a_vl = ctx.arena().alloc<T>(2 * bn * 256);
  detail_tc::waa_val_lap_prep_c256_kernel<T, false><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
      B_c, ne, a_tm, nullptr, nullptr, dn_st.o_d, dn_st.lo_d, a_vl, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
  // Copy `pl = 0` and `pl = D + 1` back into `a_tm` using `a_vl` (tiny 2*bn rows)
  // Note: `scatter_val_lap_tm_c256` below or simple 2D copy — inline kernel via `finalize`?
  // Even simpler: copy `a_vl[0..bn-1]` -> `pl=0` and `a_vl[bn..2*bn-1]` -> `pl=D+1` via `cudaMemcpy2DAsync`!
  FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm, n_pl * 256 * sizeof(T), a_vl, 256 * sizeof(T), 256 * sizeof(T), bn,
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm + (D + 1) * 256, n_pl * 256 * sizeof(T), a_vl + bn * 256, 256 * sizeof(T),
                                        256 * sizeof(T), bn, cudaMemcpyDeviceToDevice, ctx.stream()));
  const dim3 recon_grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
  detail_tc::reconstruct_grad_and_encode_c256_kernel<T, false><<<recon_grid, 128, 0, ctx.stream()>>>(
      B_c, ne, ns0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dn_st.s_d,
      dn_st.gamma_d, dn_st.o_d, dn_st.d_d, dn_st.M_hm, v_d_5p, q_tm, a_tm, nullptr, nullptr, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
inline bool launch_fused_compact_waa_tanh_rmsnorm_tc_c256(
    CudaContext& ctx,
    std::size_t B_c,
    std::size_t ne,
    const CompactL0State<T>* l0_opt,  // non-null for `d == 0`
    const CompactDenseState<T>& dn_st,
    ConstDeviceJetView<T> v_d_5p,
    const T* q_tm,
    const T* norm0_scale_opt,
    const T* w_aa,
    ConstDeviceJetView<T> hg_5p,
    const T* bias_opt,
    const T* norm_scale_opt,
    T* a_tm,
    T* a_spin_ec_out,
    const T* w_qa_next_opt,  // non-null to fuse `a_d @ W_qa[d+1] -> q_tm_next_out` (`32` cols!)
    T* q_tm_next_out,
    const T* w_olr0_opt,  // non-null to fuse `a_d @ W_olr[ch] -> p_raw_tm_out` (`n_olr` cols!)
    const T* w_olr1_opt,
    const T* b_olr0_opt,
    const T* b_olr1_opt,
    std::size_t n_olr,
    T* p_raw_tm_out,
    std::size_t ns0,
    std::size_t ns1,
    T* saved_attended,
    T* saved_tanh,
    T* saved_pre,
    T* saved_post) {
  if (!can_use_exact_tc_c256<T>(ctx))
    return false;
  DeviceArenaScope sc(ctx.arena());
  const std::size_t D = 3 * ne;
  const std::size_t bn = B_c * ne;
  const std::size_t M_grad = bn * D;
  const bool from_l0 = (l0_opt != nullptr);
  const bool use_norm = (norm_scale_opt != nullptr);
  const bool fuse_olr = std::is_same_v<T, float> && (p_raw_tm_out != nullptr) && (w_olr0_opt != nullptr) &&
                        (n_olr >= 128) && ((n_olr % 128) == 0);
  const bool fuse_wqa =
      std::is_same_v<T, float> && (!fuse_olr) && (w_qa_next_opt != nullptr) && (q_tm_next_out != nullptr);
  const bool write_spin = (!fuse_olr) && (!fuse_wqa) && (a_spin_ec_out != nullptr);

  // 1. Prep `val` + `lap` (`2 * bn` rows) and tiny GEMM by `W_aa`
  T* a_val_lap = ctx.arena().alloc<T>(2 * bn * 256);
  T* ha_val_lap = ctx.arena().alloc<T>(2 * bn * 256);
  if (from_l0) {
    detail_tc::waa_val_lap_prep_c256_kernel<T, true><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
        B_c, ne, a_tm, l0_opt->y0_val, l0_opt->y0_lap, dn_st.o_d, dn_st.lo_d, a_val_lap, saved_attended);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    detail_tc::waa_val_lap_prep_c256_kernel<T, false><<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
        B_c, ne, a_tm, nullptr, nullptr, dn_st.o_d, dn_st.lo_d, a_val_lap, saved_attended);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (!linear_tc_c256<T>(ctx, 2 * bn, 256, a_val_lap, w_aa, 256, ha_val_lap)) {
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * bn, 256, 256, T(1), a_val_lap, 256,
                  w_aa, 256, T(0), ha_val_lap, 256);
  }

  // 2. Per-token `val` `tanh + RMSNorm` + zero `gn2/ly/sum_quad`
  T* tok_dt = ctx.arena().alloc<T>(bn * 256);
  T* tok_d2t = ctx.arena().alloc<T>(bn * 256);
  T* tok_yu = ctx.arena().alloc<T>(bn * 256);
  T* tok_s_val = ctx.arena().alloc<T>(bn);
  T* tok_gn2 = ctx.arena().alloc<T>(bn * 256);
  T* tok_ly = ctx.arena().alloc<T>(bn * 256);
  T* tok_sum_quad = ctx.arena().alloc<T>(bn);
  T* y_val_lap = (fuse_olr || fuse_wqa) ? ctx.arena().alloc<T>(2 * bn * 256) : nullptr;

  auto launch_val_norm = [&](auto tag_norm, auto tag_spin) {
    detail_tc::waa_val_tanh_rmsnorm_c256_kernel<T, decltype(tag_norm)::value, decltype(tag_spin)::value>
        <<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
            B_c, ne, a_val_lap, ha_val_lap, hg_5p, bias_opt, norm_scale_opt, tok_dt, tok_d2t, tok_yu, tok_s_val,
            tok_gn2, tok_ly, tok_sum_quad, a_tm, a_spin_ec_out, y_val_lap, ns0, saved_tanh, saved_pre, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  if (use_norm) {
    if (write_spin)
      launch_val_norm(std::true_type{}, std::true_type{});
    else
      launch_val_norm(std::true_type{}, std::false_type{});
  } else {
    if (write_spin)
      launch_val_norm(std::false_type{}, std::true_type{});
    else
      launch_val_norm(std::false_type{}, std::false_type{});
  }

  // 3. Reconstruct `a_att` & pre-encode spin-grouped flat rows -> 3-stage `cp.async` Mega-Kernel!
  const dim3 recon_grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
  const std::size_t ns_eff0 = (ns0 + ns1 == ne) ? ns0 : ne;
  const std::size_t ns_eff1 = ne - ns_eff0;

  if constexpr (std::is_same_v<T, float>) {
    __half* A_hi = ctx.arena().alloc<__half>(M_grad * 256);
    __half* A_lo = ctx.arena().alloc<__half>(M_grad * 256);
    float* scA = ctx.arena().alloc<float>(M_grad);
    __half* B_hi = ctx.arena().alloc<__half>(256 * 256);
    __half* B_lo = ctx.arena().alloc<__half>(256 * 256);
    float* scB = ctx.arena().alloc<float>(256);

    detail_tc::split_weights_3xfp16_kernel<<<256 / 4, 128, 0, ctx.stream()>>>(256, 256, 256, w_aa, 256, B_hi, B_lo,
                                                                              scB);
    FERMINET_CUDA_LAUNCH_CHECK();

    __half *W0_hi = nullptr, *W0_lo = nullptr, *W1_hi = nullptr, *W1_lo = nullptr;
    float *scW0 = nullptr, *scW1 = nullptr;
    int ep_cols = 0;
    float* ep_out = nullptr;
    if (fuse_olr) {
      ep_cols = static_cast<int>(n_olr);
      ep_out = p_raw_tm_out;
      W0_hi = ctx.arena().alloc<__half>(n_olr * 256);
      W0_lo = ctx.arena().alloc<__half>(n_olr * 256);
      scW0 = ctx.arena().alloc<float>(n_olr);
      detail_tc::split_weights_3xfp16_kernel<<<static_cast<unsigned int>((n_olr + 3) / 4), 128, 0, ctx.stream()>>>(
          256, 256, ep_cols, w_olr0_opt, ep_cols, W0_hi, W0_lo, scW0);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (ns_eff1 > 0 && w_olr1_opt != nullptr) {
        W1_hi = ctx.arena().alloc<__half>(n_olr * 256);
        W1_lo = ctx.arena().alloc<__half>(n_olr * 256);
        scW1 = ctx.arena().alloc<float>(n_olr);
        detail_tc::split_weights_3xfp16_kernel<<<static_cast<unsigned int>((n_olr + 3) / 4), 128, 0, ctx.stream()>>>(
            256, 256, ep_cols, w_olr1_opt, ep_cols, W1_hi, W1_lo, scW1);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (fuse_wqa) {
      ep_cols = 32;
      ep_out = q_tm_next_out;
      W0_hi = ctx.arena().alloc<__half>(32 * 256);
      W0_lo = ctx.arena().alloc<__half>(32 * 256);
      scW0 = ctx.arena().alloc<float>(32);
      detail_tc::split_weights_3xfp16_kernel<<<32 / 4, 128, 0, ctx.stream()>>>(256, 256, 32, w_qa_next_opt, 32, W0_hi,
                                                                               W0_lo, scW0);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (from_l0) {
      detail_tc::reconstruct_grad_and_encode_c256_kernel<float, true><<<recon_grid, 128, 0, ctx.stream()>>>(
          B_c, ne, ns_eff0, l0_opt->s0, l0_opt->gamma0, l0_opt->s0_val, l0_opt->alpha0, norm0_scale_opt, l0_opt->o0,
          l0_opt->d0, l0_opt->v0_hm, l0_opt->dv0_hm, dn_st.s_d, dn_st.gamma_d, dn_st.o_d, dn_st.d_d, dn_st.M_hm, v_d_5p,
          q_tm, a_tm, A_hi, A_lo, scA);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_tc::reconstruct_grad_and_encode_c256_kernel<float, false><<<recon_grid, 128, 0, ctx.stream()>>>(
          B_c, ne, ns_eff0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dn_st.s_d,
          dn_st.gamma_d, dn_st.o_d, dn_st.d_d, dn_st.M_hm, v_d_5p, q_tm, a_tm, A_hi, A_lo, scA);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const std::size_t tiles0 = (B_c * ns_eff0 * D + 63) / 64;
    const std::size_t tiles1 = (B_c * ns_eff1 * D + 63) / 64;
    const unsigned int n_blks = static_cast<unsigned int>(tiles0 + tiles1);
    auto launch_v2 = [&](auto tag_norm, auto tag_mode) -> bool {
      auto kern =
          detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<decltype(tag_norm)::value, decltype(tag_mode)::value>;
      if (!configure_kernel_smem(ctx, kern, detail_tc::kFusedWaa3xFp16V2SmemBytes))
        return false;
      kern<<<n_blks, 512, detail_tc::kFusedWaa3xFp16V2SmemBytes, ctx.stream()>>>(
          B_c, ne, ns_eff0, tiles0, A_hi, A_lo, scA, B_hi, B_lo, scB, hg_5p, norm_scale_opt, tok_dt, tok_yu, tok_s_val,
          tok_gn2, tok_ly, tok_sum_quad, a_tm, a_spin_ec_out, W0_hi, W0_lo, scW0, W1_hi, W1_lo, scW1, ep_cols, ep_out,
          nullptr, nullptr, nullptr, false);
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    };
    if (fuse_olr) {
      if (!(use_norm ? launch_v2(std::true_type{}, std::integral_constant<int, 3>{})
                     : launch_v2(std::false_type{}, std::integral_constant<int, 3>{}))) {
        return false;
      }
    } else if (fuse_wqa) {
      if (!(use_norm ? launch_v2(std::true_type{}, std::integral_constant<int, 1>{})
                     : launch_v2(std::false_type{}, std::integral_constant<int, 1>{}))) {
        return false;
      }
    } else if (write_spin) {
      if (!(use_norm ? launch_v2(std::true_type{}, std::integral_constant<int, 2>{})
                     : launch_v2(std::false_type{}, std::integral_constant<int, 2>{}))) {
        return false;
      }
    } else {
      if (!(use_norm ? launch_v2(std::true_type{}, std::integral_constant<int, 0>{})
                     : launch_v2(std::false_type{}, std::integral_constant<int, 0>{}))) {
        return false;
      }
    }
  } else {
    int8_t* A_mod = ctx.arena().alloc<int8_t>(static_cast<std::size_t>(detail_tc::kOzNumMod) * M_grad * 256);
    int* expA = ctx.arena().alloc<int>(M_grad);
    int8_t* B_mod = ctx.arena().alloc<int8_t>(static_cast<std::size_t>(detail_tc::kOzNumMod) * 256 * 256);
    int* expB = ctx.arena().alloc<int>(256);
    detail_tc::preencode_b_t_ozaki_kernel<<<256 / 4, 128, 0, ctx.stream()>>>(256, 256, 256, w_aa, 256, B_mod, expB,
                                                                             detail_tc::kOzScaleBits);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (from_l0) {
      detail_tc::reconstruct_grad_and_encode_c256_kernel<double, true><<<recon_grid, 128, 0, ctx.stream()>>>(
          B_c, ne, ns_eff0, l0_opt->s0, l0_opt->gamma0, l0_opt->s0_val, l0_opt->alpha0, norm0_scale_opt, l0_opt->o0,
          l0_opt->d0, l0_opt->v0_hm, l0_opt->dv0_hm, dn_st.s_d, dn_st.gamma_d, dn_st.o_d, dn_st.d_d, dn_st.M_hm, v_d_5p,
          q_tm, a_tm, A_mod, nullptr, expA);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_tc::reconstruct_grad_and_encode_c256_kernel<double, false><<<recon_grid, 128, 0, ctx.stream()>>>(
          B_c, ne, ns_eff0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dn_st.s_d,
          dn_st.gamma_d, dn_st.o_d, dn_st.d_d, dn_st.M_hm, v_d_5p, q_tm, a_tm, A_mod, nullptr, expA);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const std::size_t tiles0 = (B_c * ns_eff0 * D + 31) / 32;
    const std::size_t tiles1 = (B_c * ns_eff1 * D + 31) / 32;
    const unsigned int n_blks = static_cast<unsigned int>(tiles0 + tiles1);
    auto launch_oz = [&](auto tag_norm, auto tag_spin) {
      detail_tc::fused_waa_tanh_rmsnorm_ozaki_c256_kernel<decltype(tag_norm)::value, decltype(tag_spin)::value>
          <<<n_blks, 512, 0, ctx.stream()>>>(B_c, ne, ns_eff0, tiles0, A_mod, expA, B_mod, expB, hg_5p, norm_scale_opt,
                                             tok_dt, tok_yu, tok_s_val, tok_gn2, tok_ly, tok_sum_quad, a_tm,
                                             a_spin_ec_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    };
    if (write_spin) {
      if (use_norm)
        launch_oz(std::true_type{}, std::true_type{});
      else
        launch_oz(std::false_type{}, std::true_type{});
    } else {
      if (use_norm)
        launch_oz(std::true_type{}, std::false_type{});
      else
        launch_oz(std::false_type{}, std::false_type{});
    }
  }

  // 4. Finalize `pl = D + 1` Laplacian plane
  auto launch_lap = [&](auto tag_norm, auto tag_spin) {
    detail_tc::finalize_lap_c256_kernel<T, decltype(tag_norm)::value, decltype(tag_spin)::value>
        <<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(B_c, ne, a_val_lap, ha_val_lap, hg_5p, norm_scale_opt,
                                                                  tok_dt, tok_d2t, tok_yu, tok_s_val, tok_gn2, tok_ly,
                                                                  tok_sum_quad, a_tm, a_spin_ec_out, y_val_lap, ns0);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  if (use_norm) {
    if (write_spin)
      launch_lap(std::true_type{}, std::true_type{});
    else
      launch_lap(std::true_type{}, std::false_type{});
  } else {
    if (write_spin)
      launch_lap(std::false_type{}, std::true_type{});
    else
      launch_lap(std::false_type{}, std::false_type{});
  }

  // 5. If `fuse_olr` or `fuse_wqa`, project tiny `pl = 0` & `pl = D + 1` (`2 * bn` rows)!
  if constexpr (std::is_same_v<T, float>) {
    if (fuse_olr) {
      float* y_ch = ctx.arena().alloc<float>(B_c * 2 * ne * 256);
      float* p_ch_vl = ctx.arena().alloc<float>(B_c * 2 * ne * n_olr);
      const std::size_t n_pl = D + 2;
      auto proj_vl = [&](std::size_t s0_c, std::size_t ns_c, const float* w_c, const float* b_c) {
        if (ns_c == 0)
          return;
        detail_tc::pack_y_val_lap_spin_kernel<<<static_cast<unsigned int>(B_c * 2 * ns_c), 128, 0, ctx.stream()>>>(
            B_c, ne, ns_c, s0_c, y_val_lap, y_ch);
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<float>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * 2 * ns_c, n_olr, 256, 1.0f,
                          y_ch, 256, w_c, n_olr, 0.0f, p_ch_vl, n_olr);
        detail_tc::scatter_p_val_lap_spin_kernel<<<static_cast<unsigned int>(B_c * 2 * ns_c), 128, 0, ctx.stream()>>>(
            B_c, D, ns_c, n_olr, p_ch_vl, b_c, p_raw_tm_out + s0_c * B_c * n_pl * n_olr);
        FERMINET_CUDA_LAUNCH_CHECK();
      };
      proj_vl(0, ns_eff0, w_olr0_opt, b_olr0_opt);
      if (ns_eff1 > 0 && w_olr1_opt != nullptr)
        proj_vl(ns_eff0, ns_eff1, w_olr1_opt, b_olr1_opt);
    } else if (fuse_wqa) {
      // Also write `y_val_lap` into `a_tm` (`pl = 0` and `pl = D + 1`) AND project `q_val_lap`!
      const std::size_t n_pl = D + 2;
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm, n_pl * 256 * sizeof(float), y_val_lap, 256 * sizeof(float),
                                            256 * sizeof(float), bn, cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm + (D + 1) * 256, n_pl * 256 * sizeof(float), y_val_lap + bn * 256,
                                            256 * sizeof(float), 256 * sizeof(float), bn, cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      float* q_vl = ctx.arena().alloc<float>(2 * bn * 32);
      blas::gemm<float>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * bn, 32, 256, 1.0f, y_val_lap,
                        256, w_qa_next_opt, 32, 0.0f, q_vl, 32);
      detail_tc::
          scatter_q_val_lap_kernel<<<static_cast<unsigned int>((2 * bn * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              bn, D, q_vl, q_tm_next_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
  return true;
}

template <typename T>
inline bool can_use_attn_bwd_wide_c64(const CudaContext& ctx,
                                      std::size_t ne,
                                      std::size_t qk_dim,
                                      std::size_t heads_dim) {
  if (heads_dim != 64 || qk_dim == 0 || qk_dim > 16 || ne == 0 || ne > 256)
    return false;
  const std::size_t dyn_smem = 4 * ne * sizeof(T);
  const std::size_t static_smem = (16 * 64 + 16 * 16) * sizeof(T);
  return dyn_smem + static_smem <= ctx.props().shared_mem_per_block;
}

template <typename T>
inline void launch_attn_bwd_wide_c64(CudaContext& ctx,
                                     std::size_t B_c,
                                     std::size_t ne,
                                     std::size_t H,
                                     std::size_t qk_dim,
                                     const T* Q,
                                     const T* K,
                                     const T* V,
                                     const T* probs,
                                     const T* dO,
                                     T inv_sqrt_qk,
                                     T* dQ,
                                     T* dK,
                                     T* dV,
                                     T* dB_sym_u,
                                     T* dB_ord) {
  DeviceArenaScope sc(ctx.arena());
  T* dB_hm = ctx.arena().alloc<T>(B_c * H * ne * ne);
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const dim3 grid(static_cast<unsigned int>((ne + 3) / 4), static_cast<unsigned int>(B_c * H));
  const std::size_t smem_p1 = 4 * ne * sizeof(T);
  detail_tc::attn_bwd_wide_c64_p1_kernel<T>
      <<<grid, 128, smem_p1, ctx.stream()>>>(B_c, ne, H, qk_dim, K, V, probs, dO, inv_sqrt_qk, dQ, dB_hm, dB_ord);
  FERMINET_CUDA_LAUNCH_CHECK();
  detail_tc::attn_bwd_wide_c64_p2_kernel<T><<<grid, 128, 0, ctx.stream()>>>(B_c, ne, n_upairs, H, qk_dim, Q, probs, dO,
                                                                            dB_hm, inv_sqrt_qk, dK, dV, dB_sym_u);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// =============================================================================
// Dense-V Multi-Reference Sparse-Laplacian Attention Jet (`Q(g), K(g)` 5p +
// 8p `pair_bias` + Dense `V(g + a)`) — Zero `(3N, H, N, N)`, Strict O(N^3)
// + Fused TC-256 `W_aa + tanh_res + RMSNorm (+ W_qa / W_olr)` Launcher
// =============================================================================
namespace detail_dense_v {

template <typename T>
__global__ void dense_v_sparse_scores_jet_kernel(std::size_t B_c,
                                                 std::size_t ne_sz,
                                                 std::size_t H_sz,
                                                 std::size_t qk_dim,
                                                 int warps_per_cta,
                                                 ConstDeviceJetView<T> q_5p,
                                                 ConstDeviceJetView<T> k_5p,
                                                 const T* __restrict__ b_hm_all,
                                                 std::size_t h_tot,
                                                 std::size_t bias_col0,
                                                 T* __restrict__ s_out,
                                                 T* __restrict__ dqk_c_s_out,
                                                 T* __restrict__ s_qdk_out,
                                                 T* __restrict__ ls_out,
                                                 T* __restrict__ saved_probs) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t row_hi =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(warps_per_cta) + static_cast<std::size_t>(wid);
  if (row_hi >= B_c * H_sz * ne_sz)
    return;

  const std::size_t i = row_hi % ne_sz;
  const std::size_t bh = row_hi / ne_sz;
  const std::size_t h = bh % H_sz;
  const std::size_t b = bh / H_sz;

  const std::size_t d_qk = H_sz * qk_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne_sz * ne_sz;

  extern __shared__ unsigned char smem_raw[];
  T* scr = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * (8 * ne_sz);
  T* s_arr = scr;
  T* dqk = s_arr + ne_sz;
  T* qdk = dqk + 3 * ne_sz;
  T* lz = qdk + 3 * ne_sz;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* qix = q_5p.val_ptr(b) + i * d_qk + qh0;
  const T* qil = q_5p.lap_ptr(b) + i * d_qk + qh0;
  const T* qig[3] = {q_5p.grad_ptr(b, 0) + i * d_qk + qh0, q_5p.grad_ptr(b, 1) + i * d_qk + qh0,
                     q_5p.grad_ptr(b, 2) + i * d_qk + qh0};

  T max_z = detail_attn::af_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    T z = (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + i * ne_sz + j) : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      z = detail_attn::af_fma(qix[m], kjx[m], z);
    }
    s_arr[j] = z;
    if (z > max_z)
      max_z = z;
  }
  max_z = detail_attn::warp_max_af<T>(max_z);

  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    const T e = detail_attn::af_exp(s_arr[j] - max_z);
    s_arr[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / detail_attn::warp_sum_af<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    const T sj = s_arr[j] * inv_s;
    s_arr[j] = sj;
    s_out[row_hi * ne_sz + j] = sj;
    if (saved_probs != nullptr)
      saved_probs[row_hi * ne_sz + j] = sj;
  }
  __syncwarp();

  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    const T* kjx = k_5p.val_ptr(b) + j * d_qk + qh0;
    const T* kjl = k_5p.lap_ptr(b) + j * d_qk + qh0;
    T lzj = (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + 7 * nn + i * ne_sz + j) : T(0);
    for (std::size_t m = 0; m < qk_dim; ++m) {
      lzj = detail_attn::af_fma(qil[m], kjx[m], lzj);
      lzj = detail_attn::af_fma(qix[m], kjl[m], lzj);
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T* kjg = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + j * d_qk + qh0;
      T d_q =
          (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne_sz + j) : T(0);
      T d_k =
          (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne_sz + j) : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        d_q = detail_attn::af_fma(qig[c][m], kjx[m], d_q);
        d_k = detail_attn::af_fma(qix[m], kjg[m], d_k);
        if (j == i)
          lzj = detail_attn::af_fma(T(2) * qig[c][m], kjg[m], lzj);
      }
      dqk[static_cast<std::size_t>(c) * ne_sz + j] = d_q;
      qdk[static_cast<std::size_t>(c) * ne_sz + j] = d_k;
    }
    lz[j] = lzj;
  }
  __syncwarp();

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    T mean_dq = T(0);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
      mean_dq = detail_attn::af_fma(s_arr[j], dqk[static_cast<std::size_t>(c) * ne_sz + j], mean_dq);
    }
    mean_dq = detail_attn::warp_sum_af<T>(mean_dq);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
      const T dqc = dqk[static_cast<std::size_t>(c) * ne_sz + j] - mean_dq;
      dqk[static_cast<std::size_t>(c) * ne_sz + j] = dqc;
      dqk_c_s_out[(row_hi * 3 + static_cast<std::size_t>(c)) * ne_sz + j] = s_arr[j] * dqc;
      s_qdk_out[(row_hi * 3 + static_cast<std::size_t>(c)) * ne_sz + j] =
          s_arr[j] * qdk[static_cast<std::size_t>(c) * ne_sz + j];
    }
  }
  __syncwarp();

  T sum_s2_qdk2 = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    const T q0 = qdk[j], q1 = qdk[ne_sz + j], q2 = qdk[2 * ne_sz + j];
    const T qsq = q0 * q0 + q1 * q1 + q2 * q2;
    sum_s2_qdk2 = detail_attn::af_fma(s_arr[j] * s_arr[j], qsq, sum_s2_qdk2);
  }
  sum_s2_qdk2 = detail_attn::warp_sum_af<T>(sum_s2_qdk2);

  const T s_ii = s_arr[i];
  const T qdk_i0 = qdk[i];
  const T qdk_i1 = qdk[ne_sz + i];
  const T qdk_i2 = qdk[2 * ne_sz + i];
  T mean_in = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    const T q0 = qdk[j], q1 = qdk[ne_sz + j], q2 = qdk[2 * ne_sz + j];
    const T qsq = q0 * q0 + q1 * q1 + q2 * q2;
    const T c0 = dqk[j], c1 = dqk[ne_sz + j], c2 = dqk[2 * ne_sz + j];
    const T dqc2 = c0 * c0 + c1 * c1 + c2 * c2;
    T cross = detail_attn::af_fma(c0, -s_ii * qdk_i0, detail_attn::af_fma(c1, -s_ii * qdk_i1, c2 * (-s_ii * qdk_i2)));
    if (j == i) {
      cross = detail_attn::af_fma(c0, qdk_i0, detail_attn::af_fma(c1, qdk_i1, c2 * qdk_i2)) + cross;
    }
    const T inn = lz[j] + (T(1) - T(2) * s_arr[j]) * qsq + sum_s2_qdk2 + dqc2 + T(2) * cross;
    lz[j] = inn;
    mean_in = detail_attn::af_fma(s_arr[j], inn, mean_in);
  }
  mean_in = detail_attn::warp_sum_af<T>(mean_in);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne_sz; j += 32) {
    ls_out[row_hi * ne_sz + j] = s_arr[j] * (lz[j] - mean_in);
  }
}

// Cooperative 4-warp SMEM-tiled Dense-V Score Jet for compile-time `kQk` in `{32, 48, 64}`.
// Caches per-warp `Q` (val/lap/grad) in SMEM and cooperatively loads `K` tiles across 4 warps.
template <typename T, int kQk>
__global__ __launch_bounds__(detail_attn::kAttnThreads,
                             std::is_same_v<T, float>
                                 ? 4
                                 : 2) void dense_v_sparse_scores_jet_spec_kernel(std::size_t b0,
                                                                                 std::size_t B_sub,
                                                                                 std::size_t ne_sz,
                                                                                 std::size_t H_sz,
                                                                                 ConstDeviceJetView<T> q_5p,
                                                                                 ConstDeviceJetView<T> k_5p,
                                                                                 const T* __restrict__ b_hm_all,
                                                                                 std::size_t h_tot,
                                                                                 std::size_t bias_col0,
                                                                                 T* __restrict__ s_out,
                                                                                 T* __restrict__ dqk_c_s_out,
                                                                                 T* __restrict__ s_qdk_out,
                                                                                 T* __restrict__ ls_out,
                                                                                 T* __restrict__ saved_probs,
                                                                                 std::size_t warp_stride) {
  static_assert(kQk == 32 || kQk == 48 || kQk == 64);
  constexpr int kStride = kQk + 1;
  constexpr int kQkChunks = (kQk + 31) / 32;
  constexpr int kJTile = detail_attn::kCoopJTile;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H_sz)
    return;

  const int ne = static_cast<int>(ne_sz);
  const std::size_t b = b0 + (bh_sub / H_sz);
  const std::size_t h = bh_sub % H_sz;
  const std::size_t bh = b * H_sz + h;
  const int i = static_cast<int>(blockIdx.x) * detail_attn::kAttnWarpsPerCta + wid;
  const bool active_i = (i < ne);
  const std::size_t row_hi = bh * ne_sz + static_cast<std::size_t>(i);

  const std::size_t d_qk = H_sz * static_cast<std::size_t>(kQk);
  const std::size_t qh0 = h * static_cast<std::size_t>(kQk);
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne_sz * ne_sz;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;
  T* dqk = s_arr + ne;
  T* qdk = dqk + 3 * ne;
  T* lz = qdk + 3 * ne;
  T* qix_s = lz + ne;
  T* qil_s = qix_s + kStride;
  T* qig_s = qil_s + kStride;  // 3 * kStride

  T* sh_k0 = smem_base + static_cast<std::size_t>(detail_attn::kAttnWarpsPerCta) * warp_stride;
  T* sh_k1 = sh_k0 + kJTile * kStride;

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* b_lap_row = (b_hm != nullptr) ? (b_hm + 7 * nn + static_cast<std::size_t>(i) * ne_sz) : nullptr;
  const T* k_val_b = k_5p.val_ptr(b) + qh0;
  const T* k_lap_b = k_5p.lap_ptr(b) + qh0;

  if (active_i) {
    const std::size_t qi_off = static_cast<std::size_t>(i) * d_qk + qh0;
    const T* qv = q_5p.val_ptr(b) + qi_off;
    const T* ql = q_5p.lap_ptr(b) + qi_off;
    const T* qg0 = q_5p.grad_ptr(b, 0) + qi_off;
    const T* qg1 = q_5p.grad_ptr(b, 1) + qi_off;
    const T* qg2 = q_5p.grad_ptr(b, 2) + qi_off;
#pragma unroll
    for (int k = 0; k < kQkChunks; ++k) {
      const int m = lane + 32 * k;
      if (m < kQk) {
        qix_s[m] = detail_attn::af_ldg(qv + m);
        qil_s[m] = detail_attn::af_ldg(ql + m);
        qig_s[0 * kStride + m] = detail_attn::af_ldg(qg0 + m);
        qig_s[1 * kStride + m] = detail_attn::af_ldg(qg1 + m);
        qig_s[2 * kStride + m] = detail_attn::af_ldg(qg2 + m);
      }
    }
  }
  __syncwarp();

  T max_z = detail_attn::af_neg_inf<T>();
#pragma unroll 1
  for (int j0 = 0; j0 < ne; j0 += kJTile) {
    const int tile_n = (j0 + kJTile <= ne) ? kJTile : (ne - j0);
    for (int idx = tid; idx < tile_n * kQk; idx += detail_attn::kAttnThreads) {
      const int tl = idx / kQk;
      const int m = idx % kQk;
      const std::size_t ko = static_cast<std::size_t>(j0 + tl) * d_qk + static_cast<std::size_t>(m);
      sh_k0[tl * kStride + m] = detail_attn::af_ldg(k_val_b + ko);
      sh_k1[tl * kStride + m] = detail_attn::af_ldg(k_lap_b + ko);
    }
    __syncthreads();

    if (active_i && lane < tile_n) {
      const int j = j0 + lane;
      const T* kjx = sh_k0 + lane * kStride;
      const T* kjl = sh_k1 + lane * kStride;
      T z = (b_val_row != nullptr) ? detail_attn::af_ldg(b_val_row + j) : T(0);
      T lzj = (b_lap_row != nullptr) ? detail_attn::af_ldg(b_lap_row + j) : T(0);
#pragma unroll 8
      for (int mm = 0; mm < kQk; ++mm) {
        const T qxm = qix_s[mm];
        z = detail_attn::af_fma(qxm, kjx[mm], z);
        lzj = detail_attn::af_fma(qil_s[mm], kjx[mm], lzj);
        lzj = detail_attn::af_fma(qxm, kjl[mm], lzj);
      }
      s_arr[j] = z;
      lz[j] = lzj;
      if (z > max_z)
        max_z = z;
    }
    __syncthreads();
  }

  if (active_i) {
    max_z = detail_attn::warp_max_af<T>(max_z);
    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = detail_attn::af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / detail_attn::warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      const T sj = s_arr[j] * inv_s;
      s_arr[j] = sj;
      s_out[row_hi * ne_sz + static_cast<std::size_t>(j)] = sj;
      if (saved_probs != nullptr)
        saved_probs[row_hi * ne_sz + static_cast<std::size_t>(j)] = sj;
    }
  }
  __syncwarp();

#pragma unroll 1
  for (int c = 0; c < 3; ++c) {
    const T* k_gradc_b = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + qh0;
    const T* b_di = (b_hm != nullptr)
                        ? (b_hm + static_cast<std::size_t>(1 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                        : nullptr;
    const T* b_dj = (b_hm != nullptr)
                        ? (b_hm + static_cast<std::size_t>(4 + c) * nn + static_cast<std::size_t>(i) * ne_sz)
                        : nullptr;
    const T* qig_c = qig_s + c * kStride;

#pragma unroll 1
    for (int j0 = 0; j0 < ne; j0 += kJTile) {
      const int tile_n = (j0 + kJTile <= ne) ? kJTile : (ne - j0);
      for (int idx = tid; idx < tile_n * kQk; idx += detail_attn::kAttnThreads) {
        const int tl = idx / kQk;
        const int m = idx % kQk;
        const std::size_t ko = static_cast<std::size_t>(j0 + tl) * d_qk + static_cast<std::size_t>(m);
        sh_k0[tl * kStride + m] = detail_attn::af_ldg(k_val_b + ko);
        sh_k1[tl * kStride + m] = detail_attn::af_ldg(k_gradc_b + ko);
      }
      __syncthreads();

      if (active_i && lane < tile_n) {
        const int j = j0 + lane;
        const T* kjx = sh_k0 + lane * kStride;
        const T* kjg = sh_k1 + lane * kStride;
        T d_q = (b_di != nullptr) ? detail_attn::af_ldg(b_di + j) : T(0);
        T d_k = (b_dj != nullptr) ? detail_attn::af_ldg(b_dj + j) : T(0);
        T diag_add = T(0);
#pragma unroll 8
        for (int mm = 0; mm < kQk; ++mm) {
          d_q = detail_attn::af_fma(qig_c[mm], kjx[mm], d_q);
          d_k = detail_attn::af_fma(qix_s[mm], kjg[mm], d_k);
          if (j == i)
            diag_add = detail_attn::af_fma(T(2) * qig_c[mm], kjg[mm], diag_add);
        }
        dqk[c * ne + j] = d_q;
        qdk[c * ne + j] = d_k;
        if (j == i)
          lz[j] += diag_add;
      }
      __syncthreads();
    }
  }

  if (!active_i)
    return;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    T mean_dq = T(0);
    for (int j = lane; j < ne; j += 32) {
      mean_dq = detail_attn::af_fma(s_arr[j], dqk[c * ne + j], mean_dq);
    }
    mean_dq = detail_attn::warp_sum_af<T>(mean_dq);
    for (int j = lane; j < ne; j += 32) {
      const T dqc = dqk[c * ne + j] - mean_dq;
      dqk[c * ne + j] = dqc;
      dqk_c_s_out[(row_hi * 3 + static_cast<std::size_t>(c)) * ne_sz + static_cast<std::size_t>(j)] = s_arr[j] * dqc;
      s_qdk_out[(row_hi * 3 + static_cast<std::size_t>(c)) * ne_sz + static_cast<std::size_t>(j)] =
          s_arr[j] * qdk[c * ne + j];
    }
  }
  __syncwarp();

  T sum_s2_qdk2 = T(0);
  for (int j = lane; j < ne; j += 32) {
    const T q0 = qdk[j], q1 = qdk[ne + j], q2 = qdk[2 * ne + j];
    const T qsq = q0 * q0 + q1 * q1 + q2 * q2;
    sum_s2_qdk2 = detail_attn::af_fma(s_arr[j] * s_arr[j], qsq, sum_s2_qdk2);
  }
  sum_s2_qdk2 = detail_attn::warp_sum_af<T>(sum_s2_qdk2);

  const T s_ii = s_arr[i];
  const T qdk_i0 = qdk[i];
  const T qdk_i1 = qdk[ne + i];
  const T qdk_i2 = qdk[2 * ne + i];
  T mean_in = T(0);
  for (int j = lane; j < ne; j += 32) {
    const T q0 = qdk[j], q1 = qdk[ne + j], q2 = qdk[2 * ne + j];
    const T qsq = q0 * q0 + q1 * q1 + q2 * q2;
    const T c0 = dqk[j], c1 = dqk[ne + j], c2 = dqk[2 * ne + j];
    const T dqc2 = c0 * c0 + c1 * c1 + c2 * c2;
    T cross = detail_attn::af_fma(c0, -s_ii * qdk_i0, detail_attn::af_fma(c1, -s_ii * qdk_i1, c2 * (-s_ii * qdk_i2)));
    if (j == i) {
      cross = detail_attn::af_fma(c0, qdk_i0, detail_attn::af_fma(c1, qdk_i1, c2 * qdk_i2)) + cross;
    }
    const T inn = lz[j] + (T(1) - T(2) * s_arr[j]) * qsq + sum_s2_qdk2 + dqc2 + T(2) * cross;
    lz[j] = inn;
    mean_in = detail_attn::af_fma(s_arr[j], inn, mean_in);
  }
  mean_in = detail_attn::warp_sum_af<T>(mean_in);
  for (int j = lane; j < ne; j += 32) {
    ls_out[row_hi * ne_sz + static_cast<std::size_t>(j)] = s_arr[j] * (lz[j] - mean_in);
  }
}

template <typename T, int kQk>
inline std::size_t dense_v_scores_spec_smem_bytes(std::size_t ne) {
  constexpr std::size_t kS = static_cast<std::size_t>(kQk + 1);
  return (detail_attn::kAttnWarpsPerCta * (8 * ne + 5 * kS) + 2 * detail_attn::kCoopJTile * kS) * sizeof(T);
}

template <typename T, bool TokenMajor, std::size_t kHd = 0>
__global__ __launch_bounds__(128) void dense_v_sparse_add_to_hm_kernel(std::size_t tok_off,
                                                                       std::size_t tok_sub,
                                                                       std::size_t ne,
                                                                       std::size_t H,
                                                                       std::size_t hd_rt,
                                                                       const T* __restrict__ v_a,
                                                                       ConstDeviceJetView<T> v_5p,
                                                                       T* __restrict__ v_hm_out,
                                                                       T* __restrict__ saved_v_val) {
  const std::size_t hd = (kHd > 0) ? kHd : hd_rt;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t p = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (p >= n_pl || tok_loc >= tok_sub)
    return;
  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t j = tok - b * ne;
  const std::size_t d_a = H * hd;

  const T* src_row = TokenMajor ? (v_a + (tok * n_pl + p) * d_a) : (v_a + ((b * n_pl + p) * ne + j) * d_a);
  const T* add_row = nullptr;
  if (p == 0) {
    add_row = v_5p.val_ptr(b) + j * d_a;
  } else if (p == D + 1) {
    add_row = v_5p.lap_ptr(b) + j * d_a;
  } else {
    const std::size_t ec = p - 1;
    const std::size_t e = ec / 3;
    if (e == j) {
      add_row = v_5p.grad_ptr(b, ec - e * 3) + j * d_a;
    }
  }

  for (std::size_t c = static_cast<std::size_t>(threadIdx.x); c < d_a; c += blockDim.x) {
    T val = detail_attn::af_ldg(src_row + c);
    if (add_row != nullptr)
      val += detail_attn::af_ldg(add_row + c);
    if (p == 0 && saved_v_val != nullptr)
      saved_v_val[tok * d_a + c] = val;
    const std::size_t h = (kHd > 0) ? (c / kHd) : (c / hd);
    const std::size_t d = c - h * hd;
    v_hm_out[(((b * H + h) * ne + j) * n_pl + p) * hd + d] = val;
  }
}

template <typename T, bool TokenMajor, bool AccumOut, std::size_t kHd = 0>
__global__ __launch_bounds__(64) void dense_v_val_lap_kernel(std::size_t bh_off,
                                                             std::size_t bh_sub,
                                                             std::size_t ne,
                                                             std::size_t H,
                                                             std::size_t hd_rt,
                                                             const T* __restrict__ v_hm,
                                                             const T* __restrict__ sv_hm,
                                                             const T* __restrict__ dqk_c_s,
                                                             const T* __restrict__ s_qdk,
                                                             const T* __restrict__ ls,
                                                             T* __restrict__ do_q_diag_out,
                                                             T* __restrict__ out_buf,
                                                             std::size_t bn_total,
                                                             T* __restrict__ a_val_lap_out,
                                                             T* __restrict__ saved_attn_out,
                                                             T* __restrict__ saved_attended) {
  const std::size_t hd = (kHd > 0) ? kHd : hd_rt;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  const std::size_t bh_loc = static_cast<std::size_t>(blockIdx.y);
  if (i >= ne || bh_loc >= bh_sub)
    return;

  const std::size_t bh = bh_off + bh_loc;
  const std::size_t b = bh / H;
  const std::size_t h = bh - b * H;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t d_a = H * hd;
  const std::size_t tok = b * ne + i;
  const std::size_t row_hi = bh * ne + i;

  const T* v_bh = v_hm + bh * ne * n_pl * hd;
  const T* sv_bhi = sv_hm + row_hi * n_pl * hd;
  const T* dqc_s = dqk_c_s + row_hi * 3 * ne;
  const T* sqdk = s_qdk + row_hi * 3 * ne;
  const T* ls_row = ls + row_hi * ne;

  const T* dqc_use = dqc_s;
  const T* sqdk_use = sqdk;
  const T* ls_use = ls_row;
  if constexpr (kHd > 0) {
    extern __shared__ unsigned char smem_raw[];
    T* s_dqc = reinterpret_cast<T*>(smem_raw);
    T* s_sqdk = s_dqc + 3 * ne;
    T* s_ls = s_sqdk + 3 * ne;
    for (std::size_t idx = static_cast<std::size_t>(threadIdx.x); idx < 3 * ne; idx += blockDim.x) {
      s_dqc[idx] = detail_attn::af_ldg(dqc_s + idx);
      s_sqdk[idx] = detail_attn::af_ldg(sqdk + idx);
    }
    for (std::size_t idx = static_cast<std::size_t>(threadIdx.x); idx < ne; idx += blockDim.x) {
      s_ls[idx] = detail_attn::af_ldg(ls_row + idx);
    }
    __syncthreads();
    dqc_use = s_dqc;
    sqdk_use = s_sqdk;
    ls_use = s_ls;
  }

  for (std::size_t d = static_cast<std::size_t>(threadIdx.x); d < hd; d += blockDim.x) {
    const T o_val = detail_attn::af_ldg(sv_bhi + d);
    T o_lap = detail_attn::af_ldg(sv_bhi + (D + 1) * hd + d);
    T dq0 = T(0), dq1 = T(0), dq2 = T(0);
    T cross_q = T(0), cross_k = T(0);

    for (std::size_t j = 0; j < ne; ++j) {
      const T* vj = v_bh + j * n_pl * hd;
      const T vj0 = detail_attn::af_ldg(vj + d);
      o_lap = detail_attn::af_fma((kHd > 0) ? ls_use[j] : detail_attn::af_ldg(ls_use + j), vj0, o_lap);

      const T wq0 = (kHd > 0) ? dqc_use[0 * ne + j] : detail_attn::af_ldg(dqc_use + 0 * ne + j);
      const T wq1 = (kHd > 0) ? dqc_use[1 * ne + j] : detail_attn::af_ldg(dqc_use + 1 * ne + j);
      const T wq2 = (kHd > 0) ? dqc_use[2 * ne + j] : detail_attn::af_ldg(dqc_use + 2 * ne + j);
      dq0 = detail_attn::af_fma(wq0, vj0, dq0);
      dq1 = detail_attn::af_fma(wq1, vj0, dq1);
      dq2 = detail_attn::af_fma(wq2, vj0, dq2);

      const std::size_t pi0 = 1 + 3 * i;
      cross_q = detail_attn::af_fma(wq0, detail_attn::af_ldg(vj + (pi0 + 0) * hd + d), cross_q);
      cross_q = detail_attn::af_fma(wq1, detail_attn::af_ldg(vj + (pi0 + 1) * hd + d), cross_q);
      cross_q = detail_attn::af_fma(wq2, detail_attn::af_ldg(vj + (pi0 + 2) * hd + d), cross_q);

      const std::size_t pj0 = 1 + 3 * j;
      const T wk0 = (kHd > 0) ? sqdk_use[0 * ne + j] : detail_attn::af_ldg(sqdk_use + 0 * ne + j);
      const T wk1 = (kHd > 0) ? sqdk_use[1 * ne + j] : detail_attn::af_ldg(sqdk_use + 1 * ne + j);
      const T wk2 = (kHd > 0) ? sqdk_use[2 * ne + j] : detail_attn::af_ldg(sqdk_use + 2 * ne + j);
      cross_k = detail_attn::af_fma(
          wk0, detail_attn::af_ldg(vj + (pj0 + 0) * hd + d) - detail_attn::af_ldg(sv_bhi + (pj0 + 0) * hd + d),
          cross_k);
      cross_k = detail_attn::af_fma(
          wk1, detail_attn::af_ldg(vj + (pj0 + 1) * hd + d) - detail_attn::af_ldg(sv_bhi + (pj0 + 1) * hd + d),
          cross_k);
      cross_k = detail_attn::af_fma(
          wk2, detail_attn::af_ldg(vj + (pj0 + 2) * hd + d) - detail_attn::af_ldg(sv_bhi + (pj0 + 2) * hd + d),
          cross_k);
    }
    o_lap = detail_attn::af_fma(T(2), cross_q + cross_k, o_lap);

    do_q_diag_out[(row_hi * 3 + 0) * hd + d] = dq0;
    do_q_diag_out[(row_hi * 3 + 1) * hd + d] = dq1;
    do_q_diag_out[(row_hi * 3 + 2) * hd + d] = dq2;

    const std::size_t c_out = h * hd + d;
    if (saved_attn_out != nullptr)
      saved_attn_out[tok * d_a + c_out] = o_val;

    T* dst_val =
        TokenMajor ? (out_buf + (tok * n_pl + 0) * d_a + c_out) : (out_buf + ((b * n_pl + 0) * ne + i) * d_a + c_out);
    T* dst_lap = TokenMajor ? (out_buf + (tok * n_pl + D + 1) * d_a + c_out)
                            : (out_buf + ((b * n_pl + D + 1) * ne + i) * d_a + c_out);
    T av = o_val;
    T al = o_lap;
    if constexpr (AccumOut) {
      av += *dst_val;
      al += *dst_lap;
    }
    *dst_val = av;
    *dst_lap = al;
    if (a_val_lap_out != nullptr) {
      a_val_lap_out[tok * d_a + c_out] = av;
      a_val_lap_out[(bn_total + tok) * d_a + c_out] = al;
    }
    if (saved_attended != nullptr)
      saved_attended[tok * d_a + c_out] = av;
  }
}

template <typename T, bool TokenMajor, bool AccumOut, std::size_t kHd = 0>
__global__ __launch_bounds__(128) void dense_v_grad_finalize_kernel(std::size_t tok_off,
                                                                    std::size_t tok_sub,
                                                                    std::size_t ne,
                                                                    std::size_t H,
                                                                    std::size_t hd_rt,
                                                                    const T* __restrict__ v_hm,
                                                                    const T* __restrict__ sv_hm,
                                                                    const T* __restrict__ s_qdk,
                                                                    const T* __restrict__ do_q_diag,
                                                                    T* __restrict__ out_buf) {
  const std::size_t hd = (kHd > 0) ? kHd : hd_rt;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t ec = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || tok_loc >= tok_sub)
    return;

  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t e = ec / 3;
  const std::size_t ax = ec - e * 3;
  const std::size_t d_a = H * hd;

  T* dst = TokenMajor ? (out_buf + (tok * n_pl + 1 + ec) * d_a) : (out_buf + ((b * n_pl + 1 + ec) * ne + i) * d_a);
  for (std::size_t c_out = static_cast<std::size_t>(threadIdx.x); c_out < d_a; c_out += blockDim.x) {
    const std::size_t h = (kHd > 0) ? (c_out / kHd) : (c_out / hd);
    const std::size_t d = c_out - h * hd;
    const std::size_t bh = b * H + h;
    const std::size_t row_hi = bh * ne + i;
    const std::size_t row_he = bh * ne + e;
    const T s_dv = detail_attn::af_ldg(sv_hm + (row_hi * n_pl + 1 + ec) * hd + d);
    const T sq = detail_attn::af_ldg(s_qdk + (row_hi * 3 + ax) * ne + e);
    const T ve = detail_attn::af_ldg(v_hm + (row_he * n_pl) * hd + d);
    const T oi = detail_attn::af_ldg(sv_hm + (row_hi * n_pl) * hd + d);
    T val = detail_attn::af_fma(sq, ve - oi, s_dv);
    if (e == i)
      val += detail_attn::af_ldg(do_q_diag + (row_hi * 3 + ax) * hd + d);
    if constexpr (AccumOut) {
      dst[c_out] += val;
    } else {
      dst[c_out] = val;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void dense_v_grad_finalize_and_encode_c256_kernel(
    std::size_t tok_off,
    std::size_t tok_sub,
    std::size_t B_c,
    std::size_t ne,
    std::size_t ns0,
    std::size_t H,
    std::size_t hd,
    const T* __restrict__ v_hm,
    const T* __restrict__ sv_hm,
    const T* __restrict__ s_qdk,
    const T* __restrict__ do_q_diag,
    T* __restrict__ a_tm,
    void* __restrict__ enc_hi_or_mod,
    void* __restrict__ enc_lo_opt,
    void* __restrict__ enc_scale_or_exp) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t ec = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || tok_loc >= tok_sub)
    return;

  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t e = ec / 3;
  const std::size_t ax = ec - e * 3;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t c0 = static_cast<std::size_t>(tid) * 2;
  const std::size_t c1 = c0 + 1;

  auto compute_ch = [&](std::size_t c_out) -> T {
    const std::size_t h = c_out / hd;
    const std::size_t d = c_out - h * hd;
    const std::size_t bh = b * H + h;
    const std::size_t row_hi = bh * ne + i;
    const std::size_t row_he = bh * ne + e;
    const T s_dv = detail_attn::af_ldg(sv_hm + (row_hi * n_pl + 1 + ec) * hd + d);
    const T sq = detail_attn::af_ldg(s_qdk + (row_hi * 3 + ax) * ne + e);
    const T ve = detail_attn::af_ldg(v_hm + (row_he * n_pl) * hd + d);
    const T oi = detail_attn::af_ldg(sv_hm + (row_hi * n_pl) * hd + d);
    T val = detail_attn::af_fma(sq, ve - oi, s_dv);
    if (e == i)
      val += detail_attn::af_ldg(do_q_diag + (row_hi * 3 + ax) * hd + d);
    return val;
  };

  T* dst = a_tm + (tok * n_pl + 1 + ec) * 256;
  const T r0 = dst[c0] + compute_ch(c0);
  const T r1 = dst[c1] + compute_ch(c1);
  dst[c0] = r0;
  dst[c1] = r1;

  __shared__ T s_mx[4];
  __shared__ int s_bad[4];
  const bool bad = !isfinite(r0) || !isfinite(r1);
  const int w_bad = (__any_sync(detail_attn::kFullMask, bad) != 0) ? 1 : 0;
  T mx = bad ? T(0)
             : (std::is_same_v<T, float> ? fmaxf(fabsf(static_cast<float>(r0)), fabsf(static_cast<float>(r1)))
                                         : fmax(fabs(static_cast<double>(r0)), fabs(static_cast<double>(r1))));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const T o = __shfl_xor_sync(detail_attn::kFullMask, mx, d);
    if (o > mx)
      mx = o;
  }
  if (lane == 0) {
    s_mx[wid] = mx;
    s_bad[wid] = w_bad;
  }
  __syncthreads();

  const std::size_t ns1 = ne - ns0;
  const std::size_t row = (i < ns0) ? ((b * ns0 + i) * D + ec) : (B_c * ns0 * D + (b * ns1 + (i - ns0)) * D + ec);
  const bool row_bad = (s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3]) != 0;
  if constexpr (std::is_same_v<T, float>) {
    const float row_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
    float sc, inv_sc;
    detail_tc::exact_pow2_scale_f32_checked(row_mx, row_bad, sc, inv_sc);
    if (tid == 0)
      reinterpret_cast<float*>(enc_scale_or_exp)[row] = sc;
    __half h0, l0, h1, l1;
    if (row_bad) {
      h0 = __float2half(0.0f);
      l0 = h0;
      h1 = h0;
      l1 = h0;
    } else {
      detail_tc::split_f32_to_2xf16(r0, inv_sc, h0, l0);
      detail_tc::split_f32_to_2xf16(r1, inv_sc, h1, l1);
    }
    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(enc_hi_or_mod) + row * 256 + c0) = __halves2half2(h0, h1);
    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(enc_lo_opt) + row * 256 + c0) = __halves2half2(l0, l1);
  } else {
    const double row_mx = fmax(fmax(s_mx[0], s_mx[1]), fmax(s_mx[2], s_mx[3]));
    const int ea = detail_tc::oz_max_exp_f64_checked(row_mx, row_bad);
    if (tid == 0)
      reinterpret_cast<int*>(enc_scale_or_exp)[row] = ea;
    const bool skip = (ea == detail_tc::kOzZeroExp || ea == detail_tc::kOzNanExp);
    const double sc = skip ? 0.0 : ldexp(1.0, detail_tc::kOzScaleBits - ea);
    const int64_t iv0 = skip ? 0LL : llrint(r0 * sc);
    const int64_t iv1 = skip ? 0LL : llrint(r1 * sc);
    const std::size_t stride_s = B_c * ne * D * 256;
    int8_t* a_mod = reinterpret_cast<int8_t*>(enc_hi_or_mod);
#pragma unroll
    for (int s = 0; s < detail_tc::kOzNumMod; ++s) {
      int8_t* d_row = a_mod + static_cast<std::size_t>(s) * stride_s + row * 256;
      d_row[c0] = detail_tc::oz_i64_to_centered_mod(iv0, s);
      d_row[c1] = detail_tc::oz_i64_to_centered_mod(iv1, s);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void add_tm_val_lap_c256_kernel(std::size_t B_c,
                                                                  std::size_t ne,
                                                                  const T* __restrict__ add_tm_opt,
                                                                  T* __restrict__ a_tm,
                                                                  T* __restrict__ a_val_lap_out,
                                                                  T* __restrict__ saved_attended) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  const std::size_t bn = B_c * ne;
  if (tok >= bn)
    return;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int c0 = static_cast<int>(threadIdx.x) * 2;
  const int c1 = c0 + 1;
  T* av_p = a_tm + (tok * n_pl + 0) * 256;
  T* al_p = a_tm + (tok * n_pl + D + 1) * 256;
  T v0 = av_p[c0], v1 = av_p[c1];
  T l0 = al_p[c0], l1 = al_p[c1];
  if (add_tm_opt != nullptr) {
    v0 += detail_attn::af_ldg(add_tm_opt + (tok * n_pl + 0) * 256 + c0);
    v1 += detail_attn::af_ldg(add_tm_opt + (tok * n_pl + 0) * 256 + c1);
    l0 += detail_attn::af_ldg(add_tm_opt + (tok * n_pl + D + 1) * 256 + c0);
    l1 += detail_attn::af_ldg(add_tm_opt + (tok * n_pl + D + 1) * 256 + c1);
    av_p[c0] = v0;
    av_p[c1] = v1;
    al_p[c0] = l0;
    al_p[c1] = l1;
  }
  a_val_lap_out[tok * 256 + c0] = v0;
  a_val_lap_out[tok * 256 + c1] = v1;
  a_val_lap_out[(bn + tok) * 256 + c0] = l0;
  a_val_lap_out[(bn + tok) * 256 + c1] = l1;
  if (saved_attended != nullptr) {
    saved_attended[tok * 256 + c0] = v0;
    saved_attended[tok * 256 + c1] = v1;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void add_tm_grad_and_encode_c256_kernel(std::size_t tok_off,
                                                                          std::size_t tok_sub,
                                                                          std::size_t B_c,
                                                                          std::size_t ne,
                                                                          std::size_t ns0,
                                                                          const T* __restrict__ add_tm_opt,
                                                                          T* __restrict__ a_tm,
                                                                          void* __restrict__ enc_hi_or_mod,
                                                                          void* __restrict__ enc_lo_opt,
                                                                          void* __restrict__ enc_scale_or_exp) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t ec = static_cast<std::size_t>(blockIdx.x);
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || tok_loc >= tok_sub)
    return;
  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t c0 = static_cast<std::size_t>(tid) * 2;
  const std::size_t c1 = c0 + 1;

  T* dst = a_tm + (tok * n_pl + 1 + ec) * 256;
  T r0 = dst[c0];
  T r1 = dst[c1];
  if (add_tm_opt != nullptr) {
    r0 += detail_attn::af_ldg(add_tm_opt + (tok * n_pl + 1 + ec) * 256 + c0);
    r1 += detail_attn::af_ldg(add_tm_opt + (tok * n_pl + 1 + ec) * 256 + c1);
    dst[c0] = r0;
    dst[c1] = r1;
  }

  __shared__ T s_mx[4];
  __shared__ int s_bad[4];
  const bool bad = !isfinite(r0) || !isfinite(r1);
  const int w_bad = (__any_sync(detail_attn::kFullMask, bad) != 0) ? 1 : 0;
  T mx = bad ? T(0)
             : (std::is_same_v<T, float> ? fmaxf(fabsf(static_cast<float>(r0)), fabsf(static_cast<float>(r1)))
                                         : fmax(fabs(static_cast<double>(r0)), fabs(static_cast<double>(r1))));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const T o = __shfl_xor_sync(detail_attn::kFullMask, mx, d);
    if (o > mx)
      mx = o;
  }
  if (lane == 0) {
    s_mx[wid] = mx;
    s_bad[wid] = w_bad;
  }
  __syncthreads();

  const std::size_t ns1 = ne - ns0;
  const std::size_t row = (i < ns0) ? ((b * ns0 + i) * D + ec) : (B_c * ns0 * D + (b * ns1 + (i - ns0)) * D + ec);
  const bool row_bad = (s_bad[0] | s_bad[1] | s_bad[2] | s_bad[3]) != 0;
  if constexpr (std::is_same_v<T, float>) {
    const float row_mx = fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3]));
    float sc, inv_sc;
    detail_tc::exact_pow2_scale_f32_checked(row_mx, row_bad, sc, inv_sc);
    if (tid == 0)
      reinterpret_cast<float*>(enc_scale_or_exp)[row] = sc;
    __half h0, l0, h1, l1;
    if (row_bad) {
      h0 = __float2half(0.0f);
      l0 = h0;
      h1 = h0;
      l1 = h0;
    } else {
      detail_tc::split_f32_to_2xf16(r0, inv_sc, h0, l0);
      detail_tc::split_f32_to_2xf16(r1, inv_sc, h1, l1);
    }
    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(enc_hi_or_mod) + row * 256 + c0) = __halves2half2(h0, h1);
    *reinterpret_cast<__half2*>(reinterpret_cast<__half*>(enc_lo_opt) + row * 256 + c0) = __halves2half2(l0, l1);
  } else {
    const double row_mx = fmax(fmax(s_mx[0], s_mx[1]), fmax(s_mx[2], s_mx[3]));
    const int ea = detail_tc::oz_max_exp_f64_checked(row_mx, row_bad);
    if (tid == 0)
      reinterpret_cast<int*>(enc_scale_or_exp)[row] = ea;
    const bool skip = (ea == detail_tc::kOzZeroExp || ea == detail_tc::kOzNanExp);
    const double sc = skip ? 0.0 : ldexp(1.0, detail_tc::kOzScaleBits - ea);
    const int64_t iv0 = skip ? 0LL : llrint(r0 * sc);
    const int64_t iv1 = skip ? 0LL : llrint(r1 * sc);
    const std::size_t stride_s = B_c * ne * D * 256;
    int8_t* a_mod = reinterpret_cast<int8_t*>(enc_hi_or_mod);
#pragma unroll
    for (int s = 0; s < detail_tc::kOzNumMod; ++s) {
      int8_t* d_row = a_mod + static_cast<std::size_t>(s) * stride_s + row * 256;
      d_row[c0] = detail_tc::oz_i64_to_centered_mod(iv0, s);
      d_row[c1] = detail_tc::oz_i64_to_centered_mod(iv1, s);
    }
  }
}

template <typename T, int MaxQk>
__global__ __launch_bounds__(128) void dense_v_sparse_scores_coop_kernel(std::size_t B_c,
                                                                         std::size_t ne_sz,
                                                                         std::size_t H_sz,
                                                                         std::size_t qk_dim,
                                                                         ConstDeviceJetView<T> q_5p,
                                                                         ConstDeviceJetView<T> k_5p,
                                                                         const T* __restrict__ b_hm_all,
                                                                         std::size_t h_tot,
                                                                         std::size_t bias_col0,
                                                                         T* __restrict__ s_out,
                                                                         T* __restrict__ dqk_c_s_out,
                                                                         T* __restrict__ s_qdk_out,
                                                                         T* __restrict__ ls_out,
                                                                         T* __restrict__ saved_probs) {
  static_assert(MaxQk == 8 || MaxQk == 16);
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H_sz)
    return;
  const std::size_t b = bh / H_sz;
  const std::size_t h = bh - b * H_sz;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int ne = static_cast<int>(ne_sz);
  const int qk = static_cast<int>(qk_dim);

  const std::size_t d_qk = H_sz * qk_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne_sz * ne_sz;
  const std::size_t nk = ne_sz * static_cast<std::size_t>(MaxQk);

  extern __shared__ unsigned char smem_raw[];
  T* s_kv = reinterpret_cast<T*>(smem_raw);
  T* s_kl = s_kv + nk;
  T* s_kg0 = s_kl + nk;
  T* s_kg1 = s_kg0 + nk;
  T* s_kg2 = s_kg1 + nk;
  const std::size_t w_stride = 8 * ne_sz + 5 * static_cast<std::size_t>(MaxQk);
  T* scr = s_kg2 + nk + static_cast<std::size_t>(wid) * w_stride;
  T* s_arr = scr;
  T* dqk = s_arr + ne_sz;
  T* qdk = dqk + 3 * ne_sz;
  T* lz = qdk + 3 * ne_sz;
  T* qix_s = lz + ne_sz;
  T* qil_s = qix_s + MaxQk;
  T* qig_s = qil_s + MaxQk;

  const T* kv_b = k_5p.val_ptr(b) + qh0;
  const T* kl_b = k_5p.lap_ptr(b) + qh0;
  const T* kg0_b = k_5p.grad_ptr(b, 0) + qh0;
  const T* kg1_b = k_5p.grad_ptr(b, 1) + qh0;
  const T* kg2_b = k_5p.grad_ptr(b, 2) + qh0;

  for (int idx = tid; idx < ne * qk; idx += 128) {
    const int j = idx / qk;
    const int m = idx - j * qk;
    const std::size_t off = static_cast<std::size_t>(j) * d_qk + static_cast<std::size_t>(m);
    const std::size_t dst = static_cast<std::size_t>(j * MaxQk + m);
    s_kv[dst] = detail_attn::af_ldg(kv_b + off);
    s_kl[dst] = detail_attn::af_ldg(kl_b + off);
    s_kg0[dst] = detail_attn::af_ldg(kg0_b + off);
    s_kg1[dst] = detail_attn::af_ldg(kg1_b + off);
    s_kg2[dst] = detail_attn::af_ldg(kg2_b + off);
  }
  __syncthreads();

  const T* b_hm = (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* qv_b = q_5p.val_ptr(b) + qh0;
  const T* ql_b = q_5p.lap_ptr(b) + qh0;
  const T* qg0_b = q_5p.grad_ptr(b, 0) + qh0;
  const T* qg1_b = q_5p.grad_ptr(b, 1) + qh0;
  const T* qg2_b = q_5p.grad_ptr(b, 2) + qh0;

  for (int i = wid; i < ne; i += 4) {
    const std::size_t i_sz = static_cast<std::size_t>(i);
    const std::size_t row_hi = bh * ne_sz + i_sz;
    if (lane < qk) {
      const std::size_t qoff = i_sz * d_qk + static_cast<std::size_t>(lane);
      qix_s[lane] = detail_attn::af_ldg(qv_b + qoff);
      qil_s[lane] = detail_attn::af_ldg(ql_b + qoff);
      qig_s[0 * MaxQk + lane] = detail_attn::af_ldg(qg0_b + qoff);
      qig_s[1 * MaxQk + lane] = detail_attn::af_ldg(qg1_b + qoff);
      qig_s[2 * MaxQk + lane] = detail_attn::af_ldg(qg2_b + qoff);
    }
    __syncwarp();

    T max_z = detail_attn::af_neg_inf<T>();
    for (int j = lane; j < ne; j += 32) {
      const T* kjx = s_kv + j * MaxQk;
      T z = (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + i_sz * ne_sz + j) : T(0);
#pragma unroll
      for (int m = 0; m < MaxQk; ++m) {
        if (m < qk)
          z = detail_attn::af_fma(qix_s[m], kjx[m], z);
      }
      s_arr[j] = z;
      if (z > max_z)
        max_z = z;
    }
    max_z = detail_attn::warp_max_af<T>(max_z);

    T sum_e = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T e = detail_attn::af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / detail_attn::warp_sum_af<T>(sum_e);
    for (int j = lane; j < ne; j += 32) {
      const T sj = s_arr[j] * inv_s;
      s_arr[j] = sj;
      s_out[row_hi * ne_sz + j] = sj;
      if (saved_probs != nullptr)
        saved_probs[row_hi * ne_sz + j] = sj;
    }
    __syncwarp();

    for (int j = lane; j < ne; j += 32) {
      const T* kjx = s_kv + j * MaxQk;
      const T* kjl = s_kl + j * MaxQk;
      const T* kjg_ptr[3] = {s_kg0 + j * MaxQk, s_kg1 + j * MaxQk, s_kg2 + j * MaxQk};
      T lzj = (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + 7 * nn + i_sz * ne_sz + j) : T(0);
#pragma unroll
      for (int m = 0; m < MaxQk; ++m) {
        if (m < qk) {
          lzj = detail_attn::af_fma(qil_s[m], kjx[m], lzj);
          lzj = detail_attn::af_fma(qix_s[m], kjl[m], lzj);
        }
      }
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T* qigc = qig_s + c * MaxQk;
        const T* kjg = kjg_ptr[c];
        T d_q = (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + static_cast<std::size_t>(1 + c) * nn + i_sz * ne_sz + j)
                                  : T(0);
        T d_k = (b_hm != nullptr) ? detail_attn::af_ldg(b_hm + static_cast<std::size_t>(4 + c) * nn + i_sz * ne_sz + j)
                                  : T(0);
#pragma unroll
        for (int m = 0; m < MaxQk; ++m) {
          if (m < qk) {
            d_q = detail_attn::af_fma(qigc[m], kjx[m], d_q);
            d_k = detail_attn::af_fma(qix_s[m], kjg[m], d_k);
            if (j == i)
              lzj = detail_attn::af_fma(T(2) * qigc[m], kjg[m], lzj);
          }
        }
        dqk[static_cast<std::size_t>(c) * ne_sz + j] = d_q;
        qdk[static_cast<std::size_t>(c) * ne_sz + j] = d_k;
      }
      lz[j] = lzj;
    }
    __syncwarp();

#pragma unroll
    for (int c = 0; c < 3; ++c) {
      T mean_dq = T(0);
      for (int j = lane; j < ne; j += 32) {
        mean_dq = detail_attn::af_fma(s_arr[j], dqk[static_cast<std::size_t>(c) * ne_sz + j], mean_dq);
      }
      mean_dq = detail_attn::warp_sum_af<T>(mean_dq);
      for (int j = lane; j < ne; j += 32) {
        const T dqc = dqk[static_cast<std::size_t>(c) * ne_sz + j] - mean_dq;
        dqk[static_cast<std::size_t>(c) * ne_sz + j] = dqc;
        dqk_c_s_out[(row_hi * 3 + static_cast<std::size_t>(c)) * ne_sz + j] = s_arr[j] * dqc;
        s_qdk_out[(row_hi * 3 + static_cast<std::size_t>(c)) * ne_sz + j] =
            s_arr[j] * qdk[static_cast<std::size_t>(c) * ne_sz + j];
      }
    }
    __syncwarp();

    T sum_s2_qdk2 = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T q0 = qdk[j], q1 = qdk[ne_sz + j], q2 = qdk[2 * ne_sz + j];
      const T qsq = q0 * q0 + q1 * q1 + q2 * q2;
      sum_s2_qdk2 = detail_attn::af_fma(s_arr[j] * s_arr[j], qsq, sum_s2_qdk2);
    }
    sum_s2_qdk2 = detail_attn::warp_sum_af<T>(sum_s2_qdk2);

    const T s_ii = s_arr[i];
    const T qdk_i0 = qdk[i];
    const T qdk_i1 = qdk[ne_sz + i];
    const T qdk_i2 = qdk[2 * ne_sz + i];
    T mean_in = T(0);
    for (int j = lane; j < ne; j += 32) {
      const T q0 = qdk[j], q1 = qdk[ne_sz + j], q2 = qdk[2 * ne_sz + j];
      const T qsq = q0 * q0 + q1 * q1 + q2 * q2;
      const T c0 = dqk[j], c1 = dqk[ne_sz + j], c2 = dqk[2 * ne_sz + j];
      const T dqc2 = c0 * c0 + c1 * c1 + c2 * c2;
      T cross = detail_attn::af_fma(c0, -s_ii * qdk_i0, detail_attn::af_fma(c1, -s_ii * qdk_i1, c2 * (-s_ii * qdk_i2)));
      if (j == i) {
        cross = detail_attn::af_fma(c0, qdk_i0, detail_attn::af_fma(c1, qdk_i1, c2 * qdk_i2)) + cross;
      }
      const T inn = lz[j] + (T(1) - T(2) * s_arr[j]) * qsq + sum_s2_qdk2 + dqc2 + T(2) * cross;
      lz[j] = inn;
      mean_in = detail_attn::af_fma(s_arr[j], inn, mean_in);
    }
    mean_in = detail_attn::warp_sum_af<T>(mean_in);
    for (int j = lane; j < ne; j += 32) {
      ls_out[row_hi * ne_sz + j] = s_arr[j] * (lz[j] - mean_in);
    }
    __syncwarp();
  }
}

template <typename T>
__global__ __launch_bounds__(256) void dense_v_sparse_add_to_hm_tiled_kernel(std::size_t tok_off,
                                                                             std::size_t tok_sub,
                                                                             std::size_t ne,
                                                                             std::size_t H,
                                                                             std::size_t hd,
                                                                             const T* __restrict__ v_a,
                                                                             ConstDeviceJetView<T> v_5p,
                                                                             T* __restrict__ v_hm_out,
                                                                             T* __restrict__ v_val_hm_out,
                                                                             T* __restrict__ v_gdiag_hm_out,
                                                                             T* __restrict__ saved_v_val) {
  using Vec = std::conditional_t<std::is_same_v<T, float>, float4, double2>;
  constexpr std::size_t kVec = sizeof(Vec) / sizeof(T);
  constexpr std::size_t kPTile = 16;

  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t p0 = static_cast<std::size_t>(blockIdx.x) * kPTile;
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (p0 >= n_pl || tok_loc >= tok_sub)
    return;
  const std::size_t p_cnt = (p0 + kPTile <= n_pl) ? kPTile : (n_pl - p0);

  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t j = tok - b * ne;
  const std::size_t d_a = H * hd;
  const std::size_t vec_da = d_a / kVec;
  const std::size_t vec_hd = hd / kVec;
  const std::size_t tid = static_cast<std::size_t>(threadIdx.x);

  extern __shared__ unsigned char smem_raw[];
  T* s_tile = reinterpret_cast<T*>(smem_raw);
  Vec* s_tile_v = reinterpret_cast<Vec*>(s_tile);

  const Vec* src_base = reinterpret_cast<const Vec*>(v_a + (tok * n_pl + p0) * d_a);
  const std::size_t p_diag0 = 1 + 3 * j;
  for (std::size_t idx = tid; idx < p_cnt * vec_da; idx += 256) {
    const std::size_t pl_loc = idx / vec_da;
    const std::size_t vc = idx - pl_loc * vec_da;
    const std::size_t p = p0 + pl_loc;
    const std::size_t c0 = vc * kVec;
    Vec v = src_base[idx];
    const T* add_row = nullptr;
    if (p == 0) {
      add_row = v_5p.val_ptr(b) + j * d_a;
    } else if (p == D + 1) {
      add_row = v_5p.lap_ptr(b) + j * d_a;
    } else if (p >= p_diag0 && p < p_diag0 + 3) {
      add_row = v_5p.grad_ptr(b, p - p_diag0) + j * d_a;
    }
    if (add_row != nullptr) {
      if constexpr (std::is_same_v<T, float>) {
        v.x += detail_attn::af_ldg(add_row + c0 + 0);
        v.y += detail_attn::af_ldg(add_row + c0 + 1);
        v.z += detail_attn::af_ldg(add_row + c0 + 2);
        v.w += detail_attn::af_ldg(add_row + c0 + 3);
      } else {
        v.x += detail_attn::af_ldg(add_row + c0 + 0);
        v.y += detail_attn::af_ldg(add_row + c0 + 1);
      }
    }
    if (p == 0 && saved_v_val != nullptr) {
      if constexpr (std::is_same_v<T, float>) {
        saved_v_val[tok * d_a + c0 + 0] = v.x;
        saved_v_val[tok * d_a + c0 + 1] = v.y;
        saved_v_val[tok * d_a + c0 + 2] = v.z;
        saved_v_val[tok * d_a + c0 + 3] = v.w;
      } else {
        saved_v_val[tok * d_a + c0 + 0] = v.x;
        saved_v_val[tok * d_a + c0 + 1] = v.y;
      }
    }
    s_tile_v[idx] = v;
  }
  __syncthreads();

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t bh = b * H + h;
    Vec* dst_h = reinterpret_cast<Vec*>(v_hm_out + ((bh * ne + j) * n_pl + p0) * hd);
    for (std::size_t idx = tid; idx < p_cnt * vec_hd; idx += 256) {
      const std::size_t pl_loc = idx / vec_hd;
      const std::size_t vd = idx - pl_loc * vec_hd;
      const Vec v = reinterpret_cast<const Vec*>(s_tile + pl_loc * d_a + h * hd)[vd];
      dst_h[idx] = v;
      const std::size_t p = p0 + pl_loc;
      if (p == 0) {
        reinterpret_cast<Vec*>(v_val_hm_out + (bh * ne + j) * hd)[vd] = v;
      } else if (p >= p_diag0 && p < p_diag0 + 3) {
        const std::size_t ax = p - p_diag0;
        reinterpret_cast<Vec*>(v_gdiag_hm_out + ((bh * ne + j) * 3 + ax) * hd)[vd] = v;
      }
    }
  }
}

template <typename T, bool AccumOut>
__global__ __launch_bounds__(128) void dense_v_val_lap_coop_kernel(std::size_t bh_tot,
                                                                   std::size_t ne,
                                                                   std::size_t H,
                                                                   std::size_t hd,
                                                                   const T* __restrict__ v_hm,
                                                                   const T* __restrict__ sv_hm,
                                                                   const T* __restrict__ v_val_hm,
                                                                   const T* __restrict__ v_gdiag_hm,
                                                                   const T* __restrict__ dqk_c_s,
                                                                   const T* __restrict__ s_qdk,
                                                                   const T* __restrict__ ls,
                                                                   T* __restrict__ o_val_hm_out,
                                                                   T* __restrict__ do_q_diag_out,
                                                                   T* __restrict__ out_buf,
                                                                   T* __restrict__ saved_attn_out,
                                                                   T* __restrict__ saved_attended) {
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= bh_tot)
    return;
  const std::size_t b = bh / H;
  const std::size_t h = bh - b * H;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t d_a = H * hd;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  T* s_vval = reinterpret_cast<T*>(smem_raw);
  T* s_vgdiag = s_vval + ne * hd;

  const T* vv_src = v_val_hm + bh * ne * hd;
  const T* vg_src = v_gdiag_hm + bh * ne * 3 * hd;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * hd; idx += 128) {
    s_vval[idx] = detail_attn::af_ldg(vv_src + idx);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < ne * 3 * hd; idx += 128) {
    s_vgdiag[idx] = detail_attn::af_ldg(vg_src + idx);
  }
  __syncthreads();

  const T* v_bh = v_hm + bh * ne * n_pl * hd;
  if (static_cast<std::size_t>(lane) >= hd)
    return;
  const std::size_t d = static_cast<std::size_t>(lane);
  const std::size_t c_out = h * hd + d;

  for (std::size_t i = static_cast<std::size_t>(wid); i < ne; i += 4) {
    const std::size_t tok = b * ne + i;
    const std::size_t row_hi = bh * ne + i;
    const T* sv_bhi = sv_hm + row_hi * n_pl * hd;
    const T* dqc_s = dqk_c_s + row_hi * 3 * ne;
    const T* sqdk = s_qdk + row_hi * 3 * ne;
    const T* ls_row = ls + row_hi * ne;

    const T o_val = detail_attn::af_ldg(sv_bhi + d);
    o_val_hm_out[row_hi * hd + d] = o_val;
    T o_lap = detail_attn::af_ldg(sv_bhi + (D + 1) * hd + d);
    T dq0 = T(0), dq1 = T(0), dq2 = T(0);
    T cross_q = T(0), cross_k = T(0);
    const std::size_t pi0 = 1 + 3 * i;

    for (std::size_t j = 0; j < ne; ++j) {
      const T vj0 = s_vval[j * hd + d];
      o_lap = detail_attn::af_fma(detail_attn::af_ldg(ls_row + j), vj0, o_lap);

      const T wq0 = detail_attn::af_ldg(dqc_s + 0 * ne + j);
      const T wq1 = detail_attn::af_ldg(dqc_s + 1 * ne + j);
      const T wq2 = detail_attn::af_ldg(dqc_s + 2 * ne + j);
      dq0 = detail_attn::af_fma(wq0, vj0, dq0);
      dq1 = detail_attn::af_fma(wq1, vj0, dq1);
      dq2 = detail_attn::af_fma(wq2, vj0, dq2);

      const T* vj_pi = v_bh + (j * n_pl + pi0) * hd + d;
      cross_q = detail_attn::af_fma(wq0, detail_attn::af_ldg(vj_pi + 0 * hd), cross_q);
      cross_q = detail_attn::af_fma(wq1, detail_attn::af_ldg(vj_pi + 1 * hd), cross_q);
      cross_q = detail_attn::af_fma(wq2, detail_attn::af_ldg(vj_pi + 2 * hd), cross_q);

      const std::size_t pj0 = 1 + 3 * j;
      const T wk0 = detail_attn::af_ldg(sqdk + 0 * ne + j);
      const T wk1 = detail_attn::af_ldg(sqdk + 1 * ne + j);
      const T wk2 = detail_attn::af_ldg(sqdk + 2 * ne + j);
      const T* vg_j = s_vgdiag + j * 3 * hd + d;
      const T* sv_pj = sv_bhi + pj0 * hd + d;
      cross_k = detail_attn::af_fma(wk0, vg_j[0 * hd] - detail_attn::af_ldg(sv_pj + 0 * hd), cross_k);
      cross_k = detail_attn::af_fma(wk1, vg_j[1 * hd] - detail_attn::af_ldg(sv_pj + 1 * hd), cross_k);
      cross_k = detail_attn::af_fma(wk2, vg_j[2 * hd] - detail_attn::af_ldg(sv_pj + 2 * hd), cross_k);
    }
    o_lap = detail_attn::af_fma(T(2), cross_q + cross_k, o_lap);

    do_q_diag_out[(row_hi * 3 + 0) * hd + d] = dq0;
    do_q_diag_out[(row_hi * 3 + 1) * hd + d] = dq1;
    do_q_diag_out[(row_hi * 3 + 2) * hd + d] = dq2;

    if (saved_attn_out != nullptr)
      saved_attn_out[tok * d_a + c_out] = o_val;

    T* dst_val = out_buf + (tok * n_pl + 0) * d_a + c_out;
    T* dst_lap = out_buf + (tok * n_pl + D + 1) * d_a + c_out;
    T av = o_val;
    T al = o_lap;
    if constexpr (AccumOut) {
      av += *dst_val;
      al += *dst_lap;
    }
    *dst_val = av;
    *dst_lap = al;
    if (saved_attended != nullptr)
      saved_attended[tok * d_a + c_out] = av;
  }
}

template <typename T, bool AccumOut>
__global__ __launch_bounds__(256) void dense_v_grad_finalize_tiled_kernel(std::size_t tok_off,
                                                                          std::size_t tok_sub,
                                                                          std::size_t ne,
                                                                          std::size_t H,
                                                                          std::size_t hd,
                                                                          const T* __restrict__ sv_hm,
                                                                          const T* __restrict__ v_val_hm,
                                                                          const T* __restrict__ o_val_hm,
                                                                          const T* __restrict__ s_qdk,
                                                                          const T* __restrict__ do_q_diag,
                                                                          T* __restrict__ out_buf) {
  using Vec = std::conditional_t<std::is_same_v<T, float>, float4, double2>;
  constexpr std::size_t kVec = sizeof(Vec) / sizeof(T);
  constexpr std::size_t kPTile = 16;

  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t ec0 = static_cast<std::size_t>(blockIdx.x) * kPTile;
  const std::size_t tok_loc = static_cast<std::size_t>(blockIdx.y);
  if (ec0 >= D || tok_loc >= tok_sub)
    return;
  const std::size_t ec_cnt = (ec0 + kPTile <= D) ? kPTile : (D - ec0);

  const std::size_t tok = tok_off + tok_loc;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const std::size_t d_a = H * hd;
  const std::size_t vec_da = d_a / kVec;
  const std::size_t vec_hd = hd / kVec;
  const std::size_t tid = static_cast<std::size_t>(threadIdx.x);

  extern __shared__ unsigned char smem_raw[];
  T* s_tile = reinterpret_cast<T*>(smem_raw);
  Vec* s_tile_v = reinterpret_cast<Vec*>(s_tile);

  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t bh = b * H + h;
    const std::size_t row_hi = bh * ne + i;
    const Vec* sv_h = reinterpret_cast<const Vec*>(sv_hm + (row_hi * n_pl + 1 + ec0) * hd);
    const Vec* oi_h = reinterpret_cast<const Vec*>(o_val_hm + row_hi * hd);
    for (std::size_t idx = tid; idx < ec_cnt * vec_hd; idx += 256) {
      const std::size_t el = idx / vec_hd;
      const std::size_t vd = idx - el * vec_hd;
      const std::size_t ec = ec0 + el;
      const std::size_t e = ec / 3;
      const std::size_t ax = ec - e * 3;
      const Vec s_dv = sv_h[idx];
      const T sq = detail_attn::af_ldg(s_qdk + (row_hi * 3 + ax) * ne + e);
      const Vec ve = reinterpret_cast<const Vec*>(v_val_hm + (bh * ne + e) * hd)[vd];
      const Vec oi = oi_h[vd];
      Vec val;
      if constexpr (std::is_same_v<T, float>) {
        val.x = detail_attn::af_fma(sq, ve.x - oi.x, s_dv.x);
        val.y = detail_attn::af_fma(sq, ve.y - oi.y, s_dv.y);
        val.z = detail_attn::af_fma(sq, ve.z - oi.z, s_dv.z);
        val.w = detail_attn::af_fma(sq, ve.w - oi.w, s_dv.w);
      } else {
        val.x = detail_attn::af_fma(sq, ve.x - oi.x, s_dv.x);
        val.y = detail_attn::af_fma(sq, ve.y - oi.y, s_dv.y);
      }
      if (e == i) {
        const Vec dq = reinterpret_cast<const Vec*>(do_q_diag + (row_hi * 3 + ax) * hd)[vd];
        if constexpr (std::is_same_v<T, float>) {
          val.x += dq.x;
          val.y += dq.y;
          val.z += dq.z;
          val.w += dq.w;
        } else {
          val.x += dq.x;
          val.y += dq.y;
        }
      }
      reinterpret_cast<Vec*>(s_tile + el * d_a + h * hd)[vd] = val;
    }
  }
  __syncthreads();

  Vec* dst_base = reinterpret_cast<Vec*>(out_buf + (tok * n_pl + 1 + ec0) * d_a);
  for (std::size_t idx = tid; idx < ec_cnt * vec_da; idx += 256) {
    const Vec val = s_tile_v[idx];
    if constexpr (AccumOut) {
      Vec cur = dst_base[idx];
      if constexpr (std::is_same_v<T, float>) {
        cur.x += val.x;
        cur.y += val.y;
        cur.z += val.z;
        cur.w += val.w;
      } else {
        cur.x += val.x;
        cur.y += val.y;
      }
      dst_base[idx] = cur;
    } else {
      dst_base[idx] = val;
    }
  }
}

template <typename T>
inline void launch_dense_v_scores(CudaContext& ctx,
                                  std::size_t B_c,
                                  std::size_t ne,
                                  std::size_t H,
                                  std::size_t qk_dim,
                                  ConstDeviceJetView<T> q_5p,
                                  ConstDeviceJetView<T> k_5p,
                                  const T* b_hm_all,
                                  std::size_t h_tot,
                                  std::size_t bias_col0,
                                  T* s_buf,
                                  T* dqk_c_s_buf,
                                  T* s_qdk_buf,
                                  T* ls_buf,
                                  T* saved_probs) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  if (!detail_attn::disable_fast_dense_v() && ne > 0 && ne <= 64 && qk_dim > 0 && qk_dim <= 16) {
    const std::size_t max_qk = (qk_dim <= 8) ? 8 : 16;
    const std::size_t coop_smem = (5 * ne * max_qk + 4 * (8 * ne + 5 * max_qk)) * sizeof(T);
    auto try_run_coop = [&](auto tag_qk, auto tag_cid) -> bool {
      constexpr int kMaxQk = decltype(tag_qk)::value;
      constexpr int kCid = decltype(tag_cid)::value;
      auto kern = dense_v_sparse_scores_coop_kernel<T, kMaxQk>;
      if (!detail_attn::configure_attn_kernel_smem<kCid, T>(ctx, kern, coop_smem)) {
        return false;
      }
      kern<<<static_cast<unsigned int>(B_c * H), 128, coop_smem, ctx.stream()>>>(
          B_c, ne, H, qk_dim, q_5p, k_5p, b_hm_all, h_tot, bias_col0, s_buf, dqk_c_s_buf, s_qdk_buf, ls_buf,
          saved_probs);
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    };
    if ((qk_dim <= 8 && try_run_coop(std::integral_constant<int, 8>{}, std::integral_constant<int, 146>{})) ||
        (qk_dim > 8 && try_run_coop(std::integral_constant<int, 16>{}, std::integral_constant<int, 147>{}))) {
      return;
    }
  }
  if (qk_dim == 32 || qk_dim == 48 || qk_dim == 64) {
    const unsigned int i_blocks =
        static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) / detail_attn::kAttnWarpsPerCta);
    const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / std::max<std::size_t>(H, 1));
    auto launch_spec = [&](auto qk_tag, auto cid_tag) -> bool {
      constexpr int kQk = decltype(qk_tag)::value;
      constexpr int kCid = decltype(cid_tag)::value;
      const std::size_t smem = dense_v_scores_spec_smem_bytes<T, kQk>(ne);
      if (!detail_attn::configure_attn_kernel_smem<kCid, T>(ctx, dense_v_sparse_scores_jet_spec_kernel<T, kQk>, smem)) {
        return false;
      }
      const std::size_t ws = 8 * ne + 5 * static_cast<std::size_t>(kQk + 1);
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        dense_v_sparse_scores_jet_spec_kernel<T, kQk><<<grid, detail_attn::kAttnThreads, smem, ctx.stream()>>>(
            b0, b_sub, ne, H, q_5p, k_5p, b_hm_all, h_tot, bias_col0, s_buf, dqk_c_s_buf, s_qdk_buf, ls_buf,
            saved_probs, ws);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      return true;
    };
    if (qk_dim == 32 && launch_spec(std::integral_constant<int, 32>{}, std::integral_constant<int, 130>{})) {
      return;
    }
    if (qk_dim == 48 && launch_spec(std::integral_constant<int, 48>{}, std::integral_constant<int, 131>{})) {
      return;
    }
    if (qk_dim == 64 && launch_spec(std::integral_constant<int, 64>{}, std::integral_constant<int, 132>{})) {
      return;
    }
  }
  const std::size_t jet_max_dyn =
      detail_attn::max_legal_dyn_smem(ctx.device_id(), dense_v_sparse_scores_jet_kernel<T>, max_smem);
  int warps = 4;
  std::size_t smem = static_cast<std::size_t>(warps) * 8 * ne * sizeof(T);
  if (smem > jet_max_dyn) {
    warps = 1;
    smem = 8 * ne * sizeof(T);
  }
  configure_kernel_smem(ctx, dense_v_sparse_scores_jet_kernel<T>, smem, smem + 256 > def_smem);
  const std::size_t total_rows = B_c * H * ne;
  const unsigned int grid_x =
      static_cast<unsigned int>((total_rows + static_cast<std::size_t>(warps) - 1) / static_cast<std::size_t>(warps));
  dense_v_sparse_scores_jet_kernel<T><<<grid_x, static_cast<unsigned int>(warps * 32), smem, ctx.stream()>>>(
      B_c, ne, H, qk_dim, warps, q_5p, k_5p, b_hm_all, h_tot, bias_col0, s_buf, dqk_c_s_buf, s_qdk_buf, ls_buf,
      saved_probs);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// =============================================================================
// Zero-Transpose Fused FP32 `c256` Dense-V Engine (`ne <= 32, H * hd == 256`):
// Eliminates `V_hm`, `S_V_hm`, `dense_v_sparse_add_to_hm`, and cuBLAS `S @ V_hm`!
// =============================================================================
static __global__ __launch_bounds__(256) void dense_v_tm_val_lap_add_c256_kernel(std::size_t B_c,
                                                                                 std::size_t ne,
                                                                                 const float* __restrict__ v_a_tm,
                                                                                 ConstDeviceJetView<float> v_5p,
                                                                                 float* __restrict__ v_val_out,
                                                                                 float* __restrict__ v_lap_out,
                                                                                 float* __restrict__ saved_v_val,
                                                                                 const float* projected_lap) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t j = tok - b * ne;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int c = static_cast<int>(threadIdx.x);
  const auto row = projected_lap ? tok : tok * n_pl;
  const float vv = __ldg(v_a_tm + row * 256 + c) + __ldg(v_5p.val_ptr(b) + j * 256 + c);
  const float* lap = projected_lap ? projected_lap : v_a_tm + (D + 1) * 256;
  const float vl = __ldg(lap + row * 256 + c) + __ldg(v_5p.lap_ptr(b) + j * 256 + c);
  v_val_out[tok * 256 + c] = vv;
  v_lap_out[tok * 256 + c] = vl;
  if (saved_v_val != nullptr)
    saved_v_val[tok * 256 + c] = vv;
}

static __global__ __launch_bounds__(256) void dense_v_tm_val_base_c256_kernel(std::size_t B_c,
                                                                              std::size_t ne,
                                                                              std::size_t H,
                                                                              std::size_t hd,
                                                                              const float* __restrict__ s_buf,
                                                                              const float* __restrict__ dqk_c_s,
                                                                              const float* __restrict__ ls_buf,
                                                                              const float* __restrict__ v_val,
                                                                              const float* __restrict__ v_lap,
                                                                              float* __restrict__ o_val_out,
                                                                              float* __restrict__ o_lap_acc_out,
                                                                              float* __restrict__ do_q_diag_out,
                                                                              float* __restrict__ saved_attn_out) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const int c = static_cast<int>(threadIdx.x);
  const std::size_t h = static_cast<std::size_t>(c) / hd;
  const std::size_t row_hi = (b * H + h) * ne + i;
  const float* s_row = s_buf + row_hi * ne;
  const float* ls_row = ls_buf + row_hi * ne;
  const float* dqc = dqk_c_s + row_hi * 3 * ne;
  const float* vv_b = v_val + b * ne * 256 + c;
  const float* vl_b = v_lap + b * ne * 256 + c;

  float ov = 0.0f, ol = 0.0f, dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
  for (std::size_t j = 0; j < ne; ++j) {
    const float sij = __ldg(s_row + j);
    const float vj = __ldg(vv_b + j * 256);
    const float vlj = __ldg(vl_b + j * 256);
    ov = fmaf(sij, vj, ov);
    ol = fmaf(sij, vlj, fmaf(__ldg(ls_row + j), vj, ol));
    dq0 = fmaf(__ldg(dqc + 0 * ne + j), vj, dq0);
    dq1 = fmaf(__ldg(dqc + 1 * ne + j), vj, dq1);
    dq2 = fmaf(__ldg(dqc + 2 * ne + j), vj, dq2);
  }
  o_val_out[tok * 256 + c] = ov;
  o_lap_acc_out[tok * 256 + c] = ol;
  do_q_diag_out[(tok * 3 + 0) * 256 + c] = dq0;
  do_q_diag_out[(tok * 3 + 1) * 256 + c] = dq1;
  do_q_diag_out[(tok * 3 + 2) * 256 + c] = dq2;
  if (saved_attn_out != nullptr)
    saved_attn_out[tok * 256 + c] = ov;
}

template <int MAX_NE, bool HasOutProj, bool Factored = false>
__global__ __launch_bounds__(128,
                             4) void dense_v_fused_sv_grad_encode_c256_f2_kernel(std::size_t B_c,
                                                                                 std::size_t ne,
                                                                                 std::size_t ns0,
                                                                                 std::size_t H,
                                                                                 std::size_t hd,
                                                                                 const float* __restrict__ s_buf,
                                                                                 const float* __restrict__ dqk_c_s,
                                                                                 const float* __restrict__ s_qdk,
                                                                                 const float* __restrict__ v_a_tm,
                                                                                 ConstDeviceJetView<float> v_5p,
                                                                                 const float* __restrict__ v_val,
                                                                                 const float* __restrict__ o_val,
                                                                                 const float* __restrict__ do_q_diag,
                                                                                 float* __restrict__ o_lap_acc,
                                                                                 float* __restrict__ a_tm,
                                                                                 __half* __restrict__ enc_hi,
                                                                                 __half* __restrict__ enc_lo,
                                                                                 float* __restrict__ enc_sc,
                                                                                 ProjectedV<float> f = {}) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t ec = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || b >= B_c)
    return;

  const std::size_t e = ec / 3;
  const std::size_t ax = ec - e * 3;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int c0 = tid * 2;
  const std::size_t h = static_cast<std::size_t>(c0) / hd;  // `hd` even -> c0, c0+1 share head `h`
  const std::size_t ns1 = ne - ns0;

  extern __shared__ float sm_dv[];
  float* s_S = sm_dv;
  float* s_qdk_e = s_S + H * ne * ne;
  float* s_dqk_e = s_qdk_e + H * ne;
  float* s_mx = s_dqk_e + H * ne;                 // [2 * 4]
  int* s_bad = reinterpret_cast<int*>(s_mx + 8);  // [2 * 4]

  const std::size_t hnn = H * ne * ne;
  const float* s_b = s_buf + b * hnn;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < hnn; idx += 128) {
    s_S[idx] = __ldg(s_b + idx);
  }
  const std::size_t hn = H * ne;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < hn; idx += 128) {
    const std::size_t hh = idx / ne;
    const std::size_t ii = idx - hh * ne;
    const std::size_t row_hi = (b * H + hh) * ne + ii;
    s_qdk_e[idx] = __ldg(s_qdk + (row_hi * 3 + ax) * ne + e);
    const std::size_t row_he = (b * H + hh) * ne + e;
    s_dqk_e[idx] = __ldg(dqk_c_s + (row_he * 3 + ax) * ne + ii);
  }
  __syncthreads();

  float2 vj[MAX_NE];
  const std::size_t base_v = (b * ne * n_pl + (1 + ec)) * 256 + static_cast<std::size_t>(c0);
  const std::size_t stride_v = n_pl * 256;
  const int ne_i = static_cast<int>(ne);
  const int e_i = static_cast<int>(e);
  const float2 v5 = __ldg(reinterpret_cast<const float2*>(v_5p.grad_ptr(b, ax) + e * 256 + c0));
  float2 vj_e = make_float2(0.0f, 0.0f);
  float cqx = 0.0f, cqy = 0.0f;
  const float* dqk_h = s_dqk_e + h * ne;
#pragma unroll
  for (int j = 0; j < MAX_NE; ++j) {
    if (j < ne_i) {
      float2 v{};
      if constexpr (Factored) {
        const auto tok = b * ne + j;
        const auto ch = tok * 256 + c0;
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(f.s) + tok * ne + e);
        const float4 g4 = __ldg(reinterpret_cast<const float4*>(f.gamma) + tok * D + ec);
        const float s[4] = {s4.x, s4.y, s4.z, s4.w};
        const float g[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
        for (int h0 = 0; h0 < 4; ++h0) {
          const auto src = (h0 * B_c + b) * ne;
          const auto dc = (3 * src + ec) * 256 + c0;
          const float2 a = __ldg(reinterpret_cast<const float2*>(f.v + (src + e) * 256 + c0));
          const float2 o = __ldg(reinterpret_cast<const float2*>(f.o + (src + j) * 256 + c0));
          const float2 dv = __ldg(reinterpret_cast<const float2*>(f.dv + dc));
          v.x = fmaf(s[h0], dv.x, fmaf(g[h0], a.x - o.x, v.x));
          v.y = fmaf(s[h0], dv.y, fmaf(g[h0], a.y - o.y, v.y));
          if (j == e_i) {
            const float2 diag = __ldg(reinterpret_cast<const float2*>(f.diagonal + dc));
            v.x += diag.x;
            v.y += diag.y;
          }
        }
        const float sv = f.norm[tok];
        const float sal = sv * f.alpha[tok * D + ec];
        const float2 y = __ldg(reinterpret_cast<const float2*>(f.value + ch));
        v.x = fmaf(-sal, y.x, sv * v.x);
        v.y = fmaf(-sal, y.y, sv * v.y);
      } else {
        v = __ldg(reinterpret_cast<const float2*>(v_a_tm + base_v + j * stride_v));
      }
      if (j == e_i) {
        v.x += v5.x;
        v.y += v5.y;
        vj_e = v;
      }
      vj[j] = v;
      const float w = dqk_h[j];
      cqx = fmaf(w, v.x, cqx);
      cqy = fmaf(w, v.y, cqy);
    } else {
      vj[j] = make_float2(0.0f, 0.0f);
    }
  }
  const float cross_qx = 2.0f * cqx;
  const float cross_qy = 2.0f * cqy;
  const float2 v_val_e = __ldg(reinterpret_cast<const float2*>(v_val + (b * ne + e) * 256 + c0));
  const float2 do_q_e = __ldg(reinterpret_cast<const float2*>(do_q_diag + ((b * ne + e) * 3 + ax) * 256 + c0));
  const int i_stagger = static_cast<int>(ec % ne);

  for (int i0 = 0; i0 < ne_i; ++i0) {
    const int i = (i0 + i_stagger < ne_i) ? (i0 + i_stagger) : (i0 + i_stagger - ne_i);
    const float* s_row = s_S + (h * ne + static_cast<std::size_t>(i)) * ne;
    float svx = 0.0f, svy = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_NE; ++j) {
      if (j < ne_i) {
        const float sij = s_row[j];
        svx = fmaf(sij, vj[j].x, svx);
        svy = fmaf(sij, vj[j].y, svy);
      }
    }
    const float sq = s_qdk_e[h * ne + static_cast<std::size_t>(i)];
    const std::size_t tok = b * ne + static_cast<std::size_t>(i);
    const bool is_diag = (static_cast<std::size_t>(i) == e);
    const float lap_dx = fmaf(2.0f * sq, vj_e.x - svx, is_diag ? cross_qx : 0.0f);
    const float lap_dy = fmaf(2.0f * sq, vj_e.y - svy, is_diag ? cross_qy : 0.0f);
    atomicAdd(o_lap_acc + tok * 256 + c0, lap_dx);
    atomicAdd(o_lap_acc + tok * 256 + c0 + 1, lap_dy);

    const float2 oi = __ldg(reinterpret_cast<const float2*>(o_val + tok * 256 + c0));
    float vx = fmaf(sq, v_val_e.x - oi.x, svx);
    float vy = fmaf(sq, v_val_e.y - oi.y, svy);
    if (is_diag) {
      vx += do_q_e.x;
      vy += do_q_e.y;
    }

    if constexpr (!HasOutProj) {
      const float2 prev = __ldg(reinterpret_cast<const float2*>(a_tm + (tok * n_pl + (1 + ec)) * 256 + c0));
      vx += prev.x;
      vy += prev.y;
    }

    const int buf_id = i0 & 1;
    const bool bad = !isfinite(vx) || !isfinite(vy);
    const int w_bad = (__any_sync(detail_attn::kFullMask, bad) != 0) ? 1 : 0;
    float mx = bad ? 0.0f : fmaxf(fabsf(vx), fabsf(vy));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
    if (lane == 0) {
      s_mx[buf_id * 4 + wid] = mx;
      s_bad[buf_id * 4 + wid] = w_bad;
    }
    __syncthreads();
    const float* m_row = s_mx + buf_id * 4;
    const int* b_row = s_bad + buf_id * 4;
    const float row_mx = fmaxf(fmaxf(m_row[0], m_row[1]), fmaxf(m_row[2], m_row[3]));
    const bool row_bad = ((b_row[0] | b_row[1] | b_row[2] | b_row[3]) != 0);
    float sc, inv_sc;
    detail_tc::exact_pow2_scale_f32_checked(row_mx, row_bad, sc, inv_sc);
    const std::size_t row = (static_cast<std::size_t>(i) < ns0)
                                ? ((b * ns0 + static_cast<std::size_t>(i)) * D + ec)
                                : (B_c * ns0 * D + (b * ns1 + (static_cast<std::size_t>(i) - ns0)) * D + ec);
    if (tid == 0)
      enc_sc[row] = sc;
    __half h0, l0, h1, l1;
    if (row_bad) {
      h0 = __float2half(0.0f);
      l0 = h0;
      h1 = h0;
      l1 = h0;
    } else {
      detail_tc::split_f32_to_2xf16(vx, inv_sc, h0, l0);
      detail_tc::split_f32_to_2xf16(vy, inv_sc, h1, l1);
    }
    *reinterpret_cast<__half2*>(enc_hi + row * 256 + c0) = __halves2half2(h0, h1);
    *reinterpret_cast<__half2*>(enc_lo + row * 256 + c0) = __halves2half2(l0, l1);
  }
}

template <int MAX_NE, bool HasOutProj>
__global__ __launch_bounds__(256) void dense_v_fused_sv_grad_encode_c256_kernel(std::size_t B_c,
                                                                                std::size_t ne,
                                                                                std::size_t ns0,
                                                                                std::size_t H,
                                                                                std::size_t hd,
                                                                                const float* __restrict__ s_buf,
                                                                                const float* __restrict__ dqk_c_s,
                                                                                const float* __restrict__ s_qdk,
                                                                                const float* __restrict__ v_a_tm,
                                                                                ConstDeviceJetView<float> v_5p,
                                                                                const float* __restrict__ v_val,
                                                                                const float* __restrict__ o_val,
                                                                                const float* __restrict__ do_q_diag,
                                                                                float* __restrict__ o_lap_acc,
                                                                                float* __restrict__ a_tm,
                                                                                __half* __restrict__ enc_hi,
                                                                                __half* __restrict__ enc_lo,
                                                                                float* __restrict__ enc_sc) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t ec = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || b >= B_c)
    return;

  const std::size_t e = ec / 3;
  const std::size_t ax = ec - e * 3;
  const int c = static_cast<int>(threadIdx.x);
  const int wid = c >> 5;
  const int lane = c & 31;
  const std::size_t h = static_cast<std::size_t>(c) / hd;
  const std::size_t ns1 = ne - ns0;

  extern __shared__ float sm_dv[];
  float* s_S = sm_dv;
  float* s_qdk_e = s_S + H * ne * ne;
  float* s_dqk_e = s_qdk_e + H * ne;
  float* s_mx = s_dqk_e + H * ne;                  // [2 * 8]
  int* s_bad = reinterpret_cast<int*>(s_mx + 16);  // [2 * 8]

  const std::size_t hnn = H * ne * ne;
  const float* s_b = s_buf + b * hnn;
  for (std::size_t idx = static_cast<std::size_t>(c); idx < hnn; idx += 256) {
    s_S[idx] = __ldg(s_b + idx);
  }
  const std::size_t hn = H * ne;
  for (std::size_t idx = static_cast<std::size_t>(c); idx < hn; idx += 256) {
    const std::size_t hh = idx / ne;
    const std::size_t ii = idx - hh * ne;
    const std::size_t row_hi = (b * H + hh) * ne + ii;
    s_qdk_e[idx] = __ldg(s_qdk + (row_hi * 3 + ax) * ne + e);
    const std::size_t row_he = (b * H + hh) * ne + e;
    s_dqk_e[idx] = __ldg(dqk_c_s + (row_he * 3 + ax) * ne + ii);
  }
  __syncthreads();

  float vj[MAX_NE];
  const std::size_t base_v = (b * ne * n_pl + (1 + ec)) * 256 + static_cast<std::size_t>(c);
  const std::size_t stride_v = n_pl * 256;
  const int ne_i = static_cast<int>(ne);
  const int e_i = static_cast<int>(e);
  const float v5 = __ldg(v_5p.grad_ptr(b, ax) + e * 256 + c);
  float vj_e = 0.0f;
  float cq = 0.0f;
  const float* dqk_h = s_dqk_e + h * ne;
#pragma unroll
  for (int j = 0; j < MAX_NE; ++j) {
    if (j < ne_i) {
      float v = __ldg(v_a_tm + base_v + static_cast<std::size_t>(j) * stride_v);
      if (j == e_i) {
        v += v5;
        vj_e = v;
      }
      vj[j] = v;
      cq = fmaf(dqk_h[j], v, cq);
    } else {
      vj[j] = 0.0f;
    }
  }
  const float cross_q_e = 2.0f * cq;
  const float v_val_e = __ldg(v_val + (b * ne + e) * 256 + c);
  const float do_q_e = __ldg(do_q_diag + ((b * ne + e) * 3 + ax) * 256 + c);
  const int i_stagger = static_cast<int>(ec % ne);

  for (int i0 = 0; i0 < ne_i; ++i0) {
    const int i = (i0 + i_stagger < ne_i) ? (i0 + i_stagger) : (i0 + i_stagger - ne_i);
    const float* s_row = s_S + (h * ne + static_cast<std::size_t>(i)) * ne;
    float sv = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_NE; ++j) {
      if (j < ne_i)
        sv = fmaf(s_row[j], vj[j], sv);
    }
    const float sq = s_qdk_e[h * ne + static_cast<std::size_t>(i)];
    const std::size_t tok = b * ne + static_cast<std::size_t>(i);
    const float lap_d = fmaf(2.0f * sq, vj_e - sv, (static_cast<std::size_t>(i) == e) ? cross_q_e : 0.0f);
    atomicAdd(o_lap_acc + tok * 256 + c, lap_d);

    const float oi = __ldg(o_val + tok * 256 + c);
    float val = fmaf(sq, v_val_e - oi, sv);
    if (static_cast<std::size_t>(i) == e)
      val += do_q_e;

    if constexpr (!HasOutProj) {
      val += __ldg(a_tm + (tok * n_pl + (1 + ec)) * 256 + c);
    }

    const int buf_id = i0 & 1;
    const bool bad = !isfinite(val);
    const int w_bad = (__any_sync(detail_attn::kFullMask, bad) != 0) ? 1 : 0;
    float mx = bad ? 0.0f : fabsf(val);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(detail_attn::kFullMask, mx, d));
    if (lane == 0) {
      s_mx[buf_id * 8 + wid] = mx;
      s_bad[buf_id * 8 + wid] = w_bad;
    }
    __syncthreads();
    const float* m_row = s_mx + buf_id * 8;
    const int* b_row = s_bad + buf_id * 8;
    const float row_mx = fmaxf(fmaxf(fmaxf(m_row[0], m_row[1]), fmaxf(m_row[2], m_row[3])),
                               fmaxf(fmaxf(m_row[4], m_row[5]), fmaxf(m_row[6], m_row[7])));
    const bool row_bad = ((b_row[0] | b_row[1] | b_row[2] | b_row[3] | b_row[4] | b_row[5] | b_row[6] | b_row[7]) != 0);
    float sc, inv_sc;
    detail_tc::exact_pow2_scale_f32_checked(row_mx, row_bad, sc, inv_sc);
    const std::size_t row = (static_cast<std::size_t>(i) < ns0)
                                ? ((b * ns0 + static_cast<std::size_t>(i)) * D + ec)
                                : (B_c * ns0 * D + (b * ns1 + (static_cast<std::size_t>(i) - ns0)) * D + ec);
    if (c == 0)
      enc_sc[row] = sc;
    __half hv, lv;
    if (row_bad) {
      hv = __float2half(0.0f);
      lv = hv;
    } else {
      detail_tc::split_f32_to_2xf16(val, inv_sc, hv, lv);
    }
    enc_hi[row * 256 + c] = hv;
    enc_lo[row * 256 + c] = lv;
  }
}

static __global__ __launch_bounds__(256) void dense_v_tm_val_lap_finish_c256_kernel(
    std::size_t B_c,
    std::size_t ne,
    const float* __restrict__ add_vl,  // [2 * bn, 256]: [val; lap]
    float* __restrict__ a_tm,
    float* __restrict__ a_val_lap_out,
    float* __restrict__ saved_attended) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  const std::size_t bn = B_c * ne;
  if (tok >= bn)
    return;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int c = static_cast<int>(threadIdx.x);
  float* av_p = a_tm + (tok * n_pl + 0) * 256 + c;
  float* al_p = a_tm + (tok * n_pl + D + 1) * 256 + c;
  const float av = *av_p + __ldg(add_vl + tok * 256 + c);
  const float al = *al_p + __ldg(add_vl + (bn + tok) * 256 + c);
  *av_p = av;
  *al_p = al;
  a_val_lap_out[tok * 256 + c] = av;
  a_val_lap_out[(bn + tok) * 256 + c] = al;
  if (saved_attended != nullptr)
    saved_attended[tok * 256 + c] = av;
}

// =============================================================================
// General Zero-Transpose Fused FP32 Dense-V Engine (`d_a in {64, 96, 128, 256}`, `ne <= 48`):
// Eliminates `V_hm`, `S_V_hm`, `dense_v_sparse_add_to_hm`, cuBLAS `S @ V_hm`, & `grad_finalize`!
// =============================================================================
template <int kDa>
__global__ __launch_bounds__(kDa) void dense_v_tm_val_lap_add_spec_kernel(std::size_t B_c,
                                                                          std::size_t ne,
                                                                          const float* __restrict__ v_a_tm,
                                                                          ConstDeviceJetView<float> v_5p,
                                                                          float* __restrict__ v_val_out,
                                                                          float* __restrict__ v_lap_out,
                                                                          float* __restrict__ saved_v_val) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t j = tok - b * ne;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int c = static_cast<int>(threadIdx.x);
  const float vv = __ldg(v_a_tm + (tok * n_pl + 0) * kDa + c) + __ldg(v_5p.val_ptr(b) + j * kDa + c);
  const float vl = __ldg(v_a_tm + (tok * n_pl + D + 1) * kDa + c) + __ldg(v_5p.lap_ptr(b) + j * kDa + c);
  v_val_out[tok * kDa + c] = vv;
  v_lap_out[tok * kDa + c] = vl;
  if (saved_v_val != nullptr)
    saved_v_val[tok * kDa + c] = vv;
}

template <int kDa>
__global__ __launch_bounds__(kDa) void dense_v_tm_val_base_spec_kernel(std::size_t B_c,
                                                                       std::size_t ne,
                                                                       std::size_t H,
                                                                       std::size_t hd,
                                                                       const float* __restrict__ s_buf,
                                                                       const float* __restrict__ dqk_c_s,
                                                                       const float* __restrict__ ls_buf,
                                                                       const float* __restrict__ v_val,
                                                                       const float* __restrict__ v_lap,
                                                                       float* __restrict__ o_val_out,
                                                                       float* __restrict__ o_lap_acc_out,
                                                                       float* __restrict__ do_q_diag_out,
                                                                       float* __restrict__ saved_attn_out) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t b = tok / ne;
  const std::size_t i = tok - b * ne;
  const int c = static_cast<int>(threadIdx.x);
  const std::size_t h = static_cast<std::size_t>(c) / hd;

  extern __shared__ float sm_vb[];
  const std::size_t hn = H * ne;
  float* s_s = sm_vb;
  float* s_ls = s_s + hn;
  float* s_dqc = s_ls + hn;  // [H, 3, ne]
  for (std::size_t idx = static_cast<std::size_t>(c); idx < hn; idx += kDa) {
    const std::size_t hh = idx / ne;
    const std::size_t jj = idx - hh * ne;
    const std::size_t row = (b * H + hh) * ne + i;
    s_s[idx] = __ldg(s_buf + row * ne + jj);
    s_ls[idx] = __ldg(ls_buf + row * ne + jj);
  }
  const std::size_t h3n = 3 * hn;
  for (std::size_t idx = static_cast<std::size_t>(c); idx < h3n; idx += kDa) {
    const std::size_t hh = idx / (3 * ne);
    const std::size_t rem = idx - hh * (3 * ne);
    const std::size_t row = (b * H + hh) * ne + i;
    s_dqc[idx] = __ldg(dqk_c_s + row * 3 * ne + rem);
  }
  __syncthreads();

  const float* s_row = s_s + h * ne;
  const float* ls_row = s_ls + h * ne;
  const float* dqc = s_dqc + h * 3 * ne;
  const float* vv_b = v_val + b * ne * kDa + c;
  const float* vl_b = v_lap + b * ne * kDa + c;

  float ov = 0.0f, ol = 0.0f, dq0 = 0.0f, dq1 = 0.0f, dq2 = 0.0f;
  for (std::size_t j = 0; j < ne; ++j) {
    const float sij = s_row[j];
    const float vj = __ldg(vv_b + j * kDa);
    const float vlj = __ldg(vl_b + j * kDa);
    ov = fmaf(sij, vj, ov);
    ol = fmaf(sij, vlj, fmaf(ls_row[j], vj, ol));
    dq0 = fmaf(dqc[0 * ne + j], vj, dq0);
    dq1 = fmaf(dqc[1 * ne + j], vj, dq1);
    dq2 = fmaf(dqc[2 * ne + j], vj, dq2);
  }
  o_val_out[tok * kDa + c] = ov;
  o_lap_acc_out[tok * kDa + c] = ol;
  do_q_diag_out[(tok * 3 + 0) * kDa + c] = dq0;
  do_q_diag_out[(tok * 3 + 1) * kDa + c] = dq1;
  do_q_diag_out[(tok * 3 + 2) * kDa + c] = dq2;
  if (saved_attn_out != nullptr)
    saved_attn_out[tok * kDa + c] = ov;
}

template <int kDa, int kMaxNe, bool AccumOut>
__global__ __launch_bounds__(kDa) void dense_v_tm_fused_sv_grad_spec_kernel(std::size_t B_c,
                                                                            std::size_t ne,
                                                                            std::size_t H,
                                                                            std::size_t hd,
                                                                            const float* __restrict__ s_buf,
                                                                            const float* __restrict__ dqk_c_s,
                                                                            const float* __restrict__ s_qdk,
                                                                            const float* __restrict__ v_a_tm,
                                                                            ConstDeviceJetView<float> v_5p,
                                                                            const float* __restrict__ v_val,
                                                                            const float* __restrict__ o_val,
                                                                            const float* __restrict__ do_q_diag,
                                                                            float* __restrict__ o_lap_acc,
                                                                            float* __restrict__ out_buf) {
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t ec = static_cast<std::size_t>(blockIdx.y);
  if (ec >= D || b >= B_c)
    return;

  const std::size_t e = ec / 3;
  const std::size_t ax = ec - e * 3;
  const int c = static_cast<int>(threadIdx.x);
  const std::size_t h = static_cast<std::size_t>(c) / hd;

  extern __shared__ float sm_dv[];
  const std::size_t hnn = H * ne * ne;
  const std::size_t hn = H * ne;
  float* s_S = sm_dv;
  float* s_qdk_e = s_S + hnn;
  float* s_dqk_e = s_qdk_e + hn;

  const float* s_b = s_buf + b * hnn;
  for (std::size_t idx = static_cast<std::size_t>(c); idx < hnn; idx += kDa) {
    s_S[idx] = __ldg(s_b + idx);
  }
  for (std::size_t idx = static_cast<std::size_t>(c); idx < hn; idx += kDa) {
    const std::size_t hh = idx / ne;
    const std::size_t ii = idx - hh * ne;
    const std::size_t row_hi = (b * H + hh) * ne + ii;
    s_qdk_e[idx] = __ldg(s_qdk + (row_hi * 3 + ax) * ne + e);
    const std::size_t row_he = (b * H + hh) * ne + e;
    s_dqk_e[idx] = __ldg(dqk_c_s + (row_he * 3 + ax) * ne + ii);
  }
  __syncthreads();

  float vj[kMaxNe];
  const std::size_t base_v = (b * ne * n_pl + (1 + ec)) * kDa + static_cast<std::size_t>(c);
  const std::size_t stride_v = n_pl * kDa;
  const int ne_i = static_cast<int>(ne);
  const int e_i = static_cast<int>(e);
  const float v5 = __ldg(v_5p.grad_ptr(b, ax) + e * kDa + c);
  float vj_e = 0.0f;
  float cq = 0.0f;
  const float* dqk_h = s_dqk_e + h * ne;
#pragma unroll
  for (int j = 0; j < kMaxNe; ++j) {
    if (j < ne_i) {
      float v = __ldg(v_a_tm + base_v + static_cast<std::size_t>(j) * stride_v);
      if (j == e_i) {
        v += v5;
        vj_e = v;
      }
      vj[j] = v;
      cq = fmaf(dqk_h[j], v, cq);
    } else {
      vj[j] = 0.0f;
    }
  }
  const float cross_q = 2.0f * cq;
  const float v_val_e = __ldg(v_val + (b * ne + e) * kDa + c);
  const float do_q_e = __ldg(do_q_diag + ((b * ne + e) * 3 + ax) * kDa + c);
  const int i_stagger = static_cast<int>(ec % ne);

  for (int i0 = 0; i0 < ne_i; ++i0) {
    const int i = (i0 + i_stagger < ne_i) ? (i0 + i_stagger) : (i0 + i_stagger - ne_i);
    const float* s_row = s_S + (h * ne + static_cast<std::size_t>(i)) * ne;
    float sv = 0.0f;
#pragma unroll
    for (int j = 0; j < kMaxNe; ++j) {
      if (j < ne_i)
        sv = fmaf(s_row[j], vj[j], sv);
    }
    const float sq = s_qdk_e[h * ne + static_cast<std::size_t>(i)];
    const std::size_t tok = b * ne + static_cast<std::size_t>(i);
    const bool is_diag = (i == e_i);
    const float lap_d = fmaf(2.0f * sq, vj_e - sv, is_diag ? cross_q : 0.0f);
    atomicAdd(o_lap_acc + tok * kDa + c, lap_d);

    const float oi = __ldg(o_val + tok * kDa + c);
    float gx = fmaf(sq, v_val_e - oi, sv);
    if (is_diag)
      gx += do_q_e;

    float* dst = out_buf + (tok * n_pl + (1 + ec)) * kDa + c;
    if constexpr (AccumOut) {
      *dst += gx;
    } else {
      *dst = gx;
    }
  }
}

template <int kDa, bool AccumOut>
__global__ __launch_bounds__(kDa) void dense_v_tm_val_lap_finish_spec_kernel(std::size_t B_c,
                                                                             std::size_t ne,
                                                                             const float* __restrict__ o_val,
                                                                             const float* __restrict__ o_lap_acc,
                                                                             float* __restrict__ out_buf,
                                                                             float* __restrict__ saved_attended) {
  const std::size_t tok = static_cast<std::size_t>(blockIdx.x);
  if (tok >= B_c * ne)
    return;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const int c = static_cast<int>(threadIdx.x);
  float* dst_v = out_buf + (tok * n_pl + 0) * kDa + c;
  float* dst_l = out_buf + (tok * n_pl + D + 1) * kDa + c;
  float av = __ldg(o_val + tok * kDa + c);
  float al = __ldg(o_lap_acc + tok * kDa + c);
  if constexpr (AccumOut) {
    av += *dst_v;
    al += *dst_l;
  }
  *dst_v = av;
  *dst_l = al;
  if (saved_attended != nullptr)
    saved_attended[tok * kDa + c] = av;
}

}  // namespace detail_dense_v

template <typename T>
inline void preconfigure_dense_v_scores_smem(const CudaContext& ctx, std::size_t ne) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  auto try_preconf = [&](auto fn, std::size_t smem) {
    if (smem > 0)
      (void)configure_kernel_smem(ctx, fn, smem);
  };
  {
    auto fn = detail_dense_v::dense_v_sparse_scores_jet_kernel<T>;
    const std::size_t max_jet = detail_attn::max_legal_dyn_smem(ctx.device_id(), fn, max_smem);
    std::size_t smem = 4 * 8 * ne * sizeof(T);
    if (smem > max_jet)
      smem = 8 * ne * sizeof(T);
    try_preconf(fn, smem);
  }
  if (ne > 0 && ne <= 64) {
    const std::size_t sc8 = (5 * ne * 8 + 4 * (8 * ne + 5 * 8)) * sizeof(T);
    const std::size_t sc16 = (5 * ne * 16 + 4 * (8 * ne + 5 * 16)) * sizeof(T);
    (void)detail_attn::configure_attn_kernel_smem<146, T>(ctx, detail_dense_v::dense_v_sparse_scores_coop_kernel<T, 8>,
                                                          sc8);
    (void)detail_attn::configure_attn_kernel_smem<147, T>(ctx, detail_dense_v::dense_v_sparse_scores_coop_kernel<T, 16>,
                                                          sc16);
    // Clamp to each kernel's legal dynamic SMEM (`max_smem - attr.sharedSizeBytes`) so GPUs where
    // `hd == 32` exceeds opt-in SMEM still preconfigure the max legal cap before graph capture.
    const std::size_t want_vl = 4 * ne * 32 * sizeof(T);
    const std::size_t vl_cap0 = std::min<std::size_t>(
        want_vl, detail_attn::max_legal_dyn_smem(ctx.device_id(), detail_dense_v::dense_v_val_lap_coop_kernel<T, false>,
                                                 max_smem));
    if (vl_cap0 > 0) {
      (void)detail_attn::configure_attn_kernel_smem<148, T>(ctx, detail_dense_v::dense_v_val_lap_coop_kernel<T, false>,
                                                            vl_cap0);
    }
    const std::size_t vl_cap1 = std::min<std::size_t>(
        want_vl, detail_attn::max_legal_dyn_smem(ctx.device_id(), detail_dense_v::dense_v_val_lap_coop_kernel<T, true>,
                                                 max_smem));
    if (vl_cap1 > 0) {
      (void)detail_attn::configure_attn_kernel_smem<149, T>(ctx, detail_dense_v::dense_v_val_lap_coop_kernel<T, true>,
                                                            vl_cap1);
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 4, false>,
                detail_tc::kFusedWaa3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<false, 4, false>,
                detail_tc::kFusedWaa3xFp16V2SmemBytes);
    try_preconf(detail_tc::gemm_3xfp16_sm80_64x256_add_encode_c256_kernel, detail_tc::kFusedWaa3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 0, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<false, 0, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 1, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<false, 1, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 2, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<false, 2, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 3, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<false, 3, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 4, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
    try_preconf(detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<false, 4, true>,
                detail_tc::kFusedWaaWo3xFp16V2SmemBytes);
  }
  const std::size_t l0_smem = compact_c256_attn_smem_bytes<T>(ne);
  const std::size_t wide_smem = compact_l0_smem_bytes<T, 64>(ne);
  try_preconf(detail_attn::sparse_qk_compact_l0_c256_kernel<T, 64>, wide_smem);
  try_preconf(detail_attn::sparse_qk_compact_l0_c256_kernel<T>, l0_smem);
  auto preconf_spec = [&](auto qk_tag) {
    constexpr int kQk = decltype(qk_tag)::value;
    const std::size_t s_sc = detail_dense_v::dense_v_scores_spec_smem_bytes<T, kQk>(ne);
    try_preconf(detail_dense_v::dense_v_sparse_scores_jet_spec_kernel<T, kQk>, s_sc);
    constexpr std::size_t kS = static_cast<std::size_t>(kQk + 1);
    const std::size_t s_l0 =
        (detail_attn::kAttnWarpsPerCta * (2 * ne + 5 * kS) + 4 * detail_attn::kCoopJTile * kS) * sizeof(T);
    try_preconf(detail_attn::sparse_qk_bias_attention_jet_tm_spec_kernel<T, kQk, kQk>, s_l0);
  };
  preconf_spec(std::integral_constant<int, 32>{});
  preconf_spec(std::integral_constant<int, 48>{});
  preconf_spec(std::integral_constant<int, 64>{});
}

/// General exact Dense-V Attention Jet (`TokenMajor == true`: `[B_c, ne, D+2, d_a]`,
/// `TokenMajor == false`: plane-major `[B_c, D+2, ne, d_a]`).
/// `v_a_buf` holds `a_in @ v_w_a` in the same layout as `out_buf` and may be overwritten as scratch
/// (`S_V_hm`) once `V_hm` is built!
template <typename T, bool TokenMajor, bool AccumOut>
inline void launch_dense_v_bias_attention_jet_general(CudaContext& ctx,
                                                      std::size_t B_c,
                                                      std::size_t ne,
                                                      std::size_t H,
                                                      std::size_t qk_dim,
                                                      std::size_t hd,
                                                      ConstDeviceJetView<T> q_5p,
                                                      ConstDeviceJetView<T> k_5p,
                                                      ConstDeviceJetView<T> v_5p,
                                                      const T* b_hm_all,
                                                      std::size_t h_tot,
                                                      std::size_t bias_col0,
                                                      T* v_a_and_sv_scratch,
                                                      T* out_buf,
                                                      T* saved_probs = nullptr,
                                                      T* saved_v_val = nullptr,
                                                      T* saved_attn_out = nullptr,
                                                      T* saved_attended = nullptr) {
  if (B_c == 0 || ne == 0 || H == 0 || hd == 0)
    return;
  DeviceArenaScope sc(ctx.arena());
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bh_tot = B_c * H;
  const std::size_t bn = B_c * ne;
  const std::size_t nn = ne * ne;

  T* s_buf = ctx.arena().alloc<T>(bh_tot * nn);
  T* dqk_c_s_buf = ctx.arena().alloc<T>(bh_tot * 3 * nn);
  T* s_qdk_buf = ctx.arena().alloc<T>(bh_tot * 3 * nn);
  T* ls_buf = ctx.arena().alloc<T>(bh_tot * nn);
  detail_dense_v::launch_dense_v_scores<T>(ctx, B_c, ne, H, qk_dim, q_5p, k_5p, b_hm_all, h_tot, bias_col0, s_buf,
                                           dqk_c_s_buf, s_qdk_buf, ls_buf, saved_probs);

  const std::size_t d_a = H * hd;
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t tile_smem = 16 * d_a * sizeof(T);
  const std::size_t vl_smem = 4 * ne * hd * sizeof(T);
  const std::size_t max_vl_dyn = detail_attn::max_legal_dyn_smem(
      ctx.device_id(), detail_dense_v::dense_v_val_lap_coop_kernel<T, AccumOut>, max_smem);
  const std::size_t max_tile_dyn = detail_attn::max_legal_dyn_smem(
      ctx.device_id(), detail_dense_v::dense_v_sparse_add_to_hm_tiled_kernel<T>, max_smem);
  const std::size_t def_tile_dyn = (def_smem > (max_smem - max_tile_dyn)) ? (def_smem - (max_smem - max_tile_dyn)) : 0;
  const std::size_t max_gf_dyn = detail_attn::max_legal_dyn_smem(
      ctx.device_id(), detail_dense_v::dense_v_grad_finalize_tiled_kernel<T, AccumOut>, max_smem);
  const std::size_t def_gf_dyn = (def_smem > (max_smem - max_gf_dyn)) ? (def_smem - (max_smem - max_gf_dyn)) : 0;
  const bool tiled_eligible = TokenMajor && !detail_attn::disable_fast_dense_v() && (v_a_and_sv_scratch != out_buf) &&
                              ((hd * sizeof(T)) % 16u == 0u) && ((d_a * sizeof(T)) % 16u == 0u) &&
                              (reinterpret_cast<std::uintptr_t>(v_a_and_sv_scratch) % 16u == 0u) &&
                              (reinterpret_cast<std::uintptr_t>(out_buf) % 16u == 0u) && (hd <= 32) && (ne <= 64) &&
                              (tile_smem <= def_tile_dyn) && (tile_smem <= def_gf_dyn) && (vl_smem <= max_vl_dyn);
  // Fast zero-transpose fused FP32 engine for `d_a in {64, 96, 128, 256}` & small `ne`:
  // For `ne > 32` with `hd <= 32` (e.g. 42e benzene), tiled coalesced cuBLAS `S @ v_hm` beats
  // SIMT `ne x ne` loops + `atomicAdd` contention by >2x on H200.
  if constexpr (std::is_same_v<T, float> && TokenMajor) {
    const std::size_t smem_sv = (H * nn + 2 * H * ne) * sizeof(float);
    const std::size_t smem_vb = 5 * H * ne * sizeof(float);
    const bool da_ok = (d_a == 64 || d_a == 96 || d_a == 128 || d_a == 256);
    const bool use_zt_ne = (ne <= 32) || (ne <= 48 && !tiled_eligible);
    if (da_ok && use_zt_ne && v_a_and_sv_scratch != out_buf && smem_sv <= def_smem && smem_vb <= def_smem) {
      float* v_val = ctx.arena().alloc<float>(bn * d_a);
      float* v_lap = ctx.arena().alloc<float>(bn * d_a);
      float* o_val = ctx.arena().alloc<float>(bn * d_a);
      float* o_lap_acc = ctx.arena().alloc<float>(bn * d_a);
      float* do_q_diag = ctx.arena().alloc<float>(bn * 3 * d_a);
      const dim3 sv_grid(static_cast<unsigned int>(B_c), static_cast<unsigned int>(D));
      auto launch_zero_trans = [&](auto da_tag) {
        constexpr int kDa = decltype(da_tag)::value;
        detail_dense_v::dense_v_tm_val_lap_add_spec_kernel<kDa>
            <<<static_cast<unsigned int>(bn), kDa, 0, ctx.stream()>>>(B_c, ne, v_a_and_sv_scratch, v_5p, v_val, v_lap,
                                                                      saved_v_val);
        FERMINET_CUDA_LAUNCH_CHECK();
        detail_dense_v::dense_v_tm_val_base_spec_kernel<kDa>
            <<<static_cast<unsigned int>(bn), kDa, smem_vb, ctx.stream()>>>(
                B_c, ne, H, hd, s_buf, dqk_c_s_buf, ls_buf, v_val, v_lap, o_val, o_lap_acc, do_q_diag, saved_attn_out);
        FERMINET_CUDA_LAUNCH_CHECK();
        auto run_sv = [&](auto max_ne_tag) {
          constexpr int kMaxNe = decltype(max_ne_tag)::value;
          detail_dense_v::dense_v_tm_fused_sv_grad_spec_kernel<kDa, kMaxNe, AccumOut>
              <<<sv_grid, kDa, smem_sv, ctx.stream()>>>(B_c, ne, H, hd, s_buf, dqk_c_s_buf, s_qdk_buf,
                                                        v_a_and_sv_scratch, v_5p, v_val, o_val, do_q_diag, o_lap_acc,
                                                        out_buf);
          FERMINET_CUDA_LAUNCH_CHECK();
        };
        if (ne <= 16)
          run_sv(std::integral_constant<int, 16>{});
        else if (ne <= 24)
          run_sv(std::integral_constant<int, 24>{});
        else if (ne <= 32)
          run_sv(std::integral_constant<int, 32>{});
        else
          run_sv(std::integral_constant<int, 48>{});
        detail_dense_v::dense_v_tm_val_lap_finish_spec_kernel<kDa, AccumOut>
            <<<static_cast<unsigned int>(bn), kDa, 0, ctx.stream()>>>(B_c, ne, o_val, o_lap_acc, out_buf,
                                                                      saved_attended);
        FERMINET_CUDA_LAUNCH_CHECK();
      };
      if (d_a == 64)
        launch_zero_trans(std::integral_constant<int, 64>{});
      else if (d_a == 96)
        launch_zero_trans(std::integral_constant<int, 96>{});
      else if (d_a == 128)
        launch_zero_trans(std::integral_constant<int, 128>{});
      else
        launch_zero_trans(std::integral_constant<int, 256>{});
      return;
    }
  }

  T* v_hm = ctx.arena().alloc<T>(bh_tot * ne * n_pl * hd);
  constexpr std::size_t kMaxGridY = 32768;
  const bool use_tiled_fast = tiled_eligible && (reinterpret_cast<std::uintptr_t>(v_hm) % 16u == 0u);

  if (use_tiled_fast) {
    T* v_val_hm = ctx.arena().alloc<T>(bh_tot * ne * hd);
    T* v_gdiag_hm = ctx.arena().alloc<T>(bh_tot * ne * 3 * hd);
    T* o_val_hm = ctx.arena().alloc<T>(bh_tot * ne * hd);
    T* do_q_diag = ctx.arena().alloc<T>(bh_tot * ne * 3 * hd);

    const unsigned int p_tiles = static_cast<unsigned int>((n_pl + 15) / 16);
    for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
      const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
      const dim3 grid(p_tiles, static_cast<unsigned int>(tok_sub));
      detail_dense_v::dense_v_sparse_add_to_hm_tiled_kernel<T><<<grid, 256, tile_smem, ctx.stream()>>>(
          tok0, tok_sub, ne, H, hd, v_a_and_sv_scratch, v_5p, v_hm, v_val_hm, v_gdiag_hm, saved_v_val);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    T* sv_hm = v_a_and_sv_scratch;  // Safe reuse: `v_hm` now holds complete `V(g + a)`!
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, n_pl * hd, ne, T(1),
                                  s_buf, ne, static_cast<long long>(nn), v_hm, n_pl * hd,
                                  static_cast<long long>(ne * n_pl * hd), T(0), sv_hm, n_pl * hd,
                                  static_cast<long long>(ne * n_pl * hd), bh_tot);

    constexpr int kVlCid = AccumOut ? 149 : 148;
    (void)detail_attn::configure_attn_kernel_smem<kVlCid, T>(
        ctx, detail_dense_v::dense_v_val_lap_coop_kernel<T, AccumOut>, vl_smem);
    detail_dense_v::dense_v_val_lap_coop_kernel<T, AccumOut>
        <<<static_cast<unsigned int>(bh_tot), 128, vl_smem, ctx.stream()>>>(
            bh_tot, ne, H, hd, v_hm, sv_hm, v_val_hm, v_gdiag_hm, dqk_c_s_buf, s_qdk_buf, ls_buf, o_val_hm, do_q_diag,
            out_buf, saved_attn_out, saved_attended);
    FERMINET_CUDA_LAUNCH_CHECK();

    const unsigned int ec_tiles = static_cast<unsigned int>((D + 15) / 16);
    for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
      const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
      const dim3 grid(ec_tiles, static_cast<unsigned int>(tok_sub));
      detail_dense_v::dense_v_grad_finalize_tiled_kernel<T, AccumOut><<<grid, 256, tile_smem, ctx.stream()>>>(
          tok0, tok_sub, ne, H, hd, sv_hm, v_val_hm, o_val_hm, s_qdk_buf, do_q_diag, out_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  const unsigned int da_threads = (d_a <= 32) ? 32u : ((d_a <= 64) ? 64u : ((d_a <= 96) ? 96u : 128u));
  auto run_add_to_hm = [&](auto hd_tag) {
    constexpr std::size_t kHd = decltype(hd_tag)::value;
    for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
      const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
      const dim3 grid(static_cast<unsigned int>(n_pl), static_cast<unsigned int>(tok_sub));
      detail_dense_v::dense_v_sparse_add_to_hm_kernel<T, TokenMajor, kHd><<<grid, da_threads, 0, ctx.stream()>>>(
          tok0, tok_sub, ne, H, hd, v_a_and_sv_scratch, v_5p, v_hm, saved_v_val);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };
  if (hd == 32)
    run_add_to_hm(std::integral_constant<std::size_t, 32>{});
  else if (hd == 48)
    run_add_to_hm(std::integral_constant<std::size_t, 48>{});
  else if (hd == 64)
    run_add_to_hm(std::integral_constant<std::size_t, 64>{});
  else
    run_add_to_hm(std::integral_constant<std::size_t, 0>{});

  T* sv_hm = v_a_and_sv_scratch;  // Safe reuse: `v_hm` now holds complete `V(g + a)`!
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, n_pl * hd, ne, T(1),
                                s_buf, ne, static_cast<long long>(nn), v_hm, n_pl * hd,
                                static_cast<long long>(ne * n_pl * hd), T(0), sv_hm, n_pl * hd,
                                static_cast<long long>(ne * n_pl * hd), bh_tot);

  T* do_q_diag = ctx.arena().alloc<T>(bh_tot * ne * 3 * hd);
  const std::size_t fallback_vl_smem = 7 * ne * sizeof(T);
  const bool use_vl_smem = (fallback_vl_smem <= def_smem);
  auto run_val_lap = [&](auto hd_tag) {
    constexpr std::size_t kHd = decltype(hd_tag)::value;
    const unsigned int vl_threads = (kHd == 32) ? 32u : 64u;
    const std::size_t smem_use = (kHd > 0) ? fallback_vl_smem : 0;
    for (std::size_t bh0 = 0; bh0 < bh_tot; bh0 += kMaxGridY) {
      const std::size_t bh_sub = std::min<std::size_t>(kMaxGridY, bh_tot - bh0);
      const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(bh_sub));
      detail_dense_v::dense_v_val_lap_kernel<T, TokenMajor, AccumOut, kHd>
          <<<grid, vl_threads, smem_use, ctx.stream()>>>(bh0, bh_sub, ne, H, hd, v_hm, sv_hm, dqk_c_s_buf, s_qdk_buf,
                                                         ls_buf, do_q_diag, out_buf, bn, nullptr, saved_attn_out,
                                                         saved_attended);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };
  if (use_vl_smem && hd == 32)
    run_val_lap(std::integral_constant<std::size_t, 32>{});
  else if (use_vl_smem && hd == 48)
    run_val_lap(std::integral_constant<std::size_t, 48>{});
  else if (use_vl_smem && hd == 64)
    run_val_lap(std::integral_constant<std::size_t, 64>{});
  else
    run_val_lap(std::integral_constant<std::size_t, 0>{});

  auto run_grad_fin = [&](auto hd_tag) {
    constexpr std::size_t kHd = decltype(hd_tag)::value;
    for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
      const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
      const dim3 grid(static_cast<unsigned int>(D), static_cast<unsigned int>(tok_sub));
      detail_dense_v::dense_v_grad_finalize_kernel<T, TokenMajor, AccumOut, kHd>
          <<<grid, da_threads, 0, ctx.stream()>>>(tok0, tok_sub, ne, H, hd, v_hm, sv_hm, s_qdk_buf, do_q_diag, out_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };
  if (hd == 32)
    run_grad_fin(std::integral_constant<std::size_t, 32>{});
  else if (hd == 48)
    run_grad_fin(std::integral_constant<std::size_t, 48>{});
  else if (hd == 64)
    run_grad_fin(std::integral_constant<std::size_t, 64>{});
  else
    run_grad_fin(std::integral_constant<std::size_t, 0>{});
}

/// Fused exact TC-256 (`3x-FP16` FP32 / `Ozaki-II` FP64) `W_aa + tanh_res + RMSNorm (+ W_qa / W_olr)`
/// directly from `a_tm` (optionally fusing `dense_v` grad finalize OR `a_tm += add_tm_opt`!).
template <typename T>
inline bool launch_fused_tm_waa_tanh_rmsnorm_tc_c256(
    CudaContext& ctx,
    std::size_t B_c,
    std::size_t ne,
    std::size_t H,
    std::size_t hd,
    const T* v_hm_dv_opt,  // non-null to fuse `dense_v` grad finalize + encode!
    const T* sv_hm_dv_opt,
    const T* s_qdk_dv_opt,
    const T* do_q_diag_dv_opt,
    const T* a_val_lap_pre_opt,  // non-null if `dense_v_val_lap_kernel` already wrote `a_val_lap`
    const T* add_tm_opt,         // non-null to fuse `a_tm += add_tm_opt` + encode (e.g. `O @ o_w`)
    const T* w_aa,
    ConstDeviceJetView<T> hg_5p,
    const T* bias_opt,
    const T* norm_scale_opt,
    T* a_tm,
    T* a_spin_ec_out,
    const T* w_qa_next_opt,
    T* q_tm_next_out,
    const T* w_olr0_opt,
    const T* w_olr1_opt,
    const T* b_olr0_opt,
    const T* b_olr1_opt,
    std::size_t n_olr,
    T* p_raw_tm_out,
    std::size_t ns0,
    std::size_t ns1,
    T* saved_attended,
    T* saved_tanh,
    T* saved_pre,
    T* saved_post,
    const __half* pre_A_hi_opt = nullptr,
    const __half* pre_A_lo_opt = nullptr,
    const float* pre_scA_opt = nullptr,
    const T* w_vwa_next_opt = nullptr,
    T* v_a_tm_next_out = nullptr,
    const __half* pre_Wo_hi_opt = nullptr,
    const __half* pre_Wo_lo_opt = nullptr,
    const float* pre_scWo_opt = nullptr) {
  if (!can_use_exact_tc_c256<T>(ctx) || H * hd != 256)
    return false;
  DeviceArenaScope sc(ctx.arena());
  const std::size_t D = 3 * ne;
  const std::size_t bn = B_c * ne;
  const std::size_t M_grad = bn * D;
  const bool use_norm = (norm_scale_opt != nullptr);
  const bool fuse_olr = std::is_same_v<T, float> && (p_raw_tm_out != nullptr) && (w_olr0_opt != nullptr) &&
                        (n_olr == 64 || (n_olr >= 128 && n_olr % 128 == 0));
  const bool fuse_wqa =
      std::is_same_v<T, float> && (!fuse_olr) && (w_qa_next_opt != nullptr) && (q_tm_next_out != nullptr);
  const bool fuse_vwa = std::is_same_v<T, float> && (!fuse_olr) && (!fuse_wqa) && (w_vwa_next_opt != nullptr) &&
                        (v_a_tm_next_out != nullptr);
  const bool write_spin = (!fuse_olr) && (!fuse_wqa) && (!fuse_vwa) && (a_spin_ec_out != nullptr);
  const std::size_t ns_eff0 = (ns0 + ns1 == ne) ? ns0 : ne;
  const std::size_t ns_eff1 = ne - ns_eff0;

  // 1. Prep `a_val_lap` (`2 * bn` rows) and tiny GEMM by `W_aa`
  const T* a_val_lap = a_val_lap_pre_opt;
  if (a_val_lap == nullptr) {
    T* avl = ctx.arena().alloc<T>(2 * bn * 256);
    detail_dense_v::add_tm_val_lap_c256_kernel<T>
        <<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(B_c, ne, add_tm_opt, a_tm, avl, saved_attended);
    FERMINET_CUDA_LAUNCH_CHECK();
    a_val_lap = avl;
  }
  T* ha_val_lap = ctx.arena().alloc<T>(2 * bn * 256);
  if (!linear_tc_c256<T>(ctx, 2 * bn, 256, a_val_lap, w_aa, 256, ha_val_lap)) {
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * bn, 256, 256, T(1), a_val_lap, 256,
                  w_aa, 256, T(0), ha_val_lap, 256);
  }

  // 2. Per-token `val` `tanh + RMSNorm` + zero `gn2/ly/sum_quad`
  T* tok_dt = ctx.arena().alloc<T>(bn * 256);
  T* tok_d2t = ctx.arena().alloc<T>(bn * 256);
  T* tok_yu = ctx.arena().alloc<T>(bn * 256);
  T* tok_s_val = ctx.arena().alloc<T>(bn);
  T* tok_gn2 = ctx.arena().alloc<T>(bn * 256);
  T* tok_ly = ctx.arena().alloc<T>(bn * 256);
  T* tok_sum_quad = ctx.arena().alloc<T>(bn);
  T* y_val_lap = (fuse_olr || fuse_wqa || fuse_vwa) ? ctx.arena().alloc<T>(2 * bn * 256) : nullptr;

  auto launch_val_norm = [&](auto tag_norm, auto tag_spin) {
    detail_tc::waa_val_tanh_rmsnorm_c256_kernel<T, decltype(tag_norm)::value, decltype(tag_spin)::value>
        <<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(
            B_c, ne, a_val_lap, ha_val_lap, hg_5p, bias_opt, norm_scale_opt, tok_dt, tok_d2t, tok_yu, tok_s_val,
            tok_gn2, tok_ly, tok_sum_quad, a_tm, a_spin_ec_out, y_val_lap, ns0, saved_tanh, saved_pre, saved_post);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  if (use_norm) {
    if (write_spin)
      launch_val_norm(std::true_type{}, std::true_type{});
    else
      launch_val_norm(std::true_type{}, std::false_type{});
  } else {
    if (write_spin)
      launch_val_norm(std::false_type{}, std::true_type{});
    else
      launch_val_norm(std::false_type{}, std::false_type{});
  }

  // 3. Finalize + encode spin-grouped flat rows -> 3-stage `cp.async` Mega-Kernel!
  constexpr std::size_t kMaxGridY = 32768;
  auto encode_grad_rows = [&](void* enc_hi, void* enc_lo, void* enc_sc) {
    for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
      const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
      const dim3 grid(static_cast<unsigned int>(D), static_cast<unsigned int>(tok_sub));
      if (v_hm_dv_opt != nullptr) {
        detail_dense_v::dense_v_grad_finalize_and_encode_c256_kernel<T>
            <<<grid, 128, 0, ctx.stream()>>>(tok0, tok_sub, B_c, ne, ns_eff0, H, hd, v_hm_dv_opt, sv_hm_dv_opt,
                                             s_qdk_dv_opt, do_q_diag_dv_opt, a_tm, enc_hi, enc_lo, enc_sc);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_dense_v::add_tm_grad_and_encode_c256_kernel<T>
            <<<grid, 128, 0, ctx.stream()>>>(tok0, tok_sub, B_c, ne, ns_eff0, add_tm_opt, a_tm, enc_hi, enc_lo, enc_sc);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  };

  if constexpr (std::is_same_v<T, float>) {
    const __half* A_hi = pre_A_hi_opt;
    const __half* A_lo = pre_A_lo_opt;
    const float* scA = pre_scA_opt;
    __half* A_hi_own = nullptr;
    __half* A_lo_own = nullptr;
    float* scA_own = nullptr;
    if (A_hi == nullptr) {
      A_hi_own = ctx.arena().alloc<__half>(M_grad * 256);
      A_lo_own = ctx.arena().alloc<__half>(M_grad * 256);
      scA_own = ctx.arena().alloc<float>(M_grad);
      A_hi = A_hi_own;
      A_lo = A_lo_own;
      scA = scA_own;
    }
    __half* B_hi = ctx.arena().alloc<__half>(256 * 256);
    __half* B_lo = ctx.arena().alloc<__half>(256 * 256);
    float* scB = ctx.arena().alloc<float>(256);
    detail_tc::split_weights_3xfp16_kernel<<<256 / 4, 128, 0, ctx.stream()>>>(256, 256, 256, w_aa, 256, B_hi, B_lo,
                                                                              scB);
    FERMINET_CUDA_LAUNCH_CHECK();

    __half *W0_hi = nullptr, *W0_lo = nullptr, *W1_hi = nullptr, *W1_lo = nullptr;
    float *scW0 = nullptr, *scW1 = nullptr;
    int ep_cols = 0;
    float* ep_out = nullptr;
    if (fuse_olr) {
      ep_cols = static_cast<int>(n_olr);
      ep_out = p_raw_tm_out;
      W0_hi = ctx.arena().alloc<__half>(n_olr * 256);
      W0_lo = ctx.arena().alloc<__half>(n_olr * 256);
      scW0 = ctx.arena().alloc<float>(n_olr);
      detail_tc::split_weights_3xfp16_kernel<<<static_cast<unsigned int>((n_olr + 3) / 4), 128, 0, ctx.stream()>>>(
          256, 256, ep_cols, w_olr0_opt, ep_cols, W0_hi, W0_lo, scW0);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (ns_eff1 > 0 && w_olr1_opt != nullptr) {
        W1_hi = ctx.arena().alloc<__half>(n_olr * 256);
        W1_lo = ctx.arena().alloc<__half>(n_olr * 256);
        scW1 = ctx.arena().alloc<float>(n_olr);
        detail_tc::split_weights_3xfp16_kernel<<<static_cast<unsigned int>((n_olr + 3) / 4), 128, 0, ctx.stream()>>>(
            256, 256, ep_cols, w_olr1_opt, ep_cols, W1_hi, W1_lo, scW1);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (fuse_wqa) {
      ep_cols = 32;
      ep_out = q_tm_next_out;
      W0_hi = ctx.arena().alloc<__half>(32 * 256);
      W0_lo = ctx.arena().alloc<__half>(32 * 256);
      scW0 = ctx.arena().alloc<float>(32);
      detail_tc::split_weights_3xfp16_kernel<<<32 / 4, 128, 0, ctx.stream()>>>(256, 256, 32, w_qa_next_opt, 32, W0_hi,
                                                                               W0_lo, scW0);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (fuse_vwa) {
      ep_cols = 256;
      ep_out = v_a_tm_next_out;
      W0_hi = ctx.arena().alloc<__half>(256 * 256);
      W0_lo = ctx.arena().alloc<__half>(256 * 256);
      scW0 = ctx.arena().alloc<float>(256);
      detail_tc::split_weights_3xfp16_kernel<<<256 / 4, 128, 0, ctx.stream()>>>(256, 256, 256, w_vwa_next_opt, 256,
                                                                                W0_hi, W0_lo, scW0);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (A_hi_own != nullptr)
      encode_grad_rows(A_hi_own, A_lo_own, scA_own);

    const std::size_t tiles0 = (B_c * ns_eff0 * D + 63) / 64;
    const std::size_t tiles1 = (B_c * ns_eff1 * D + 63) / 64;
    const unsigned int n_blks = static_cast<unsigned int>(tiles0 + tiles1);
    const bool fuse_wo_in_waa = (pre_Wo_hi_opt != nullptr);
    auto launch_v2 = [&](auto tag_norm, auto tag_mode, auto tag_wo) -> bool {
      constexpr bool kHasWo = decltype(tag_wo)::value;
      auto kern = detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<decltype(tag_norm)::value,
                                                                     decltype(tag_mode)::value, kHasWo>;
      const std::size_t smem_req =
          kHasWo ? detail_tc::kFusedWaaWo3xFp16V2SmemBytes : detail_tc::kFusedWaa3xFp16V2SmemBytes;
      if (!configure_kernel_smem(ctx, kern, smem_req))
        return false;
      kern<<<n_blks, 512, smem_req, ctx.stream()>>>(
          B_c, ne, ns_eff0, tiles0, A_hi, A_lo, scA, B_hi, B_lo, scB, hg_5p, norm_scale_opt, tok_dt, tok_yu, tok_s_val,
          tok_gn2, tok_ly, tok_sum_quad, a_tm, a_spin_ec_out, W0_hi, W0_lo, scW0, W1_hi, W1_lo, scW1, ep_cols, ep_out,
          pre_Wo_hi_opt, pre_Wo_lo_opt, pre_scWo_opt, (!kHasWo) && (pre_A_hi_opt != nullptr));
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    };
    auto dispatch_v2 = [&](auto tag_mode) -> bool {
      if (fuse_wo_in_waa) {
        return use_norm ? launch_v2(std::true_type{}, tag_mode, std::true_type{})
                        : launch_v2(std::false_type{}, tag_mode, std::true_type{});
      }
      return use_norm ? launch_v2(std::true_type{}, tag_mode, std::false_type{})
                      : launch_v2(std::false_type{}, tag_mode, std::false_type{});
    };
    if (fuse_olr) {
      if (!dispatch_v2(std::integral_constant<int, 3>{}))
        return false;
    } else if (fuse_wqa) {
      if (!dispatch_v2(std::integral_constant<int, 1>{}))
        return false;
    } else if (fuse_vwa) {
      if (!dispatch_v2(std::integral_constant<int, 4>{}))
        return false;
    } else if (write_spin) {
      if (!dispatch_v2(std::integral_constant<int, 2>{}))
        return false;
    } else {
      if (!dispatch_v2(std::integral_constant<int, 0>{}))
        return false;
    }
  } else {
    int8_t* A_mod = ctx.arena().alloc<int8_t>(static_cast<std::size_t>(detail_tc::kOzNumMod) * M_grad * 256);
    int* expA = ctx.arena().alloc<int>(M_grad);
    int8_t* B_mod = ctx.arena().alloc<int8_t>(static_cast<std::size_t>(detail_tc::kOzNumMod) * 256 * 256);
    int* expB = ctx.arena().alloc<int>(256);
    detail_tc::preencode_b_t_ozaki_kernel<<<256 / 4, 128, 0, ctx.stream()>>>(256, 256, 256, w_aa, 256, B_mod, expB);
    FERMINET_CUDA_LAUNCH_CHECK();
    encode_grad_rows(A_mod, nullptr, expA);

    const std::size_t tiles0 = (B_c * ns_eff0 * D + 31) / 32;
    const std::size_t tiles1 = (B_c * ns_eff1 * D + 31) / 32;
    const unsigned int n_blks = static_cast<unsigned int>(tiles0 + tiles1);
    auto launch_oz = [&](auto tag_norm, auto tag_spin) {
      detail_tc::fused_waa_tanh_rmsnorm_ozaki_c256_kernel<decltype(tag_norm)::value, decltype(tag_spin)::value>
          <<<n_blks, 512, 0, ctx.stream()>>>(B_c, ne, ns_eff0, tiles0, A_mod, expA, B_mod, expB, hg_5p, norm_scale_opt,
                                             tok_dt, tok_yu, tok_s_val, tok_gn2, tok_ly, tok_sum_quad, a_tm,
                                             a_spin_ec_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    };
    if (write_spin) {
      if (use_norm)
        launch_oz(std::true_type{}, std::true_type{});
      else
        launch_oz(std::false_type{}, std::true_type{});
    } else {
      if (use_norm)
        launch_oz(std::true_type{}, std::false_type{});
      else
        launch_oz(std::false_type{}, std::false_type{});
    }
  }

  // 4. Finalize `pl = D + 1` Laplacian plane
  auto launch_lap = [&](auto tag_norm, auto tag_spin) {
    detail_tc::finalize_lap_c256_kernel<T, decltype(tag_norm)::value, decltype(tag_spin)::value>
        <<<static_cast<unsigned int>(bn), 128, 0, ctx.stream()>>>(B_c, ne, a_val_lap, ha_val_lap, hg_5p, norm_scale_opt,
                                                                  tok_dt, tok_d2t, tok_yu, tok_s_val, tok_gn2, tok_ly,
                                                                  tok_sum_quad, a_tm, a_spin_ec_out, y_val_lap, ns0);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  if (use_norm) {
    if (write_spin)
      launch_lap(std::true_type{}, std::true_type{});
    else
      launch_lap(std::true_type{}, std::false_type{});
  } else {
    if (write_spin)
      launch_lap(std::false_type{}, std::true_type{});
    else
      launch_lap(std::false_type{}, std::false_type{});
  }

  // 5. If `fuse_olr` or `fuse_wqa`, project tiny `pl = 0` & `pl = D + 1` (`2 * bn` rows)!
  if constexpr (std::is_same_v<T, float>) {
    if (fuse_olr) {
      float* y_ch = ctx.arena().alloc<float>(B_c * 2 * ne * 256);
      float* p_ch_vl = ctx.arena().alloc<float>(B_c * 2 * ne * n_olr);
      const std::size_t n_pl = D + 2;
      auto proj_vl = [&](std::size_t s0_c, std::size_t ns_c, const float* w_c, const float* b_c) {
        if (ns_c == 0)
          return;
        detail_tc::pack_y_val_lap_spin_kernel<<<static_cast<unsigned int>(B_c * 2 * ns_c), 128, 0, ctx.stream()>>>(
            B_c, ne, ns_c, s0_c, y_val_lap, y_ch);
        FERMINET_CUDA_LAUNCH_CHECK();
        project_jet_planes(ctx, B_c, 2 * ns_c, y_ch, w_c, p_ch_vl, 256, n_olr);
        detail_tc::scatter_p_val_lap_spin_kernel<<<static_cast<unsigned int>(B_c * 2 * ns_c), 128, 0, ctx.stream()>>>(
            B_c, D, ns_c, n_olr, p_ch_vl, b_c, p_raw_tm_out + s0_c * B_c * n_pl * n_olr);
        FERMINET_CUDA_LAUNCH_CHECK();
      };
      proj_vl(0, ns_eff0, w_olr0_opt, b_olr0_opt);
      if (ns_eff1 > 0 && w_olr1_opt != nullptr)
        proj_vl(ns_eff0, ns_eff1, w_olr1_opt, b_olr1_opt);
    } else if (fuse_wqa) {
      const std::size_t n_pl = D + 2;
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm, n_pl * 256 * sizeof(float), y_val_lap, 256 * sizeof(float),
                                            256 * sizeof(float), bn, cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm + (D + 1) * 256, n_pl * 256 * sizeof(float), y_val_lap + bn * 256,
                                            256 * sizeof(float), 256 * sizeof(float), bn, cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      float* q_vl = ctx.arena().alloc<float>(2 * bn * 32);
      project_jet_planes(ctx, B_c, 2 * ne, y_val_lap, w_qa_next_opt, q_vl, 256, 32);
      detail_tc::
          scatter_q_val_lap_kernel<<<static_cast<unsigned int>((2 * bn * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              bn, D, q_vl, q_tm_next_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (fuse_vwa) {
      const std::size_t n_pl = D + 2;
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm, n_pl * 256 * sizeof(float), y_val_lap, 256 * sizeof(float),
                                            256 * sizeof(float), bn, cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(a_tm + (D + 1) * 256, n_pl * 256 * sizeof(float), y_val_lap + bn * 256,
                                            256 * sizeof(float), 256 * sizeof(float), bn, cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      float* v_vl = ctx.arena().alloc<float>(2 * bn * 256);
      project_jet_planes(ctx, B_c, 2 * ne, y_val_lap, w_vwa_next_opt, v_vl);
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(v_a_tm_next_out, n_pl * 256 * sizeof(float), v_vl, 256 * sizeof(float),
                                            256 * sizeof(float), bn, cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(v_a_tm_next_out + (D + 1) * 256, n_pl * 256 * sizeof(float),
                                            v_vl + bn * 256, 256 * sizeof(float), 256 * sizeof(float), bn,
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  }
  return true;
}

/// Complete fused Dense-V + (optional `W_o`) + TC-256 `W_aa + tanh_res + RMSNorm (+ W_qa / W_olr / W_va)`
/// for `d_a == 256`. Uses the zero-transpose fused FP32 `S @ V` + encode engine for `ne <= 32`!
template <typename T>
inline bool launch_fused_dense_v_waa_tanh_rmsnorm_tc_c256(CudaContext& ctx,
                                                          std::size_t B_c,
                                                          std::size_t ne,
                                                          std::size_t H,
                                                          std::size_t qk_dim,
                                                          std::size_t hd,
                                                          ConstDeviceJetView<T> q_5p,
                                                          ConstDeviceJetView<T> k_5p,
                                                          ConstDeviceJetView<T> v_5p,
                                                          const T* b_hm_all,
                                                          std::size_t h_tot,
                                                          std::size_t bias_col0,
                                                          T* v_a_and_sv_scratch,
                                                          const T* w_o_opt,
                                                          const T* w_aa,
                                                          ConstDeviceJetView<T> hg_5p,
                                                          const T* bias_opt,
                                                          const T* norm_scale_opt,
                                                          T* a_tm,
                                                          T* a_spin_ec_out,
                                                          const T* w_qa_next_opt,
                                                          T* q_tm_next_out,
                                                          const T* w_vwa_next_opt,
                                                          T* v_a_tm_next_out,
                                                          const T* w_olr0_opt,
                                                          const T* w_olr1_opt,
                                                          const T* b_olr0_opt,
                                                          const T* b_olr1_opt,
                                                          std::size_t n_olr,
                                                          T* p_raw_tm_out,
                                                          std::size_t ns0,
                                                          std::size_t ns1,
                                                          T* saved_probs,
                                                          T* saved_v_val,
                                                          T* saved_attn_out,
                                                          T* saved_attended,
                                                          T* saved_tanh,
                                                          T* saved_pre,
                                                          T* saved_post,
                                                          const ProjectedV<T>& factors) {
  if (!can_use_exact_tc_c256<T>(ctx) || H * hd != 256)
    return false;
  const std::size_t D = 3 * ne;
  const std::size_t n_pl = D + 2;
  const std::size_t bh_tot = B_c * H;
  const std::size_t bn = B_c * ne;
  const std::size_t nn = ne * ne;

  // Fast zero-transpose fused FP32 engine (`ne <= 32`, `H * ne * ne <= 8192`):
  // ZERO `V_hm`, ZERO `S_V_hm`, ZERO cuBLAS `S @ V_hm`, fused `W_o` + residual + `OutMode=4`!
  if constexpr (std::is_same_v<T, float>) {
    if (ne <= 32 && H * nn <= 8192) {
      DeviceArenaScope sc(ctx.arena());
      float* s_buf = ctx.arena().alloc<float>(bh_tot * nn);
      float* dqk_c_s_buf = ctx.arena().alloc<float>(bh_tot * 3 * nn);
      float* s_qdk_buf = ctx.arena().alloc<float>(bh_tot * 3 * nn);
      float* ls_buf = ctx.arena().alloc<float>(bh_tot * nn);
      detail_dense_v::launch_dense_v_scores<float>(ctx, B_c, ne, H, qk_dim, q_5p, k_5p, b_hm_all, h_tot, bias_col0,
                                                   s_buf, dqk_c_s_buf, s_qdk_buf, ls_buf, saved_probs);

      float* v_val = ctx.arena().alloc<float>(bn * 256);
      float* v_lap = ctx.arena().alloc<float>(bn * 256);
      detail_dense_v::dense_v_tm_val_lap_add_c256_kernel<<<static_cast<unsigned int>(bn), 256, 0, ctx.stream()>>>(
          B_c, ne, factors.value ? factors.value : v_a_and_sv_scratch, v_5p, v_val, v_lap, saved_v_val, factors.lap);
      FERMINET_CUDA_LAUNCH_CHECK();

      float* o_vl = ctx.arena().alloc<float>(2 * bn * 256);
      float* o_val = o_vl;
      float* o_lap_acc = o_vl + bn * 256;
      float* do_q_diag = ctx.arena().alloc<float>(bn * 3 * 256);
      detail_dense_v::dense_v_tm_val_base_c256_kernel<<<static_cast<unsigned int>(bn), 256, 0, ctx.stream()>>>(
          B_c, ne, H, hd, s_buf, dqk_c_s_buf, ls_buf, v_val, v_lap, o_val, o_lap_acc, do_q_diag, saved_attn_out);
      FERMINET_CUDA_LAUNCH_CHECK();

      const std::size_t ns_eff0 = (ns0 + ns1 == ne) ? ns0 : ne;
      const std::size_t ns_eff1 = ne - ns_eff0;
      const std::size_t M_grad = bn * D;
      __half* enc1_hi = ctx.arena().alloc<__half>(M_grad * 256);
      __half* enc1_lo = ctx.arena().alloc<__half>(M_grad * 256);
      float* enc1_sc = ctx.arena().alloc<float>(M_grad);

      const std::size_t sv_smem = (H * nn + 2 * H * ne + 32) * sizeof(float);
      const dim3 sv_grid(static_cast<unsigned int>(B_c), static_cast<unsigned int>(D));
      auto launch_sv_f2 = [&](auto tag_max_ne, auto tag_out_proj) -> bool {
        auto kern = detail_dense_v::dense_v_fused_sv_grad_encode_c256_f2_kernel<decltype(tag_max_ne)::value,
                                                                                decltype(tag_out_proj)::value>;
        if (!configure_kernel_smem(ctx, kern, sv_smem))
          return false;
        kern<<<sv_grid, 128, sv_smem, ctx.stream()>>>(B_c, ne, ns_eff0, H, hd, s_buf, dqk_c_s_buf, s_qdk_buf,
                                                      v_a_and_sv_scratch, v_5p, v_val, o_val, do_q_diag, o_lap_acc,
                                                      a_tm, enc1_hi, enc1_lo, enc1_sc, ProjectedV<float>{});
        FERMINET_CUDA_LAUNCH_CHECK();
        return true;
      };
      auto launch_sv_s1 = [&](auto tag_max_ne, auto tag_out_proj) -> bool {
        auto kern = detail_dense_v::dense_v_fused_sv_grad_encode_c256_kernel<decltype(tag_max_ne)::value,
                                                                             decltype(tag_out_proj)::value>;
        if (!configure_kernel_smem(ctx, kern, sv_smem))
          return false;
        kern<<<sv_grid, 256, sv_smem, ctx.stream()>>>(B_c, ne, ns_eff0, H, hd, s_buf, dqk_c_s_buf, s_qdk_buf,
                                                      v_a_and_sv_scratch, v_5p, v_val, o_val, do_q_diag, o_lap_acc,
                                                      a_tm, enc1_hi, enc1_lo, enc1_sc);
        FERMINET_CUDA_LAUNCH_CHECK();
        return true;
      };
      const bool has_wo = (w_o_opt != nullptr);
      bool sv_ok = false;
      if (factors.value) {
        auto kern = detail_dense_v::dense_v_fused_sv_grad_encode_c256_f2_kernel<24, true, true>;
        if (configure_kernel_smem(ctx, kern, sv_smem)) {
          kern<<<sv_grid, 128, sv_smem, ctx.stream()>>>(B_c, ne, ns_eff0, H, hd, s_buf, dqk_c_s_buf, s_qdk_buf, nullptr,
                                                        v_5p, v_val, o_val, do_q_diag, o_lap_acc, a_tm, enc1_hi,
                                                        enc1_lo, enc1_sc, factors);
          FERMINET_CUDA_LAUNCH_CHECK();
          sv_ok = true;
        }
      } else if (ne <= 16 && (hd & 1) == 0) {
        sv_ok = has_wo ? launch_sv_f2(std::integral_constant<int, 16>{}, std::true_type{})
                       : launch_sv_f2(std::integral_constant<int, 16>{}, std::false_type{});
      } else if (ne <= 24 && (hd & 1) == 0) {
        sv_ok = has_wo ? launch_sv_f2(std::integral_constant<int, 24>{}, std::true_type{})
                       : launch_sv_f2(std::integral_constant<int, 24>{}, std::false_type{});
      } else if (ne <= 16) {
        sv_ok = has_wo ? launch_sv_s1(std::integral_constant<int, 16>{}, std::true_type{})
                       : launch_sv_s1(std::integral_constant<int, 16>{}, std::false_type{});
      } else if (ne <= 24) {
        sv_ok = has_wo ? launch_sv_s1(std::integral_constant<int, 24>{}, std::true_type{})
                       : launch_sv_s1(std::integral_constant<int, 24>{}, std::false_type{});
      } else {
        sv_ok = has_wo ? launch_sv_s1(std::integral_constant<int, 32>{}, std::true_type{})
                       : launch_sv_s1(std::integral_constant<int, 32>{}, std::false_type{});
      }
      if (!sv_ok)
        return false;

      const __half* waa_A_hi = enc1_hi;
      const __half* waa_A_lo = enc1_lo;
      const float* waa_scA = enc1_sc;
      const __half* waa_Wo_hi = nullptr;
      const __half* waa_Wo_lo = nullptr;
      const float* waa_scWo = nullptr;
      float* a_val_lap = ctx.arena().alloc<float>(2 * bn * 256);
      if (has_wo) {
        float* o_proj_vl = ctx.arena().alloc<float>(2 * bn * 256);
        project_jet_planes(ctx, B_c, 2 * ne, o_vl, w_o_opt, o_proj_vl);
        detail_dense_v::dense_v_tm_val_lap_finish_c256_kernel<<<static_cast<unsigned int>(bn), 256, 0, ctx.stream()>>>(
            B_c, ne, o_proj_vl, a_tm, a_val_lap, saved_attended);
        FERMINET_CUDA_LAUNCH_CHECK();

        __half* Wo_hi = ctx.arena().alloc<__half>(256 * 256);
        __half* Wo_lo = ctx.arena().alloc<__half>(256 * 256);
        float* scWo = ctx.arena().alloc<float>(256);
        detail_tc::split_weights_3xfp16_kernel<<<256 / 4, 128, 0, ctx.stream()>>>(256, 256, 256, w_o_opt, 256, Wo_hi,
                                                                                  Wo_lo, scWo);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (configure_kernel_smem(ctx, detail_tc::fused_waa_tanh_rmsnorm_3xfp16_v2_kernel<true, 4, true>,
                                  detail_tc::kFusedWaaWo3xFp16V2SmemBytes)) {
          waa_Wo_hi = Wo_hi;
          waa_Wo_lo = Wo_lo;
          waa_scWo = scWo;
        } else {
          // Fallback on GPUs with < 99 KB opt-in SMEM: in-place `O @ W_o + a_tm -> enc1`!
          const std::size_t tiles0 = (B_c * ns_eff0 * D + 63) / 64;
          const std::size_t tiles1 = (B_c * ns_eff1 * D + 63) / 64;
          if (!configure_kernel_smem(ctx, detail_tc::gemm_3xfp16_sm80_64x256_add_encode_c256_kernel,
                                     detail_tc::kFusedWaa3xFp16V2SmemBytes)) {
            return false;
          }
          detail_tc::gemm_3xfp16_sm80_64x256_add_encode_c256_kernel<<<
              static_cast<unsigned int>(tiles0 + tiles1), 512, detail_tc::kFusedWaa3xFp16V2SmemBytes, ctx.stream()>>>(
              B_c, ne, ns_eff0, tiles0, enc1_hi, enc1_lo, enc1_sc, Wo_hi, Wo_lo, scWo, a_tm, enc1_hi, enc1_lo, enc1_sc);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      } else {
        detail_dense_v::dense_v_tm_val_lap_finish_c256_kernel<<<static_cast<unsigned int>(bn), 256, 0, ctx.stream()>>>(
            B_c, ne, o_vl, a_tm, a_val_lap, saved_attended);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      return launch_fused_tm_waa_tanh_rmsnorm_tc_c256<float>(
          ctx, B_c, ne, H, hd, nullptr, nullptr, nullptr, nullptr, a_val_lap, nullptr, w_aa, hg_5p, bias_opt,
          norm_scale_opt, a_tm, a_spin_ec_out, w_qa_next_opt, q_tm_next_out, w_olr0_opt, w_olr1_opt, b_olr0_opt,
          b_olr1_opt, n_olr, p_raw_tm_out, ns0, ns1, saved_attended, saved_tanh, saved_pre, saved_post, waa_A_hi,
          waa_A_lo, waa_scA, w_vwa_next_opt, v_a_tm_next_out, waa_Wo_hi, waa_Wo_lo, waa_scWo);
    }
  }

  if (w_o_opt != nullptr)
    return false;  // FP64 or `ne > 32` `has_out_proj` uses general caller path

  DeviceArenaScope sc(ctx.arena());
  T* s_buf = ctx.arena().alloc<T>(bh_tot * nn);
  T* dqk_c_s_buf = ctx.arena().alloc<T>(bh_tot * 3 * nn);
  T* s_qdk_buf = ctx.arena().alloc<T>(bh_tot * 3 * nn);
  T* ls_buf = ctx.arena().alloc<T>(bh_tot * nn);
  detail_dense_v::launch_dense_v_scores<T>(ctx, B_c, ne, H, qk_dim, q_5p, k_5p, b_hm_all, h_tot, bias_col0, s_buf,
                                           dqk_c_s_buf, s_qdk_buf, ls_buf, saved_probs);

  T* v_hm = ctx.arena().alloc<T>(bh_tot * ne * n_pl * hd);
  constexpr std::size_t kMaxGridY = 32768;
  for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
    const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
    const dim3 grid(static_cast<unsigned int>(n_pl), static_cast<unsigned int>(tok_sub));
    detail_dense_v::dense_v_sparse_add_to_hm_kernel<T, true>
        <<<grid, 128, 0, ctx.stream()>>>(tok0, tok_sub, ne, H, hd, v_a_and_sv_scratch, v_5p, v_hm, saved_v_val);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  T* sv_hm = v_a_and_sv_scratch;
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, n_pl * hd, ne, T(1),
                                s_buf, ne, static_cast<long long>(nn), v_hm, n_pl * hd,
                                static_cast<long long>(ne * n_pl * hd), T(0), sv_hm, n_pl * hd,
                                static_cast<long long>(ne * n_pl * hd), bh_tot);

  T* do_q_diag = ctx.arena().alloc<T>(bh_tot * ne * 3 * hd);
  T* a_val_lap = ctx.arena().alloc<T>(2 * bn * 256);
  for (std::size_t bh0 = 0; bh0 < bh_tot; bh0 += kMaxGridY) {
    const std::size_t bh_sub = std::min<std::size_t>(kMaxGridY, bh_tot - bh0);
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(bh_sub));
    detail_dense_v::dense_v_val_lap_kernel<T, true, true>
        <<<grid, 64, 0, ctx.stream()>>>(bh0, bh_sub, ne, H, hd, v_hm, sv_hm, dqk_c_s_buf, s_qdk_buf, ls_buf, do_q_diag,
                                        a_tm, bn, a_val_lap, nullptr, saved_attended);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  return launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
      ctx, B_c, ne, H, hd, v_hm, sv_hm, s_qdk_buf, do_q_diag, a_val_lap, nullptr, w_aa, hg_5p, bias_opt, norm_scale_opt,
      a_tm, a_spin_ec_out, w_qa_next_opt, q_tm_next_out, w_olr0_opt, w_olr1_opt, b_olr0_opt, b_olr1_opt, n_olr,
      p_raw_tm_out, ns0, ns1, saved_attended, saved_tanh, saved_pre, saved_post, nullptr, nullptr, nullptr,
      w_vwa_next_opt, v_a_tm_next_out);
}

}  // namespace ferminet::cuda::nf_attn_fast
