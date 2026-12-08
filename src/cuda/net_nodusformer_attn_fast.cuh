#pragma once

#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace ferminet::cuda::nf_attn_fast {

namespace detail_attn {

constexpr unsigned int kFullMask = 0xffffffffu;
constexpr int kAttnWarpsPerCta = 4;
constexpr int kAttnThreads = kAttnWarpsPerCta * 32;  // 128
constexpr int kCoopJTile = 32;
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
__device__ __forceinline__ T af_neg_inf() {
  return static_cast<T>(-INFINITY);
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
__global__ void symmetrize_bias_8p_head_major_kernel(std::size_t bh_offset,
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

// =============================================================================
// Layer-0 Sparse-QK Attention Jet (`2*ne` per-warp SMEM + Coalesced `b_hm` + Cooperative K/V Tile)
// =============================================================================

template <typename T>
__global__ void sparse_qk_bias_attention_jet_fast_coop_kernel(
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
    std::size_t warp_stride) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 4;     // 0 or 1
  const int sub_lane = lane & 15;   // 0..15

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H) return;
  const std::size_t b = b_offset + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kAttnWarpsPerCta +
                        static_cast<std::size_t>(wid);
  const bool active_i = (i < ne);

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;          // [ne]
  T* inn_arr = s_arr + ne; // [ne]

  // Cooperative K/V tile (`[32][8]` x 2 + `[32][16]` x 2 = `1536` scalars total across 4 warps):
  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;                                  // [32 * kMaxFastQk]
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;            // [32 * kMaxFastQk]
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;            // [32 * kMaxFastV]
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;             // [32 * kMaxFastV]

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + i * ne) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + i * ne) : nullptr;

  T qix_r[kMaxFastQk]{};
  T qil_r[kMaxFastQk]{};
  T qig_r[3][kMaxFastQk]{};
  if (active_i) {
    const T* qix = q_5p.val_ptr(b) + i * d_qk + qh0;
    const T* qil = q_5p.lap_ptr(b) + i * d_qk + qh0;
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      if (static_cast<std::size_t>(m) < qk_dim) {
        qix_r[m] = qix[m];
        qil_r[m] = qil[m];
      }
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const T* qig = q_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) qig_r[c][m] = qig[m];
      }
    }
  }

  // 1. Softmax logits + `lz[j]` initialization via cooperative `k_val` & `k_lap` tiling:
  T max_z = af_neg_inf<T>();
  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(qk_dim);
      const int m = idx % static_cast<int>(qk_dim);
      const std::size_t jg = j0 + static_cast<std::size_t>(tl);
      sh_k0[tl * kMaxFastQk + m] = k_5p.val_ptr(b)[jg * d_qk + qh0 + static_cast<std::size_t>(m)];
      sh_k1[tl * kMaxFastQk + m] = k_5p.lap_ptr(b)[jg * d_qk + qh0 + static_cast<std::size_t>(m)];
    }
    __syncthreads();

    if (active_i && static_cast<std::size_t>(lane) < tile_n) {
      const std::size_t j = j0 + static_cast<std::size_t>(lane);
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? b_val_row[j] : T(0);
      T lzj = (b_lap_row != nullptr) ? b_lap_row[j] : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) {
          z = af_fma(qix_r[m], kjx[m], z);
          lzj = af_fma(qil_r[m], kjx[m], lzj);
          lzj = af_fma(qix_r[m], kjl[m], lzj);
        }
      }
      if (j == i) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T* kig = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (static_cast<std::size_t>(m) < qk_dim) {
              lzj = af_fma(T(2) * qig_r[c][m], kig[m], lzj);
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
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      s_arr[j] *= inv_s;
    }
  }
  __syncwarp();

  // 2. Primal output `o_row_r` (`v_dim <= 16` held in register per half-warp lane!):
  T o_row_r = T(0);
  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * v_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(v_dim);
      const int d = idx % static_cast<int>(v_dim);
      sh_v0[tl * kMaxFastV + d] =
          v_5p.val_ptr(b)[(j0 + static_cast<std::size_t>(tl)) * d_v + vh0 + static_cast<std::size_t>(d)];
    }
    __syncthreads();

    if (active_i && static_cast<std::size_t>(sub_lane) < v_dim) {
      for (std::size_t el = static_cast<std::size_t>(sub_id); el < tile_n; el += 2) {
        o_row_r = af_fma(s_arr[j0 + el], sh_v0[el * kMaxFastV + sub_lane], o_row_r);
      }
    }
    __syncthreads();
  }
  if (active_i) {
    o_row_r += __shfl_xor_sync(kFullMask, o_row_r, 16);
    if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < v_dim) {
      out.val_ptr(b)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] = o_row_r;
    }
  }

  // 3. Outer loop over spatial axis `c = 0, 1, 2` (`e = 0..ne-1` inner with cooperative K/V tile!):
  const T s_ii = active_i ? s_arr[i] : T(0);
  T sum_s2_qdk2 = T(0);
  T lap_vgrad_r = T(0);

  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne) : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne) : nullptr;

    // Compute `mean_dq = sum_j P_{ij} * (b_di[j] + dot(qig[c], kjx))` and `qdk_i`:
    // Note `sum_j P_{ij} * dot(qig[c], kjx)` needs `k_bar`! Wait: let's compute `mean_dq` via cooperative `k_val`
    // or precompute `k_bar[0..7]`! Even simpler: `dot(qig[c], k_bar)` + `sum_j P_{ij} * b_di_row[j]`!!
    // Check that algebraic identity:
    //   `sum_j s_arr[j] * (b_di[j] + sum_m qig[c][m] * kjx[m]) == (sum_j s_arr[j] * b_di[j]) + sum_m qig[c][m] * k_bar[m]`!
    // Wait: to keep FP32 summation order as close as possible while using zero extra passes, let's check:
    // Doing `k_bar` vs tile pass: `b_di` + `dot(qig[c], k_bar)` differs only by `<1e-7` associative order and needs ZERO `k_val` reloads!
    // Even better, let's check `qdk_i`: at `j == i`, `b_dj_row[i] == 0`, so `qdk_i = dot(qix, k_grad[c, i])`!
    T qdk_i = T(0);
    if (active_i) {
      const T* kig = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) qdk_i = af_fma(qix_r[m], kig[m], qdk_i);
      }
    }

    // First fast cooperative pass over `k_val` to get exact `mean_dq`:
    T mean_dq = T(0);
    for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
      const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
      for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
        const int tl = idx / static_cast<int>(qk_dim);
        const int m = idx % static_cast<int>(qk_dim);
        sh_k0[tl * kMaxFastQk + m] =
            k_5p.val_ptr(b)[(j0 + static_cast<std::size_t>(tl)) * d_qk + qh0 + static_cast<std::size_t>(m)];
      }
      __syncthreads();
      if (active_i && static_cast<std::size_t>(lane) < tile_n) {
        const std::size_t j = j0 + static_cast<std::size_t>(lane);
        T d_q = (b_di_row != nullptr) ? b_di_row[j] : T(0);
        const T* kjx = sh_k0 + lane * kMaxFastQk;
#pragma unroll
        for (int m = 0; m < kMaxFastQk; ++m) {
          if (static_cast<std::size_t>(m) < qk_dim) d_q = af_fma(qig_r[c][m], kjx[m], d_q);
        }
        mean_dq = af_fma(s_arr[j], d_q, mean_dq);
      }
      __syncthreads();
    }
    if (active_i) mean_dq = warp_sum_af<T>(mean_dq);

    // Main cooperative `e0` sweep loading `(k_val, k_grad[c], v_val, v_grad[c])` ONCE per 32 tokens:
    T dqc_v_r = T(0);
    T s2_q2_loc = T(0);
    for (std::size_t e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const std::size_t tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
        const int tl = idx / static_cast<int>(qk_dim);
        const int m = idx % static_cast<int>(qk_dim);
        const std::size_t eg = e0 + static_cast<std::size_t>(tl);
        sh_k0[tl * kMaxFastQk + m] = k_5p.val_ptr(b)[eg * d_qk + qh0 + static_cast<std::size_t>(m)];
        sh_k1[tl * kMaxFastQk + m] =
            k_5p.grad_ptr(b, static_cast<std::size_t>(c))[eg * d_qk + qh0 + static_cast<std::size_t>(m)];
      }
      for (int idx = tid; idx < static_cast<int>(tile_n * v_dim); idx += kAttnThreads) {
        const int tl = idx / static_cast<int>(v_dim);
        const int d = idx % static_cast<int>(v_dim);
        const std::size_t eg = e0 + static_cast<std::size_t>(tl);
        sh_v0[tl * kMaxFastV + d] = v_5p.val_ptr(b)[eg * d_v + vh0 + static_cast<std::size_t>(d)];
        sh_v1[tl * kMaxFastV + d] =
            v_5p.grad_ptr(b, static_cast<std::size_t>(c))[eg * d_v + vh0 + static_cast<std::size_t>(d)];
      }
      __syncthreads();

      if (active_i) {
        const std::size_t n_steps = (tile_n + 1) >> 1;
        for (std::size_t step = 0; step < n_steps; ++step) {
          const std::size_t el = step * 2 + static_cast<std::size_t>(sub_id);
          if (el < tile_n) {
            const std::size_t e = e0 + el;
            const T sie = s_arr[e];
            const T* kex = sh_k0 + el * kMaxFastQk;
            const T* keg = sh_k1 + el * kMaxFastQk;
            T d_q = (b_di_row != nullptr) ? b_di_row[e] : T(0);
            T d_k = (b_dj_row != nullptr) ? b_dj_row[e] : T(0);
#pragma unroll
            for (int m = 0; m < kMaxFastQk; ++m) {
              if (static_cast<std::size_t>(m) < qk_dim) {
                d_q = af_fma(qig_r[c][m], kex[m], d_q);
                d_k = af_fma(qix_r[m], keg[m], d_k);
              }
            }
            const T dqc = d_q - mean_dq;
            const T s_q = sie * d_k;
            const std::size_t ec = 3 * e + static_cast<std::size_t>(c);

            if (static_cast<std::size_t>(sub_lane) < v_dim) {
              const T vex = sh_v0[el * kMaxFastV + sub_lane];
              const T veg = sh_v1[el * kMaxFastV + sub_lane];
              out.grad_ptr(b, ec)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] =
                  af_fma(s_q, vex - o_row_r, sie * veg);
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
        }
      }
      __syncthreads();
    }

    if (active_i) {
      dqc_v_r += __shfl_xor_sync(kFullMask, dqc_v_r, 16);
      if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < v_dim) {
        const std::size_t ec_i = 3 * i + static_cast<std::size_t>(c);
        out.grad_ptr(b, ec_i)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] += dqc_v_r;
      }
      // `s2_q2_loc` was accumulated on `sub_lane == 0` (`lane == 0` and `lane == 16`):
      s2_q2_loc += __shfl_xor_sync(kFullMask, s2_q2_loc, 16);
      sum_s2_qdk2 += __shfl_sync(kFullMask, s2_q2_loc, 0);
    }
  }

  // 4. Finalize `ls[j]` in `inn_arr[j]` and accumulate `out.lap` via cooperative `(v_val, v_lap)` tiles:
  if (active_i) {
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
  }
  __syncwarp();

  T lap_acc = lap_vgrad_r;
  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * v_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(v_dim);
      const int d = idx % static_cast<int>(v_dim);
      const std::size_t jg = j0 + static_cast<std::size_t>(tl);
      sh_v0[tl * kMaxFastV + d] = v_5p.val_ptr(b)[jg * d_v + vh0 + static_cast<std::size_t>(d)];
      sh_v1[tl * kMaxFastV + d] = v_5p.lap_ptr(b)[jg * d_v + vh0 + static_cast<std::size_t>(d)];
    }
    __syncthreads();

    if (active_i && static_cast<std::size_t>(sub_lane) < v_dim) {
      for (std::size_t el = static_cast<std::size_t>(sub_id); el < tile_n; el += 2) {
        const std::size_t j = j0 + el;
        lap_acc = af_fma(inn_arr[j], sh_v0[el * kMaxFastV + sub_lane], lap_acc);
        lap_acc = af_fma(s_arr[j], sh_v1[el * kMaxFastV + sub_lane], lap_acc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lap_acc += __shfl_xor_sync(kFullMask, lap_acc, 16);
    if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < v_dim) {
      out.lap_ptr(b)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] = lap_acc;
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
    std::size_t warp_stride) {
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
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) s_arr[j] *= inv_s;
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
// Factored Dense-Q Attention Jet (`2*ne` per-warp SMEM + Coalesced `b_hm` + Cooperative K/V Tile)
// =============================================================================

template <typename T, bool ExactQk8V16 = false>
__global__ void factored_dense_q_bias_attention_jet_fast_coop_kernel(
    std::size_t b_offset,
    std::size_t B_sub,
    std::size_t ne,
    std::size_t H,
    std::size_t runtime_qk_dim,
    std::size_t runtime_v_dim,
    ConstDeviceJetView<T> q_full,
    ConstDeviceJetView<T> k_5p,
    ConstDeviceJetView<T> v_5p,
    const T* __restrict__ b_hm_all,
    std::size_t h_tot,
    std::size_t bias_col0,
    DeviceJetView<T> out,
    std::size_t warp_stride) {
  const std::size_t qk_dim = ExactQk8V16 ? 8 : runtime_qk_dim;
  const std::size_t v_dim = ExactQk8V16 ? 16 : runtime_v_dim;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub_id = lane >> 4;     // 0 or 1
  const int sub_lane = lane & 15;   // 0..15

  const std::size_t bh_sub = static_cast<std::size_t>(blockIdx.y);
  if (bh_sub >= B_sub * H) return;
  const std::size_t b = b_offset + (bh_sub / H);
  const std::size_t h = bh_sub % H;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kAttnWarpsPerCta +
                        static_cast<std::size_t>(wid);
  const bool active_i = (i < ne);

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t qh0 = h * qk_dim;
  const std::size_t vh0 = h * v_dim;
  const std::size_t h_col = bias_col0 + h;
  const std::size_t nn = ne * ne;

  extern __shared__ unsigned char smem_raw[];
  T* smem_base = reinterpret_cast<T*>(smem_raw);
  // Per-warp layout: `s_arr[ne] + ir_arr[ne] + o_row[16] + k_bar[8] + g_cov[64] + u_bar[8] + c_coeff[8]`
  // = `2*ne + 104` scalars/warp (`~17 KB` total CTA SMEM at `ne=300` in FP32 -> 56% warp occupancy on A100!).
  T* scr = smem_base + static_cast<std::size_t>(wid) * warp_stride;
  T* s_arr = scr;                     // [ne]
  T* ir_arr = s_arr + ne;             // [ne]
  T* o_row = ir_arr + ne;             // [kMaxFastV]
  T* k_bar = o_row + kMaxFastV;       // [kMaxFastQk]
  T* g_cov = k_bar + kMaxFastQk;      // [kMaxFastQk * kMaxFastQk]
  T* u_bar = g_cov + kMaxFastQk * kMaxFastQk;  // [kMaxFastQk]
  T* c_coeff = u_bar + kMaxFastQk;    // [kMaxFastQk]

  T* tile_base = smem_base + static_cast<std::size_t>(kAttnWarpsPerCta) * warp_stride;
  T* sh_k0 = tile_base;
  T* sh_k1 = sh_k0 + kCoopJTile * kMaxFastQk;
  T* sh_v0 = sh_k1 + kCoopJTile * kMaxFastQk;
  T* sh_v1 = sh_v0 + kCoopJTile * kMaxFastV;

  const T* b_hm =
      (b_hm_all != nullptr) ? (b_hm_all + (b * h_tot + h_col) * (8 * nn)) : nullptr;
  const T* b_val_row = (active_i && b_hm != nullptr) ? (b_hm + 0 * nn + i * ne) : nullptr;
  const T* b_lap_row = (active_i && b_hm != nullptr) ? (b_hm + 7 * nn + i * ne) : nullptr;

  T qix_r[kMaxFastQk]{};
  if (active_i) {
    const T* qix = q_full.val_ptr(b) + i * d_qk + qh0;
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      if (static_cast<std::size_t>(m) < qk_dim) {
        qix_r[m] = qix[m];
      }
    }
  }

  // 1. Softmax logits + `q_kl + b_lap` init in `ir_arr[j]` via cooperative `(k_val, k_lap)` tiling:
  T max_z = af_neg_inf<T>();
  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(qk_dim);
      const int m = idx % static_cast<int>(qk_dim);
      const std::size_t jg = j0 + static_cast<std::size_t>(tl);
      sh_k0[tl * kMaxFastQk + m] = k_5p.val_ptr(b)[jg * d_qk + qh0 + static_cast<std::size_t>(m)];
      sh_k1[tl * kMaxFastQk + m] = k_5p.lap_ptr(b)[jg * d_qk + qh0 + static_cast<std::size_t>(m)];
    }
    __syncthreads();

    if (active_i && static_cast<std::size_t>(lane) < tile_n) {
      const std::size_t j = j0 + static_cast<std::size_t>(lane);
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      const T* kjl = sh_k1 + lane * kMaxFastQk;
      T z = (b_val_row != nullptr) ? b_val_row[j] : T(0);
      T ir0 = (b_lap_row != nullptr) ? b_lap_row[j] : T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) {
          z = af_fma(qix_r[m], kjx[m], z);
          ir0 = af_fma(qix_r[m], kjl[m], ir0);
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
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      const T e = af_exp(s_arr[j] - max_z);
      s_arr[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / warp_sum_af<T>(sum_e);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) s_arr[j] *= inv_s;
  }
  __syncwarp();

  // 2. Cooperative `(k_val, v_val)` tile pass for `o_row`, `k_bar`, AND `m_cov_r[0..7]` in registers!
  T o_row_r = T(0);
  T k_bar_loc = T(0);
  T m_cov_r[kMaxFastQk]{};

  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(qk_dim);
      const int m = idx % static_cast<int>(qk_dim);
      sh_k0[tl * kMaxFastQk + m] =
          k_5p.val_ptr(b)[(j0 + static_cast<std::size_t>(tl)) * d_qk + qh0 + static_cast<std::size_t>(m)];
    }
    for (int idx = tid; idx < static_cast<int>(tile_n * v_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(v_dim);
      const int d = idx % static_cast<int>(v_dim);
      sh_v0[tl * kMaxFastV + d] =
          v_5p.val_ptr(b)[(j0 + static_cast<std::size_t>(tl)) * d_v + vh0 + static_cast<std::size_t>(d)];
    }
    __syncthreads();

    if (active_i) {
      if (static_cast<std::size_t>(sub_lane) < v_dim) {
        for (std::size_t el = static_cast<std::size_t>(sub_id); el < tile_n; el += 2) {
          const T sj = s_arr[j0 + el];
          const T vj = sh_v0[el * kMaxFastV + sub_lane];
          o_row_r = af_fma(sj, vj, o_row_r);
          const T* kj = sh_k0 + el * kMaxFastQk;
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            if (static_cast<std::size_t>(m) < qk_dim) {
              m_cov_r[m] = af_fma(sj * kj[m], vj, m_cov_r[m]);
            }
          }
        }
      }
      if (static_cast<std::size_t>(sub_lane) < qk_dim) {
        for (std::size_t el = static_cast<std::size_t>(sub_id); el < tile_n; el += 2) {
          k_bar_loc = af_fma(s_arr[j0 + el], sh_k0[el * kMaxFastQk + sub_lane], k_bar_loc);
        }
      }
    }
    __syncthreads();
  }

  T k_bar_r[kMaxFastQk]{};
  if (active_i) {
    o_row_r += __shfl_xor_sync(kFullMask, o_row_r, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      m_cov_r[m] += __shfl_xor_sync(kFullMask, m_cov_r[m], 16);
    }
    if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < v_dim) {
      o_row[sub_lane] = o_row_r;
      out.val_ptr(b)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] += o_row_r;
    }
    if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < qk_dim) {
      k_bar[sub_lane] = k_bar_loc;
    }
  }
  __syncwarp();
  if (active_i) {
#pragma unroll
    for (int m = 0; m < kMaxFastQk; ++m) {
      if (static_cast<std::size_t>(m) < qk_dim) {
        k_bar_r[m] = k_bar[m];
        if (static_cast<std::size_t>(sub_lane) < v_dim) {
          m_cov_r[m] -= k_bar_r[m] * o_row_r;
        }
      }
    }
  }

  // 3. Single fused pass per axis `c = 0, 1, 2`: reads `q_full.grad` ONCE (2x less DRAM traffic!),
  //    accumulates `out.grad`, `u_loc`, `g_loc`, `ir_arr`, AND `lap_vgrad_r` simultaneously!
  const T s_ii = active_i ? s_arr[i] : T(0);
  T u_loc = T(0);
  T g_loc[4]{};
  T lap_vgrad_r = T(0);

  for (int c = 0; c < 3; ++c) {
    const T* b_di_row =
        (active_i && b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(1 + c) * nn + i * ne) : nullptr;
    const T* b_dj_row =
        (active_i && b_hm != nullptr) ? (b_hm + static_cast<std::size_t>(4 + c) * nn + i * ne) : nullptr;

    T mean_bi = T(0);
    T bii = T(0);
    T qgi_r[kMaxFastQk]{};
    T qgi_kbar = T(0);
    if (active_i) {
      if (b_di_row != nullptr) {
        for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
          mean_bi = af_fma(s_arr[j], b_di_row[j], mean_bi);
        }
        mean_bi = warp_sum_af<T>(mean_bi);
      }
      const T* kig = k_5p.grad_ptr(b, static_cast<std::size_t>(c)) + i * d_qk + qh0;
      const T* qgi = q_full.grad_ptr(b, 3 * i + static_cast<std::size_t>(c)) + i * d_qk + qh0;
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) {
          bii = af_fma(qix_r[m], kig[m], bii);
          qgi_r[m] = qgi[m];
          qgi_kbar = af_fma(qgi_r[m], k_bar_r[m], qgi_kbar);
        }
      }
    }

    T ac_v_r = T(0);
    for (std::size_t e0 = 0; e0 < ne; e0 += kCoopJTile) {
      const std::size_t tile_n = (e0 + kCoopJTile <= ne) ? kCoopJTile : (ne - e0);
      for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
        const int tl = idx / static_cast<int>(qk_dim);
        const int m = idx % static_cast<int>(qk_dim);
        const std::size_t eg = e0 + static_cast<std::size_t>(tl);
        sh_k0[tl * kMaxFastQk + m] = k_5p.val_ptr(b)[eg * d_qk + qh0 + static_cast<std::size_t>(m)];
        sh_k1[tl * kMaxFastQk + m] =
            k_5p.grad_ptr(b, static_cast<std::size_t>(c))[eg * d_qk + qh0 + static_cast<std::size_t>(m)];
      }
      for (int idx = tid; idx < static_cast<int>(tile_n * v_dim); idx += kAttnThreads) {
        const int tl = idx / static_cast<int>(v_dim);
        const int d = idx % static_cast<int>(v_dim);
        const std::size_t eg = e0 + static_cast<std::size_t>(tl);
        sh_v0[tl * kMaxFastV + d] = v_5p.val_ptr(b)[eg * d_v + vh0 + static_cast<std::size_t>(d)];
        sh_v1[tl * kMaxFastV + d] =
            v_5p.grad_ptr(b, static_cast<std::size_t>(c))[eg * d_v + vh0 + static_cast<std::size_t>(d)];
      }
      __syncthreads();

      if (active_i) {
        const std::size_t n_steps = (tile_n + 1) >> 1;
        for (std::size_t step = 0; step < n_steps; ++step) {
          const std::size_t el = step * 2 + static_cast<std::size_t>(sub_id);
          const bool active_e = (el < tile_n);
          const std::size_t e = active_e ? (e0 + el) : 0;
          const std::size_t ec = 3 * e + static_cast<std::size_t>(c);
          const T* qg_ptr = active_e ? (q_full.grad_ptr(b, ec) + i * d_qk + qh0) : nullptr;
          const T my_qg =
              (active_e && static_cast<std::size_t>(sub_lane) < qk_dim) ? qg_ptr[sub_lane] : T(0);
          T qge_r[kMaxFastQk];
#pragma unroll
          for (int m = 0; m < kMaxFastQk; ++m) {
            qge_r[m] = __shfl_sync(kFullMask, my_qg, (sub_id << 4) | m);
          }

          if (active_e) {
            const T sie = s_arr[e];
            const T bi = (b_di_row != nullptr) ? b_di_row[e] : T(0);
            const T ac = bi - mean_bi;
            T bj = (b_dj_row != nullptr) ? b_dj_row[e] : T(0);
            const T* kex = sh_k0 + el * kMaxFastQk;
            const T* keg = sh_k1 + el * kMaxFastQk;
            T qg_ke = T(0);
            T cqd = T(0);
            T cqi = -qgi_kbar;
#pragma unroll
            for (int m = 0; m < kMaxFastQk; ++m) {
              if (static_cast<std::size_t>(m) < qk_dim) {
                const T kexm = kex[m];
                const T kegm = keg[m];
                const T qgem = qge_r[m];
                bj = af_fma(qix_r[m], kegm, bj);
                qg_ke = af_fma(qgem, kegm, qg_ke);
                cqd = af_fma(qgem, kexm - k_bar_r[m], cqd);
                cqi = af_fma(qgi_r[m], kexm, cqi);
              }
            }
            const T s_sm = sie * bj;

            if (static_cast<std::size_t>(sub_lane) < v_dim) {
              const T vex = sh_v0[el * kMaxFastV + sub_lane];
              const T veg = sh_v1[el * kMaxFastV + sub_lane];
              T* dst = out.grad_ptr(b, ec) + i * d_v + vh0;
              T acc = dst[sub_lane] + af_fma(s_sm, vex - o_row_r, sie * veg);
#pragma unroll
              for (int m = 0; m < kMaxFastQk; ++m) {
                if (static_cast<std::size_t>(m) < qk_dim) acc = af_fma(qge_r[m], m_cov_r[m], acc);
              }
              dst[sub_lane] = acc;
              ac_v_r = af_fma(sie * ac, vex, ac_v_r);
              T cd = cqd + (T(1) - sie) * bj;
              if (e == i) cd += ac;
              lap_vgrad_r = af_fma(T(2) * sie * cd, veg, lap_vgrad_r);
            }

            if (static_cast<std::size_t>(sub_lane) < qk_dim) {
              u_loc = af_fma(s_sm, my_qg, u_loc);
            }

            const std::size_t qk2 = qk_dim * qk_dim;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const std::size_t mn =
                  static_cast<std::size_t>(sub_lane) + static_cast<std::size_t>(k) * 16;
              if (mn < qk2) {
                const std::size_t gm = mn / qk_dim;
                const std::size_t gn = mn % qk_dim;
                g_loc[k] = af_fma(qge_r[gm], qge_r[gn], g_loc[k]);
              }
            }

            if (sub_lane == 0) {
              T ac_bii = ac * (-s_ii * bii);
              if (e == i) ac_bii = af_fma(ac, bii, ac_bii);
              ir_arr[e] += T(2) * qg_ke + T(2) * bj * cqd + (T(1) - T(2) * sie) * (bj * bj) +
                           ac * ac + T(2) * ac * cqi + T(2) * ac_bii;
            }
          }
        }
      }
      __syncthreads();
    }

    if (active_i) {
      ac_v_r += __shfl_xor_sync(kFullMask, ac_v_r, 16);
      if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < v_dim) {
        out.grad_ptr(b, 3 * i + static_cast<std::size_t>(c))[i * d_v + vh0 +
                                                             static_cast<std::size_t>(sub_lane)] +=
            ac_v_r;
      }
    }
  }

  // 4. Reduce `u_bar` & `g_cov`, compute `c_coeff`, and add `g_k2` to `ir_arr[j]`:
  if (active_i) {
    u_loc += __shfl_xor_sync(kFullMask, u_loc, 16);
    if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < qk_dim) {
      u_bar[sub_lane] = u_loc;
    }
    const std::size_t qk2 = qk_dim * qk_dim;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const T g_sum = g_loc[k] + __shfl_xor_sync(kFullMask, g_loc[k], 16);
      const std::size_t mn = static_cast<std::size_t>(sub_lane) + static_cast<std::size_t>(k) * 16;
      if (sub_id == 0 && mn < qk2) {
        g_cov[mn] = g_sum;
      }
    }
  }
  __syncwarp();

  if (active_i && static_cast<std::size_t>(lane) < qk_dim) {
    const T qil_m = (q_full.lap_ptr(b) + i * d_qk + qh0)[lane];
    T gk = T(0);
    for (std::size_t n = 0; n < qk_dim; ++n) {
      gk = af_fma(g_cov[static_cast<std::size_t>(lane) * qk_dim + n], k_bar_r[n], gk);
    }
    c_coeff[lane] = qil_m - T(2) * gk - T(2) * u_bar[lane];
  }
  __syncwarp();

  // Add `g_k2(j) = kjx^T @ g_cov @ kjx` via cooperative `k_val` tile:
  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * qk_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(qk_dim);
      const int m = idx % static_cast<int>(qk_dim);
      sh_k0[tl * kMaxFastQk + m] =
          k_5p.val_ptr(b)[(j0 + static_cast<std::size_t>(tl)) * d_qk + qh0 + static_cast<std::size_t>(m)];
    }
    __syncthreads();

    if (active_i && static_cast<std::size_t>(lane) < tile_n) {
      const std::size_t j = j0 + static_cast<std::size_t>(lane);
      const T* kjx = sh_k0 + lane * kMaxFastQk;
      T g_k2 = T(0);
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) {
          T gk = T(0);
#pragma unroll
          for (int n = 0; n < kMaxFastQk; ++n) {
            if (static_cast<std::size_t>(n) < qk_dim) {
              gk = af_fma(g_cov[static_cast<std::size_t>(m) * qk_dim + static_cast<std::size_t>(n)],
                          kjx[n], gk);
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
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      mean_ir = af_fma(s_arr[j], ir_arr[j], mean_ir);
    }
    mean_ir = warp_sum_af<T>(mean_ir);
    for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
      ir_arr[j] = s_arr[j] * (ir_arr[j] - mean_ir);
    }
  }
  __syncwarp();

  // 5. Final `out.lap` accumulation via cooperative `(v_val, v_lap)` tile:
  T lap_acc = lap_vgrad_r;
  for (std::size_t j0 = 0; j0 < ne; j0 += kCoopJTile) {
    const std::size_t tile_n = (j0 + kCoopJTile <= ne) ? kCoopJTile : (ne - j0);
    for (int idx = tid; idx < static_cast<int>(tile_n * v_dim); idx += kAttnThreads) {
      const int tl = idx / static_cast<int>(v_dim);
      const int d = idx % static_cast<int>(v_dim);
      const std::size_t jg = j0 + static_cast<std::size_t>(tl);
      sh_v0[tl * kMaxFastV + d] = v_5p.val_ptr(b)[jg * d_v + vh0 + static_cast<std::size_t>(d)];
      sh_v1[tl * kMaxFastV + d] = v_5p.lap_ptr(b)[jg * d_v + vh0 + static_cast<std::size_t>(d)];
    }
    __syncthreads();

    if (active_i && static_cast<std::size_t>(sub_lane) < v_dim) {
      for (std::size_t el = static_cast<std::size_t>(sub_id); el < tile_n; el += 2) {
        const std::size_t j = j0 + el;
        lap_acc = af_fma(ir_arr[j], sh_v0[el * kMaxFastV + sub_lane], lap_acc);
        lap_acc = af_fma(s_arr[j], sh_v1[el * kMaxFastV + sub_lane], lap_acc);
      }
    }
    __syncthreads();
  }

  if (active_i) {
    lap_acc += __shfl_xor_sync(kFullMask, lap_acc, 16);
    if (sub_id == 0 && static_cast<std::size_t>(sub_lane) < v_dim) {
      T tot = out.lap_ptr(b)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] + lap_acc;
#pragma unroll
      for (int m = 0; m < kMaxFastQk; ++m) {
        if (static_cast<std::size_t>(m) < qk_dim) {
          tot = af_fma(c_coeff[m], m_cov_r[m], tot);
        }
      }
      out.lap_ptr(b)[i * d_v + vh0 + static_cast<std::size_t>(sub_lane)] = tot;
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
    std::size_t warp_stride) {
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
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) s_arr[j] *= inv_s;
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
                                                     DeviceJetView<T> out) {
  if (B_c == 0 || ne == 0 || H == 0) return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) /
                                detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 0) ? ctx.props().shared_mem_per_block : (48 * 1024);

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride = 2 * ne;
    const std::size_t tile_elems =
        2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes =
        (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    if (smem_bytes > default_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::sparse_qk_bias_attention_jet_fast_coop_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
              warp_stride);
    }
  } else {
    const std::size_t warp_stride = 3 * ne + v_dim;
    const std::size_t smem_bytes = detail_attn::kAttnWarpsPerCta * warp_stride * sizeof(T);
    if (smem_bytes > default_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          detail_attn::sparse_qk_bias_attention_jet_fast_general_kernel<T>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::sparse_qk_bias_attention_jet_fast_general_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
              warp_stride);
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
                                                            DeviceJetView<T> out) {
  if (B_c == 0 || ne == 0 || H == 0) return;
  const unsigned int i_blocks =
      static_cast<unsigned int>((ne + detail_attn::kAttnWarpsPerCta - 1) /
                                detail_attn::kAttnWarpsPerCta);
  const std::size_t max_b_sub = std::max<std::size_t>(1, 32768 / H);
  const std::size_t default_smem =
      (ctx.props().shared_mem_per_block > 0) ? ctx.props().shared_mem_per_block : (48 * 1024);

  if (qk_dim <= detail_attn::kMaxFastQk && v_dim <= detail_attn::kMaxFastV) {
    const std::size_t warp_stride =
        2 * ne + detail_attn::kMaxFastV + 3 * detail_attn::kMaxFastQk +
        detail_attn::kMaxFastQk * detail_attn::kMaxFastQk;
    const std::size_t tile_elems =
        2 * detail_attn::kCoopJTile * (detail_attn::kMaxFastQk + detail_attn::kMaxFastV);
    const std::size_t smem_bytes =
        (detail_attn::kAttnWarpsPerCta * warp_stride + tile_elems) * sizeof(T);
    const bool exact_8_16 = (qk_dim == 8 && v_dim == 16);
    if (exact_8_16) {
      if (smem_bytes > default_smem) {
        FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, true>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
      }
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, true>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                out, warp_stride);
      }
    } else {
      if (smem_bytes > default_smem) {
        FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, false>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
      }
      for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
        const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
        const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
        detail_attn::factored_dense_q_bias_attention_jet_fast_coop_kernel<T, false>
            <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                out, warp_stride);
      }
    }
  } else {
    const std::size_t warp_stride =
        3 * ne + v_dim + 3 * qk_dim + qk_dim * v_dim + qk_dim * qk_dim;
    const std::size_t smem_bytes = detail_attn::kAttnWarpsPerCta * warp_stride * sizeof(T);
    if (smem_bytes > default_smem) {
      FERMINET_CUDA_CHECK(cudaFuncSetAttribute(
          detail_attn::factored_dense_q_bias_attention_jet_fast_general_kernel<T>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
    }
    for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
      const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
      const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H));
      detail_attn::factored_dense_q_bias_attention_jet_fast_general_kernel<T>
          <<<grid, detail_attn::kAttnThreads, smem_bytes, ctx.stream()>>>(
              b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0, out,
              warp_stride);
    }
  }
}

}  // namespace ferminet::cuda::nf_attn_fast
