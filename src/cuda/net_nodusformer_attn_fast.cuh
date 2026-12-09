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
    std::size_t warp_stride) {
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
              if (ExactQk8V16 || m < qk_dim) {
                d_q = af_fma(qig_c[m], kex[m], d_q);
                d_k = af_fma(qix_s[m], keg[m], d_k);
              }
            }
            const T dqc = d_q - mean_dq;
            const T s_q = sie * d_k;

            if (ExactQk8V16 || sub_lane < v_dim) {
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
    std::size_t warp_stride) {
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
    for (int j = lane; j < ne; j += 32) s_arr[j] *= inv_s;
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

template <typename T, int kVChunks, bool ExactQk8 = false, bool ExactVFull = false>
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
    std::size_t warp_stride) {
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
    for (int j = lane; j < ne; j += 32) s_arr[j] *= inv_s;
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

  const std::size_t oi_off = static_cast<std::size_t>(i * d_v + vh0 + v_base);
  T* o_grad0_i = active_i ? (out.grad_ptr(b, 0) + oi_off) : nullptr;
  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        out.val_ptr(b)[oi_off + static_cast<std::size_t>(d)] = o_row_r[k];
      }
    }
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 16);
    k_bar_loc += __shfl_xor_sync(kFullMask, k_bar_loc, 8);
    if (lane < qk_dim) k_bar[lane] = k_bar_loc;
  }
  __syncwarp();

  // 3. Outer loop over spatial axis `c = 0, 1, 2`:
  const T s_ii = active_i ? s_arr[i] : T(0);
  const std::size_t v_step_stride = 3 * v_flat;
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
    T* og_ptr = active_i ? (o_grad0_i + static_cast<std::size_t>(c) * v_flat +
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
          o_grad0_i[static_cast<std::size_t>(3 * i + c) * v_flat + static_cast<std::size_t>(d)] +=
              dqc_v_r[k];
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
        out.lap_ptr(b)[oi_off + static_cast<std::size_t>(d)] = lap_acc[k];
      }
    }
  }
}

// =============================================================================
// Wide (`v_dim > 16`, `qk_dim <= 8`) Cooperative Factored Dense-Q Attention Jet
// Full-warp 32-lane V-parallelism (`kVChunks` x 32 channels/slab, `grid.z` slabs for arbitrary `v_dim`).
// =============================================================================

template <typename T, int kVChunks, bool ExactQk8 = false, bool ExactVFull = false>
__global__ __launch_bounds__(kAttnThreads, std::is_same_v<T, float> ? 4 : 2)
void factored_dense_q_bias_attention_jet_fast_coop_wide_kernel(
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
    std::size_t warp_stride) {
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
    for (int j = lane; j < ne; j += 32) s_arr[j] *= inv_s;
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
  T* o_grad0_i = active_i ? (out.grad_ptr(b, 0) + oi_off) : nullptr;
  if (active_i) {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const int d = lane + k * 32;
      if (ExactVFull || d < v_len) {
        out.val_ptr(b)[oi_off + static_cast<std::size_t>(d)] += o_row_r[k];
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
  const std::size_t q_step_stride = 3 * q_flat;
  const std::size_t v_step_stride = 3 * v_flat;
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
        qgi_s[lane] = af_ldg(q_grad0_i + static_cast<std::size_t>(3 * i + c) * q_flat +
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
    const T* qg_ptr = active_i ? (q_grad0_i + static_cast<std::size_t>(c) * q_flat +
                                  static_cast<std::size_t>(lane))
                               : nullptr;
    T* og_ptr = active_i ? (o_grad0_i + static_cast<std::size_t>(c) * v_flat +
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
          o_grad0_i[static_cast<std::size_t>(3 * i + c) * v_flat + static_cast<std::size_t>(d)] +=
              ac_v_r[k];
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
    const T qil_m = af_ldg(q_full.lap_ptr(b) + qi_off + static_cast<std::size_t>(lane));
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
        T tot = out.lap_ptr(b)[oi_off + static_cast<std::size_t>(d)] + lap_acc[k];
#pragma unroll
        for (int m = 0; m < kMaxFastQk; ++m) {
          if (ExactQk8 || m < qk_dim) {
            tot = af_fma(c_coeff[m], m_cov_r[k][m], tot);
          }
        }
        out.lap_ptr(b)[oi_off + static_cast<std::size_t>(d)] = tot;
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
  const std::size_t max_smem =
      std::max(default_smem, ctx.props().shared_mem_per_block_optin);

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
                warp_stride);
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
                warp_stride);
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
    if (v_dim > 32 && qk_dim == 8 && smem_v64 <= max_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0) {
        detail_attn::configure_attn_kernel_smem<100, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<101, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
        }
      }
      return;
    }
    if (smem_v32 <= max_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0) {
        detail_attn::configure_attn_kernel_smem<102, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<103, T>(
            ctx.device_id(),
            detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::sparse_qk_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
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
  const std::size_t max_smem =
      std::max(default_smem, ctx.props().shared_mem_per_block_optin);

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
                out, warp_stride);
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
                out, warp_stride);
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
    if (v_dim > 32 && qk_dim == 8 && smem_v64 <= max_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 63) / 64);
      if (v_dim % 64 == 0) {
        detail_attn::configure_attn_kernel_smem<104, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true,
                                                                                   true>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<105, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true,
                                                                                   false>,
            smem_v64, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 2, true,
                                                                                 false>
              <<<grid, detail_attn::kAttnThreads, smem_v64, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
        }
      }
      return;
    }
    if (smem_v32 <= max_smem) {
      const unsigned int n_slabs = static_cast<unsigned int>((v_dim + 31) / 32);
      if (qk_dim == 8 && v_dim % 32 == 0) {
        detail_attn::configure_attn_kernel_smem<106, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true,
                                                                                   true>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, true, true>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
        }
      } else {
        detail_attn::configure_attn_kernel_smem<107, T>(
            ctx.device_id(),
            detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false,
                                                                                   false>,
            smem_v32, default_smem, ctx.stream());
        for (std::size_t b0 = 0; b0 < B_c; b0 += max_b_sub) {
          const std::size_t b_sub = std::min<std::size_t>(max_b_sub, B_c - b0);
          const dim3 grid(i_blocks, static_cast<unsigned int>(b_sub * H), n_slabs);
          detail_attn::factored_dense_q_bias_attention_jet_fast_coop_wide_kernel<T, 1, false, false>
              <<<grid, detail_attn::kAttnThreads, smem_v32, ctx.stream()>>>(
                  b0, b_sub, ne, H, qk_dim, v_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, bias_col0,
                  out, warp_stride);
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
              warp_stride);
    }
  }
}

}  // namespace ferminet::cuda::nf_attn_fast
