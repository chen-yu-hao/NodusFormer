#pragma once

#include "ferminet/net/pair_damping.hpp"
#include "ferminet/net/pair_rbf.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ferminet::cuda::nf_jastrow_fast {

namespace detail_jas {

constexpr unsigned int kFullMask = 0xffffffffu;
constexpr std::size_t kNumRbfPerSpin = net::kNfNumRbfPerSpin;
constexpr std::size_t kPairFeatDim = net::kNfPairFeatDim;
constexpr double kCuspPar3D = 0.25;
constexpr double kCuspAnti3D = 0.50;

template <typename T>
__device__ __forceinline__ T jf_fma(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>)
    return fmaf(a, b, c);
  else
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T jf_exp(T x) {
  if constexpr (std::is_same_v<T, float>)
    return expf(x);
  else
    return exp(x);
}

template <typename T>
__device__ __forceinline__ T jf_tanh(T x) {
  if constexpr (std::is_same_v<T, float>)
    return tanhf(x);
  else
    return tanh(x);
}

template <typename T>
__device__ __forceinline__ T jf_sqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return sqrtf(x);
  else
    return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T jf_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return rsqrtf(x);
  else
    return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T jf_fabs(T x) {
  if constexpr (std::is_same_v<T, float>)
    return fabsf(x);
  else
    return fabs(x);
}

template <typename T>
__device__ __forceinline__ void jf_atomic_add(T* addr, T val) {
  if constexpr (std::is_same_v<T, float>) {
    atomicAdd(addr, val);
  } else {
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
}

template <typename T>
__device__ __forceinline__ T warp_sum_jf(T val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T halfwarp_sum_jf(T val, unsigned int hw_mask) {
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(hw_mask, val, offset);
  }
  return val;
}

template <typename T>
inline bool is_align4_jf(const T* ptr, std::size_t ld) noexcept {
  if constexpr (!std::is_same_v<T, float>) {
    return true;
  } else {
    return (reinterpret_cast<std::uintptr_t>(ptr) % 16u == 0u) && (ld % 4u == 0u);
  }
}

template <typename T, bool CoreRbf = false>
__device__ __forceinline__ void eval_rbf_single_jf_dev(int k, T u, T& val, T* d1_out, T* d2_out) {
  net::eval_rbf_single_hd<T, CoreRbf>(k, u, val, d1_out, d2_out);
}

template <typename T>
__device__ __forceinline__ void get_pair_jac_jf_dev(std::size_t b,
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

inline std::size_t choose_pair_blocks_2d(std::size_t n_upairs,
                                         std::size_t B_c,
                                         std::size_t min_pairs_per_cta = 8,
                                         std::size_t target_total_ctas = 432) noexcept {
  if (n_upairs == 0 || B_c == 0)
    return 1;
  const std::size_t max_pb = std::max<std::size_t>(1, (n_upairs + min_pairs_per_cta - 1) / min_pairs_per_cta);
  const std::size_t target_pb = (target_total_ctas + B_c - 1) / B_c;
  const std::size_t work_pb = (n_upairs + 1023) / 1024;
  return std::min(max_pb, std::max(std::size_t{1}, std::max(target_pb, work_pb)));
}

// =============================================================================
// 1. Dynamic-SMEM 2D-Grid `nj_damped_tanh_sum_upair_fast_kernel` (`log_psi`, `val_grad`, `param_grad`)
// =============================================================================

template <typename T>
__global__ void nj_damped_tanh_sum_upair_fast_kernel(std::size_t B_sub,
                                                     std::size_t ne,
                                                     std::size_t n_upairs,
                                                     T scale,
                                                     net::PairDamping<T> damping,
                                                     const T* __restrict__ d_R,
                                                     const T* __restrict__ z_u_mat,
                                                     T* __restrict__ j_out,
                                                     T* __restrict__ dz_u_out,
                                                     bool add_simple_ee,
                                                     int n_alpha,
                                                     const T* __restrict__ p_ee_par,
                                                     const T* __restrict__ p_ee_anti,
                                                     const T* __restrict__ walker_weights,
                                                     bool use_r_smem) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_sub || n_upairs == 0)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t D = 3 * ne;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.x);

  extern __shared__ unsigned char nj_sum_smem_raw[];
  T* r_smem = reinterpret_cast<T*>(nj_sum_smem_raw);
  __shared__ double s_w[4];

  const T* R_b = d_R + b * D;
  if (use_r_smem) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
      r_smem[d] = R_b[d];
    }
  }
  __syncthreads();
  const T* R_src = use_r_smem ? r_smem : R_b;

  const T a_par = (add_simple_ee && p_ee_par != nullptr) ? jf_fabs(__ldg(p_ee_par)) : T(0);
  const T a_anti = (add_simple_ee && p_ee_anti != nullptr) ? jf_fabs(__ldg(p_ee_anti)) : T(0);
  const T num_par = T(-0.25) * a_par * a_par;
  const T num_anti = T(-0.50) * a_anti * a_anti;
  const T ww = (walker_weights != nullptr) ? walker_weights[b] : T(1);

  double sum_d = 0.0;
  const std::size_t pair_start = pb * 128 + static_cast<std::size_t>(tid);
  const std::size_t pair_stride = n_pb * 128;
  for (std::size_t up = pair_start; up < n_upairs; up += pair_stride) {
    std::size_t i = 0, j = 0;
    nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);
    const T* ri = R_src + i * 3;
    const T* rj = R_src + j * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;
    if (z_u_mat != nullptr) {
      const T gd = damping.value(scale, u_sq);
      const std::size_t idx = b * n_upairs + up;
      const T tv = jf_tanh(z_u_mat[idx]);
      sum_d += static_cast<double>(gd * tv);
      if (dz_u_out != nullptr)
        dz_u_out[idx] = gd * (T(1) - tv * tv) * ww;
    }
    if (add_simple_ee) {
      const T r = jf_sqrt(u_sq);
      const bool same_sp = ((static_cast<int>(j) < n_alpha) == (static_cast<int>(i) < n_alpha));
      const T ee_term = same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
      sum_d += static_cast<double>(ee_term);
    }
  }

  sum_d = warp_sum_jf<double>(sum_d);
  if ((tid & 31) == 0)
    s_w[tid >> 5] = sum_d;
  __syncthreads();
  if (tid == 0 && j_out != nullptr) {
    const double tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    if (n_pb == 1) {
      j_out[b] = static_cast<T>(tot);
    } else if (tot != 0.0) {
      jf_atomic_add(&j_out[b], static_cast<T>(tot));
    }
  }
}

// =============================================================================
// 2. Pair-Tiled On-The-Fly RBF + Fused `tanh_jet(h + b1) + dot(w2) + damped_tanh_jet_accum`
// =============================================================================

template <typename T>
__global__ void copy_2d_align_jf_kernel(const T* __restrict__ src,
                                        std::size_t src_ld,
                                        T* __restrict__ dst,
                                        std::size_t dst_ld,
                                        std::size_t rows,
                                        std::size_t cols,
                                        bool accum) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx % cols;
  const T v = src[r * src_ld + c];
  if (accum)
    dst[r * dst_ld + c] += v;
  else
    dst[r * dst_ld + c] = v;
}

// 1 warp (32 threads) per unordered pair in the tile (`[b0..b0+b_cur), [up0..up0+u_cur)`):
// Recomputes 8-plane smooth RBFs + `u_5p` symmetric pair context on-the-fly into coalesced
// `[b_cur, u_cur, 8, pair_in]` (`pctx_tile`) so `pair_rbf_8p_u` (`45.9 MB/w` @300e) can be freed after Step 2!
template <typename T, bool HasMetric = true, bool CoreRbf = false>
__global__ void build_nj_pctx_8p_tile_kernel(std::size_t b0,
                                             std::size_t b_cur,
                                             std::size_t up0,
                                             std::size_t u_cur,
                                             std::size_t ne,
                                             std::size_t d_u,
                                             const T* __restrict__ d_R_c,
                                             const T* __restrict__ d_spins,
                                             const T* __restrict__ d_metric_c,
                                             ConstDeviceJetView<T> u_5p,
                                             T* __restrict__ pctx_tile) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const std::size_t m_tot = b_cur * u_cur;
  if (warp_id >= m_tot)
    return;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const std::size_t b_loc = warp_id / u_cur;
  const std::size_t u_loc = warp_id % u_cur;
  const std::size_t b = b0 + b_loc;
  const std::size_t up = up0 + u_loc;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;

  std::size_t i = 0, j = 0;
  nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);

  const T* ri = d_R_c + (b * ne + i) * 3;
  const T* rj = d_R_c + (b * ne + j) * 3;
  const T v[3] = {rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]};
  const T u = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];

  T du_i[3], du_j[3];
  T du_lap = T(0), du_sq = T(0);
  if constexpr (!HasMetric) {
    du_i[0] = T(-2) * v[0];
    du_i[1] = T(-2) * v[1];
    du_i[2] = T(-2) * v[2];
    du_j[0] = T(2) * v[0];
    du_j[1] = T(2) * v[1];
    du_j[2] = T(2) * v[2];
    du_lap = T(12);
    du_sq = T(8) * u;
  } else {
    T Ji[3][3], Jj[3][3];
    get_pair_jac_jf_dev<T>(b, i, j, ne, d_metric_c, Ji, Jj);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      T gi = T(0), gj = T(0);
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        gi = jf_fma(v[a], Ji[c][a], gi);
        gj = jf_fma(v[a], Jj[c][a], gj);
        du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
      }
      du_i[c] = T(2) * gi;
      du_j[c] = T(2) * gj;
      du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
    }
  }

  T* dst_pair = pctx_tile + warp_id * (8 * pair_in);

  // First 32 columns (`0..31`): 8-plane smooth RBF features (`lane` in `0..31` -> 100% coalesced!)
  {
    const int off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : static_cast<int>(kNumRbfPerSpin);
    const int k = lane - off;
    if (k < 0 || k >= static_cast<int>(kNumRbfPerSpin)) {
#pragma unroll
      for (int pl = 0; pl < 8; ++pl) {
        dst_pair[static_cast<std::size_t>(pl) * pair_in + static_cast<std::size_t>(lane)] = T(0);
      }
    } else {
      T val = T(0), d1 = T(0), d2 = T(0);
      eval_rbf_single_jf_dev<T, CoreRbf>(k, u, val, &d1, &d2);
      dst_pair[0 * pair_in + static_cast<std::size_t>(lane)] = val;
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        dst_pair[static_cast<std::size_t>(1 + c) * pair_in + static_cast<std::size_t>(lane)] = du_i[c] * d1;
        dst_pair[static_cast<std::size_t>(4 + c) * pair_in + static_cast<std::size_t>(lane)] = du_j[c] * d1;
      }
      dst_pair[7 * pair_in + static_cast<std::size_t>(lane)] = jf_fma(d1, du_lap, d2 * du_sq);
    }
  }

  // Remaining `2 * d_u` columns (`32 .. 32 + 2*d_u - 1`): 8-plane symmetric `u_5p` context!
  for (std::size_t c = kPairFeatDim + static_cast<std::size_t>(lane); c < pair_in; c += 32) {
    if (c < kPairFeatDim + d_u) {
      const std::size_t uc = c - kPairFeatDim;
      const std::size_t io = i * d_u + uc;
      const std::size_t jo = j * d_u + uc;
      dst_pair[0 * pair_in + c] = T(0.5) * (u_5p.val_ptr(b)[io] + u_5p.val_ptr(b)[jo]);
#pragma unroll
      for (std::size_t a = 0; a < 3; ++a) {
        dst_pair[(1 + a) * pair_in + c] = T(0.5) * u_5p.grad_ptr(b, a)[io];
        dst_pair[(4 + a) * pair_in + c] = T(0.5) * u_5p.grad_ptr(b, a)[jo];
      }
      dst_pair[7 * pair_in + c] = T(0.5) * (u_5p.lap_ptr(b)[io] + u_5p.lap_ptr(b)[jo]);
    } else {
      const std::size_t uc = c - kPairFeatDim - d_u;
      const std::size_t io = i * d_u + uc;
      const std::size_t jo = j * d_u + uc;
      const T diff = u_5p.val_ptr(b)[io] - u_5p.val_ptr(b)[jo];
      dst_pair[0 * pair_in + c] = T(0.5) * diff * diff;
      T g2 = T(0);
#pragma unroll
      for (std::size_t a = 0; a < 3; ++a) {
        const T gi = u_5p.grad_ptr(b, a)[io];
        const T gj = u_5p.grad_ptr(b, a)[jo];
        g2 = jf_fma(gi, gi, jf_fma(gj, gj, g2));
        dst_pair[(1 + a) * pair_in + c] = diff * gi;
        dst_pair[(4 + a) * pair_in + c] = -diff * gj;
      }
      dst_pair[7 * pair_in + c] = jf_fma(diff, u_5p.lap_ptr(b)[io] - u_5p.lap_ptr(b)[jo], g2);
    }
  }
}

// Fused `tanh_jet(h_tile + b1) + dot(w2) + damped_tanh_jet_accum` (`8` half-warps = `128` threads/CTA):
// EachCTA belongs strictly to ONE walker `b = b0 + blockIdx.y`, using dynamic SMEM `grad_smem[3 * ne]`!
template <typename T, bool ExactDh48 = false, bool HasMetric = true>
__global__ void nj_tanh_w2_damped_jet_accum_tile_kernel(std::size_t b0,
                                                        std::size_t b_cur,
                                                        std::size_t up0,
                                                        std::size_t u_cur,
                                                        std::size_t ne,
                                                        std::size_t runtime_d_h,
                                                        std::size_t d_h_ld,
                                                        T scale,
                                                        net::PairDamping<T> damping,
                                                        const T* __restrict__ d_R_c,
                                                        const T* __restrict__ d_metric_c,
                                                        const T* __restrict__ h_tile,
                                                        const T* __restrict__ b1,
                                                        const T* __restrict__ w2,
                                                        T* __restrict__ log_abs_io,
                                                        T* __restrict__ grad_r_io,
                                                        T* __restrict__ lap_r_io,
                                                        bool use_smem,
                                                        bool use_r_smem,
                                                        bool single_full_walker_cta) {
  const std::size_t b_loc = static_cast<std::size_t>(blockIdx.y);
  if (b_loc >= b_cur || u_cur == 0)
    return;
  const std::size_t b = b0 + b_loc;
  const std::size_t d_h = ExactDh48 ? 48 : runtime_d_h;

  const int tid = static_cast<int>(threadIdx.x);
  const int hw_id = tid >> 4;     // 0..7 (8 half-warps per 128-thread CTA)
  const int sub_lane = tid & 15;  // 0..15
  const unsigned int hw_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
  const std::size_t D = 3 * ne;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.x);

  extern __shared__ unsigned char nj_jet_smem_raw[];
  T* grad_smem = reinterpret_cast<T*>(nj_jet_smem_raw);
  __shared__ double s_val[8];
  __shared__ double s_lap[8];

  const bool need_grad = (grad_r_io != nullptr);
  const bool use_buf = need_grad && use_smem;
  T* r_smem = use_buf ? (grad_smem + D) : grad_smem;
  const T* R_b = d_R_c + b * D;
  if (use_buf) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
      grad_smem[d] = T(0);
    }
  }
  if (use_r_smem) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
      r_smem[d] = R_b[d];
    }
  }
  __syncthreads();
  const T* R_src = use_r_smem ? r_smem : R_b;

  T b1_r[3]{};
  T w2_r[3]{};
  if constexpr (ExactDh48) {
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      b1_r[t] = b1[t * 16 + sub_lane];
      w2_r[t] = w2[t * 16 + sub_lane];
    }
  }

  double j_val_d = 0.0;
  double j_lap_d = 0.0;
  const T* h_walker = h_tile + b_loc * u_cur * (8 * d_h_ld);
  const std::size_t pair_start = pb * 8 + static_cast<std::size_t>(hw_id);
  const std::size_t pair_stride = n_pb * 8;

  for (std::size_t u_loc = pair_start; u_loc < u_cur; u_loc += pair_stride) {
    const T* hp = h_walker + u_loc * (8 * d_h_ld);
    T zv = T(0), zg0 = T(0), zg1 = T(0), zg2 = T(0), zg3 = T(0), zg4 = T(0), zg5 = T(0), zl = T(0);

    if constexpr (ExactDh48) {
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const std::size_t c = static_cast<std::size_t>(t * 16 + sub_lane);
        const T hv = hp[0 * d_h_ld + c] + b1_r[t];
        const T tv = jf_tanh(hv);
        const T d1 = T(1) - tv * tv;
        const T d2 = T(-2) * tv * d1;
        const T w = w2_r[t];
        const T g0 = hp[1 * d_h_ld + c];
        const T g1 = hp[2 * d_h_ld + c];
        const T g2 = hp[3 * d_h_ld + c];
        const T g3 = hp[4 * d_h_ld + c];
        const T g4 = hp[5 * d_h_ld + c];
        const T g5 = hp[6 * d_h_ld + c];
        const T hl = hp[7 * d_h_ld + c];
        const T gn2 = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 + g4 * g4 + g5 * g5;
        const T wd1 = w * d1;
        zv = jf_fma(w, tv, zv);
        zg0 = jf_fma(wd1, g0, zg0);
        zg1 = jf_fma(wd1, g1, zg1);
        zg2 = jf_fma(wd1, g2, zg2);
        zg3 = jf_fma(wd1, g3, zg3);
        zg4 = jf_fma(wd1, g4, zg4);
        zg5 = jf_fma(wd1, g5, zg5);
        zl = jf_fma(w, jf_fma(d1, hl, d2 * gn2), zl);
      }
    } else {
      for (std::size_t c = static_cast<std::size_t>(sub_lane); c < d_h; c += 16) {
        const T hv = hp[0 * d_h_ld + c] + b1[c];
        const T tv = jf_tanh(hv);
        const T d1 = T(1) - tv * tv;
        const T d2 = T(-2) * tv * d1;
        const T w = w2[c];
        const T g0 = hp[1 * d_h_ld + c];
        const T g1 = hp[2 * d_h_ld + c];
        const T g2 = hp[3 * d_h_ld + c];
        const T g3 = hp[4 * d_h_ld + c];
        const T g4 = hp[5 * d_h_ld + c];
        const T g5 = hp[6 * d_h_ld + c];
        const T hl = hp[7 * d_h_ld + c];
        const T gn2 = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 + g4 * g4 + g5 * g5;
        const T wd1 = w * d1;
        zv = jf_fma(w, tv, zv);
        zg0 = jf_fma(wd1, g0, zg0);
        zg1 = jf_fma(wd1, g1, zg1);
        zg2 = jf_fma(wd1, g2, zg2);
        zg3 = jf_fma(wd1, g3, zg3);
        zg4 = jf_fma(wd1, g4, zg4);
        zg5 = jf_fma(wd1, g5, zg5);
        zl = jf_fma(w, jf_fma(d1, hl, d2 * gn2), zl);
      }
    }

    zv = halfwarp_sum_jf<T>(zv, hw_mask);
    zg0 = halfwarp_sum_jf<T>(zg0, hw_mask);
    zg1 = halfwarp_sum_jf<T>(zg1, hw_mask);
    zg2 = halfwarp_sum_jf<T>(zg2, hw_mask);
    zg3 = halfwarp_sum_jf<T>(zg3, hw_mask);
    zg4 = halfwarp_sum_jf<T>(zg4, hw_mask);
    zg5 = halfwarp_sum_jf<T>(zg5, hw_mask);
    zl = halfwarp_sum_jf<T>(zl, hw_mask);

    if (sub_lane == 0) {
      const std::size_t up = up0 + u_loc;
      std::size_t i = 0, j = 0;
      nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);
      const T* ri = R_src + i * 3;
      const T* rj = R_src + j * 3;
      const T v[3] = {rj[0] - ri[0], rj[1] - ri[1], rj[2] - ri[2]};
      const T u_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      const auto radial = damping.eval(scale, u_sq);
      const T gd = radial.value;
      const T g1 = radial.first;
      const T g2 = radial.second;

      T du_i[3], du_j[3];
      T du_lap = T(0), du_sq = T(0);
      if constexpr (!HasMetric) {
        du_i[0] = T(-2) * v[0];
        du_i[1] = T(-2) * v[1];
        du_i[2] = T(-2) * v[2];
        du_j[0] = T(2) * v[0];
        du_j[1] = T(2) * v[1];
        du_j[2] = T(2) * v[2];
        du_lap = T(12);
        du_sq = T(8) * u_sq;
      } else {
        T Ji[3][3], Jj[3][3];
        get_pair_jac_jf_dev<T>(b, i, j, ne, d_metric_c, Ji, Jj);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T gi = T(0), gj = T(0);
#pragma unroll
          for (int a = 0; a < 3; ++a) {
            gi = jf_fma(v[a], Ji[c][a], gi);
            gj = jf_fma(v[a], Jj[c][a], gj);
            du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
          }
          du_i[c] = T(2) * gi;
          du_j[c] = T(2) * gj;
          du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
        }
      }
      const T g_lap = jf_fma(g1, du_lap, g2 * du_sq);

      const T tv = jf_tanh(zv);
      const T t1 = T(1) - tv * tv;
      const T t2 = T(-2) * tv * t1;
      const T zji[3] = {zg0, zg1, zg2};
      const T zjj[3] = {zg3, zg4, zg5};

      T z_g2 = T(0), g_t_dot = T(0);
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T gji = g1 * du_i[c];
        const T gjj = g1 * du_j[c];
        const T tji = t1 * zji[c];
        const T tjj = t1 * zjj[c];
        z_g2 += zji[c] * zji[c] + zjj[c] * zjj[c];
        g_t_dot += gji * tji + gjj * tjj;
        if (need_grad) {
          const T di = gji * tv + gd * tji;
          const T dj = gjj * tv + gd * tjj;
          if (use_buf) {
            jf_atomic_add(&grad_smem[i * 3 + static_cast<std::size_t>(c)], di);
            jf_atomic_add(&grad_smem[j * 3 + static_cast<std::size_t>(c)], dj);
          } else {
            jf_atomic_add(&grad_r_io[b * D + i * 3 + static_cast<std::size_t>(c)], di);
            jf_atomic_add(&grad_r_io[b * D + j * 3 + static_cast<std::size_t>(c)], dj);
          }
        }
      }
      const T t_lap = jf_fma(t1, zl, t2 * z_g2);
      j_val_d += static_cast<double>(gd * tv);
      j_lap_d += static_cast<double>(g_lap * tv + gd * t_lap + T(2) * g_t_dot);
    }
  }

  if (sub_lane == 0) {
    s_val[hw_id] = j_val_d;
    s_lap[hw_id] = j_lap_d;
  }
  __syncthreads();

  if (tid == 0) {
    double tot_v = 0.0, tot_l = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot_v += s_val[w];
      tot_l += s_lap[w];
    }
    if (single_full_walker_cta) {
      if (log_abs_io != nullptr) {
        log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) + tot_v);
      }
      if (lap_r_io != nullptr) {
        lap_r_io[b] = static_cast<T>(static_cast<double>(lap_r_io[b]) + tot_l);
      }
    } else {
      if (log_abs_io != nullptr && tot_v != 0.0) {
        jf_atomic_add(&log_abs_io[b], static_cast<T>(tot_v));
      }
      if (lap_r_io != nullptr && tot_l != 0.0) {
        jf_atomic_add(&lap_r_io[b], static_cast<T>(tot_l));
      }
    }
  }

  if (use_buf) {
    T* gr_b = grad_r_io + b * D;
    if (single_full_walker_cta) {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        gr_b[d] = static_cast<T>(static_cast<double>(gr_b[d]) + static_cast<double>(grad_smem[d]));
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        const T gv = grad_smem[d];
        if (gv != T(0))
          jf_atomic_add(&gr_b[d], gv);
      }
    }
  }
}

// =============================================================================
// 3. Unordered-Pair (`U = N*(N-1)/2`) VJP & Exact Analytical Diagonal Rank-1 KFAC Kernels
// =============================================================================

// Half-warp (`16`-lane, 8 pairs/CTA) specialized fused Neural Pair Jastrow Jet for `d_u == 16, d_h == 48`:
// 1. 100% lane utilization (`sub_lane = 0..15` maps 1:1 to `16` RBFs, `d_u = 16`, and `3 x 16 = 48` hidden cols!)
// 2. ZERO `s_rbf`/`s_usq` SMEM traffic: RBF & `u_sq` jets live in registers and broadcast via half-warp `__shfl_sync`!
// 3. In FP32, computes all `t = 0, 1, 2` columns simultaneously -> 3x fewer shuffles & ZERO idle lanes!
template <typename T, bool HasMetric = true, bool CoreRbf = false>
__global__ __launch_bounds__(128) void nj_fused_hw16_u16_h48_jet_accum_kernel(std::size_t b0,
                                                                              std::size_t b_sub,
                                                                              std::size_t ne,
                                                                              std::size_t n_upairs,
                                                                              T scale,
                                                                              net::PairDamping<T> damping,
                                                                              const T* __restrict__ d_R_c,
                                                                              const T* __restrict__ d_spins,
                                                                              const T* __restrict__ d_metric_c,
                                                                              ConstDeviceJetView<T> u_5p,
                                                                              ConstDeviceJetView<T> us_5p,
                                                                              const T* __restrict__ w1,
                                                                              const T* __restrict__ b1,
                                                                              const T* __restrict__ w2,
                                                                              T* __restrict__ log_abs_io,
                                                                              T* __restrict__ grad_r_io,
                                                                              T* __restrict__ lap_r_io,
                                                                              bool single_full_walker_cta) {
  const std::size_t b_loc = static_cast<std::size_t>(blockIdx.y);
  if (b_loc >= b_sub || n_upairs == 0)
    return;
  const std::size_t b = b0 + b_loc;

  const int tid = static_cast<int>(threadIdx.x);
  const int hw_id = tid >> 4;
  const int sub_lane = tid & 15;
  const int hw_base = tid & 16;
  const unsigned int hw_mask = hw_base ? 0xffff0000u : 0x0000ffffu;
  const std::size_t D = 3 * ne;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.x);
  const bool need_grad = (grad_r_io != nullptr);

  extern __shared__ unsigned char nj_hw_smem_raw[];
  T* smem = reinterpret_cast<T*>(nj_hw_smem_raw);
  T* s_w1_rbf = smem;                                                 // 32 * 48 = 1536
  T* s_w1_sq = s_w1_rbf + 32 * 48;                                    // 16 * 48 = 768
  T* s_hw = s_w1_sq + 16 * 48;                                        // 8 * 11 * 16 = 1408 (FP32 broadcast buffer)
  T* r_smem = s_hw + (std::is_same_v<T, float> ? (8 * 11 * 16) : 0);  // D
  T* s_spins = r_smem + D;                                            // ne
  T* grad_smem = s_spins + ne;                                        // D (if need_grad)
  __shared__ double s_val[8];
  __shared__ double s_lap[8];

  const T* w1_sq_src = w1 + (32 + 16) * 48;
  for (int idx = tid; idx < 32 * 48; idx += 128)
    s_w1_rbf[idx] = __ldg(w1 + idx);
  for (int idx = tid; idx < 16 * 48; idx += 128)
    s_w1_sq[idx] = __ldg(w1_sq_src + idx);
  const T* R_b = d_R_c + b * D;
  for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
    r_smem[d] = __ldg(R_b + d);
    if (need_grad)
      grad_smem[d] = T(0);
  }
  for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) {
    s_spins[e] = __ldg(d_spins + e);
  }
  __syncthreads();

  T b1_r[3], w2_r[3];
  if constexpr (std::is_same_v<T, float>) {
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      b1_r[t] = __ldg(b1 + t * 16 + sub_lane);
      w2_r[t] = __ldg(w2 + t * 16 + sub_lane);
    }
  }

  const T* u_b_base = u_5p.val_ptr(b);
  const std::size_t u_pl_stride = ne * 16;
  const T* us_b_base = us_5p.val_ptr(b);
  const std::size_t us_pl_stride = ne * 48;

  double j_val_d = 0.0;
  double j_lap_d = 0.0;
  const std::size_t pair_start = pb * 8 + static_cast<std::size_t>(hw_id);
  const std::size_t pair_stride = n_pb * 8;

  for (std::size_t up = pair_start; up < n_upairs; up += pair_stride) {
    std::size_t i = 0, j = 0;
    nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);

    const T* ri = r_smem + i * 3;
    const T* rj = r_smem + j * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;

    T du_i[3], du_j[3];
    T du_lap = T(0), du_sq = T(0);
    if constexpr (!HasMetric) {
      du_i[0] = T(-2) * vx;
      du_i[1] = T(-2) * vy;
      du_i[2] = T(-2) * vz;
      du_j[0] = T(2) * vx;
      du_j[1] = T(2) * vy;
      du_j[2] = T(2) * vz;
      du_lap = T(12);
      du_sq = T(8) * u_sq;
    } else {
      T Ji[3][3], Jj[3][3];
      get_pair_jac_jf_dev<T>(b, i, j, ne, d_metric_c, Ji, Jj);
      const T v[3] = {vx, vy, vz};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T gi = T(0), gj = T(0);
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          gi = jf_fma(v[a], Ji[c][a], gi);
          gj = jf_fma(v[a], Jj[c][a], gj);
          du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
        }
        du_i[c] = T(2) * gi;
        du_j[c] = T(2) * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }
    }

    T rbf_v = T(0), rbf_d1 = T(0), rbf_d2 = T(0);
    eval_rbf_single_jf_dev<T, CoreRbf>(sub_lane, u_sq, rbf_v, &rbf_d1, &rbf_d2);

    const std::size_t io = i * 16 + static_cast<std::size_t>(sub_lane);
    const std::size_t jo = j * 16 + static_cast<std::size_t>(sub_lane);
    const T diff = __ldg(u_b_base + io) - __ldg(u_b_base + jo);
    const T gi0 = __ldg(u_b_base + u_pl_stride + io), gj0 = __ldg(u_b_base + u_pl_stride + jo);
    const T gi1 = __ldg(u_b_base + 2 * u_pl_stride + io), gj1 = __ldg(u_b_base + 2 * u_pl_stride + jo);
    const T gi2 = __ldg(u_b_base + 3 * u_pl_stride + io), gj2 = __ldg(u_b_base + 3 * u_pl_stride + jo);
    const T g2 = gi0 * gi0 + gj0 * gj0 + gi1 * gi1 + gj1 * gj1 + gi2 * gi2 + gj2 * gj2;
    const T usq0 = T(0.5) * diff * diff;
    const T usq1 = diff * gi0;
    const T usq2 = diff * gi1;
    const T usq3 = diff * gi2;
    const T usq4 = -diff * gj0;
    const T usq5 = -diff * gj1;
    const T usq6 = -diff * gj2;
    const T usq7 = jf_fma(diff, __ldg(u_b_base + 4 * u_pl_stride + io) - __ldg(u_b_base + 4 * u_pl_stride + jo), g2);

    const int rbf_off = (s_spins[i] * s_spins[j] > T(0)) ? 0 : 16;
    const T* wr_base = s_w1_rbf + rbf_off * 48 + sub_lane;
    const T* wq_base = s_w1_sq + sub_lane;
    T zv = T(0), zg0 = T(0), zg1 = T(0), zg2 = T(0), zg3 = T(0), zg4 = T(0), zg5 = T(0), zl = T(0);

    if constexpr (std::is_same_v<T, float>) {
      float* hw_buf = reinterpret_cast<float*>(s_hw) + hw_id * (11 * 16);
      hw_buf[0 * 16 + sub_lane] = rbf_v;
      hw_buf[1 * 16 + sub_lane] = rbf_d1;
      hw_buf[2 * 16 + sub_lane] = rbf_d2;
      hw_buf[3 * 16 + sub_lane] = usq0;
      hw_buf[4 * 16 + sub_lane] = usq1;
      hw_buf[5 * 16 + sub_lane] = usq2;
      hw_buf[6 * 16 + sub_lane] = usq3;
      hw_buf[7 * 16 + sub_lane] = usq4;
      hw_buf[8 * 16 + sub_lane] = usq5;
      hw_buf[9 * 16 + sub_lane] = usq6;
      hw_buf[10 * 16 + sub_lane] = usq7;
      __syncwarp(hw_mask);

      T hv[3], g0[3], g1[3], g2a[3], g3[3], g4[3], g5[3], hl[3];
      T rv[3] = {T(0), T(0), T(0)};
      T rd1[3] = {T(0), T(0), T(0)};
      T rd2[3] = {T(0), T(0), T(0)};
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const std::size_t c = static_cast<std::size_t>(t * 16 + sub_lane);
        const std::size_t iho = i * 48 + c;
        const std::size_t jho = j * 48 + c;
        hv[t] = b1_r[t] + __ldg(us_b_base + iho) + __ldg(us_b_base + jho);
        g0[t] = __ldg(us_b_base + us_pl_stride + iho);
        g1[t] = __ldg(us_b_base + 2 * us_pl_stride + iho);
        g2a[t] = __ldg(us_b_base + 3 * us_pl_stride + iho);
        g3[t] = __ldg(us_b_base + us_pl_stride + jho);
        g4[t] = __ldg(us_b_base + 2 * us_pl_stride + jho);
        g5[t] = __ldg(us_b_base + 3 * us_pl_stride + jho);
        hl[t] = __ldg(us_b_base + 4 * us_pl_stride + iho) + __ldg(us_b_base + 4 * us_pl_stride + jho);
      }
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const T rvk = hw_buf[0 * 16 + k];
        const T rd1k = hw_buf[1 * 16 + k];
        const T rd2k = hw_buf[2 * 16 + k];
        const T* wrk = wr_base + k * 48;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          const T w = wrk[t * 16];
          rv[t] = jf_fma(rvk, w, rv[t]);
          rd1[t] = jf_fma(rd1k, w, rd1[t]);
          rd2[t] = jf_fma(rd2k, w, rd2[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        hv[t] += rv[t];
        g0[t] = jf_fma(du_i[0], rd1[t], g0[t]);
        g1[t] = jf_fma(du_i[1], rd1[t], g1[t]);
        g2a[t] = jf_fma(du_i[2], rd1[t], g2a[t]);
        g3[t] = jf_fma(du_j[0], rd1[t], g3[t]);
        g4[t] = jf_fma(du_j[1], rd1[t], g4[t]);
        g5[t] = jf_fma(du_j[2], rd1[t], g5[t]);
        hl[t] = jf_fma(du_lap, rd1[t], jf_fma(du_sq, rd2[t], hl[t]));
      }
#pragma unroll
      for (int uc = 0; uc < 16; ++uc) {
        const T q0 = hw_buf[3 * 16 + uc];
        const T q1 = hw_buf[4 * 16 + uc];
        const T q2 = hw_buf[5 * 16 + uc];
        const T q3 = hw_buf[6 * 16 + uc];
        const T q4 = hw_buf[7 * 16 + uc];
        const T q5 = hw_buf[8 * 16 + uc];
        const T q6 = hw_buf[9 * 16 + uc];
        const T q7 = hw_buf[10 * 16 + uc];
        const T* wqu = wq_base + uc * 48;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          const T w = wqu[t * 16];
          hv[t] = jf_fma(q0, w, hv[t]);
          g0[t] = jf_fma(q1, w, g0[t]);
          g1[t] = jf_fma(q2, w, g1[t]);
          g2a[t] = jf_fma(q3, w, g2a[t]);
          g3[t] = jf_fma(q4, w, g3[t]);
          g4[t] = jf_fma(q5, w, g4[t]);
          g5[t] = jf_fma(q6, w, g5[t]);
          hl[t] = jf_fma(q7, w, hl[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const T tv = jf_tanh(hv[t]);
        const T d1 = T(1) - tv * tv;
        const T d2 = T(-2) * tv * d1;
        const T w = w2_r[t];
        const T gn2 = g0[t] * g0[t] + g1[t] * g1[t] + g2a[t] * g2a[t] + g3[t] * g3[t] + g4[t] * g4[t] + g5[t] * g5[t];
        const T wd1 = w * d1;
        zv = jf_fma(w, tv, zv);
        zg0 = jf_fma(wd1, g0[t], zg0);
        zg1 = jf_fma(wd1, g1[t], zg1);
        zg2 = jf_fma(wd1, g2a[t], zg2);
        zg3 = jf_fma(wd1, g3[t], zg3);
        zg4 = jf_fma(wd1, g4[t], zg4);
        zg5 = jf_fma(wd1, g5[t], zg5);
        zl = jf_fma(w, jf_fma(d1, hl[t], d2 * gn2), zl);
      }
    } else {
#pragma unroll 1
      for (int t = 0; t < 3; ++t) {
        const std::size_t c = static_cast<std::size_t>(t * 16 + sub_lane);
        const std::size_t iho = i * 48 + c;
        const std::size_t jho = j * 48 + c;
        T hv = __ldg(b1 + c) + __ldg(us_b_base + iho) + __ldg(us_b_base + jho);
        T g0 = __ldg(us_b_base + us_pl_stride + iho);
        T g1 = __ldg(us_b_base + 2 * us_pl_stride + iho);
        T g2a = __ldg(us_b_base + 3 * us_pl_stride + iho);
        T g3 = __ldg(us_b_base + us_pl_stride + jho);
        T g4 = __ldg(us_b_base + 2 * us_pl_stride + jho);
        T g5 = __ldg(us_b_base + 3 * us_pl_stride + jho);
        T hl = __ldg(us_b_base + 4 * us_pl_stride + iho) + __ldg(us_b_base + 4 * us_pl_stride + jho);

        T rv = T(0), rd1 = T(0), rd2 = T(0);
        const T* wr = wr_base + t * 16;
#pragma unroll 4
        for (int k = 0; k < 16; ++k) {
          const int src = hw_base + k;
          const T w = wr[k * 48];
          rv = jf_fma(__shfl_sync(hw_mask, rbf_v, src), w, rv);
          rd1 = jf_fma(__shfl_sync(hw_mask, rbf_d1, src), w, rd1);
          rd2 = jf_fma(__shfl_sync(hw_mask, rbf_d2, src), w, rd2);
        }
        hv += rv;
        g0 = jf_fma(du_i[0], rd1, g0);
        g1 = jf_fma(du_i[1], rd1, g1);
        g2a = jf_fma(du_i[2], rd1, g2a);
        g3 = jf_fma(du_j[0], rd1, g3);
        g4 = jf_fma(du_j[1], rd1, g4);
        g5 = jf_fma(du_j[2], rd1, g5);
        hl = jf_fma(du_lap, rd1, jf_fma(du_sq, rd2, hl));

        const T* wq = wq_base + t * 16;
#pragma unroll 4
        for (int uc = 0; uc < 16; ++uc) {
          const int src = hw_base + uc;
          const T w = wq[uc * 48];
          hv = jf_fma(__shfl_sync(hw_mask, usq0, src), w, hv);
          g0 = jf_fma(__shfl_sync(hw_mask, usq1, src), w, g0);
          g1 = jf_fma(__shfl_sync(hw_mask, usq2, src), w, g1);
          g2a = jf_fma(__shfl_sync(hw_mask, usq3, src), w, g2a);
          g3 = jf_fma(__shfl_sync(hw_mask, usq4, src), w, g3);
          g4 = jf_fma(__shfl_sync(hw_mask, usq5, src), w, g4);
          g5 = jf_fma(__shfl_sync(hw_mask, usq6, src), w, g5);
          hl = jf_fma(__shfl_sync(hw_mask, usq7, src), w, hl);
        }

        const T tv = jf_tanh(hv);
        const T d1 = T(1) - tv * tv;
        const T d2 = T(-2) * tv * d1;
        const T w = __ldg(w2 + c);
        const T gn2 = g0 * g0 + g1 * g1 + g2a * g2a + g3 * g3 + g4 * g4 + g5 * g5;
        const T wd1 = w * d1;
        zv = jf_fma(w, tv, zv);
        zg0 = jf_fma(wd1, g0, zg0);
        zg1 = jf_fma(wd1, g1, zg1);
        zg2 = jf_fma(wd1, g2a, zg2);
        zg3 = jf_fma(wd1, g3, zg3);
        zg4 = jf_fma(wd1, g4, zg4);
        zg5 = jf_fma(wd1, g5, zg5);
        zl = jf_fma(w, jf_fma(d1, hl, d2 * gn2), zl);
      }
    }

    zv = halfwarp_sum_jf<T>(zv, hw_mask);
    zg0 = halfwarp_sum_jf<T>(zg0, hw_mask);
    zg1 = halfwarp_sum_jf<T>(zg1, hw_mask);
    zg2 = halfwarp_sum_jf<T>(zg2, hw_mask);
    zg3 = halfwarp_sum_jf<T>(zg3, hw_mask);
    zg4 = halfwarp_sum_jf<T>(zg4, hw_mask);
    zg5 = halfwarp_sum_jf<T>(zg5, hw_mask);
    zl = halfwarp_sum_jf<T>(zl, hw_mask);

    if (sub_lane == 0) {
      const auto radial = damping.eval(scale, u_sq);
      const T gd = radial.value;
      const T g1 = radial.first;
      const T g2 = radial.second;
      const T g_lap = jf_fma(g1, du_lap, g2 * du_sq);

      const T tv = jf_tanh(zv);
      const T t1 = T(1) - tv * tv;
      const T t2 = T(-2) * tv * t1;
      const T zji[3] = {zg0, zg1, zg2};
      const T zjj[3] = {zg3, zg4, zg5};

      T z_g2 = T(0), g_t_dot = T(0);
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T gji = g1 * du_i[c];
        const T gjj = g1 * du_j[c];
        const T tji = t1 * zji[c];
        const T tjj = t1 * zjj[c];
        z_g2 += zji[c] * zji[c] + zjj[c] * zjj[c];
        g_t_dot += gji * tji + gjj * tjj;
        if (need_grad) {
          const T di = gji * tv + gd * tji;
          const T dj = gjj * tv + gd * tjj;
          jf_atomic_add(&grad_smem[i * 3 + static_cast<std::size_t>(c)], di);
          jf_atomic_add(&grad_smem[j * 3 + static_cast<std::size_t>(c)], dj);
        }
      }
      const T t_lap = jf_fma(t1, zl, t2 * z_g2);
      j_val_d += static_cast<double>(gd * tv);
      j_lap_d += static_cast<double>(g_lap * tv + gd * t_lap + T(2) * g_t_dot);
    }
  }

  if (sub_lane == 0) {
    s_val[hw_id] = j_val_d;
    s_lap[hw_id] = j_lap_d;
  }
  __syncthreads();

  if (tid == 0) {
    double tot_v = 0.0, tot_l = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot_v += s_val[w];
      tot_l += s_lap[w];
    }
    if (single_full_walker_cta) {
      if (log_abs_io != nullptr) {
        log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) + tot_v);
      }
      if (lap_r_io != nullptr) {
        lap_r_io[b] = static_cast<T>(static_cast<double>(lap_r_io[b]) + tot_l);
      }
    } else {
      if (log_abs_io != nullptr && tot_v != 0.0) {
        jf_atomic_add(&log_abs_io[b], static_cast<T>(tot_v));
      }
      if (lap_r_io != nullptr && tot_l != 0.0) {
        jf_atomic_add(&lap_r_io[b], static_cast<T>(tot_l));
      }
    }
  }

  if (need_grad) {
    T* gr_b = grad_r_io + b * D;
    if (single_full_walker_cta) {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        gr_b[d] = static_cast<T>(static_cast<double>(gr_b[d]) + static_cast<double>(grad_smem[d]));
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        const T gv = grad_smem[d];
        if (gv != T(0))
          jf_atomic_add(&gr_b[d], gv);
      }
    }
  }
}

// Single-kernel factorized Neural Pair Jastrow Jet (`d_u <= 32, d_h <= 64`):
// Exploits: (1) 3-sum spin-selected RBF (`16` non-zero cols), (2) `O(N)` pre-projected `us_5p = 0.5*u_5p @ W1_sum`,
// (3) SMEM-cached `W1_rbf`, `W1_sq`, `b1`, `w2`, `R`, `spins`, `grad_smem` -> ZERO `pctx_tile` / `h_tile` DRAM traffic!
template <typename T, bool HasMetric = true, bool CoreRbf = false>
__global__ __launch_bounds__(128) void nj_fused_full_jet_accum_kernel(std::size_t b0,
                                                                      std::size_t b_sub,
                                                                      std::size_t ne,
                                                                      std::size_t n_upairs,
                                                                      std::size_t d_u,
                                                                      std::size_t d_h,
                                                                      T scale,
                                                                      net::PairDamping<T> damping,
                                                                      const T* __restrict__ d_R_c,
                                                                      const T* __restrict__ d_spins,
                                                                      const T* __restrict__ d_metric_c,
                                                                      ConstDeviceJetView<T> u_5p,
                                                                      ConstDeviceJetView<T> us_5p,
                                                                      const T* __restrict__ w1,
                                                                      const T* __restrict__ b1,
                                                                      const T* __restrict__ w2,
                                                                      T* __restrict__ log_abs_io,
                                                                      T* __restrict__ grad_r_io,
                                                                      T* __restrict__ lap_r_io,
                                                                      bool single_full_walker_cta) {
  const std::size_t b_loc = static_cast<std::size_t>(blockIdx.y);
  if (b_loc >= b_sub || n_upairs == 0)
    return;
  const std::size_t b = b0 + b_loc;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t D = 3 * ne;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.x);
  const bool need_grad = (grad_r_io != nullptr);

  extern __shared__ unsigned char nj_fused_smem_raw[];
  T* smem = reinterpret_cast<T*>(nj_fused_smem_raw);
  T* s_w1_rbf = smem;                          // 32 * d_h
  T* s_w1_sq = s_w1_rbf + kPairFeatDim * d_h;  // d_u * d_h
  T* s_b1 = s_w1_sq + d_u * d_h;               // d_h
  T* s_w2 = s_b1 + d_h;                        // d_h
  T* s_rbf = s_w2 + d_h;                       // 4 * 3 * 16
  T* s_usq = s_rbf + 4 * 3 * 16;               // 4 * 8 * d_u
  T* r_smem = s_usq + 4 * 8 * d_u;             // D
  T* s_spins = r_smem + D;                     // ne
  T* grad_smem = s_spins + ne;                 // D (if need_grad)
  __shared__ double s_val[4];
  __shared__ double s_lap[4];

  const T* w1_sq_src = w1 + (kPairFeatDim + d_u) * d_h;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < kPairFeatDim * d_h; idx += 128) {
    s_w1_rbf[idx] = __ldg(w1 + idx);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < d_u * d_h; idx += 128) {
    s_w1_sq[idx] = __ldg(w1_sq_src + idx);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < d_h; idx += 128) {
    s_b1[idx] = __ldg(b1 + idx);
    s_w2[idx] = __ldg(w2 + idx);
  }
  const T* R_b = d_R_c + b * D;
  for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
    r_smem[d] = __ldg(R_b + d);
    if (need_grad)
      grad_smem[d] = T(0);
  }
  for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) {
    s_spins[e] = __ldg(d_spins + e);
  }
  __syncthreads();

  T* my_rbf = s_rbf + static_cast<std::size_t>(wid) * (3 * 16);
  T* my_usq = s_usq + static_cast<std::size_t>(wid) * (8 * d_u);

  const T* u_val_b = u_5p.val_ptr(b);
  const T* u_g0_b = u_5p.grad_ptr(b, 0);
  const T* u_g1_b = u_5p.grad_ptr(b, 1);
  const T* u_g2_b = u_5p.grad_ptr(b, 2);
  const T* u_lap_b = u_5p.lap_ptr(b);

  const T* us_val_b = us_5p.val_ptr(b);
  const T* us_g0_b = us_5p.grad_ptr(b, 0);
  const T* us_g1_b = us_5p.grad_ptr(b, 1);
  const T* us_g2_b = us_5p.grad_ptr(b, 2);
  const T* us_lap_b = us_5p.lap_ptr(b);

  double j_val_d = 0.0;
  double j_lap_d = 0.0;
  const std::size_t pair_start = pb * 4 + static_cast<std::size_t>(wid);
  const std::size_t pair_stride = n_pb * 4;

  for (std::size_t up = pair_start; up < n_upairs; up += pair_stride) {
    std::size_t i = 0, j = 0;
    nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);

    const T* ri = r_smem + i * 3;
    const T* rj = r_smem + j * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;

    T du_i[3], du_j[3];
    T du_lap = T(0), du_sq = T(0);
    if constexpr (!HasMetric) {
      du_i[0] = T(-2) * vx;
      du_i[1] = T(-2) * vy;
      du_i[2] = T(-2) * vz;
      du_j[0] = T(2) * vx;
      du_j[1] = T(2) * vy;
      du_j[2] = T(2) * vz;
      du_lap = T(12);
      du_sq = T(8) * u_sq;
    } else {
      T Ji[3][3], Jj[3][3];
      get_pair_jac_jf_dev<T>(b, i, j, ne, d_metric_c, Ji, Jj);
      const T v[3] = {vx, vy, vz};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T gi = T(0), gj = T(0);
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          gi = jf_fma(v[a], Ji[c][a], gi);
          gj = jf_fma(v[a], Jj[c][a], gj);
          du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
        }
        du_i[c] = T(2) * gi;
        du_j[c] = T(2) * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }
    }

    if (lane < 16) {
      T val = T(0), d1 = T(0), d2 = T(0);
      eval_rbf_single_jf_dev<T, CoreRbf>(lane, u_sq, val, &d1, &d2);
      my_rbf[0 * 16 + lane] = val;
      my_rbf[1 * 16 + lane] = d1;
      my_rbf[2 * 16 + lane] = d2;
    }

    if (static_cast<std::size_t>(lane) < d_u) {
      const std::size_t io = i * d_u + static_cast<std::size_t>(lane);
      const std::size_t jo = j * d_u + static_cast<std::size_t>(lane);
      const T diff = __ldg(u_val_b + io) - __ldg(u_val_b + jo);
      const T gi0 = __ldg(u_g0_b + io), gj0 = __ldg(u_g0_b + jo);
      const T gi1 = __ldg(u_g1_b + io), gj1 = __ldg(u_g1_b + jo);
      const T gi2 = __ldg(u_g2_b + io), gj2 = __ldg(u_g2_b + jo);
      const T g2 = gi0 * gi0 + gj0 * gj0 + gi1 * gi1 + gj1 * gj1 + gi2 * gi2 + gj2 * gj2;
      my_usq[0 * d_u + static_cast<std::size_t>(lane)] = T(0.5) * diff * diff;
      my_usq[1 * d_u + static_cast<std::size_t>(lane)] = diff * gi0;
      my_usq[2 * d_u + static_cast<std::size_t>(lane)] = diff * gi1;
      my_usq[3 * d_u + static_cast<std::size_t>(lane)] = diff * gi2;
      my_usq[4 * d_u + static_cast<std::size_t>(lane)] = -diff * gj0;
      my_usq[5 * d_u + static_cast<std::size_t>(lane)] = -diff * gj1;
      my_usq[6 * d_u + static_cast<std::size_t>(lane)] = -diff * gj2;
      my_usq[7 * d_u + static_cast<std::size_t>(lane)] = jf_fma(diff, __ldg(u_lap_b + io) - __ldg(u_lap_b + jo), g2);
    }
    __syncwarp();

    const std::size_t rbf_off = (s_spins[i] * s_spins[j] > T(0)) ? 0 : kNumRbfPerSpin;
    T zv = T(0), zg0 = T(0), zg1 = T(0), zg2 = T(0), zg3 = T(0), zg4 = T(0), zg5 = T(0), zl = T(0);

    for (std::size_t c = static_cast<std::size_t>(lane); c < d_h; c += 32) {
      const std::size_t iho = i * d_h + c;
      const std::size_t jho = j * d_h + c;
      T hv = s_b1[c] + __ldg(us_val_b + iho) + __ldg(us_val_b + jho);
      T g0 = __ldg(us_g0_b + iho);
      T g1 = __ldg(us_g1_b + iho);
      T g2 = __ldg(us_g2_b + iho);
      T g3 = __ldg(us_g0_b + jho);
      T g4 = __ldg(us_g1_b + jho);
      T g5 = __ldg(us_g2_b + jho);
      T hl = __ldg(us_lap_b + iho) + __ldg(us_lap_b + jho);

      T rv = T(0), rd1 = T(0), rd2 = T(0);
      const T* wr = s_w1_rbf + rbf_off * d_h + c;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const T w = wr[static_cast<std::size_t>(k) * d_h];
        rv = jf_fma(my_rbf[0 * 16 + k], w, rv);
        rd1 = jf_fma(my_rbf[1 * 16 + k], w, rd1);
        rd2 = jf_fma(my_rbf[2 * 16 + k], w, rd2);
      }
      hv += rv;
      g0 = jf_fma(du_i[0], rd1, g0);
      g1 = jf_fma(du_i[1], rd1, g1);
      g2 = jf_fma(du_i[2], rd1, g2);
      g3 = jf_fma(du_j[0], rd1, g3);
      g4 = jf_fma(du_j[1], rd1, g4);
      g5 = jf_fma(du_j[2], rd1, g5);
      hl = jf_fma(du_lap, rd1, jf_fma(du_sq, rd2, hl));

      const T* wq = s_w1_sq + c;
      for (std::size_t uc = 0; uc < d_u; ++uc) {
        const T w = wq[uc * d_h];
        hv = jf_fma(my_usq[0 * d_u + uc], w, hv);
        g0 = jf_fma(my_usq[1 * d_u + uc], w, g0);
        g1 = jf_fma(my_usq[2 * d_u + uc], w, g1);
        g2 = jf_fma(my_usq[3 * d_u + uc], w, g2);
        g3 = jf_fma(my_usq[4 * d_u + uc], w, g3);
        g4 = jf_fma(my_usq[5 * d_u + uc], w, g4);
        g5 = jf_fma(my_usq[6 * d_u + uc], w, g5);
        hl = jf_fma(my_usq[7 * d_u + uc], w, hl);
      }

      const T tv = jf_tanh(hv);
      const T d1 = T(1) - tv * tv;
      const T d2 = T(-2) * tv * d1;
      const T w = s_w2[c];
      const T gn2 = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 + g4 * g4 + g5 * g5;
      const T wd1 = w * d1;
      zv = jf_fma(w, tv, zv);
      zg0 = jf_fma(wd1, g0, zg0);
      zg1 = jf_fma(wd1, g1, zg1);
      zg2 = jf_fma(wd1, g2, zg2);
      zg3 = jf_fma(wd1, g3, zg3);
      zg4 = jf_fma(wd1, g4, zg4);
      zg5 = jf_fma(wd1, g5, zg5);
      zl = jf_fma(w, jf_fma(d1, hl, d2 * gn2), zl);
    }

    zv = warp_sum_jf<T>(zv);
    zg0 = warp_sum_jf<T>(zg0);
    zg1 = warp_sum_jf<T>(zg1);
    zg2 = warp_sum_jf<T>(zg2);
    zg3 = warp_sum_jf<T>(zg3);
    zg4 = warp_sum_jf<T>(zg4);
    zg5 = warp_sum_jf<T>(zg5);
    zl = warp_sum_jf<T>(zl);

    if (lane == 0) {
      const auto radial = damping.eval(scale, u_sq);
      const T gd = radial.value;
      const T g1 = radial.first;
      const T g2 = radial.second;
      const T g_lap = jf_fma(g1, du_lap, g2 * du_sq);

      const T tv = jf_tanh(zv);
      const T t1 = T(1) - tv * tv;
      const T t2 = T(-2) * tv * t1;
      const T zji[3] = {zg0, zg1, zg2};
      const T zjj[3] = {zg3, zg4, zg5};

      T z_g2 = T(0), g_t_dot = T(0);
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const T gji = g1 * du_i[c];
        const T gjj = g1 * du_j[c];
        const T tji = t1 * zji[c];
        const T tjj = t1 * zjj[c];
        z_g2 += zji[c] * zji[c] + zjj[c] * zjj[c];
        g_t_dot += gji * tji + gjj * tjj;
        if (need_grad) {
          const T di = gji * tv + gd * tji;
          const T dj = gjj * tv + gd * tjj;
          jf_atomic_add(&grad_smem[i * 3 + static_cast<std::size_t>(c)], di);
          jf_atomic_add(&grad_smem[j * 3 + static_cast<std::size_t>(c)], dj);
        }
      }
      const T t_lap = jf_fma(t1, zl, t2 * z_g2);
      j_val_d += static_cast<double>(gd * tv);
      j_lap_d += static_cast<double>(g_lap * tv + gd * t_lap + T(2) * g_t_dot);
    }
  }

  if (lane == 0) {
    s_val[wid] = j_val_d;
    s_lap[wid] = j_lap_d;
  }
  __syncthreads();

  if (tid == 0) {
    const double tot_v = (s_val[0] + s_val[1]) + (s_val[2] + s_val[3]);
    const double tot_l = (s_lap[0] + s_lap[1]) + (s_lap[2] + s_lap[3]);
    if (single_full_walker_cta) {
      if (log_abs_io != nullptr) {
        log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) + tot_v);
      }
      if (lap_r_io != nullptr) {
        lap_r_io[b] = static_cast<T>(static_cast<double>(lap_r_io[b]) + tot_l);
      }
    } else {
      if (log_abs_io != nullptr && tot_v != 0.0) {
        jf_atomic_add(&log_abs_io[b], static_cast<T>(tot_v));
      }
      if (lap_r_io != nullptr && tot_l != 0.0) {
        jf_atomic_add(&lap_r_io[b], static_cast<T>(tot_l));
      }
    }
  }

  if (need_grad) {
    T* gr_b = grad_r_io + b * D;
    if (single_full_walker_cta) {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        gr_b[d] = static_cast<T>(static_cast<double>(gr_b[d]) + static_cast<double>(grad_smem[d]));
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        const T gv = grad_smem[d];
        if (gv != T(0))
          jf_atomic_add(&gr_b[d], gv);
      }
    }
  }
}

template <typename T, bool CoreRbf = false>
__global__ void build_upair_rbf_primal_fast_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t n_upairs,
                                                   const T* __restrict__ d_R,
                                                   const T* __restrict__ d_spins,
                                                   T* __restrict__ pair_f_u_out,
                                                   T* __restrict__ pair_d1_u_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t up_tot = idx >> 5;
  if (up_tot >= B_c * n_upairs)
    return;
  const int m = static_cast<int>(idx & 31);
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_tot % n_upairs;
  std::size_t i = 0, j = 0;
  nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);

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
  eval_rbf_single_jf_dev<T, CoreRbf>(k, u, val, (pair_d1_u_out != nullptr) ? &d1 : nullptr, nullptr);
  pair_f_u_out[idx] = val;
  if (pair_d1_u_out != nullptr) {
    pair_d1_u_out[up_tot * kNumRbfPerSpin + static_cast<std::size_t>(k)] = d1;
  }
}

template <typename T>
__global__ void build_nj_pctx_upair_primal_fast_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t n_upairs,
                                                       std::size_t d_u,
                                                       const T* __restrict__ pair_f_u,
                                                       const T* __restrict__ u_ctx,
                                                       T* __restrict__ pctx_u_out) {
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
  const std::size_t up = up_tot % n_upairs;
  std::size_t i = 0, j = 0;
  nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);
  if (c < kPairFeatDim + d_u) {
    const std::size_t u_c = c - kPairFeatDim;
    pctx_u_out[idx] = T(0.5) * (u_ctx[(b * ne + i) * d_u + u_c] + u_ctx[(b * ne + j) * d_u + u_c]);
  } else {
    const std::size_t u_c = c - kPairFeatDim - d_u;
    const T diff = u_ctx[(b * ne + i) * d_u + u_c] - u_ctx[(b * ne + j) * d_u + u_c];
    pctx_u_out[idx] = T(0.5) * diff * diff;
  }
}

template <typename T>
__global__ void tanh_bias_jf_kernel(const T* __restrict__ lin,
                                    const T* __restrict__ bias,
                                    T* __restrict__ out,
                                    std::size_t rows,
                                    std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  out[idx] = jf_tanh(lin[idx] + bias[idx % cols]);
}

template <typename T>
__global__ void nj_dpctx_upair_to_du_fast_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_upairs,
                                                 std::size_t d_u,
                                                 const T* __restrict__ u_ctx,
                                                 const T* __restrict__ dpctx_u,
                                                 T* __restrict__ du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u)
    return;
  const std::size_t c = idx % d_u;
  std::size_t rem = idx / d_u;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const T ui = u_ctx[(b * ne + i) * d_u + c];
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i)
      continue;
    const std::size_t a = (i < j) ? i : j;
    const std::size_t b_e = (i < j) ? j : i;
    const std::size_t up = b * n_upairs + nf_attn_fast::upair_index_fast_dev(a, b_e, ne);
    const T uj = u_ctx[(b * ne + j) * d_u + c];
    const T ds = dpctx_u[up * pair_in + kPairFeatDim + c];
    const T dq = dpctx_u[up * pair_in + kPairFeatDim + d_u + c];
    acc = jf_fma(dq, ui - uj, jf_fma(T(0.5), ds, acc));
  }
  du_out[idx] = acc;
}

// Pack `dB[b, i, j, h] + dB[b, j, i, h]` (`0 <= i < j < ne`) into `dB_sym_u[b * n_upairs + up, h]`:
template <typename T>
__global__ void pack_dbias_sym_upair_fast_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_upairs,
                                                 std::size_t H,
                                                 const T* __restrict__ dB_ordered,
                                                 T* __restrict__ dB_sym_u_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_upairs * H)
    return;
  const std::size_t h = idx % H;
  const std::size_t up_tot = idx / H;
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_tot % n_upairs;
  std::size_t i = 0, j = 0;
  nf_attn_fast::unpack_upair_fast_dev(up, ne, i, j);
  const T db_ij = dB_ordered[((b * ne + i) * ne + j) * H + h];
  const T db_ji = dB_ordered[((b * ne + j) * ne + i) * H + h];
  dB_sym_u_out[idx] = db_ij + db_ji;
}

// Analytical rank-1 diagonal KFAC correction for `nj.w2`:
// Adds `diag_scale * tanh(b1) * tanh(b1)^T` (`diag_scale = (B_c * ne) / (B_total * ne^2)`) to `A_w2 [d_h, d_h]`.
template <typename T>
__global__ void add_nj_w2_diag_kfac_A_kernel(const T* __restrict__ b1,
                                             std::size_t d_h,
                                             T diag_scale,
                                             DeviceMatrixView<T> A_w2) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= d_h * d_h)
    return;
  const std::size_t r = idx / d_h;
  const std::size_t c = idx % d_h;
  const T tr = jf_tanh(b1[r]);
  const T tc = jf_tanh(b1[c]);
  A_w2(r, c) += diag_scale * tr * tc;
}

// Analytical bias-border + diagonal KFAC correction for `nj.w1`:
// Off-diagonal pairs give `col_mean[i] = (2 / (B_total * ne^2)) * sum_{r=0}^{B_c*U-1} pctx_u[r, i]`,
// while all `B_c * ne^2` pairs (off-diagonal `2*U` + diagonal `ne` where `pctx(i,i) = 0`) contribute `1`
// to the bias column, so `A_w1(cin, cin) += B_c / B_total = kfac_scale_chunk`!
template <typename T>
__global__ void add_nj_w1_border_and_diag_kfac_A_kernel(const T* __restrict__ col_mean,
                                                        std::size_t cin,
                                                        DeviceMatrixView<T> A_w1,
                                                        T kfac_scale_chunk) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i > cin)
    return;
  if (i == cin) {
    A_w1(cin, cin) += kfac_scale_chunk;
    return;
  }
  const T v = col_mean[i];
  A_w1(i, cin) += v;
  A_w1(cin, i) += v;
}

// Unordered-pair `simple_ee` primal + parameter VJP reading `d_R` directly (eliminates `d_ee` & `d_r_ee`
// `[B_c*ne^2]`!):
template <typename T>
__global__ void eval_simple_jastrow_upair_primal_vjp_kernel(std::size_t B_sub,
                                                            detail::GpuJastrowParams jp,
                                                            const T* __restrict__ params,
                                                            const T* __restrict__ d_R,
                                                            T* __restrict__ j_val_out,
                                                            T* __restrict__ dj_anti_out,
                                                            T* __restrict__ dj_par_out,
                                                            bool use_r_smem) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const int ne = jp.nelec;
  if (b >= B_sub || !jp.enabled || ne < 2)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t ne_sz = static_cast<std::size_t>(ne);
  const std::size_t D = 3 * ne_sz;
  const std::size_t n_upairs = (ne_sz * (ne_sz - 1)) >> 1;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.x);

  extern __shared__ unsigned char sjas_smem_raw[];
  T* r_smem = reinterpret_cast<T*>(sjas_smem_raw);
  __shared__ double s_val[4];
  __shared__ double s_anti[4];
  __shared__ double s_par[4];

  const T* R_b = d_R + b * D;
  if (use_r_smem) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128)
      r_smem[d] = R_b[d];
  }
  __syncthreads();
  const T* R_src = use_r_smem ? r_smem : R_b;

  auto sgn_d = [](double x) -> double { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); };
  const bool is_spatial = (jp.enabled == 2);
  const double raw_iso = is_spatial ? static_cast<double>(params[jp.off_ee_iso]) : 0.0;
  const double raw_anti = is_spatial ? 0.0 : static_cast<double>(params[jp.off_ee_anti]);
  const double raw_par = is_spatial ? 0.0 : static_cast<double>(params[jp.off_ee_par]);
  const double a_iso = fabs(raw_iso);
  const double a_anti = is_spatial ? a_iso : fabs(raw_anti);
  const double a_par = is_spatial ? a_iso : fabs(raw_par);
  const double sgn_iso = sgn_d(raw_iso);
  const double sgn_anti = sgn_d(raw_anti);
  const double sgn_par = sgn_d(raw_par);
  const double c_par = is_spatial ? jp.spatial_cusp : kCuspPar3D;
  const double c_anti = is_spatial ? jp.spatial_cusp : kCuspAnti3D;
  const double num_par = -c_par * a_par * a_par;
  const double num_anti = -c_anti * a_anti * a_anti;
  const int na = jp.n_alpha;

  double j_loc = 0.0, dja_loc = 0.0, djp_loc = 0.0;
  const bool need_vjp = (dj_anti_out != nullptr) || (dj_par_out != nullptr);
  const std::size_t pair_start = pb * 128 + static_cast<std::size_t>(tid);
  const std::size_t pair_stride = n_pb * 128;

  for (std::size_t up = pair_start; up < n_upairs; up += pair_stride) {
    std::size_t iu = 0, ju = 0;
    nf_attn_fast::unpack_upair_fast_dev(up, ne_sz, iu, ju);
    const T* ri = R_src + iu * 3;
    const T* rj = R_src + ju * 3;
    const double vx = static_cast<double>(rj[0]) - static_cast<double>(ri[0]);
    const double vy = static_cast<double>(rj[1]) - static_cast<double>(ri[1]);
    const double vz = static_cast<double>(rj[2]) - static_cast<double>(ri[2]);
    double r = 0.0;
    if (!jp.pbc_enabled) {
      r = sqrt(vx * vx + vy * vy + vz * vz);
    } else {
      double s[3];
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        s[m] = jp.inv_lattice[3 * m + 0] * vx + jp.inv_lattice[3 * m + 1] * vy + jp.inv_lattice[3 * m + 2] * vz;
      }
      double av[3], bv[3];
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        double sn = 0.0, cs = 0.0;
        sincos(6.283185307179586476925286766559 * s[m], &sn, &cs);
        av[m] = 1.0 - cs;
        bv[m] = sn;
      }
      double q = 0.0;
#pragma unroll
      for (int m = 0; m < 3; ++m) {
#pragma unroll
        for (int n = 0; n < 3; ++n) {
          q += jp.metric[3 * m + n] * (av[m] * av[n] + bv[m] * bv[n]);
        }
      }
      r = sqrt(fmax(q, 0.0)) / 6.283185307179586476925286766559;
    }

    const bool same_sp = ((static_cast<int>(ju) < na) == (static_cast<int>(iu) < na));
    if (is_spatial) {
      const double inv = 1.0 / (a_iso + r);
      j_loc += num_anti * inv;
      if (need_vjp)
        dja_loc += -jp.spatial_cusp * sgn_iso * a_iso * (a_iso + 2.0 * r) * inv * inv;
    } else if (same_sp) {
      const double inv = 1.0 / (a_par + r);
      j_loc += num_par * inv;
      if (need_vjp)
        djp_loc += -kCuspPar3D * sgn_par * a_par * (a_par + 2.0 * r) * inv * inv;
    } else {
      const double inv = 1.0 / (a_anti + r);
      j_loc += num_anti * inv;
      if (need_vjp)
        dja_loc += -kCuspAnti3D * sgn_anti * a_anti * (a_anti + 2.0 * r) * inv * inv;
    }
  }

  j_loc = warp_sum_jf<double>(j_loc);
  if (need_vjp) {
    dja_loc = warp_sum_jf<double>(dja_loc);
    djp_loc = warp_sum_jf<double>(djp_loc);
  }
  if ((tid & 31) == 0) {
    s_val[tid >> 5] = j_loc;
    if (need_vjp) {
      s_anti[tid >> 5] = dja_loc;
      s_par[tid >> 5] = djp_loc;
    }
  }
  __syncthreads();

  if (tid == 0) {
    const double tv = s_val[0] + s_val[1] + s_val[2] + s_val[3];
    if (j_val_out != nullptr) {
      if (n_pb == 1)
        j_val_out[b] = static_cast<T>(tv);
      else if (tv != 0.0)
        jf_atomic_add(&j_val_out[b], static_cast<T>(tv));
    }
    if (need_vjp) {
      const double ta = s_anti[0] + s_anti[1] + s_anti[2] + s_anti[3];
      const double tp = s_par[0] + s_par[1] + s_par[2] + s_par[3];
      if (dj_anti_out != nullptr) {
        if (n_pb == 1)
          dj_anti_out[b] = static_cast<T>(ta);
        else if (ta != 0.0)
          jf_atomic_add(&dj_anti_out[b], static_cast<T>(ta));
      }
      if (dj_par_out != nullptr) {
        if (n_pb == 1)
          dj_par_out[b] = static_cast<T>(tp);
        else if (tp != 0.0)
          jf_atomic_add(&dj_par_out[b], static_cast<T>(tp));
      }
    }
  }
}

template <typename T>
__global__ void write_simple_jastrow_spring_O_kernel(std::size_t B_c,
                                                     bool is_spatial,
                                                     std::size_t off_iso,
                                                     std::size_t off_anti,
                                                     std::size_t off_par,
                                                     const T* __restrict__ dj_anti,
                                                     const T* __restrict__ dj_par,
                                                     DeviceMatrixView<T> spring_dO) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  if (is_spatial) {
    spring_dO(b, off_iso) = dj_anti[b];
  } else {
    spring_dO(b, off_anti) = dj_anti[b];
    spring_dO(b, off_par) = dj_par[b];
  }
}

template <typename T>
inline void accum_sym_gram_jf(CudaContext& ctx,
                              DeviceArena& arena,
                              ConstDeviceMatrixView<T> X,
                              T alpha_scale,
                              DeviceMatrixView<T> Dst) {
  if (X.rows() == 0 || X.cols() == 0 || Dst.empty())
    return;
  const std::size_t C = X.cols();
  if constexpr (std::is_same_v<T, float>) {
    if (!is_align4_jf(Dst.data(), Dst.ld())) {
      DeviceArenaScope scope(arena);
      const std::size_t ld_al = (C + 3u) & ~std::size_t(3u);
      float* tmp = arena.alloc<float>(C * ld_al);
      blas::gemm<float>(ctx, X, X, DeviceMatrixView<float>(tmp, C, C, ld_al), alpha_scale, 0.0f,
                        blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      copy_2d_align_jf_kernel<float><<<static_cast<unsigned int>((C * C + 255) / 256), 256, 0, ctx.stream()>>>(
          tmp, ld_al, Dst.data(), Dst.ld(), C, C, true);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }
  blas::gemm<T>(ctx, X, X, Dst, alpha_scale, T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
}

}  // namespace detail_jas

// =============================================================================
// Public API 1: `launch_nj_damped_tanh_sum_upair_fast` (`log_psi`, `val_grad`, `param_grad`)
// =============================================================================

template <typename T>
inline void launch_nj_damped_tanh_sum_upair_fast(CudaContext& ctx,
                                                 std::size_t B_c,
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
                                                 const T* p_ee_anti = nullptr,
                                                 const T* walker_weights = nullptr) {
  if (B_c == 0)
    return;
  if (ne < 2 || n_upairs == 0) {
    if (j_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_out, 0, B_c * sizeof(T), ctx.stream()));
    }
    return;
  }

  const std::size_t D = 3 * ne;
  const std::size_t pair_blocks = detail_jas::choose_pair_blocks_2d(n_upairs, B_c);
  if (pair_blocks > 1 && j_out != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(j_out, 0, B_c * sizeof(T), ctx.stream()));
  }

  const std::size_t want_smem = D * sizeof(T);
  const bool use_r_smem = configure_kernel_smem(ctx, detail_jas::nj_damped_tanh_sum_upair_fast_kernel<T>, want_smem,
                                                want_smem + 256u > ctx.props().shared_mem_per_block);
  const std::size_t smem_bytes = use_r_smem ? want_smem : 0;

  constexpr std::size_t kMaxGridY = 32768;
  for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
    const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
    const dim3 grid(static_cast<unsigned int>(pair_blocks), static_cast<unsigned int>(b_sub));
    detail_jas::nj_damped_tanh_sum_upair_fast_kernel<T><<<grid, 128, smem_bytes, ctx.stream()>>>(
        b_sub, ne, n_upairs, scale, damping, d_R + b0 * D, (z_u_mat != nullptr) ? (z_u_mat + b0 * n_upairs) : nullptr,
        (j_out != nullptr) ? (j_out + b0) : nullptr, (dz_u_out != nullptr) ? (dz_u_out + b0 * n_upairs) : nullptr,
        add_simple_ee, n_alpha, p_ee_par, p_ee_anti, (walker_weights != nullptr) ? (walker_weights + b0) : nullptr,
        use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// =============================================================================
// Public API 2: `launch_nj_tiled_jet_accum_fast` (Drop-in Step 6 Replacement in `eval_jet_chunk`)
// =============================================================================

template <typename T>
inline void launch_nj_tiled_jet_accum_fast(CudaContext& ctx,
                                           DeviceArena& arena,
                                           std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t n_upairs,
                                           std::size_t d_u,
                                           std::size_t d_h,
                                           const T* d_R_c,
                                           const T* d_spins,
                                           const T* d_metric_c,
                                           ConstDeviceJetView<T> u_5p,
                                           const T* w1,
                                           const T* b1,
                                           const T* w2,
                                           T scale,
                                           net::PairDamping<T> damping,
                                           T* d_log_abs_c,
                                           T* d_grad_c,
                                           T* d_lap_c,
                                           bool core_rbf = false) {
  if (B_c == 0 || ne < 2 || n_upairs == 0 || d_h == 0)
    return;

  {
    const std::size_t D_f = 3 * ne;
    const std::size_t default_smem_cap =
        (ctx.props().shared_mem_per_block > 256) ? (ctx.props().shared_mem_per_block - 256) : (48 * 1024 - 256);
    const std::size_t hw16_smem_elems =
        (32 + 16) * 48 + (std::is_same_v<T, float> ? (8 * 11 * 16) : 0) + D_f + ne + ((d_grad_c != nullptr) ? D_f : 0);
    const std::size_t hw16_smem_bytes = hw16_smem_elems * sizeof(T);
    if (std::is_same_v<T, float> && d_u == 16 && d_h == 48 && hw16_smem_bytes <= default_smem_cap) {
      DeviceArenaScope fused_scope(arena);
      DeviceJetView<T> us_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_h);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * 5 * ne, d_h, d_u, T(0.5),
                    u_5p.data(), d_u, w1 + detail_jas::kPairFeatDim * d_h, d_h, T(0), us_5p.data(), d_h);

      const std::size_t max_pb = (n_upairs <= 64) ? std::size_t{1} : ((n_upairs + 63) / 64);
      const std::size_t target_pb = (2048 + B_c - 1) / B_c;
      const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
      const bool single_full_walker_cta = (pair_blocks == 1);
      constexpr std::size_t kMaxGridY = 32768;
      for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
        const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
        const dim3 grid(static_cast<unsigned int>(pair_blocks), static_cast<unsigned int>(b_sub));
        if (d_metric_c == nullptr) {
          if (core_rbf) {
            detail_jas::nj_fused_hw16_u16_h48_jet_accum_kernel<T, false, true>
                <<<grid, 128, hw16_smem_bytes, ctx.stream()>>>(b0, b_sub, ne, n_upairs, scale, damping, d_R_c, d_spins,
                                                               nullptr, u_5p, us_5p, w1, b1, w2, d_log_abs_c, d_grad_c,
                                                               d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            detail_jas::nj_fused_hw16_u16_h48_jet_accum_kernel<T, false, false>
                <<<grid, 128, hw16_smem_bytes, ctx.stream()>>>(b0, b_sub, ne, n_upairs, scale, damping, d_R_c, d_spins,
                                                               nullptr, u_5p, us_5p, w1, b1, w2, d_log_abs_c, d_grad_c,
                                                               d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        } else {
          if (core_rbf) {
            detail_jas::nj_fused_hw16_u16_h48_jet_accum_kernel<T, true, true>
                <<<grid, 128, hw16_smem_bytes, ctx.stream()>>>(b0, b_sub, ne, n_upairs, scale, damping, d_R_c, d_spins,
                                                               d_metric_c, u_5p, us_5p, w1, b1, w2, d_log_abs_c,
                                                               d_grad_c, d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            detail_jas::nj_fused_hw16_u16_h48_jet_accum_kernel<T, true, false>
                <<<grid, 128, hw16_smem_bytes, ctx.stream()>>>(b0, b_sub, ne, n_upairs, scale, damping, d_R_c, d_spins,
                                                               d_metric_c, u_5p, us_5p, w1, b1, w2, d_log_abs_c,
                                                               d_grad_c, d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
      }
      return;
    }
    const std::size_t fused_smem_elems = (detail_jas::kPairFeatDim + d_u + 2) * d_h + 4 * 3 * 16 + 4 * 8 * d_u + D_f +
                                         ne + ((d_grad_c != nullptr) ? D_f : 0);
    const std::size_t fused_smem_bytes = fused_smem_elems * sizeof(T);
    if (d_u <= 32 && d_h <= 64 && fused_smem_bytes <= default_smem_cap) {
      DeviceArenaScope fused_scope(arena);
      DeviceJetView<T> us_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_h);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * 5 * ne, d_h, d_u, T(0.5),
                    u_5p.data(), d_u, w1 + detail_jas::kPairFeatDim * d_h, d_h, T(0), us_5p.data(), d_h);

      const std::size_t max_pb = (n_upairs <= 32) ? std::size_t{1} : ((n_upairs + 31) / 32);
      const std::size_t target_pb = (1056 + B_c - 1) / B_c;
      const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
      const bool single_full_walker_cta = (pair_blocks == 1);
      constexpr std::size_t kMaxGridY = 32768;
      for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
        const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
        const dim3 grid(static_cast<unsigned int>(pair_blocks), static_cast<unsigned int>(b_sub));
        if (d_metric_c == nullptr) {
          if (core_rbf) {
            detail_jas::nj_fused_full_jet_accum_kernel<T, false, true><<<grid, 128, fused_smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, n_upairs, d_u, d_h, scale, damping, d_R_c, d_spins, nullptr, u_5p, us_5p, w1, b1, w2,
                d_log_abs_c, d_grad_c, d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            detail_jas::nj_fused_full_jet_accum_kernel<T, false, false><<<grid, 128, fused_smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, n_upairs, d_u, d_h, scale, damping, d_R_c, d_spins, nullptr, u_5p, us_5p, w1, b1, w2,
                d_log_abs_c, d_grad_c, d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        } else {
          if (core_rbf) {
            detail_jas::nj_fused_full_jet_accum_kernel<T, true, true><<<grid, 128, fused_smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, n_upairs, d_u, d_h, scale, damping, d_R_c, d_spins, d_metric_c, u_5p, us_5p, w1, b1, w2,
                d_log_abs_c, d_grad_c, d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            detail_jas::nj_fused_full_jet_accum_kernel<T, true, false><<<grid, 128, fused_smem_bytes, ctx.stream()>>>(
                b0, b_sub, ne, n_upairs, d_u, d_h, scale, damping, d_R_c, d_spins, d_metric_c, u_5p, us_5p, w1, b1, w2,
                d_log_abs_c, d_grad_c, d_lap_c, single_full_walker_cta);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
      }
      return;
    }
  }

  constexpr std::size_t kMtilePairs = std::is_same_v<T, float> ? 131072 : 65536;
  const std::size_t D = 3 * ne;
  const std::size_t pair_in = detail_jas::kPairFeatDim + 2 * d_u;
  const std::size_t d_h_ld = std::is_same_v<T, float> ? ((d_h + 3u) & ~std::size_t(3u)) : d_h;

  const std::size_t b_step =
      (n_upairs <= kMtilePairs) ? std::min(B_c, std::max<std::size_t>(1, kMtilePairs / n_upairs)) : 1;
  const std::size_t u_alloc = std::min<std::size_t>(n_upairs, kMtilePairs);
  const std::size_t m_alloc = b_step * u_alloc;

  DeviceArenaScope scope(arena);
  T* pctx_tile = arena.alloc<T>(m_alloc * 8 * pair_in);
  T* h_tile = arena.alloc<T>(m_alloc * 8 * d_h_ld);
  T* w1_al = arena.alloc<T>(pair_in * d_h_ld);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(w1_al, 0, pair_in * d_h_ld * sizeof(T), ctx.stream()));
  detail_jas::copy_2d_align_jf_kernel<T>
      <<<static_cast<unsigned int>((pair_in * d_h + 255) / 256), 256, 0, ctx.stream()>>>(w1, d_h, w1_al, d_h_ld,
                                                                                         pair_in, d_h, false);
  FERMINET_CUDA_LAUNCH_CHECK();

  const bool need_grad = (d_grad_c != nullptr);
  const std::size_t grad_bytes = need_grad ? (D * sizeof(T)) : 0;
  const std::size_t r_bytes = D * sizeof(T);
  const bool exact_dh48 = (d_h == 48 && d_h_ld == 48);
  const bool has_metric = (d_metric_c != nullptr);
  auto cfg_jet_smem = [&](std::size_t bytes) -> bool {
    const bool max_carve = (bytes + 256u > ctx.props().shared_mem_per_block);
    if (exact_dh48 && !has_metric) {
      return configure_kernel_smem(ctx, detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, true, false>, bytes,
                                   max_carve);
    }
    if (exact_dh48 && has_metric) {
      return configure_kernel_smem(ctx, detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, true, true>, bytes,
                                   max_carve);
    }
    if (!exact_dh48 && !has_metric) {
      return configure_kernel_smem(ctx, detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, false, false>, bytes,
                                   max_carve);
    }
    return configure_kernel_smem(ctx, detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, false, true>, bytes,
                                 max_carve);
  };
  bool use_smem = need_grad && cfg_jet_smem(grad_bytes);
  bool use_r_smem = cfg_jet_smem((use_smem ? grad_bytes : 0) + r_bytes);
  if (!use_r_smem && use_smem) {
    use_smem = false;
    use_r_smem = cfg_jet_smem(r_bytes);
  }
  const std::size_t smem_bytes = (use_smem ? grad_bytes : 0) + (use_r_smem ? r_bytes : 0);

  for (std::size_t b0 = 0; b0 < B_c; b0 += b_step) {
    const std::size_t b_cur = std::min<std::size_t>(b_step, B_c - b0);
    for (std::size_t up0 = 0; up0 < n_upairs; up0 += kMtilePairs) {
      const std::size_t u_cur = std::min<std::size_t>(kMtilePairs, n_upairs - up0);
      const std::size_t m_cur = b_cur * u_cur;

      // Step A: Build `[b_cur, u_cur, 8, pair_in]` on-the-fly (1 warp = 32 threads per pair):
      const unsigned int build_blocks = static_cast<unsigned int>((m_cur * 32 + 127) / 128);
      if (!has_metric) {
        if (core_rbf) {
          detail_jas::build_nj_pctx_8p_tile_kernel<T, false, true><<<build_blocks, 128, 0, ctx.stream()>>>(
              b0, b_cur, up0, u_cur, ne, d_u, d_R_c, d_spins, nullptr, u_5p, pctx_tile);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          detail_jas::build_nj_pctx_8p_tile_kernel<T, false, false><<<build_blocks, 128, 0, ctx.stream()>>>(
              b0, b_cur, up0, u_cur, ne, d_u, d_R_c, d_spins, nullptr, u_5p, pctx_tile);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      } else {
        if (core_rbf) {
          detail_jas::build_nj_pctx_8p_tile_kernel<T, true, true><<<build_blocks, 128, 0, ctx.stream()>>>(
              b0, b_cur, up0, u_cur, ne, d_u, d_R_c, d_spins, d_metric_c, u_5p, pctx_tile);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          detail_jas::build_nj_pctx_8p_tile_kernel<T, true, false><<<build_blocks, 128, 0, ctx.stream()>>>(
              b0, b_cur, up0, u_cur, ne, d_u, d_R_c, d_spins, d_metric_c, u_5p, pctx_tile);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }

      // Step B: Single merged GEMM `[b_cur * 8 * u_cur, pair_in] x [pair_in, d_h_ld]`:
      const std::size_t total_rows = b_cur * 8 * u_cur;
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, total_rows, d_h_ld, pair_in, T(1),
                    pctx_tile, pair_in, w1_al, d_h_ld, T(0), h_tile, d_h_ld);

      // Step C: Fused `tanh_jet(h + b1) + dot(w2) + damped_tanh_jet_accum`:
      const std::size_t max_pb = (u_cur <= 64) ? std::size_t{1} : ((u_cur + 63) / 64);
      const std::size_t target_pb = (528 + b_cur - 1) / b_cur;
      const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
      const bool single_full_walker_cta = (pair_blocks == 1 && u_cur == n_upairs);
      const dim3 grid(static_cast<unsigned int>(pair_blocks), static_cast<unsigned int>(b_cur));
      if (exact_dh48 && !has_metric) {
        detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            b0, b_cur, up0, u_cur, ne, d_h, d_h_ld, scale, damping, d_R_c, nullptr, h_tile, b1, w2, d_log_abs_c,
            d_grad_c, d_lap_c, use_smem, use_r_smem, single_full_walker_cta);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (exact_dh48 && has_metric) {
        detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, true, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            b0, b_cur, up0, u_cur, ne, d_h, d_h_ld, scale, damping, d_R_c, d_metric_c, h_tile, b1, w2, d_log_abs_c,
            d_grad_c, d_lap_c, use_smem, use_r_smem, single_full_walker_cta);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (!exact_dh48 && !has_metric) {
        detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, false, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            b0, b_cur, up0, u_cur, ne, d_h, d_h_ld, scale, damping, d_R_c, nullptr, h_tile, b1, w2, d_log_abs_c,
            d_grad_c, d_lap_c, use_smem, use_r_smem, single_full_walker_cta);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        detail_jas::nj_tanh_w2_damped_jet_accum_tile_kernel<T, false, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            b0, b_cur, up0, u_cur, ne, d_h, d_h_ld, scale, damping, d_R_c, d_metric_c, h_tile, b1, w2, d_log_abs_c,
            d_grad_c, d_lap_c, use_smem, use_r_smem, single_full_walker_cta);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

template <typename T>
inline void launch_nj_tiled_jet_accum_fast(CudaContext& ctx,
                                           std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t n_upairs,
                                           std::size_t d_u,
                                           std::size_t d_h,
                                           const T* d_R_c,
                                           const T* d_spins,
                                           const T* d_metric_c,
                                           ConstDeviceJetView<T> u_5p,
                                           const T* w1,
                                           const T* b1,
                                           const T* w2,
                                           T scale,
                                           net::PairDamping<T> damping,
                                           T* d_log_abs_c,
                                           T* d_grad_c,
                                           T* d_lap_c,
                                           bool core_rbf = false) {
  launch_nj_tiled_jet_accum_fast<T>(ctx, ctx.arena(), B_c, ne, n_upairs, d_u, d_h, d_R_c, d_spins, d_metric_c, u_5p, w1,
                                    b1, w2, scale, damping, d_log_abs_c, d_grad_c, d_lap_c, core_rbf);
}

// =============================================================================
// Public API 3: Unordered-Pair (`U = N*(N-1)/2`) VJP & Exact Analytical Diagonal KFAC Helpers
// =============================================================================

template <typename T>
inline void launch_build_upair_rbf_primal_fast(CudaContext& ctx,
                                               std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t n_upairs,
                                               const T* d_R,
                                               const T* d_spins,
                                               T* pair_f_u_out,
                                               T* pair_d1_u_out = nullptr,
                                               bool core_rbf = false) {
  if (B_c == 0 || ne < 2 || n_upairs == 0)
    return;
  const std::size_t total_threads = B_c * n_upairs * 32;
  if (core_rbf) {
    detail_jas::build_upair_rbf_primal_fast_kernel<T, true>
        <<<static_cast<unsigned int>((total_threads + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, n_upairs, d_R, d_spins, pair_f_u_out, pair_d1_u_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    detail_jas::build_upair_rbf_primal_fast_kernel<T, false>
        <<<static_cast<unsigned int>((total_threads + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, n_upairs, d_R, d_spins, pair_f_u_out, pair_d1_u_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Exact `pair_w` shared KFAC input Gram `A = (2 * kfac_scale_chunk / (B_c * ne^2)) * pair_f_u^T @ pair_f_u`
/// (since `pair_f(i, i) == 0` and `pair_f(i, j) == pair_f(j, i)`, this is 100% identical to ordered-$N^2$ Gram at 2x
/// speed!).
template <typename T>
inline void launch_pair_rbf_upair_kfac_gram_fast(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t B_total,
                                                 std::size_t ne,
                                                 std::size_t n_upairs,
                                                 ConstDeviceMatrixView<T> pair_f_u,
                                                 DeviceMatrixView<T> pair_f_gram_out) {
  if (pair_f_gram_out.empty())
    return;
  if (B_c == 0 || B_total == 0 || ne < 2 || n_upairs == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(pair_f_gram_out.data(), 0,
                                        pair_f_gram_out.rows() * pair_f_gram_out.ld() * sizeof(T), ctx.stream()));
    return;
  }
  // Every off-diagonal input occurs twice in the ordered Gram; chunks share B_total.
  const T two_inv_bp = static_cast<T>(2.0 / (static_cast<double>(B_total) * ne * ne));
  blas::gemm<T>(ctx, pair_f_u, pair_f_u, pair_f_gram_out, two_inv_bp, T(0), blas::Transpose::kTrans,
                blas::Transpose::kNoTrans);
}

/// Exact unordered-pair VJP + KFAC for an attention `pair_w` (`[32, H]`, no bias):
/// - `dW` & `spring_dO`: evaluated on `(pair_f_u, dB_sym_u)` where `dB_sym_u(up) = dB(i,j) + dB(j,i)` (`pair_f(i,i) ==
/// 0`!).
/// - `kfac_A`: `+= pair_f_gram` (precomputed once across all attention layers from `pair_f_u`).
/// - `kfac_G`: `+= (2 * kfac_scale / (B_c * ne^2)) * dB_ordered^T @ dB_ordered` (exact ordered sum including `i ==
/// j`!).
template <typename T>
inline void launch_pair_w_upair_vjp_kfac_fast(CudaContext& ctx,
                                              DeviceArena& arena,
                                              std::size_t B_c,
                                              std::size_t B_total,
                                              std::size_t ne,
                                              std::size_t n_upairs,
                                              std::size_t H,
                                              ConstDeviceMatrixView<T> pair_f_u,
                                              ConstDeviceMatrixView<T> W_pair,
                                              ConstDeviceMatrixView<T> dB_ordered,
                                              DeviceMatrixView<T> dW_out,
                                              DeviceKfacStats<T>* kfac_stats,
                                              std::size_t blk_idx,
                                              ConstDeviceMatrixView<T> shared_pair_f_gram,
                                              DeviceMatrixView<T> spring_buf,
                                              std::size_t off_w,
                                              const T* linear_walker_weights,
                                              ConstDeviceMatrixView<T> dB_sym_u_precomp = {}) {
  if (B_c == 0 || ne == 0 || H == 0)
    return;
  const std::size_t npairs = ne * ne;
  const T kfac_scale_chunk =
      (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total)) : T(1);

  if (kfac_stats != nullptr && B_total > 0 && npairs > 0 && blk_idx < kfac_stats->num_blocks() &&
      (*kfac_stats)[blk_idx].has_kronecker()) {
    auto& kp = (*kfac_stats)[blk_idx].kron[0];
    if (!shared_pair_f_gram.empty()) {
      blas::axpy<T>(ctx, shared_pair_f_gram.size(), T(1), shared_pair_f_gram.data(), kp.A_view().data());
    }
    const T two_inv_bp =
        static_cast<T>((2.0 * static_cast<double>(kfac_scale_chunk)) / static_cast<double>(B_c * npairs));
    detail_jas::accum_sym_gram_jf<T>(ctx, arena, dB_ordered, two_inv_bp, kp.G_view());
  }

  if (n_upairs == 0 || (dW_out.empty() && spring_buf.empty()))
    return;

  DeviceArenaScope scope(arena);
  ConstDeviceMatrixView<T> dB_sym_u_view = dB_sym_u_precomp;
  if (dB_sym_u_view.empty()) {
    DeviceMatrixView<T> dB_sym_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, H);
    detail_jas::pack_dbias_sym_upair_fast_kernel<T>
        <<<static_cast<unsigned int>((B_c * n_upairs * H + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, n_upairs, H, dB_ordered.data(), dB_sym_u.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    dB_sym_u_view = dB_sym_u;
  }

  cuda_linear_vjp_batched<T>(ctx, pair_f_u, B_c, n_upairs, W_pair, dB_sym_u_view, {}, dW_out, nullptr, true, false, {},
                             {}, false, spring_buf, off_w, false, 0, kfac_scale_chunk, linear_walker_weights);
}

/// Exact unordered-pair VJP + analytical rank-1 diagonal KFAC correction for `nj.w2` (`[d_h, 1]`, no bias)
/// and `nj.w1` (`[pair_in, d_h]`, bias `b1`), plus `nj.w_u` (`[d_g, d_u]`):
/// Replaces ordered-$N^2$ Neural Pair Jastrow forward & backward in `eval_param_grad_chunk`, cutting memory & FLOPs
/// by 2.0x!
template <typename T>
inline void launch_nj_upair_vjp_kfac_fast(CudaContext& ctx,
                                          DeviceArena& arena,
                                          std::size_t B_c,
                                          std::size_t B_total,
                                          std::size_t ne,
                                          std::size_t n_upairs,
                                          std::size_t d_g,
                                          std::size_t d_u,
                                          std::size_t d_h,
                                          ConstDeviceMatrixView<T> g_cur,
                                          ConstDeviceMatrixView<T> nj_u,
                                          ConstDeviceMatrixView<T> nj_pctx_u,
                                          ConstDeviceMatrixView<T> nj_h_u,
                                          const T* nj_dz_u,
                                          const T* P,
                                          std::size_t off_w1,
                                          std::size_t off_b1,
                                          std::size_t blk_w1,
                                          std::size_t off_w2,
                                          std::size_t blk_w2,
                                          std::size_t off_wu,
                                          std::size_t blk_wu,
                                          T* eff_grad_acc,
                                          DeviceMatrixView<T> dg_cur_inout,
                                          DeviceKfacStats<T>* kfac_stats,
                                          DeviceMatrixView<T> spring_buf,
                                          const T* linear_walker_weights) {
  if (B_c == 0 || ne == 0)
    return;
  const std::size_t pair_in = detail_jas::kPairFeatDim + 2 * d_u;
  const std::size_t npairs = ne * ne;
  const double kfac_scale_d = (B_total > 0) ? (static_cast<double>(B_c) / static_cast<double>(B_total)) : 1.0;
  const T kfac_scale_chunk = static_cast<T>(kfac_scale_d);
  const double inv_bp_ord_d = (B_total > 0 && npairs > 0) ? (kfac_scale_d / static_cast<double>(B_c * npairs)) : 0.0;
  const T inv_bp_ord = static_cast<T>(inv_bp_ord_d);
  const T two_inv_bp_ord = static_cast<T>(2.0 * inv_bp_ord_d);
  const T diag_scale = static_cast<T>(static_cast<double>(B_c * ne) * inv_bp_ord_d);

  // 1. `nj.w2` exact KFAC (`A_w2 += 2*inv_bp*h_u^T*h_u + diag_scale*tanh(b1)*tanh(b1)^T`, `G_w2 +=
  // inv_bp*dz_u^T*dz_u`):
  if (kfac_stats != nullptr && B_total > 0 && npairs > 0 && blk_w2 < kfac_stats->num_blocks() &&
      (*kfac_stats)[blk_w2].has_kronecker()) {
    auto& kp2 = (*kfac_stats)[blk_w2].kron[0];
    if (n_upairs > 0) {
      detail_jas::accum_sym_gram_jf<T>(ctx, arena, nj_h_u, two_inv_bp_ord, kp2.A_view());
      detail_jas::accum_sym_gram_jf<T>(ctx, arena, ConstDeviceMatrixView<T>(nj_dz_u, B_c * n_upairs, 1), inv_bp_ord,
                                       kp2.G_view());
    }
    detail_jas::add_nj_w2_diag_kfac_A_kernel<T>
        <<<static_cast<unsigned int>((d_h * d_h + 255) / 256), 256, 0, ctx.stream()>>>(P + off_b1, d_h, diag_scale,
                                                                                       kp2.A_view());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (n_upairs == 0) {
    // Even if `ne == 1` (`n_upairs == 0`), `nj.w1` diagonal entry `(i == i)` contributes `kfac_scale_chunk` to
    // `A_w1(cin, cin)`!
    if (kfac_stats != nullptr && B_total > 0 && npairs > 0 && blk_w1 < kfac_stats->num_blocks() &&
        (*kfac_stats)[blk_w1].has_kronecker()) {
      auto& kp1 = (*kfac_stats)[blk_w1].kron[0];
      DeviceArenaScope z_scope(arena);
      T* zero_col = arena.alloc_zero<T>(pair_in, ctx.stream());
      detail_jas::add_nj_w1_border_and_diag_kfac_A_kernel<T>
          <<<static_cast<unsigned int>((pair_in + 256) / 256), 256, 0, ctx.stream()>>>(zero_col, pair_in, kp1.A_view(),
                                                                                       kfac_scale_chunk);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  DeviceArenaScope scope(arena);
  DeviceMatrixView<T> dh_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
  cuda_linear_vjp_batched<T>(ctx, nj_h_u, B_c, n_upairs, ConstDeviceMatrixView<T>(P + off_w2, d_h, 1),
                             ConstDeviceMatrixView<T>(nj_dz_u, B_c * n_upairs, 1), dh_u,
                             eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + off_w2, d_h, 1) : DeviceMatrixView<T>{},
                             nullptr, true, false, {}, {}, false, spring_buf, off_w2, false, 0, kfac_scale_chunk,
                             linear_walker_weights);

  cuda_tanh_vjp_from_output<T>(ctx, nj_h_u.data(), dh_u.data(), dh_u.data(), dh_u.size(), false);

  // 2. `nj.w1` exact KFAC (`A_w1[0..63,0..63] += 2*inv_bp*pctx_u^T*pctx_u`, border `+= 2*inv_bp*sum(pctx_u)`,
  //    corner `(64,64) += kfac_scale_chunk`, `G_w1 += inv_bp*dh_u^T*dh_u`):
  if (kfac_stats != nullptr && B_total > 0 && npairs > 0 && blk_w1 < kfac_stats->num_blocks() &&
      (*kfac_stats)[blk_w1].has_kronecker()) {
    auto& kp1 = (*kfac_stats)[blk_w1].kron[0];
    DeviceMatrixView<T> A_ww = kp1.A_view().submatrix(0, 0, pair_in, pair_in);
    detail_jas::accum_sym_gram_jf<T>(ctx, arena, nj_pctx_u, two_inv_bp_ord, A_ww);

    T* d_col_mean = arena.alloc<T>(pair_in);
    const std::size_t BT_u = B_c * n_upairs;
    blas::gemv<T>(ctx, blas::Transpose::kTrans, BT_u, pair_in, two_inv_bp_ord, nj_pctx_u.data(), nj_pctx_u.ld(),
                  ctx.ones_ptr<T>(BT_u), T(0), d_col_mean);
    detail_jas::add_nj_w1_border_and_diag_kfac_A_kernel<T>
        <<<static_cast<unsigned int>((pair_in + 256) / 256), 256, 0, ctx.stream()>>>(d_col_mean, pair_in, kp1.A_view(),
                                                                                     kfac_scale_chunk);
    FERMINET_CUDA_LAUNCH_CHECK();

    detail_jas::accum_sym_gram_jf<T>(ctx, arena, dh_u, inv_bp_ord, kp1.G_view());
  }

  DeviceMatrixView<T> dpctx_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, pair_in);
  cuda_linear_vjp_batched<T>(
      ctx, nj_pctx_u, B_c, n_upairs, ConstDeviceMatrixView<T>(P + off_w1, pair_in, d_h), dh_u, dpctx_u,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + off_w1, pair_in, d_h) : DeviceMatrixView<T>{},
      eff_grad_acc ? (eff_grad_acc + off_b1) : nullptr, true, false, {}, {}, false, spring_buf, off_w1, true, off_b1,
      kfac_scale_chunk, linear_walker_weights);

  // 3. `dpctx_u -> du -> nj.w_u` (`num_tokens = ne`):
  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
  detail_jas::nj_dpctx_upair_to_du_fast_kernel<T>
      <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, n_upairs, d_u, nj_u.data(), dpctx_u.data(), du.data());
  FERMINET_CUDA_LAUNCH_CHECK();
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, ne, g_cur, ConstDeviceMatrixView<T>(P + off_wu, d_g, d_u), du, dg_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + off_wu, d_g, d_u) : DeviceMatrixView<T>{}, nullptr, true, true,
      kfac_stats, blk_wu, false, spring_buf, off_wu, 0, linear_walker_weights);
}

/// Unordered-pair Neural Pair Jastrow forward evaluation (`nj_u`, `nj_pctx_u`, `nj_h_u`, `j_neural`, `nj_dz_u`)
/// for `eval_param_grad_chunk` (eliminates ordered-$N^2$ `nj_pctx`, `nj_h`, `nj_z`, `nj_dz`, `d_ee`!):
template <typename T>
inline void launch_nj_upair_forward_for_vjp_fast(CudaContext& ctx,
                                                 DeviceArena& arena,
                                                 std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_upairs,
                                                 std::size_t d_g,
                                                 std::size_t d_u,
                                                 std::size_t d_h,
                                                 T scale,
                                                 net::PairDamping<T> damping,
                                                 const T* d_R_c,
                                                 ConstDeviceMatrixView<T> pair_f_u,
                                                 ConstDeviceMatrixView<T> g_cur,
                                                 const T* P,
                                                 std::size_t off_wu,
                                                 std::size_t off_w1,
                                                 std::size_t off_b1,
                                                 std::size_t off_w2,
                                                 const T* slater_weights,
                                                 DeviceMatrixView<T>& nj_u_out,
                                                 DeviceMatrixView<T>& nj_pctx_u_out,
                                                 DeviceMatrixView<T>& nj_h_u_out,
                                                 T*& j_neural_out,
                                                 T*& nj_dz_u_out,
                                                 DeviceMatrixView<T> precomputed_nj_u = {},
                                                 bool need_j_out = true) {
  if (B_c == 0)
    return;
  const std::size_t pair_in = detail_jas::kPairFeatDim + 2 * d_u;
  if (!precomputed_nj_u.empty()) {
    nj_u_out = precomputed_nj_u;
  } else {
    nj_u_out = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
    blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + off_wu, d_g, d_u), nj_u_out);
  }

  j_neural_out = need_j_out ? arena.alloc<T>(B_c) : nullptr;
  if (ne < 2 || n_upairs == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, B_c * sizeof(T), ctx.stream()));
    }
    nj_pctx_u_out = DeviceMatrixView<T>{};
    nj_h_u_out = DeviceMatrixView<T>{};
    nj_dz_u_out = nullptr;
    return;
  }

  nj_pctx_u_out = make_device_arena_matrix<T>(arena, B_c * n_upairs, pair_in);
  detail_jas::build_nj_pctx_upair_primal_fast_kernel<T>
      <<<static_cast<unsigned int>((B_c * n_upairs * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, n_upairs, d_u, pair_f_u.data(), nj_u_out.data(), nj_pctx_u_out.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  nj_h_u_out = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
  blas::gemm<T>(ctx, nj_pctx_u_out, ConstDeviceMatrixView<T>(P + off_w1, pair_in, d_h), nj_h_u_out);
  detail_jas::tanh_bias_jf_kernel<T>
      <<<static_cast<unsigned int>((nj_h_u_out.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          nj_h_u_out.data(), P + off_b1, nj_h_u_out.data(), B_c * n_upairs, d_h);
  FERMINET_CUDA_LAUNCH_CHECK();

  nj_dz_u_out = arena.alloc<T>(B_c * n_upairs);
  {
    DeviceArenaScope z_scope(arena);
    DeviceMatrixView<T> nj_z_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, 1);
    blas::gemm<T>(ctx, nj_h_u_out, ConstDeviceMatrixView<T>(P + off_w2, d_h, 1), nj_z_u);
    launch_nj_damped_tanh_sum_upair_fast<T>(ctx, B_c, ne, n_upairs, scale, damping, d_R_c, nj_z_u.data(), j_neural_out,
                                            nj_dz_u_out, false, 0, nullptr, nullptr, slater_weights);
  }
}

/// Unordered-pair `simple_ee` primal + parameter VJP reading `d_R_c` directly (eliminates `d_ee` & `d_r_ee`!):
template <typename T>
inline void launch_simple_jastrow_upair_primal_and_vjp_fast(CudaContext& ctx,
                                                            DeviceArena& arena,
                                                            std::size_t B_c,
                                                            std::size_t B_total,
                                                            const detail::GpuJastrowParams& jp,
                                                            const T* d_params,
                                                            const T* d_R_c,
                                                            T* d_j_val_out,
                                                            bool do_vjp,
                                                            const T* d_upstream_dlog,
                                                            T* d_grad_params_acc,
                                                            DeviceMatrixView<T> spring_dO,
                                                            DeviceKfacStats<T>* kfac_stats) {
  if (B_c == 0)
    return;
  if (!jp.enabled || jp.nelec < 2) {
    if (d_j_val_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_j_val_out, 0, B_c * sizeof(T), ctx.stream()));
    }
    return;
  }

  const std::size_t ne_sz = static_cast<std::size_t>(jp.nelec);
  const std::size_t D = 3 * ne_sz;
  const std::size_t n_upairs = (ne_sz * (ne_sz - 1)) >> 1;
  const std::size_t pair_blocks = detail_jas::choose_pair_blocks_2d(n_upairs, B_c);

  DeviceArenaScope scope(arena);
  T* d_dj_anti = do_vjp ? arena.alloc<T>(B_c) : nullptr;
  T* d_dj_par = do_vjp ? arena.alloc<T>(B_c) : nullptr;
  if (pair_blocks > 1) {
    if (d_j_val_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_j_val_out, 0, B_c * sizeof(T), ctx.stream()));
    }
    if (do_vjp) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_dj_anti, 0, B_c * sizeof(T), ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_dj_par, 0, B_c * sizeof(T), ctx.stream()));
    }
  }

  const std::size_t want_smem = D * sizeof(T);
  const bool use_r_smem = configure_kernel_smem(ctx, detail_jas::eval_simple_jastrow_upair_primal_vjp_kernel<T>,
                                                want_smem, want_smem + 256u > ctx.props().shared_mem_per_block);
  const std::size_t smem_bytes = use_r_smem ? want_smem : 0;

  constexpr std::size_t kMaxGridY = 32768;
  for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
    const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
    const dim3 grid(static_cast<unsigned int>(pair_blocks), static_cast<unsigned int>(b_sub));
    detail_jas::eval_simple_jastrow_upair_primal_vjp_kernel<T><<<grid, 128, smem_bytes, ctx.stream()>>>(
        b_sub, jp, d_params, d_R_c + b0 * D, (d_j_val_out != nullptr) ? (d_j_val_out + b0) : nullptr,
        (d_dj_anti != nullptr) ? (d_dj_anti + b0) : nullptr, (d_dj_par != nullptr) ? (d_dj_par + b0) : nullptr,
        use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (!do_vjp)
    return;

  const bool is_spatial = (jp.enabled == 2);
  if (!spring_dO.empty()) {
    detail_jas::write_simple_jastrow_spring_O_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, is_spatial, jp.off_ee_iso, jp.off_ee_anti, jp.off_ee_par, d_dj_anti, d_dj_par, spring_dO);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const std::size_t b_tot = (B_total > 0) ? B_total : B_c;
  if (is_spatial) {
    detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_anti, jp.off_ee_iso, 1, d_upstream_dlog,
                                             d_grad_params_acc, {}, kfac_stats, static_cast<std::size_t>(-1));
  } else {
    detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_anti, jp.off_ee_anti, 1, d_upstream_dlog,
                                             d_grad_params_acc, {}, kfac_stats,
                                             spring_dO.empty() ? jp.blk_ee_anti : static_cast<std::size_t>(-1));
    detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_par, jp.off_ee_par, 1, d_upstream_dlog,
                                             d_grad_params_acc, {}, kfac_stats,
                                             spring_dO.empty() ? jp.blk_ee_par : static_cast<std::size_t>(-1));
  }
}

}  // namespace ferminet::cuda::nf_jastrow_fast
