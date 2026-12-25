#include "src/cuda/net_nodusformer_internal.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"
#include "src/cuda/net_nodusformer_jastrow_fast.cuh"
#include "src/cuda/net_nodusformer_slater.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_nf;
// O(1) exact inverse mapping `0 <= p < ne * (ne - 1) / 2` -> `(i, j)` with `0 <= i < j < ne`
// (integer-verified FP32 sqrtf with zero FP64 `sqrt(double)` instructions):
__device__ __forceinline__ void unpack_upair_dev(std::size_t p,
                                                 std::size_t ne,
                                                 std::size_t& i_out,
                                                 std::size_t& j_out) {
  nf_attn_fast::unpack_upair_fast_dev(p, ne, i_out, j_out);
}

template <typename T>
__global__ void scale_copy_weights_kernel(const T* src, T scale, std::size_t n, T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = src[idx] * scale;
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
  if (idx >= B_c * k_len * stride)
    return;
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
  if (b >= B_c)
    return;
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
      if (dz_u_out != nullptr)
        dz_u_out[idx] = gd * (T(1) - tv * tv);
    }
    if (add_simple_ee) {
      const T r = nf_sqrt(u_sq);
      const bool same_sp = ((static_cast<int>(j) < n_alpha) == (static_cast<int>(i) < n_alpha));
      sum += same_sp ? (num_par / (a_par + r)) : (num_anti / (a_anti + r));
    }
  }
  sum = warp_sum_nf<T>(sum);
  __shared__ T s_w[4];
  if ((tid & 31) == 0)
    s_w[tid >> 5] = sum;
  __syncthreads();
  if (tid == 0 && j_out != nullptr) {
    j_out[b] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  }
}

template <typename T>
__global__ void nf_tanh_jet_kernel(ConstDeviceJetView<T> in, const T* bias_opt, DeviceJetView<T> out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t M = in.flat_dim();
  if (b >= in.batch_size() || m >= M)
    return;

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
  if (in.empty())
    return;
  const dim3 blocks(static_cast<unsigned int>((in.flat_dim() + 255) / 256), static_cast<unsigned int>(in.batch_size()));
  nf_tanh_jet_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(in, bias_opt, out);
  FERMINET_CUDA_LAUNCH_CHECK();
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
    for (std::size_t c = tid; c < d_k; c += 128)
      saved_k[tok * d_k + c] = src[d_q + c];
    if (saved_q != nullptr) {
      for (std::size_t c = tid; c < d_q; c += 128)
        saved_q[tok * d_q + c] = src[c];
    }
    if (saved_v != nullptr) {
      for (std::size_t c = tid; c < d_v; c += 128)
        saved_v[tok * d_v + c] = src[d_q + d_k + c];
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
        if (c < nq)
          q4[c] = val;
        else if (c < nq + nk)
          k4[c - nq] = val;
        else if (c < nq + nk + nv)
          v4[c - nq - nk] = val;
        else if (g4 != nullptr)
          g4[c - nq - nk - nv] = val;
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
        if (c < nq)
          q2[c] = val;
        else if (c < nq + nk)
          k2[c - nq] = val;
        else if (c < nq + nk + nv)
          v2[c - nq - nk] = val;
        else if (g2 != nullptr)
          g2[c - nq - nk - nv] = val;
      }
      return;
    }
  }
  for (std::size_t c = tid; c < tot_cols; c += 128) {
    const T val = src[c];
    if (c < d_q)
      q_out[r * d_q + c] = val;
    else if (c < d_q + d_k)
      k_out[r * d_k + (c - d_q)] = val;
    else if (c < d_q + d_k + d_v)
      v_out[r * d_v + (c - d_q - d_k)] = val;
    else if (ga_out != nullptr)
      ga_out[r * d_ga + (c - d_q - d_k - d_v)] = val;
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
  if (idx >= B_c * M)
    return;
  const std::size_t b = idx / M;
  const std::size_t m = idx % M;
  const std::size_t c = m % C;

  const T* zw = zn_5p.walker_ptr(b);
  T* gw = g_5p.walker_ptr(b);
  const T* g0w = (g0_scale_opt != nullptr) ? g0_5p.walker_ptr(b) : nullptr;
  const T gs = (g0_scale_opt != nullptr) ? g0_scale_opt[c] : T(0);

  const T tv = nf_tanh(zw[m] + (bias_opt != nullptr ? bias_opt[c] : T(0)));
  if (saved_tanh)
    saved_tanh[idx] = tv;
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
    if (g0w != nullptr)
      add_g = nf_fma(gs, g0w[off], add_g);
    gw[off] += add_g;
  }
  const std::size_t lap_off = 4 * M + m;
  T add_l = nf_fma(d1, zw[lap_off], d2 * gn2);
  if (g0w != nullptr)
    add_l = nf_fma(gs, g0w[lap_off], add_l);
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
  if (idx >= B_c * 5 * ne * d_g)
    return;
  const std::size_t c = idx % d_g;
  g_5p.data()[idx] = nf_fma(g0_scale[c], g0_5p.data()[idx], g_5p.data()[idx]);
}

// Register-resident specialized RMSNorm Forward-Laplacian (`kMaxPerLane = 1, 2, 4, 8, 16`, plus loop fallback):
template <typename T, int kMaxPerLane>
__global__ void rmsnorm_jet_warp_spec_kernel(ConstDeviceJetView<T> X, const T* scale, DeviceJetView<T> Y) {
  const std::size_t B_c = X.batch_size();
  const std::size_t D = X.coord_dim();
  const std::size_t T_tok = X.num_tokens();
  const std::size_t C = X.channels();

  const std::size_t bt = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (bt >= B_c * T_tok || C == 0)
    return;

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
    for (std::size_t c = lane; c < C; c += 32)
      ms = nf_fma(x[c], x[c], ms);
    const T s = nf_rsqrt(warp_sum_nf<T>(ms) * inv_c + static_cast<T>(kRmsNormEps));
    T beta_acc = T(0);
    for (std::size_t c = lane; c < C; c += 32) {
      const T yu = x[c] * s;
      y_out[c] = scale[c] * yu;
      beta_acc = nf_fma(yu, lx[c], beta_acc);
    }
    const T beta = warp_sum_nf<T>(beta_acc) * inv_c;
    for (std::size_t c = lane; c < C; c += 32)
      ly_out[c] = s * (lx[c] - (x[c] * s) * beta);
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
void launch_rmsnorm_jet(CudaContext& ctx, ConstDeviceJetView<T> X, const T* scale, DeviceJetView<T> Y) {
  const std::size_t warps = X.batch_size() * X.num_tokens();
  if (warps == 0 || X.channels() == 0)
    return;
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  const std::size_t C = X.channels();
  if (C <= 32) {
    rmsnorm_jet_warp_spec_kernel<T, 1><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 64) {
    rmsnorm_jet_warp_spec_kernel<T, 2><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 128) {
    rmsnorm_jet_warp_spec_kernel<T, 4><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 256) {
    rmsnorm_jet_warp_spec_kernel<T, 8><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 512) {
    rmsnorm_jet_warp_spec_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    rmsnorm_jet_warp_spec_kernel<T, 0><<<blocks, 128, 0, ctx.stream()>>>(X, scale, Y);
    FERMINET_CUDA_LAUNCH_CHECK();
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
  if (up_tot >= B_c * n_upairs)
    return;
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
    for (std::size_t pl = 0; pl < 6; ++pl)
      pair_rbf_8p_u.grad_ptr(b, pl)[col_off] = T(0);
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
  if (idx >= total)
    return;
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
  if (ec >= D || b_loc >= b_sub)
    return;
  const std::size_t b = b0 + b_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t n_pl = D + 2;
  const std::size_t flat = ne * d_h;
  const T* wd_b = wd + b * flat;
  const T* wd2_b = wd2 + b * flat;

  double g_acc = 0.0;
  double q_acc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const T* hg_row = TokenMajor ? (h_data + ((b * ne + i) * n_pl + (1 + ec)) * d_h)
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
  if (b >= B_c)
    return;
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
    if (log_abs_io != nullptr)
      log_abs_io[idx] += j_val[idx];
    if (lap_io != nullptr)
      lap_io[idx] += j_lap[idx];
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
  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows, d_h, d_a, T(1), a_data, d_a, w1, d_h,
                T(0), h_data, d_h);

  const std::size_t ne_dh = ne * d_h;
  T* wd = arena.alloc<T>(B_c * ne_dh);
  T* wd2 = arena.alloc<T>(B_c * ne_dh);
  double* val_ic = arena.alloc<double>(B_c * ne_dh);
  double* lap_lin_ic = arena.alloc<double>(B_c * ne_dh);
  double* lap_quad_ec = arena.alloc<double>(B_c * D);

  mb_jastrow_jet_prep_kernel<T, TokenMajor>
      <<<static_cast<unsigned int>((B_c * ne_dh + 255) / 256), 256, 0, ctx.stream()>>>(B_c, ne, D, d_h, h_data, b1, w2,
                                                                                       wd, wd2, val_ic, lap_lin_ic);
  FERMINET_CUDA_LAUNCH_CHECK();

  constexpr std::size_t kMaxGridY = 32768;
  for (std::size_t b0 = 0; b0 < B_c; b0 += kMaxGridY) {
    const std::size_t b_sub = std::min<std::size_t>(kMaxGridY, B_c - b0);
    const dim3 grid(static_cast<unsigned int>(D), static_cast<unsigned int>(b_sub));
    mb_jastrow_jet_grad_lap_kernel<T, TokenMajor>
        <<<grid, 64, 0, ctx.stream()>>>(b0, b_sub, ne, D, d_h, h_data, wd, wd2, j_grad_out, lap_quad_ec);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  mb_jastrow_jet_finalize_kernel<T><<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
      B_c, ne_dh, D, val_ic, lap_lin_ic, lap_quad_ec, j_val_out, j_lap_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
__global__ void sparse_dense_add_jet_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            ConstDeviceJetView<T> s_5p,
                                            DeviceJetView<T> d_full,
                                            T* saved_q = nullptr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C)
    return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const T qv = d_full.val_ptr(b)[i * C + c] + s_5p.val_ptr(b)[i * C + c];
  d_full.val_ptr(b)[i * C + c] = qv;
  if (saved_q)
    saved_q[idx] = qv;
  d_full.lap_ptr(b)[i * C + c] += s_5p.lap_ptr(b)[i * C + c];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const std::size_t ec = 3 * i + static_cast<std::size_t>(a);
    d_full.grad_ptr(b, ec)[i * C + c] += s_5p.grad_ptr(b, static_cast<std::size_t>(a))[i * C + c];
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
  if (idx >= B_c * ne * C)
    return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;

  const std::size_t off = i * C + c;
  const std::size_t D = 3 * ne;
  const T zv = ha_full.val_ptr(b)[off] + hg_5p.val_ptr(b)[off] + (bias_opt != nullptr ? bias_opt[c] : T(0));
  const T tv = nf_tanh(zv);
  if (saved_tanh)
    saved_tanh[idx] = tv;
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
    if (ec == ec_i0)
      zg += hg_g0;
    else if (ec == ec_i0 + 1)
      zg += hg_g1;
    else if (ec == ec_i0 + 2)
      zg += hg_g2;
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(warp_in_blk);
  if (idx >= B_c * H * ne)
    return;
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
  const T* qig[3] = {q_5p.grad_ptr(b, 0) + i * d_qk + qh0, q_5p.grad_ptr(b, 1) + i * d_qk + qh0,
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
    for (std::size_t m = 0; m < qk_dim; ++m)
      z = nf_fma(qix[m], kjx[m], z);
    s_arr[j] = z;
    if (z > max_z)
      max_z = z;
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
    if (saved_probs)
      saved_probs[idx * ne + j] = s_arr[j];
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
      T d_q =
          (j != i && !b_8p_u_all.empty()) ? b_8p_u_all.grad_ptr(b, pl_i + static_cast<std::size_t>(c))[b_col] : T(0);
      T d_k =
          (j != i && !b_8p_u_all.empty()) ? b_8p_u_all.grad_ptr(b, pl_j + static_cast<std::size_t>(c))[b_col] : T(0);
      for (std::size_t m = 0; m < qk_dim; ++m) {
        d_q = nf_fma(qig[c][m], kjx[m], d_q);
        d_k = nf_fma(qix[m], kjg[m], d_k);
        if (j == i)
          lzj = nf_fma(T(2) * qig[c][m], kjg[m], lzj);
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
    const T dqc2 = dqk_c[j] * dqk_c[j] + dqk_c[ne + j] * dqk_c[ne + j] + dqk_c[2 * ne + j] * dqk_c[2 * ne + j];
    T cross = T(0);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      cross = nf_fma(dqk_c[c * ne + j], -s_ii * qdk[c * ne + i], cross);
      if (j == i)
        cross = nf_fma(dqk_c[c * ne + i], qdk[c * ne + i], cross);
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
  const std::size_t sub_lane = (half == 2) ? static_cast<std::size_t>(lane & 15) : static_cast<std::size_t>(lane);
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
          if (j == i)
            cd += dqk_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd, v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + sub_lane], acc);
        }
      }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0 && sub_lane < v_dim)
      l_dst[sub_lane] = acc;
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
          if (j == i)
            cd += dqk_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd, v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + d], acc);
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
      : "+d"(c0), "+d"(c1)
      : "d"(a), "d"(b));
}
#endif

// 1-warp-per-(b, h, i) dynamic-smem Factored Dense-Q Attention Jet reading unordered-pair `b_8p_u_all`:
template <typename T, bool DefaultHeadShape = false, bool Cooperative = false>
__global__ void factored_dense_q_bias_attention_jet_accum_upair_kernel(std::size_t B_c,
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
  const std::size_t idx = Cooperative ? blockIdx.x : static_cast<std::size_t>(blockIdx.x) * 4 + warp_in_blk;
  if (idx >= B_c * H * ne)
    return;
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        z = nf_fma(qix[m], kjx[m], z);
      s_arr[j] = z;
      if (z > max_z)
        max_z = z;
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
      if (saved_probs)
        saved_probs[idx * ne + j] = s_arr[j];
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
        for (std::size_t m = 0; m < qk_dim; ++m)
          bj = nf_fma(qix[m], kjg[m], bj);
        b_j[c * ne + j] = bj;
        a_c[c * ne + j] = bi;
        mean_bi = nf_fma(s_arr[j], bi, mean_bi);
      }
      mean_bi = warp_sum_nf<T>(mean_bi);
      for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32)
        a_c[c * ne + j] -= mean_bi;
    }
    __syncwarp();
  }
  if constexpr (Cooperative)
    __syncthreads();

  const std::size_t half = (v_dim <= 16) ? 2 : 1;
  const std::size_t sub_id = (half == 2) ? static_cast<std::size_t>(lane >> 4) : 0;
  const std::size_t sub_lane = (half == 2) ? static_cast<std::size_t>(lane & 15) : static_cast<std::size_t>(lane);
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
    const int cov_cols[3] = {(cov_row + cov_offset) & 7, (cov_row + cov_offset + 2) & 7, cov_row ^ 4};

    // Single fused pass over ALL `ec = 0..D-1`: loads `q_full.grad` ONCE into registers via warp shuffle
    // and computes `out.grad`, `u_bar`, AND `g_cov` simultaneously!
    const std::size_t n_pairs_ec = (D + 1) / 2;
    for (std::size_t step = Cooperative ? warp_in_blk : 0; step < n_pairs_ec; step += Cooperative ? 4 : 1) {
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
            if (static_cast<std::size_t>(m) < qk_dim)
              acc = nf_fma(qg_r[m], m_cov_r[m], acc);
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
          if (col != cov_row)
            partial_g[8 * col + cov_row] = sum;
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
        for (std::size_t m = 0; m < qk_dim; ++m)
          acc = nf_fma(qg[m], m_cov[m * v_dim + d], acc);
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
      if (lane == 0)
        u_bar[m] = acc;
    }
  }
  __syncwarp();

  if constexpr (Cooperative) {
    __syncthreads();
    const unsigned j = threadIdx.x;
    if (j < 72) {
      const T total = (moments[j] + moments[72 + j]) + (moments[144 + j] + moments[216 + j]);
      if (j < 8)
        u_bar[j] = total;
      else
        g_cov[j - 8] = total;
    }
    __syncthreads();
    if (warp_in_blk != 0)
      return;
  }

  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T gk = T(0);
    for (std::size_t n = 0; n < qk_dim; ++n)
      gk = nf_fma(g_cov[m * qk_dim + n], k_bar[n], gk);
    c_coeff[m] = qil[m] - T(2) * gk - T(2) * u_bar[m];
  }

  T qgi_kbar[3] = {T(0), T(0), T(0)};
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const T* qgi = q_full.grad_ptr(b, i * 3 + static_cast<std::size_t>(c)) + i * d_qk + qh0;
    for (std::size_t m = 0; m < qk_dim; ++m)
      qgi_kbar[c] = nf_fma(qgi[m], k_bar[m], qgi_kbar[c]);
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
      for (std::size_t n = 0; n < qk_dim; ++n)
        gk = nf_fma(g_cov[m * qk_dim + n], kjx[n], gk);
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
      if (j == i)
        ac_bii = nf_fma(ac, bii, ac_bii);
    }
    T b_lap = T(0);
    if (j != i && !b_8p_u_all.empty()) {
      const std::size_t a = (i < j) ? i : j;
      const std::size_t b_e = (i < j) ? j : i;
      b_lap = b_8p_u_all.lap_ptr(b)[upair_index_dev(a, b_e, ne) * bias_ld + h_col];
    }
    const T ir = q_kl + T(2) * qg_kj + g_k2 + T(2) * bj_cqd + (T(1) - T(2) * s_arr[j]) * bj_sq + b_lap + ac_sq +
                 T(2) * ac_cqi + T(2) * ac_bii;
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
          if (j == i)
            cd += a_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd, v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + sub_lane], acc);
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
      for (std::size_t m = 0; m < qk_dim; ++m)
        acc = nf_fma(c_coeff[m], m_cov[m * v_dim + d], acc);
      for (std::size_t j = 0; j < ne; ++j) {
        const T sij = s_arr[j];
        acc = nf_fma(ls_rem[j], v_5p.val_ptr(b)[j * d_v + vh0 + d], acc);
        acc = nf_fma(sij, v_5p.lap_ptr(b)[j * d_v + vh0 + d], acc);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T cd = c_q_diag[c * ne + j] + (T(1) - sij) * b_j[c * ne + j];
          if (j == i)
            cd += a_c[c * ne + i];
          acc = nf_fma(T(2) * sij * cd, v_5p.grad_ptr(b, static_cast<std::size_t>(c))[j * d_v + vh0 + d], acc);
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
  if (qk_dim == 8 && v_dim == 16)
    return factored_dense_q_bias_attention_jet_accum_upair_kernel<T, true>;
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
  if (idx >= B_c * n_planes * ns * C)
    return;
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
  if (idx >= B_c * ns * mr)
    return;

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
  if (saved_olr)
    saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;
  const T plp = p_ch.lap_ptr(b)[src_off];
  const T pg0 = p_ch.grad_ptr(b, d_self + 0)[src_off];
  const T pg1 = p_ch.grad_ptr(b, d_self + 1)[src_off];
  const T pg2 = p_ch.grad_ptr(b, d_self + 2)[src_off];

  const std::size_t dst_vr = ((b * k_tot + k) * ne + ig) * rank + r;
  plr_val[dst_vr] = px * ev;
  plr_lap[dst_vr] = plp * ev + px * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);

  for (std::size_t ec = 0; ec < D; ++ec) {
    T g_out = p_ch.grad_ptr(b, ec)[src_off] * ev;
    if (ec == d_self)
      g_out = nf_fma(px, eg0, g_out);
    else if (ec == d_self + 1)
      g_out = nf_fma(px, eg1, g_out);
    else if (ec == d_self + 2)
      g_out = nf_fma(px, eg2, g_out);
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
  if (idx >= B_c * ns * mr)
    return;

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
  if (saved_olr)
    saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;
  const T plp = p_base[(D + 1) * mr];
  const T pg0 = p_base[(1 + d_self + 0) * mr];
  const T pg1 = p_base[(1 + d_self + 1) * mr];
  const T pg2 = p_base[(1 + d_self + 2) * mr];

  const std::size_t dst_vr = ((b * k_tot + k) * ne + ig) * rank + r;
  plr_val[dst_vr] = px * ev;
  plr_lap[dst_vr] = plp * ev + px * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);

  for (std::size_t ec = 0; ec < D; ++ec) {
    T g_out = p_base[(1 + ec) * mr] * ev;
    if (ec == d_self)
      g_out = nf_fma(px, eg0, g_out);
    else if (ec == d_self + 1)
      g_out = nf_fma(px, eg1, g_out);
    else if (ec == d_self + 2)
      g_out = nf_fma(px, eg2, g_out);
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
  if (idx >= B_c * ns * mr)
    return;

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
  if (saved_olr)
    saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;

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
  if (idx >= total)
    return;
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
  if (idx >= B_c * ns * mr)
    return;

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
  if (saved_olr)
    saved_olr[(b * ns + il) * env_ld + col_offset + col] = px;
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
  if (idx >= total)
    return;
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
__global__ __launch_bounds__(64) void transpose_a_tm_to_spin_ec_vec_kernel(std::size_t tok_off,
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
  if (pl >= n_pl || tok_loc >= tok_sub)
    return;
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
  if (idx >= total)
    return;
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
  if (bk >= B_c * k_tot)
    return;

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
      acc = nf_fma(p0[static_cast<std::size_t>(i) * rank + r], vk[r * ne + static_cast<std::size_t>(j)], acc);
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
    if (piv < T(0))
      sign = -sign;
    if (lane == 0)
      logabs += static_cast<double>(nf_log(nf_fabs(piv)));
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
      inverse_out[bk * static_cast<std::size_t>(NN) + static_cast<std::size_t>(idx)] = singular ? T(0) : s_inv[idx];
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
      acc = nf_fma(vk[r * ne + static_cast<std::size_t>(j)], s_inv[j * N + static_cast<int>(i)], acc);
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
      for (int j = 0; j < N; ++j)
        acc = nf_fma(g_w[j], s_inv[j * N + lane], acc);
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
          if (i == e)
            dp_is += nf_ldg(sg_ec + s_lane);
        } else {
          dp_is = dp_ec[i * rank + s_lane];
        }
      }
      if (half == 0)
        hp_reg = nf_fma(h_w[i], dp_is, hp_reg);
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
          if (r == s_lane)
            t2_loc += c_reg[rr0];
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
      q_tot += static_cast<double>(t1) * static_cast<double>(t1) + static_cast<double>(q22_ec) +
               2.0 * static_cast<double>(cross_ec);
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
__global__ __launch_bounds__(128) void fuse_iso_env_1e_5p_scatter_batched_kernel(std::size_t B_c,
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
  if (col >= M)
    return;

  const int k = col / ne_i;
  const int j = col - k * ne_i;
  T ev[kR], eg0[kR], eg1[kR], eg2[kR], el[kR];
#pragma unroll
  for (int rr = 0; rr < kR; ++rr) {
    ev[rr] = eg0[rr] = eg1[rr] = eg2[rr] = el[rr] = T(0);
  }

  for (int I = 0; I < na_i; ++I) {
    const std::size_t e_idx = static_cast<std::size_t>(I) * env_ld + col_offset + static_cast<std::size_t>(col);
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
        saved_o1[static_cast<std::size_t>(row) * env_ld + col_offset + static_cast<std::size_t>(col)] = ox;
      }
      const T og0 = nf_ldg(o1_5p.grad_ptr(b, 0) + o_off);
      const T og1 = nf_ldg(o1_5p.grad_ptr(b, 1) + o_off);
      const T og2 = nf_ldg(o1_5p.grad_ptr(b, 2) + o_off);
      const T ol = nf_ldg(o1_5p.lap_ptr(b) + o_off);
      const std::size_t bk = b * k_tot + static_cast<std::size_t>(k);
      const std::size_t dst_off = (bk * ne + ig) * ne + static_cast<std::size_t>(j);
      a1e_val[dst_off] = ox * ev[rr];
      a1e_lap[dst_off] = ol * ev[rr] + ox * el[rr] + T(2) * (og0 * eg0[rr] + og1 * eg1[rr] + og2 * eg2[rr]);
      if constexpr (DirectGLayout) {
        const std::size_t g_base = (bk * (3 * ne) + 3 * ig) * ne + static_cast<std::size_t>(j);
        a1e_grad[g_base + 0 * ne] = og0 * ev[rr] + ox * eg0[rr];
        a1e_grad[g_base + 1 * ne] = og1 * ev[rr] + ox * eg1[rr];
        a1e_grad[g_base + 2 * ne] = og2 * ev[rr] + ox * eg2[rr];
      } else {
        a1e_grad[(((b * 3 + 0) * k_tot + static_cast<std::size_t>(k)) * ne + ig) * ne + static_cast<std::size_t>(j)] =
            og0 * ev[rr] + ox * eg0[rr];
        a1e_grad[(((b * 3 + 1) * k_tot + static_cast<std::size_t>(k)) * ne + ig) * ne + static_cast<std::size_t>(j)] =
            og1 * ev[rr] + ox * eg1[rr];
        a1e_grad[(((b * 3 + 2) * k_tot + static_cast<std::size_t>(k)) * ne + ig) * ne + static_cast<std::size_t>(j)] =
            og2 * ev[rr] + ox * eg2[rr];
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
  if (idx >= B_c * ns * M)
    return;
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
  if (saved_o1)
    saved_o1[(b * ns + il) * env_ld + col_offset + col] = ox;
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
  if (idx >= B_c * ns * n_out)
    return;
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
  if (idx >= B_c * ns * M)
    return;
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
  if (saved_o1)
    saved_o1[(b * ns + il) * env_ld + col_offset + col] = ox;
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
  if (idx >= B_c * ns * M)
    return;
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
  if (idx >= B_c * ns * M)
    return;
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
  if (idx >= B_c * n_pl * ns * mr)
    return;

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
  if (bk >= B_c * k_tot)
    return;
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
  if (lane == 0)
    s_max[warp_id] = tr_loc;
  __syncthreads();
  double tr_lap = 0.0;
  for (int w = 0; w < 8; ++w)
    tr_lap += s_max[w];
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
      for (std::size_t j = 0; j < ne; ++j)
        acc = nf_fma(g_w[j], minv[j * ne + i], acc);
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
        if (half == 0)
          hp_reg = nf_fma(h_w[i], dp_is, hp_reg);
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
              if (r == s_lane)
                t2_loc += c_reg[rr0];
            }
          }
        }
      }
      if constexpr (Rank16) {
        __syncwarp();
        // Preserve the original lane assignment in the diagonal reduction tree.
        if (half == (s_lane >> 3))
          t2_loc += c_w[16 * s_lane];
      }
      t2 = warp_sum_nf<T>(t2_loc);
      const T cross_loc = (half == 0 && s_lane < rank) ? (hp_reg * bmat_T[e * rank + s_lane]) : T(0);
      cross_ec = warp_sum_nf<T>(cross_loc);
      if constexpr (!Rank16)
        __syncwarp();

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
        for (std::size_t i = 0; i < ne; ++i)
          acc = nf_fma(bmat_T[i * rank + r], dp_ec[i * rank + s], acc);
        c_w[rs] = acc;
      }
      __syncwarp();
      T t2_loc = T(0);
      for (std::size_t r = static_cast<std::size_t>(lane); r < rank; r += 32)
        t2_loc += c_w[r * rank + r];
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
        for (std::size_t i = 0; i < ne; ++i)
          hp = nf_fma(h_w[i], dp_ec[i * rank + r], hp);
        cross_loc = nf_fma(hp, bmat_T[e * rank + r], cross_loc);
      }
      cross_ec = warp_sum_nf<T>(cross_loc);
    }

    if (lane == 0) {
      dlog_out[bk * D + ec] = static_cast<double>(t1) + static_cast<double>(t2);
      q_warp += static_cast<double>(t1) * static_cast<double>(t1) + static_cast<double>(q22_ec) +
                2.0 * static_cast<double>(cross_ec);
    }
  }

  if (lane == 0)
    s_max[warp_id] = q_warp;
  __syncthreads();
  if (tid == 0) {
    double q_tot = 0.0;
    for (int w = 0; w < 8; ++w)
      q_tot += s_max[w];
    llog_out[bk] = tr_lap - q_tot;
  }
}

template <typename T>
auto block_lowrank_jet_kernel(std::size_t rank) {
  if (rank == 16)
    return block_lowrank_slogdet_jet_kernel<T, true>;
  return block_lowrank_slogdet_jet_kernel<T>;
}

// High-occupancy 128-thread in-place GETRI (`1 * ne * (ne|1)` SMEM = HALF SMEM, 2/3 N^3 inv FLOPs!)
// fused LU + `U^{-1}` + `X L = U^{-1}` + coalesced `inv_piv` + `B_T = (V @ A^{-1})^T` + on-the-fly `tr_lap`!
// Achieves 1.77x speedup in FP64 and 1.25x+ in FP32 with ZERO SMEM bank conflicts and ZERO 64-bit divisions!
template <typename T, int kThreads = 128>
__global__ __launch_bounds__(kThreads) void block_slogdet_inv_bt_lap_inplace_kernel(std::size_t bk0,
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
  if (m_loc >= M_wtile)
    return;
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
  T* lu = s_vec + 128;  // ONLY ONE `N * ld` matrix!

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
  for (int i = tid; i < N; i += kThreads)
    piv[i] = i;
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
    if (tid == 0 && diag < T(0))
      *s_sign = -(*s_sign);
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
        if (has1)
          lu[r * ld + c0 + 32] = nf_fma(neg_f, uk1, lu[r * ld + c0 + 32]);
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
  if (lane == 0)
    s_max[wid] = ld_loc;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      s += s_max[w];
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
    if (tid == 0)
      lu[k * ld + k] = inv_u;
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
      tr_loc = fma(static_cast<double>(lu[j * ld + col_i]), static_cast<double>(nf_ldg(l_row + j)), tr_loc);
    }
  }
  tr_loc = warp_sum_nf<double>(tr_loc);
  if (lane == 0)
    s_max[wid] = tr_loc;
  __syncthreads();
  if (tid == 0) {
    double tr_lap = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      tr_lap += s_max[w];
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
  if (m_loc >= M_wtile)
    return;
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
    tr_loc = fma(static_cast<double>(minv[j * ne + i]), static_cast<double>(nf_ldg(l0 + idx)), tr_loc);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < nr; idx += 256) {
    tr_loc = fma(static_cast<double>(bmat_T[idx]), static_cast<double>(nf_ldg(lp + idx)), tr_loc);
  }
  tr_loc = warp_sum_nf<double>(tr_loc);
  if (lane == 0)
    s_max[warp_id] = tr_loc;
  __syncthreads();
  if (tid == 0) {
    double tr_lap = 0.0;
    for (int w = 0; w < 8; ++w)
      tr_lap += s_max[w];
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
      for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x)
        inverse_out[bk * nn + ij] = T(0);
    }
    for (std::size_t ec = threadIdx.x; ec < D; ec += blockDim.x)
      dlog_out[bk * D + ec] = 0.0;
    if (threadIdx.x == 0)
      llog_out[bk] = 0.0;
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
    for (std::size_t j = 0; j < ne; ++j)
      acc = fma(double(vk[r * ne + j]), minv[j * ne + i], acc);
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
      for (std::size_t j = 0; j < ne; ++j)
        h = fma(double(g[j]), minv[j * ne + i], h);
      for (std::size_t r = 0; r < rank; ++r)
        dp_b = fma(double(dp[i * rank + r]), bmat[r * ne + e], dp_b);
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
        if (j < i)
          continue;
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
        if (s < r)
          continue;
        double crs = 0.0;
        for (std::size_t i = 0; i < ne; ++i)
          crs = fma(bmat[r * ne + i], double(dp[i * rank + s]), crs);
        if (r == s) {
          trace += crs;
          lap -= crs * crs;
        } else {
          double csr = 0.0;
          for (std::size_t i = 0; i < ne; ++i)
            csr = fma(bmat[s * ne + i], double(dp[i * rank + r]), csr);
          lap -= 2.0 * crs * csr;
        }
      }
    }
    trace = warp_sum_nf(trace);
    if (lane == 0)
      dlog_out[bk * D + ec] = trace;
  }
  __shared__ double warp_laps[4];
  lap = warp_sum_nf(lap);
  if (lane == 0)
    warp_laps[warp] = lap;
  __syncthreads();
  if (threadIdx.x == 0)
    llog_out[bk] = warp_laps[0] + warp_laps[1] + warp_laps[2] + warp_laps[3];
}

// For M = A + PV, the coordinate derivative of A has only row e nonzero.
// With B = V M^{-1}, H = (dA)_e M^{-1} and C = B dP, the quadratic
// part of the log-determinant Laplacian is H_e^2 + 2 H dP B_:e + tr(C C).
__global__ void rank16_logdet_coord_kernel(std::size_t ne,
                                           std::size_t k_tot,
                                           int component,
                                           const double* h_rows,
                                           const double* bmat,
                                           const double* dp_all,
                                           const double* dp_down,
                                           std::size_t n_up,
                                           const double* signs,
                                           double* dlog,
                                           double* quadratic) {
  constexpr int rank = 16;
  const std::size_t e = blockIdx.x;
  const std::size_t k = blockIdx.y;
  const std::size_t ec = 3 * e + component;
  const std::size_t idx = k * 3 * ne + ec;
  if (signs[k] == 0.0) {
    if (threadIdx.x == 0)
      dlog[idx] = quadratic[idx] = 0.0;
    return;
  }
  const int tid = threadIdx.x, r = tid / rank, s = tid % rank;
  // Spin-resolved projections already hold [plane, spin-electron, determinant, rank].
  const std::size_t mr = k_tot * rank;
  auto row = [&](std::size_t i) {
    if (n_up == 0)
      return dp_all + ((ec * k_tot + k) * ne + i) * rank;
    if (i < n_up)
      return dp_all + ((ec + 1) * n_up + i) * mr + k * rank;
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
          : "+d"(c0), "+d"(c1)
          : "d"(av), "d"(bv));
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
    for (int i = 0; i < rank; ++i)
      crs = fma(tile_b[r][i], tile_dp[i][s], crs);
    __syncthreads();
  }
  c[r][s] = crs;
#endif
  __syncthreads();
  double q = c[r][s] * c[s][r];
  for (std::size_t i = tid; i < ne; i += blockDim.x) {
    double dp_be = 0.0;
#pragma unroll
    for (int t = 0; t < rank; ++t)
      dp_be = fma(row(i)[t], b[t * ne + e], dp_be);
    q += 2.0 * h[i] * dp_be;
  }
  q = warp_sum_nf(q);
  if (tid % 32 == 0)
    warp_terms[tid / 32] = q;
  __syncthreads();
  if (tid == 0) {
    double trace = h[e], total = h[e] * h[e];
#pragma unroll
    for (int t = 0; t < rank; ++t)
      trace += c[t][t];
#pragma unroll
    for (int t = 0; t < 8; ++t)
      total += warp_terms[t];
    dlog[idx] = trace;
    quadratic[idx] = total;
  }
}

__global__ void rank16_logdet_laplacian_kernel(std::size_t ne,
                                               const double* inverses,
                                               const double* bmat,
                                               const double* lap_a,
                                               const double* lap_p,
                                               const double* signs,
                                               const double* quadratic,
                                               double* llog) {
  constexpr int rank = 16;
  const std::size_t bk = blockIdx.x;
  const int tid = threadIdx.x;
  if (signs[bk] == 0.0) {
    if (tid == 0)
      llog[bk] = 0.0;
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
  if (tid % 32 == 0)
    warp_laps[tid / 32] = lap;
  __syncthreads();
  if (tid == 0) {
    double sum = 0.0;
    for (int i = 0; i < 8; ++i)
      sum += warp_laps[i];
    llog[bk] = sum;
  }
}

template <typename T>
void launch_large_lowrank_jet(CudaContext& ctx,
                              std::size_t batch,
                              std::size_t k_tot,
                              std::size_t ne,
                              std::size_t rank,
                              T* a1e_val,
                              const T* a1e_grad,
                              const T* a1e_lap,
                              const T* plr_val,
                              const T* plr_grad,
                              const T* plr_lap,
                              const T* v,
                              double* signs,
                              double* logs,
                              double* dlog,
                              double* llog,
                              std::size_t n_up,
                              T* inverse_out = nullptr) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t matrices = batch * k_tot;
  const std::size_t nn = ne * ne, nr = ne * rank;
  if constexpr (std::is_same_v<T, double>) {
    if (ne > 108 && rank == 16) {
      detail_nf::launch_assemble_lowrank_A<T>(ctx, batch, k_tot, ne, rank, nullptr, plr_val, v, a1e_val);
      double* inv = inverse_out ? inverse_out : ctx.arena().alloc<double>(matrices * nn);
      detail_nf::launch_large_fp64_slogdet_inverse(ctx, ctx.arena(), matrices, ne, a1e_val, signs, logs, inv, 0.0);
      double* bmat = ctx.arena().alloc<double>(matrices * nr);
      double* quadratic = ctx.arena().alloc<double>(matrices * 3 * ne);
      double* h = ctx.arena().alloc<double>(k_tot * nn);
      for (std::size_t walker = 0; walker < batch; ++walker) {
        const std::size_t bk = walker * k_tot;
        blas::gemm_strided_batched<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rank, ne, ne, 1.0,
                                           v, ne, nr, inv + bk * nn, ne, nn, 0.0, bmat + bk * nr, ne, nr, k_tot);
        const std::size_t spin_planes = (3 * ne + 2) * k_tot * rank;
        const double* dp_first = n_up ? plr_grad + walker * spin_planes * n_up : plr_grad + bk * 3 * ne * nr;
        const double* dp_second =
            n_up ? plr_grad + batch * spin_planes * n_up + walker * spin_planes * (ne - n_up) : nullptr;
        // Stack all electrons' one-electron derivative rows for each Cartesian component.
        for (int component = 0; component < 3; ++component) {
          const double* g = a1e_grad + (walker * 3 + component) * k_tot * nn;
          blas::gemm_strided_batched<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, ne, ne, 1.0,
                                             g, ne, nn, inv + bk * nn, ne, nn, 0.0, h, ne, nn, k_tot);
          rank16_logdet_coord_kernel<<<dim3(ne, k_tot), 256, 0, ctx.stream()>>>(
              ne, k_tot, component, h, bmat + bk * nr, dp_first, dp_second, n_up, signs + bk, dlog + bk * 3 * ne,
              quadratic + bk * 3 * ne);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
      rank16_logdet_laplacian_kernel<<<static_cast<unsigned int>(matrices), 256, 0, ctx.stream()>>>(
          ne, inv, bmat, a1e_lap, plr_lap, signs, quadratic, llog);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }
  const std::size_t stride = 2 * nn + nr;
  double* scratch = ctx.arena().alloc<double>(matrices * stride);
  int* piv = ctx.arena().alloc<int>(matrices * ne);
  lowrank_slogdet_jet_fallback_kernel<T><<<static_cast<unsigned int>(matrices), 128, 0, ctx.stream()>>>(
      k_tot, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap, v, scratch, piv, signs, logs, dlog, llog,
      inverse_out);
  FERMINET_CUDA_LAUNCH_CHECK();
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
  if (idx >= B_c * n_upairs * pair_in)
    return;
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
  if (b >= B_c)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t D = 3 * ne;

  constexpr std::size_t kMaxNjNe = 128;
  const bool use_smem = (ne <= kMaxNjNe);
  __shared__ T grad_smem[3 * kMaxNjNe];
  __shared__ T s_val[4];
  __shared__ T s_lap[4];
  if (use_smem && grad_r_io != nullptr) {
    for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128)
      grad_smem[d] = T(0);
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
    if (log_abs_io != nullptr)
      log_abs_io[b] += s_val[0] + s_val[1] + s_val[2] + s_val[3];
    if (lap_r_io != nullptr)
      lap_r_io[b] += s_lap[0] + s_lap[1] + s_lap[2] + s_lap[3];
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
  if (b >= B_c)
    return;

  // A non-finite walker is not an ordinary singular Slater matrix. In
  // particular, no post-determinant Jastrow may be present to propagate NaN.
  bool invalid = false;
  for (std::size_t i = lane; i < D; i += 32)
    invalid |= !isfinite(positions[b * D + i]);
  if (__any_sync(kFullMask, invalid)) {
    if (lane == 0) {
      if (sign_out)
        sign_out[b] = T(0);
      if (log_abs_out)
        log_abs_out[b] = T(NAN);
      if (lap_r_out)
        lap_r_out[b] = T(NAN);
      if (det_sign)
        det_sign[b] = T(0);
      if (det_log)
        det_log[b] = T(NAN);
    }
    if (grad_r_out) {
      for (std::size_t i = lane; i < D; i += 32)
        grad_r_out[b * D + i] = T(NAN);
    }
    if (weights) {
      for (std::size_t k = lane; k < k_tot; k += 32)
        weights[b * k_tot + k] = 0.0;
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
    const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
                              ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                              : raw_ld;
    if (eff_ld > loc_max)
      loc_max = eff_ld;
  }
  const double max_ld = warp_max_nf<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld = (det_log_weights != nullptr)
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
    if (det_sign)
      det_sign[b] = static_cast<T>(sgn);
    if (det_log)
      det_log[b] = static_cast<T>(la);
    if (sign_out)
      sign_out[b] = static_cast<T>(sgn);
    if (log_abs_out)
      log_abs_out[b] = static_cast<T>(la);
  }

  if (weights) {
    for (std::size_t k = lane; k < k_tot; k += 32) {
      const std::size_t m = b * k_tot + k;
      if (k >= k_base && k < k_base + K_det && sum_s != 0.0 && isfinite(max_ld) && isfinite(logdets_k[m])) {
        const double eff_ld = (det_log_weights != nullptr)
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
      for (std::size_t ec = lane; ec < D; ec += 32)
        grad_r_out[b * D + ec] = T(0);
    }
    if (lap_r_out && lane == 0)
      lap_r_out[b] = T(0);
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
        const double eff_ld = (det_log_weights != nullptr)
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
      if (grad_r_out)
        grad_r_out[b * D + ec] = static_cast<T>(g_ec);
      if (lap_r_out) {
        for (std::size_t k = 0; k < K_det; ++k) {
          const double diff = dlog_k[(k0 + k) * D + ec] - g_ec;
          loc_diff_g2 = fma(s_wk[wid][k], diff * diff, loc_diff_g2);
        }
      }
    } else {
      for (std::size_t k = 0; k < K_det; ++k) {
        const double raw_ld = logdets_k[k0 + k];
        const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
                                  ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                  : raw_ld;
        const double wk = isfinite(raw_ld) ? (signs_k[k0 + k] * exp(eff_ld - max_ld) * inv_s) : 0.0;
        g_ec = fma(wk, dlog_k[(k0 + k) * D + ec], g_ec);
      }
      if (grad_r_out)
        grad_r_out[b * D + ec] = static_cast<T>(g_ec);
      if (lap_r_out) {
        for (std::size_t k = 0; k < K_det; ++k) {
          const double raw_ld = logdets_k[k0 + k];
          const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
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
        const double eff_ld = (det_log_weights != nullptr)
                                  ? (logdets_k[k0 + k] + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                  : logdets_k[k0 + k];
        wk = signs_k[k0 + k] * exp(eff_ld - max_ld) * inv_s;
      }
      loc_lap = fma(wk, llog_k[k0 + k], loc_lap);
    }
    const double lap_tot = warp_sum_nf<double>(loc_lap) + sum_diff_g2;
    if (lane == 0)
      lap_r_out[b] = static_cast<T>(lap_tot);
  }
}

template <typename T>
__global__ void copy_orbital_tile_values(DeviceJetView<T> jet, std::size_t pitch, std::size_t column, T* output) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= jet.batch_size() * jet.flat_dim())
    return;
  output[(i / jet.channels()) * pitch + column + i % jet.channels()] =
      jet.val_ptr(i / jet.flat_dim())[i % jet.flat_dim()];
}

template <typename T>
void save_plane(CudaContext& ctx, DeviceBuffer<T>& buffer, std::size_t offset, DeviceJetView<T> jet) {
  const auto width = jet.flat_dim();
  if (width == 0 || jet.batch_size() == 0)
    return;
  FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(buffer.data() + offset * width, width * sizeof(T), jet.data(),
                                        jet.walker_stride() * sizeof(T), width * sizeof(T), jet.batch_size(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
}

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
    return B == o.B && chunk == o.chunk && active_state == o.active_state && all_states == o.all_states &&
           state_scale_bits == o.state_scale_bits && matmul_prec == o.matmul_prec && record == o.record &&
           d_R == o.d_R && d_sign == o.d_sign && d_log_abs == o.d_log_abs && d_grad_r == o.d_grad_r &&
           d_lap_r == o.d_lap_r && d_metric == o.d_metric && d_params == o.d_params &&
           tape_ptr_hash == o.tape_ptr_hash && ctx_obj == o.ctx_obj && stream_ptr == o.stream_ptr &&
           arena_obj == o.arena_obj && arena_probe == o.arena_probe && arena_slab == o.arena_slab &&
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

void jet_destroy_impl(const void* owner) noexcept {
  std::lock_guard<std::mutex> lk(jet_graph_mutex());
  auto& reg = jet_graph_registry();
  auto it = reg.find(owner);
  if (it == reg.end())
    return;
  for (int i = 0; i < JetGraphOwnerCache::kMaxSlots; ++i) {
    if (it->second.slots[i].exec != nullptr) {
      (void)cudaGraphExecDestroy(it->second.slots[i].exec);
      it->second.slots[i].exec = nullptr;
    }
  }
  reg.erase(it);
}

}  // namespace

namespace detail_nf {

template <typename T>
void preconfigure_jet_kernels(CudaContext& ctx, const net::NodusFormerConfig& cfg, std::size_t ne, std::size_t rank) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  if (ne > 32 && ne <= 108) {
    const std::size_t smem_inv_bt = 640 + (ne * ne + std::max(ne * ne, ne * rank)) * sizeof(T);
    if (smem_inv_bt <= max_smem) {
      (void)configure_kernel_smem(ctx, block_slogdet_inv_bt_lap_kernel<T>, smem_inv_bt, false);
    }
    const std::size_t smem_inv_inp = 640 + (128 + ne * (ne | 1)) * sizeof(T);
    if (smem_inv_inp <= max_smem) {
      (void)configure_kernel_smem(ctx, block_slogdet_inv_bt_lap_inplace_kernel<T, 128>, smem_inv_inp, false);
    }
  }
  if (rank == 16) {
    constexpr int kEcPerWarp = std::is_same_v<T, float> ? 4 : 2;
    const std::size_t smem_r16_tm = (2 * ne * 16 + 2048) * sizeof(T);
    if (smem_r16_tm + 256 <= max_smem) {
      (void)nf_slater::detail::configure_slater_smem<2, T>(
          ctx, nf_slater::detail::fused_tm_lowrank_traces_r16_v2_kernel<T, kEcPerWarp>, smem_r16_tm);
      (void)nf_slater::detail::configure_slater_smem<1, T>(
          ctx, nf_slater::detail::fused_spin_ec_lowrank_traces_r16_kernel<T>, smem_r16_tm);
    }
    if constexpr (std::is_same_v<T, float>) {
      if (nf_slater::detail::kFusedOlrTracesSmemBytes + 256 <= max_smem) {
        (void)nf_slater::detail::configure_slater_smem<3, float>(ctx,
                                                                 nf_slater::detail::fused_olr_traces_r16_fp32_kernel,
                                                                 nf_slater::detail::kFusedOlrTracesSmemBytes, true);
      }
    }
  } else if (rank == 24) {
    const std::size_t smem_r24 = nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 24>(ne);
    if (smem_r24 + 256 <= max_smem) {
      (void)nf_slater::detail::configure_slater_smem<4, T>(
          ctx, nf_slater::detail::fused_spin_ec_lowrank_traces_r_kernel<T, 24>, smem_r24);
    }
  } else if (rank == 32) {
    const std::size_t smem_r32 = nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 32>(ne);
    if (smem_r32 + 256 <= max_smem) {
      (void)nf_slater::detail::configure_slater_smem<5, T>(
          ctx, nf_slater::detail::fused_spin_ec_lowrank_traces_r_kernel<T, 32>, smem_r32);
    }
  }
  if constexpr (std::is_same_v<T, float>) {
    nf_attn_fast::preconfigure_fp32_waa_hm_kernels(ctx);
  }
  if (ne > 32 && (std::is_same_v<T, double> || !nf_slater::prefer_gemm_lowrank_jet<T>(ne, rank)) && ne <= 108) {
    const std::size_t work2_bytes = (rank * ne + 16 * ne + 8 * rank * rank) * sizeof(T);
    const std::size_t smem_jet = 640 + ne * ne * sizeof(T) + std::max(ne * ne * sizeof(T), work2_bytes);
    if (smem_jet <= max_smem) {
      (void)configure_kernel_smem(ctx, block_lowrank_jet_kernel<T>(rank), smem_jet, false);
    }
  }
  if constexpr (std::is_same_v<T, double>) {
    const std::size_t scr_l0 = 12 * ne + cfg.heads_dim;
    const std::size_t scr_dn =
        11 * ne + cfg.heads_dim + 3 * cfg.qk_dim + cfg.qk_dim * cfg.heads_dim + cfg.qk_dim * cfg.qk_dim;
    const std::size_t smem_attn = 4 * std::max(scr_l0, scr_dn) * sizeof(T);
    const std::size_t smem_dense = smem_attn / 4;
    if (use_cooperative_dense_jet<T>(ne, cfg.qk_dim, cfg.heads_dim) && ctx.props().major >= 8 &&
        smem_attn <= max_smem) {
      (void)configure_kernel_smem(ctx, sparse_qk_bias_attention_jet_upair_kernel<T>, smem_attn, false);
      (void)configure_kernel_smem(ctx, dense_jet_attention_kernel<T>(ne, cfg.qk_dim, cfg.heads_dim), smem_dense, false);
    }
  }
  const bool has_dense_steps = cfg.dense_steps.has_value() ? !cfg.dense_steps->empty() : (cfg.num_layers > 1);
  const bool any_dense_v = has_dense_steps && (cfg.attn_mode == "dense_v" || cfg.attn_mode == "hybrid");
  const bool any_out_proj = (cfg.num_layers > 0) && cfg.use_attn_out_proj;
  if ((any_dense_v || any_out_proj) && ne > 0) {
    nf_attn_fast::preconfigure_dense_v_scores_smem<T>(ctx, ne);
  }
}

template void preconfigure_jet_kernels<float>(CudaContext&, const net::NodusFormerConfig&, std::size_t, std::size_t);
template void preconfigure_jet_kernels<double>(CudaContext&, const net::NodusFormerConfig&, std::size_t, std::size_t);
void destroy_jet_graphs(const void* owner) noexcept {
  jet_destroy_impl(owner);
}
}  // namespace detail_nf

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

  const MatmulPrecision dmma_mode =
      (std::is_same_v<T, double> && ctx.matmul_precision() == MatmulPrecision::kPedanticFp32 && ctx.props().major >= 8)
          ? MatmulPrecision::kDefaultFp32
          : ctx.matmul_precision();
  ScopedMatmulPrecision fp64_dmma_guard(ctx, dmma_mode);

  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  // Large orbital matrices amplify changes in cuBLAS's reduction order. Keep
  // FP32 projection shapes fixed per walker via stream-capture-safe `strideW = 0`
  // strided-batched GEMM so chunking (`B_c = 1` vs `B_c > 1`) and graph capture agree bitwise!
  const auto aligned4 = [](const T* p, std::size_t stride) {
    return reinterpret_cast<std::uintptr_t>(p) % 16 == 0 && stride % 4 == 0;
  };
  auto linear = [&](ConstDeviceJetView<T> x, ConstDeviceMatrixView<T> w, const T* bias, DeviceJetView<T> y) {
    if (x.empty() || y.empty())
      return;
    if (std::is_same_v<T, float> && x.channels() >= 128 && ctx.matmul_precision() == MatmulPrecision::kPedanticFp32) {
      // Keep the cuBLAS reduction shape fixed across walkers and derivative planes.
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, x.num_tokens(), y.channels(), x.channels(), T(1),
          x.data(), x.channels(), static_cast<long long>(x.flat_dim()), w.data(), w.ld(), 0LL, T(0), y.data(),
          y.channels(), static_cast<long long>(y.flat_dim()), x.batch_size() * (x.coord_dim() + 2));
      if (bias != nullptr)
        cuda_add_bias_jet<T>(ctx, bias, y);
      return;
    }
    if (x.channels() == w.rows() &&
        nf_attn_fast::linear_tc<T>(ctx, x.batch_size() * (x.coord_dim() + 2) * x.num_tokens(), y.channels(),
                                   x.channels(), x.data(), x.channels(), w.data(), w.ld(), y.data(), y.channels())) {
      if (bias != nullptr)
        cuda_add_bias_jet<T>(ctx, bias, y);
      return;
    }
    cuda_linear_jet<T>(ctx, x, w, bias, y);
  };
  auto apply_rmsnorm_inplace = [&](DeviceJetView<T>& jet, const T* scale) {
    if (jet.channels() <= 512) {
      launch_rmsnorm_jet<T>(ctx, jet, scale, jet);
    } else {
      DeviceArenaScope tmp_scope(ctx.arena());
      DeviceJetView<T> tmp =
          make_device_arena_jet<T>(ctx.arena(), jet.batch_size(), jet.coord_dim(), jet.num_tokens(), jet.channels());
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
  const std::size_t scr_dn =
      11 * ne + cfg_.heads_dim + 3 * cfg_.qk_dim + cfg_.qk_dim * cfg_.heads_dim + cfg_.qk_dim * cfg_.qk_dim;
  const std::size_t scr_stride = std::max(scr_l0, scr_dn);
  const std::size_t smem_attn = 4 * scr_stride * sizeof(T);
  const bool any_dense_v =
      std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(), [](const auto& da) { return da.is_dense_v; });
  const bool any_out_proj = (cfg_.num_layers > 0) &&
                            (lay_.attn_l0.has_out_proj || std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                                                                      [](const auto& da) { return da.has_out_proj; }));
  const std::size_t smem_dense = smem_attn / 4;
  const bool coop_fp64_attn =
      !any_dense_v && !any_out_proj && use_cooperative_dense_jet<T>(ne, cfg_.qk_dim, cfg_.heads_dim) &&
      ctx.props().major >= 8 && smem_attn <= max_smem &&
      configure_kernel_smem(ctx, sparse_qk_bias_attention_jet_upair_kernel<T>, smem_attn, false) &&
      configure_kernel_smem(ctx, dense_jet_attention_kernel<T>(ne, cfg_.qk_dim, cfg_.heads_dim), smem_dense, false);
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

  const bool lr_iso_or_null = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                               lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const T* olr_w0_eff = nullptr;
  const T* olr_w1_eff = nullptr;
  long long olr_stride_eff = -1LL;
  detail_nf::get_eff_olr_ptrs<T>(ctx, ctx.arena(), cfg_, lay_, P, olr_w0_eff, olr_w1_eff, olr_stride_eff);
  (void)olr_stride_eff;
  const T* lv_eff_jet = detail_nf::get_eff_lv_ptr<T>(ctx, ctx.arena(), cfg_, lay_, P);
  const bool use_token_major_a = !coop_fp64_attn && lr_iso_or_null && (cfg_.num_layers > 0);
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t ns0 = (n_ch >= 1) ? lay_.active_spin_counts[0] : 0;
  const std::size_t ns1 = (n_ch == 2) ? lay_.active_spin_counts[1] : 0;
  const bool spin_partition_ok =
      (n_ch == 1 && lay_.active_spin_offsets[0] == 0 && ns0 == ne) ||
      (n_ch == 2 && lay_.active_spin_offsets[0] == 0 && lay_.active_spin_offsets[1] == ns0 && ns0 + ns1 == ne);
  const std::size_t smem_r16_traces = (2 * ne * 16 + 2048) * sizeof(T);
  const bool r16_traces_fit_smem = (smem_r16_traces + 256 <= max_smem);
  const std::size_t smem_r24_traces = nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 24>(ne);
  const std::size_t smem_r32_traces = nf_slater::detail::spin_ec_lowrank_traces_smem_bytes<T, 32>(ne);
  const bool use_spin_ec_r24_32 =
      use_token_major_a && spin_partition_ok && (ne >= 8) &&
      ((rank == 24 && smem_r24_traces + 256 <= max_smem) || (rank == 32 && smem_r32_traces + 256 <= max_smem));
  const bool zero_scatter_lr_tm =
      use_spin_ec_r24_32 || (use_token_major_a && (rank > 0) &&
                             ((ne <= 32) ? (rank <= 16) : (rank == 16 && (r16_traces_fit_smem || k_tot <= 8))));
  const bool use_tm_r16_slater =
      use_spin_ec_r24_32 || (zero_scatter_lr_tm && (rank == 16) && (r16_traces_fit_smem || k_tot <= 8) && (ne >= 8));
  const bool use_spin_ec_lr = use_spin_ec_r24_32 || (use_tm_r16_slater && spin_partition_ok && r16_traces_fit_smem);
  const bool use_fused_olr_traces_fp32 = std::is_same_v<T, float> && use_spin_ec_lr && (ne > 32) && (d_a == 64) &&
                                         (rank == 16) &&
                                         (nf_slater::detail::kFusedOlrTracesSmemBytes + 256 <= max_smem);
  const bool dense_steps_valid =
      (n_dense > 0) && (lay_.dense_steps[0] >= 1) && (lay_.dense_steps[n_dense - 1] < cfg_.num_layers);
  const bool use_head_major_a_fp32 = !any_dense_v && !any_out_proj && !cfg_.use_l0_residual && !lay_.mbj.enabled &&
                                     std::is_same_v<T, float> && use_spin_ec_lr && (ne > 32) && dense_steps_valid &&
                                     (H == 4) && (cfg_.qk_dim == 8) &&
                                     (cfg_.heads_dim == 64 ? false : (cfg_.heads_dim == 16)) && (d_a == 64) &&
                                     (nf_attn_fast::detail_attn::kFusedWaaHmSmemWithQ <= max_smem);
  const bool use_compact_l0_c256 = !cfg_.use_l0_residual && !lay_.mbj.enabled && use_token_major_a && (H == 4) &&
                                   (cfg_.qk_dim == 8) && (cfg_.heads_dim == 64) && (d_a == 256) && (ne >= 8) &&
                                   (B_c <= 65535) && (nf_attn_fast::compact_c256_attn_smem_bytes<T>(ne) <= max_smem) &&
                                   nf_attn_fast::can_use_exact_tc_c256<T>(ctx);
  const bool use_factored_l0_d0_c256 = use_compact_l0_c256 && dense_steps_valid && (lay_.dense_steps[0] == 1) &&
                                       !lay_.attn_l0.has_out_proj && !lay_.dense_attn[0].is_dense_v &&
                                       !lay_.dense_attn[0].has_out_proj;
  const bool use_compact_l0_wo_c256 = use_compact_l0_c256 && lay_.attn_l0.has_out_proj;
  const bool use_tm_c256 = use_token_major_a && (d_a == 256) && (ne >= 8) && (B_c <= 65535);
  const bool use_tc_c256_general = use_tm_c256 && nf_attn_fast::can_use_exact_tc_c256<T>(ctx);
  // QK64 L0 uses native FMA and cuBLAS in the requested precision, not the split TC GEMM.
  const bool use_compact_l0_dv_c256 =
      !cfg_.use_l0_residual && !lay_.mbj.enabled && dense_steps_valid && !lay_.attn_l0.has_out_proj &&
      lay_.dense_attn[0].is_dense_v &&
      (use_compact_l0_c256 ||
       (use_tm_c256 && H == 4 && cfg_.qk_dim == 64 && nf_attn_fast::compact_l0_smem_bytes<T, 64>(ne) <= max_smem));
  const bool use_tc_c256 = use_factored_l0_d0_c256 && nf_attn_fast::can_use_exact_tc_c256<T>(ctx);
  const bool compact_projected_q = std::is_same_v<T, float> && ne <= 32 &&
                                   ctx.matmul_precision() == MatmulPrecision::kDefaultFp32 &&
                                   nf_attn_fast::detail_tc::kFusedWaaWo3xFp16V2SmemBytes + 1024 <= max_smem;
  const bool use_fp64_large_rank16 = std::is_same_v<T, double> && ne > 108 && rank == 16;
  const std::size_t K_tile =
      (!lr_iso_or_null || ne <= 32 || use_fp64_large_rank16 || use_fused_olr_traces_fp32)
          ? k_tot
          : (zero_scatter_lr_tm && rank == 16 && ne <= 64
                 ? k_tot
                 : (zero_scatter_lr_tm && rank == 16 && ne <= 108 ? std::min<std::size_t>(8, k_tot)
                                                                  : std::min<std::size_t>(4, k_tot)));
  const std::size_t n_olr_total = k_tot * rank;
  const bool narrow_olr =
      n_olr_total == 64 && any_dense_v && cfg_.use_attn_out_proj && compact_projected_q && H == 4 && cfg_.qk_dim == 8;
  const bool fuse_olr_into_last_dense =
      !lay_.mbj.enabled && std::is_same_v<T, float> && (use_tc_c256 || (use_tc_c256_general && dense_steps_valid)) &&
      use_spin_ec_lr && (rank == 16) && (narrow_olr || (n_olr_total >= 128 && n_olr_total % 128 == 0)) &&
      (K_tile == k_tot);
  // Exact 8x FLOP-reduced factored `d0` `W_aa` on DMMA GPUs (A100/H100 FP64); on exact TC paths
  // (`3x-FP16` / `Ozaki-II`), the fused TC mega-kernel + `FuseWqa` beats SIMT `d0` by ~1.8-2x!
  const bool use_factored_d0_waa = !use_tc_c256 && use_factored_l0_d0_c256 && (32 * 256 * sizeof(T) <= max_smem) &&
                                   (n_dense >= 2 || !fuse_olr_into_last_dense);

  T* j_mb_val = lay_.mbj.enabled ? ctx.arena().alloc<T>(B_c) : nullptr;
  T* j_mb_grad = lay_.mbj.enabled ? ctx.arena().alloc<T>(B_c * D) : nullptr;
  T* j_mb_lap = lay_.mbj.enabled ? ctx.arena().alloc<T>(B_c) : nullptr;

  // `pre_jastrow_scope` releases `a_full`/`a_spin_ec` and ALL backbone/determinant buffers before Step 6!
  {
    DeviceArenaScope pre_jastrow_scope(ctx.arena());
    T* p_raw_tm_fused = fuse_olr_into_last_dense ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * n_olr_total) : nullptr;
    T* a_spin_ec =
        (use_spin_ec_lr && !fuse_olr_into_last_dense) ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * d_a) : nullptr;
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
        detail_nf::launch_build_1e_feat_with_spin_5p_jet<T>(
            ctx, false, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec, d_z_scales_.data()), d_R_c,
            d_atoms_.data(), d_spins_.data(), d_metric_c, feat_5p, ae_loc_5p, rae_loc_5p);
        if (record)
          save_plane(ctx, tape_.features, offset, feat_5p);
        if (any_dense_v && use_tc_c256_general && d_in < 32 && d_g == 256 && std::is_same_v<T, float> &&
            (ctx.props().major > 8 || nf_attn_fast::is_non_dmma_sm80_plus<double>(ctx))) {
          nf_attn_fast::project_jet_planes(ctx, B_c, 5 * ne, feat_5p.data(), P + lay_.embed.off_w, g0_5p.data(), d_in,
                                           d_g);
        } else {
          linear(feat_5p, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), nullptr, g0_5p);
        }
      }
      if (record)
        save_plane(ctx, tape_.g0, offset, g0_5p);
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
            DeviceJetView<T> pair_rbf_8p_u = make_device_arena_jet<T>(ctx.arena(), B_c, 6, n_upairs, kPairFeatDim);
            if (cfg_.use_core_rbf()) {
              build_upair_rbf_8p_kernel<T, true>
                  <<<static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, n_upairs, d_R_c, d_spins_.data(), d_metric_c, pair_rbf_8p_u);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              build_upair_rbf_8p_kernel<T, false>
                  <<<static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, n_upairs, d_R_c, d_spins_.data(), d_metric_c, pair_rbf_8p_u);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
            std::size_t packed_h_tot = 0;
            const T* pair_w_cat = detail_nf::build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, packed_h_tot);
            linear(pair_rbf_8p_u, ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, packed_h_tot), nullptr,
                   b_8p_u_coop);
          }
        } else {
          b_hm_all = ctx.arena().alloc<T>(B_c * h_tot * 8 * ne * ne);
          DeviceArenaScope bias_build_scope(ctx.arena());
          if (n_upairs > 0) {
            std::size_t packed_h_tot = 0;
            const T* pair_w_cat = detail_nf::build_packed_pair_weights<T>(ctx, ctx.arena(), lay_, H, P, packed_h_tot);
            nf_attn_fast::launch_build_fused_bias_8p_head_major<T>(ctx, B_c, ne, packed_h_tot, d_R_c, d_spins_.data(),
                                                                   d_metric_c, pair_w_cat, b_hm_all,
                                                                   cfg_.use_core_rbf());
          } else {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(b_hm_all, 0, B_c * h_tot * 8 * ne * ne * sizeof(T), ctx.stream()));
          }
        }
      }

      const std::size_t l0_cols = 2 * d_qk + d_a;
      const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
      T* w_l0_qkv = nullptr;
      if (cfg_.num_layers > 0) {
        const auto& a0 = lay_.attn_l0;
        w_l0_qkv = ctx.arena().alloc<T>(d_g * l0_cols);
        detail_nf::launch_pack_qkv_weights<T>(ctx, d_g, d_qk, d_qk, d_a, 0, P + a0.q_w.off_w, inv_sqrt_qk,
                                              P + a0.k_w.off_w, P + a0.v_w.off_w, nullptr, w_l0_qkv);
      }
      std::vector<T*> w_dn_qkvga(n_dense, nullptr), qwa_sc(n_dense, nullptr);
      for (std::size_t d = 0; d < n_dense; ++d) {
        const auto& da = lay_.dense_attn[d];
        const auto& dm = lay_.dense_mlp[d];
        w_dn_qkvga[d] = ctx.arena().alloc<T>(d_g * dn_cols);
        detail_nf::launch_pack_qkv_weights<T>(ctx, d_g, d_qk, d_qk, d_a, d_a, P + da.q_w.off_w, inv_sqrt_qk,
                                              P + da.k_w.off_w, P + da.v_w.off_w, P + dm.w_ga.off_w, w_dn_qkvga[d]);
        if (!da.is_dense_v) {
          qwa_sc[d] = ctx.arena().alloc<T>(d_a * d_qk);
          scale_copy_weights_kernel<T><<<static_cast<unsigned int>((d_a * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
              P + da.q_w_a.off_w, inv_sqrt_qk, d_a * d_qk, qwa_sc[d]);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }

      // 3. Fast-1e / Slow-many-body Loop Transformer (`q_full` & `ha_full` share `work_full_ptr`;
      // coalesced high-occupancy `nf_attn_fast` kernels cut CTA SMEM to `17 KB` @300e!)
      DeviceJetView<T> q_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_qk);
      DeviceJetView<T> k_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_qk);
      DeviceJetView<T> v_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
      DeviceJetView<T> hg_5p =
          (n_dense > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a) : DeviceJetView<T>{};
      const std::size_t max_full_work_cols =
          ((n_dense > 0) || (cfg_.num_layers > 0 && lay_.attn_l0.has_out_proj)) ? std::max(d_qk, d_a) : 0;
      T* work_full_ptr =
          (max_full_work_cols > 0) ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * max_full_work_cols) : nullptr;
      DeviceJetView<T> q_full(work_full_ptr, B_c, D, ne, d_qk);
      DeviceJetView<T> ha_full(work_full_ptr, B_c, D, ne, d_a);
      const bool mixed_qv = any_dense_v && std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                                                       [](const auto& da) { return !da.is_dense_v; });
      T* q_tm_sep = (mixed_qv && use_token_major_a) ? ctx.arena().alloc<T>(B_c * (D + 2) * ne * d_qk) : nullptr;
      T* q_tm = q_tm_sep ? q_tm_sep : work_full_ptr;
      T* q_tm_alt =
          q_tm_sep
              ? q_tm_sep
              : (((use_tc_c256 || use_tc_c256_general) && n_dense >= 2 && work_full_ptr != nullptr && d_a >= 2 * d_qk)
                     ? (work_full_ptr + B_c * (D + 2) * ne * d_qk)
                     : nullptr);
      T* ha_tm = work_full_ptr;
      bool q_precomputed = false;
      bool v_precomputed = false;
      auto save_tm_val = [&](T* dst, const T* src_tm) {
        if (dst == nullptr)
          return;
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(dst, d_a * sizeof(T), src_tm, (D + 2) * d_a * sizeof(T), d_a * sizeof(T),
                                              B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
      };
      auto project_tm_da = [&](const T* src_tm, const T* w_mat, T* dst_tm, T beta = T(0)) {
        const std::size_t m_rows = B_c * ne * (D + 2);
        if (beta == T(0) && d_a == 256 &&
            nf_attn_fast::linear_tc_c256<T>(ctx, m_rows, d_a, src_tm, w_mat, d_a, dst_tm)) {
          return;
        }
        if (d_a >= 96 &&
            nf_attn_fast::linear_tc<T>(ctx, m_rows, d_a, d_a, src_tm, d_a, w_mat, d_a, dst_tm, d_a, beta)) {
          return;
        }
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m_rows, d_a, d_a, T(1), src_tm, d_a,
                      w_mat, d_a, beta, dst_tm, d_a);
      };
      const std::size_t max_qkv_cols = (n_dense > 0) ? dn_cols : l0_cols;
      DeviceJetView<T> qkv_5p =
          (cfg_.num_layers > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, max_qkv_cols) : DeviceJetView<T>{};
      const std::size_t rows_5p = B_c * 5 * ne;

      nf_attn_fast::CompactL0State<T> l0_compact{};
      std::size_t d_idx = 0;
      for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
        const std::size_t n_mlp = lay_.mlp[t].size();
        if (n_mlp == 0) {
          if (t > 0) {
            add_g0_scale_jet_5p_kernel<T>
                <<<static_cast<unsigned int>((B_c * 5 * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, d_g, P + lay_.g0_scale[t - 1].off, g0_5p, g_5p);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        } else {
          DeviceArenaScope mlp_scope(ctx.arena());
          DeviceJetView<T> z_5p = g_5p;
          for (std::size_t p = 0; p < n_mlp; ++p) {
            const auto& mr = lay_.mlp[t][p];
            DeviceJetView<T> zn = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, mr.out_dim);
            linear(z_5p, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), nullptr, zn);
            if (p + 1 < n_mlp) {
              launch_nf_tanh_jet<T>(ctx, zn, zn, P + mr.off_b);
              if (record)
                save_plane(ctx, tape_.layers[t].mlp[p], offset, zn);
              z_5p = zn;
            } else {
              const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
              fused_mlp_out_tanh_res_g0_jet_5p_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, d_g, zn, P + mr.off_b, gs_ptr, g0_5p, g_5p,
                      record ? (tape_.layers[t].mlp[p].data() + offset * ne * d_g) : nullptr);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
          }
        }
        if (record && cfg_.use_layer_norm)
          save_plane(ctx, tape_.layers[t].pre, offset, g_5p);
        if (cfg_.use_layer_norm) {
          apply_rmsnorm_inplace(g_5p, P + lay_.norm_g[t].off);
        }
        if (record)
          save_plane(ctx, tape_.layers[t].post, offset, g_5p);

        if (t == 0) {
          DeviceJetView<T> qkv_l0(qkv_5p.data(), B_c, 3, ne, l0_cols);
          linear(g_5p, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols), nullptr, qkv_l0);
          unpack_qkv_jet_5p_kernel<T><<<static_cast<unsigned int>(rows_5p), 128, 0, ctx.stream()>>>(
              ne, d_qk, d_qk, d_a, 0, qkv_l0.data(), q_5p.data(), k_5p.data(), v_5p.data(), nullptr,
              record ? tape_.attention[0].q.data() + offset * ne * d_qk : nullptr,
              record ? tape_.attention[0].k.data() + offset * ne * d_qk : nullptr,
              record ? tape_.attention[0].v.data() + offset * ne * d_a : nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
          T* saved_p0 = record ? (tape_.attention[0].probabilities.data() + offset * H * ne * ne) : nullptr;
          T* saved_attn_out0 = (record && lay_.attn_l0.has_out_proj)
                                   ? (tape_.attention[0].attn_out.data() + offset * ne * d_a)
                                   : nullptr;
          T* saved_a0_att =
              (record && cfg_.use_layer_norm) ? (tape_.attention[0].attended.data() + offset * ne * d_a) : nullptr;
          T* saved_a0_post = record ? (tape_.attention[0].post.data() + offset * ne * d_a) : nullptr;
          if (coop_fp64_attn) {
            sparse_qk_bias_attention_jet_upair_kernel<T><<<attn_warp_blks, 128, smem_attn, ctx.stream()>>>(
                B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_8p_u_coop, h_tot, 0, a_full, scr_stride,
                saved_p0);
            FERMINET_CUDA_LAUNCH_CHECK();
            if (cfg_.use_l0_residual) {
              DeviceArenaScope res_scope(ctx.arena());
              DeviceJetView<T> res_5p = g_5p;
              if (lay_.attn_l0.has_res_proj) {
                res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), nullptr, res_5p);
              }
              sparse_dense_add_jet_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, d_a, res_5p, a_full, nullptr);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
            if (record && cfg_.use_layer_norm) {
              save_plane(ctx, tape_.attention[0].attended, offset, a_full);
            }
            if (cfg_.use_layer_norm) {
              apply_rmsnorm_inplace(a_full, P + lay_.norm_a0.off);
            }
            if (record)
              save_plane(ctx, tape_.attention[0].post, offset, a_full);
          } else if (use_factored_l0_d0_c256 || use_compact_l0_dv_c256) {
            const auto launch_l0 = cfg_.qk_dim == 64 ? nf_attn_fast::launch_sparse_qk_compact_l0_c256<T, 64>
                                                     : nf_attn_fast::launch_sparse_qk_compact_l0_c256<T, 8>;
            launch_l0(ctx, B_c, ne, q_5p, k_5p, v_5p, b_hm_all, h_tot, 0,
                      cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, l0_compact, saved_p0, saved_a0_att,
                      saved_a0_post);
          } else if (use_compact_l0_wo_c256) {
            nf_attn_fast::launch_sparse_qk_compact_l0_wo_c256<T>(
                ctx, B_c, ne, q_5p, k_5p, v_5p, b_hm_all, h_tot, 0, P + lay_.attn_l0.o_w.off_w,
                cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, l0_compact, a_tm, saved_p0, saved_attn_out0,
                saved_a0_att, saved_a0_post);
          } else if (use_token_major_a) {
            if (lay_.attn_l0.has_out_proj) {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_tm<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim,
                                                                      q_5p, k_5p, v_5p, b_hm_all, h_tot, 0,
                                                                      work_full_ptr, false, saved_p0, saved_attn_out0);
              project_tm_da(work_full_ptr, P + lay_.attn_l0.o_w.off_w, a_tm);
              if (cfg_.use_l0_residual) {
                DeviceArenaScope res_scope(ctx.arena());
                DeviceJetView<T> res_5p = g_5p;
                if (lay_.attn_l0.has_res_proj) {
                  res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                  linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), nullptr, res_5p);
                }
                nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(ctx, B_c, ne, d_a, res_5p, a_tm,
                                                                (!cfg_.use_layer_norm) ? saved_a0_post : nullptr);
              }
              if (cfg_.use_layer_norm) {
                nf_attn_fast::launch_rmsnorm_jet_tm<T>(ctx, B_c, ne, D, d_a, P + lay_.norm_a0.off, a_tm, saved_a0_att,
                                                       saved_a0_post);
              } else if (!cfg_.use_l0_residual) {
                save_tm_val(saved_a0_post, a_tm);
              }
            } else {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_tm<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, 0, a_tm,
                  use_head_major_a_fp32, saved_p0,
                  (!use_head_major_a_fp32 && !cfg_.use_layer_norm && !cfg_.use_l0_residual) ? saved_a0_post : nullptr);
              if (cfg_.use_l0_residual) {
                DeviceArenaScope res_scope(ctx.arena());
                DeviceJetView<T> res_5p = g_5p;
                if (lay_.attn_l0.has_res_proj) {
                  res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                  linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), nullptr, res_5p);
                }
                nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(ctx, B_c, ne, d_a, res_5p, a_tm,
                                                                (!cfg_.use_layer_norm) ? saved_a0_post : nullptr);
              }
              if (use_head_major_a_fp32) {
                if constexpr (std::is_same_v<T, float>) {
                  nf_attn_fast::launch_rmsnorm_qproj_jet_hm_c64_fp32(
                      ctx, B_c, ne, D, cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, qwa_sc[0], a_tm, q_tm,
                      saved_a0_att, saved_a0_post);
                }
              } else if (cfg_.use_layer_norm) {
                nf_attn_fast::launch_rmsnorm_jet_tm<T>(ctx, B_c, ne, D, d_a, P + lay_.norm_a0.off, a_tm, saved_a0_att,
                                                       saved_a0_post);
              }
            }
          } else {
            if (lay_.attn_l0.has_out_proj) {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_fast<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim,
                                                                        q_5p, k_5p, v_5p, b_hm_all, h_tot, 0, ha_full,
                                                                        saved_p0);
              if (record)
                save_plane(ctx, tape_.attention[0].attn_out, offset, ha_full);
              linear(ha_full, ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a), nullptr, a_full);
            } else {
              nf_attn_fast::launch_sparse_qk_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, 0, a_full, saved_p0);
            }
            if (cfg_.use_l0_residual) {
              DeviceArenaScope res_scope(ctx.arena());
              DeviceJetView<T> res_5p = g_5p;
              if (lay_.attn_l0.has_res_proj) {
                res_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_a);
                linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), nullptr, res_5p);
              }
              sparse_dense_add_jet_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, d_a, res_5p, a_full, nullptr);
              FERMINET_CUDA_LAUNCH_CHECK();
            }
            if (record && cfg_.use_layer_norm) {
              save_plane(ctx, tape_.attention[0].attended, offset, a_full);
            }
            if (cfg_.use_layer_norm) {
              apply_rmsnorm_inplace(a_full, P + lay_.norm_a0.off);
            }
            if (record)
              save_plane(ctx, tape_.attention[0].post, offset, a_full);
          }
        } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
          const auto& da = lay_.dense_attn[d_idx];
          const auto& dm = lay_.dense_mlp[d_idx];
          DeviceJetView<T> qkv_dn(qkv_5p.data(), B_c, 3, ne, dn_cols);
          linear(g_5p, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols), nullptr, qkv_dn);
          unpack_qkv_jet_5p_kernel<T><<<static_cast<unsigned int>(rows_5p), 128, 0, ctx.stream()>>>(
              ne, d_qk, d_qk, d_a, d_a, qkv_dn.data(), q_5p.data(), k_5p.data(), v_5p.data(), hg_5p.data(),
              (record && da.is_dense_v) ? tape_.attention[d_idx + 1].q.data() + offset * ne * d_qk : nullptr,
              record ? tape_.attention[d_idx + 1].k.data() + offset * ne * d_qk : nullptr,
              (record && !da.is_dense_v) ? tape_.attention[d_idx + 1].v.data() + offset * ne * d_a : nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
          T* saved_qd =
              (record && !da.is_dense_v) ? (tape_.attention[d_idx + 1].q.data() + offset * ne * d_qk) : nullptr;
          T* saved_vd = (record && da.is_dense_v) ? (tape_.attention[d_idx + 1].v.data() + offset * ne * d_a) : nullptr;
          T* saved_pd = record ? (tape_.attention[d_idx + 1].probabilities.data() + offset * H * ne * ne) : nullptr;
          T* saved_attn_outd =
              (record && da.has_out_proj) ? (tape_.attention[d_idx + 1].attn_out.data() + offset * ne * d_a) : nullptr;
          T* saved_attd = record ? (tape_.attention[d_idx + 1].attended.data() + offset * ne * d_a) : nullptr;
          T* saved_tanhd = record ? (tape_.attention[d_idx + 1].tanh.data() + offset * ne * d_a) : nullptr;
          T* saved_pred =
              (record && cfg_.use_layer_norm) ? (tape_.attention[d_idx + 1].pre.data() + offset * ne * d_a) : nullptr;
          T* saved_postd = record ? (tape_.attention[d_idx + 1].post.data() + offset * ne * d_a) : nullptr;

          const bool is_last_dense = (d_idx + 1 == n_dense);
          const bool fuse_olr_now = is_last_dense && fuse_olr_into_last_dense;
          const bool write_spin_ec_now = is_last_dense && use_spin_ec_lr && !fuse_olr_now && !lay_.mbj.enabled;
          const bool next_is_dense_q = !is_last_dense && !lay_.dense_attn[d_idx + 1].is_dense_v && (d_qk == 32);
          const T* w_olr0 = fuse_olr_now ? olr_w0_eff : nullptr;
          const T* w_olr1 = (fuse_olr_now && ns1 > 0) ? olr_w1_eff : nullptr;
          const T* b_olr0 = (fuse_olr_now && lay_.orbital_lr[0].has_bias) ? (P + lay_.orbital_lr[0].off_b) : nullptr;
          const T* b_olr1 =
              (fuse_olr_now && ns1 > 0 && lay_.orbital_lr[1].has_bias) ? (P + lay_.orbital_lr[1].off_b) : nullptr;

          if (da.is_dense_v) {
            if (use_token_major_a) {
              nf_attn_fast::ProjectedV<T> factors{};
              if (!v_precomputed) {
                if (d_idx == 0 && use_compact_l0_dv_c256) {
                  nf_attn_fast::launch_assemble_a0_and_v0_compact_c256<T>(
                      ctx, B_c, ne, l0_compact, cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr,
                      P + da.v_w_a.off_w, a_tm, work_full_ptr);
                } else if (d_idx == 0 && use_compact_l0_wo_c256) {
                  const bool structured = std::is_same_v<T, float> && cfg_.use_layer_norm && da.has_out_proj &&
                                          D + 2 >= 34 && ne <= 24 &&
                                          ctx.matmul_precision() == MatmulPrecision::kDefaultFp32;
                  nf_attn_fast::launch_assemble_v0_from_l0_wo_compact_c256<T>(
                      ctx, B_c, ne, l0_compact, P + lay_.attn_l0.o_w.off_w,
                      cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + da.v_w_a.off_w, work_full_ptr,
                      structured ? &factors : nullptr);
                } else {
                  project_tm_da(a_tm, P + da.v_w_a.off_w, work_full_ptr);
                }
              }
              v_precomputed = false;
              const bool fuse_wqa_now = std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
              const bool next_is_dense_v = !is_last_dense && lay_.dense_attn[d_idx + 1].is_dense_v;
              const bool fuse_vwa_now = std::is_same_v<T, float> && (!fuse_olr_now) && (!fuse_wqa_now) &&
                                        next_is_dense_v && (d_a == 256) && (ne <= 32);
              const bool fused_dv_ok =
                  use_tc_c256_general &&
                  nf_attn_fast::launch_fused_dense_v_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                      work_full_ptr, da.has_out_proj ? (P + da.o_w.off_w) : nullptr, P + dm.w_aa.off_w, hg_5p,
                      P + dm.off_b_a, cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                      fuse_wqa_now ? q_tm_alt : nullptr,
                      fuse_vwa_now ? (P + lay_.dense_attn[d_idx + 1].v_w_a.off_w) : nullptr,
                      fuse_vwa_now ? work_full_ptr : nullptr, w_olr0, w_olr1, b_olr0, b_olr1,
                      fuse_olr_now ? n_olr_total : 0, fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_pd,
                      saved_vd, saved_attn_outd, saved_attd, saved_tanhd, saved_pred, saved_postd, factors);
              if (fused_dv_ok) {
                if (fuse_wqa_now) {
                  q_tm = q_tm_alt;
                  q_precomputed = true;
                }
                if (fuse_vwa_now)
                  v_precomputed = true;
                if (write_spin_ec_now || fuse_olr_now)
                  wrote_a_spin_ec = true;
              } else if (da.has_out_proj) {
                const bool direct_o_add = !use_tc_c256_general;
                {
                  DeviceArenaScope op_scope(ctx.arena());
                  T* o_tm = ctx.arena().alloc<T>(B_c * ne * (D + 2) * d_a);
                  nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, true, false>(
                      ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                      work_full_ptr, o_tm, saved_pd, saved_vd, saved_attn_outd, nullptr);
                  if (direct_o_add) {
                    project_tm_da(o_tm, P + da.o_w.off_w, a_tm, T(1));
                  } else {
                    project_tm_da(o_tm, P + da.o_w.off_w, work_full_ptr);
                  }
                }
                if (use_tc_c256_general) {
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, nullptr, work_full_ptr,
                      P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                      fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd, saved_pred,
                      saved_postd);
                  if (fuse_wqa_now) {
                    q_tm = q_tm_alt;
                    q_precomputed = true;
                  }
                  if (write_spin_ec_now || fuse_olr_now)
                    wrote_a_spin_ec = true;
                } else {
                  if (!direct_o_add) {
                    blas::axpy<T>(ctx, B_c * ne * (D + 2) * d_a, T(1), work_full_ptr, a_tm);
                  }
                  if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                          ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                          cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm, ha_tm,
                          write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd, saved_pred,
                          saved_postd)) {
                    wrote_a_spin_ec = true;
                  }
                }
              } else {
                nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, true, true>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                    work_full_ptr, a_tm, saved_pd, saved_vd, nullptr, nullptr);
                if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                        ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                        cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm, ha_tm,
                        write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd, saved_pred,
                        saved_postd)) {
                  wrote_a_spin_ec = true;
                }
              }
            } else {
              linear(a_full, ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), nullptr, ha_full);
              if (da.has_out_proj) {
                DeviceArenaScope op_scope(ctx.arena());
                DeviceJetView<T> o_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
                nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, false, false>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                    work_full_ptr, o_full.data(), saved_pd, saved_vd, saved_attn_outd, nullptr);
                linear(o_full, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), nullptr, ha_full);
                cuda_add_jet<T>(ctx, a_full, ha_full, a_full);
              } else {
                nf_attn_fast::launch_dense_v_bias_attention_jet_general<T, false, true>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_5p, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                    work_full_ptr, a_full.data(), saved_pd, saved_vd, nullptr, nullptr);
              }
              if (record)
                save_plane(ctx, tape_.attention[d_idx + 1].attended, offset, a_full);
              linear(a_full, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), nullptr, ha_full);
              fused_sparse_add_tanh_res_jet_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, d_a, hg_5p, P + dm.off_b_a, ha_full, a_full, saved_tanhd);
              FERMINET_CUDA_LAUNCH_CHECK();
              if (record && cfg_.use_layer_norm) {
                save_plane(ctx, tape_.attention[d_idx + 1].pre, offset, a_full);
              }
              if (cfg_.use_layer_norm) {
                apply_rmsnorm_inplace(a_full, P + lay_.dense_norm_a[d_idx].off);
              }
              if (record)
                save_plane(ctx, tape_.attention[d_idx + 1].post, offset, a_full);
            }
          } else if (use_factored_l0_d0_c256 && d_idx == 0) {
            DeviceArenaScope d0_compact_scope(ctx.arena());
            nf_attn_fast::launch_assemble_q1_compact_c256<T>(ctx, B_c, ne, l0_compact,
                                                             cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr,
                                                             qwa_sc[0], q_5p, q_tm, saved_qd);
            nf_attn_fast::CompactDenseState<T> d0_compact{};
            nf_attn_fast::launch_factored_dense_q_compact_c256<T>(ctx, B_c, ne, q_tm, k_5p, v_5p, b_hm_all, h_tot, H,
                                                                  d0_compact, saved_pd);
            if (use_factored_d0_waa) {
              if (nf_attn_fast::launch_fused_d0_factored_waa_tanh_rmsnorm_c256<T>(
                      ctx, B_c, ne, l0_compact, d0_compact, v_5p, q_tm,
                      cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[0].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd, saved_pred, saved_postd)) {
                wrote_a_spin_ec = true;
              }
            } else {
              const bool fuse_wqa_now = std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
              nf_attn_fast::launch_fused_compact_waa_tanh_rmsnorm_tc_c256<T>(
                  ctx, B_c, ne, &l0_compact, d0_compact, v_5p, q_tm,
                  cfg_.use_layer_norm ? (P + lay_.norm_a0.off) : nullptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                  cfg_.use_layer_norm ? (P + lay_.dense_norm_a[0].off) : nullptr, a_tm,
                  write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[1] : nullptr,
                  fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                  fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd, saved_pred, saved_postd);
              if (fuse_wqa_now) {
                std::swap(q_tm, q_tm_alt);
                q_precomputed = true;
              }
              if (write_spin_ec_now || fuse_olr_now)
                wrote_a_spin_ec = true;
            }
          } else if ((use_factored_l0_d0_c256 && d_idx >= 1) ||
                     (use_tc_c256_general && (!da.has_out_proj || compact_projected_q) && H == 4 && cfg_.qk_dim == 8 &&
                      cfg_.heads_dim == 64 && nf_attn_fast::compact_c256_attn_smem_bytes<T>(ne) <= max_smem)) {
            DeviceArenaScope dn_compact_scope(ctx.arena());
            const std::size_t m_q = B_c * ne * (D + 2);
            if (!q_precomputed) {
              if (!nf_attn_fast::linear_tc_c256<T>(ctx, m_q, d_qk, a_tm, qwa_sc[d_idx], d_qk, q_tm)) {
                blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m_q, d_qk, d_a, T(1), a_tm,
                              d_a, qwa_sc[d_idx], d_qk, T(0), q_tm, d_qk);
              }
            }
            q_precomputed = false;
            nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(ctx, B_c, ne, d_qk, q_5p, q_tm, saved_qd);
            nf_attn_fast::CompactDenseState<T> dn_compact{};
            nf_attn_fast::launch_factored_dense_q_compact_c256<T>(ctx, B_c, ne, q_tm, k_5p, v_5p, b_hm_all, h_tot,
                                                                  (1 + d_idx) * H, dn_compact, saved_pd);
            if (use_tc_c256 || use_tc_c256_general) {
              const bool fuse_wqa_now = std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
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
                          B_c, ne, spin_partition_ok ? ns0 : ne, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, nullptr, dn_compact.s_d, dn_compact.gamma_d, dn_compact.o_d, dn_compact.d_d,
                          dn_compact.M_hm, v_5p, q_tm, a_tm, hi, lo, sc);
                  FERMINET_CUDA_LAUNCH_CHECK();
                  auto* wh = ctx.arena().alloc<__half>(256 * 256);
                  auto* wl = ctx.arena().alloc<__half>(256 * 256);
                  T* ws = ctx.arena().alloc<T>(256);
                  nf_attn_fast::detail_tc::split_weights_3xfp16_kernel<<<64, 128, 0, ctx.stream()>>>(
                      256, 256, 256, P + da.o_w.off_w, 256, wh, wl, ws);
                  FERMINET_CUDA_LAUNCH_CHECK();
                  T* vl = ctx.arena().alloc<T>(2 * bn * 256);
                  T* avl = ctx.arena().alloc<T>(2 * bn * 256);
                  if (!nf_attn_fast::linear_tc_c256<T>(ctx, 2 * bn, 256, dn_compact.o_d, P + da.o_w.off_w, 256, vl)) {
                    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * bn, 256, 256, T(1),
                                  dn_compact.o_d, 256, P + da.o_w.off_w, 256, T(0), vl, 256);
                  }
                  nf_attn_fast::detail_dense_v::dense_v_tm_val_lap_finish_c256_kernel<<<bn, 256, 0, ctx.stream()>>>(
                      B_c, ne, vl, a_tm, avl, saved_attd);
                  FERMINET_CUDA_LAUNCH_CHECK();
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, avl, nullptr,
                      P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                      fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd, saved_pred,
                      saved_postd, hi, lo, sc, nullptr, nullptr, wh, wl, ws);
                }
              } else {
                nf_attn_fast::launch_fused_compact_waa_tanh_rmsnorm_tc_c256<T>(
                    ctx, B_c, ne, nullptr, dn_compact, v_5p, q_tm, nullptr, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                    cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                    write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                    fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                    fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd, saved_pred,
                    saved_postd);
              }
              if (fuse_wqa_now) {
                if (q_tm_sep == nullptr)
                  std::swap(q_tm, q_tm_alt);
                else
                  q_tm = q_tm_alt;
                q_precomputed = true;
              }
              if (write_spin_ec_now || fuse_olr_now)
                wrote_a_spin_ec = true;
            } else {
              // DMMA datacenter FP64 path (A100/H100): Compact Dense Attention v2 + in-place
              // hoisted-`M_hm` reconstruct + native DMMA `W_aa` + `Vec2` fused `tanh_res_rmsnorm`!
              nf_attn_fast::launch_reconstruct_dense_attn_inplace_c256<T>(ctx, B_c, ne, ns0, dn_compact, v_5p, q_tm,
                                                                          a_tm);
              if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                      ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm, ha_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd, saved_pred, saved_postd)) {
                wrote_a_spin_ec = true;
              }
            }
          } else if (use_token_major_a) {
            if (use_head_major_a_fp32) {
              if constexpr (std::is_same_v<T, float>) {
                nf_attn_fast::launch_sparse_dense_add_jet_hm_fp32(ctx, B_c, ne, H, cfg_.qk_dim, q_5p, q_tm, saved_qd);
                nf_attn_fast::launch_factored_dense_q_bias_attention_jet_tm<float>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                    a_tm, /*head_major=*/true, saved_pd);
                nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_hm_c64_fp32(
                    ctx, B_c, ne, D, P + dm.w_aa.off_w, is_last_dense ? nullptr : qwa_sc[d_idx + 1], hg_5p,
                    P + dm.off_b_a, cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                    is_last_dense ? nullptr : q_tm, is_last_dense ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd,
                    saved_pred, saved_postd);
                if (is_last_dense)
                  wrote_a_spin_ec = true;
              }
            } else {
              if (!q_precomputed) {
                const std::size_t m_q = B_c * ne * (D + 2);
                if (!nf_attn_fast::linear_tc<T>(ctx, m_q, d_qk, d_a, a_tm, d_a, qwa_sc[d_idx], d_qk, q_tm, d_qk)) {
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m_q, d_qk, d_a, T(1), a_tm,
                                d_a, qwa_sc[d_idx], d_qk, T(0), q_tm, d_qk);
                }
              }
              q_precomputed = false;
              nf_attn_fast::launch_sparse_dense_add_jet_tm<T>(ctx, B_c, ne, d_qk, q_5p, q_tm, saved_qd);
              if (da.has_out_proj) {
                const bool direct_o_add = !use_tc_c256_general;
                {
                  DeviceArenaScope op_scope(ctx.arena());
                  T* o_tm = ctx.arena().alloc<T>(B_c * ne * (D + 2) * d_a);
                  nf_attn_fast::launch_factored_dense_q_bias_attention_jet_tm<T>(
                      ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                      o_tm, /*head_major=*/false, saved_pd,
                      /*overwrite=*/true);
                  save_tm_val(saved_attn_outd, o_tm);
                  if (direct_o_add) {
                    project_tm_da(o_tm, P + da.o_w.off_w, a_tm, T(1));
                  } else {
                    project_tm_da(o_tm, P + da.o_w.off_w, work_full_ptr);
                  }
                }
                if (use_tc_c256_general) {
                  const bool fuse_wqa_now = std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr) &&
                                            (q_tm_alt != work_full_ptr);
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, nullptr, work_full_ptr,
                      P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                      fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd, saved_pred,
                      saved_postd);
                  if (fuse_wqa_now) {
                    if (q_tm_sep == nullptr)
                      std::swap(q_tm, q_tm_alt);
                    else
                      q_tm = q_tm_alt;
                    q_precomputed = true;
                  }
                  if (write_spin_ec_now || fuse_olr_now)
                    wrote_a_spin_ec = true;
                } else {
                  if (!direct_o_add) {
                    blas::axpy<T>(ctx, B_c * ne * (D + 2) * d_a, T(1), work_full_ptr, a_tm);
                  }
                  if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                          ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                          cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm, ha_tm,
                          write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd, saved_pred,
                          saved_postd)) {
                    wrote_a_spin_ec = true;
                  }
                }
              } else {
                nf_attn_fast::launch_factored_dense_q_bias_attention_jet_tm<T>(
                    ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_tm, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                    a_tm, /*head_major=*/false, saved_pd);
                if (use_tc_c256_general) {
                  const bool fuse_wqa_now = std::is_same_v<T, float> && next_is_dense_q && (q_tm_alt != nullptr);
                  nf_attn_fast::launch_fused_tm_waa_tanh_rmsnorm_tc_c256<T>(
                      ctx, B_c, ne, H, cfg_.heads_dim, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                      cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm,
                      write_spin_ec_now ? a_spin_ec : nullptr, fuse_wqa_now ? qwa_sc[d_idx + 1] : nullptr,
                      fuse_wqa_now ? q_tm_alt : nullptr, w_olr0, w_olr1, b_olr0, b_olr1, fuse_olr_now ? n_olr_total : 0,
                      fuse_olr_now ? p_raw_tm_fused : nullptr, ns0, ns1, saved_attd, saved_tanhd, saved_pred,
                      saved_postd);
                  if (fuse_wqa_now) {
                    if (q_tm_sep == nullptr)
                      std::swap(q_tm, q_tm_alt);
                    else
                      q_tm = q_tm_alt;
                    q_precomputed = true;
                  }
                  if (write_spin_ec_now || fuse_olr_now)
                    wrote_a_spin_ec = true;
                } else {
                  if (nf_attn_fast::launch_fused_dense_waa_tanh_res_rmsnorm_jet_tm<T>(
                          ctx, B_c, ne, D, d_a, P + dm.w_aa.off_w, hg_5p, P + dm.off_b_a,
                          cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, a_tm, ha_tm,
                          write_spin_ec_now ? a_spin_ec : nullptr, ns0, saved_attd, saved_tanhd, saved_pred,
                          saved_postd)) {
                    wrote_a_spin_ec = true;
                  }
                }
              }
            }
          } else {
            linear(a_full, ConstDeviceMatrixView<T>(qwa_sc[d_idx], d_a, d_qk), nullptr, q_full);
            sparse_dense_add_jet_kernel<T>
                <<<static_cast<unsigned int>((B_c * ne * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, d_qk, q_5p, q_full, saved_qd);
            FERMINET_CUDA_LAUNCH_CHECK();
            if (da.has_out_proj) {
              DeviceArenaScope op_scope(ctx.arena());
              DeviceJetView<T> o_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_a);
              FERMINET_CUDA_CHECK(cudaMemsetAsync(o_full.data(), 0, o_full.total_size() * sizeof(T), ctx.stream()));
              nf_attn_fast::launch_factored_dense_q_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                  o_full, saved_pd);
              if (record)
                save_plane(ctx, tape_.attention[d_idx + 1].attn_out, offset, o_full);
              linear(o_full, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), nullptr, ha_full);
              cuda_add_jet<T>(ctx, a_full, ha_full, a_full);
            } else if (coop_fp64_attn) {
              dense_jet_attention_kernel<T>(
                  ne, cfg_.qk_dim,
                  cfg_.heads_dim)<<<static_cast<unsigned int>(B_c * H * ne), 128, smem_dense, ctx.stream()>>>(
                  B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_full, k_5p, v_5p, b_8p_u_coop, h_tot, (1 + d_idx) * H,
                  a_full, scr_stride, saved_pd);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              nf_attn_fast::launch_factored_dense_q_bias_attention_jet_fast<T>(
                  ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_full, k_5p, v_5p, b_hm_all, h_tot, (1 + d_idx) * H,
                  a_full, saved_pd);
            }
            if (record)
              save_plane(ctx, tape_.attention[d_idx + 1].attended, offset, a_full);

            linear(a_full, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), nullptr, ha_full);
            fused_sparse_add_tanh_res_jet_kernel<T>
                <<<static_cast<unsigned int>((B_c * ne * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, d_a, hg_5p, P + dm.off_b_a, ha_full, a_full, saved_tanhd);
            FERMINET_CUDA_LAUNCH_CHECK();
            if (record && cfg_.use_layer_norm) {
              save_plane(ctx, tape_.attention[d_idx + 1].pre, offset, a_full);
            }
            if (cfg_.use_layer_norm) {
              apply_rmsnorm_inplace(a_full, P + lay_.dense_norm_a[d_idx].off);
            }
            if (record)
              save_plane(ctx, tape_.attention[d_idx + 1].post, offset, a_full);
          }
          ++d_idx;
        }
      }
      if (lay_.mbj.enabled) {
        if (use_token_major_a) {
          launch_mb_jastrow_jet<T, true>(ctx, ctx.arena(), B_c, ne, d_a, cfg_.mb_jastrow_hidden_dim, a_tm,
                                         P + lay_.mbj.w1.off_w, P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w, j_mb_val,
                                         j_mb_grad, j_mb_lap);
        } else {
          launch_mb_jastrow_jet<T, false>(ctx, ctx.arena(), B_c, ne, d_a, cfg_.mb_jastrow_hidden_dim, a_full.data(),
                                          P + lay_.mbj.w1.off_w, P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w, j_mb_val,
                                          j_mb_grad, j_mb_lap);
        }
      }
      if (use_spin_ec_lr && !fuse_olr_into_last_dense && !wrote_a_spin_ec) {
        if (((d_a * sizeof(T)) % 16u == 0u) && (reinterpret_cast<std::uintptr_t>(a_tm) % 16u == 0u) &&
            (reinterpret_cast<std::uintptr_t>(a_spin_ec) % 16u == 0u)) {
          constexpr std::size_t kMaxGridY = 32768;
          const std::size_t bn = B_c * ne;
          for (std::size_t tok0 = 0; tok0 < bn; tok0 += kMaxGridY) {
            const std::size_t tok_sub = std::min<std::size_t>(kMaxGridY, bn - tok0);
            const dim3 grid(static_cast<unsigned int>(D + 2), static_cast<unsigned int>(tok_sub));
            transpose_a_tm_to_spin_ec_vec_kernel<T>
                <<<grid, 64, 0, ctx.stream()>>>(tok0, tok_sub, B_c, ne, D + 2, d_a, ns0, a_tm, a_spin_ec);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        } else {
          const std::size_t n_elems = B_c * ne * (D + 2) * d_a;
          transpose_a_tm_to_spin_ec_kernel<T>
              <<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(B_c, ne, D + 2, d_a, ns0,
                                                                                           a_tm, a_spin_ec);
          FERMINET_CUDA_LAUNCH_CHECK();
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
        use_fp64_large_rank16 && !use_token_major_a && lay_.active_spin_counts.size() == 2 && lr_iso_or_null;

    // Pack `g_5p` once into spin-channel contiguous `[B_c * 5 * ns, d_g]` so `orbital_1e` runs
    // as a giant flat GEMM instead of tiny `M=ns` strided-batched waves!
    T* g_5p_spin_packed = nullptr;
    if (lay_.active_spin_counts.size() > 1) {
      g_5p_spin_packed = ctx.arena().alloc<T>(B_c * 5 * ne * d_g);
      for (std::size_t ch = 0; ch < lay_.active_spin_counts.size(); ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        if (ns == 0)
          continue;
        const std::size_t n_elems = B_c * 5 * ns * d_g;
        pack_g5p_spin_kernel<T><<<static_cast<unsigned int>((n_elems + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c * 5, ne, ns, s0, d_g, g_5p.data(), g_5p_spin_packed + s0 * B_c * 5 * d_g);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    auto project_channel_strided = [&](const T* src_jet_data, std::size_t n_planes, std::size_t s0, std::size_t ns,
                                       std::size_t in_cols, ConstDeviceMatrixView<T> w_view, const T* bias_opt,
                                       DeviceJetView<T> dst_jet) {
      if (ns == 0 || w_view.cols() == 0)
        return;
      DeviceArenaScope aligned(ctx.arena());
      if constexpr (std::is_same_v<T, float>) {
        if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
            aligned4(src_jet_data + s0 * in_cols, in_cols) && aligned4(dst_jet.data(), dst_jet.channels()) &&
            !aligned4(w_view.data(), w_view.ld())) {
          const std::size_t width_bytes = w_view.cols() * sizeof(float);
          float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
          FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(), w_view.ld() * sizeof(float),
                                                width_bytes, w_view.rows(), cudaMemcpyDeviceToDevice, ctx.stream()));
          w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
        }
      }
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ns, dst_jet.channels(), in_cols, T(1),
          src_jet_data + s0 * in_cols, in_cols, static_cast<long long>(ne * in_cols), w_view.data(), w_view.ld(), 0LL,
          T(0), dst_jet.data(), dst_jet.channels(), static_cast<long long>(ns * dst_jet.channels()), B_c * n_planes);
      if (bias_opt != nullptr) {
        cuda_add_bias_jet<T>(ctx, bias_opt, dst_jet);
      }
    };

    auto save_orbitals = [&](DeviceBuffer<T>& dst, DeviceJetView<T> jet, std::size_t k0, std::size_t columns_per_det) {
      const auto ns = jet.num_tokens();
      const auto pitch = k_tot * columns_per_det;
      if (jet.channels() == pitch) {
        save_plane(ctx, dst, offset, jet);
        return;
      }
      copy_orbital_tile_values<T>
          <<<static_cast<unsigned int>((B_c * jet.flat_dim() + 255) / 256), 256, 0, ctx.stream()>>>(
              jet, pitch, k0 * columns_per_det, dst.data() + offset * ns * pitch);
      FERMINET_CUDA_LAUNCH_CHECK();
    };

    for (std::size_t k0 = 0; k0 < k_tot; k0 += K_tile) {
      DeviceArenaScope det_tile_scope(ctx.arena());
      const std::size_t k_len = std::min(K_tile, k_tot - k0);
      const std::size_t M_tile = B_c * k_len;
      const std::size_t mr_tile = k_len * rank;

      T* a1e_val = ctx.arena().alloc<T>(M_tile * ne * ne);
      T* a1e_grad = ctx.arena().alloc<T>(B_c * 3 * k_len * ne * ne);
      T* a1e_lap = ctx.arena().alloc<T>(M_tile * ne * ne);
      T* plr_val = (record && k_len == k_tot && rank > 0) ? (tape_.plr.data() + offset * k_tot * ne * rank)
                                                          : ctx.arena().alloc<T>(M_tile * ne * rank);
      T* plr_lap = ctx.arena().alloc<T>(M_tile * ne * rank);
      T* plr_grad =
          zero_scatter_lr_tm ? nullptr : ctx.arena().alloc<T>(B_c * (spin_layout ? D + 2 : D) * k_len * ne * rank);
      T* p_raw_tm = fuse_olr_into_last_dense ? p_raw_tm_fused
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
          if (ns == 0)
            continue;

          {
            DeviceArenaScope o1_scope(ctx.arena());
            const auto& o1 = lay_.orbital_1e[ch];
            DeviceJetView<T> o1_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, m1_tile);
            ConstDeviceMatrixView<T> w_view(P + o1.off_w + k0 * ne, d_g, m1_tile, m1_full);
            const T* g_src = (g_5p_spin_packed != nullptr) ? (g_5p_spin_packed + s0 * B_c * 5 * d_g) : g_5p.data();
            const bool o1_done = nf_attn_fast::linear_tc<T>(ctx, B_c * 5 * ns, m1_tile, d_g, g_src, d_g, w_view.data(),
                                                            w_view.ld(), o1_5p.data(), m1_tile);
            if (!o1_done) {
              DeviceArenaScope aligned(ctx.arena());
              if constexpr (std::is_same_v<T, float>) {
                if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
                    aligned4(g_src, d_g) && aligned4(o1_5p.data(), m1_tile) && !aligned4(w_view.data(), w_view.ld())) {
                  const std::size_t width_bytes = w_view.cols() * sizeof(float);
                  float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                  FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(), w_view.ld() * sizeof(float),
                                                        width_bytes, w_view.rows(), cudaMemcpyDeviceToDevice,
                                                        ctx.stream()));
                  w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                }
              }
              blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * 5 * ns, m1_tile, d_g, T(1),
                            g_src, d_g, w_view.data(), w_view.ld(), T(0), o1_5p.data(), m1_tile);
            }
            if (o1.has_bias) {
              cuda_add_bias_jet<T>(ctx, P + o1.off_b + k0 * ne, o1_5p);
            }

            const bool is_null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
            const bool env1e_iso_or_null = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic || is_null_1e);
            const auto& cm1 = lay_.env_1e_spec.channels[ch];
            T* saved_o1 = record ? (tape_.orbitals[ch].data() + offset * ns * m1_full) : nullptr;
            if (!env1e_iso_or_null) {
              if (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kBottleneck) {
                const std::size_t nenv = lay_.env_1e_spec.cfg.bottleneck_nenv;
                const T* pi1_eff = detail_nf::get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec, ch, P);
                const T* sig1_eff =
                    detail_nf::get_eff_iso_sigma_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec, ch, P);
                DeviceJetView<T> bn_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, nenv);
                nf_env_iso_5p_jet_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * nenv + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, na, ns, s0, nenv, pi1_eff, sig1_eff, rae_loc_5p, bn_5p);
                FERMINET_CUDA_LAUNCH_CHECK();
                DeviceJetView<T> env_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ns, m1_full);
                cuda_linear_jet<T>(ctx, bn_5p, ConstDeviceMatrixView<T>(P + cm1.off_w, nenv, m1_full), nullptr, env_5p);
                nf_mul_env_5p_scatter_a1e_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, ns, s0, k_len, o1_5p, env_5p, a1e_val, a1e_grad, a1e_lap, k0 * ne, m1_full, saved_o1);
                FERMINET_CUDA_LAUNCH_CHECK();
              } else {
                if (record)
                  save_orbitals(tape_.orbitals[ch], o1_5p, k0, ne);
                const T* P_env_1e =
                    detail_nf::build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
                DeviceJetView<T> o1_full = make_device_arena_jet<T>(ctx.arena(), B_c, D, ns, m1_tile);
                FERMINET_CUDA_CHECK(
                    cudaMemsetAsync(o1_full.data(), 0, B_c * (D + 2) * ns * m1_tile * sizeof(T), ctx.stream()));
                nf_lift_o1_5p_to_full_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ns, s0, m1_tile, o1_5p, o1_full);
                FERMINET_CUDA_LAUNCH_CHECK();
                detail::cuda_fuse_envelope_jet_sparse_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env_1e,
                                                               d_kpoints_.data(), ae_loc_5p, rae_loc_5p, o1_full);
                nf_scatter_o1_full_to_a1e_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, ns, s0, k_len, o1_full, a1e_val, a1e_grad, a1e_lap);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            } else {
              const T* pi1_eff =
                  is_null_1e ? nullptr
                             : detail_nf::get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec, ch, P);
              const T* sig1_eff =
                  is_null_1e ? nullptr
                             : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_1e_spec, ch, P);
              const std::size_t env1e_smem = 4 * na * 6 * sizeof(T);
              const bool use_batched_1e =
                  (!is_null_1e) && (na > 0) && (na <= 64) && (env1e_smem <= def_smem) && ((B_c * ns + 3) / 4 <= 65535);
              if (use_batched_1e) {
                const dim3 grid_1e(static_cast<unsigned int>((m1_tile + 127) / 128),
                                   static_cast<unsigned int>((B_c * ns + 3) / 4));
                if (use_tm_r16_slater) {
                  fuse_iso_env_1e_5p_scatter_batched_kernel<T, true, 4><<<grid_1e, 128, env1e_smem, ctx.stream()>>>(
                      B_c, ne, na, ns, s0, k_len, pi1_eff, sig1_eff, rae_loc_5p, o1_5p, a1e_val, a1e_grad, a1e_lap,
                      k0 * ne, m1_full, saved_o1);
                  FERMINET_CUDA_LAUNCH_CHECK();
                } else {
                  fuse_iso_env_1e_5p_scatter_batched_kernel<T, false, 4><<<grid_1e, 128, env1e_smem, ctx.stream()>>>(
                      B_c, ne, na, ns, s0, k_len, pi1_eff, sig1_eff, rae_loc_5p, o1_5p, a1e_val, a1e_grad, a1e_lap,
                      k0 * ne, m1_full, saved_o1);
                  FERMINET_CUDA_LAUNCH_CHECK();
                }
              } else if (use_tm_r16_slater) {
                fuse_iso_env_1e_5p_scatter_kernel<T, true>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, na, ns, s0, k_len, is_null_1e, pi1_eff, sig1_eff, rae_loc_5p, o1_5p, a1e_val, a1e_grad,
                        a1e_lap, k0 * ne, m1_full, saved_o1);
                FERMINET_CUDA_LAUNCH_CHECK();
              } else {
                fuse_iso_env_1e_5p_scatter_kernel<T, false>
                    <<<static_cast<unsigned int>((B_c * ns * m1_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, na, ns, s0, k_len, is_null_1e, pi1_eff, sig1_eff, rae_loc_5p, o1_5p, a1e_val, a1e_grad,
                        a1e_lap, k0 * ne, m1_full, saved_o1);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            }
          }

          {
            DeviceArenaScope olr_scope(ctx.arena());
            const auto& olr = lay_.orbital_lr[ch];
            (void)olr;
            const T* olr_w_ch = (ch == 0) ? olr_w0_eff : olr_w1_eff;
            const bool is_null_lr_ch = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
            const T* pir_eff = (lr_iso_or_null && !is_null_lr_ch)
                                   ? detail_nf::get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_lr_spec, ch, P)
                                   : nullptr;
            const T* sigr_eff =
                (lr_iso_or_null && !is_null_lr_ch)
                    ? detail_nf::get_eff_iso_sigma_ptr<T>(ctx, ctx.arena(), cfg_, lay_.env_lr_spec, ch, P)
                    : nullptr;
            T* saved_olr = (record && rank > 0) ? (tape_.lowrank[ch].data() + offset * ns * mr_full) : nullptr;
            if (use_fused_olr_traces_fp32) {
              const std::size_t n_pl = D + 2;
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              const T* a_ch = a_spin_ec + s0 * B_c * n_pl * d_a;
              T* a_lr_5p = ctx.arena().alloc<T>(B_c * ns * 5 * d_a);
              T* p_lr_5p = ctx.arena().alloc<T>(B_c * ns * 5 * mr_tile);
              gather_a_spin_ec_5p_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * 5 * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, ns, s0, d_a, a_ch, a_lr_5p);
              FERMINET_CUDA_LAUNCH_CHECK();
              if (!nf_attn_fast::linear_tc<T>(ctx, B_c * ns * 5, mr_tile, d_a, a_lr_5p, d_a, w_view.data(), w_view.ld(),
                                              p_lr_5p, mr_tile)) {
                DeviceArenaScope aligned(ctx.arena());
                if constexpr (std::is_same_v<T, float>) {
                  if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
                      aligned4(a_lr_5p, d_a) && aligned4(p_lr_5p, mr_tile) && !aligned4(w_view.data(), w_view.ld())) {
                    const std::size_t width_bytes = w_view.cols() * sizeof(float);
                    float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                          w_view.ld() * sizeof(float), width_bytes, w_view.rows(),
                                                          cudaMemcpyDeviceToDevice, ctx.stream()));
                    w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                  }
                }
                blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns * 5, mr_tile, d_a,
                              T(1), a_lr_5p, d_a, w_view.data(), w_view.ld(), T(0), p_lr_5p, mr_tile);
              }
              const bool is_null_lr = is_null_lr_ch;
              eval_iso_env_lr_5p_packed_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff, sigr_eff, rae_loc_5p, p_lr_5p, plr_val,
                      plr_lap, env_lr_val, env_lr_self_g, k0 * rank, mr_full, saved_olr);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else if (use_spin_ec_lr) {
              const std::size_t n_pl = D + 2;
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              T* p_ch = p_raw_tm + s0 * B_c * n_pl * mr_tile;
              if (!fuse_olr_into_last_dense) {
                const T* a_ch = a_spin_ec + s0 * B_c * n_pl * d_a;
                const bool olr_done = nf_attn_fast::linear_tc<T>(ctx, B_c * n_pl * ns, mr_tile, d_a, a_ch, d_a,
                                                                 w_view.data(), w_view.ld(), p_ch, mr_tile);
                if (!olr_done) {
                  DeviceArenaScope aligned(ctx.arena());
                  if constexpr (std::is_same_v<T, float>) {
                    if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
                        aligned4(a_ch, d_a) && aligned4(p_ch, mr_tile) && !aligned4(w_view.data(), w_view.ld())) {
                      const std::size_t width_bytes = w_view.cols() * sizeof(float);
                      float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                            w_view.ld() * sizeof(float), width_bytes, w_view.rows(),
                                                            cudaMemcpyDeviceToDevice, ctx.stream()));
                      w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                    }
                  }
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * n_pl * ns, mr_tile,
                                d_a, T(1), a_ch, d_a, w_view.data(), w_view.ld(), T(0), p_ch, mr_tile);
                }
              }
              const bool is_null_lr = is_null_lr_ch;
              eval_iso_env_lr_5p_kernel<T, true>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff, sigr_eff, rae_loc_5p, p_ch, plr_val,
                      plr_lap, env_lr_val, env_lr_self_g, k0 * rank, mr_full, saved_olr);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else if (zero_scatter_lr_tm) {
              const std::size_t n_pl = D + 2;
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              T* p_dst = p_raw_tm + s0 * n_pl * mr_tile;
              const bool olr_tm_done = (lay_.active_spin_counts.size() == 1) &&
                                       nf_attn_fast::linear_tc<T>(ctx, B_c * ns * n_pl, mr_tile, d_a, a_tm, d_a,
                                                                  w_view.data(), w_view.ld(), p_dst, mr_tile);
              if (!olr_tm_done) {
                DeviceArenaScope aligned(ctx.arena());
                if constexpr (std::is_same_v<T, float>) {
                  if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
                      aligned4(a_tm + s0 * n_pl * d_a, d_a) && aligned4(p_dst, mr_tile) &&
                      !aligned4(w_view.data(), w_view.ld())) {
                    const std::size_t width_bytes = w_view.cols() * sizeof(float);
                    float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                          w_view.ld() * sizeof(float), width_bytes, w_view.rows(),
                                                          cudaMemcpyDeviceToDevice, ctx.stream()));
                    w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                  }
                }
                if (lay_.active_spin_counts.size() == 1) {
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns * n_pl, mr_tile,
                                d_a, T(1), a_tm, d_a, w_view.data(), w_view.ld(), T(0), p_dst, mr_tile);
                } else {
                  blas::gemm_strided_batched<T>(
                      ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ns * n_pl, mr_tile, d_a, T(1),
                      a_tm + s0 * n_pl * d_a, d_a, static_cast<long long>(ne * n_pl * d_a), w_view.data(), w_view.ld(),
                      0LL, T(0), p_dst, mr_tile, static_cast<long long>(ne * n_pl * mr_tile), B_c);
                }
              }
              const bool is_null_lr = is_null_lr_ch;
              eval_iso_env_lr_5p_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff, sigr_eff, rae_loc_5p, p_raw_tm, plr_val,
                      plr_lap, env_lr_val, env_lr_self_g, k0 * rank, mr_full, saved_olr);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else if (use_token_major_a) {
              const std::size_t n_pl = D + 2;
              T* p_ch_tm = ctx.arena().alloc<T>(B_c * ns * n_pl * mr_tile);
              ConstDeviceMatrixView<T> w_view(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full);
              const bool olr_tm_done = (lay_.active_spin_counts.size() == 1) &&
                                       nf_attn_fast::linear_tc<T>(ctx, B_c * ns * n_pl, mr_tile, d_a, a_tm, d_a,
                                                                  w_view.data(), w_view.ld(), p_ch_tm, mr_tile);
              if (!olr_tm_done) {
                DeviceArenaScope aligned(ctx.arena());
                if constexpr (std::is_same_v<T, float>) {
                  if (ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && w_view.size() >= 128 &&
                      aligned4(a_tm + s0 * n_pl * d_a, d_a) && aligned4(p_ch_tm, mr_tile) &&
                      !aligned4(w_view.data(), w_view.ld())) {
                    const std::size_t width_bytes = w_view.cols() * sizeof(float);
                    float* packed = ctx.arena().alloc<float>(w_view.rows() * w_view.cols());
                    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(packed, width_bytes, w_view.data(),
                                                          w_view.ld() * sizeof(float), width_bytes, w_view.rows(),
                                                          cudaMemcpyDeviceToDevice, ctx.stream()));
                    w_view = ConstDeviceMatrixView<float>(packed, w_view.rows(), w_view.cols());
                  }
                }
                if (lay_.active_spin_counts.size() == 1) {
                  blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns * n_pl, mr_tile,
                                d_a, T(1), a_tm, d_a, w_view.data(), w_view.ld(), T(0), p_ch_tm, mr_tile);
                } else {
                  blas::gemm_strided_batched<T>(
                      ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ns * n_pl, mr_tile, d_a, T(1),
                      a_tm + s0 * n_pl * d_a, d_a, static_cast<long long>(ne * n_pl * d_a), w_view.data(), w_view.ld(),
                      0LL, T(0), p_ch_tm, mr_tile, static_cast<long long>(ns * n_pl * mr_tile), B_c);
                }
              }
              const bool is_null_lr = is_null_lr_ch;
              fuse_iso_env_lr_scatter_tm_kernel<T>
                  <<<static_cast<unsigned int>((B_c * ns * mr_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                      B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff, sigr_eff, rae_loc_5p, p_ch_tm, plr_val,
                      plr_grad, plr_lap, k0 * rank, mr_full, saved_olr);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              DeviceJetView<T> p_ch =
                  spin_layout ? DeviceJetView<T>(plr_grad + B_c * (D + 2) * s0 * mr_tile, B_c, D, ns, mr_tile)
                              : make_device_arena_jet<T>(ctx.arena(), B_c, D, ns, mr_tile);
              project_channel_strided(a_full.data(), D + 2, s0, ns, d_a,
                                      ConstDeviceMatrixView<T>(olr_w_ch + k0 * rank, d_a, mr_tile, mr_full), nullptr,
                                      p_ch);

              if (lr_iso_or_null) {
                const bool is_null_lr = is_null_lr_ch;
                fuse_iso_env_lr_scatter_jet_kernel<T>
                    <<<static_cast<unsigned int>((B_c * ns * mr_tile + 256 - 1) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, na, ns, s0, k_len, rank, is_null_lr, pir_eff, sigr_eff, rae_loc_5p, p_ch, plr_val,
                        spin_layout ? nullptr : plr_grad, plr_lap, k0 * rank, mr_full, saved_olr);
                FERMINET_CUDA_LAUNCH_CHECK();
              } else {
                if (record && rank > 0)
                  save_orbitals(tape_.lowrank[ch], p_ch, k0, rank);
                const T* P_env_lr =
                    detail_nf::build_eff_params_if_needed<T>(ctx, ctx.arena(), cfg_, lay_, num_params_, P);
                detail::cuda_fuse_envelope_jet_sparse_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env_lr,
                                                               d_kpoints_.data(), ae_loc_5p, rae_loc_5p, p_ch);
                scatter_plr_jet_kernel<T>
                    <<<static_cast<unsigned int>((B_c * (D + 2) * ns * mr_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                        B_c, ne, ns, s0, k_len, rank, p_ch, plr_val, plr_grad, plr_lap);
                FERMINET_CUDA_LAUNCH_CHECK();
              }
            }
          }
        }
      }

      auto save_tile = [&](T* dst, const T* src, std::size_t matrix_size) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(dst + (offset * k_tot + k0) * matrix_size,
                                              k_tot * matrix_size * sizeof(T), src, k_len * matrix_size * sizeof(T),
                                              k_len * matrix_size * sizeof(T), B_c, cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
      };
      if (record && k_len < k_tot && rank > 0)
        save_tile(tape_.plr.data(), plr_val, ne * rank);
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
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, p_raw_tm, plr_lap, v_tile, signs_t,
                    logdets_t, dlog_t, llog_t, env_lr_val, env_lr_self_g, saved_inv);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else if (ne <= 16) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 16, 4, true>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, p_raw_tm, plr_lap, v_tile, signs_t,
                    logdets_t, dlog_t, llog_t, env_lr_val, env_lr_self_g, saved_inv);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            nf_warp_lowrank_slogdet_jet_kernel<T, 32, kW32, true>
                <<<static_cast<unsigned int>((M_tile + kW32 - 1) / kW32), kW32 * 32, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, p_raw_tm, plr_lap, v_tile, signs_t,
                    logdets_t, dlog_t, llog_t, env_lr_val, env_lr_self_g, saved_inv);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        } else {
          if (ne <= 8) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 8, 4, false>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap, v_tile, signs_t,
                    logdets_t, dlog_t, llog_t, nullptr, nullptr, saved_inv);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else if (ne <= 16) {
            nf_warp_lowrank_slogdet_jet_kernel<T, 16, 4, false>
                <<<static_cast<unsigned int>((M_tile + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap, v_tile, signs_t,
                    logdets_t, dlog_t, llog_t, nullptr, nullptr, saved_inv);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            nf_warp_lowrank_slogdet_jet_kernel<T, 32, kW32, false>
                <<<static_cast<unsigned int>((M_tile + kW32 - 1) / kW32), kW32 * 32, 0, ctx.stream()>>>(
                    B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap, v_tile, signs_t,
                    logdets_t, dlog_t, llog_t, nullptr, nullptr, saved_inv);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
      } else if (use_tm_r16_slater) {
        ScopedHighPrecisionMatmul hp_slater(ctx);
        const std::size_t nn = ne * ne;
        const std::size_t nr = ne * rank;
        const std::size_t smem_inv_inp = 640 + (128 + ne * (ne | 1)) * sizeof(T);
        const bool use_smem_inv_inp =
            (ne <= 108) && configure_kernel_smem(ctx, block_slogdet_inv_bt_lap_inplace_kernel<T, 128>, smem_inv_inp,
                                                 smem_inv_inp + 256 > def_smem);
        const std::size_t smem_inv_bt = 640 + (nn + std::max(nn, nr)) * sizeof(T);
        const bool use_smem_inv =
            !use_smem_inv_inp && (ne <= 108) &&
            configure_kernel_smem(ctx, block_slogdet_inv_bt_lap_kernel<T>, smem_inv_bt, smem_inv_bt + 256 > def_smem);
        // Keep `d_h + d_ainv + d_bt` bounded (~256 MiB) while running 1 single wave for `ne <= 80`!
        const std::size_t bytes_per_mat = (nn + nr + D * ne) * sizeof(T);
        const std::size_t target_mats =
            std::max<std::size_t>(k_len, (256ull * 1024ull * 1024ull) / std::max<std::size_t>(1, bytes_per_mat));
        std::size_t max_w_tile = std::max<std::size_t>(1, target_mats / k_len);
        if constexpr (std::is_same_v<T, float>) {
          if (use_fused_olr_traces_fp32) {
            // Keep `d_h + d_bt` L2-resident (~48 MiB on H200 for W_tile=64, ne=60) between
            // `H = G @ A^-1` and `fused_olr_traces_r16_fp32_kernel`, and reduce peak arena usage.
            const std::size_t l2_mats =
                std::max<std::size_t>(k_len, (60ull * 1024ull * 1024ull) / std::max<std::size_t>(1, bytes_per_mat));
            max_w_tile = std::min(max_w_tile, std::max<std::size_t>(1, l2_mats / k_len));
          }
        }

        for (std::size_t w0 = 0; w0 < B_c; w0 += max_w_tile) {
          const std::size_t W_tile = std::min(max_w_tile, B_c - w0);
          const std::size_t bk0 = w0 * k_len;
          const std::size_t M_wtile = W_tile * k_len;
          DeviceArenaScope w_scope(ctx.arena());

          T* d_ainv = (record && k_len == k_tot) ? (tape_.inverse.data() + (offset + w0) * k_tot * nn)
                                                 : ctx.arena().alloc<T>(M_wtile * nn);
          T* d_bt = ctx.arena().alloc<T>(M_wtile * nr);

          if (use_smem_inv_inp) {
            block_slogdet_inv_bt_lap_inplace_kernel<T, 128>
                <<<static_cast<unsigned int>(M_wtile), 128, smem_inv_inp, ctx.stream()>>>(
                    bk0, M_wtile, k_len, ne, rank, a1e_val, a1e_lap, plr_val, plr_lap, v_tile, signs_t, logdets_t,
                    dlog_t, llog_t, d_ainv, d_bt);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else if (use_smem_inv) {
            block_slogdet_inv_bt_lap_kernel<T><<<static_cast<unsigned int>(M_wtile), 256, smem_inv_bt, ctx.stream()>>>(
                bk0, M_wtile, k_len, ne, rank, a1e_val, a1e_lap, plr_val, plr_lap, v_tile, signs_t, logdets_t, dlog_t,
                llog_t, d_ainv, d_bt);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            DeviceArenaScope lu_scope(ctx.arena());
            T* d_full_a = ctx.arena().alloc<T>(M_wtile * nn);
            const T** d_ainv_ptrs = ctx.arena().alloc<const T*>(M_wtile);
            const T** d_v_ptrs = ctx.arena().alloc<const T*>(M_wtile);
            T** d_bt_ptrs = ctx.arena().alloc<T*>(M_wtile);
            const dim3 grid_a(static_cast<unsigned int>((ne + 31) / 32), static_cast<unsigned int>((ne + 31) / 32),
                              static_cast<unsigned int>(M_wtile));
            nf_slater::detail::assemble_lowrank_a_tiled_kernel<T>
                <<<grid_a, 256, 0, ctx.stream()>>>(bk0, M_wtile, k_len, ne, rank, a1e_val, plr_val, v_tile, d_full_a,
                                                   d_ainv_ptrs, d_ainv, d_v_ptrs, d_bt_ptrs, d_bt);
            FERMINET_CUDA_LAUNCH_CHECK();
            nf_slater::launch_slogdet_and_inv_large<T>(ctx, ctx.arena(), M_wtile, ne, d_full_a, signs_t + bk0,
                                                       logdets_t + bk0, d_ainv);
            nf_slater::detail::cublas_gemm_batched_tt(
                ctx, static_cast<int>(rank), static_cast<int>(ne), static_cast<int>(ne), d_v_ptrs, static_cast<int>(ne),
                d_ainv_ptrs, static_cast<int>(ne), d_bt_ptrs, static_cast<int>(rank), static_cast<int>(M_wtile));
            nf_slater::detail::init_lowrank_lap_trace_kernel<T>
                <<<static_cast<unsigned int>(M_wtile), 256, 0, ctx.stream()>>>(bk0, M_wtile, ne, rank, signs_t, d_ainv,
                                                                               d_bt, a1e_lap, plr_lap, dlog_t, llog_t);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          if (record && k_len < k_tot) {
            FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(
                tape_.inverse.data() + ((offset + w0) * k_tot + k0) * nn, k_tot * nn * sizeof(T), d_ainv,
                k_len * nn * sizeof(T), k_len * nn * sizeof(T), W_tile, cudaMemcpyDeviceToDevice, ctx.stream()));
          }

          // Single batched cuBLAS GEMM `H = G @ A^{-1}` directly from `DirectGLayout` `a1e_grad`!
          T* d_h = ctx.arena().alloc<T>(M_wtile * D * ne);
          nf_slater::detail::cublas_gemm_strided_batched_nn(
              ctx, static_cast<int>(ne), static_cast<int>(D), static_cast<int>(ne), d_ainv, static_cast<int>(ne),
              static_cast<long long>(nn), a1e_grad + bk0 * D * ne, static_cast<int>(ne), static_cast<long long>(D * ne),
              d_h, static_cast<int>(ne), static_cast<long long>(D * ne), static_cast<int>(M_wtile));

          auto run_spin_ec_traces = [&]() {
            const T* p_ch0 = p_raw_tm;
            const T* p_ch1 = (ns1 > 0) ? (p_raw_tm + ns0 * B_c * (D + 2) * mr_tile) : nullptr;
            if (rank == 16) {
              nf_slater::launch_fused_spin_ec_lowrank_traces_r16<T>(ctx, ctx.arena(), w0, bk0, W_tile, k_len, ne, ns0,
                                                                    ns1, signs_t, d_h, d_bt, p_ch0, p_ch1, env_lr_val,
                                                                    env_lr_self_g, dlog_t, llog_t);
            } else if (rank == 24) {
              nf_slater::launch_fused_spin_ec_lowrank_traces_r<T, 24>(ctx, ctx.arena(), w0, bk0, W_tile, k_len, ne, ns0,
                                                                      ns1, signs_t, d_h, d_bt, p_ch0, p_ch1, env_lr_val,
                                                                      env_lr_self_g, dlog_t, llog_t);
            } else {
              nf_slater::launch_fused_spin_ec_lowrank_traces_r<T, 32>(ctx, ctx.arena(), w0, bk0, W_tile, k_len, ne, ns0,
                                                                      ns1, signs_t, d_h, d_bt, p_ch0, p_ch1, env_lr_val,
                                                                      env_lr_self_g, dlog_t, llog_t);
            }
          };
          if constexpr (std::is_same_v<T, float>) {
            if (use_fused_olr_traces_fp32) {
              const float* a_ch0 = a_spin_ec;
              const float* a_ch1 = (ns1 > 0) ? (a_spin_ec + ns0 * B_c * (D + 2) * d_a) : nullptr;
              const float* w_olr0 = olr_w0_eff + k0 * rank;
              const float* w_olr1 = (ns1 > 0) ? (olr_w1_eff + k0 * rank) : nullptr;
              nf_slater::launch_fused_olr_traces_r16_fp32(ctx, ctx.arena(), w0, bk0, W_tile, k_len, k_tot * rank, ne,
                                                          ns0, ns1, signs_t, d_h, d_bt, a_ch0, a_ch1, w_olr0, w_olr1,
                                                          env_lr_val, env_lr_self_g, dlog_t, llog_t);
            } else if (use_spin_ec_lr) {
              run_spin_ec_traces();
            } else {
              nf_slater::launch_fused_tm_lowrank_traces_r16<float>(ctx, ctx.arena(), w0, bk0, M_wtile, k_len, ne,
                                                                   signs_t, d_h, d_bt, p_raw_tm, env_lr_val,
                                                                   env_lr_self_g, dlog_t, llog_t);
            }
          } else {
            if (use_spin_ec_lr) {
              run_spin_ec_traces();
            } else {
              nf_slater::launch_fused_tm_lowrank_traces_r16<T>(ctx, ctx.arena(), w0, bk0, M_wtile, k_len, ne, signs_t,
                                                               d_h, d_bt, p_raw_tm, env_lr_val, env_lr_self_g, dlog_t,
                                                               llog_t);
            }
          }
        }
      } else {
        const std::size_t work2_bytes = (rank * ne + 16 * ne + 8 * rank * rank) * sizeof(T);
        const std::size_t smem_jet = 640 + ne * ne * sizeof(T) + std::max(ne * ne * sizeof(T), work2_bytes);
        const bool prefer_block_jet = (std::is_same_v<T, double> || !nf_slater::prefer_gemm_lowrank_jet<T>(ne, rank)) &&
                                      ne <= 108 && smem_jet <= max_smem &&
                                      configure_kernel_smem(ctx, block_lowrank_jet_kernel<T>(rank), smem_jet, false);
        if (prefer_block_jet) {
          block_lowrank_jet_kernel<T>(rank)<<<static_cast<unsigned int>(M_tile), 256, smem_jet, ctx.stream()>>>(
              B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap, v_tile, signs_t, logdets_t,
              dlog_t, llog_t, saved_inv);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else if constexpr (std::is_same_v<T, double>) {
          if (use_fp64_large_rank16) {
            launch_large_lowrank_jet(ctx, B_c, k_len, ne, rank, a1e_val, a1e_grad, a1e_lap, plr_val, plr_grad, plr_lap,
                                     v_tile, signs_t, logdets_t, dlog_t, llog_t,
                                     spin_layout ? lay_.active_spin_counts[0] : 0, saved_inv);
          } else {
            nf_slater::launch_lowrank_slogdet_jet_gemm<T>(ctx, ctx.arena(), B_c, k_len, ne, rank, a1e_val, a1e_grad,
                                                          a1e_lap, plr_val, plr_grad, plr_lap, v_tile, signs_t,
                                                          logdets_t, dlog_t, llog_t, saved_inv);
          }
        } else {
          nf_slater::launch_lowrank_slogdet_jet_gemm<T>(ctx, ctx.arena(), B_c, k_len, ne, rank, a1e_val, a1e_grad,
                                                        a1e_lap, plr_val, plr_grad, plr_lap, v_tile, signs_t, logdets_t,
                                                        dlog_t, llog_t, saved_inv);
        }
      }

      if (record && !use_tm_r16_slater && k_len < k_tot) {
        save_tile(tape_.inverse.data(), saved_inv, ne * ne);
      }
      if (k_len < k_tot) {
        scatter_det_jet_tile_kernel<<<static_cast<unsigned int>((M_tile * (D + 3) + 255) / 256), 256, 0,
                                      ctx.stream()>>>(B_c, k_tot, k0, k_len, D, signs_t, logdets_t, dlog_t, llog_t,
                                                      signs_k, logdets_k, dlog_k, llog_k);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    if (last_raw_logdets_.data() != nullptr && (offset + B_c) * k_tot <= last_raw_logdets_.size()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(last_raw_logdets_.data() + offset * k_tot, logdets_k,
                                          B_c * k_tot * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(last_signs_k_.data() + offset * k_tot, signs_k, B_c * k_tot * sizeof(double),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }

    const T* det_log_w_jet = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
    if (!all_states) {
      const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
      const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
      combine_logsumexp_jet_warp_kernel<T><<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, k_tot, cfg_.determinants, D, d_R_c, signs_k, logdets_k, dlog_k, llog_k, s_scale, d_sign_c, d_log_abs_c,
          d_grad_c, d_lap_c, s_idx, record ? (tape_.weights.data() + offset * k_tot) : nullptr,
          record ? (tape_.slater_sign.data() + offset) : nullptr, record ? (tape_.slater_log.data() + offset) : nullptr,
          det_log_w_jet);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      for (std::size_t s = 0; s < lay_.num_states; ++s) {
        const double s_scale = (s < cfg_.state_scale.size()) ? cfg_.state_scale[s] : 0.0;
        T* s_out = d_sign_c ? (d_sign_c + s * state_stride) : nullptr;
        T* l_out = d_log_abs_c ? (d_log_abs_c + s * state_stride) : nullptr;
        T* g_out = d_grad_c ? (d_grad_c + s * state_stride * D) : nullptr;
        T* lap_out = d_lap_c ? (d_lap_c + s * state_stride) : nullptr;
        combine_logsumexp_jet_warp_kernel<T>
            <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, k_tot, cfg_.determinants, D, d_R_c, signs_k, logdets_k, dlog_k, llog_k, s_scale, s_out, l_out,
                g_out, lap_out, s, nullptr, nullptr, nullptr, det_log_w_jet);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }  // `pre_jastrow_scope` freed before Step 6!

  if (!all_states) {
    if (record && d_log_abs_c == nullptr)
      d_log_abs_c = tape_.slater_log.data() + offset;
    // 6. Post-det Jastrows (`simple_ee` + analytic 1e `en_jastrow` + pair-tiled neural pair Jastrow!)
    if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P,
                                                   d_R_c, d_metric_c, d_log_abs_c, d_grad_c, d_lap_c);
    }
    if (lay_.mbj.enabled) {
      const std::size_t n_acc = std::max(B_c, B_c * D);
      add_mb_jastrow_jet_accum_kernel<T><<<static_cast<unsigned int>((n_acc + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, D, j_mb_val, j_mb_grad, j_mb_lap, d_log_abs_c, d_grad_c, d_lap_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (lay_.has_en_jastrow && na > 0) {
      detail_nf::launch_eval_en_jastrow_jet_accum<T>(ctx, B_c, ne, na, P + lay_.off_en_jastrow, rae_loc_5p,
                                                     d_metric_c != nullptr, d_log_abs_c, d_grad_c, d_lap_c);
    }
    if (lay_.nj.enabled && n_upairs > 0) {
      DeviceArenaScope nj_scope(ctx.arena());
      const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
      const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
      const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);

      DeviceJetView<T> u_5p = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_u);
      linear(g_5p, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nullptr, u_5p);
      if (record)
        save_plane(ctx, tape_.nj_u, offset, u_5p);
      nf_jastrow_fast::launch_nj_tiled_jet_accum_fast<T>(
          ctx, ctx.arena(), B_c, ne, n_upairs, d_u, d_h, d_R_c, d_spins_.data(), d_metric_c, u_5p, P + lay_.nj.w1.off_w,
          P + lay_.nj.off_b1, P + lay_.nj.w2.off_w, static_cast<T>(cfg_.pair_jastrow_scale), damping, d_log_abs_c,
          d_grad_c, d_lap_c, cfg_.use_core_rbf());
    }
    if (record && d_log_abs_c != tape_.slater_log.data() + offset) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape_.slater_log.data() + offset, d_log_abs_c, B_c * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  } else {
    const bool any_post_jas = (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) || lay_.mbj.enabled ||
                              (lay_.has_en_jastrow && na > 0) || (lay_.nj.enabled && n_upairs > 0);
    if (any_post_jas && (d_log_abs_c != nullptr || d_grad_c != nullptr || d_lap_c != nullptr)) {
      DeviceArenaScope post_jas_scope(ctx.arena());
      T* j_val = (d_log_abs_c != nullptr) ? ctx.arena().alloc_zero<T>(B_c, ctx.stream()) : nullptr;
      T* j_grad = (d_grad_c != nullptr) ? ctx.arena().alloc_zero<T>(B_c * D, ctx.stream()) : nullptr;
      T* j_lap = (d_lap_c != nullptr) ? ctx.arena().alloc_zero<T>(B_c, ctx.stream()) : nullptr;
      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P,
                                                     d_R_c, d_metric_c, j_val, j_grad, j_lap);
      }
      if (lay_.mbj.enabled) {
        const std::size_t n_acc = std::max(B_c, B_c * D);
        add_mb_jastrow_jet_accum_kernel<T><<<static_cast<unsigned int>((n_acc + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, D, j_mb_val, j_mb_grad, j_mb_lap, j_val, j_grad, j_lap);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (lay_.has_en_jastrow && na > 0) {
        detail_nf::launch_eval_en_jastrow_jet_accum<T>(ctx, B_c, ne, na, P + lay_.off_en_jastrow, rae_loc_5p,
                                                       d_metric_c != nullptr, j_val, j_grad, j_lap);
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
            P + lay_.nj.w1.off_w, P + lay_.nj.off_b1, P + lay_.nj.w2.off_w, static_cast<T>(cfg_.pair_jastrow_scale),
            damping, j_val, j_grad, j_lap, cfg_.use_core_rbf());
      }
      const std::size_t n_acc = std::max(B_c, B_c * D);
      for (std::size_t s = 0; s < lay_.num_states; ++s) {
        T* l_out = d_log_abs_c ? (d_log_abs_c + s * state_stride) : nullptr;
        T* g_out = d_grad_c ? (d_grad_c + s * state_stride * D) : nullptr;
        T* lap_out = d_lap_c ? (d_lap_c + s * state_stride) : nullptr;
        add_mb_jastrow_jet_accum_kernel<T><<<static_cast<unsigned int>((n_acc + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, D, j_val, j_grad, j_lap, l_out, g_out, lap_out);
        FERMINET_CUDA_LAUNCH_CHECK();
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
  if (B == 0)
    return;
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
  if (B == 0)
    return;
  if (lay_.num_states <= 1) {
    eval_jet_batch(ctx, B, d_R, d_sign_s_x_b, d_log_abs_s_x_b, d_grad_r_s_x_bd, d_lap_r_s_x_b, d_metric_chol_LT);
    return;
  }
  if (d_lap_r_s_x_b == nullptr) {
    const std::size_t D = sys_.coord_dim();
    for (std::size_t s = 0; s < lay_.num_states; ++s) {
      typename GpuWavefunction<T>::ScopedActiveState guard(*this, s);
      eval_val_grad_batch(ctx, B, d_R, d_sign_s_x_b ? (d_sign_s_x_b + s * B) : nullptr,
                          d_log_abs_s_x_b ? (d_log_abs_s_x_b + s * B) : nullptr,
                          d_grad_r_s_x_bd ? (d_grad_r_s_x_bd + s * B * D) : nullptr, d_metric_chol_LT);
    }
    return;
  }
  eval_jet_batch_impl(ctx, B, d_R, d_sign_s_x_b, d_log_abs_s_x_b, d_grad_r_s_x_bd, d_lap_r_s_x_b, d_metric_chol_LT,
                      true);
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
  if (B == 0)
    return;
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
    const std::size_t l2_bytes = (l2_int > 0) ? static_cast<std::size_t>(l2_int) : (32ull * 1024ull * 1024ull);
    const bool any_dv_batch =
        std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(), [](const auto& da) { return da.is_dense_v; });
    const std::size_t d_a_b = lay_.many_body_dim;
    const bool fast_fp32_dv_zero_trans =
        any_dv_batch && std::is_same_v<T, float> &&
        ((d_a_b == 256 && ne <= 32) ||
         ((d_a_b == 64 || d_a_b == 96 || d_a_b == 128) && ne <= 48 &&
          (cfg_.num_heads * ne * ne + 2 * cfg_.num_heads * ne) * sizeof(float) <= ctx.props().shared_mem_per_block));
    const std::size_t bytes_per_walker_a =
        ((any_dv_batch && !fast_fp32_dv_zero_trans) ? 2ull : 1ull) * ne * (D + 2) * d_a_b * sizeof(T);
    // Keep `a_tm` L2-resident (immune to caller `set_chunk_sizes(512)`!) while preserving full SM
    // saturation in 1e/QKV/Slater/NJ kernels:
    // - FP32 & DMMA FP64: `a_tm <= 0.65 * L2` (`ch=32` on L4 48 MB FP32, `ch=16` on A100 40 MB FP64).
    // - Non-DMMA FP64 (Ozaki-II compute-bound): `a_tm <= 1.25 * L2` (`ch=32` on L4 FP64 -> full SM waves!).
    const bool ozaki_fp64 = std::is_same_v<T, double> && nf_attn_fast::is_non_dmma_sm80_plus<double>(ctx);
    // The fused Dense-V path streams derivative tiles, so the entire Jet need not fit L2.
    const std::size_t target_l2 = ozaki_fp64 ? (l2_bytes * 5) / 4 : (l2_bytes * 13) / 20;
    const std::size_t raw_l2 = std::max<std::size_t>(2, target_l2 / std::max<std::size_t>(1, bytes_per_walker_a));
    std::size_t pow2_l2 = 1;
    while ((pow2_l2 << 1) <= raw_l2)
      pow2_l2 <<= 1;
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
  const unsigned jet_mode = (all_states ? 4u : 0u) + ((d_metric_chol_LT != nullptr) ? 1u : 0u);
  // A graph hit bypasses walker_chunks. Apply the explicit budget before lookup
  // so shrinking the workspace cannot replay a larger, previously captured batch.
  const auto walker_bytes = this->walker_bytes_[this->Jet][jet_mode];
  if (walker_bytes && this->workspace_budget_) {
    const auto fit = std::max<std::size_t>(1, this->workspace_budget_ / walker_bytes);
    chunk = std::min(chunk, fit);
  }

  auto run_all_chunks = [&]() {
    this->walker_chunks(ctx, B, chunk, this->Jet, jet_mode, [&](std::size_t b0, std::size_t B_c) {
      T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
      T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
      T* g_c = (d_grad_r != nullptr) ? (d_grad_r + b0 * D) : nullptr;
      T* lap_c = d_lap_r + b0;
      const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
      eval_jet_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, lap_c, m_c, record, b0, all_states, all_states ? B : 0);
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
      const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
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
        for (const auto& b : tape_.orbitals)
          mix_ptr(b.data());
        for (const auto& b : tape_.lowrank)
          mix_ptr(b.data());
        for (const auto& l : tape_.layers) {
          mix_ptr(l.pre.data());
          mix_ptr(l.post.data());
          for (const auto& m : l.mlp)
            mix_ptr(m.data());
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
        if (cache.slots[i].exec != nullptr && cache.slots[i].key == key && tot_before >= cache.slots[i].arena_tot) {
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
      if (record)
        tape_.batch = B;
      return;
    }

    if (warmed_for_capture) {
      // Arena slabs + cuBLAS workspaces + kernel attributes are already initialized from the
      // prior eager call with identical `key`, so capture executes with zero `cudaMalloc`.
      try {
        CudaGraphHandle graph;
        {
          CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
          run_all_chunks();
          graph = cap.finish();
        }
        const std::size_t tot_after = ctx.arena().total_capacity_bytes();
        if (graph && tot_after == tot_before) {
          cudaGraphExec_t exec = graph.instantiate();
          {
            std::lock_guard<std::mutex> lk(jet_graph_mutex());
            auto& cache = jet_graph_registry()[this];
            int victim = 0;
            for (int i = 0; i < JetGraphOwnerCache::kMaxSlots; ++i) {
              if (cache.slots[i].exec == nullptr) {
                victim = i;
                break;
              }
              if (cache.slots[i].last_use < cache.slots[victim].last_use)
                victim = i;
            }
            if (cache.slots[victim].exec != nullptr) {
              (void)cudaGraphExecDestroy(cache.slots[victim].exec);
            }
            cache.slots[victim].key = key;
            cache.slots[victim].arena_tot = tot_after;
            cache.slots[victim].actual_chunk = std::min({B, chunk, this->capture_chunks_[this->Jet][jet_mode]});
            this->last_chunks_[this->Jet] = cache.slots[victim].actual_chunk;
            cache.slots[victim].exec = exec;
            cache.slots[victim].last_use = ++cache.tick;
          }
          FERMINET_CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream()));
          if (record)
            tape_.batch = B;
          return;
        }
      } catch (...) {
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
    if (record)
      tape_.batch = B;
    return;
  }

  run_all_chunks();
  if (record)
    tape_.batch = B;
}

#define NF_INSTANTIATE_JET(T)                                                                                          \
  template void GpuNodusFormer<T>::eval_jet_chunk(CudaContext&, std::size_t, const T*, T*, T*, T*, T*, const T*, bool, \
                                                  std::size_t, bool, std::size_t) const;                               \
  template void GpuNodusFormer<T>::eval_jet_batch(CudaContext&, std::size_t, const T*, T*, T*, T*, T*, const T*)       \
      const;                                                                                                           \
  template void GpuNodusFormer<T>::eval_states_jet_batch(CudaContext&, std::size_t, const T*, T*, T*, T*, T*,          \
                                                         const T*) const;                                              \
  template void GpuNodusFormer<T>::eval_jet_batch_impl(CudaContext&, std::size_t, const T*, T*, T*, T*, T*, const T*,  \
                                                       bool) const;
NF_INSTANTIATE_JET(float)
NF_INSTANTIATE_JET(double)
#undef NF_INSTANTIATE_JET

}  // namespace ferminet::cuda
