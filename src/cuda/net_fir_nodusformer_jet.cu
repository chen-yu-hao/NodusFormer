#include "src/cuda/net_fir_nodusformer_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_fir;
template <typename T, int kC>
__global__ __launch_bounds__(128) void tanh_bias_5p_jet_inplace_vec128_kernel(std::size_t ne,
                                                                              const T* __restrict__ bias,
                                                                              DeviceJetView<T> jet_5p) {
  constexpr int kVec = std::is_same_v<T, float> ? 4 : 2;
  constexpr int kThreads = kC / kVec;
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= ne || threadIdx.x >= kThreads)
    return;
  const unsigned int c0 = threadIdx.x * kVec;
  const std::size_t ic = i * static_cast<std::size_t>(kC) + c0;

  T* vp = jet_5p.val_ptr(b) + ic;
  T* g0p = jet_5p.grad_ptr(b, 0) + ic;
  T* g1p = jet_5p.grad_ptr(b, 1) + ic;
  T* g2p = jet_5p.grad_ptr(b, 2) + ic;
  T* lp = jet_5p.lap_ptr(b) + ic;

  if constexpr (std::is_same_v<T, float>) {
    const float4 zv = *reinterpret_cast<const float4*>(vp);
    const float4 z0 = *reinterpret_cast<const float4*>(g0p);
    const float4 z1 = *reinterpret_cast<const float4*>(g1p);
    const float4 z2 = *reinterpret_cast<const float4*>(g2p);
    const float4 zl = *reinterpret_cast<const float4*>(lp);
    const float za[4] = {zv.x, zv.y, zv.z, zv.w};
    const float g0a[4] = {z0.x, z0.y, z0.z, z0.w};
    const float g1a[4] = {z1.x, z1.y, z1.z, z1.w};
    const float g2a[4] = {z2.x, z2.y, z2.z, z2.w};
    const float la[4] = {zl.x, zl.y, zl.z, zl.w};
    float ov[4], og0[4], og1[4], og2[4], ol[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const float bc = (bias != nullptr) ? ldg_t(bias + c0 + v) : 0.0f;
      const float th = tanhf(za[v] + bc);
      const float s2 = fmaf(-th, th, 1.0f);
      const float tpp = -2.0f * th * s2;
      const float gn2 = fmaf(g0a[v], g0a[v], fmaf(g1a[v], g1a[v], g2a[v] * g2a[v]));
      ov[v] = th;
      og0[v] = s2 * g0a[v];
      og1[v] = s2 * g1a[v];
      og2[v] = s2 * g2a[v];
      ol[v] = fmaf(s2, la[v], tpp * gn2);
    }
    *reinterpret_cast<float4*>(vp) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    *reinterpret_cast<float4*>(g0p) = make_float4(og0[0], og0[1], og0[2], og0[3]);
    *reinterpret_cast<float4*>(g1p) = make_float4(og1[0], og1[1], og1[2], og1[3]);
    *reinterpret_cast<float4*>(g2p) = make_float4(og2[0], og2[1], og2[2], og2[3]);
    *reinterpret_cast<float4*>(lp) = make_float4(ol[0], ol[1], ol[2], ol[3]);
  } else {
    const double2 zv = *reinterpret_cast<const double2*>(vp);
    const double2 z0 = *reinterpret_cast<const double2*>(g0p);
    const double2 z1 = *reinterpret_cast<const double2*>(g1p);
    const double2 z2 = *reinterpret_cast<const double2*>(g2p);
    const double2 zl = *reinterpret_cast<const double2*>(lp);
    const double za[2] = {zv.x, zv.y};
    const double g0a[2] = {z0.x, z0.y};
    const double g1a[2] = {z1.x, z1.y};
    const double g2a[2] = {z2.x, z2.y};
    const double la[2] = {zl.x, zl.y};
    double ov[2], og0[2], og1[2], og2[2], ol[2];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const double bc = (bias != nullptr) ? ldg_t(bias + c0 + v) : 0.0;
      const double th = tanh(za[v] + bc);
      const double s2 = fma(-th, th, 1.0);
      const double tpp = -2.0 * th * s2;
      const double gn2 = fma(g0a[v], g0a[v], fma(g1a[v], g1a[v], g2a[v] * g2a[v]));
      ov[v] = th;
      og0[v] = s2 * g0a[v];
      og1[v] = s2 * g1a[v];
      og2[v] = s2 * g2a[v];
      ol[v] = fma(s2, la[v], tpp * gn2);
    }
    *reinterpret_cast<double2*>(vp) = make_double2(ov[0], ov[1]);
    *reinterpret_cast<double2*>(g0p) = make_double2(og0[0], og0[1]);
    *reinterpret_cast<double2*>(g1p) = make_double2(og1[0], og1[1]);
    *reinterpret_cast<double2*>(g2p) = make_double2(og2[0], og2[1]);
    *reinterpret_cast<double2*>(lp) = make_double2(ol[0], ol[1]);
  }
}

template <typename T>
__global__ void tanh_bias_5p_jet_inplace_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t C,
                                                const T* __restrict__ bias,
                                                DeviceJetView<T> jet_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C)
    return;
  const std::size_t c = idx % C;
  const std::size_t bi = idx / C;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic = i * C + c;

  const T b_c = (bias != nullptr) ? ldg_t(bias + c) : T(0);
  const T zv = jet_5p.val_ptr(b)[ic] + b_c;
  const T zg0 = jet_5p.grad_ptr(b, 0)[ic];
  const T zg1 = jet_5p.grad_ptr(b, 1)[ic];
  const T zg2 = jet_5p.grad_ptr(b, 2)[ic];
  const T zl = jet_5p.lap_ptr(b)[ic];

  const T th = fir_math::tanh_t(zv);
  const T s2 = T(1) - th * th;
  const T tpp = T(-2) * th * s2;
  const T gn2 = zg0 * zg0 + zg1 * zg1 + zg2 * zg2;

  jet_5p.val_ptr(b)[ic] = th;
  jet_5p.grad_ptr(b, 0)[ic] = s2 * zg0;
  jet_5p.grad_ptr(b, 1)[ic] = s2 * zg1;
  jet_5p.grad_ptr(b, 2)[ic] = s2 * zg2;
  jet_5p.lap_ptr(b)[ic] = fir_math::fma_t(s2, zl, tpp * gn2);
}

template <typename T>
inline void launch_tanh_bias_5p_jet_inplace(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            const T* bias,
                                            DeviceJetView<T> jet_5p) {
  if (B_c == 0 || ne == 0 || C == 0)
    return;
  const bool vec_ok = (B_c <= 65535) && is_aligned16(jet_5p.val_ptr(0));
  if (C == 256 && vec_ok) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 64u : 128u;
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
    tanh_bias_5p_jet_inplace_vec128_kernel<T, 256><<<grid, kThr, 0, ctx.stream()>>>(ne, bias, jet_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128 && vec_ok) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 32u : 64u;
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
    tanh_bias_5p_jet_inplace_vec128_kernel<T, 128><<<grid, kThr, 0, ctx.stream()>>>(ne, bias, jet_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64 && vec_ok) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 16u : 32u;
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
    tanh_bias_5p_jet_inplace_vec128_kernel<T, 64><<<grid, kThr, 0, ctx.stream()>>>(ne, bias, jet_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    tanh_bias_5p_jet_inplace_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(B_c, ne, C, bias, jet_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
__global__ void tanh_res_g0_5p_jet_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t C,
                                          ConstDeviceJetView<T> g_in_5p,
                                          ConstDeviceJetView<T> zn_5p,
                                          const T* __restrict__ bias,
                                          ConstDeviceJetView<T> g0_5p,
                                          const T* __restrict__ g0_scale,
                                          DeviceJetView<T> out_5p,
                                          T* __restrict__ pre_val_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C)
    return;
  const std::size_t c = idx % C;
  const std::size_t bi = idx / C;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic = i * C + c;

  const T b_c = (bias != nullptr) ? ldg_t(bias + c) : T(0);
  const T zv = zn_5p.val_ptr(b)[ic] + b_c;
  const T zg0 = zn_5p.grad_ptr(b, 0)[ic];
  const T zg1 = zn_5p.grad_ptr(b, 1)[ic];
  const T zg2 = zn_5p.grad_ptr(b, 2)[ic];
  const T zl = zn_5p.lap_ptr(b)[ic];

  const T th = fir_math::tanh_t(zv);
  const T s2 = T(1) - th * th;
  const T tpp = T(-2) * th * s2;
  const T gn2 = zg0 * zg0 + zg1 * zg1 + zg2 * zg2;

  T ov = g_in_5p.val_ptr(b)[ic] + th;
  T og0 = g_in_5p.grad_ptr(b, 0)[ic] + s2 * zg0;
  T og1 = g_in_5p.grad_ptr(b, 1)[ic] + s2 * zg1;
  T og2 = g_in_5p.grad_ptr(b, 2)[ic] + s2 * zg2;
  T ol = g_in_5p.lap_ptr(b)[ic] + fir_math::fma_t(s2, zl, tpp * gn2);

  if (g0_scale != nullptr && !g0_5p.empty()) {
    const T gs = ldg_t(g0_scale + c);
    ov = fir_math::fma_t(gs, g0_5p.val_ptr(b)[ic], ov);
    og0 = fir_math::fma_t(gs, g0_5p.grad_ptr(b, 0)[ic], og0);
    og1 = fir_math::fma_t(gs, g0_5p.grad_ptr(b, 1)[ic], og1);
    og2 = fir_math::fma_t(gs, g0_5p.grad_ptr(b, 2)[ic], og2);
    ol = fir_math::fma_t(gs, g0_5p.lap_ptr(b)[ic], ol);
  }

  out_5p.val_ptr(b)[ic] = ov;
  out_5p.grad_ptr(b, 0)[ic] = og0;
  out_5p.grad_ptr(b, 1)[ic] = og1;
  out_5p.grad_ptr(b, 2)[ic] = og2;
  out_5p.lap_ptr(b)[ic] = ol;
  if (pre_val_out != nullptr)
    pre_val_out[idx] = ov;
}

template <typename T, int kMaxPerLane>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel(std::size_t B_c,
                                                                                    std::size_t ne,
                                                                                    std::size_t C,
                                                                                    ConstDeviceJetView<T> g_in_5p,
                                                                                    ConstDeviceJetView<T> zn_5p,
                                                                                    const T* __restrict__ bias,
                                                                                    ConstDeviceJetView<T> g0_5p,
                                                                                    const T* __restrict__ g0_scale,
                                                                                    const T* __restrict__ norm_scale,
                                                                                    DeviceJetView<T> out_5p,
                                                                                    T* __restrict__ pre_val_out,
                                                                                    T* __restrict__ post_val_out) {
  const std::size_t bt = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (bt >= B_c * ne || C == 0)
    return;

  const std::size_t b = bt / ne;
  const std::size_t i = bt % ne;
  const std::size_t ic_base = i * C;
  const std::size_t tape_base = bt * C;

  const T* gi_v = g_in_5p.val_ptr(b) + ic_base;
  const T* gi_g0 = g_in_5p.grad_ptr(b, 0) + ic_base;
  const T* gi_g1 = g_in_5p.grad_ptr(b, 1) + ic_base;
  const T* gi_g2 = g_in_5p.grad_ptr(b, 2) + ic_base;
  const T* gi_l = g_in_5p.lap_ptr(b) + ic_base;

  const T* zn_v = zn_5p.val_ptr(b) + ic_base;
  const T* zn_g0 = zn_5p.grad_ptr(b, 0) + ic_base;
  const T* zn_g1 = zn_5p.grad_ptr(b, 1) + ic_base;
  const T* zn_g2 = zn_5p.grad_ptr(b, 2) + ic_base;
  const T* zn_l = zn_5p.lap_ptr(b) + ic_base;

  const bool has_g0 = (g0_scale != nullptr && !g0_5p.empty());
  const T* g0_v = has_g0 ? (g0_5p.val_ptr(b) + ic_base) : nullptr;
  const T* g0_g0 = has_g0 ? (g0_5p.grad_ptr(b, 0) + ic_base) : nullptr;
  const T* g0_g1 = has_g0 ? (g0_5p.grad_ptr(b, 1) + ic_base) : nullptr;
  const T* g0_g2 = has_g0 ? (g0_5p.grad_ptr(b, 2) + ic_base) : nullptr;
  const T* g0_l = has_g0 ? (g0_5p.lap_ptr(b) + ic_base) : nullptr;

  T* out_v = out_5p.val_ptr(b) + ic_base;
  T* out_g0 = out_5p.grad_ptr(b, 0) + ic_base;
  T* out_g1 = out_5p.grad_ptr(b, 1) + ic_base;
  T* out_g2 = out_5p.grad_ptr(b, 2) + ic_base;
  T* out_l = out_5p.lap_ptr(b) + ic_base;

  T xv[kMaxPerLane], xg0[kMaxPerLane], xg1[kMaxPerLane], xg2[kMaxPerLane], xl[kMaxPerLane];
  T ms = T(0);

#pragma unroll
  for (int idx = 0; idx < kMaxPerLane; ++idx) {
    const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
    if (c < C) {
      const T b_c = (bias != nullptr) ? ldg_t(bias + c) : T(0);
      const T zv = zn_v[c] + b_c;
      const T z0 = zn_g0[c];
      const T z1 = zn_g1[c];
      const T z2 = zn_g2[c];
      const T zl = zn_l[c];
      const T th = fir_math::tanh_t(zv);
      const T s2 = T(1) - th * th;
      const T tpp = T(-2) * th * s2;
      const T gn2 = z0 * z0 + z1 * z1 + z2 * z2;

      T v = gi_v[c] + th;
      T g0 = gi_g0[c] + s2 * z0;
      T g1 = gi_g1[c] + s2 * z1;
      T g2 = gi_g2[c] + s2 * z2;
      T l = gi_l[c] + fir_math::fma_t(s2, zl, tpp * gn2);
      if (has_g0) {
        const T gs = ldg_t(g0_scale + c);
        v = fir_math::fma_t(gs, g0_v[c], v);
        g0 = fir_math::fma_t(gs, g0_g0[c], g0);
        g1 = fir_math::fma_t(gs, g0_g1[c], g1);
        g2 = fir_math::fma_t(gs, g0_g2[c], g2);
        l = fir_math::fma_t(gs, g0_l[c], l);
      }
      if (pre_val_out != nullptr)
        pre_val_out[tape_base + c] = v;
      if (norm_scale == nullptr) {
        out_v[c] = v;
        out_g0[c] = g0;
        out_g1[c] = g1;
        out_g2[c] = g2;
        out_l[c] = l;
        if (post_val_out != nullptr)
          post_val_out[tape_base + c] = v;
      } else {
        xv[idx] = v;
        xg0[idx] = g0;
        xg1[idx] = g1;
        xg2[idx] = g2;
        xl[idx] = l;
        ms = fir_math::fma_t(v, v, ms);
      }
    } else {
      xv[idx] = T(0);
      xg0[idx] = T(0);
      xg1[idx] = T(0);
      xg2[idx] = T(0);
      xl[idx] = T(0);
    }
  }
  if (norm_scale == nullptr)
    return;

  const T inv_c = T(1) / static_cast<T>(C);
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * inv_c + static_cast<T>(fir_math::kRmsNormEps));
  T sc[kMaxPerLane];
  T beta_acc = T(0);
#pragma unroll
  for (int idx = 0; idx < kMaxPerLane; ++idx) {
    const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
    if (c < C) {
      const T yu = xv[idx] * s;
      const T gsc = ldg_t(norm_scale + c);
      xv[idx] = yu;
      sc[idx] = gsc;
      const T yv = gsc * yu;
      out_v[c] = yv;
      if (post_val_out != nullptr)
        post_val_out[tape_base + c] = yv;
      beta_acc = fir_math::fma_t(yu, xl[idx], beta_acc);
    } else {
      sc[idx] = T(0);
    }
  }
  const T beta = fir_math::warp_sum<T>(beta_acc) * inv_c;
#pragma unroll
  for (int idx = 0; idx < kMaxPerLane; ++idx) {
    xl[idx] = s * (xl[idx] - xv[idx] * beta);
  }

  const T s2 = s * s;
  T sum_quad = T(0);
  auto process_grad = [&](const T* g_arr, T* out_gd) {
    T a_loc = T(0), g2_loc = T(0);
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const T g = g_arr[idx];
      a_loc = fir_math::fma_t(xv[idx], g, a_loc);
      g2_loc = fir_math::fma_t(g, g, g2_loc);
    }
    const T alpha = fir_math::warp_sum<T>(a_loc) * inv_c;
    const T g2v = fir_math::warp_sum<T>(g2_loc) * inv_c;
    sum_quad += T(3) * alpha * alpha - g2v;
    const T neg_2s2_a = T(-2) * s2 * alpha;
#pragma unroll
    for (int idx = 0; idx < kMaxPerLane; ++idx) {
      const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        out_gd[c] = sc[idx] * s * (g_arr[idx] - xv[idx] * alpha);
        xl[idx] = fir_math::fma_t(neg_2s2_a, g_arr[idx], xl[idx]);
      }
    }
  };
  process_grad(xg0, out_g0);
  process_grad(xg1, out_g1);
  process_grad(xg2, out_g2);

#pragma unroll
  for (int idx = 0; idx < kMaxPerLane; ++idx) {
    const std::size_t c = static_cast<std::size_t>(idx) * 32 + static_cast<std::size_t>(lane);
    if (c < C) {
      out_l[c] = sc[idx] * fir_math::fma_t(s2 * sum_quad, xv[idx], xl[idx]);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void rmsnorm_5p_jet_general_warp_kernel(ConstDeviceJetView<T> X,
                                                                          const T* __restrict__ scale,
                                                                          DeviceJetView<T> Y,
                                                                          T* __restrict__ post_val_out) {
  const std::size_t B_c = X.batch_size();
  const std::size_t T_tok = X.num_tokens();
  const std::size_t C = X.channels();
  const std::size_t bt = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (bt >= B_c * T_tok || C == 0)
    return;

  const std::size_t b = bt / T_tok;
  const std::size_t t = bt % T_tok;
  const T inv_c = T(1) / static_cast<T>(C);

  const T* x = X.val_ptr(b) + t * C;
  const T* lx = X.lap_ptr(b) + t * C;
  T* y_out = Y.val_ptr(b) + t * C;
  T* ly_out = Y.lap_ptr(b) + t * C;

  T ms = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    ms = fir_math::fma_t(x[c], x[c], ms);
  }
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * inv_c + static_cast<T>(fir_math::kRmsNormEps));

  T beta_acc = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T yu = x[c] * s;
    const T yv = ldg_t(scale + c) * yu;
    y_out[c] = yv;
    if (post_val_out != nullptr)
      post_val_out[bt * C + c] = yv;
    beta_acc = fir_math::fma_t(yu, lx[c], beta_acc);
  }
  const T beta = fir_math::warp_sum<T>(beta_acc) * inv_c;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    ly_out[c] = s * (lx[c] - (x[c] * s) * beta);
  }

  T sum_quad = T(0);
  const T s2 = s * s;
  for (std::size_t k = 0; k < 3; ++k) {
    const T* gk = X.grad_ptr(b, k) + t * C;
    T* dyk = Y.grad_ptr(b, k) + t * C;
    T a_loc = T(0), g2_loc = T(0);
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T yu = x[c] * s;
      const T g = gk[c];
      a_loc = fir_math::fma_t(yu, g, a_loc);
      g2_loc = fir_math::fma_t(g, g, g2_loc);
    }
    const T alpha = fir_math::warp_sum<T>(a_loc) * inv_c;
    const T g2v = fir_math::warp_sum<T>(g2_loc) * inv_c;
    sum_quad += T(3) * alpha * alpha - g2v;
    const T neg_2s2_a = T(-2) * s2 * alpha;
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T yu = x[c] * s;
      const T g = gk[c];
      dyk[c] = ldg_t(scale + c) * s * (g - yu * alpha);
      ly_out[c] = fir_math::fma_t(neg_2s2_a, g, ly_out[c]);
    }
  }
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    ly_out[c] = ldg_t(scale + c) * fir_math::fma_t(s2 * sum_quad, x[c] * s, ly_out[c]);
  }
}

template <typename T>
inline void launch_fused_tanh_res_g0_rmsnorm_5p_jet(CudaContext& ctx,
                                                    DeviceArena& arena,
                                                    std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t C,
                                                    ConstDeviceJetView<T> g_in_5p,
                                                    ConstDeviceJetView<T> zn_5p,
                                                    const T* bias,
                                                    ConstDeviceJetView<T> g0_5p,
                                                    const T* g0_scale,
                                                    const T* norm_scale,
                                                    DeviceJetView<T> out_5p,
                                                    T* pre_val_out,
                                                    T* post_val_out) {
  if (B_c == 0 || ne == 0 || C == 0)
    return;
  const unsigned int warp_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  if (C <= 32) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 1><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out, post_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 64) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 2><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out, post_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 128) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 4><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out, post_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 256) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 8><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out, post_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    DeviceArenaScope scope(arena);
    DeviceJetView<T> g_pre_5p = (norm_scale != nullptr) ? make_device_arena_jet<T>(arena, B_c, 3, ne, C) : out_5p;
    tanh_res_g0_5p_jet_kernel<T><<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, g_pre_5p,
        (norm_scale != nullptr) ? pre_val_out : post_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (norm_scale != nullptr) {
      rmsnorm_5p_jet_general_warp_kernel<T>
          <<<warp_blks, 128, 0, ctx.stream()>>>(g_pre_5p, norm_scale, out_5p, post_val_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
__global__ void save_jet_val_plane_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t C,
                                          ConstDeviceJetView<T> src,
                                          T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B_c * ne * C;
  if (idx >= tot)
    return;
  const std::size_t plane_elems = ne * C;
  const std::size_t b = idx / plane_elems;
  const std::size_t ic = idx - b * plane_elems;
  dst[idx] = src.val_ptr(b)[ic];
}

template <typename T>
inline void save_jet_val_plane(CudaContext& ctx, ConstDeviceJetView<T> src, T* dst) {
  const std::size_t tot = src.batch_size() * src.num_tokens() * src.channels();
  if (tot == 0 || dst == nullptr)
    return;
  save_jet_val_plane_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
      src.batch_size(), src.num_tokens(), src.channels(), src, dst);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
__global__ void pack_plr_val_to_tape_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t k_tot,
                                            std::size_t k_start,
                                            std::size_t K_det,
                                            std::size_t rank,
                                            const T* __restrict__ plr_sparse_val,
                                            T* __restrict__ tape_plr) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B_c * K_det * ne * rank;
  if (idx >= tot)
    return;
  const std::size_t r = idx % rank;
  const std::size_t t0 = idx / rank;
  const std::size_t i = t0 % ne;
  const std::size_t bk = t0 / ne;
  const std::size_t k_loc = bk % K_det;
  const std::size_t b = bk / K_det;
  tape_plr[idx] = plr_sparse_val[((b * ne + i) * k_tot + (k_start + k_loc)) * rank + r];
}

template <typename T>
__global__ void gather_spin_5p_jet_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t n_el,
                                          std::size_t row_off,
                                          std::size_t C,
                                          ConstDeviceJetView<T> src_5p,
                                          DeviceJetView<T> dst_5p) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * C)
    return;
  const std::size_t c = idx % C;
  const std::size_t row = idx / C;
  const std::size_t b = row / n_el;
  const std::size_t ig = row_off + (row % n_el);
  const std::size_t sic = ig * C + c;
  dst_5p.val_ptr(row)[c] = src_5p.val_ptr(b)[sic];
  dst_5p.grad_ptr(row, 0)[c] = src_5p.grad_ptr(b, 0)[sic];
  dst_5p.grad_ptr(row, 1)[c] = src_5p.grad_ptr(b, 1)[sic];
  dst_5p.grad_ptr(row, 2)[c] = src_5p.grad_ptr(b, 2)[sic];
  dst_5p.lap_ptr(row)[c] = src_5p.lap_ptr(b)[sic];
}

}  // namespace

template <typename T>
void GpuFirNodusFormer<T>::eval_jet_chunk(CudaContext& ctx,
                                          std::size_t B_c,
                                          const T* d_R_c,
                                          T* d_sign_c,
                                          T* d_log_abs_c,
                                          T* d_grad_c,
                                          T* d_lap_c,
                                          const T* d_metric_c,
                                          TapeLevel record_level,
                                          std::size_t offset) const {
  if (B_c == 0)
    return;
  DeviceArena& arena = ctx.arena();
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();
  const bool rec_bb = (record_level == TapeLevel::kBackbone || record_level == TapeLevel::kFull);
  const bool rec_sl = (record_level == TapeLevel::kSlater || record_level == TapeLevel::kFull);

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const bool probe_wc = (this->walker_bytes_[this->Jet][d_metric_c != nullptr ? 1u : 0u] == 0 && B_c == 1);
  const std::size_t ch0_n_el = (lay_.active_spin_counts.size() == 2) ? lay_.active_spin_counts[0] : SIZE_MAX;
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_, cfg_.ee_cutoff, cfg_.en_cutoff,
      lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c, d_atoms_.data(), probe_wc, ch0_n_el);

  if (record_level != TapeLevel::kNone && tape_.has_csr && tape_.csr_arena) {
    const std::size_t bn = B_c * ne;
    auto align256 = [](std::size_t n) noexcept -> std::size_t { return (n + 255u) & ~std::size_t(255u); };
    std::size_t need_bytes = align256((bn + 1) * sizeof(std::size_t)) * 2 + align256(g.E_dir_total * sizeof(int)) * 3 +
                             align256(g.E_dir_total * sizeof(std::size_t)) * 2 + align256(g.E_u_total * sizeof(int)) +
                             align256(g.E_u_total * sizeof(std::uint32_t)) +
                             align256(g.E_u_total * sizeof(std::size_t));
    if (g.has_en_cutoff) {
      need_bytes += align256((bn + 1) * sizeof(std::size_t)) + align256(g.E_en_total * sizeof(int)) * 2;
    }
    if (g.has_sep_jas) {
      need_bytes += align256((bn + 1) * sizeof(std::size_t)) * 2 + align256(g.E_jas_dir_total * sizeof(int)) +
                    align256(g.E_jas_dir_total * sizeof(std::size_t)) + align256(g.E_jas_u_total * sizeof(int)) +
                    align256(g.E_jas_u_total * sizeof(std::uint32_t));
    }
    if (tape_.csr_used_bytes + need_bytes <= tape_.csr_budget_bytes) {
      DeviceArena& ca = *tape_.csr_arena;
      auto dup = [&](const auto* src, std::size_t count) {
        using U = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
        if (count == 0 || src == nullptr)
          return static_cast<U*>(nullptr);
        U* dst = ca.alloc<U>(count);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(U), cudaMemcpyDeviceToDevice, ctx.stream()));
        return dst;
      };
      FirCsrChunk ck{};
      ck.b0 = offset;
      ck.B_c = B_c;
      ck.E_dir_total = g.E_dir_total;
      ck.E_u_total = g.E_u_total;
      ck.E_en_total = g.E_en_total;
      ck.E_jas_dir_total = g.E_jas_dir_total;
      ck.E_jas_u_total = g.E_jas_u_total;
      ck.ch0_n_el = g.ch0_n_el;
      ck.n_nb_ch0 = g.n_nb_ch0;
      ck.n_nb_ch1 = g.n_nb_ch1;
      ck.has_en_cutoff = g.has_en_cutoff;
      ck.has_sep_jas = g.has_sep_jas;
      ck.ee_row_ptr = dup(g.ee_row_ptr, bn + 1);
      ck.ee_col_idx = dup(g.ee_col_idx, g.E_dir_total);
      ck.ee_edge_w = dup(g.ee_edge_w, g.E_dir_total);
      ck.ee_edge_src = dup(g.ee_edge_src, g.E_dir_total);
      ck.ee_rev_edge = dup(g.ee_rev_edge, g.E_dir_total);
      ck.ee_edge_to_upair = dup(g.ee_edge_to_upair, g.E_dir_total);
      ck.ee_u_row_ptr = dup(g.ee_u_row_ptr, bn + 1);
      ck.ee_upair_w = dup(g.ee_upair_w, g.E_u_total);
      ck.ee_upair_ab = dup(g.ee_upair_ab, g.E_u_total);
      ck.ee_upair_to_fwd = dup(g.ee_upair_to_fwd, g.E_u_total);
      if (g.has_en_cutoff) {
        ck.en_row_ptr = dup(g.en_row_ptr, bn + 1);
        ck.en_col_idx = dup(g.en_col_idx, g.E_en_total);
        ck.en_edge_bi = dup(g.en_edge_bi, g.E_en_total);
      }
      if (g.has_sep_jas) {
        ck.jas_row_ptr = dup(g.jas_row_ptr, bn + 1);
        ck.jas_col_idx = dup(g.jas_col_idx, g.E_jas_dir_total);
        ck.jas_edge_to_upair = dup(g.jas_edge_to_upair, g.E_jas_dir_total);
        ck.jas_u_row_ptr = dup(g.jas_u_row_ptr, bn + 1);
        ck.jas_upair_w = dup(g.jas_upair_w, g.E_jas_u_total);
        ck.jas_upair_ab = dup(g.jas_upair_ab, g.E_jas_u_total);
      } else {
        ck.jas_row_ptr = ck.ee_row_ptr;
        ck.jas_col_idx = ck.ee_col_idx;
        ck.jas_edge_to_upair = ck.ee_edge_to_upair;
        ck.jas_u_row_ptr = ck.ee_u_row_ptr;
        ck.jas_upair_w = ck.ee_upair_w;
        ck.jas_upair_ab = ck.ee_upair_ab;
      }
      tape_.csr_chunks.push_back(ck);
      tape_.csr_used_bytes += need_bytes;
    } else {
      tape_.has_csr = false;
      tape_.csr_chunks.clear();
      tape_.csr_arena.reset();
      tape_.csr_used_bytes = 0;
    }
  }

  // Persist `pair_rbf_8p_u` across backbone -> Pair Jastrow ONLY if Pair Jastrow is enabled.
  T* pair_rbf_8p_u =
      (lay_.nj.enabled && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8 * fir_math::kPairFeatDim) : nullptr;
  DeviceJetView<T> g_cur_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_g);

  // Release `a_sparse` before Jastrows when Register Jastrow is disabled.
  const auto cp_before_a = arena.save();
  auto a_sparse = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, d_a);

  // Fast-Slow Loop 5-plane + 1-hop Sparse Forward-Laplacian Backbone:
  // `c_8p_u`, `b_8p_u`, `g0_5p`, `Q_5p/K_5p/V_5p`, `Q_sp`, `ha_sp`, `hg_5p` all live inside
  // `bb_scope` and are released BEFORE Slater orbitals & Jastrows!
  {
    DeviceArenaScope bb_scope(arena);
    const std::size_t B_stride = (1 + n_dense) * H;
    T* pair_rbf_bb = pair_rbf_8p_u
                         ? pair_rbf_8p_u
                         : ((g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8 * fir_math::kPairFeatDim) : nullptr);
    T* c_8p_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8) : nullptr;
    T* b_8p_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8 * B_stride) : nullptr;
    if (g.E_u_total > 0) {
      fir_nbr::build_active_upair_rbf_8p_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(), d_metric_c, g.ee_upair_w,
              g.ee_upair_ab, pair_rbf_bb, c_8p_u);
      FERMINET_CUDA_LAUNCH_CHECK();
      DeviceArenaScope pw_scope(arena);
      ScopedHighPrecisionMatmul pw_hp(ctx);
      T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_rbf_bb, 8 * g.E_u_total, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(b_8p_u, 8 * g.E_u_total, B_stride));
    }

    // 1e input embedding 5-plane Jet `g0_5p [B_c, 5, ne, d_g]`
    DeviceJetView<T> g0_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_g);
    {
      DeviceArenaScope emb_scope(arena);
      if (g.has_en_cutoff) {
        T* f_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
        T* f_grad = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * 3 * d_atom) : nullptr;
        T* f_lap = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
        if (g.E_en_total > 0) {
          fir_nbr::eval_en_feat_csr_kernel<T>
              <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                  g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                  static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, d_metric_c, g.en_edge_bi, g.en_col_idx,
                  f_val, f_grad, f_lap);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        fir_nbr::sparse_embed_5p_jet_csr_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr, g.en_col_idx, f_val, f_grad,
                f_lap, P + lay_.embed.off_w, g0_5p);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        DeviceJetView<T> feat_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_in);
        fir_nbr::build_dense_1e_feat_5p_jet_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features, d_R_c,
                d_atoms_.data(), d_spins_.data(), z_ptr, d_metric_c, feat_5p);
        FERMINET_CUDA_LAUNCH_CHECK();
        cuda_linear_jet<T>(ctx, feat_5p, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), nullptr, g0_5p);
      }
    }
    if (rec_bb) {
      save_jet_val_plane<T>(ctx, g0_5p, tape_.g0.data() + offset * ne * d_g);
    }

    DeviceJetView<T> Q_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_qk);
    DeviceJetView<T> K_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_qk);
    DeviceJetView<T> V_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceJetView<T> g_in_5p = (t == 0) ? g0_5p : g_cur_5p;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0) {
        if (t == 0)
          cuda_copy_jet<T>(ctx, g0_5p, g_cur_5p);
        if (rec_bb) {
          save_jet_val_plane<T>(ctx, g_cur_5p, tape_.layers[t].post.data() + offset * ne * d_g);
        }
      } else {
        DeviceArenaScope mlp_scope(arena);
        DeviceJetView<T> z = g_in_5p;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceJetView<T> zn = make_device_arena_jet<T>(arena, B_c, 3, ne, mr.out_dim);
          cuda_linear_jet<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), nullptr, zn);
          if (p + 1 < n_mlp) {
            launch_tanh_bias_5p_jet_inplace<T>(ctx, B_c, ne, mr.out_dim, P + mr.off_b, zn);
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            T* pre_dst = (rec_bb && cfg_.use_layer_norm) ? (tape_.layers[t].pre.data() + offset * ne * d_g) : nullptr;
            T* post_dst = rec_bb ? (tape_.layers[t].post.data() + offset * ne * d_g) : nullptr;
            launch_fused_tanh_res_g0_rmsnorm_5p_jet<T>(ctx, arena, B_c, ne, d_g, g_in_5p, zn, P + mr.off_b, g0_5p,
                                                       gs_ptr, ns_ptr, g_cur_5p, pre_dst, post_dst);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * 5 * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(), W_qk, qk_mat);
          detail_fir::launch_split_qk<T>(ctx, qk_mat.data(), B_c * 5 * ne, d_qk, inv_sqrt_qk, Q_5p.data(), K_5p.data());
        } else {
          blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(), ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk),
                        Q_5p.stacked_matrix(), inv_sqrt_qk, T(0));
          cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), nullptr, K_5p);
        }
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), nullptr, V_5p);
        fir_attn::launch_fir_attn_l0_jet_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, Q_5p, K_5p, V_5p,
                                                c_8p_u, b_8p_u, a_sparse);
        if (cfg_.use_layer_norm) {
          fir_attn::launch_sparse_rmsnorm_jet<T>(ctx, arena, g, a_sparse, P + lay_.norm_a0.off, fir_math::kRmsNormEps,
                                                 a_sparse);
        }
        if (rec_bb) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape_.a_post[0].data() + offset * ne * d_a, a_sparse.val,
                                              B_c * ne * d_a * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        // Keep `Q_sp` and `ha_sp` in strictly disjoint scopes so they NEVER coexist in VRAM!
        {
          DeviceArenaScope dense_attn_scope(arena);
          auto Q_sp = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, d_qk);
          const auto& da = lay_.dense_attn[d_idx];
          fir_attn::launch_sparse_linear_jet<T>(ctx, a_sparse, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                                                nullptr, Q_sp, inv_sqrt_qk, T(0));
          if (d_qk > 0 && d_qk < 64) {
            DeviceArenaScope qk_scope(arena);
            const auto W_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
            DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * 5 * ne, 2 * d_qk);
            blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(), W_qk, qk_mat);
            detail_fir::launch_split_qk<T>(ctx, qk_mat.data(), B_c * 5 * ne, d_qk, inv_sqrt_qk, Q_5p.data(),
                                           K_5p.data());
          } else {
            blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(), ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                          Q_5p.stacked_matrix(), inv_sqrt_qk, T(0));
            cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), nullptr, K_5p);
          }
          fir_attn::launch_add_5p_to_sparse_jet<T>(ctx, Q_5p, Q_sp);
          cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), nullptr, V_5p);
          fir_attn::launch_fir_dense_attn_jet_csr<T>(ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride,
                                                     (1 + d_idx) * H, Q_sp, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse);
        }

        {
          DeviceArenaScope dense_mlp_scope(arena);
          auto ha_sp = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, d_a);
          DeviceJetView<T> hg_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_a);
          const auto& dm = lay_.dense_mlp[d_idx];
          fir_attn::launch_sparse_linear_jet<T>(ctx, a_sparse, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                                                nullptr, ha_sp);
          cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), nullptr, hg_5p);
          fir_attn::launch_fused_sparse_tanh_res_rmsnorm_jet<T>(
              ctx, arena, g, hg_5p, ha_sp, P + dm.off_b_a,
              cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr, fir_math::kRmsNormEps,
              cfg_.use_layer_norm, a_sparse,
              (rec_bb && cfg_.use_layer_norm) ? (tape_.da_prenorm[d_idx].data() + offset * ne * d_a) : nullptr);
          if (rec_bb) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape_.a_post[1 + d_idx].data() + offset * ne * d_a, a_sparse.val,
                                                B_c * ne * d_a * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
          }
        }
        ++d_idx;
      }
    }
  }

  // Orbitals + Envelopes + Sparse-Row Low-Rank Slater Jet:
  // Allocate `plr_sparse` FIRST so it reuses `ha_sp`'s freed slab cleanly with zero fragmentation!
  {
    DeviceArenaScope sl_scope(arena);
    const std::size_t M_mats = B_c * K_det;
    const std::size_t n_ch = lay_.active_spin_counts.size();
    auto plr_sparse = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, k_tot * rank);

    const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
    DeviceJetView<T> ae_loc_5p =
        (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3) : DeviceJetView<T>{};
    DeviceJetView<T> rae_loc_5p = (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
    if (na > 0) {
      fir_nbr::build_ae_rae_loc_5p_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, nullptr, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    T* a1e_val = arena.alloc<T>(M_mats * ne * ne);
    T* a1e_grad = arena.alloc<T>(M_mats * ne * 3 * ne);
    T* a1e_lap = arena.alloc<T>(M_mats * ne * ne);
    {
      ScopedHighPrecisionMatmul hp_guard(ctx);
      const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;
        const std::size_t m1_act = K_det * ne;

        {
          DeviceArenaScope e1_scope(arena);
          DeviceJetView<T> g_ch_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, d_g);
          gather_spin_5p_jet_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * d_g + 255) / 256), 256, 0, ctx.stream()>>>(B_c, ne, ns, s0, d_g,
                                                                                                  g_cur_5p, g_ch_5p);
          FERMINET_CUDA_LAUNCH_CHECK();
          const auto& o1_ref = lay_.orbital_1e[ch];
          if (fast_env_1e) {
            DeviceJetView<T> orb1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1_act);
            cuda_linear_jet<T>(ctx, g_ch_5p, ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                               o1_ref.has_bias ? (P + o1_ref.off_b + k_start * ne) : nullptr, orb1e_5p);
            fir_nbr::launch_fir_fuse_iso_env_1e_5p_scatter<T>(
                ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, cfg_.envelope_cutoff, P, rae_loc_5p,
                orb1e_5p, a1e_val, a1e_grad, a1e_lap,
                (rec_sl && tape_.has_env1) ? (tape_.env1[ch].data() + offset * ns * m1_act) : nullptr);
          } else {
            DeviceJetView<T> orb1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1);
            cuda_linear_jet<T>(ctx, g_ch_5p, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                               o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, orb1e_5p);
            DeviceJetView<T> env1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1);
            fir_nbr::eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff, P,
                                                 ae_loc_5p, rae_loc_5p, env1e_5p);
            fir_slater::fuse_env_1e_5p_scatter_active_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * K_det * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, k_tot, k_start, K_det, orb1e_5p, env1e_5p, a1e_val, a1e_grad, a1e_lap);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }

        {
          DeviceArenaScope lr_scope(arena);
          DeviceJetView<T> envlr_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, mr);
          fir_nbr::eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch, cfg_.envelope_cutoff, P,
                                               ae_loc_5p, rae_loc_5p, envlr_5p);
          if (rec_sl && tape_.has_env_lr) {
            save_jet_val_plane<T>(ctx, envlr_5p, tape_.env_lr[ch].data() + offset * ns * mr);
          }
          fir_attn::launch_project_and_fuse_orbital_lr_sparse<T>(
              ctx, arena, g, s0, ns, (n_ch == 1 && ns == ne && s0 == 0), a_sparse,
              ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr), envlr_5p, plr_sparse);
        }
      }
    }

    if (rec_sl && rank > 0) {
      const std::size_t tot_plr = B_c * K_det * ne * rank;
      pack_plr_val_to_tape_kernel<T><<<static_cast<unsigned int>((tot_plr + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, k_tot, k_start, K_det, rank, plr_sparse.val, tape_.plr.data() + offset * K_det * ne * rank);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    fir_slater::launch_fir_lowrank_slogdet_jet_sparse<T>(
        ctx, arena, g, K_det, k_start, k_tot, rank, s_scale, a1e_val, a1e_grad, a1e_lap, plr_sparse,
        P + lay_.off_lowrank_v, d_sign_c, d_log_abs_c, d_grad_c, d_lap_c,
        rec_sl ? (tape_.signs_k.data() + offset * K_det) : nullptr,
        rec_sl ? (tape_.logdets_k.data() + offset * K_det) : nullptr,
        rec_sl ? (tape_.ainv.data() + offset * K_det * ne * ne) : nullptr);
  }

  if (!lay_.reg.enabled) {
    arena.restore(cp_before_a);
  }

  // Three-Term Post-Determinant Jastrow Forward-Laplacian Jets
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  if (jp.enabled && ne >= 2) {
    detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, d_log_abs_c, d_grad_c, d_lap_c);
  }
  if (lay_.nj.enabled) {
    fir_jas::launch_fir_nj_jet_accum_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(), d_metric_c,
                                            pair_rbf_8p_u, g_cur_5p, d_log_abs_c, d_grad_c, d_lap_c);
  }
  if (lay_.reg.enabled) {
    fir_jas::launch_fir_reg_jastrow_jet_accum<T>(ctx, arena, g, cfg_, lay_, P, d_spins_.data(), g_cur_5p, a_sparse,
                                                 d_log_abs_c, d_grad_c, d_lap_c);
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_jet_batch(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_R,
                                          T* d_sign,
                                          T* d_log_abs,
                                          T* d_grad_r,
                                          T* d_lap_r,
                                          const T* d_metric_chol_LT) const {
  ctx.bind_device();
  if (B == 0)
    return;
  if (d_lap_r == nullptr) {
    eval_val_grad_batch(ctx, B, d_R, d_sign, d_log_abs, d_grad_r, d_metric_chol_LT);
    return;
  }
  maybe_release_idle_caches(ctx, 6ULL << 30);

  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const unsigned mode = d_metric_chol_LT ? 1u : 0u;

  const std::size_t base_cap = (this->jet_chunk_size() > 0) ? this->jet_chunk_size() : 256;
  const std::size_t auto_cap =
      std::is_same_v<T, float>
          ? ((ne >= 200) ? 48 : ((ne >= 140) ? 64 : ((ne >= 80) ? 128 : base_cap)))
          : ((ne >= 200) ? 24 : ((ne >= 120) ? 32 : ((ne >= 80) ? 64 : ((ne >= 50) ? 128 : base_cap))));
  std::size_t chunk = std::min(base_cap, auto_cap);

  const TapeLevel rec_level = prepare_tape(ctx, B, d_R);

  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  const std::size_t jb = this->walker_bytes_[this->Jet][mode];
  if (jb > 0 && capture == cudaStreamCaptureStatusNone) {
    const std::size_t avail = ctx.free_and_total_vram().first + ctx.arena().reusable_bytes();
    const std::size_t safe_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail / 3) : (avail / 3);
    chunk = std::min(chunk, std::max<std::size_t>(1, safe_budget / jb));
  }

  this->walker_chunks(ctx, B, chunk, this->Jet, mode, [&](std::size_t b0, std::size_t B_c) {
    eval_jet_chunk(ctx, B_c, d_R + b0 * D, d_sign ? (d_sign + b0) : nullptr, d_log_abs ? (d_log_abs + b0) : nullptr,
                   d_grad_r ? (d_grad_r + b0 * D) : nullptr, d_lap_r + b0,
                   d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr, rec_level, b0);
  });
  if (rec_level != TapeLevel::kNone)
    tape_.batch = B;
}

// =============================================================================
// 4. Reverse-Mode Parameter VJP + P-SPRING `O` + Bit-Consistent Sparse KFAC
// =============================================================================

#define FIR_INSTANTIATE_JET(T)                                                                                      \
  template void GpuFirNodusFormer<T>::eval_jet_chunk(CudaContext&, std::size_t, const T*, T*, T*, T*, T*, const T*, \
                                                     typename GpuFirNodusFormer<T>::TapeLevel, std::size_t) const;  \
  template void GpuFirNodusFormer<T>::eval_jet_batch(CudaContext&, std::size_t, const T*, T*, T*, T*, T*, const T*) \
      const;
FIR_INSTANTIATE_JET(float)
FIR_INSTANTIATE_JET(double)
#undef FIR_INSTANTIATE_JET

}  // namespace ferminet::cuda
