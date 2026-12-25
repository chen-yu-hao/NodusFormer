#include "src/cuda/net_fir_nodusformer_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace detail_fir {
namespace {
std::mutex& runtime_caps_mutex() {
  static std::mutex m;
  return m;
}
std::unordered_map<const void*, FirRuntimeCaps>& runtime_caps_map() {
  static std::unordered_map<const void*, FirRuntimeCaps> map;
  return map;
}
using namespace detail_fir;
template <typename T, int kC>
__global__ __launch_bounds__(128) void rmsnorm_primal_spec_warp_kernel(const T* X,
                                                                       const T* __restrict__ gamma,
                                                                       T* Y,
                                                                       std::size_t rows) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (row >= rows)
    return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);
  T x_reg[kItems];
  T ss = T(0);
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T v = X[base + c];
    x_reg[k] = v;
    ss = fir_math::fma_t(v, v, ss);
  }
  constexpr T kInvC = T(1) / static_cast<T>(kC);
  const T inv_rms = fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) * kInvC + static_cast<T>(fir_math::kRmsNormEps));
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T gc = (gamma != nullptr) ? ldg_t(gamma + c) : T(1);
    Y[base + c] = gc * x_reg[k] * inv_rms;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void rmsnorm_primal_warp_kernel(const T* X,
                                                                  const T* __restrict__ gamma,
                                                                  T* Y,
                                                                  std::size_t rows,
                                                                  std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows || C == 0)
    return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  T ss = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T v = xr[c];
    ss = fir_math::fma_t(v, v, ss);
  }
  const T inv_rms =
      fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) / static_cast<T>(C) + static_cast<T>(fir_math::kRmsNormEps));
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T gc = (gamma != nullptr) ? ldg_t(gamma + c) : T(1);
    yr[c] = gc * xr[c] * inv_rms;
  }
}

template <typename T, int kC>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel(
    const T* skip_in,
    const T* lin_in,
    const T* __restrict__ bias,
    const T* __restrict__ g0_in,
    const T* __restrict__ g0_scale,
    const T* __restrict__ norm_scale,
    T* tanh_out,
    T* __restrict__ pre_out,
    T* out,
    std::size_t rows) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (row >= rows)
    return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);
  T pre_reg[kItems];
  T ss = T(0);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T b = (bias != nullptr) ? ldg_t(bias + c) : T(0);
    const T t = fir_math::tanh_t(lin_in[base + c] + b);
    if (tanh_out != nullptr)
      tanh_out[base + c] = t;
    T pre = skip_in[base + c] + t;
    if (g0_in != nullptr && g0_scale != nullptr) {
      pre = fir_math::fma_t(ldg_t(g0_scale + c), g0_in[base + c], pre);
    }
    if (pre_out != nullptr)
      pre_out[base + c] = pre;
    pre_reg[k] = pre;
    if (norm_scale == nullptr) {
      out[base + c] = pre;
    } else {
      ss = fir_math::fma_t(pre, pre, ss);
    }
  }
  if (norm_scale == nullptr)
    return;

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  const T inv_rms = fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) * kInvC + static_cast<T>(fir_math::kRmsNormEps));
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    out[base + c] = ldg_t(norm_scale + c) * pre_reg[k] * inv_rms;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_primal_warp_kernel(const T* skip_in,
                                                                                    const T* lin_in,
                                                                                    const T* __restrict__ bias,
                                                                                    const T* __restrict__ g0_in,
                                                                                    const T* __restrict__ g0_scale,
                                                                                    const T* __restrict__ norm_scale,
                                                                                    T* tanh_out,
                                                                                    T* __restrict__ pre_out,
                                                                                    T* out,
                                                                                    std::size_t rows,
                                                                                    std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows || C == 0)
    return;

  const T* sk = skip_in + row * C;
  const T* li = lin_in + row * C;
  const T* g0 = (g0_in != nullptr) ? (g0_in + row * C) : nullptr;
  T* th_dst = (tanh_out != nullptr) ? (tanh_out + row * C) : nullptr;
  T* pr_dst = (pre_out != nullptr) ? (pre_out + row * C) : nullptr;
  T* y_dst = out + row * C;

  T ss = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T b = (bias != nullptr) ? ldg_t(bias + c) : T(0);
    const T t = fir_math::tanh_t(li[c] + b);
    if (th_dst != nullptr)
      th_dst[c] = t;
    T pre = sk[c] + t;
    if (g0 != nullptr && g0_scale != nullptr) {
      pre = fir_math::fma_t(ldg_t(g0_scale + c), g0[c], pre);
    }
    if (pr_dst != nullptr)
      pr_dst[c] = pre;
    if (norm_scale == nullptr) {
      y_dst[c] = pre;
    } else {
      ss = fir_math::fma_t(pre, pre, ss);
      if (pr_dst == nullptr)
        y_dst[c] = pre;
    }
  }
  if (norm_scale == nullptr)
    return;

  const T inv_rms =
      fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) / static_cast<T>(C) + static_cast<T>(fir_math::kRmsNormEps));
  const T* pre_src = (pr_dst != nullptr) ? pr_dst : y_dst;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    y_dst[c] = ldg_t(norm_scale + c) * pre_src[c] * inv_rms;
  }
}

template <typename T, int kC, int kLanes>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_primal_vec128_kernel(const T* skip_in,
                                                                                      const T* lin_in,
                                                                                      const T* __restrict__ bias,
                                                                                      const T* __restrict__ g0_in,
                                                                                      const T* __restrict__ g0_scale,
                                                                                      const T* __restrict__ norm_scale,
                                                                                      T* tanh_out,
                                                                                      T* __restrict__ pre_out,
                                                                                      T* out,
                                                                                      std::size_t rows) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  constexpr int kShift = (kLanes == 16) ? 4 : 5;
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> kShift;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & (kLanes - 1));
  if (row >= rows)
    return;

  constexpr int kVec = std::is_same_v<T, float> ? 4 : 2;
  constexpr int kItems = kC / (kLanes * kVec);
  const std::size_t base = row * static_cast<std::size_t>(kC);
  T pre_reg[kItems][kVec];
  T ss = T(0);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c0 = (static_cast<unsigned int>(k * kLanes) + lane) * kVec;
    if constexpr (std::is_same_v<T, float>) {
      const float4 sk = *reinterpret_cast<const float4*>(skip_in + base + c0);
      const float4 li = *reinterpret_cast<const float4*>(lin_in + base + c0);
      const float4 g0v = (g0_in != nullptr && g0_scale != nullptr) ? *reinterpret_cast<const float4*>(g0_in + base + c0)
                                                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      const float sk_a[4] = {sk.x, sk.y, sk.z, sk.w};
      const float li_a[4] = {li.x, li.y, li.z, li.w};
      const float g0_a[4] = {g0v.x, g0v.y, g0v.z, g0v.w};
      float th_a[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float b = (bias != nullptr) ? ldg_t(bias + c0 + v) : 0.0f;
        const float t = tanhf(li_a[v] + b);
        th_a[v] = t;
        float pre = sk_a[v] + t;
        if (g0_in != nullptr && g0_scale != nullptr) {
          pre = fmaf(ldg_t(g0_scale + c0 + v), g0_a[v], pre);
        }
        pre_reg[k][v] = pre;
        if (norm_scale != nullptr)
          ss = fmaf(pre, pre, ss);
      }
      if (tanh_out != nullptr) {
        *reinterpret_cast<float4*>(tanh_out + base + c0) = make_float4(th_a[0], th_a[1], th_a[2], th_a[3]);
      }
      const float4 pv = make_float4(pre_reg[k][0], pre_reg[k][1], pre_reg[k][2], pre_reg[k][3]);
      if (pre_out != nullptr)
        *reinterpret_cast<float4*>(pre_out + base + c0) = pv;
      if (norm_scale == nullptr)
        *reinterpret_cast<float4*>(out + base + c0) = pv;
    } else {
      const double2 sk = *reinterpret_cast<const double2*>(skip_in + base + c0);
      const double2 li = *reinterpret_cast<const double2*>(lin_in + base + c0);
      const double2 g0v = (g0_in != nullptr && g0_scale != nullptr)
                              ? *reinterpret_cast<const double2*>(g0_in + base + c0)
                              : make_double2(0.0, 0.0);
      const double sk_a[2] = {sk.x, sk.y};
      const double li_a[2] = {li.x, li.y};
      const double g0_a[2] = {g0v.x, g0v.y};
      double th_a[2];
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const double b = (bias != nullptr) ? ldg_t(bias + c0 + v) : 0.0;
        const double t = tanh(li_a[v] + b);
        th_a[v] = t;
        double pre = sk_a[v] + t;
        if (g0_in != nullptr && g0_scale != nullptr) {
          pre = fma(ldg_t(g0_scale + c0 + v), g0_a[v], pre);
        }
        pre_reg[k][v] = pre;
        if (norm_scale != nullptr)
          ss = fma(pre, pre, ss);
      }
      if (tanh_out != nullptr) {
        *reinterpret_cast<double2*>(tanh_out + base + c0) = make_double2(th_a[0], th_a[1]);
      }
      const double2 pv = make_double2(pre_reg[k][0], pre_reg[k][1]);
      if (pre_out != nullptr)
        *reinterpret_cast<double2*>(pre_out + base + c0) = pv;
      if (norm_scale == nullptr)
        *reinterpret_cast<double2*>(out + base + c0) = pv;
    }
  }
  if (norm_scale == nullptr)
    return;

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  const T inv_rms = fir_math::rsqrt_t(subwarp_sum_t<T, kLanes>(ss) * kInvC + static_cast<T>(fir_math::kRmsNormEps));
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c0 = (static_cast<unsigned int>(k * kLanes) + lane) * kVec;
    if constexpr (std::is_same_v<T, float>) {
      *reinterpret_cast<float4*>(out + base + c0) = make_float4(
          ldg_t(norm_scale + c0 + 0) * pre_reg[k][0] * inv_rms, ldg_t(norm_scale + c0 + 1) * pre_reg[k][1] * inv_rms,
          ldg_t(norm_scale + c0 + 2) * pre_reg[k][2] * inv_rms, ldg_t(norm_scale + c0 + 3) * pre_reg[k][3] * inv_rms);
    } else {
      *reinterpret_cast<double2*>(out + base + c0) = make_double2(ldg_t(norm_scale + c0 + 0) * pre_reg[k][0] * inv_rms,
                                                                  ldg_t(norm_scale + c0 + 1) * pre_reg[k][1] * inv_rms);
    }
  }
}

template <typename T, int kC>
__global__ __launch_bounds__(128) void fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel(const T* __restrict__ prenorm,
                                                                                      const T* __restrict__ norm_scale,
                                                                                      const T* dy_in,
                                                                                      const T* __restrict__ tanh_saved,
                                                                                      const T* __restrict__ skip_in,
                                                                                      const T* __restrict__ g0_in,
                                                                                      const T* __restrict__ g0_scale,
                                                                                      T* __restrict__ inv_rms_out,
                                                                                      T* __restrict__ dz_out,
                                                                                      T* dx_skip_out,
                                                                                      T* __restrict__ dg0_acc,
                                                                                      std::size_t rows) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (row >= rows)
    return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);

  if (norm_scale == nullptr) {
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
      const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
      const T dx = dy_in[base + c];
      if (dx_skip_out != nullptr && dx_skip_out != dy_in)
        dx_skip_out[base + c] = dx;
      if (g0_scale != nullptr && dg0_acc != nullptr) {
        dg0_acc[base + c] = fir_math::fma_t(ldg_t(g0_scale + c), dx, dg0_acc[base + c]);
      }
      if (dz_out != nullptr) {
        T th;
        if (tanh_saved != nullptr) {
          th = tanh_saved[base + c];
        } else {
          th = prenorm[base + c] - skip_in[base + c];
          if (g0_scale != nullptr && g0_in != nullptr) {
            th = fir_math::fma_t(-ldg_t(g0_scale + c), g0_in[base + c], th);
          }
        }
        dz_out[base + c] = dx * (T(1) - th * th);
      }
    }
    return;
  }

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  T xr[kItems];
  T dysc[kItems];
  T ms = T(0);
  T raw_dot = T(0);
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T xv = prenorm[base + c];
    const T ds = dy_in[base + c] * ldg_t(norm_scale + c);
    xr[k] = xv;
    dysc[k] = ds;
    ms = fir_math::fma_t(xv, xv, ms);
    raw_dot = fir_math::fma_t(ds, xv, raw_dot);
  }
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * kInvC + static_cast<T>(fir_math::kRmsNormEps));
  if (lane == 0 && inv_rms_out != nullptr)
    inv_rms_out[row] = s;
  const T s2_coeff = (s * s) * (fir_math::warp_sum<T>(raw_dot) * kInvC);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T dx = s * fir_math::fma_t(-xr[k], s2_coeff, dysc[k]);
    if (dx_skip_out != nullptr)
      dx_skip_out[base + c] = dx;
    if (g0_scale != nullptr && dg0_acc != nullptr) {
      dg0_acc[base + c] = fir_math::fma_t(ldg_t(g0_scale + c), dx, dg0_acc[base + c]);
    }
    if (dz_out != nullptr) {
      T th;
      if (tanh_saved != nullptr) {
        th = tanh_saved[base + c];
      } else {
        th = xr[k] - skip_in[base + c];
        if (g0_scale != nullptr && g0_in != nullptr) {
          th = fir_math::fma_t(-ldg_t(g0_scale + c), g0_in[base + c], th);
        }
      }
      dz_out[base + c] = dx * (T(1) - th * th);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void fused_rmsnorm_tanh_res_g0_vjp_warp_kernel(const T* __restrict__ prenorm,
                                                                                 const T* __restrict__ norm_scale,
                                                                                 const T* dy_in,
                                                                                 const T* __restrict__ tanh_saved,
                                                                                 const T* __restrict__ skip_in,
                                                                                 const T* __restrict__ g0_in,
                                                                                 const T* __restrict__ g0_scale,
                                                                                 T* __restrict__ inv_rms_out,
                                                                                 T* __restrict__ dz_out,
                                                                                 T* dx_skip_out,
                                                                                 T* __restrict__ dg0_acc,
                                                                                 std::size_t rows,
                                                                                 std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= rows || C == 0)
    return;

  const std::size_t base = row * C;
  if (norm_scale == nullptr) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T dx = dy_in[base + c];
      if (dx_skip_out != nullptr && dx_skip_out != dy_in)
        dx_skip_out[base + c] = dx;
      if (g0_scale != nullptr && dg0_acc != nullptr) {
        dg0_acc[base + c] = fir_math::fma_t(ldg_t(g0_scale + c), dx, dg0_acc[base + c]);
      }
      if (dz_out != nullptr) {
        T th;
        if (tanh_saved != nullptr) {
          th = tanh_saved[base + c];
        } else {
          th = prenorm[base + c] - skip_in[base + c];
          if (g0_scale != nullptr && g0_in != nullptr) {
            th = fir_math::fma_t(-ldg_t(g0_scale + c), g0_in[base + c], th);
          }
        }
        dz_out[base + c] = dx * (T(1) - th * th);
      }
    }
    return;
  }

  const T inv_c = T(1) / static_cast<T>(C);
  T ms = T(0);
  T raw_dot = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T xv = prenorm[base + c];
    const T ds = dy_in[base + c] * ldg_t(norm_scale + c);
    ms = fir_math::fma_t(xv, xv, ms);
    raw_dot = fir_math::fma_t(ds, xv, raw_dot);
  }
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * inv_c + static_cast<T>(fir_math::kRmsNormEps));
  if (lane == 0 && inv_rms_out != nullptr)
    inv_rms_out[row] = s;
  const T s2_coeff = (s * s) * (fir_math::warp_sum<T>(raw_dot) * inv_c);

  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T xv = prenorm[base + c];
    const T dx = s * fir_math::fma_t(-xv, s2_coeff, dy_in[base + c] * ldg_t(norm_scale + c));
    if (dx_skip_out != nullptr)
      dx_skip_out[base + c] = dx;
    if (g0_scale != nullptr && dg0_acc != nullptr) {
      dg0_acc[base + c] = fir_math::fma_t(ldg_t(g0_scale + c), dx, dg0_acc[base + c]);
    }
    if (dz_out != nullptr) {
      T th;
      if (tanh_saved != nullptr) {
        th = tanh_saved[base + c];
      } else {
        th = xv - skip_in[base + c];
        if (g0_scale != nullptr && g0_in != nullptr) {
          th = fir_math::fma_t(-ldg_t(g0_scale + c), g0_in[base + c], th);
        }
      }
      dz_out[base + c] = dx * (T(1) - th * th);
    }
  }
}

template <typename T, int kC, int kLanes>
__global__ __launch_bounds__(128) void fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel(const T* __restrict__ prenorm,
                                                                                   const T* __restrict__ norm_scale,
                                                                                   const T* dy_in,
                                                                                   const T* __restrict__ tanh_saved,
                                                                                   const T* __restrict__ skip_in,
                                                                                   const T* __restrict__ g0_in,
                                                                                   const T* __restrict__ g0_scale,
                                                                                   T* __restrict__ inv_rms_out,
                                                                                   T* __restrict__ dz_out,
                                                                                   T* dx_skip_out,
                                                                                   T* __restrict__ dg0_acc,
                                                                                   std::size_t rows) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  constexpr int kShift = (kLanes == 16) ? 4 : 5;
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> kShift;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & (kLanes - 1));
  if (row >= rows)
    return;

  constexpr int kVec = std::is_same_v<T, float> ? 4 : 2;
  constexpr int kItems = kC / (kLanes * kVec);
  const std::size_t base = row * static_cast<std::size_t>(kC);

  if (norm_scale == nullptr) {
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
      const unsigned int c0 = (static_cast<unsigned int>(k * kLanes) + lane) * kVec;
      if constexpr (std::is_same_v<T, float>) {
        const float4 dyv = *reinterpret_cast<const float4*>(dy_in + base + c0);
        if (dx_skip_out != nullptr && dx_skip_out != dy_in) {
          *reinterpret_cast<float4*>(dx_skip_out + base + c0) = dyv;
        }
        const float dx_a[4] = {dyv.x, dyv.y, dyv.z, dyv.w};
        if (g0_scale != nullptr && dg0_acc != nullptr) {
          float4 dg = *reinterpret_cast<const float4*>(dg0_acc + base + c0);
          dg.x = fmaf(ldg_t(g0_scale + c0 + 0), dx_a[0], dg.x);
          dg.y = fmaf(ldg_t(g0_scale + c0 + 1), dx_a[1], dg.y);
          dg.z = fmaf(ldg_t(g0_scale + c0 + 2), dx_a[2], dg.z);
          dg.w = fmaf(ldg_t(g0_scale + c0 + 3), dx_a[3], dg.w);
          *reinterpret_cast<float4*>(dg0_acc + base + c0) = dg;
        }
        if (dz_out != nullptr) {
          float th_a[4];
          if (tanh_saved != nullptr) {
            const float4 tv = *reinterpret_cast<const float4*>(tanh_saved + base + c0);
            th_a[0] = tv.x;
            th_a[1] = tv.y;
            th_a[2] = tv.z;
            th_a[3] = tv.w;
          } else {
            const float4 pv = *reinterpret_cast<const float4*>(prenorm + base + c0);
            const float4 sv = *reinterpret_cast<const float4*>(skip_in + base + c0);
            th_a[0] = pv.x - sv.x;
            th_a[1] = pv.y - sv.y;
            th_a[2] = pv.z - sv.z;
            th_a[3] = pv.w - sv.w;
            if (g0_scale != nullptr && g0_in != nullptr) {
              const float4 gv = *reinterpret_cast<const float4*>(g0_in + base + c0);
              th_a[0] = fmaf(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
              th_a[1] = fmaf(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
              th_a[2] = fmaf(-ldg_t(g0_scale + c0 + 2), gv.z, th_a[2]);
              th_a[3] = fmaf(-ldg_t(g0_scale + c0 + 3), gv.w, th_a[3]);
            }
          }
          *reinterpret_cast<float4*>(dz_out + base + c0) =
              make_float4(dx_a[0] * (1.0f - th_a[0] * th_a[0]), dx_a[1] * (1.0f - th_a[1] * th_a[1]),
                          dx_a[2] * (1.0f - th_a[2] * th_a[2]), dx_a[3] * (1.0f - th_a[3] * th_a[3]));
        }
      } else {
        const double2 dyv = *reinterpret_cast<const double2*>(dy_in + base + c0);
        if (dx_skip_out != nullptr && dx_skip_out != dy_in) {
          *reinterpret_cast<double2*>(dx_skip_out + base + c0) = dyv;
        }
        const double dx_a[2] = {dyv.x, dyv.y};
        if (g0_scale != nullptr && dg0_acc != nullptr) {
          double2 dg = *reinterpret_cast<const double2*>(dg0_acc + base + c0);
          dg.x = fma(ldg_t(g0_scale + c0 + 0), dx_a[0], dg.x);
          dg.y = fma(ldg_t(g0_scale + c0 + 1), dx_a[1], dg.y);
          *reinterpret_cast<double2*>(dg0_acc + base + c0) = dg;
        }
        if (dz_out != nullptr) {
          double th_a[2];
          if (tanh_saved != nullptr) {
            const double2 tv = *reinterpret_cast<const double2*>(tanh_saved + base + c0);
            th_a[0] = tv.x;
            th_a[1] = tv.y;
          } else {
            const double2 pv = *reinterpret_cast<const double2*>(prenorm + base + c0);
            const double2 sv = *reinterpret_cast<const double2*>(skip_in + base + c0);
            th_a[0] = pv.x - sv.x;
            th_a[1] = pv.y - sv.y;
            if (g0_scale != nullptr && g0_in != nullptr) {
              const double2 gv = *reinterpret_cast<const double2*>(g0_in + base + c0);
              th_a[0] = fma(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
              th_a[1] = fma(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
            }
          }
          *reinterpret_cast<double2*>(dz_out + base + c0) =
              make_double2(dx_a[0] * (1.0 - th_a[0] * th_a[0]), dx_a[1] * (1.0 - th_a[1] * th_a[1]));
        }
      }
    }
    return;
  }

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  T xr[kItems][kVec];
  T dysc[kItems][kVec];
  T ms = T(0);
  T raw_dot = T(0);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c0 = (static_cast<unsigned int>(k * kLanes) + lane) * kVec;
    if constexpr (std::is_same_v<T, float>) {
      const float4 pv = *reinterpret_cast<const float4*>(prenorm + base + c0);
      const float4 dyv = *reinterpret_cast<const float4*>(dy_in + base + c0);
      xr[k][0] = pv.x;
      xr[k][1] = pv.y;
      xr[k][2] = pv.z;
      xr[k][3] = pv.w;
      dysc[k][0] = dyv.x * ldg_t(norm_scale + c0 + 0);
      dysc[k][1] = dyv.y * ldg_t(norm_scale + c0 + 1);
      dysc[k][2] = dyv.z * ldg_t(norm_scale + c0 + 2);
      dysc[k][3] = dyv.w * ldg_t(norm_scale + c0 + 3);
    } else {
      const double2 pv = *reinterpret_cast<const double2*>(prenorm + base + c0);
      const double2 dyv = *reinterpret_cast<const double2*>(dy_in + base + c0);
      xr[k][0] = pv.x;
      xr[k][1] = pv.y;
      dysc[k][0] = dyv.x * ldg_t(norm_scale + c0 + 0);
      dysc[k][1] = dyv.y * ldg_t(norm_scale + c0 + 1);
    }
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      ms = fir_math::fma_t(xr[k][v], xr[k][v], ms);
      raw_dot = fir_math::fma_t(dysc[k][v], xr[k][v], raw_dot);
    }
  }

  const T s = fir_math::rsqrt_t(subwarp_sum_t<T, kLanes>(ms) * kInvC + static_cast<T>(fir_math::kRmsNormEps));
  if (lane == 0 && inv_rms_out != nullptr)
    inv_rms_out[row] = s;
  const T s2_coeff = (s * s) * (subwarp_sum_t<T, kLanes>(raw_dot) * kInvC);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c0 = (static_cast<unsigned int>(k * kLanes) + lane) * kVec;
    T dx_a[kVec];
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      dx_a[v] = s * fir_math::fma_t(-xr[k][v], s2_coeff, dysc[k][v]);
    }
    if constexpr (std::is_same_v<T, float>) {
      if (dx_skip_out != nullptr) {
        *reinterpret_cast<float4*>(dx_skip_out + base + c0) = make_float4(dx_a[0], dx_a[1], dx_a[2], dx_a[3]);
      }
      if (g0_scale != nullptr && dg0_acc != nullptr) {
        float4 dg = *reinterpret_cast<const float4*>(dg0_acc + base + c0);
        dg.x = fmaf(ldg_t(g0_scale + c0 + 0), dx_a[0], dg.x);
        dg.y = fmaf(ldg_t(g0_scale + c0 + 1), dx_a[1], dg.y);
        dg.z = fmaf(ldg_t(g0_scale + c0 + 2), dx_a[2], dg.z);
        dg.w = fmaf(ldg_t(g0_scale + c0 + 3), dx_a[3], dg.w);
        *reinterpret_cast<float4*>(dg0_acc + base + c0) = dg;
      }
      if (dz_out != nullptr) {
        float th_a[4];
        if (tanh_saved != nullptr) {
          const float4 tv = *reinterpret_cast<const float4*>(tanh_saved + base + c0);
          th_a[0] = tv.x;
          th_a[1] = tv.y;
          th_a[2] = tv.z;
          th_a[3] = tv.w;
        } else {
          const float4 sv = *reinterpret_cast<const float4*>(skip_in + base + c0);
          th_a[0] = xr[k][0] - sv.x;
          th_a[1] = xr[k][1] - sv.y;
          th_a[2] = xr[k][2] - sv.z;
          th_a[3] = xr[k][3] - sv.w;
          if (g0_scale != nullptr && g0_in != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(g0_in + base + c0);
            th_a[0] = fmaf(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
            th_a[1] = fmaf(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
            th_a[2] = fmaf(-ldg_t(g0_scale + c0 + 2), gv.z, th_a[2]);
            th_a[3] = fmaf(-ldg_t(g0_scale + c0 + 3), gv.w, th_a[3]);
          }
        }
        *reinterpret_cast<float4*>(dz_out + base + c0) =
            make_float4(dx_a[0] * (1.0f - th_a[0] * th_a[0]), dx_a[1] * (1.0f - th_a[1] * th_a[1]),
                        dx_a[2] * (1.0f - th_a[2] * th_a[2]), dx_a[3] * (1.0f - th_a[3] * th_a[3]));
      }
    } else {
      if (dx_skip_out != nullptr) {
        *reinterpret_cast<double2*>(dx_skip_out + base + c0) = make_double2(dx_a[0], dx_a[1]);
      }
      if (g0_scale != nullptr && dg0_acc != nullptr) {
        double2 dg = *reinterpret_cast<const double2*>(dg0_acc + base + c0);
        dg.x = fma(ldg_t(g0_scale + c0 + 0), dx_a[0], dg.x);
        dg.y = fma(ldg_t(g0_scale + c0 + 1), dx_a[1], dg.y);
        *reinterpret_cast<double2*>(dg0_acc + base + c0) = dg;
      }
      if (dz_out != nullptr) {
        double th_a[2];
        if (tanh_saved != nullptr) {
          const double2 tv = *reinterpret_cast<const double2*>(tanh_saved + base + c0);
          th_a[0] = tv.x;
          th_a[1] = tv.y;
        } else {
          const double2 sv = *reinterpret_cast<const double2*>(skip_in + base + c0);
          th_a[0] = xr[k][0] - sv.x;
          th_a[1] = xr[k][1] - sv.y;
          if (g0_scale != nullptr && g0_in != nullptr) {
            const double2 gv = *reinterpret_cast<const double2*>(g0_in + base + c0);
            th_a[0] = fma(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
            th_a[1] = fma(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
          }
        }
        *reinterpret_cast<double2*>(dz_out + base + c0) =
            make_double2(dx_a[0] * (1.0 - th_a[0] * th_a[0]), dx_a[1] * (1.0 - th_a[1] * th_a[1]));
      }
    }
  }
}

template <typename T, int kC>
__global__ __launch_bounds__(128) void tanh_add_bias_vec128_row_kernel(std::size_t rows,
                                                                       const T* __restrict__ bias,
                                                                       T* __restrict__ mat) {
  constexpr int kVec = std::is_same_v<T, float> ? 4 : 2;
  constexpr int kThreads = kC / kVec;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= rows || threadIdx.x >= kThreads)
    return;
  const unsigned int c0 = threadIdx.x * kVec;
  T* ptr = mat + row * static_cast<std::size_t>(kC) + c0;
  if constexpr (std::is_same_v<T, float>) {
    float4 v = *reinterpret_cast<const float4*>(ptr);
    v.x = tanhf(v.x + ldg_t(bias + c0 + 0));
    v.y = tanhf(v.y + ldg_t(bias + c0 + 1));
    v.z = tanhf(v.z + ldg_t(bias + c0 + 2));
    v.w = tanhf(v.w + ldg_t(bias + c0 + 3));
    *reinterpret_cast<float4*>(ptr) = v;
  } else {
    double2 v = *reinterpret_cast<const double2*>(ptr);
    v.x = tanh(v.x + ldg_t(bias + c0 + 0));
    v.y = tanh(v.y + ldg_t(bias + c0 + 1));
    *reinterpret_cast<double2*>(ptr) = v;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void tanh_vjp_inplace_vec128_kernel(std::size_t n_vec,
                                                                      const T* __restrict__ y,
                                                                      T* __restrict__ dx) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec)
    return;
  if constexpr (std::is_same_v<T, float>) {
    const float4 yv = reinterpret_cast<const float4*>(y)[i];
    float4 dv = reinterpret_cast<const float4*>(dx)[i];
    dv.x *= fmaf(-yv.x, yv.x, 1.0f);
    dv.y *= fmaf(-yv.y, yv.y, 1.0f);
    dv.z *= fmaf(-yv.z, yv.z, 1.0f);
    dv.w *= fmaf(-yv.w, yv.w, 1.0f);
    reinterpret_cast<float4*>(dx)[i] = dv;
  } else {
    const double2 yv = reinterpret_cast<const double2*>(y)[i];
    double2 dv = reinterpret_cast<const double2*>(dx)[i];
    dv.x *= fma(-yv.x, yv.x, 1.0);
    dv.y *= fma(-yv.y, yv.y, 1.0);
    reinterpret_cast<double2*>(dx)[i] = dv;
  }
}

template <typename T>
__global__ void pack_w_qk_kernel(std::size_t d_g,
                                 std::size_t d_qk,
                                 const T* __restrict__ w_q,
                                 const T* __restrict__ w_k,
                                 T* __restrict__ w_qk_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t cols2 = 2 * d_qk;
  if (idx >= d_g * cols2)
    return;
  const std::size_t r = idx / cols2;
  const std::size_t c = idx - r * cols2;
  w_qk_out[idx] = (c < d_qk) ? w_q[r * d_qk + c] : w_k[r * d_qk + (c - d_qk)];
}

template <typename T>
__global__ __launch_bounds__(256) void split_qk_vec128_kernel(std::size_t rows,
                                                              unsigned int d_qk_vec,
                                                              T q_scale,
                                                              const T* __restrict__ qk_in,
                                                              T* __restrict__ q_out,
                                                              T* __restrict__ k_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = rows * static_cast<std::size_t>(d_qk_vec);
  if (idx >= tot)
    return;
  const std::size_t r = idx / d_qk_vec;
  const unsigned int cv = static_cast<unsigned int>(idx - r * d_qk_vec);
  const std::size_t src_r = r * (2u * static_cast<std::size_t>(d_qk_vec));
  if constexpr (std::is_same_v<T, float>) {
    float4 qv = reinterpret_cast<const float4*>(qk_in)[src_r + cv];
    const float4 kv = reinterpret_cast<const float4*>(qk_in)[src_r + d_qk_vec + cv];
    qv.x *= q_scale;
    qv.y *= q_scale;
    qv.z *= q_scale;
    qv.w *= q_scale;
    reinterpret_cast<float4*>(q_out)[idx] = qv;
    reinterpret_cast<float4*>(k_out)[idx] = kv;
  } else {
    double2 qv = reinterpret_cast<const double2*>(qk_in)[src_r + cv];
    const double2 kv = reinterpret_cast<const double2*>(qk_in)[src_r + d_qk_vec + cv];
    qv.x *= q_scale;
    qv.y *= q_scale;
    reinterpret_cast<double2*>(q_out)[idx] = qv;
    reinterpret_cast<double2*>(k_out)[idx] = kv;
  }
}

template <typename T>
__global__ void split_qk_scalar_kernel(std::size_t rows,
                                       std::size_t d_qk,
                                       T q_scale,
                                       const T* __restrict__ qk_in,
                                       T* __restrict__ q_out,
                                       T* __restrict__ k_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * d_qk)
    return;
  const std::size_t r = idx / d_qk;
  const std::size_t c = idx - r * d_qk;
  q_out[idx] = q_scale * qk_in[r * (2 * d_qk) + c];
  k_out[idx] = qk_in[r * (2 * d_qk) + d_qk + c];
}

template <typename T>
__global__ void add_vec_inplace_kernel(std::size_t n, const T* __restrict__ src, T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] += src[idx];
}

}  // namespace

void set_runtime_caps(const void* key, const FirRuntimeCaps& c) {
  std::lock_guard<std::mutex> lk(runtime_caps_mutex());
  runtime_caps_map()[key] = c;
}

void erase_runtime_caps(const void* key) noexcept {
  try {
    std::lock_guard<std::mutex> lk(runtime_caps_mutex());
    runtime_caps_map().erase(key);
  } catch (...) {
  }
}

FirRuntimeCaps get_runtime_caps(const void* key,
                                std::size_t def_ee_nbr,
                                std::size_t def_ee_upair,
                                std::size_t def_en_nbr,
                                std::size_t def_jas_upair,
                                bool def_can_overflow) {
  std::lock_guard<std::mutex> lk(runtime_caps_mutex());
  auto it = runtime_caps_map().find(key);
  if (it != runtime_caps_map().end())
    return it->second;
  return FirRuntimeCaps{def_ee_nbr, def_ee_upair, def_en_nbr, def_jas_upair, def_can_overflow, false};
}

template <typename T>
FirRuntimeCaps ensure_tuned_runtime_caps(const void* key,
                                         CudaContext& ctx,
                                         std::size_t B,
                                         std::size_t ne,
                                         std::size_t na,
                                         std::size_t cfg_ee_nbr,
                                         std::size_t cfg_ee_upair,
                                         std::size_t cfg_en_nbr,
                                         std::size_t cfg_jas_upair,
                                         bool cfg_can_overflow,
                                         double ee_cutoff,
                                         double en_cutoff,
                                         double jas_cutoff,
                                         bool need_sep_jas,
                                         const T* d_R,
                                         const T* d_atoms) {
  auto cur = get_runtime_caps(key, cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, cfg_can_overflow);
  if (cur.tuned || B == 0)
    return cur;
  const bool has_en = (en_cutoff > 0.0 && na > 0);
  if ((ne <= 32 && (!has_en || na <= 32)) ||
      (cfg_ee_nbr <= 16 && cfg_en_nbr <= 16 && cfg_ee_upair <= 64 && cfg_jas_upair <= 64)) {
    cur.tuned = true;
    set_runtime_caps(key, cur);
    return cur;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
  if (cap_st != cudaStreamCaptureStatusNone)
    return cur;

  const std::size_t B_probe = std::min<std::size_t>(B, 64);
  const auto pm = fir_nbr::probe_max_graph_caps<T>(ctx, ctx.arena(), B_probe, ne, na, ee_cutoff, en_cutoff, jas_cutoff,
                                                   need_sep_jas, d_R, d_atoms);
  cur.ee_nbr =
      (ne <= 1)
          ? 0
          : (ne <= 32 ? cfg_ee_nbr
                      : std::min<std::size_t>(cfg_ee_nbr, std::max<std::size_t>(16, (3 * pm.max_ee_deg) / 2 + 8)));
  cur.ee_upair = (ne <= 1) ? 0
                           : (ne <= 32 ? cfg_ee_upair
                                       : std::min<std::size_t>(
                                             cfg_ee_upair, std::max<std::size_t>(64, (3 * pm.max_ee_upairs) / 2 + ne)));
  cur.en_nbr =
      has_en ? (na <= 32 ? cfg_en_nbr
                         : std::min<std::size_t>(cfg_en_nbr, std::max<std::size_t>(16, (3 * pm.max_en_deg) / 2 + 4)))
             : cfg_en_nbr;
  cur.jas_upair =
      need_sep_jas
          ? ((ne <= 1) ? 0
                       : (ne <= 32 ? cfg_jas_upair
                                   : std::min<std::size_t>(
                                         cfg_jas_upair, std::max<std::size_t>(64, (3 * pm.max_jas_upairs) / 2 + ne))))
          : cur.ee_upair;
  const std::size_t max_all_upairs = (ne > 1) ? (ne * (ne - 1)) / 2 : 0;
  cur.can_overflow = cfg_can_overflow || (ne > 1 && (cur.ee_nbr < ne - 1 || cur.ee_upair < max_all_upairs)) ||
                     (has_en && cur.en_nbr < na) || (need_sep_jas && ne > 1 && cur.jas_upair < max_all_upairs);
  cur.tuned = true;
  set_runtime_caps(key, cur);
  return cur;
}

bool maybe_expand_runtime_caps(const void* key,
                               std::size_t ne,
                               std::size_t na,
                               bool has_en,
                               bool need_sep_jas,
                               std::size_t cfg_ee_nbr,
                               std::size_t cfg_ee_upair,
                               std::size_t cfg_en_nbr,
                               std::size_t cfg_jas_upair,
                               bool cfg_can_overflow) {
  std::lock_guard<std::mutex> lk(runtime_caps_mutex());
  auto it = runtime_caps_map().find(key);
  if (it == runtime_caps_map().end())
    return false;
  auto& c = it->second;
  if (c.ee_nbr >= cfg_ee_nbr && c.ee_upair >= cfg_ee_upair && c.en_nbr >= cfg_en_nbr && c.jas_upair >= cfg_jas_upair) {
    return false;
  }
  c.ee_nbr = std::min<std::size_t>(cfg_ee_nbr, std::max<std::size_t>(c.ee_nbr * 2, 16));
  c.ee_upair = std::min<std::size_t>(cfg_ee_upair, std::max<std::size_t>(c.ee_upair * 2, 64));
  c.en_nbr = std::min<std::size_t>(cfg_en_nbr, std::max<std::size_t>(c.en_nbr * 2, 16));
  c.jas_upair =
      need_sep_jas ? std::min<std::size_t>(cfg_jas_upair, std::max<std::size_t>(c.jas_upair * 2, 64)) : c.ee_upair;
  const std::size_t max_all_upairs = (ne > 1) ? (ne * (ne - 1)) / 2 : 0;
  c.can_overflow = cfg_can_overflow || (ne > 1 && (c.ee_nbr < ne - 1 || c.ee_upair < max_all_upairs)) ||
                   (has_en && c.en_nbr < na) || (need_sep_jas && ne > 1 && c.jas_upair < max_all_upairs);
  return true;
}

template <typename T>
void launch_rmsnorm_primal(CudaContext& ctx, const T* X, const T* gamma, T* Y, std::size_t rows, std::size_t C) {
  if (rows == 0 || C == 0)
    return;
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256) {
    rmsnorm_primal_spec_warp_kernel<T, 256><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64) {
    rmsnorm_primal_spec_warp_kernel<T, 64><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128) {
    rmsnorm_primal_spec_warp_kernel<T, 128><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    rmsnorm_primal_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void launch_fused_tanh_res_g0_rmsnorm_primal(CudaContext& ctx,
                                             const T* skip_in,
                                             const T* lin_in,
                                             const T* bias,
                                             const T* g0_in,
                                             const T* g0_scale,
                                             const T* norm_scale,
                                             T* tanh_out,
                                             T* pre_out,
                                             T* out,
                                             std::size_t rows,
                                             std::size_t C) {
  if (rows == 0 || C == 0)
    return;
  const bool vec_ok = is_aligned16(skip_in) && is_aligned16(lin_in) && is_aligned16(g0_in) && is_aligned16(tanh_out) &&
                      is_aligned16(pre_out) && is_aligned16(out);
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256 && vec_ok) {
    fused_tanh_res_g0_rmsnorm_primal_vec128_kernel<T, 256, 32><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64 && vec_ok) {
    if constexpr (std::is_same_v<T, float>) {
      const unsigned int hblks = static_cast<unsigned int>((rows * 16 + 127) / 128);
      fused_tanh_res_g0_rmsnorm_primal_vec128_kernel<T, 64, 16><<<hblks, 128, 0, ctx.stream()>>>(
          skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      fused_tanh_res_g0_rmsnorm_primal_vec128_kernel<T, 64, 32><<<blks, 128, 0, ctx.stream()>>>(
          skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else if (C == 256) {
    fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel<T, 256><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64) {
    fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel<T, 64><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128) {
    fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel<T, 128><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void launch_fused_rmsnorm_tanh_res_g0_vjp(CudaContext& ctx,
                                          const T* prenorm,
                                          const T* norm_scale,
                                          const T* dy_in,
                                          const T* tanh_saved,
                                          const T* skip_in,
                                          const T* g0_in,
                                          const T* g0_scale,
                                          T* inv_rms_out,
                                          T* dz_out,
                                          T* dx_skip_out,
                                          T* dg0_acc,
                                          std::size_t rows,
                                          std::size_t C) {
  if (rows == 0 || C == 0)
    return;
  const bool vec_ok = is_aligned16(prenorm) && is_aligned16(dy_in) && is_aligned16(tanh_saved) &&
                      is_aligned16(skip_in) && is_aligned16(g0_in) && is_aligned16(dz_out) &&
                      is_aligned16(dx_skip_out) && is_aligned16(dg0_acc);
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256 && vec_ok) {
    fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel<T, 256, 32>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out,
                                         dz_out, dx_skip_out, dg0_acc, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64 && vec_ok) {
    if constexpr (std::is_same_v<T, float>) {
      const unsigned int hblks = static_cast<unsigned int>((rows * 16 + 127) / 128);
      fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel<T, 64, 16>
          <<<hblks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale,
                                            inv_rms_out, dz_out, dx_skip_out, dg0_acc, rows);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel<T, 64, 32>
          <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale,
                                           inv_rms_out, dz_out, dx_skip_out, dg0_acc, rows);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else if (C == 256) {
    fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel<T, 256>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out,
                                         dz_out, dx_skip_out, dg0_acc, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64) {
    fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel<T, 64>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out,
                                         dz_out, dx_skip_out, dg0_acc, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128) {
    fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel<T, 128>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out,
                                         dz_out, dx_skip_out, dg0_acc, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fused_rmsnorm_tanh_res_g0_vjp_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, tanh_saved,
                                                                                 skip_in, g0_in, g0_scale, inv_rms_out,
                                                                                 dz_out, dx_skip_out, dg0_acc, rows, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void launch_tanh_add_bias(CudaContext& ctx, std::size_t rows, std::size_t C, const T* bias, T* mat) {
  if (rows == 0 || C == 0)
    return;
  if (C == 256 && is_aligned16(mat)) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 64u : 128u;
    tanh_add_bias_vec128_row_kernel<T, 256>
        <<<static_cast<unsigned int>(rows), kThr, 0, ctx.stream()>>>(rows, bias, mat);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128 && is_aligned16(mat)) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 32u : 64u;
    tanh_add_bias_vec128_row_kernel<T, 128>
        <<<static_cast<unsigned int>(rows), kThr, 0, ctx.stream()>>>(rows, bias, mat);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64 && is_aligned16(mat)) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 16u : 32u;
    tanh_add_bias_vec128_row_kernel<T, 64><<<static_cast<unsigned int>(rows), kThr, 0, ctx.stream()>>>(rows, bias, mat);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fir_jas::tanh_add_bias_kernel<T>
        <<<static_cast<unsigned int>((rows * C + 255) / 256), 256, 0, ctx.stream()>>>(rows, C, bias, mat);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void launch_tanh_vjp_inplace(CudaContext& ctx, const T* y, T* dx, std::size_t n) {
  if (n == 0)
    return;
  constexpr std::size_t kVec = std::is_same_v<T, float> ? 4 : 2;
  if ((n % kVec) == 0 && is_aligned16(y) && is_aligned16(dx)) {
    const std::size_t n_vec = n / kVec;
    tanh_vjp_inplace_vec128_kernel<T>
        <<<static_cast<unsigned int>((n_vec + 255) / 256), 256, 0, ctx.stream()>>>(n_vec, y, dx);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    cuda_tanh_vjp_from_output<T>(ctx, y, dx, dx, n, false);
  }
}

template <typename T>
ConstDeviceMatrixView<T> pack_w_qk(CudaContext& ctx,
                                   DeviceArena& arena,
                                   const T* w_q,
                                   const T* w_k,
                                   std::size_t d_g,
                                   std::size_t d_qk) {
  const std::size_t tot = d_g * 2 * d_qk;
  T* buf = arena.alloc<T>(tot);
  if (tot > 0) {
    pack_w_qk_kernel<T>
        <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(d_g, d_qk, w_q, w_k, buf);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  return ConstDeviceMatrixView<T>(buf, d_g, 2 * d_qk);
}

template <typename T>
void launch_split_qk(CudaContext& ctx,
                     const T* qk_in,
                     std::size_t rows,
                     std::size_t d_qk,
                     T q_scale,
                     T* q_out,
                     T* k_out) {
  if (rows == 0 || d_qk == 0)
    return;
  constexpr std::size_t kVec = std::is_same_v<T, float> ? 4 : 2;
  if ((d_qk % kVec) == 0 && is_aligned16(qk_in) && is_aligned16(q_out) && is_aligned16(k_out)) {
    const unsigned int d_v = static_cast<unsigned int>(d_qk / kVec);
    const std::size_t tot = rows * d_v;
    split_qk_vec128_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        rows, d_v, q_scale, qk_in, q_out, k_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    split_qk_scalar_kernel<T><<<static_cast<unsigned int>((rows * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
        rows, d_qk, q_scale, qk_in, q_out, k_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void launch_add_vec_inplace(CudaContext& ctx, std::size_t n, const T* src, T* dst) {
  if (n == 0)
    return;
  add_vec_inplace_kernel<T><<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(n, src, dst);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template FirRuntimeCaps ensure_tuned_runtime_caps<float>(const void*,
                                                         CudaContext&,
                                                         std::size_t,
                                                         std::size_t,
                                                         std::size_t,
                                                         std::size_t,
                                                         std::size_t,
                                                         std::size_t,
                                                         std::size_t,
                                                         bool,
                                                         double,
                                                         double,
                                                         double,
                                                         bool,
                                                         const float*,
                                                         const float*);
template FirRuntimeCaps ensure_tuned_runtime_caps<double>(const void*,
                                                          CudaContext&,
                                                          std::size_t,
                                                          std::size_t,
                                                          std::size_t,
                                                          std::size_t,
                                                          std::size_t,
                                                          std::size_t,
                                                          std::size_t,
                                                          bool,
                                                          double,
                                                          double,
                                                          double,
                                                          bool,
                                                          const double*,
                                                          const double*);
template void launch_rmsnorm_primal<float>(CudaContext&, const float*, const float*, float*, std::size_t, std::size_t);
template void launch_rmsnorm_primal<double>(CudaContext&,
                                            const double*,
                                            const double*,
                                            double*,
                                            std::size_t,
                                            std::size_t);
template void launch_fused_tanh_res_g0_rmsnorm_primal<float>(CudaContext&,
                                                             const float*,
                                                             const float*,
                                                             const float*,
                                                             const float*,
                                                             const float*,
                                                             const float*,
                                                             float*,
                                                             float*,
                                                             float*,
                                                             std::size_t,
                                                             std::size_t);
template void launch_fused_tanh_res_g0_rmsnorm_primal<double>(CudaContext&,
                                                              const double*,
                                                              const double*,
                                                              const double*,
                                                              const double*,
                                                              const double*,
                                                              const double*,
                                                              double*,
                                                              double*,
                                                              double*,
                                                              std::size_t,
                                                              std::size_t);
template void launch_fused_rmsnorm_tanh_res_g0_vjp<float>(CudaContext&,
                                                          const float*,
                                                          const float*,
                                                          const float*,
                                                          const float*,
                                                          const float*,
                                                          const float*,
                                                          const float*,
                                                          float*,
                                                          float*,
                                                          float*,
                                                          float*,
                                                          std::size_t,
                                                          std::size_t);
template void launch_fused_rmsnorm_tanh_res_g0_vjp<double>(CudaContext&,
                                                           const double*,
                                                           const double*,
                                                           const double*,
                                                           const double*,
                                                           const double*,
                                                           const double*,
                                                           const double*,
                                                           double*,
                                                           double*,
                                                           double*,
                                                           double*,
                                                           std::size_t,
                                                           std::size_t);
template void launch_tanh_add_bias<float>(CudaContext&, std::size_t, std::size_t, const float*, float*);
template void launch_tanh_add_bias<double>(CudaContext&, std::size_t, std::size_t, const double*, double*);
template void launch_tanh_vjp_inplace<float>(CudaContext&, const float*, float*, std::size_t);
template void launch_tanh_vjp_inplace<double>(CudaContext&, const double*, double*, std::size_t);
template ConstDeviceMatrixView<float> pack_w_qk<float>(CudaContext&,
                                                       DeviceArena&,
                                                       const float*,
                                                       const float*,
                                                       std::size_t,
                                                       std::size_t);
template ConstDeviceMatrixView<double> pack_w_qk<double>(CudaContext&,
                                                         DeviceArena&,
                                                         const double*,
                                                         const double*,
                                                         std::size_t,
                                                         std::size_t);
template void launch_split_qk<float>(CudaContext&, const float*, std::size_t, std::size_t, float, float*, float*);
template void launch_split_qk<double>(CudaContext&, const double*, std::size_t, std::size_t, double, double*, double*);
template void launch_add_vec_inplace<float>(CudaContext&, std::size_t, const float*, float*);
template void launch_add_vec_inplace<double>(CudaContext&, std::size_t, const double*, double*);

}  // namespace detail_fir

// =============================================================================
// Constructors, Destructor, Parameter & Spin Management, Graph Invalidation
// =============================================================================

template <typename T>
GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext& ctx, const net::FirNodusFormerWavefunction& cpu_wf)
    // Bind the context's device BEFORE any member `DeviceBuffer` allocation (multi-GPU safety).
    : sys_((ctx.bind_device(), cpu_wf.system())),
      cfg_(cpu_wf.config()),
      lay_(cpu_wf.layout()),
      spins_(cpu_wf.spins()),
      num_params_(cpu_wf.num_params()),
      blocks_(cpu_wf.param_blocks()),
      d_params_(num_params_, false, ctx.stream()),
      d_atoms_(sys_.num_atoms() * 3, false, ctx.stream()),
      d_spins_(sys_.num_electrons(), false, ctx.stream()),
      d_z_scales_(lay_.feat_spec.z_scale.size(), false, ctx.stream()),
      d_overflow_flag_(1, true, ctx.stream()) {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();

  ee_nbr_cap_ =
      (ne <= 1) ? 0 : ((cfg_.max_ee_neighbors > 0) ? std::min<std::size_t>(ne - 1, cfg_.max_ee_neighbors) : (ne - 1));
  en_nbr_cap_ = (cfg_.en_cutoff > 0.0)
                    ? ((cfg_.max_en_neighbors > 0) ? std::min<std::size_t>(na, cfg_.max_en_neighbors) : na)
                    : na;
  ee_upair_cap_ = (ne <= 1) ? 0 : std::min<std::size_t>((ne * (ne - 1)) / 2, (ne * ee_nbr_cap_ + 1) / 2);
  jas_upair_cap_ =
      lay_.share_ee_jastrow_graph
          ? ee_upair_cap_
          : ((ne <= 1)
                 ? 0
                 : std::min<std::size_t>(
                       (ne * (ne - 1)) / 2,
                       (ne * std::min<std::size_t>(ne - 1, std::max<std::size_t>(ee_nbr_cap_, lay_.m_rep_jas / ne)) +
                        1) /
                           2));
  graph_can_overflow_ =
      (ne > 1 && ee_nbr_cap_ < ne - 1) || (cfg_.en_cutoff > 0.0 && na > 0 && en_nbr_cap_ < na) ||
      (!lay_.share_ee_jastrow_graph && lay_.nj.enabled && ne > 1 && jas_upair_cap_ < (ne * (ne - 1)) / 2);

  d_chunk_overflow_flags_.resize(64, true, ctx.stream());
  h_chunk_overflow_flags_.resize(64);
  for (std::size_t i = 0; i < h_chunk_overflow_flags_.size(); ++i)
    h_chunk_overflow_flags_[i] = 0;

  detail_fir::set_runtime_caps(this, detail_fir::FirRuntimeCaps{ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                                                graph_can_overflow_, false});

  if (num_params_ > 0) {
    detail::upload_fp64_array<T>(ctx, cpu_wf.params_data(), d_params_.data(), num_params_);
  }
  if (na > 0) {
    detail::upload_fp64_array<T>(ctx, cpu_wf.atoms_tensor().data(), d_atoms_.data(), na * 3);
  }
  if (ne > 0) {
    detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), ne);
  }
  if (!lay_.feat_spec.z_scale.empty()) {
    detail::upload_fp64_array<T>(ctx, lay_.feat_spec.z_scale.data(), d_z_scales_.data(), lay_.feat_spec.z_scale.size());
  }
  // Pre-configure single-kernel SMEM LU / LU+invT and panel-blocked LU opt-in SMEM outside any
  // CUDA Graph capture so the first captured `log_psi` / `val_grad` never silently falls back.
  if (ne > 32) {
    (void)fir_slater::can_use_fir_block_slogdet_only<T>(ctx, ne);
    (void)fir_slater::can_use_fir_block_slogdet_invT_inplace<T>(ctx, ne);
  }
  if (ne > 48) {
    (void)fir_slater::large_detail::can_use_panel_blocked_lu<T>(ctx, ne);
  }
  ctx.synchronize();
}

template <typename T>
GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext& ctx,
                                        SystemSpec sys,
                                        net::FirNodusFormerConfig cfg,
                                        std::uint64_t init_seed)
    : GpuFirNodusFormer(ctx, net::FirNodusFormerWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
GpuFirNodusFormer<T>::~GpuFirNodusFormer() {
  detail_fir::erase_runtime_caps(this);
  invalidate_graphs(true);
  tape_.release();
}

template <typename T>
void GpuFirNodusFormer<T>::invalidate_graphs(bool free_arenas) const noexcept {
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
    bk.stream = nullptr;
    bk.bc = 0;
    if (free_arenas) {
      bk.arena.reset();
      bk.staging_R = DeviceBuffer<T>{};
      bk.staging_sign = DeviceBuffer<T>{};
      bk.staging_log = DeviceBuffer<T>{};
    }
  }
  for (int i = 0; i < kNumDirectSlots; ++i) {
    if (val_grad_direct_slots_[i].exec != nullptr) {
      (void)cudaGraphExecDestroy(val_grad_direct_slots_[i].exec);
      val_grad_direct_slots_[i].exec = nullptr;
    }
    val_grad_direct_slots_[i].r_ptr = nullptr;
    val_grad_direct_slots_[i].s_ptr = nullptr;
    val_grad_direct_slots_[i].l_ptr = nullptr;
    val_grad_direct_slots_[i].g_ptr = nullptr;
  }
  val_grad_graph_stream_ = nullptr;
  val_grad_graph_bc_ = 0;
  if (free_arenas) {
    val_grad_graph_arena_.reset();
  }
}

template <typename T>
void GpuFirNodusFormer<T>::maybe_release_idle_caches(CudaContext& ctx, std::size_t min_free_bytes) const {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone)
    return;
  const std::size_t free0 = ctx.free_and_total_vram().first;
  if (free0 >= (2ULL << 30) && free0 + ctx.arena().reusable_bytes() >= min_free_bytes)
    return;

  bool synced = false;
  auto ensure_synced = [&]() {
    if (!synced) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
      synced = true;
    }
  };
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    auto& bk = log_psi_buckets_[b];
    if (bk.arena != nullptr || !bk.staging_R.empty()) {
      ensure_synced();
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
      bk.stream = nullptr;
      bk.bc = 0;
      bk.arena.reset();
      bk.staging_R = DeviceBuffer<T>{};
      bk.staging_sign = DeviceBuffer<T>{};
      bk.staging_log = DeviceBuffer<T>{};
    }
  }
  const std::size_t free1 = ctx.free_and_total_vram().first;
  if (free1 >= (2ULL << 30) && free1 + ctx.arena().reusable_bytes() >= min_free_bytes)
    return;
  if (val_grad_graph_arena_ != nullptr) {
    ensure_synced();
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (val_grad_direct_slots_[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(val_grad_direct_slots_[i].exec);
        val_grad_direct_slots_[i].exec = nullptr;
      }
      val_grad_direct_slots_[i].r_ptr = nullptr;
      val_grad_direct_slots_[i].s_ptr = nullptr;
      val_grad_direct_slots_[i].l_ptr = nullptr;
      val_grad_direct_slots_[i].g_ptr = nullptr;
    }
    val_grad_graph_stream_ = nullptr;
    val_grad_graph_bc_ = 0;
    val_grad_graph_arena_.reset();
  }
}

template <typename T>
void GpuFirNodusFormer<T>::upload_params(CudaContext& ctx, const double* h_params) {
  ctx.bind_device();
  tape_.batch = 0;
  if (num_params_ == 0)
    return;
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
  ctx.synchronize();
}

template <typename T>
void GpuFirNodusFormer<T>::download_params(CudaContext& ctx, double* h_params) const {
  ctx.bind_device();
  if (num_params_ == 0)
    return;
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, num_params_);
  ctx.synchronize();
}

template <typename T>
void GpuFirNodusFormer<T>::set_spins(CudaContext& ctx, std::vector<double> spins) {
  ctx.bind_device();
  tape_.batch = 0;
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("GpuFirNodusFormer::set_spins: size mismatch");
  }
  spins_ = std::move(spins);
  if (!spins_.empty()) {
    detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
    ctx.synchronize();
  }
  invalidate_graphs(true);
}

// =============================================================================
// 1. Primal Evaluation (`eval_log_psi_chunk_impl` Fixed-Cap, `_exact_csr`, Graph Cache)
// =============================================================================

template <typename T>
typename GpuFirNodusFormer<T>::TapeLevel GpuFirNodusFormer<T>::prepare_tape(CudaContext& ctx,
                                                                            std::size_t batch,
                                                                            const T* d_R) const {
  ctx.bind_device();
  auto& tape = tape_;
  const TapeLevel prev_level = tape.level;
  const bool prev_has_env1 = tape.has_env1;
  const bool prev_has_env_lr = tape.has_env_lr;
  const bool prev_has_csr = tape.has_csr;
  const std::size_t prev_csr_budget = tape.csr_budget_bytes;
  tape.batch = 0;
  tape.level = TapeLevel::kNone;
  tape.has_env1 = false;
  tape.has_env_lr = false;
  tape.has_csr = false;
  tape.csr_budget_bytes = 0;
  tape.csr_used_bytes = 0;
  tape.csr_chunks.clear();
  if (batch == 0 || cfg_.num_layers == 0)
    return TapeLevel::kNone;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone)
    return TapeLevel::kNone;
  if (tape.stream != nullptr && tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t ne = sys_.num_electrons();
  const auto vram_info = ctx.free_and_total_vram();
  const std::size_t free_vram = vram_info.first;
  const std::size_t total_vram = vram_info.second;
  const std::size_t reuse_floor = std::is_same_v<T, double> ? (4ULL << 30) : (2ULL << 30);

  // Steady-state fast reuse: keep the already-allocated tier across steps with ZERO `cudaMalloc`
  // and ZERO step-2 tier upgrades/oscillations as long as capacity fits and >= reuse_floor is free.
  if (prev_level != TapeLevel::kNone && ne > 0 && batch <= tape.allocated_batch &&
      tape.positions.capacity() >= batch * 3 * ne && tape.params.capacity() >= num_params_ &&
      free_vram >= reuse_floor) {
    tape.positions.resize(batch * 3 * ne);
    tape.params.resize(num_params_);
    tape.mismatch.resize(1);
    if (tape.positions.bytes() > 0) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(tape.positions.data(), d_R, tape.positions.bytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    if (tape.params.bytes() > 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.params.data(), d_params_.data(), tape.params.bytes(),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    tape.has_env1 = prev_has_env1;
    tape.has_env_lr = prev_has_env_lr;
    if (prev_has_csr && tape.csr_arena) {
      tape.csr_arena->reset();
      tape.has_csr = true;
      tape.csr_budget_bytes = prev_csr_budget;
      tape.csr_used_bytes = 0;
    }
    tape.stream = ctx.stream();
    tape.precision = ctx.matmul_precision();
    tape.state = this->active_state();
    tape.level = prev_level;
    tape.inv_is_transposed = true;
    return prev_level;
  }

  const std::size_t na = sys_.num_atoms();
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t L = cfg_.num_layers;
  const std::size_t n_dense = lay_.dense_steps.size();
  const std::size_t n_ch = lay_.active_spin_counts.size();

  const std::size_t base_bytes = (batch * 3 * ne + num_params_) * sizeof(T) + sizeof(int);

  // Hidden MLP activations are recomputed on-the-fly in VJP (~3 ms), cutting `bb_bytes` by ~36%!
  std::size_t bb_elems_per_w = ne * d_g;  // g0
  for (std::size_t t = 0; t < L; ++t) {
    const std::size_t n_mlp = lay_.mlp[t].size();
    bb_elems_per_w += ne * d_g;  // post
    if (cfg_.use_layer_norm && n_mlp > 0)
      bb_elems_per_w += ne * d_g;  // pre
  }
  bb_elems_per_w += (1 + n_dense) * ne * d_a;  // a_post
  if (cfg_.use_layer_norm)
    bb_elems_per_w += n_dense * ne * d_a;  // da_prenorm
  const std::size_t bb_bytes = batch * bb_elems_per_w * sizeof(T);

  const std::size_t sl_bytes = batch * (K_det * ne * (ne + rank) * sizeof(T) + 2 * K_det * sizeof(double));

  const std::size_t tape_reusable = tape.reusable_bytes();
  const std::size_t avail = free_vram + tape_reusable;
  const std::size_t ctx_reusable = ctx.arena().reusable_bytes();
  // Consistent cold-allocation headroom covering `ctx.arena()` (`jet`/`vjp`), KFAC factors,
  // and `GpuEkSpringOptimizer::step_from_subsample` fresh contiguous slabs (`cudaMalloc`).
  const std::size_t ctx_credit = std::min<std::size_t>(ctx_reusable, 4ULL << 30);
  const std::size_t work_target = std::is_same_v<T, double> ? (18ULL << 30) : (10ULL << 30);
  const std::size_t min_free = std::is_same_v<T, double> ? (14ULL << 30) : (6ULL << 30);
  const std::size_t raw_req =
      std::max<std::size_t>(min_free, (work_target > ctx_credit) ? (work_target - ctx_credit) : 0);
  const std::size_t max_req = (total_vram > 0) ? ((total_vram * 45u) / 100u) : raw_req;
  const std::size_t headroom = std::max<std::size_t>(avail / 3, std::min<std::size_t>(raw_req, max_req));
  const std::size_t tape_budget = (avail > headroom) ? (avail - headroom) : 0;

  TapeLevel chosen = TapeLevel::kNone;
  std::size_t non_csr_need = 0;
  if constexpr (detail_fir::kHasFirSlaterTapeHook) {
    if (base_bytes + bb_bytes + sl_bytes <= tape_budget) {
      chosen = TapeLevel::kFull;
      non_csr_need = base_bytes + bb_bytes + sl_bytes;
    } else if (base_bytes + sl_bytes <= tape_budget) {
      chosen = TapeLevel::kSlater;
      non_csr_need = base_bytes + sl_bytes;
    } else if (base_bytes + bb_bytes <= tape_budget) {
      chosen = TapeLevel::kBackbone;
      non_csr_need = base_bytes + bb_bytes;
    }
  } else {
    if (base_bytes + bb_bytes <= tape_budget) {
      chosen = TapeLevel::kBackbone;
      non_csr_need = base_bytes + bb_bytes;
    }
  }

  if (chosen == TapeLevel::kNone) {
    tape.release();
    return TapeLevel::kNone;
  }

  const bool want_bb = (chosen == TapeLevel::kBackbone || chosen == TapeLevel::kFull);
  const bool want_sl = (chosen == TapeLevel::kSlater || chosen == TapeLevel::kFull);

  // Greedily fit optional caches inside remaining `tape_budget`: CSR > env_lr > env1.
  const std::size_t est_csr_bytes =
      batch * ne *
          (std::min<std::size_t>(ne > 0 ? ne - 1 : 0, 64) * 32 + ((cfg_.en_cutoff > 0.0 && na > 0) ? (na * 8) : 0)) +
      (16ULL << 20);
  const bool want_csr = (non_csr_need + est_csr_bytes <= tape_budget);
  const std::size_t csr_reserve = want_csr ? est_csr_bytes : 0;

  const std::size_t env_lr_bytes = (want_sl && rank > 0 && lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic)
                                       ? (batch * ne * k_tot * rank * sizeof(T))
                                       : 0;
  const bool want_env_lr = (env_lr_bytes > 0) && (non_csr_need + csr_reserve + env_lr_bytes <= tape_budget);
  if (want_env_lr)
    non_csr_need += env_lr_bytes;

  const std::size_t env1_bytes =
      (want_sl && lay_.num_states == 1 && lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic)
          ? (batch * ne * K_det * ne * sizeof(T))
          : 0;
  const std::size_t env1_margin = (1ULL << 30);
  const bool want_env1 = (env1_bytes > 0) && (non_csr_need + csr_reserve + env1_bytes + env1_margin <= tape_budget);
  if (want_env1)
    non_csr_need += env1_bytes;

  const std::size_t csr_budget =
      (want_csr && tape_budget > non_csr_need) ? std::min<std::size_t>(est_csr_bytes, tape_budget - non_csr_need) : 0;

  if (!want_csr)
    tape.csr_arena.reset();
  if (!want_env1)
    tape.env1.clear();
  if (!want_env_lr)
    tape.env_lr.clear();

  if (tape.reusable_bytes() > 0 && non_csr_need > ctx.free_and_total_vram().first &&
      (prev_level != chosen || batch > tape.allocated_batch || tape.positions.capacity() < batch * 3 * ne)) {
    tape.release();
  }

  if (want_bb) {
    tape.g0.resize(batch * ne * d_g);
    tape.layers.resize(L);
    for (std::size_t t = 0; t < L; ++t) {
      auto& layer = tape.layers[t];
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (cfg_.use_layer_norm && n_mlp > 0) {
        layer.pre.resize(batch * ne * d_g);
      } else {
        layer.pre = DeviceBuffer<T>{};
      }
      layer.post.resize(batch * ne * d_g);
    }
    tape.a_post.resize(1 + n_dense);
    for (std::size_t idx = 0; idx < 1 + n_dense; ++idx) {
      tape.a_post[idx].resize(batch * ne * d_a);
    }
    if (cfg_.use_layer_norm && n_dense > 0) {
      tape.da_prenorm.resize(n_dense);
      for (std::size_t d = 0; d < n_dense; ++d) {
        tape.da_prenorm[d].resize(batch * ne * d_a);
      }
    } else {
      tape.da_prenorm.clear();
    }
  } else {
    tape.g0 = DeviceBuffer<T>{};
    tape.layers.clear();
    tape.a_post.clear();
    tape.da_prenorm.clear();
  }

  if (want_sl) {
    if (rank > 0) {
      tape.plr.resize(batch * K_det * ne * rank);
    } else {
      tape.plr = DeviceBuffer<T>{};
    }
    tape.ainv.resize(batch * K_det * ne * ne);
    tape.signs_k.resize(batch * K_det);
    tape.logdets_k.resize(batch * K_det);
  } else {
    tape.plr = DeviceBuffer<T>{};
    tape.ainv = DeviceBuffer<T>{};
    tape.signs_k = DeviceBuffer<double>{};
    tape.logdets_k = DeviceBuffer<double>{};
  }

  if (want_env1) {
    tape.env1.resize(n_ch);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      tape.env1[ch].resize(batch * ns * K_det * ne);
    }
    tape.has_env1 = true;
  }
  if (want_env_lr) {
    tape.env_lr.resize(n_ch);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      tape.env_lr[ch].resize(batch * ns * k_tot * rank);
    }
    tape.has_env_lr = true;
  }
  if (want_csr && csr_budget > 0) {
    if (!tape.csr_arena)
      tape.csr_arena = std::make_unique<DeviceArena>();
    tape.csr_arena->reset();
    tape.has_csr = true;
    tape.csr_budget_bytes = csr_budget;
    tape.csr_used_bytes = 0;
  }

  tape.positions.resize(batch * 3 * ne);
  tape.params.resize(num_params_);
  tape.mismatch.resize(1);
  if (tape.positions.bytes() > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(tape.positions.data(), d_R, tape.positions.bytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (tape.params.bytes() > 0) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.params.data(), d_params_.data(), tape.params.bytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  tape.stream = ctx.stream();
  tape.precision = ctx.matmul_precision();
  tape.state = this->active_state();
  tape.allocated_batch = batch;
  tape.level = chosen;
  tape.inv_is_transposed = true;
  return chosen;
}

template <typename T>
typename GpuFirNodusFormer<T>::TapeLevel GpuFirNodusFormer<T>::matches_tape(CudaContext& ctx,
                                                                            std::size_t batch,
                                                                            const T* d_R) const {
  ctx.bind_device();
  auto& tape = tape_;
  if (batch == 0 || tape.batch == 0 || batch > tape.batch || tape.level == TapeLevel::kNone) {
    return TapeLevel::kNone;
  }
  if (tape.state != this->active_state() || tape.precision != ctx.matmul_precision()) {
    return TapeLevel::kNone;
  }
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone)
    return TapeLevel::kNone;
  if (tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    tape.stream = ctx.stream();
  }
  return detail::tape_inputs_match(ctx, tape.positions, d_R, tape.params, d_params_.data(), tape.mismatch)
             ? tape.level
             : TapeLevel::kNone;
}

#define FIR_INSTANTIATE_BASE(T)                                                                                   \
  template GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext&, const net::FirNodusFormerWavefunction&);         \
  template GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext&, SystemSpec, net::FirNodusFormerConfig,           \
                                                   std::uint64_t);                                                \
  template GpuFirNodusFormer<T>::~GpuFirNodusFormer();                                                            \
  template void GpuFirNodusFormer<T>::invalidate_graphs(bool) const noexcept;                                     \
  template void GpuFirNodusFormer<T>::maybe_release_idle_caches(CudaContext&, std::size_t) const;                 \
  template void GpuFirNodusFormer<T>::upload_params(CudaContext&, const double*);                                 \
  template void GpuFirNodusFormer<T>::download_params(CudaContext&, double*) const;                               \
  template void GpuFirNodusFormer<T>::set_spins(CudaContext&, std::vector<double>);                               \
  template typename GpuFirNodusFormer<T>::TapeLevel GpuFirNodusFormer<T>::prepare_tape(CudaContext&, std::size_t, \
                                                                                       const T*) const;           \
  template typename GpuFirNodusFormer<T>::TapeLevel GpuFirNodusFormer<T>::matches_tape(CudaContext&, std::size_t, \
                                                                                       const T*) const;
FIR_INSTANTIATE_BASE(float)
FIR_INSTANTIATE_BASE(double)
#undef FIR_INSTANTIATE_BASE

}  // namespace ferminet::cuda
