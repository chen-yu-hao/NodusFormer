#include "ferminet/cuda/net.hpp"

#include "net_fir_nodusformer_attn.cuh"
#include "net_fir_nodusformer_jastrow.cuh"
#include "net_fir_nodusformer_nbr.cuh"
#include "net_fir_nodusformer_slater.cuh"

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

namespace {

// Per-instance adaptive runtime fixed-cap state for CUDA-Graph-captured `log_psi` and `val_grad`
// (stored out-of-line so `include/ferminet/cuda/net.hpp` ABI stays untouched).
struct FirRuntimeCaps {
  std::size_t ee_nbr = 0;
  std::size_t ee_upair = 0;
  std::size_t en_nbr = 0;
  std::size_t jas_upair = 0;
  bool can_overflow = false;
  bool tuned = false;
};

std::mutex& runtime_caps_mutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<const void*, FirRuntimeCaps>& runtime_caps_map() {
  static std::unordered_map<const void*, FirRuntimeCaps> map;
  return map;
}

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
  if (it != runtime_caps_map().end()) return it->second;
  return FirRuntimeCaps{def_ee_nbr, def_ee_upair, def_en_nbr, def_jas_upair, def_can_overflow, false};
}

// Run `fn` under an EXTERNAL (caller-owned) CUDA Graph capture, where the D2H overflow flag cannot be
// checked and the exact-CSR fallback cannot run: auto-tuned (shrunk) runtime caps are temporarily
// widened back to the configured caps for this call; configured caps that can themselves truncate
// neighbor lists are rejected instead of silently dropping edges.
template <typename Fn>
void run_with_capture_safe_caps(const void* key,
                                std::size_t cfg_ee_nbr,
                                std::size_t cfg_ee_upair,
                                std::size_t cfg_en_nbr,
                                std::size_t cfg_jas_upair,
                                bool cfg_can_overflow,
                                Fn&& fn) {
  const auto rc =
      get_runtime_caps(key, cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, cfg_can_overflow);
  if (!rc.can_overflow) {
    fn();
    return;
  }
  if (cfg_can_overflow) {
    throw std::runtime_error(
        "GpuFirNodusFormer: eval under an external CUDA Graph capture with truncating fixed neighbor "
        "caps (max_ee_neighbors < ne - 1 / max_en_neighbors < na) cannot detect overflow; raise the "
        "caps or call outside stream capture");
  }
  set_runtime_caps(key, FirRuntimeCaps{cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, false,
                                       rc.tuned});
  try {
    fn();
  } catch (...) {
    set_runtime_caps(key, rc);
    throw;
  }
  set_runtime_caps(key, rc);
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
  auto cur =
      get_runtime_caps(key, cfg_ee_nbr, cfg_ee_upair, cfg_en_nbr, cfg_jas_upair, cfg_can_overflow);
  if (cur.tuned || B == 0) return cur;
  const bool has_en = (en_cutoff > 0.0 && na > 0);
  if ((ne <= 32 && (!has_en || na <= 32)) ||
      (cfg_ee_nbr <= 16 && cfg_en_nbr <= 16 && cfg_ee_upair <= 64 && cfg_jas_upair <= 64)) {
    cur.tuned = true;
    set_runtime_caps(key, cur);
    return cur;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_st));
  if (cap_st != cudaStreamCaptureStatusNone) return cur;

  const std::size_t B_probe = std::min<std::size_t>(B, 64);
  const auto pm = fir_nbr::probe_max_graph_caps<T>(ctx, ctx.arena(), B_probe, ne, na, ee_cutoff,
                                                   en_cutoff, jas_cutoff, need_sep_jas, d_R,
                                                   d_atoms);
  cur.ee_nbr = (ne <= 1) ? 0
                         : (ne <= 32 ? cfg_ee_nbr
                                     : std::min<std::size_t>(
                                           cfg_ee_nbr,
                                           std::max<std::size_t>(16, (3 * pm.max_ee_deg) / 2 + 8)));
  cur.ee_upair =
      (ne <= 1) ? 0
                : (ne <= 32 ? cfg_ee_upair
                            : std::min<std::size_t>(
                                  cfg_ee_upair,
                                  std::max<std::size_t>(64, (3 * pm.max_ee_upairs) / 2 + ne)));
  cur.en_nbr = has_en ? (na <= 32 ? cfg_en_nbr
                                  : std::min<std::size_t>(
                                        cfg_en_nbr,
                                        std::max<std::size_t>(16, (3 * pm.max_en_deg) / 2 + 4)))
                      : cfg_en_nbr;
  cur.jas_upair =
      need_sep_jas
          ? ((ne <= 1) ? 0
                       : (ne <= 32
                              ? cfg_jas_upair
                              : std::min<std::size_t>(
                                    cfg_jas_upair,
                                    std::max<std::size_t>(64, (3 * pm.max_jas_upairs) / 2 + ne))))
          : cur.ee_upair;
  const std::size_t max_all_upairs = (ne > 1) ? (ne * (ne - 1)) / 2 : 0;
  cur.can_overflow = cfg_can_overflow ||
                     (ne > 1 && (cur.ee_nbr < ne - 1 || cur.ee_upair < max_all_upairs)) ||
                     (has_en && cur.en_nbr < na) ||
                     (need_sep_jas && ne > 1 && cur.jas_upair < max_all_upairs);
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
  if (it == runtime_caps_map().end()) return false;
  auto& c = it->second;
  if (c.ee_nbr >= cfg_ee_nbr && c.ee_upair >= cfg_ee_upair && c.en_nbr >= cfg_en_nbr &&
      c.jas_upair >= cfg_jas_upair) {
    return false;
  }
  c.ee_nbr = std::min<std::size_t>(cfg_ee_nbr, std::max<std::size_t>(c.ee_nbr * 2, 16));
  c.ee_upair = std::min<std::size_t>(cfg_ee_upair, std::max<std::size_t>(c.ee_upair * 2, 64));
  c.en_nbr = std::min<std::size_t>(cfg_en_nbr, std::max<std::size_t>(c.en_nbr * 2, 16));
  c.jas_upair =
      need_sep_jas ? std::min<std::size_t>(cfg_jas_upair, std::max<std::size_t>(c.jas_upair * 2, 64))
                   : c.ee_upair;
  const std::size_t max_all_upairs = (ne > 1) ? (ne * (ne - 1)) / 2 : 0;
  c.can_overflow = cfg_can_overflow ||
                   (ne > 1 && (c.ee_nbr < ne - 1 || c.ee_upair < max_all_upairs)) ||
                   (has_en && c.en_nbr < na) ||
                   (need_sep_jas && ne > 1 && c.jas_upair < max_all_upairs);
  return true;
}

// =============================================================================
// 1e Backbone & Dense-MLP Helper Kernels (Native-T Primal, 5-Plane Jet, Fused VJP)
// =============================================================================

template <typename T>
__device__ __forceinline__ T ldg_t(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <typename T, int kC>
__global__ __launch_bounds__(128) void rmsnorm_primal_spec_warp_kernel(const T* X,
                                                                       const T* __restrict__ gamma,
                                                                       T* Y,
                                                                       std::size_t rows) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (row >= rows) return;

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
  const T inv_rms = fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) * kInvC +
                                      static_cast<T>(fir_math::kRmsNormEps));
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
  if (row >= rows || C == 0) return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  T ss = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T v = xr[c];
    ss = fir_math::fma_t(v, v, ss);
  }
  const T inv_rms = fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) / static_cast<T>(C) +
                                      static_cast<T>(fir_math::kRmsNormEps));
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T gc = (gamma != nullptr) ? ldg_t(gamma + c) : T(1);
    yr[c] = gc * xr[c] * inv_rms;
  }
}

template <typename T>
inline void launch_rmsnorm_primal(CudaContext& ctx,
                                  const T* X,
                                  const T* gamma,
                                  T* Y,
                                  std::size_t rows,
                                  std::size_t C) {
  if (rows == 0 || C == 0) return;
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256) {
    rmsnorm_primal_spec_warp_kernel<T, 256><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows);
  } else if (C == 64) {
    rmsnorm_primal_spec_warp_kernel<T, 64><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows);
  } else if (C == 128) {
    rmsnorm_primal_spec_warp_kernel<T, 128><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows);
  } else {
    rmsnorm_primal_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(X, gamma, Y, rows, C);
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
  if (row >= rows) return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);
  T pre_reg[kItems];
  T ss = T(0);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T b = (bias != nullptr) ? ldg_t(bias + c) : T(0);
    const T t = fir_math::tanh_t(lin_in[base + c] + b);
    if (tanh_out != nullptr) tanh_out[base + c] = t;
    T pre = skip_in[base + c] + t;
    if (g0_in != nullptr && g0_scale != nullptr) {
      pre = fir_math::fma_t(ldg_t(g0_scale + c), g0_in[base + c], pre);
    }
    if (pre_out != nullptr) pre_out[base + c] = pre;
    pre_reg[k] = pre;
    if (norm_scale == nullptr) {
      out[base + c] = pre;
    } else {
      ss = fir_math::fma_t(pre, pre, ss);
    }
  }
  if (norm_scale == nullptr) return;

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  const T inv_rms = fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) * kInvC +
                                      static_cast<T>(fir_math::kRmsNormEps));
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    out[base + c] = ldg_t(norm_scale + c) * pre_reg[k] * inv_rms;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_primal_warp_kernel(
    const T* skip_in,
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
  if (row >= rows || C == 0) return;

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
    if (th_dst != nullptr) th_dst[c] = t;
    T pre = sk[c] + t;
    if (g0 != nullptr && g0_scale != nullptr) {
      pre = fir_math::fma_t(ldg_t(g0_scale + c), g0[c], pre);
    }
    if (pr_dst != nullptr) pr_dst[c] = pre;
    if (norm_scale == nullptr) {
      y_dst[c] = pre;
    } else {
      ss = fir_math::fma_t(pre, pre, ss);
      if (pr_dst == nullptr) y_dst[c] = pre;
    }
  }
  if (norm_scale == nullptr) return;

  const T inv_rms = fir_math::rsqrt_t(fir_math::warp_sum<T>(ss) / static_cast<T>(C) +
                                      static_cast<T>(fir_math::kRmsNormEps));
  const T* pre_src = (pr_dst != nullptr) ? pr_dst : y_dst;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    y_dst[c] = ldg_t(norm_scale + c) * pre_src[c] * inv_rms;
  }
}

template <typename T>
inline bool is_aligned16(const T* ptr) noexcept {
  return (ptr == nullptr) || ((reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u);
}

template <typename T, int kLanes>
__device__ __forceinline__ T subwarp_sum_t(T v) {
#pragma unroll
  for (int offset = kLanes >> 1; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset, kLanes);
  }
  return v;
}

template <typename T, int kC, int kLanes>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_primal_vec128_kernel(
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
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
  constexpr int kShift = (kLanes == 16) ? 4 : 5;
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> kShift;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & (kLanes - 1));
  if (row >= rows) return;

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
      const float4 g0v = (g0_in != nullptr && g0_scale != nullptr)
                             ? *reinterpret_cast<const float4*>(g0_in + base + c0)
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
        if (norm_scale != nullptr) ss = fmaf(pre, pre, ss);
      }
      if (tanh_out != nullptr) {
        *reinterpret_cast<float4*>(tanh_out + base + c0) =
            make_float4(th_a[0], th_a[1], th_a[2], th_a[3]);
      }
      const float4 pv = make_float4(pre_reg[k][0], pre_reg[k][1], pre_reg[k][2], pre_reg[k][3]);
      if (pre_out != nullptr) *reinterpret_cast<float4*>(pre_out + base + c0) = pv;
      if (norm_scale == nullptr) *reinterpret_cast<float4*>(out + base + c0) = pv;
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
        if (norm_scale != nullptr) ss = fma(pre, pre, ss);
      }
      if (tanh_out != nullptr) {
        *reinterpret_cast<double2*>(tanh_out + base + c0) = make_double2(th_a[0], th_a[1]);
      }
      const double2 pv = make_double2(pre_reg[k][0], pre_reg[k][1]);
      if (pre_out != nullptr) *reinterpret_cast<double2*>(pre_out + base + c0) = pv;
      if (norm_scale == nullptr) *reinterpret_cast<double2*>(out + base + c0) = pv;
    }
  }
  if (norm_scale == nullptr) return;

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  const T inv_rms = fir_math::rsqrt_t(subwarp_sum_t<T, kLanes>(ss) * kInvC +
                                      static_cast<T>(fir_math::kRmsNormEps));
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c0 = (static_cast<unsigned int>(k * kLanes) + lane) * kVec;
    if constexpr (std::is_same_v<T, float>) {
      *reinterpret_cast<float4*>(out + base + c0) = make_float4(
          ldg_t(norm_scale + c0 + 0) * pre_reg[k][0] * inv_rms,
          ldg_t(norm_scale + c0 + 1) * pre_reg[k][1] * inv_rms,
          ldg_t(norm_scale + c0 + 2) * pre_reg[k][2] * inv_rms,
          ldg_t(norm_scale + c0 + 3) * pre_reg[k][3] * inv_rms);
    } else {
      *reinterpret_cast<double2*>(out + base + c0) = make_double2(
          ldg_t(norm_scale + c0 + 0) * pre_reg[k][0] * inv_rms,
          ldg_t(norm_scale + c0 + 1) * pre_reg[k][1] * inv_rms);
    }
  }
}

template <typename T>
inline void launch_fused_tanh_res_g0_rmsnorm_primal(CudaContext& ctx,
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
  if (rows == 0 || C == 0) return;
  const bool vec_ok = is_aligned16(skip_in) && is_aligned16(lin_in) && is_aligned16(g0_in) &&
                      is_aligned16(tanh_out) && is_aligned16(pre_out) && is_aligned16(out);
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256 && vec_ok) {
    fused_tanh_res_g0_rmsnorm_primal_vec128_kernel<T, 256, 32><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
  } else if (C == 64 && vec_ok) {
    if constexpr (std::is_same_v<T, float>) {
      const unsigned int hblks = static_cast<unsigned int>((rows * 16 + 127) / 128);
      fused_tanh_res_g0_rmsnorm_primal_vec128_kernel<T, 64, 16><<<hblks, 128, 0, ctx.stream()>>>(
          skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
    } else {
      fused_tanh_res_g0_rmsnorm_primal_vec128_kernel<T, 64, 32><<<blks, 128, 0, ctx.stream()>>>(
          skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
    }
  } else if (C == 256) {
    fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel<T, 256><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
  } else if (C == 64) {
    fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel<T, 64><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
  } else if (C == 128) {
    fused_tanh_res_g0_rmsnorm_primal_spec_warp_kernel<T, 128><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows);
  } else {
    fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(
        skip_in, lin_in, bias, g0_in, g0_scale, norm_scale, tanh_out, pre_out, out, rows, C);
  }
}

// Fused native-T RMSNorm VJP + Tanh/Residual/g0 VJP (supports optional `inv_rms_out` and on-the-fly
// `th = prenorm - skip_in - g0_scale * g0` reconstruction when `tanh_saved == nullptr`).
// NOTE: `dy_in` and `dx_skip_out` may alias ONLY when `inv_rms_out == nullptr`.
template <typename T, int kC>
__global__ __launch_bounds__(128) void fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel(
    const T* __restrict__ prenorm,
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
  if (row >= rows) return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);

  if (norm_scale == nullptr) {
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
      const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
      const T dx = dy_in[base + c];
      if (dx_skip_out != nullptr && dx_skip_out != dy_in) dx_skip_out[base + c] = dx;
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
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * kInvC +
                                static_cast<T>(fir_math::kRmsNormEps));
  if (lane == 0 && inv_rms_out != nullptr) inv_rms_out[row] = s;
  const T s2_coeff = (s * s) * (fir_math::warp_sum<T>(raw_dot) * kInvC);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T dx = s * fir_math::fma_t(-xr[k], s2_coeff, dysc[k]);
    if (dx_skip_out != nullptr) dx_skip_out[base + c] = dx;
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
__global__ __launch_bounds__(128) void fused_rmsnorm_tanh_res_g0_vjp_warp_kernel(
    const T* __restrict__ prenorm,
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
  if (row >= rows || C == 0) return;

  const std::size_t base = row * C;
  if (norm_scale == nullptr) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T dx = dy_in[base + c];
      if (dx_skip_out != nullptr && dx_skip_out != dy_in) dx_skip_out[base + c] = dx;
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
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * inv_c +
                                static_cast<T>(fir_math::kRmsNormEps));
  if (lane == 0 && inv_rms_out != nullptr) inv_rms_out[row] = s;
  const T s2_coeff = (s * s) * (fir_math::warp_sum<T>(raw_dot) * inv_c);

  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T xv = prenorm[base + c];
    const T dx = s * fir_math::fma_t(-xv, s2_coeff, dy_in[base + c] * ldg_t(norm_scale + c));
    if (dx_skip_out != nullptr) dx_skip_out[base + c] = dx;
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
__global__ __launch_bounds__(128) void fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel(
    const T* __restrict__ prenorm,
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
  if (row >= rows) return;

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
            th_a[0] = tv.x; th_a[1] = tv.y; th_a[2] = tv.z; th_a[3] = tv.w;
          } else {
            const float4 pv = *reinterpret_cast<const float4*>(prenorm + base + c0);
            const float4 sv = *reinterpret_cast<const float4*>(skip_in + base + c0);
            th_a[0] = pv.x - sv.x; th_a[1] = pv.y - sv.y;
            th_a[2] = pv.z - sv.z; th_a[3] = pv.w - sv.w;
            if (g0_scale != nullptr && g0_in != nullptr) {
              const float4 gv = *reinterpret_cast<const float4*>(g0_in + base + c0);
              th_a[0] = fmaf(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
              th_a[1] = fmaf(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
              th_a[2] = fmaf(-ldg_t(g0_scale + c0 + 2), gv.z, th_a[2]);
              th_a[3] = fmaf(-ldg_t(g0_scale + c0 + 3), gv.w, th_a[3]);
            }
          }
          *reinterpret_cast<float4*>(dz_out + base + c0) = make_float4(
              dx_a[0] * (1.0f - th_a[0] * th_a[0]), dx_a[1] * (1.0f - th_a[1] * th_a[1]),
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
            th_a[0] = tv.x; th_a[1] = tv.y;
          } else {
            const double2 pv = *reinterpret_cast<const double2*>(prenorm + base + c0);
            const double2 sv = *reinterpret_cast<const double2*>(skip_in + base + c0);
            th_a[0] = pv.x - sv.x; th_a[1] = pv.y - sv.y;
            if (g0_scale != nullptr && g0_in != nullptr) {
              const double2 gv = *reinterpret_cast<const double2*>(g0_in + base + c0);
              th_a[0] = fma(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
              th_a[1] = fma(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
            }
          }
          *reinterpret_cast<double2*>(dz_out + base + c0) = make_double2(
              dx_a[0] * (1.0 - th_a[0] * th_a[0]), dx_a[1] * (1.0 - th_a[1] * th_a[1]));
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
      xr[k][0] = pv.x; xr[k][1] = pv.y; xr[k][2] = pv.z; xr[k][3] = pv.w;
      dysc[k][0] = dyv.x * ldg_t(norm_scale + c0 + 0);
      dysc[k][1] = dyv.y * ldg_t(norm_scale + c0 + 1);
      dysc[k][2] = dyv.z * ldg_t(norm_scale + c0 + 2);
      dysc[k][3] = dyv.w * ldg_t(norm_scale + c0 + 3);
    } else {
      const double2 pv = *reinterpret_cast<const double2*>(prenorm + base + c0);
      const double2 dyv = *reinterpret_cast<const double2*>(dy_in + base + c0);
      xr[k][0] = pv.x; xr[k][1] = pv.y;
      dysc[k][0] = dyv.x * ldg_t(norm_scale + c0 + 0);
      dysc[k][1] = dyv.y * ldg_t(norm_scale + c0 + 1);
    }
#pragma unroll
    for (int v = 0; v < kVec; ++v) {
      ms = fir_math::fma_t(xr[k][v], xr[k][v], ms);
      raw_dot = fir_math::fma_t(dysc[k][v], xr[k][v], raw_dot);
    }
  }

  const T s = fir_math::rsqrt_t(subwarp_sum_t<T, kLanes>(ms) * kInvC +
                                static_cast<T>(fir_math::kRmsNormEps));
  if (lane == 0 && inv_rms_out != nullptr) inv_rms_out[row] = s;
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
        *reinterpret_cast<float4*>(dx_skip_out + base + c0) =
            make_float4(dx_a[0], dx_a[1], dx_a[2], dx_a[3]);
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
          th_a[0] = tv.x; th_a[1] = tv.y; th_a[2] = tv.z; th_a[3] = tv.w;
        } else {
          const float4 sv = *reinterpret_cast<const float4*>(skip_in + base + c0);
          th_a[0] = xr[k][0] - sv.x; th_a[1] = xr[k][1] - sv.y;
          th_a[2] = xr[k][2] - sv.z; th_a[3] = xr[k][3] - sv.w;
          if (g0_scale != nullptr && g0_in != nullptr) {
            const float4 gv = *reinterpret_cast<const float4*>(g0_in + base + c0);
            th_a[0] = fmaf(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
            th_a[1] = fmaf(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
            th_a[2] = fmaf(-ldg_t(g0_scale + c0 + 2), gv.z, th_a[2]);
            th_a[3] = fmaf(-ldg_t(g0_scale + c0 + 3), gv.w, th_a[3]);
          }
        }
        *reinterpret_cast<float4*>(dz_out + base + c0) = make_float4(
            dx_a[0] * (1.0f - th_a[0] * th_a[0]), dx_a[1] * (1.0f - th_a[1] * th_a[1]),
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
          th_a[0] = tv.x; th_a[1] = tv.y;
        } else {
          const double2 sv = *reinterpret_cast<const double2*>(skip_in + base + c0);
          th_a[0] = xr[k][0] - sv.x; th_a[1] = xr[k][1] - sv.y;
          if (g0_scale != nullptr && g0_in != nullptr) {
            const double2 gv = *reinterpret_cast<const double2*>(g0_in + base + c0);
            th_a[0] = fma(-ldg_t(g0_scale + c0 + 0), gv.x, th_a[0]);
            th_a[1] = fma(-ldg_t(g0_scale + c0 + 1), gv.y, th_a[1]);
          }
        }
        *reinterpret_cast<double2*>(dz_out + base + c0) = make_double2(
            dx_a[0] * (1.0 - th_a[0] * th_a[0]), dx_a[1] * (1.0 - th_a[1] * th_a[1]));
      }
    }
  }
}

template <typename T>
inline void launch_fused_rmsnorm_tanh_res_g0_vjp(CudaContext& ctx,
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
  if (rows == 0 || C == 0) return;
  const bool vec_ok = is_aligned16(prenorm) && is_aligned16(dy_in) && is_aligned16(tanh_saved) &&
                      is_aligned16(skip_in) && is_aligned16(g0_in) && is_aligned16(dz_out) &&
                      is_aligned16(dx_skip_out) && is_aligned16(dg0_acc);
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256 && vec_ok) {
    fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel<T, 256, 32><<<blks, 128, 0, ctx.stream()>>>(
        prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
        dx_skip_out, dg0_acc, rows);
  } else if (C == 64 && vec_ok) {
    if constexpr (std::is_same_v<T, float>) {
      const unsigned int hblks = static_cast<unsigned int>((rows * 16 + 127) / 128);
      fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel<T, 64, 16><<<hblks, 128, 0, ctx.stream()>>>(
          prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
          dx_skip_out, dg0_acc, rows);
    } else {
      fused_rmsnorm_tanh_res_g0_vjp_vec128_kernel<T, 64, 32><<<blks, 128, 0, ctx.stream()>>>(
          prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
          dx_skip_out, dg0_acc, rows);
    }
  } else if (C == 256) {
    fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel<T, 256><<<blks, 128, 0, ctx.stream()>>>(
        prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
        dx_skip_out, dg0_acc, rows);
  } else if (C == 64) {
    fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel<T, 64><<<blks, 128, 0, ctx.stream()>>>(
        prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
        dx_skip_out, dg0_acc, rows);
  } else if (C == 128) {
    fused_rmsnorm_tanh_res_g0_vjp_spec_warp_kernel<T, 128><<<blks, 128, 0, ctx.stream()>>>(
        prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
        dx_skip_out, dg0_acc, rows);
  } else {
    fused_rmsnorm_tanh_res_g0_vjp_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(
        prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in, g0_scale, inv_rms_out, dz_out,
        dx_skip_out, dg0_acc, rows, C);
  }
}

template <typename T>
__global__ __launch_bounds__(256) void rmsnorm_vjp_dgamma_per_walker_2d_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t C,
    const T* __restrict__ X,
    const T* __restrict__ dY,
    const T* __restrict__ inv_rms,
    T* __restrict__ dgamma_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t c =
      static_cast<std::size_t>(blockIdx.y) * 32 + static_cast<std::size_t>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tx = static_cast<int>(threadIdx.x);
  if (b >= B_c) return;

  T acc = T(0);
  if (c < C) {
    const std::size_t base = b * ne;
    for (std::size_t i = static_cast<std::size_t>(ty); i < ne; i += 8) {
      const std::size_t bi = base + i;
      acc = fir_math::fma_t(dY[bi * C + c], inv_rms[bi] * X[bi * C + c], acc);
    }
  }
  __shared__ T s_acc[8][33];
  s_acc[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    dgamma_b_out[b * C + c] = (s_acc[0][tx] + s_acc[1][tx]) + (s_acc[2][tx] + s_acc[3][tx]) +
                              (s_acc[4][tx] + s_acc[5][tx]) + (s_acc[6][tx] + s_acc[7][tx]);
  }
}

template <typename T>
inline void launch_fused_rmsnorm_tanh_res_g0_vjp_commit(
    CudaContext& ctx,
    DeviceArena& arena,
    std::size_t B_c,
    std::size_t B_total,
    std::size_t ne,
    std::size_t C,
    const T* prenorm,
    const T* P,
    const net::FirNodusFormerWavefunction::ScaleRef* sref,
    const T* dy_in,
    const T* tanh_saved,
    const T* skip_in,
    const T* g0_in,
    const T* g0_scale,
    T* dz_out,
    T* dx_skip_out,
    T* dg0_acc,
    T* eff_grad_acc,
    DeviceMatrixView<T> spring_buf,
    DeviceKfacStats<T>* kfac_stats,
    const T* linear_walker_weights) {
  const std::size_t rows = B_c * ne;
  if (rows == 0 || C == 0) return;
  DeviceArenaScope scope(arena);
  const bool use_layer_norm = (sref != nullptr);
  T* inv_rms = use_layer_norm ? arena.alloc<T>(rows) : nullptr;
  const T* norm_scale = use_layer_norm ? (P + sref->off) : nullptr;
  launch_fused_rmsnorm_tanh_res_g0_vjp<T>(ctx, prenorm, norm_scale, dy_in, tanh_saved, skip_in,
                                          g0_in, g0_scale, inv_rms, dz_out, dx_skip_out, dg0_acc,
                                          rows, C);
  if (!use_layer_norm) return;
  T* dgamma_b = arena.alloc<T>(B_c * C);
  const dim3 dgrid(static_cast<unsigned int>(B_c), static_cast<unsigned int>((C + 31) / 32));
  const dim3 dblk(32, 8);
  rmsnorm_vjp_dgamma_per_walker_2d_kernel<T><<<dgrid, dblk, 0, ctx.stream()>>>(
      B_c, ne, C, prenorm, dy_in, inv_rms, dgamma_b);
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dgamma_b, sref->off, C,
                                           linear_walker_weights, eff_grad_acc, spring_buf,
                                           kfac_stats, sref->blk_idx);
}

template <typename T>
__global__ __launch_bounds__(256) void g0_scale_per_walker_grad_2d_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t C,
    const T* __restrict__ dg_pre,
    const T* __restrict__ g0,
    T* __restrict__ dg0_scale_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t c =
      static_cast<std::size_t>(blockIdx.y) * 32 + static_cast<std::size_t>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tx = static_cast<int>(threadIdx.x);
  if (b >= B_c) return;

  T acc = T(0);
  if (c < C) {
    const std::size_t base = b * ne;
    for (std::size_t i = static_cast<std::size_t>(ty); i < ne; i += 8) {
      const std::size_t bi = base + i;
      acc = fir_math::fma_t(dg_pre[bi * C + c], g0[bi * C + c], acc);
    }
  }
  __shared__ T s_acc[8][33];
  s_acc[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    dg0_scale_b_out[b * C + c] = (s_acc[0][tx] + s_acc[1][tx]) + (s_acc[2][tx] + s_acc[3][tx]) +
                                 (s_acc[4][tx] + s_acc[5][tx]) + (s_acc[6][tx] + s_acc[7][tx]);
  }
}

template <typename T>
inline void launch_g0_scale_per_walker_grad(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            const T* dg_pre,
                                            const T* g0,
                                            T* dg0_scale_b_out) {
  if (B_c == 0 || C == 0) return;
  const dim3 grid(static_cast<unsigned int>(B_c), static_cast<unsigned int>((C + 31) / 32));
  const dim3 blk(32, 8);
  g0_scale_per_walker_grad_2d_kernel<T>
      <<<grid, blk, 0, ctx.stream()>>>(B_c, ne, C, dg_pre, g0, dg0_scale_b_out);
}

// 128-bit vectorized `tanh(mat + bias)` (eliminates scalar modulo in `tanh_add_bias_kernel`).
template <typename T, int kC>
__global__ __launch_bounds__(128) void tanh_add_bias_vec128_row_kernel(std::size_t rows,
                                                                       const T* __restrict__ bias,
                                                                       T* __restrict__ mat) {
  constexpr int kVec = std::is_same_v<T, float> ? 4 : 2;
  constexpr int kThreads = kC / kVec;
  const std::size_t row = static_cast<std::size_t>(blockIdx.x);
  if (row >= rows || threadIdx.x >= kThreads) return;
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
inline void launch_tanh_add_bias(CudaContext& ctx,
                                 std::size_t rows,
                                 std::size_t C,
                                 const T* bias,
                                 T* mat) {
  if (rows == 0 || C == 0) return;
  if (C == 256 && is_aligned16(mat)) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 64u : 128u;
    tanh_add_bias_vec128_row_kernel<T, 256><<<static_cast<unsigned int>(rows), kThr, 0, ctx.stream()>>>(
        rows, bias, mat);
  } else if (C == 128 && is_aligned16(mat)) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 32u : 64u;
    tanh_add_bias_vec128_row_kernel<T, 128><<<static_cast<unsigned int>(rows), kThr, 0, ctx.stream()>>>(
        rows, bias, mat);
  } else if (C == 64 && is_aligned16(mat)) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 16u : 32u;
    tanh_add_bias_vec128_row_kernel<T, 64><<<static_cast<unsigned int>(rows), kThr, 0, ctx.stream()>>>(
        rows, bias, mat);
  } else {
    fir_jas::tanh_add_bias_kernel<T>
        <<<static_cast<unsigned int>((rows * C + 255) / 256), 256, 0, ctx.stream()>>>(rows, C, bias,
                                                                                      mat);
  }
}

// 128-bit vectorized `dx *= (1 - y*y)` in-place.
template <typename T>
__global__ __launch_bounds__(256) void tanh_vjp_inplace_vec128_kernel(std::size_t n_vec,
                                                                      const T* __restrict__ y,
                                                                      T* __restrict__ dx) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_vec) return;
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
inline void launch_tanh_vjp_inplace(CudaContext& ctx, const T* y, T* dx, std::size_t n) {
  if (n == 0) return;
  constexpr std::size_t kVec = std::is_same_v<T, float> ? 4 : 2;
  if ((n % kVec) == 0 && is_aligned16(y) && is_aligned16(dx)) {
    const std::size_t n_vec = n / kVec;
    tanh_vjp_inplace_vec128_kernel<T>
        <<<static_cast<unsigned int>((n_vec + 255) / 256), 256, 0, ctx.stream()>>>(n_vec, y, dx);
  } else {
    cuda_tanh_vjp_from_output<T>(ctx, y, dx, dx, n, false);
  }
}

// 128-bit vectorized, zero-division 5-plane tanh+bias jet kernel.
template <typename T, int kC>
__global__ __launch_bounds__(128) void tanh_bias_5p_jet_inplace_vec128_kernel(
    std::size_t ne,
    const T* __restrict__ bias,
    DeviceJetView<T> jet_5p) {
  constexpr int kVec = std::is_same_v<T, float> ? 4 : 2;
  constexpr int kThreads = kC / kVec;
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= ne || threadIdx.x >= kThreads) return;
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
  if (idx >= B_c * ne * C) return;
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
  if (B_c == 0 || ne == 0 || C == 0) return;
  const bool vec_ok = (B_c <= 65535) && is_aligned16(jet_5p.val_ptr(0));
  if (C == 256 && vec_ok) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 64u : 128u;
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
    tanh_bias_5p_jet_inplace_vec128_kernel<T, 256><<<grid, kThr, 0, ctx.stream()>>>(ne, bias, jet_5p);
  } else if (C == 128 && vec_ok) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 32u : 64u;
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
    tanh_bias_5p_jet_inplace_vec128_kernel<T, 128><<<grid, kThr, 0, ctx.stream()>>>(ne, bias, jet_5p);
  } else if (C == 64 && vec_ok) {
    constexpr unsigned int kThr = std::is_same_v<T, float> ? 16u : 32u;
    const dim3 grid(static_cast<unsigned int>(ne), static_cast<unsigned int>(B_c));
    tanh_bias_5p_jet_inplace_vec128_kernel<T, 64><<<grid, kThr, 0, ctx.stream()>>>(ne, bias, jet_5p);
  } else {
    tanh_bias_5p_jet_inplace_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, C, bias, jet_5p);
  }
}

// Live-param `[W_q | W_k]` packing + 128-bit QK split / dQK pack helpers (cuts tiny `N=32`/`K=32` GEMMs!).
template <typename T>
__global__ void pack_w_qk_kernel(std::size_t d_g,
                                 std::size_t d_qk,
                                 const T* __restrict__ w_q,
                                 const T* __restrict__ w_k,
                                 T* __restrict__ w_qk_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t cols2 = 2 * d_qk;
  if (idx >= d_g * cols2) return;
  const std::size_t r = idx / cols2;
  const std::size_t c = idx - r * cols2;
  w_qk_out[idx] = (c < d_qk) ? w_q[r * d_qk + c] : w_k[r * d_qk + (c - d_qk)];
}

template <typename T>
inline ConstDeviceMatrixView<T> pack_w_qk(CudaContext& ctx,
                                          DeviceArena& arena,
                                          const T* w_q,
                                          const T* w_k,
                                          std::size_t d_g,
                                          std::size_t d_qk) {
  const std::size_t tot = d_g * 2 * d_qk;
  T* buf = arena.alloc<T>(tot);
  if (tot > 0) {
    pack_w_qk_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        d_g, d_qk, w_q, w_k, buf);
  }
  return ConstDeviceMatrixView<T>(buf, d_g, 2 * d_qk);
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
  if (idx >= tot) return;
  const std::size_t r = idx / d_qk_vec;
  const unsigned int cv = static_cast<unsigned int>(idx - r * d_qk_vec);
  const std::size_t src_r = r * (2u * static_cast<std::size_t>(d_qk_vec));
  if constexpr (std::is_same_v<T, float>) {
    float4 qv = reinterpret_cast<const float4*>(qk_in)[src_r + cv];
    const float4 kv = reinterpret_cast<const float4*>(qk_in)[src_r + d_qk_vec + cv];
    qv.x *= q_scale; qv.y *= q_scale; qv.z *= q_scale; qv.w *= q_scale;
    reinterpret_cast<float4*>(q_out)[idx] = qv;
    reinterpret_cast<float4*>(k_out)[idx] = kv;
  } else {
    double2 qv = reinterpret_cast<const double2*>(qk_in)[src_r + cv];
    const double2 kv = reinterpret_cast<const double2*>(qk_in)[src_r + d_qk_vec + cv];
    qv.x *= q_scale; qv.y *= q_scale;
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
  if (idx >= rows * d_qk) return;
  const std::size_t r = idx / d_qk;
  const std::size_t c = idx - r * d_qk;
  q_out[idx] = q_scale * qk_in[r * (2 * d_qk) + c];
  k_out[idx] = qk_in[r * (2 * d_qk) + d_qk + c];
}

template <typename T>
inline void launch_split_qk(CudaContext& ctx,
                            const T* qk_in,
                            std::size_t rows,
                            std::size_t d_qk,
                            T q_scale,
                            T* q_out,
                            T* k_out) {
  if (rows == 0 || d_qk == 0) return;
  constexpr std::size_t kVec = std::is_same_v<T, float> ? 4 : 2;
  if ((d_qk % kVec) == 0 && is_aligned16(qk_in) && is_aligned16(q_out) && is_aligned16(k_out)) {
    const unsigned int d_v = static_cast<unsigned int>(d_qk / kVec);
    const std::size_t tot = rows * d_v;
    split_qk_vec128_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        rows, d_v, q_scale, qk_in, q_out, k_out);
  } else {
    split_qk_scalar_kernel<T>
        <<<static_cast<unsigned int>((rows * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
            rows, d_qk, q_scale, qk_in, q_out, k_out);
  }
}

template <typename T>
__global__ __launch_bounds__(256) void pack_dqk_vec128_kernel(std::size_t rows,
                                                              unsigned int d_qk_vec,
                                                              const T* __restrict__ dq_in,
                                                              const T* __restrict__ dk_in,
                                                              T* __restrict__ dqk_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = rows * static_cast<std::size_t>(d_qk_vec);
  if (idx >= tot) return;
  const std::size_t r = idx / d_qk_vec;
  const unsigned int cv = static_cast<unsigned int>(idx - r * d_qk_vec);
  const std::size_t dst_r = r * (2u * static_cast<std::size_t>(d_qk_vec));
  if constexpr (std::is_same_v<T, float>) {
    reinterpret_cast<float4*>(dqk_out)[dst_r + cv] = reinterpret_cast<const float4*>(dq_in)[idx];
    reinterpret_cast<float4*>(dqk_out)[dst_r + d_qk_vec + cv] =
        reinterpret_cast<const float4*>(dk_in)[idx];
  } else {
    reinterpret_cast<double2*>(dqk_out)[dst_r + cv] = reinterpret_cast<const double2*>(dq_in)[idx];
    reinterpret_cast<double2*>(dqk_out)[dst_r + d_qk_vec + cv] =
        reinterpret_cast<const double2*>(dk_in)[idx];
  }
}

template <typename T>
__global__ void pack_dqk_scalar_kernel(std::size_t rows,
                                       std::size_t d_qk,
                                       const T* __restrict__ dq_in,
                                       const T* __restrict__ dk_in,
                                       T* __restrict__ dqk_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * d_qk) return;
  const std::size_t r = idx / d_qk;
  const std::size_t c = idx - r * d_qk;
  dqk_out[r * (2 * d_qk) + c] = dq_in[idx];
  dqk_out[r * (2 * d_qk) + d_qk + c] = dk_in[idx];
}

template <typename T>
inline void launch_pack_dqk(CudaContext& ctx,
                            const T* dq_in,
                            const T* dk_in,
                            std::size_t rows,
                            std::size_t d_qk,
                            T* dqk_out) {
  if (rows == 0 || d_qk == 0) return;
  constexpr std::size_t kVec = std::is_same_v<T, float> ? 4 : 2;
  if ((d_qk % kVec) == 0 && is_aligned16(dq_in) && is_aligned16(dk_in) && is_aligned16(dqk_out)) {
    const unsigned int d_v = static_cast<unsigned int>(d_qk / kVec);
    const std::size_t tot = rows * d_v;
    pack_dqk_vec128_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        rows, d_v, dq_in, dk_in, dqk_out);
  } else {
    pack_dqk_scalar_kernel<T>
        <<<static_cast<unsigned int>((rows * d_qk + 255) / 256), 256, 0, ctx.stream()>>>(
            rows, d_qk, dq_in, dk_in, dqk_out);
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
  if (idx >= B_c * ne * C) return;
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
  if (pre_val_out != nullptr) pre_val_out[idx] = ov;
}

template <typename T, int kMaxPerLane>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel(
    std::size_t B_c,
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
  if (bt >= B_c * ne || C == 0) return;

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
      if (pre_val_out != nullptr) pre_val_out[tape_base + c] = v;
      if (norm_scale == nullptr) {
        out_v[c] = v;
        out_g0[c] = g0;
        out_g1[c] = g1;
        out_g2[c] = g2;
        out_l[c] = l;
        if (post_val_out != nullptr) post_val_out[tape_base + c] = v;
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
  if (norm_scale == nullptr) return;

  const T inv_c = T(1) / static_cast<T>(C);
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * inv_c +
                                static_cast<T>(fir_math::kRmsNormEps));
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
      if (post_val_out != nullptr) post_val_out[tape_base + c] = yv;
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
__global__ __launch_bounds__(128) void rmsnorm_5p_jet_general_warp_kernel(
    ConstDeviceJetView<T> X,
    const T* __restrict__ scale,
    DeviceJetView<T> Y,
    T* __restrict__ post_val_out) {
  const std::size_t B_c = X.batch_size();
  const std::size_t T_tok = X.num_tokens();
  const std::size_t C = X.channels();
  const std::size_t bt = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (bt >= B_c * T_tok || C == 0) return;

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
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(ms) * inv_c +
                                static_cast<T>(fir_math::kRmsNormEps));

  T beta_acc = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T yu = x[c] * s;
    const T yv = ldg_t(scale + c) * yu;
    y_out[c] = yv;
    if (post_val_out != nullptr) post_val_out[bt * C + c] = yv;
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
  if (B_c == 0 || ne == 0 || C == 0) return;
  const unsigned int warp_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  if (C <= 32) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 1><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out,
        post_val_out);
  } else if (C <= 64) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 2><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out,
        post_val_out);
  } else if (C <= 128) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 4><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out,
        post_val_out);
  } else if (C <= 256) {
    fused_tanh_res_g0_rmsnorm_5p_jet_spec_kernel<T, 8><<<warp_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, norm_scale, out_5p, pre_val_out,
        post_val_out);
  } else {
    DeviceArenaScope scope(arena);
    DeviceJetView<T> g_pre_5p =
        (norm_scale != nullptr) ? make_device_arena_jet<T>(arena, B_c, 3, ne, C) : out_5p;
    tanh_res_g0_5p_jet_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * C + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, C, g_in_5p, zn_5p, bias, g0_5p, g0_scale, g_pre_5p,
            (norm_scale != nullptr) ? pre_val_out : post_val_out);
    if (norm_scale != nullptr) {
      rmsnorm_5p_jet_general_warp_kernel<T>
          <<<warp_blks, 128, 0, ctx.stream()>>>(g_pre_5p, norm_scale, out_5p, post_val_out);
    }
  }
}

__global__ void compare_tape_u32_kernel(const std::uint32_t* __restrict__ a,
                                        const std::uint32_t* __restrict__ b,
                                        std::size_t n_words,
                                        int* __restrict__ mismatch) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_words && a[i] != b[i]) atomicExch(mismatch, 1);
}

template <typename T>
__global__ void save_jet_val_plane_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t C,
                                          ConstDeviceJetView<T> src,
                                          T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B_c * ne * C;
  if (idx >= tot) return;
  const std::size_t plane_elems = ne * C;
  const std::size_t b = idx / plane_elems;
  const std::size_t ic = idx - b * plane_elems;
  dst[idx] = src.val_ptr(b)[ic];
}

template <typename T>
inline void save_jet_val_plane(CudaContext& ctx, ConstDeviceJetView<T> src, T* dst) {
  const std::size_t tot = src.batch_size() * src.num_tokens() * src.channels();
  if (tot == 0 || dst == nullptr) return;
  save_jet_val_plane_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          src.batch_size(), src.num_tokens(), src.channels(), src, dst);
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
  if (idx >= tot) return;
  const std::size_t r = idx % rank;
  const std::size_t t0 = idx / rank;
  const std::size_t i = t0 % ne;
  const std::size_t bk = t0 / ne;
  const std::size_t k_loc = bk % K_det;
  const std::size_t b = bk / K_det;
  tape_plr[idx] = plr_sparse_val[((b * ne + i) * k_tot + (k_start + k_loc)) * rank + r];
}

template <typename T>
__global__ void add_bias_rows_inplace_kernel(std::size_t rows,
                                             std::size_t cols,
                                             const T* __restrict__ bias,
                                             T* __restrict__ mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < rows * cols) mat[idx] += ldg_t(bias + (idx % cols));
}

template <typename T>
__global__ void scale_dV_by_weights_kernel(std::size_t B_c,
                                           std::size_t K_det,
                                           std::size_t rn,
                                           const double* __restrict__ det_weights,
                                           const T* __restrict__ walker_weights,
                                           T* __restrict__ dV_inout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * K_det * rn) return;
  const std::size_t m = idx / rn;
  const std::size_t b = m / K_det;
  const double w =
      det_weights[m] * ((walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0);
  dV_inout[idx] = (w == 0.0) ? T(0) : static_cast<T>(w * static_cast<double>(dV_inout[idx]));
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
  if (idx >= B_c * n_el * C) return;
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

/// Dense 1e feature (`en_cutoff <= 0`) 1st-order coordinate VJP (`eval_val_grad`).
template <typename T>
__global__ void dense_1e_feat_coord_vjp_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t na,
                                               bool rescale_inputs,
                                               bool zora_features,
                                               const T* __restrict__ d_R,
                                               const T* __restrict__ d_atoms,
                                               const T* __restrict__ d_z_scales,
                                               const T* __restrict__ d_metric,
                                               const T* __restrict__ dfeat,
                                               T* __restrict__ grad_r_acc) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne) return;

  const int d_atom = zora_features ? 8 : 4;
  const std::size_t d_in = na * static_cast<std::size_t>(d_atom) + 1;
  const T* df_i = dfeat + bi * d_in;
  const T* ri = d_R + bi * 3;

  T u_grad[3][3];
  if (!d_metric) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = d_metric + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a) u_grad[d][a] = Li[a * 3 + d];
    }
  }

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t m = 0; m < na; ++m) {
    const T* am = d_atoms + m * 3;
    const T u_val[3] = {ri[0] - am[0], ri[1] - am[1], ri[2] - am[2]};
    T r_v = T(0), r_g[3]{}, r_l = T(0);
    T f5[5][8];
    const T zs = (zora_features && d_z_scales != nullptr) ? d_z_scales[m] : T(1);
    fir_math::eval_obc_1e_atom_5p<T>(rescale_inputs, zora_features, zs, u_val, u_grad, r_v, r_g,
                                     r_l, f5);
    const T* dfm = df_i + m * static_cast<std::size_t>(d_atom);
    for (int a = 0; a < d_atom; ++a) {
      const T df = dfm[a];
      g0 = fir_math::fma_t(df, f5[1][a], g0);
      g1 = fir_math::fma_t(df, f5[2][a], g1);
      g2 = fir_math::fma_t(df, f5[3][a], g2);
    }
  }
  grad_r_acc[bi * 3 + 0] += g0;
  grad_r_acc[bi * 3 + 1] += g1;
  grad_r_acc[bi * 3 + 2] += g2;
}

template <typename T>
__global__ void add_vec_inplace_kernel(std::size_t n,
                                       const T* __restrict__ src,
                                       T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}

template <typename T>
__global__ void copy_vec_with_scale_kernel(std::size_t n,
                                           T scale,
                                           const T* __restrict__ src,
                                           T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = scale * src[idx];
}

// =============================================================================
// Round-3 Split-K NT-GEMM, Shared KFAC (A, G), and Fused QKV VJP Helpers
// =============================================================================

inline int fir_splitk_env_mode() noexcept {
  static const int mode = []() {
    const char* s = std::getenv("FIR_SPLITK_MODE");
    if (s == nullptr || s[0] == '\0') return -1;  // -1=auto (FP64 S=8, FP32 off), 0=off, 1=S=4, 2=S=8
    return std::atoi(s);
  }();
  return mode;
}

template <typename T>
__global__ __launch_bounds__(256) void reduce_splitk_accum_2d_kernel(
    std::size_t S,
    std::size_t M,
    std::size_t N,
    std::size_t ldt,
    const T* __restrict__ tmp,
    T* __restrict__ dst,
    std::size_t ldc,
    bool accum_dst,
    T* __restrict__ save_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = M * N;
  if (idx >= tot) return;
  const std::size_t r = idx / N;
  const std::size_t c = idx - r * N;
  const std::size_t slice_stride = M * ldt;
  const std::size_t off = r * ldt + c;
  T sum = T(0);
  for (std::size_t s = 0; s < S; ++s) {
    sum += tmp[s * slice_stride + off];
  }
  if (dst != nullptr) {
    T& d = dst[r * ldc + c];
    d = accum_dst ? (d + sum) : sum;
  }
  if (save_out != nullptr) {
    save_out[idx] = sum;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void add_2d_contig_to_view_kernel(
    std::size_t M,
    std::size_t N,
    const T* __restrict__ src,
    T* __restrict__ dst,
    std::size_t ldc,
    bool accum_dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * N) return;
  const std::size_t r = idx / N;
  const std::size_t c = idx - r * N;
  T& d = dst[r * ldc + c];
  d = accum_dst ? (d + src[idx]) : src[idx];
}

template <typename T>
__global__ __launch_bounds__(256) void accum_scaled_vec_kernel(std::size_t n,
                                                               T scale,
                                                               const T* __restrict__ src,
                                                               T* __restrict__ dst,
                                                               bool accum) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const T v = scale * src[idx];
  dst[idx] = accum ? (dst[idx] + v) : v;
}

template <typename T>
__global__ __launch_bounds__(256) void fir_kfac_bias_border_scatter_kernel(
    const T* __restrict__ col_mean,
    std::size_t cin,
    DeviceMatrixView<T> A_acc,
    T scale_a) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i > cin) return;
  if (i == cin) {
    A_acc(cin, cin) += scale_a;
    return;
  }
  const T v = col_mean[i];
  A_acc(i, cin) += v;
  A_acc(cin, i) += v;
}

template <typename T>
__global__ __launch_bounds__(256) void fir_scale_walker_rows_kernel(
    ConstDeviceMatrixView<T> src,
    const T* __restrict__ walker_weights,
    std::size_t B,
    std::size_t T_tok,
    T* __restrict__ dst) {
  const std::size_t Cout = src.cols();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B * T_tok * Cout;
  if (idx >= tot) return;
  const std::size_t bt = idx / Cout;
  const std::size_t c = idx - bt * Cout;
  const std::size_t b = bt / T_tok;
  dst[idx] = ldg_t(walker_weights + b) * src(bt, c);
}

template <typename T>
__global__ __launch_bounds__(256) void scale_walker_rows_inplace_copy_head_kernel(
    std::size_t B,
    std::size_t T_tok,
    std::size_t C_tot,
    std::size_t C_head,
    const T* __restrict__ walker_weights,
    T* __restrict__ mat,
    T* __restrict__ head_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B * T_tok * C_tot;
  if (idx >= tot) return;
  const std::size_t bt = idx / C_tot;
  const std::size_t c = idx - bt * C_tot;
  const std::size_t b = bt / T_tok;
  const T v = ldg_t(walker_weights + b) * mat[idx];
  mat[idx] = v;
  if (head_out != nullptr && c < C_head) {
    head_out[bt * C_head + c] = v;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void pack_3cols_kernel(std::size_t rows,
                                                         std::size_t c0,
                                                         std::size_t c1,
                                                         std::size_t c2,
                                                         const T* __restrict__ a,
                                                         const T* __restrict__ b,
                                                         const T* __restrict__ d,
                                                         T* __restrict__ out) {
  const std::size_t c_tot = c0 + c1 + c2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * c_tot) return;
  const std::size_t r = idx / c_tot;
  const std::size_t c = idx - r * c_tot;
  if (c < c0) {
    out[idx] = a[r * c0 + c];
  } else if (c < c0 + c1) {
    out[idx] = b[r * c1 + (c - c0)];
  } else {
    out[idx] = d[r * c2 + (c - c0 - c1)];
  }
}

template <typename T>
__global__ __launch_bounds__(256) void scatter_add_3cols_kernel(std::size_t rows,
                                                                std::size_t c0,
                                                                std::size_t c1,
                                                                std::size_t c2,
                                                                const T* __restrict__ src,
                                                                T* __restrict__ out0,
                                                                T* __restrict__ out1,
                                                                T* __restrict__ out2) {
  const std::size_t c_tot = c0 + c1 + c2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * c_tot) return;
  const std::size_t r = idx / c_tot;
  const std::size_t c = idx - r * c_tot;
  const T v = src[idx];
  if (c < c0) {
    out0[r * c0 + c] += v;
  } else if (c < c0 + c1) {
    out1[r * c1 + (c - c0)] += v;
  } else {
    out2[r * c2 + (c - c0 - c1)] += v;
  }
}

template <typename T>
inline bool is_cublas_aligned4(const T* ptr, std::size_t ld) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) % (4 * sizeof(T)) == 0) && ((ld % 4) == 0);
}

template <typename T>
inline std::size_t choose_splitk_slices(std::size_t M,
                                        std::size_t N,
                                        std::size_t K,
                                        std::size_t ldt) noexcept {
  const int raw_mode = fir_splitk_env_mode();
  const int mode = (raw_mode < 0) ? (std::is_same_v<T, double> ? 2 : 0) : raw_mode;
  if (mode <= 0 || K < 1024 || M == 0 || N == 0) return 1;
  const std::size_t tiles = ((M + 31) / 32) * ((N + 31) / 32);
  if (M > 512 || N > 512 || tiles >= 108) return 1;
  if constexpr (std::is_same_v<T, float>) {
    if (mode == 1 && M * N > 256 * 64) return 1;
  }
  const std::size_t target_ctas = (mode == 2) ? 512u : 256u;
  std::size_t S = (target_ctas + tiles - 1) / tiles;
  S = std::min<std::size_t>(S, 16);
  S = std::min<std::size_t>(S, K / 256);
  const std::size_t slice_bytes = M * ldt * sizeof(T);
  if (slice_bytes > 0) {
    S = std::min<std::size_t>(S, (8ULL << 20) / slice_bytes);
  }
  return (S >= 2) ? S : 1;
}

/// Computes `dst = (accum_dst ? dst : 0) + alpha * A^T @ B` (`A [K, M]`, `B [K, N]`, `dst [M, N]`),
/// using Split-K `gemm_strided_batched` when `[M, N]` under-occupies A100 SMs and optionally
/// saving the un-accumulated `[M, N]` chunk result to contiguous `save_out`.
template <typename T>
inline void fir_splitk_nt_gemm(CudaContext& ctx,
                               DeviceArena& arena,
                               ConstDeviceMatrixView<T> A,
                               ConstDeviceMatrixView<T> B,
                               DeviceMatrixView<T> dst,
                               T alpha,
                               bool accum_dst,
                               T* save_out = nullptr) {
  const std::size_t K = A.rows();
  const std::size_t M = A.cols();
  const std::size_t N = B.cols();
  if (M == 0 || N == 0) return;
  if (K == 0) {
    if (!dst.empty() && !accum_dst) {
      FERMINET_CUDA_CHECK(cudaMemset2DAsync(dst.data(), dst.ld() * sizeof(T), 0, N * sizeof(T), M,
                                            ctx.stream()));
    }
    if (save_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(save_out, 0, M * N * sizeof(T), ctx.stream()));
    }
    return;
  }

  const std::size_t ldt = (N + 3u) & ~std::size_t(3u);
  const std::size_t S = choose_splitk_slices<T>(M, N, K, ldt);

  if (S >= 2) {
    const std::size_t k_base = (K / S) & ~std::size_t(15u);
    if (k_base >= 16) {
      DeviceArenaScope sk_scope(arena);
      T* tmp = arena.alloc<T>(S * M * ldt);
      const long long stride_a = static_cast<long long>(k_base * A.ld());
      const long long stride_b = static_cast<long long>(k_base * B.ld());
      const long long stride_c = static_cast<long long>(M * ldt);
      blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, M, N,
                                    k_base, alpha, A.data(), A.ld(), stride_a, B.data(), B.ld(),
                                    stride_b, T(0), tmp, ldt, stride_c, S);
      const std::size_t k_done = S * k_base;
      if (k_done < K) {
        const std::size_t k_rem = K - k_done;
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(A.data() + k_done * A.ld(), k_rem, M, A.ld()),
                      ConstDeviceMatrixView<T>(B.data() + k_done * B.ld(), k_rem, N, B.ld()),
                      DeviceMatrixView<T>(tmp, M, N, ldt), alpha, T(1), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
      reduce_splitk_accum_2d_kernel<T>
          <<<static_cast<unsigned int>((M * N + 255) / 256), 256, 0, ctx.stream()>>>(
              S, M, N, ldt, tmp, dst.empty() ? nullptr : dst.data(), dst.ld(), accum_dst, save_out);
      return;
    }
  }

  const bool need_aligned_tmp =
      (save_out != nullptr) || dst.empty() ||
      (std::is_same_v<T, float> && K >= 64 && M * N >= 128 &&
       is_cublas_aligned4(A.data(), A.ld()) && is_cublas_aligned4(B.data(), B.ld()) &&
       !is_cublas_aligned4(dst.data(), dst.ld()));
  if (need_aligned_tmp) {
    DeviceArenaScope tmp_scope(arena);
    T* tmp = arena.alloc<T>(M * ldt);
    blas::gemm<T>(ctx, A, B, DeviceMatrixView<T>(tmp, M, N, ldt), alpha, T(0),
                  blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    reduce_splitk_accum_2d_kernel<T>
        <<<static_cast<unsigned int>((M * N + 255) / 256), 256, 0, ctx.stream()>>>(
            1, M, N, ldt, tmp, dst.empty() ? nullptr : dst.data(), dst.ld(), accum_dst, save_out);
  } else {
    blas::gemm<T>(ctx, A, B, dst, alpha, accum_dst ? T(1) : T(0), blas::Transpose::kTrans,
                  blas::Transpose::kNoTrans);
  }
}

/// Fast FiR linear VJP + KFAC with Split-K NT-GEMMs and optional precomputed `(A, mean, G, dY_w)` reuse.
template <typename T>
inline void fir_linear_vjp_fast(CudaContext& ctx,
                                DeviceArena& arena,
                                std::size_t B_c,
                                std::size_t B_total,
                                std::size_t num_tokens,
                                ConstDeviceMatrixView<T> X,
                                ConstDeviceMatrixView<T> W,
                                ConstDeviceMatrixView<T> dY,
                                DeviceMatrixView<T> dX,
                                DeviceMatrixView<T> dW,
                                T* d_db,
                                bool accumulate_params,
                                bool accumulate_dx,
                                DeviceKfacStats<T>* kfac_stats,
                                std::size_t blk_idx,
                                bool has_bias,
                                DeviceMatrixView<T> spring_dO,
                                std::size_t off_w,
                                std::size_t off_b,
                                const T* d_walker_weights,
                                const T* pre_A_ww = nullptr,
                                const T* pre_A_mean = nullptr,
                                const T* pre_G = nullptr,
                                ConstDeviceMatrixView<T> pre_dY_w = {},
                                T* save_A_ww_out = nullptr,
                                T* save_A_mean_out = nullptr,
                                T* save_G_out = nullptr,
                                T* save_dY_w_out = nullptr) {
  if (B_c == 0 || num_tokens == 0) return;
  if (!spring_dO.empty()) {
    detail::linear_vjp_chunked<T>(ctx, B_c, B_total, num_tokens, X, W, dY, dX, dW, d_db,
                                  accumulate_params, accumulate_dx, kfac_stats, blk_idx, has_bias,
                                  spring_dO, off_w, off_b, d_walker_weights);
    return;
  }

  const std::size_t BT = B_c * num_tokens;
  const std::size_t Cin = W.rows();
  const std::size_t Cout = W.cols();
  DeviceArenaScope scope(arena);

  // 1. KFAC `(A, G)` with sharing & Split-K NT-GEMM / SYRK.
  if (kfac_stats != nullptr && blk_idx < kfac_stats->num_blocks() &&
      (*kfac_stats)[blk_idx].has_kronecker()) {
    auto& kp = (*kfac_stats)[blk_idx].kron[0];
    const T kfac_scale =
        (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total))
                      : T(1);
    const T inv_bt = kfac_scale / static_cast<T>(BT);

    DeviceMatrixView<T> kfac_A = kp.A_view();
    if (!kfac_A.empty()) {
      DeviceMatrixView<T> A_ww = kfac_A.submatrix(0, 0, Cin, Cin);
      if (pre_A_ww != nullptr) {
        add_2d_contig_to_view_kernel<T>
            <<<static_cast<unsigned int>((Cin * Cin + 255) / 256), 256, 0, ctx.stream()>>>(
                Cin, Cin, pre_A_ww, A_ww.data(), A_ww.ld(), true);
        if (save_A_ww_out != nullptr && save_A_ww_out != pre_A_ww) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(save_A_ww_out, pre_A_ww, Cin * Cin * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else {
        fir_splitk_nt_gemm<T>(ctx, arena, X, X, A_ww, inv_bt, true, save_A_ww_out);
      }
      if (has_bias) {
        const T* mean_ptr = pre_A_mean;
        if (mean_ptr == nullptr) {
          T* m_dst = (save_A_mean_out != nullptr) ? save_A_mean_out : arena.alloc<T>(Cin);
          blas::gemv<T>(ctx, blas::Transpose::kTrans, BT, Cin, inv_bt, X.data(), X.ld(),
                        ctx.ones_ptr<T>(BT), T(0), m_dst);
          mean_ptr = m_dst;
        } else if (save_A_mean_out != nullptr && save_A_mean_out != pre_A_mean) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(save_A_mean_out, pre_A_mean, Cin * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        fir_kfac_bias_border_scatter_kernel<T>
            <<<static_cast<unsigned int>((Cin + 256) / 256), 256, 0, ctx.stream()>>>(
                mean_ptr, Cin, kfac_A, kfac_scale);
      }
    }

    DeviceMatrixView<T> kfac_G = kp.G_view();
    if (!kfac_G.empty()) {
      const T two_inv_bt = (T(2) * kfac_scale) / static_cast<T>(BT);
      if (pre_G != nullptr) {
        add_2d_contig_to_view_kernel<T>
            <<<static_cast<unsigned int>((Cout * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
                Cout, Cout, pre_G, kfac_G.data(), kfac_G.ld(), true);
        if (save_G_out != nullptr && save_G_out != pre_G) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(save_G_out, pre_G, Cout * Cout * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (Cout >= 1024 && kfac_G.rows() == Cout && kfac_G.cols() == Cout &&
                 save_G_out == nullptr) {
        if constexpr (std::is_same_v<T, float>) {
          if (BT >= 64 && is_cublas_aligned4(dY.data(), dY.ld()) &&
              !is_cublas_aligned4(kfac_G.data(), kfac_G.ld())) {
            DeviceArenaScope g_scope(arena);
            const std::size_t g_ld = (Cout + 3u) & ~std::size_t(3u);
            float* g_tmp = arena.alloc<float>(Cout * g_ld);
            blas::syrk<float>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY.data(),
                              dY.ld(), 0.0f, g_tmp, g_ld);
            reduce_splitk_accum_2d_kernel<float>
                <<<static_cast<unsigned int>((Cout * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
                    1, Cout, Cout, g_ld, g_tmp, kfac_G.data(), kfac_G.ld(), true, nullptr);
          } else {
            blas::syrk<T>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY.data(), dY.ld(),
                          T(1), kfac_G.data(), kfac_G.ld());
          }
        } else {
          blas::syrk<T>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY.data(), dY.ld(),
                        T(1), kfac_G.data(), kfac_G.ld());
        }
      } else {
        fir_splitk_nt_gemm<T>(ctx, arena, dY, dY, kfac_G, two_inv_bt, true, save_G_out);
      }
    }
  }

  // 2. Parameter gradients `dW` & `db` (walker-weighted when `d_walker_weights != nullptr`).
  if (!dW.empty() || d_db != nullptr) {
    ConstDeviceMatrixView<T> dY_param = (!pre_dY_w.empty()) ? pre_dY_w : dY;
    if (pre_dY_w.empty() && d_walker_weights != nullptr) {
      T* d_dy_w = (save_dY_w_out != nullptr) ? save_dY_w_out : arena.alloc<T>(BT * Cout);
      fir_scale_walker_rows_kernel<T>
          <<<static_cast<unsigned int>((BT * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
              dY, d_walker_weights, B_c, num_tokens, d_dy_w);
      dY_param = ConstDeviceMatrixView<T>(d_dy_w, BT, Cout, Cout);
    }
    if (!dW.empty()) {
      fir_splitk_nt_gemm<T>(ctx, arena, X, dY_param, dW, T(1), accumulate_params, nullptr);
    }
    if (d_db != nullptr) {
      blas::gemv<T>(ctx, blas::Transpose::kTrans, BT, Cout, T(1), dY_param.data(), dY_param.ld(),
                    ctx.ones_ptr<T>(BT), accumulate_params ? T(1) : T(0), d_db);
    }
  }

  // 3. Downstream input sensitivity `dX = dY @ W^T`.
  if (!dX.empty()) {
    if constexpr (std::is_same_v<T, float>) {
      if (BT >= 64 && Cin * Cout >= 128 && is_cublas_aligned4(dY.data(), dY.ld()) &&
          is_cublas_aligned4(dX.data(), dX.ld()) && !is_cublas_aligned4(W.data(), W.ld())) {
        DeviceArenaScope w_scope(arena);
        const std::size_t w_ld = (Cout + 3u) & ~std::size_t(3u);
        float* w_tmp = arena.alloc<float>(Cin * w_ld);
        add_2d_contig_to_view_kernel<float>
            <<<static_cast<unsigned int>((Cin * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
                Cin, Cout, W.data(), w_tmp, w_ld, false);
        blas::gemm<float>(ctx, dY, ConstDeviceMatrixView<float>(w_tmp, Cin, Cout, w_ld), dX, 1.0f,
                          accumulate_dx ? 1.0f : 0.0f, blas::Transpose::kNoTrans,
                          blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dY, W, dX, T(1), accumulate_dx ? T(1) : T(0), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      }
    } else {
      blas::gemm<T>(ctx, dY, W, dX, T(1), accumulate_dx ? T(1) : T(0), blas::Transpose::kNoTrans,
                    blas::Transpose::kTrans);
    }
  }
}

/// Fused VJP + KFAC for attention `(q_w, k_w, v_w)` sharing input `X = g_post_t`:
/// - Reuses `pre_A_g` (0 `KFAC A` GEMMs!) or computes `A_g` ONCE for all 3 blocks.
/// - Fuses `dX += dQ W_q^T + dK W_k^T + dV W_v^T` into ONE GEMM (`[BT, 2*d_qk+d_a]`).
/// - Fuses `[dW_q | dW_k | dW_v] = X^T @ [dQ_w | dK_w | dV_w]` into ONE Split-K GEMM.
template <typename T>
inline void fir_attn_qkv_vjp_fused(CudaContext& ctx,
                                   DeviceArena& arena,
                                   std::size_t B_c,
                                   std::size_t B_total,
                                   std::size_t ne,
                                   ConstDeviceMatrixView<T> g_post_t,
                                   const T* P,
                                   const net::FirNodusFormerWavefunction::LinearRef& q_ref,
                                   const net::FirNodusFormerWavefunction::LinearRef& k_ref,
                                   const net::FirNodusFormerWavefunction::LinearRef& v_ref,
                                   ConstDeviceMatrixView<T> dQ,
                                   ConstDeviceMatrixView<T> dK,
                                   ConstDeviceMatrixView<T> dV,
                                   DeviceMatrixView<T> dg_cur,
                                   T* eff_grad_acc,
                                   DeviceKfacStats<T>* kfac_stats,
                                   const T* linear_walker_weights,
                                   const T* pre_A_g,
                                   T* save_G_dQ_out = nullptr,
                                   T* save_dQ_w_out = nullptr) {
  const std::size_t BT = B_c * ne;
  const std::size_t d_g = g_post_t.cols();
  const std::size_t d_qk = dQ.cols();
  const std::size_t d_a = dV.cols();
  if (BT == 0 || d_g == 0 || d_qk == 0 || d_a == 0) return;
  DeviceArenaScope scope(arena);

  // 1. KFAC `(A, G)` for `(q_w, k_w, v_w)` sharing `A_g`!
  if (kfac_stats != nullptr) {
    const auto has_kron = [&](std::size_t blk) {
      return blk < kfac_stats->num_blocks() && (*kfac_stats)[blk].has_kronecker();
    };
    const bool hq = has_kron(q_ref.blk_idx);
    const bool hk = has_kron(k_ref.blk_idx);
    const bool hv = has_kron(v_ref.blk_idx);
    if (hq || hk || hv) {
      const T kfac_scale =
          (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total))
                        : T(1);
      const T inv_bt = kfac_scale / static_cast<T>(BT);
      const T two_inv_bt = T(2) * inv_bt;

      const T* a_src = pre_A_g;
      if (a_src == nullptr) {
        T* a_tmp = arena.alloc<T>(d_g * d_g);
        fir_splitk_nt_gemm<T>(ctx, arena, g_post_t, g_post_t, DeviceMatrixView<T>{}, inv_bt, false,
                              a_tmp);
        a_src = a_tmp;
      }
      auto accum_A = [&](std::size_t blk) {
        DeviceMatrixView<T> kA = (*kfac_stats)[blk].kron[0].A_view();
        if (!kA.empty()) {
          DeviceMatrixView<T> A_ww = kA.submatrix(0, 0, d_g, d_g);
          add_2d_contig_to_view_kernel<T>
              <<<static_cast<unsigned int>((d_g * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                  d_g, d_g, a_src, A_ww.data(), A_ww.ld(), true);
        }
      };
      if (hq) accum_A(q_ref.blk_idx);
      if (hk) accum_A(k_ref.blk_idx);
      if (hv) accum_A(v_ref.blk_idx);

      if (hq) {
        DeviceMatrixView<T> kG = (*kfac_stats)[q_ref.blk_idx].kron[0].G_view();
        if (!kG.empty()) {
          fir_splitk_nt_gemm<T>(ctx, arena, dQ, dQ, kG, two_inv_bt, true, save_G_dQ_out);
        }
      }
      if (hk) {
        DeviceMatrixView<T> kG = (*kfac_stats)[k_ref.blk_idx].kron[0].G_view();
        if (!kG.empty()) {
          fir_splitk_nt_gemm<T>(ctx, arena, dK, dK, kG, two_inv_bt, true, nullptr);
        }
      }
      if (hv) {
        DeviceMatrixView<T> kG = (*kfac_stats)[v_ref.blk_idx].kron[0].G_view();
        if (!kG.empty()) {
          fir_splitk_nt_gemm<T>(ctx, arena, dV, dV, kG, two_inv_bt, true, nullptr);
        }
      }
    }
  }

  // 2. Pack `dQKV [BT, C_qkv]` and `W_qkv [d_g, C_qkv]` -> ONE `dX` GEMM into `dg_cur`!
  const std::size_t C_qkv = 2 * d_qk + d_a;
  DeviceMatrixView<T> dQKV = make_device_arena_matrix<T>(arena, BT, C_qkv);
  pack_3cols_kernel<T>
      <<<static_cast<unsigned int>((BT * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
          BT, d_qk, d_qk, d_a, dQ.data(), dK.data(), dV.data(), dQKV.data());
  {
    DeviceArenaScope w_scope(arena);
    DeviceMatrixView<T> W_qkv = make_device_arena_matrix<T>(arena, d_g, C_qkv);
    pack_3cols_kernel<T>
        <<<static_cast<unsigned int>((d_g * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
            d_g, d_qk, d_qk, d_a, P + q_ref.off_w, P + k_ref.off_w, P + v_ref.off_w, W_qkv.data());
    blas::gemm<T>(ctx, dQKV, W_qkv, dg_cur, T(1), T(1), blas::Transpose::kNoTrans,
                  blas::Transpose::kTrans);
  }

  // 3. ONE Split-K `dW` GEMM for `(q_w, k_w, v_w)` (scaling `dQKV` in-place + saving `dQ_w` if asked)!
  if (eff_grad_acc != nullptr) {
    if (linear_walker_weights != nullptr) {
      scale_walker_rows_inplace_copy_head_kernel<T>
          <<<static_cast<unsigned int>((BT * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, C_qkv, d_qk, linear_walker_weights, dQKV.data(), save_dQ_w_out);
    }
    DeviceMatrixView<T> dW_qkv = make_device_arena_matrix<T>(arena, d_g, C_qkv);
    fir_splitk_nt_gemm<T>(ctx, arena, g_post_t, dQKV, dW_qkv, T(1), false, nullptr);
    scatter_add_3cols_kernel<T>
        <<<static_cast<unsigned int>((d_g * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
            d_g, d_qk, d_qk, d_a, dW_qkv.data(), eff_grad_acc + q_ref.off_w,
            eff_grad_acc + k_ref.off_w, eff_grad_acc + v_ref.off_w);
  }
}

}  // namespace

// =============================================================================
// Constructors, Destructor, Parameter & Spin Management, Graph Invalidation
// =============================================================================

template <typename T>
GpuFirNodusFormer<T>::GpuFirNodusFormer(CudaContext& ctx,
                                        const net::FirNodusFormerWavefunction& cpu_wf)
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

  ee_nbr_cap_ = (ne <= 1) ? 0
                : ((cfg_.max_ee_neighbors > 0)
                       ? std::min<std::size_t>(ne - 1, cfg_.max_ee_neighbors)
                       : (ne - 1));
  en_nbr_cap_ = (cfg_.en_cutoff > 0.0)
                    ? ((cfg_.max_en_neighbors > 0) ? std::min<std::size_t>(na, cfg_.max_en_neighbors)
                                                   : na)
                    : na;
  ee_upair_cap_ = (ne <= 1) ? 0
                  : std::min<std::size_t>((ne * (ne - 1)) / 2, (ne * ee_nbr_cap_ + 1) / 2);
  jas_upair_cap_ =
      lay_.share_ee_jastrow_graph
          ? ee_upair_cap_
          : ((ne <= 1)
                 ? 0
                 : std::min<std::size_t>(
                       (ne * (ne - 1)) / 2,
                       (ne * std::min<std::size_t>(
                                 ne - 1, std::max<std::size_t>(ee_nbr_cap_, lay_.m_rep_jas / ne)) +
                        1) /
                           2));
  graph_can_overflow_ =
      (ne > 1 && ee_nbr_cap_ < ne - 1) ||
      (cfg_.en_cutoff > 0.0 && na > 0 && en_nbr_cap_ < na) ||
      (!lay_.share_ee_jastrow_graph && lay_.nj.enabled && ne > 1 &&
       jas_upair_cap_ < (ne * (ne - 1)) / 2);

  d_chunk_overflow_flags_.resize(64, true, ctx.stream());
  h_chunk_overflow_flags_.resize(64);
  for (std::size_t i = 0; i < h_chunk_overflow_flags_.size(); ++i) h_chunk_overflow_flags_[i] = 0;

  set_runtime_caps(this, FirRuntimeCaps{ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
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
    detail::upload_fp64_array<T>(ctx, lay_.feat_spec.z_scale.data(), d_z_scales_.data(),
                                 lay_.feat_spec.z_scale.size());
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
  erase_runtime_caps(this);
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
void GpuFirNodusFormer<T>::maybe_release_idle_caches(CudaContext& ctx,
                                                     std::size_t min_free_bytes) const {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone) return;
  const std::size_t free0 = ctx.free_and_total_vram().first;
  if (free0 >= (2ULL << 30) && free0 + ctx.arena().reusable_bytes() >= min_free_bytes) return;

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
  if (free1 >= (2ULL << 30) && free1 + ctx.arena().reusable_bytes() >= min_free_bytes) return;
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
  if (num_params_ == 0) return;
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
  ctx.synchronize();
}

template <typename T>
void GpuFirNodusFormer<T>::download_params(CudaContext& ctx, double* h_params) const {
  ctx.bind_device();
  if (num_params_ == 0) return;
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
void GpuFirNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext& ctx,
                                                   DeviceArena& arena,
                                                   std::size_t B_c,
                                                   const T* d_R_c,
                                                   T* d_sign_c,
                                                   T* d_log_abs_c) const {
  if (B_c == 0) return;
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

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                   graph_can_overflow_);
  auto g = fir_nbr::build_fixed_cap_graphs<T>(
      ctx, arena, B_c, ne, na, rc.ee_nbr, rc.ee_upair, rc.en_nbr, rc.jas_upair, cfg_.ee_cutoff,
      cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, /*need_rev_slot=*/false, d_R_c,
      d_atoms_.data(), const_cast<int*>(d_overflow_flag_.data()));

  // Raw `ae` (only if Diagonal/Full envelope) and `r_ae` for envelopes
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  // Active-edge unordered pair RBFs + cutoff `c_val_u` + single fused `B_u_all` GEMM
  const std::size_t n_attn = 1 + n_dense;
  const std::size_t B_stride = n_attn * H;
  T* pair_f_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kPairFeatDim)
                                     : nullptr;
  T* c_val_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  T* B_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  if (rc.ee_upair > 0) {
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.ee_upair * fir_math::kPairFeatDim + 255) / 256), 256,
           0, ctx.stream()>>>(B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                              d_spins_.data(), g.ee_edge_cnt, g.ee_upair_ab, pair_f_ee_u, nullptr,
                              c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, B_c * rc.ee_upair, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, B_c * rc.ee_upair, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && rc.jas_upair > 0) {
    pair_f_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kPairFeatDim);
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.jas_upair * fir_math::kPairFeatDim + 255) / 256),
           256, 0, ctx.stream()>>>(B_c, ne, rc.jas_upair,
                                   static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                   d_spins_.data(), g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
                                   nullptr, nullptr);
  }

  // 1e input embedding `g0` (`en_cutoff > 0` sparse vs dense)
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en = (rc.en_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.en_nbr * d_atom) : nullptr;
      if (rc.en_nbr > 0) {
        fir_nbr::eval_en_feat_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * rc.en_nbr + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, rc.en_nbr, lay_.feat_spec.cfg.rescale_inputs,
                               lay_.feat_spec.cfg.zora_features, static_cast<T>(cfg_.en_cutoff),
                               d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_nbr_cnt, g.en_nbr_idx,
                               f_en, nullptr);
      }
      fir_nbr::sparse_embed_primal_fixed_cap_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, rc.en_nbr, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_nbr_cnt,
              g.en_nbr_idx, f_en, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  // Fast-Slow Loop Backbone (`t = 0 .. L-1`)
  DeviceMatrixView<T> g_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  {
    DeviceArenaScope bb_scope(arena);
    const bool pack_qk = (d_qk > 0 && d_qk < 64);
    DeviceMatrixView<T> qk_buf =
        pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
    DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> k_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_cur;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_cur.data(), g0.data(), g_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      {
        DeviceArenaScope mlp_scope(arena);
        DeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
          if (p + 1 < n_mlp) {
            launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, zn.data());
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, g_in.data(), zn.data(), P + mr.off_b,
                                                       g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                                                       g_cur.data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_fixed_cap<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q_mat.data(), k_mat.data(),
            v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());
        if (cfg_.use_layer_norm) {
          launch_rmsnorm_primal<T>(ctx, a_cur.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                   d_a);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_mat,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_fixed_cap<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true, q_mat.data(),
            k_mat.data(), v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a,
                      T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a,
                                                   nullptr, nullptr, ns_a, nullptr, nullptr,
                                                   a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  // Active-state low-rank Slater determinants (`A = A_1e + P @ V`, FP64-promoted LU)
  const std::size_t M_mats = B_c * K_det;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope orb_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope lr_scope(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        const auto& olr_ref = lay_.orbital_lr[ch];
        if (fast_env_lr) {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          blas::gemm<T>(ctx, a_ch,
                        ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                        olr);
          fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot,
                                                    k_start, K_det, rank, mr_act,
                                                    cfg_.envelope_cutoff, P, d_r_ae, olr.data(),
                                                    nullptr, plr);
        } else {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr.data(), nullptr, envr.data(),
                  nullptr, plr);
        }
      }
      {
        DeviceArenaScope e1_scope(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
        const auto& o1_ref = lay_.orbital_1e[ch];
        if (fast_env_1e) {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          blas::gemm<T>(ctx, g_ch,
                        ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                        o1);
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1.data(), plr, v_act, nullptr, nullptr, full_A);
        } else {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1.data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), nullptr, full_A);
        }
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              nullptr);
  }

  // Three-term post-determinant Jastrows
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
  if (j_simple != nullptr) {
    fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
        ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
  }
  T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_neural != nullptr) {
    fir_jas::launch_fir_nj_fixed_cap<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                        nullptr, pair_f_jas_u, nullptr, g_cur, j_neural, false, {},
                                        nullptr);
  }
  T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_reg != nullptr) {
    fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
        ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_cur, a_cur, j_reg, false, {}, {});
  }

  fir_slater::combine_logsumexp_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
          d_log_abs_c, nullptr);
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk_exact_csr(CudaContext& ctx,
                                                        DeviceArena& arena,
                                                        std::size_t B_c,
                                                        const T* d_R_c,
                                                        T* d_sign_c,
                                                        T* d_log_abs_c) const {
  if (B_c == 0) return;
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

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const bool probe_wc = (this->walker_bytes_[this->Forward][0] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     nullptr, nullptr);
    }
  }

  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr,
                g.en_edge_bi, g.en_col_idx, f_en, nullptr, nullptr);
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  DeviceMatrixView<T> g_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  {
    DeviceArenaScope bb_scope(arena);
    const bool pack_qk = (d_qk > 0 && d_qk < 64);
    DeviceMatrixView<T> qk_buf =
        pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
    DeviceMatrixView<T> q_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> k_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> v_mat = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_cur;
      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0 && t == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_cur.data(), g0.data(), g_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
      {
        DeviceArenaScope mlp_scope(arena);
        DeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
          if (p + 1 < n_mlp) {
            launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, zn.data());
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, g_in.data(), zn.data(), P + mr.off_b,
                                                       g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                                                       g_cur.data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q_mat.data(), k_mat.data(),
            v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());
        if (cfg_.use_layer_norm) {
          launch_rmsnorm_primal<T>(ctx, a_cur.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                   d_a);
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        if (pack_qk) {
          DeviceArenaScope wqk_sc(arena);
          auto w_qk = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          blas::gemm<T>(ctx, g_cur, w_qk, qk_buf);
          launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q_mat.data(),
                             k_mat.data());
        } else {
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), q_mat,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), k_mat);
        }
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), q_mat,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), v_mat);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true, q_mat.data(),
            k_mat.data(), v_mat.data(), B_u_all, c_val_ee_u, a_cur.data());

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a,
                      T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a,
                                                   nullptr, nullptr, ns_a, nullptr, nullptr,
                                                   a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }

  const std::size_t M_mats = B_c * K_det;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope orb_scope(arena);
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    const bool fast_env_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope lr_scope(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        const auto& olr_ref = lay_.orbital_lr[ch];
        if (fast_env_lr) {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          blas::gemm<T>(ctx, a_ch,
                        ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                        olr);
          fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot,
                                                    k_start, K_det, rank, mr_act,
                                                    cfg_.envelope_cutoff, P, d_r_ae, olr.data(),
                                                    nullptr, plr);
        } else {
          DeviceMatrixView<T> olr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr.data(), nullptr, envr.data(),
                  nullptr, plr);
        }
      }
      {
        DeviceArenaScope e1_scope(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
        const auto& o1_ref = lay_.orbital_1e[ch];
        if (fast_env_1e) {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          blas::gemm<T>(ctx, g_ch,
                        ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                        o1);
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1.data(), plr, v_act, nullptr, nullptr, full_A);
        } else {
          DeviceMatrixView<T> o1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1.data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), nullptr, full_A);
        }
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }
    fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k,
                                              nullptr);
  }

  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
  if (j_simple != nullptr) {
    fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
        ctx, arena, B_c, B_c, jp, P, d_R_c, j_simple, false, nullptr, nullptr, {}, nullptr);
  }
  T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_neural != nullptr) {
    fir_jas::launch_fir_nj_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(), nullptr,
                                  pair_f_jas_u, nullptr, g_cur, j_neural, false, {}, nullptr);
  }
  T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
  if (j_reg != nullptr) {
    fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
        ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_cur, a_cur, j_reg, false, {}, {});
  }

  fir_slater::combine_logsumexp_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
          d_log_abs_c, nullptr);
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_chunk(CudaContext& ctx,
                                              std::size_t B_c,
                                              const T* d_R_c,
                                              T* d_sign_c,
                                              T* d_log_abs_c) const {
  if (B_c == 0) return;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    run_with_capture_safe_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                               graph_can_overflow_, [&]() {
                                 eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c,
                                                         d_log_abs_c);
                               });
    return;
  }

  const std::size_t D = sys_.coord_dim();
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    const auto& bk = log_psi_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx &&
        bk.scale == s_scale && bk.arena != nullptr) {
      b_idx = b;
      break;
    }
  }

  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumLogPsiBuckets; ++b) {
      if (log_psi_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (log_psi_buckets_[b].last_use < log_psi_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = log_psi_buckets_[victim];
    const auto bytes_per_walker = this->walker_bytes_[this->Forward][0];
    const std::size_t bk_reusable = bk.arena ? bk.arena->reusable_bytes() : 0;
    const auto avail = bk_reusable + ctx.free_and_total_vram().first / 4;
    const auto graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail) : avail;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
      return;
    }
    // The victim's graphs / arena may still be in flight on another stream: drain before reuse.
    const bool drop_oversized_arena =
        (bk.arena != nullptr && bk.bc != B_c && bk.arena->total_capacity_bytes() > (128ULL << 20));
    if (bk.bc != 0 && bk.stream != nullptr && (bk.stream != ctx.stream() || drop_oversized_arena)) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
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
    if (drop_oversized_arena) bk.arena.reset();
    if (!bk.arena) bk.arena = std::make_unique<DeviceArena>();
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++log_psi_lru_tick_;
    eval_log_psi_chunk_impl(ctx, *bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  auto& bk = log_psi_buckets_[b_idx];
  bk.last_use = ++log_psi_lru_tick_;

  for (int i = 0; i < kNumDirectSlots; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      eval_log_psi_chunk_impl(ctx, *bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      FERMINET_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0));
      FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  if (bk.staging_exec == nullptr) {
    bk.staging_R.resize(B_c * D, false, ctx.stream());
    bk.staging_sign.resize(B_c, false, ctx.stream());
    bk.staging_log.resize(B_c, false, ctx.stream());
    cudaGraph_t graph = nullptr;
    FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
    eval_log_psi_chunk_impl(ctx, *bk.arena, B_c, bk.staging_R.data(), bk.staging_sign.data(),
                            bk.staging_log.data());
    FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
    FERMINET_CUDA_CHECK(cudaGraphInstantiate(&bk.staging_exec, graph, nullptr, nullptr, 0));
    FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(bk.staging_R.data(), d_R_c, B_c * D * sizeof(T),
                                      cudaMemcpyDeviceToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaGraphLaunch(bk.staging_exec, ctx.stream()));
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, bk.staging_sign.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, bk.staging_log.data(), B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_log_psi_batch(CudaContext& ctx,
                                              std::size_t B,
                                              const T* d_R,
                                              T* d_sign,
                                              T* d_log_abs) const {
  ctx.bind_device();
  if (B == 0) return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = sys_.coord_dim();
  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = ensure_tuned_runtime_caps<T>(
      this, ctx, B, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      graph_can_overflow_, cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff,
      need_sep_jas, d_R, d_atoms_.data());

  const std::size_t lp_cap = this->log_psi_chunk_size();
  const std::size_t base_cap = (lp_cap > 0) ? lp_cap : 4096;
  const std::size_t auto_cap =
      std::is_same_v<T, double>
          ? ((ne >= 180) ? 64 : ((ne >= 100) ? 128 : ((ne >= 80) ? 256 : base_cap)))
          : ((ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : base_cap)));
  std::size_t chunk = std::min(base_cap, auto_cap);
  const std::size_t lp_bytes = this->walker_bytes_[this->Forward][0];
  const bool calibrating = (lp_bytes == 0);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture == cudaStreamCaptureStatusNone && tape_.reusable_bytes() > 0) {
    const std::size_t free_v = ctx.free_and_total_vram().first;
    if (free_v < (1536ULL << 20) ||
        (calibrating && tape_.batch == 0 && free_v < (3ULL << 30))) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
      tape_.release();
    }
  }
  if (!calibrating && capture == cudaStreamCaptureStatusNone) {
    std::size_t reusable = 0;
    for (const auto& b : log_psi_buckets_) {
      if (b.bc == chunk && b.arena != nullptr) {
        reusable = std::max(reusable, b.arena->reusable_bytes());
      }
    }
    const std::size_t graph_avail = ctx.free_and_total_vram().first + reusable;
    const std::size_t graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, graph_avail / 3)
                                : (graph_avail / 3);
    if (chunk * lp_bytes > graph_budget) {
      chunk = std::max<std::size_t>(1, graph_budget / lp_bytes);
    }
  }

  // Batch-level deferred overflow detection: run ALL chunks asynchronously back-to-back with ZERO
  // inter-chunk host syncs, then do a SINGLE D2H readback + sync at the end only if `can_overflow`.
  const bool check_ovf = (rc.can_overflow && capture == cudaStreamCaptureStatusNone);
  struct ChunkSpan {
    std::size_t b0;
    std::size_t B_c;
  };
  std::vector<ChunkSpan> ovf_chunks;
  if (check_ovf) {
    const std::size_t est = calibrating
                                ? B
                                : std::min<std::size_t>(
                                      B, (B + std::max<std::size_t>(1, chunk) - 1) /
                                                 std::max<std::size_t>(1, chunk) +
                                             4);
    ovf_chunks.reserve(est);
    if (d_chunk_overflow_flags_.size() < B) {
      d_chunk_overflow_flags_.resize(B, false, ctx.stream());
    }
  }

  this->walker_chunks(ctx, B, chunk, this->Forward, 0, [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
    T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
    if (capture == cudaStreamCaptureStatusNone &&
        (calibrating || B_c < this->last_chunks_[this->Forward])) {
      DeviceArenaScope tail_scope(ctx.arena());
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c);
    } else {
      eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c);
    }
    if (check_ovf) {
      const std::size_t ci = ovf_chunks.size();
      ovf_chunks.push_back(ChunkSpan{b0, B_c});
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_chunk_overflow_flags_.data() + ci,
                                          d_overflow_flag_.data(), sizeof(int),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  });

  if (check_ovf && !ovf_chunks.empty()) {
    const std::size_t n_chk = ovf_chunks.size();
    if (h_chunk_overflow_flags_.size() < n_chk) h_chunk_overflow_flags_.resize(n_chk);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_chunk_overflow_flags_.data(),
                                        d_chunk_overflow_flags_.data(), n_chk * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    bool any_ovf = false;
    for (std::size_t ci = 0; ci < n_chk; ++ci) {
      if (h_chunk_overflow_flags_[ci] != 0) {
        any_ovf = true;
        ++overflow_fallback_count_;
        const auto& sp = ovf_chunks[ci];
        T* s_c = (d_sign != nullptr) ? (d_sign + sp.b0) : nullptr;
        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + sp.b0) : nullptr;
        eval_log_psi_chunk_exact_csr(ctx, ctx.arena(), sp.B_c, d_R + sp.b0 * D, s_c, l_c);
      }
    }
    if (any_ovf) {
      const bool has_en = (cfg_.en_cutoff > 0.0 && na > 0);
      if (maybe_expand_runtime_caps(this, ne, na, has_en, need_sep_jas, ee_nbr_cap_, ee_upair_cap_,
                                    en_nbr_cap_, jas_upair_cap_, graph_can_overflow_)) {
        invalidate_graphs(true);
        this->walker_bytes_[this->Forward][0] = 0;
        this->walker_bytes_[this->Jet][2] = 0;
        this->walker_bytes_[this->Jet][3] = 0;
      }
    }
  }
}

// =============================================================================
// 2. First-Order Value + Coordinate Gradient (`eval_val_grad` Fixed-Cap & CSR)
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext& ctx,
                                                    DeviceArena& arena,
                                                    std::size_t B_c,
                                                    const T* d_R_c,
                                                    T* d_sign_c,
                                                    T* d_log_abs_c,
                                                    T* d_grad_c,
                                                    const T* d_metric_c) const {
  if (B_c == 0) return;
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk_impl(ctx, arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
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

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = get_runtime_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                                   graph_can_overflow_);
  auto g = fir_nbr::build_fixed_cap_graphs<T>(
      ctx, arena, B_c, ne, na, rc.ee_nbr, rc.ee_upair, rc.en_nbr, rc.jas_upair, cfg_.ee_cutoff,
      cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, /*need_rev_slot=*/true, d_R_c,
      d_atoms_.data(), const_cast<int*>(d_overflow_flag_.data()));

  // Build local 5-plane `ae_loc_5p` / `rae_loc_5p` AND raw `d_ae` (only if Diagonal/Full) / `d_r_ae`
  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, d_ae, d_r_ae);
  }

  // Active-edge unordered pair RBFs + `pair_d1_u` + `c_val_u` + `B_u_all`
  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kPairFeatDim)
                                     : nullptr;
  T* pair_d1_ee_u =
      (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * fir_math::kNumRbfPerSpin) : nullptr;
  T* c_val_ee_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  T* B_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  T* pair_w_cat = (rc.ee_upair > 0) ? fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P) : nullptr;
  if (rc.ee_upair > 0) {
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.ee_upair * fir_math::kPairFeatDim + 255) / 256), 256,
           0, ctx.stream()>>>(B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                              d_spins_.data(), g.ee_edge_cnt, g.ee_upair_ab, pair_f_ee_u,
                              pair_d1_ee_u, c_val_ee_u);
    {
      ScopedHighPrecisionMatmul pw_hp(ctx);
      blas::gemm<T>(ctx,
                    ConstDeviceMatrixView<T>(pair_f_ee_u, B_c * rc.ee_upair, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, B_c * rc.ee_upair, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  T* pair_d1_jas_u = pair_d1_ee_u;
  if (need_sep_jas && rc.jas_upair > 0) {
    pair_f_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kPairFeatDim);
    pair_d1_jas_u = arena.alloc<T>(B_c * rc.jas_upair * fir_math::kNumRbfPerSpin);
    fir_nbr::build_active_upair_rbf_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * rc.jas_upair * fir_math::kPairFeatDim + 255) / 256),
           256, 0, ctx.stream()>>>(B_c, ne, rc.jas_upair,
                                   static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                   d_spins_.data(), g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u,
                                   pair_d1_jas_u, nullptr);
  }

  // 1e input embedding `g0` + saved `f_en_grad` (if sparse)
  T* f_en_grad = (g.has_en_cutoff && rc.en_nbr > 0)
                     ? arena.alloc<T>(B_c * ne * rc.en_nbr * 3 * d_atom)
                     : nullptr;
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en_val = (rc.en_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.en_nbr * d_atom) : nullptr;
      if (rc.en_nbr > 0) {
        fir_nbr::eval_en_feat_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * rc.en_nbr + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, ne, rc.en_nbr, lay_.feat_spec.cfg.rescale_inputs,
                               lay_.feat_spec.cfg.zora_features, static_cast<T>(cfg_.en_cutoff),
                               d_R_c, d_atoms_.data(), z_ptr, d_metric_c, g.en_nbr_cnt, g.en_nbr_idx,
                               f_en_val, f_en_grad);
      }
      fir_nbr::sparse_embed_primal_fixed_cap_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, rc.en_nbr, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_nbr_cnt,
              g.en_nbr_idx, f_en_val, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  // Forward Backbone saving activations for coordinate VJP
  const std::size_t L = cfg_.num_layers;
  const bool pack_qk = (d_qk > 0 && d_qk < 64);
  DeviceMatrixView<T> qk_buf =
      pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
  ConstDeviceMatrixView<T> w_qk_l0{};
  std::vector<ConstDeviceMatrixView<T>> w_qk_dense(n_dense);

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);
  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          launch_fused_tanh_res_g0_rmsnorm_primal<T>(
              ctx, g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      if (pack_qk) {
        w_qk_l0 = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[0], w_qk_l0, qk_buf);
        launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q0.data(), k0.data());
      } else {
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      }
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_fixed_cap<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(),
                                 B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (rc.ee_nbr > 0) ? arena.alloc<T>(B_c * ne * rc.ee_nbr * H) : nullptr;
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      if (pack_qk) {
        w_qk_dense[d_idx] = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[t], w_qk_dense[d_idx], qk_buf);
        launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_mat[d_idx].data(),
                           dk_mat[d_idx].data());
      } else {
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                      dk_mat[d_idx]);
      }
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      fir_attn::launch_fir_attn_primal_fixed_cap<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          a_cur.data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      launch_fused_tanh_res_g0_rmsnorm_primal<T>(
          ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  // Active-state orbitals, envelopes, low-rank Slater LU+inv + Three-Term Jastrow coord VJP
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    std::vector<T*> env1_coord(n_ch, nullptr), envr_coord(n_ch, nullptr);
    const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool fast_env_lr = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const std::size_t env_coord_bytes =
        3 * B_c * K_det * ne * ((iso_1e ? ne : 0) + ((iso_lr && rank > 0) ? rank : 0)) * sizeof(T);
    const bool use_env_coord =
        (na > 0) && (env_coord_bytes > 0) && (env_coord_bytes <= (1ULL << 30));
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      const auto& olr_ref = lay_.orbital_lr[ch];
      if (fast_env_lr) {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        if (iso_lr) {
          envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          if (use_env_coord && rank > 0) envr_coord[ch] = arena.alloc<T>(B_c * ns * 3 * mr_act);
        }
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch,
                      ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                      olr_lin[ch]);
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, k_start, K_det, rank, mr_act,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr,
            envr_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            envr_coord[ch]);
      } else {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
      }

      const auto& o1_ref = lay_.orbital_1e[ch];
      if (fast_env_1e) {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        if (iso_1e) {
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          if (use_env_coord) env1_coord[ch] = arena.alloc<T>(B_c * ns * 3 * m1_act);
        }
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch,
                      ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                      o1_pre_env[ch]);
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A,
            env1_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            env1_coord[ch]);
      } else {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = arena.alloc<double>(M_mats);
    fir_slater::launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_mats, ne, full_A, signs_k,
                                                   logdets_k);

    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc_zero<T>(B_c, ctx.stream()) : nullptr;
    if (j_simple != nullptr) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, j_simple,
                                                   d_grad_c, nullptr);
    }
    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_neural != nullptr) {
      fir_jas::launch_fir_nj_fixed_cap<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                          d_metric_c, pair_f_jas_u, pair_d1_jas_u, g_final,
                                          j_neural, true, dg_cur, d_grad_c);
    }
    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_reg != nullptr) {
      fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg, true, dg_cur,
          da_cur);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);

    T* dP = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
    if (rank > 0) {
      fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, K_det, ne, rank, full_A, det_weights,
                                                     nullptr, v_act, dP);
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope e1_bwd(arena);
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        if (fast_env_1e) {
          DeviceMatrixView<T> dX1 = env1_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, m1_act)
                                        : env1_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, K_det, ne, k_start * ne, m1,
              cfg_.envelope_cutoff, P, rae_loc_5p, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A, det_weights,
              dX1.data(), d_grad_c, env1_coord[ch]);
          blas::gemm<T>(ctx, dX1,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k_start * ne, d_g,
                                                 m1_act, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, ne, full_A, det_weights, nullptr,
              dY1.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  o1_pre_env[ch].data(), dY1.data(), dX1.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
      }

      if (rank > 0) {
        DeviceArenaScope lr_bwd(arena);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        if (fast_env_lr) {
          DeviceMatrixView<T> dXr = envr_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, mr_act)
                                        : envr_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_lr_spec, ch, K_det, rank, k_start * rank, mr,
              cfg_.envelope_cutoff, P, rae_loc_5p, olr_lin[ch].data(),
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), dP, nullptr, dXr.data(),
              d_grad_c, envr_coord[ch]);
          blas::gemm<T>(ctx, dXr,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w + k_start * rank,
                                                 d_a, mr_act, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, nullptr, nullptr, dYr.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  olr_lin[ch].data(), dYr.data(), dXr.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
    }
  }

  // Reverse-mode Backbone Coordinate VJP
  T* dB_u_all = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair * B_stride) : nullptr;
  T* dc_u = (rc.ee_upair > 0) ? arena.alloc<T>(B_c * rc.ee_upair) : nullptr;
  if (rc.ee_upair > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dB_u_all, 0, B_c * rc.ee_upair * B_stride * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dc_u, 0, B_c * rc.ee_upair * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[rev_d].off) : nullptr;
      launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
          ctx, da_prenorm[rev_d].data(), ns_a, da_cur.data(), dm_tanh[rev_d].data(), nullptr,
          nullptr, nullptr, nullptr, dz_a.data(), da_cur.data(), nullptr, B_c * ne, d_a);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

      fir_attn::launch_fir_attn_vjp_fixed_cap<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_dense[rev_d], dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
            ctx, a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, da_tmp.data(), nullptr, B_c * ne, d_a);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_fixed_cap<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_l0, dg_cur, T(1), T(1), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;
    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* ns_g = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
        ctx, g_prenorm[t].data(), ns_g, dg_cur.data(), mlp_y[t][n_mlp - 1].data(), nullptr, nullptr,
        gs_ptr, nullptr, dz.data(), dg_in.data(), dg0.data(), B_c * ne, d_g);

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      if (p == 0) {
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dg_in,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dx,
                      T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        launch_tanh_vjp_inplace<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.size());
        dz = dx;
      }
    }
    std::swap(dg_cur, dg_in);
  }

  add_vec_inplace_kernel<T>
      <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          dg0.size(), dg_cur.data(), dg0.data());

  // 1e input coordinate VJP
  if (na > 0) {
    if (g.has_en_cutoff) {
      if (rc.en_nbr > 0) {
        fir_nbr::sparse_embed_coord_vjp_fixed_cap_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, rc.en_nbr, d_atom, d_g, g.en_nbr_cnt, g.en_nbr_idx, f_en_grad,
                P + lay_.embed.off_w, dg0.data(), d_grad_c);
      }
    } else {
      DeviceArenaScope df_scope(arena);
      DeviceMatrixView<T> dfeat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      blas::gemm<T>(ctx, dg0, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dfeat,
                    T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      dense_1e_feat_coord_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), z_ptr, d_metric_c, dfeat.data(), d_grad_c);
    }
  }

  // Attention Pair RBF + Cutoff coordinate VJP
  if (rc.ee_upair > 0) {
    DeviceArenaScope pv_scope(arena);
    const std::size_t M_up = B_c * rc.ee_upair;
    DeviceMatrixView<T> d_pair_f = make_device_arena_matrix<T>(arena, M_up, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dB_u_all, M_up, B_stride),
                  ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride), d_pair_f,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    T* d_u_sc = arena.alloc<T>(M_up);
    fir_attn::pair_u_scalar_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((M_up + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, rc.ee_upair, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
            g.ee_edge_cnt, g.ee_upair_ab, d_pair_f.data(), pair_d1_ee_u, dc_u, d_u_sc);
    fir_attn::accum_ee_pair_coord_grad_fixed_cap_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, rc.ee_nbr, rc.ee_upair, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R_c,
            d_metric_c, d_u_sc, d_grad_c);
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk_exact_csr(CudaContext& ctx,
                                                         DeviceArena& arena,
                                                         std::size_t B_c,
                                                         const T* d_R_c,
                                                         T* d_sign_c,
                                                         T* d_log_abs_c,
                                                         T* d_grad_c,
                                                         const T* d_metric_c) const {
  if (B_c == 0) return;
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk_exact_csr(ctx, arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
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

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const unsigned vg_mode = 2u + (d_metric_c != nullptr ? 1u : 0u);
  const bool probe_wc = (this->walker_bytes_[this->Jet][vg_mode] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  DeviceJetView<T> ae_loc_5p =
      (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                              : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_ae_rae_loc_5p_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, d_ae, d_r_ae);
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* pair_d1_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kNumRbfPerSpin) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  T* pair_w_cat = (g.E_u_total > 0) ? fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, pair_d1_ee_u, c_val_ee_u);
    {
      ScopedHighPrecisionMatmul pw_hp(ctx);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  T* pair_d1_jas_u = pair_d1_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    pair_d1_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kNumRbfPerSpin);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     pair_d1_jas_u, nullptr);
    }
  }

  T* f_en_grad =
      (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * 3 * d_atom) : nullptr;
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  {
    DeviceArenaScope emb_scope(arena);
    if (g.has_en_cutoff) {
      T* f_en_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, d_metric_c,
                g.en_edge_bi, g.en_col_idx, f_en_val, f_en_grad, nullptr);
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en_val, P + lay_.embed.off_w, g0.data());
    } else {
      DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat.data());
      blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
  }

  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);
  const bool pack_qk = (d_qk > 0 && d_qk < 64);
  DeviceMatrixView<T> qk_buf =
      pack_qk ? make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk) : DeviceMatrixView<T>{};
  ConstDeviceMatrixView<T> w_qk_l0{};
  std::vector<ConstDeviceMatrixView<T>> w_qk_dense(n_dense);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      mlp_y[t][p]);
        if (p + 1 < n_mlp) {
          launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          launch_fused_tanh_res_g0_rmsnorm_primal<T>(
              ctx, g_in.data(), mlp_y[t][p].data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr,
              mlp_y[t][p].data(), g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      if (pack_qk) {
        w_qk_l0 = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[0], w_qk_l0, qk_buf);
        launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, q0.data(), k0.data());
      } else {
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                      inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      }
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(),
                                 B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      dm_tanh[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      if (pack_qk) {
        w_qk_dense[d_idx] = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
        blas::gemm<T>(ctx, g_post[t], w_qk_dense[d_idx], qk_buf);
        launch_split_qk<T>(ctx, qk_buf.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_mat[d_idx].data(),
                           dk_mat[d_idx].data());
      } else {
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(0));
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                      dk_mat[d_idx]);
      }
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          a_cur.data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      launch_fused_tanh_res_g0_rmsnorm_primal<T>(
          ctx, a_cur.data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          dm_tanh[d_idx].data(), da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> o1_pre_env(n_ch), olr_lin(n_ch);
    std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
    std::vector<T*> env1_coord(n_ch, nullptr), envr_coord(n_ch, nullptr);
    const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
    const bool fast_env_lr = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
    const bool fast_env_1e = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
    const std::size_t env_coord_bytes =
        3 * B_c * K_det * ne * ((iso_1e ? ne : 0) + ((iso_lr && rank > 0) ? rank : 0)) * sizeof(T);
    const bool use_env_coord =
        (na > 0) && (env_coord_bytes > 0) && (env_coord_bytes <= (1ULL << 30));
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = arena.alloc<T>(M_mats * ne * ne);
    T* plr = arena.alloc<T>(M_mats * ne * rank);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      const auto& olr_ref = lay_.orbital_lr[ch];
      if (fast_env_lr) {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
        if (iso_lr) {
          envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr_act);
          if (use_env_coord && rank > 0) envr_coord[ch] = arena.alloc<T>(B_c * ns * 3 * mr_act);
        }
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch,
                      ConstDeviceMatrixView<T>(P + olr_ref.off_w + k_start * rank, d_a, mr_act, mr),
                      olr_lin[ch]);
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, k_start, K_det, rank, mr_act,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr,
            envr_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            envr_coord[ch]);
      } else {
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceArenaScope lr_tmp(arena);
        DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((a_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
        blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                envr.data(), nullptr, plr);
      }

      const auto& o1_ref = lay_.orbital_1e[ch];
      if (fast_env_1e) {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
        if (iso_1e) {
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1_act);
          if (use_env_coord) env1_coord[ch] = arena.alloc<T>(B_c * ns * 3 * m1_act);
        }
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch,
                      ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                      o1_pre_env[ch]);
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det, rank, m1_act,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, v_act, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A,
            env1_coord[ch] ? ConstDeviceJetView<T>(rae_loc_5p) : ConstDeviceJetView<T>{},
            env1_coord[ch]);
      } else {
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch.data());
        blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_env_1e) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_det, ne, rank, plr, v_act, full_A);
    }

    double* signs_k = arena.alloc<double>(M_mats);
    double* logdets_k = arena.alloc<double>(M_mats);
    double* det_weights = arena.alloc<double>(M_mats);
    fir_slater::launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_mats, ne, full_A, signs_k,
                                                   logdets_k);

    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc_zero<T>(B_c, ctx.stream()) : nullptr;
    if (j_simple != nullptr) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, j_simple,
                                                   d_grad_c, nullptr);
    }
    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_neural != nullptr) {
      fir_jas::launch_fir_nj_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                    d_metric_c, pair_f_jas_u, pair_d1_jas_u, g_final, j_neural,
                                    true, dg_cur, d_grad_c);
    }
    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    if (j_reg != nullptr) {
      fir_jas::launch_fir_reg_jastrow_primal_or_val_grad<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur, j_reg, true, dg_cur,
          da_cur);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);

    T* dP = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
    if (rank > 0) {
      fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, K_det, ne, rank, full_A, det_weights,
                                                     nullptr, v_act, dP);
    }

    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const std::size_t m1_act = K_det * ne;
      const std::size_t mr_act = K_det * rank;

      {
        DeviceArenaScope e1_bwd(arena);
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        if (fast_env_1e) {
          DeviceMatrixView<T> dX1 = env1_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, m1_act)
                                        : env1_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, K_det, ne, k_start * ne, m1,
              cfg_.envelope_cutoff, P, rae_loc_5p, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A, det_weights,
              dX1.data(), d_grad_c, env1_coord[ch]);
          blas::gemm<T>(ctx, dX1,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k_start * ne, d_g,
                                                 m1_act, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, ne, full_A, det_weights, nullptr,
              dY1.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  o1_pre_env[ch].data(), dY1.data(), dX1.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                        dg_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
      }

      if (rank > 0) {
        DeviceArenaScope lr_bwd(arena);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        if (fast_env_lr) {
          DeviceMatrixView<T> dXr = envr_saved[ch].empty()
                                        ? make_device_arena_matrix<T>(arena, B_c * ns, mr_act)
                                        : envr_saved[ch];
          fir_nbr::launch_fir_iso_env_coord_vjp_from_dM<T>(
              ctx, B_c, ne, s0, lay_.env_lr_spec, ch, K_det, rank, k_start * rank, mr,
              cfg_.envelope_cutoff, P, rae_loc_5p, olr_lin[ch].data(),
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), dP, nullptr, dXr.data(),
              d_grad_c, envr_coord[ch]);
          blas::gemm<T>(ctx, dXr,
                        ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w + k_start * rank,
                                                 d_a, mr_act, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(
              ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, nullptr, nullptr, dYr.data());
          fir_nbr::eval_fir_envelope_coord_vjp<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                  cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                  olr_lin[ch].data(), dYr.data(), dXr.data(),
                                                  d_grad_c);
          blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr),
                        da_ch, T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
    }
  }

  T* dB_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  T* dc_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  if (g.E_u_total > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dB_u_all, 0, g.E_u_total * B_stride * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dc_u, 0, g.E_u_total * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];

      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[rev_d].off) : nullptr;
      launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
          ctx, da_prenorm[rev_d].data(), ns_a, da_cur.data(), dm_tanh[rev_d].data(), nullptr,
          nullptr, nullptr, nullptr, dz_a.data(), da_cur.data(), nullptr, B_c * ne, d_a);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dz_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1),
                    T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
          dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
          d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), nullptr, dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_dense[rev_d], dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    } else if (t == 0) {
      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
            ctx, a0_prenorm.data(), P + lay_.norm_a0.off, da_cur.data(), nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, da_tmp.data(), nullptr, B_c * ne, d_a);
        da_pre = da_tmp;
      }
      const auto& a0 = lay_.attn_l0;
      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
          v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(),
          dK_tmp.data(), dV_tmp.data(), nullptr, dB_u_all, dc_u, c_val_ee_u);
      if (pack_qk) {
        launch_pack_dqk<T>(ctx, dQ_tmp.data(), dK_tmp.data(), B_c * ne, d_qk, qk_buf.data());
        blas::gemm<T>(ctx, qk_buf, w_qk_l0, dg_cur, T(1), T(1), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dQ_tmp, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK_tmp, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      }
      blas::gemm<T>(ctx, dV_tmp, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur,
                    T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) continue;
    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* ns_g = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    launch_fused_rmsnorm_tanh_res_g0_vjp<T>(
        ctx, g_prenorm[t].data(), ns_g, dg_cur.data(), mlp_y[t][n_mlp - 1].data(), nullptr, nullptr,
        gs_ptr, nullptr, dz.data(), dg_in.data(), dg0.data(), B_c * ne, d_g);

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      if (p == 0) {
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dg_in,
                      T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dx,
                      T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        launch_tanh_vjp_inplace<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.size());
        dz = dx;
      }
    }
    std::swap(dg_cur, dg_in);
  }

  add_vec_inplace_kernel<T>
      <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          dg0.size(), dg_cur.data(), dg0.data());

  if (na > 0) {
    if (g.has_en_cutoff) {
      if (g.E_en_total > 0) {
        fir_nbr::sparse_embed_coord_vjp_csr_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
                B_c, ne, d_atom, d_g, g.en_row_ptr, g.en_col_idx, f_en_grad, P + lay_.embed.off_w,
                dg0.data(), d_grad_c);
      }
    } else {
      DeviceArenaScope df_scope(arena);
      DeviceMatrixView<T> dfeat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
      blas::gemm<T>(ctx, dg0, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dfeat,
                    T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      dense_1e_feat_coord_vjp_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), z_ptr, d_metric_c, dfeat.data(), d_grad_c);
    }
  }

  if (g.E_u_total > 0) {
    DeviceArenaScope pv_scope(arena);
    T* dp_buf = arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim);
    DeviceMatrixView<T> d_pair_f(dp_buf, g.E_u_total, fir_math::kPairFeatDim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dB_u_all, g.E_u_total, B_stride),
                  ConstDeviceMatrixView<T>(pair_w_cat, fir_math::kPairFeatDim, B_stride), d_pair_f,
                  T(1), T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    T* d_u_sc = arena.alloc<T>(g.E_u_alloc);
    fir_attn::pair_u_scalar_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total + 255) / 256), 256, 0, ctx.stream()>>>(
            g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(), g.ee_upair_w,
            g.ee_upair_ab, d_pair_f.data(), pair_d1_ee_u, dc_u, d_u_sc);
    fir_attn::accum_pair_coord_grad_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, d_R_c, d_metric_c, d_u_sc,
            d_grad_c);
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_chunk(CudaContext& ctx,
                                               std::size_t B_c,
                                               const T* d_R_c,
                                               T* d_sign_c,
                                               T* d_log_abs_c,
                                               T* d_grad_c,
                                               const T* d_metric_c) const {
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk(ctx, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }
  if (B_c == 0) return;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    run_with_capture_safe_caps(this, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
                               graph_can_overflow_, [&]() {
                                 eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c,
                                                          d_log_abs_c, d_grad_c, d_metric_c);
                               });
    return;
  }

  if (d_metric_c != nullptr) {
    eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                             d_metric_c);
    return;
  }

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();
  const bool key_match = (val_grad_graph_stream_ == ctx.stream() && val_grad_graph_prec_ == prec &&
                          val_grad_graph_bc_ == B_c && val_grad_graph_state_ == s_idx &&
                          val_grad_graph_scale_ == s_scale && val_grad_graph_arena_ != nullptr);

  if (!key_match) {
    const auto vg_bytes = this->walker_bytes_[this->Jet][2];
    const std::size_t vg_reusable =
        val_grad_graph_arena_ ? val_grad_graph_arena_->reusable_bytes() : 0;
    const auto avail = vg_reusable + ctx.free_and_total_vram().first / 3;
    const auto graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail) : avail;
    if (vg_bytes && B_c > graph_budget / vg_bytes) {
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c,
                               nullptr);
      return;
    }
    // Previous val_grad graphs / arena may still be in flight on another stream: drain before reuse.
    const bool drop_oversized_arena =
        (val_grad_graph_arena_ != nullptr && val_grad_graph_bc_ != B_c &&
         val_grad_graph_arena_->total_capacity_bytes() > (128ULL << 20));
    if (val_grad_graph_bc_ != 0 && val_grad_graph_stream_ != nullptr &&
        (val_grad_graph_stream_ != ctx.stream() || drop_oversized_arena)) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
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
    if (drop_oversized_arena) val_grad_graph_arena_.reset();
    if (!val_grad_graph_arena_) val_grad_graph_arena_ = std::make_unique<DeviceArena>();
    val_grad_graph_stream_ = ctx.stream();
    val_grad_graph_prec_ = prec;
    val_grad_graph_bc_ = B_c;
    val_grad_graph_state_ = s_idx;
    val_grad_graph_scale_ = s_scale;
    eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, d_R_c, d_sign_c, d_log_abs_c,
                             d_grad_c, nullptr);
    return;
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    const auto& slot = val_grad_direct_slots_[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c &&
        slot.l_ptr == d_log_abs_c && slot.g_ptr == d_grad_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    auto& slot = val_grad_direct_slots_[i];
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, d_R_c, d_sign_c, d_log_abs_c,
                               d_grad_c, nullptr);
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      FERMINET_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0));
      FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      slot.g_ptr = d_grad_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  auto& slot = val_grad_direct_slots_[kNumDirectSlots - 1];
  DeviceArenaScope staging_scope(*val_grad_graph_arena_);
  const std::size_t coords = B_c * sys_.coord_dim();
  T* r = val_grad_graph_arena_->template alloc<T>(2 * coords + 2 * B_c);
  T* grad = r + coords;
  T* sign = grad + coords;
  T* log_abs = sign + B_c;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(r, d_R_c, coords * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
  if (slot.r_ptr != r) {
    if (slot.exec != nullptr) {
      (void)cudaGraphExecDestroy(slot.exec);
      slot.exec = nullptr;
    }
    eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, r, sign, log_abs, grad, nullptr);
    slot.r_ptr = r;
  } else {
    if (slot.exec == nullptr) {
      cudaGraph_t graph = nullptr;
      FERMINET_CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeThreadLocal));
      eval_val_grad_chunk_impl(ctx, *val_grad_graph_arena_, B_c, r, sign, log_abs, grad, nullptr);
      FERMINET_CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &graph));
      FERMINET_CUDA_CHECK(cudaGraphInstantiate(&slot.exec, graph, nullptr, nullptr, 0));
      FERMINET_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
  }
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, sign, B_c * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, log_abs, B_c * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_grad_c, grad, coords * sizeof(T), cudaMemcpyDeviceToDevice,
                                      ctx.stream()));
}

template <typename T>
void GpuFirNodusFormer<T>::eval_val_grad_batch(CudaContext& ctx,
                                               std::size_t B,
                                               const T* d_R,
                                               T* d_sign,
                                               T* d_log_abs,
                                               T* d_grad_r,
                                               const T* d_metric_chol_LT) const {
  ctx.bind_device();
  if (B == 0) return;
  if (d_grad_r == nullptr) {
    eval_log_psi_batch(ctx, B, d_R, d_sign, d_log_abs);
    return;
  }
  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const auto rc = ensure_tuned_runtime_caps<T>(
      this, ctx, B, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      graph_can_overflow_, cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff,
      need_sep_jas, d_R, d_atoms_.data());

  const std::size_t coord_cap = this->coordinate_chunk_size();
  const std::size_t base_cap = (coord_cap > 0) ? coord_cap : 256;
  const std::size_t auto_cap =
      std::is_same_v<T, float>
          ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
          : ((ne >= 250) ? 16 : ((ne >= 180) ? 32 : ((ne >= 120) ? 64 : ((ne >= 80) ? 128 : base_cap))));
  std::size_t chunk = std::min(base_cap, auto_cap);
  const unsigned vg_mode = 2u + (d_metric_chol_LT != nullptr ? 1u : 0u);
  const std::size_t vg_bytes = this->walker_bytes_[this->Jet][vg_mode];
  const bool calibrating = (vg_bytes == 0);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture == cudaStreamCaptureStatusNone && tape_.reusable_bytes() > 0) {
    const std::size_t free_v = ctx.free_and_total_vram().first;
    if (free_v < (1536ULL << 20) ||
        (calibrating && tape_.batch == 0 && free_v < (3ULL << 30))) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
      tape_.release();
    }
  }
  if (!calibrating && capture == cudaStreamCaptureStatusNone) {
    const std::size_t vg_reusable =
        val_grad_graph_arena_ ? val_grad_graph_arena_->reusable_bytes() : 0;
    const std::size_t graph_avail = ctx.free_and_total_vram().first + vg_reusable;
    const std::size_t graph_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, graph_avail / 3)
                                : (graph_avail / 3);
    if (chunk * vg_bytes > graph_budget) {
      chunk = std::max<std::size_t>(1, graph_budget / vg_bytes);
    }
  }

  // Batch-level deferred overflow detection: ZERO inter-chunk host syncs!
  const bool check_ovf = (rc.can_overflow && capture == cudaStreamCaptureStatusNone);
  struct ChunkSpan {
    std::size_t b0;
    std::size_t B_c;
  };
  std::vector<ChunkSpan> ovf_chunks;
  if (check_ovf) {
    const std::size_t est = calibrating
                                ? B
                                : std::min<std::size_t>(
                                      B, (B + std::max<std::size_t>(1, chunk) - 1) /
                                                 std::max<std::size_t>(1, chunk) +
                                             4);
    ovf_chunks.reserve(est);
    if (d_chunk_overflow_flags_.size() < B) {
      d_chunk_overflow_flags_.resize(B, false, ctx.stream());
    }
  }

  this->walker_chunks(ctx, B, chunk, this->Jet, vg_mode, [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
    T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
    T* g_c = d_grad_r + b0 * D;
    const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
    if (capture == cudaStreamCaptureStatusNone &&
        (calibrating || B_c < this->last_chunks_[this->Jet])) {
      DeviceArenaScope tail_scope(ctx.arena());
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
    } else {
      eval_val_grad_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
    }
    if (check_ovf) {
      const std::size_t ci = ovf_chunks.size();
      ovf_chunks.push_back(ChunkSpan{b0, B_c});
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_chunk_overflow_flags_.data() + ci,
                                          d_overflow_flag_.data(), sizeof(int),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  });

  if (check_ovf && !ovf_chunks.empty()) {
    const std::size_t n_chk = ovf_chunks.size();
    if (h_chunk_overflow_flags_.size() < n_chk) h_chunk_overflow_flags_.resize(n_chk);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_chunk_overflow_flags_.data(),
                                        d_chunk_overflow_flags_.data(), n_chk * sizeof(int),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    bool any_ovf = false;
    for (std::size_t ci = 0; ci < n_chk; ++ci) {
      if (h_chunk_overflow_flags_[ci] != 0) {
        any_ovf = true;
        ++overflow_fallback_count_;
        const auto& sp = ovf_chunks[ci];
        T* s_c = (d_sign != nullptr) ? (d_sign + sp.b0) : nullptr;
        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + sp.b0) : nullptr;
        T* g_c = d_grad_r + sp.b0 * D;
        const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + sp.b0 * ne * 9) : nullptr;
        eval_val_grad_chunk_exact_csr(ctx, ctx.arena(), sp.B_c, d_R + sp.b0 * D, s_c, l_c, g_c,
                                      m_c);
      }
    }
    if (any_ovf) {
      const bool has_en = (cfg_.en_cutoff > 0.0 && na > 0);
      if (maybe_expand_runtime_caps(this, ne, na, has_en, need_sep_jas, ee_nbr_cap_, ee_upair_cap_,
                                    en_nbr_cap_, jas_upair_cap_, graph_can_overflow_)) {
        invalidate_graphs(true);
        this->walker_bytes_[this->Forward][0] = 0;
        this->walker_bytes_[this->Jet][2] = 0;
        this->walker_bytes_[this->Jet][3] = 0;
      }
    }
  }
}

// =============================================================================
// 3. Analytical 1-Hop Sparse Forward-Laplacian Jet + JetTape (`eval_jet_*`)
// =============================================================================

namespace {
constexpr bool kHasFirSlaterTapeHook = true;
}  // namespace

template <typename T>
typename GpuFirNodusFormer<T>::TapeLevel GpuFirNodusFormer<T>::prepare_tape(
    CudaContext& ctx,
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
  if (batch == 0 || cfg_.num_layers == 0) return TapeLevel::kNone;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone) return TapeLevel::kNone;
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
  if (prev_level != TapeLevel::kNone && ne > 0 &&
      batch <= tape.allocated_batch &&
      tape.positions.capacity() >= batch * 3 * ne &&
      tape.params.capacity() >= num_params_ &&
      free_vram >= reuse_floor) {
    tape.positions.resize(batch * 3 * ne);
    tape.params.resize(num_params_);
    tape.mismatch.resize(1);
    if (tape.positions.bytes() > 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.positions.data(), d_R, tape.positions.bytes(),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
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

  const std::size_t base_bytes =
      (batch * 3 * ne + num_params_) * sizeof(T) + sizeof(int);

  // Hidden MLP activations are recomputed on-the-fly in VJP (~3 ms), cutting `bb_bytes` by ~36%!
  std::size_t bb_elems_per_w = ne * d_g;  // g0
  for (std::size_t t = 0; t < L; ++t) {
    const std::size_t n_mlp = lay_.mlp[t].size();
    bb_elems_per_w += ne * d_g;  // post
    if (cfg_.use_layer_norm && n_mlp > 0) bb_elems_per_w += ne * d_g;  // pre
  }
  bb_elems_per_w += (1 + n_dense) * ne * d_a;  // a_post
  if (cfg_.use_layer_norm) bb_elems_per_w += n_dense * ne * d_a;  // da_prenorm
  const std::size_t bb_bytes = batch * bb_elems_per_w * sizeof(T);

  const std::size_t sl_bytes =
      batch * (K_det * ne * (ne + rank) * sizeof(T) + 2 * K_det * sizeof(double));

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
  if constexpr (kHasFirSlaterTapeHook) {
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
          (std::min<std::size_t>(ne > 0 ? ne - 1 : 0, 64) * 32 +
           ((cfg_.en_cutoff > 0.0 && na > 0) ? (na * 8) : 0)) +
      (16ULL << 20);
  const bool want_csr = (non_csr_need + est_csr_bytes <= tape_budget);
  const std::size_t csr_reserve = want_csr ? est_csr_bytes : 0;

  const std::size_t env_lr_bytes =
      (want_sl && rank > 0 && lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic)
          ? (batch * ne * k_tot * rank * sizeof(T))
          : 0;
  const bool want_env_lr =
      (env_lr_bytes > 0) && (non_csr_need + csr_reserve + env_lr_bytes <= tape_budget);
  if (want_env_lr) non_csr_need += env_lr_bytes;

  const std::size_t env1_bytes =
      (want_sl && lay_.num_states == 1 &&
       lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic)
          ? (batch * ne * K_det * ne * sizeof(T))
          : 0;
  const std::size_t env1_margin = (1ULL << 30);
  const bool want_env1 =
      (env1_bytes > 0) &&
      (non_csr_need + csr_reserve + env1_bytes + env1_margin <= tape_budget);
  if (want_env1) non_csr_need += env1_bytes;

  const std::size_t csr_budget =
      (want_csr && tape_budget > non_csr_need)
          ? std::min<std::size_t>(est_csr_bytes, tape_budget - non_csr_need)
          : 0;

  if (!want_csr) tape.csr_arena.reset();
  if (!want_env1) tape.env1.clear();
  if (!want_env_lr) tape.env_lr.clear();

  if (tape.reusable_bytes() > 0 && non_csr_need > ctx.free_and_total_vram().first &&
      (prev_level != chosen || batch > tape.allocated_batch ||
       tape.positions.capacity() < batch * 3 * ne)) {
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
    if (!tape.csr_arena) tape.csr_arena = std::make_unique<DeviceArena>();
    tape.csr_arena->reset();
    tape.has_csr = true;
    tape.csr_budget_bytes = csr_budget;
    tape.csr_used_bytes = 0;
  }

  tape.positions.resize(batch * 3 * ne);
  tape.params.resize(num_params_);
  tape.mismatch.resize(1);
  if (tape.positions.bytes() > 0) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.positions.data(), d_R, tape.positions.bytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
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
typename GpuFirNodusFormer<T>::TapeLevel GpuFirNodusFormer<T>::matches_tape(
    CudaContext& ctx,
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
  if (capture != cudaStreamCaptureStatusNone) return TapeLevel::kNone;
  if (tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    tape.stream = ctx.stream();
  }
  tape.mismatch.zero(ctx.stream());
  constexpr std::size_t kWordsPerElem = sizeof(T) / sizeof(std::uint32_t);
  auto compare_elems = [&](const T* saved, const T* current, std::size_t n_elems) {
    const std::size_t n_words = n_elems * kWordsPerElem;
    if (n_words == 0) return;
    compare_tape_u32_kernel<<<static_cast<unsigned int>((n_words + 255) / 256), 256, 0,
                              ctx.stream()>>>(reinterpret_cast<const std::uint32_t*>(saved),
                                              reinterpret_cast<const std::uint32_t*>(current),
                                              n_words, tape.mismatch.data());
  };
  compare_elems(tape.positions.data(), d_R, batch * 3 * sys_.num_electrons());
  compare_elems(tape.params.data(), d_params_.data(), num_params_);
  int mismatch = 0;
  tape.mismatch.download(&mismatch, 1, ctx.stream());
  ctx.synchronize();
  return (mismatch == 0) ? tape.level : TapeLevel::kNone;
}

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
  if (B_c == 0) return;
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
  const bool probe_wc =
      (this->walker_bytes_[this->Jet][d_metric_c != nullptr ? 1u : 0u] == 0 && B_c == 1);
  const std::size_t ch0_n_el =
      (lay_.active_spin_counts.size() == 2) ? lay_.active_spin_counts[0] : SIZE_MAX;
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
      d_atoms_.data(), probe_wc, ch0_n_el);

  if (record_level != TapeLevel::kNone && tape_.has_csr && tape_.csr_arena) {
    const std::size_t bn = B_c * ne;
    auto align256 = [](std::size_t n) noexcept -> std::size_t {
      return (n + 255u) & ~std::size_t(255u);
    };
    std::size_t need_bytes =
        align256((bn + 1) * sizeof(std::size_t)) * 2 +
        align256(g.E_dir_total * sizeof(int)) * 3 +
        align256(g.E_dir_total * sizeof(std::size_t)) * 2 +
        align256(g.E_u_total * sizeof(int)) +
        align256(g.E_u_total * sizeof(std::uint32_t)) +
        align256(g.E_u_total * sizeof(std::size_t));
    if (g.has_en_cutoff) {
      need_bytes += align256((bn + 1) * sizeof(std::size_t)) +
                    align256(g.E_en_total * sizeof(int)) * 2;
    }
    if (g.has_sep_jas) {
      need_bytes += align256((bn + 1) * sizeof(std::size_t)) * 2 +
                    align256(g.E_jas_dir_total * sizeof(int)) +
                    align256(g.E_jas_dir_total * sizeof(std::size_t)) +
                    align256(g.E_jas_u_total * sizeof(int)) +
                    align256(g.E_jas_u_total * sizeof(std::uint32_t));
    }
    if (tape_.csr_used_bytes + need_bytes <= tape_.csr_budget_bytes) {
      DeviceArena& ca = *tape_.csr_arena;
      auto dup = [&](const auto* src, std::size_t count) {
        using U = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
        if (count == 0 || src == nullptr) return static_cast<U*>(nullptr);
        U* dst = ca.alloc<U>(count);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(U), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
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
  T* pair_rbf_8p_u = (lay_.nj.enabled && g.E_u_alloc > 0)
                         ? arena.alloc<T>(g.E_u_alloc * 8 * fir_math::kPairFeatDim)
                         : nullptr;
  DeviceJetView<T> g_cur_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_g);

  // Release `a_sparse` before Jastrows when Register Jastrow is disabled.
  const auto cp_before_a = arena.save();
  auto a_sparse =
      fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, d_a);

  // Fast-Slow Loop 5-plane + 1-hop Sparse Forward-Laplacian Backbone:
  // `c_8p_u`, `b_8p_u`, `g0_5p`, `Q_5p/K_5p/V_5p`, `Q_sp`, `ha_sp`, `hg_5p` all live inside
  // `bb_scope` and are released BEFORE Slater orbitals & Jastrows!
  {
    DeviceArenaScope bb_scope(arena);
    const std::size_t B_stride = (1 + n_dense) * H;
    T* pair_rbf_bb = pair_rbf_8p_u
                         ? pair_rbf_8p_u
                         : ((g.E_u_alloc > 0)
                                ? arena.alloc<T>(g.E_u_alloc * 8 * fir_math::kPairFeatDim)
                                : nullptr);
    T* c_8p_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8) : nullptr;
    T* b_8p_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * 8 * B_stride) : nullptr;
    if (g.E_u_total > 0) {
      fir_nbr::build_active_upair_rbf_8p_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
             ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c,
                             d_spins_.data(), d_metric_c, g.ee_upair_w, g.ee_upair_ab, pair_rbf_bb,
                             c_8p_u);
      DeviceArenaScope pw_scope(arena);
      ScopedHighPrecisionMatmul pw_hp(ctx);
      T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
      blas::gemm<T>(ctx,
                    ConstDeviceMatrixView<T>(pair_rbf_bb, 8 * g.E_u_total, fir_math::kPairFeatDim),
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
                  static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, d_metric_c,
                  g.en_edge_bi, g.en_col_idx, f_val, f_grad, f_lap);
        }
        fir_nbr::sparse_embed_5p_jet_csr_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
                g.en_col_idx, f_val, f_grad, f_lap, P + lay_.embed.off_w, g0_5p);
      } else {
        DeviceJetView<T> feat_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_in);
        fir_nbr::build_dense_1e_feat_5p_jet_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, d_metric_c, feat_5p);
        cuda_linear_jet<T>(ctx, feat_5p, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g),
                           nullptr, g0_5p);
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
        if (t == 0) cuda_copy_jet<T>(ctx, g0_5p, g_cur_5p);
        if (rec_bb) {
          save_jet_val_plane<T>(ctx, g_cur_5p, tape_.layers[t].post.data() + offset * ne * d_g);
        }
      } else {
        DeviceArenaScope mlp_scope(arena);
        DeviceJetView<T> z = g_in_5p;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          DeviceJetView<T> zn = make_device_arena_jet<T>(arena, B_c, 3, ne, mr.out_dim);
          cuda_linear_jet<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                             nullptr, zn);
          if (p + 1 < n_mlp) {
            launch_tanh_bias_5p_jet_inplace<T>(ctx, B_c, ne, mr.out_dim, P + mr.off_b, zn);
            z = zn;
          } else {
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            T* pre_dst = (rec_bb && cfg_.use_layer_norm)
                             ? (tape_.layers[t].pre.data() + offset * ne * d_g)
                             : nullptr;
            T* post_dst = rec_bb ? (tape_.layers[t].post.data() + offset * ne * d_g) : nullptr;
            launch_fused_tanh_res_g0_rmsnorm_5p_jet<T>(ctx, arena, B_c, ne, d_g, g_in_5p, zn,
                                                       P + mr.off_b, g0_5p, gs_ptr, ns_ptr,
                                                       g_cur_5p, pre_dst, post_dst);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * 5 * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(), W_qk, qk_mat);
          launch_split_qk<T>(ctx, qk_mat.data(), B_c * 5 * ne, d_qk, inv_sqrt_qk, Q_5p.data(),
                             K_5p.data());
        } else {
          blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(),
                        ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), Q_5p.stacked_matrix(),
                        inv_sqrt_qk, T(0));
          cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
                             nullptr, K_5p);
        }
        cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
                           nullptr, V_5p);
        fir_attn::launch_fir_attn_l0_jet_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0,
                                                Q_5p, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse);
        if (cfg_.use_layer_norm) {
          fir_attn::launch_sparse_rmsnorm_jet<T>(ctx, arena, g, a_sparse, P + lay_.norm_a0.off,
                                                 fir_math::kRmsNormEps, a_sparse);
        }
        if (rec_bb) {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape_.a_post[0].data() + offset * ne * d_a,
                                              a_sparse.val, B_c * ne * d_a * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        // Keep `Q_sp` and `ha_sp` in strictly disjoint scopes so they NEVER coexist in VRAM!
        {
          DeviceArenaScope dense_attn_scope(arena);
          auto Q_sp = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc,
                                                       d_qk);
          const auto& da = lay_.dense_attn[d_idx];
          fir_attn::launch_sparse_linear_jet<T>(
              ctx, a_sparse, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), nullptr, Q_sp,
              inv_sqrt_qk, T(0));
          if (d_qk > 0 && d_qk < 64) {
            DeviceArenaScope qk_scope(arena);
            const auto W_qk = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
            DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * 5 * ne, 2 * d_qk);
            blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(), W_qk, qk_mat);
            launch_split_qk<T>(ctx, qk_mat.data(), B_c * 5 * ne, d_qk, inv_sqrt_qk, Q_5p.data(),
                               K_5p.data());
          } else {
            blas::gemm<T>(ctx, g_cur_5p.stacked_matrix(),
                          ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                          Q_5p.stacked_matrix(), inv_sqrt_qk, T(0));
            cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                               nullptr, K_5p);
          }
          fir_attn::launch_add_5p_to_sparse_jet<T>(ctx, Q_5p, Q_sp);
          cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                             nullptr, V_5p);
          fir_attn::launch_fir_dense_attn_jet_csr<T>(
              ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, Q_sp, K_5p,
              V_5p, c_8p_u, b_8p_u, a_sparse);
        }

        {
          DeviceArenaScope dense_mlp_scope(arena);
          auto ha_sp = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total,
                                                        g.E_dir_alloc, d_a);
          DeviceJetView<T> hg_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_a);
          const auto& dm = lay_.dense_mlp[d_idx];
          fir_attn::launch_sparse_linear_jet<T>(
              ctx, a_sparse, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), nullptr, ha_sp);
          cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
                             nullptr, hg_5p);
          fir_attn::launch_fused_sparse_tanh_res_rmsnorm_jet<T>(
              ctx, arena, g, hg_5p, ha_sp, P + dm.off_b_a,
              cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr,
              fir_math::kRmsNormEps, cfg_.use_layer_norm, a_sparse,
              (rec_bb && cfg_.use_layer_norm) ? (tape_.da_prenorm[d_idx].data() + offset * ne * d_a)
                                              : nullptr);
          if (rec_bb) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape_.a_post[1 + d_idx].data() + offset * ne * d_a,
                                                a_sparse.val, B_c * ne * d_a * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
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
    auto plr_sparse = fir_attn::make_fir_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc,
                                                       k_tot * rank);

    const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                              lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                              lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
    DeviceJetView<T> ae_loc_5p =
        (na > 0 && need_ae_vec) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3)
                                : DeviceJetView<T>{};
    DeviceJetView<T> rae_loc_5p =
        (na > 0) ? make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1) : DeviceJetView<T>{};
    if (na > 0) {
      fir_nbr::build_ae_rae_loc_5p_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, d_R_c, d_atoms_.data(), d_metric_c, ae_loc_5p, rae_loc_5p, nullptr,
              nullptr);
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
              <<<static_cast<unsigned int>((B_c * ns * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_g, g_cur_5p, g_ch_5p);
          const auto& o1_ref = lay_.orbital_1e[ch];
          if (fast_env_1e) {
            DeviceJetView<T> orb1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1_act);
            cuda_linear_jet<T>(
                ctx, g_ch_5p,
                ConstDeviceMatrixView<T>(P + o1_ref.off_w + k_start * ne, d_g, m1_act, m1),
                o1_ref.has_bias ? (P + o1_ref.off_b + k_start * ne) : nullptr, orb1e_5p);
            fir_nbr::launch_fir_fuse_iso_env_1e_5p_scatter<T>(
                ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, k_start, K_det,
                cfg_.envelope_cutoff, P, rae_loc_5p, orb1e_5p, a1e_val, a1e_grad, a1e_lap,
                (rec_sl && tape_.has_env1) ? (tape_.env1[ch].data() + offset * ns * m1_act)
                                           : nullptr);
          } else {
            DeviceJetView<T> orb1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1);
            cuda_linear_jet<T>(ctx, g_ch_5p, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                               o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, orb1e_5p);
            DeviceJetView<T> env1e_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, m1);
            fir_nbr::eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                                 cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                                 env1e_5p);
            fir_slater::fuse_env_1e_5p_scatter_active_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * K_det * ne + 255) / 256), 256, 0,
                   ctx.stream()>>>(B_c, ne, ns, s0, k_tot, k_start, K_det, orb1e_5p, env1e_5p,
                                   a1e_val, a1e_grad, a1e_lap);
          }
        }

        {
          DeviceArenaScope lr_scope(arena);
          DeviceJetView<T> envlr_5p = make_device_arena_jet<T>(arena, B_c * ns, 3, 1, mr);
          fir_nbr::eval_fir_envelope_5p_jet<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                               cfg_.envelope_cutoff, P, ae_loc_5p, rae_loc_5p,
                                               envlr_5p);
          if (rec_sl && tape_.has_env_lr) {
            save_jet_val_plane<T>(ctx, envlr_5p, tape_.env_lr[ch].data() + offset * ns * mr);
          }
          fir_attn::launch_project_and_fuse_orbital_lr_sparse<T>(
              ctx, arena, g, s0, ns, (n_ch == 1 && ns == ne && s0 == 0), a_sparse,
              ConstDeviceMatrixView<T>(P + lay_.orbital_lr[ch].off_w, d_a, mr), envlr_5p,
              plr_sparse);
        }
      }
    }

    if (rec_sl && rank > 0) {
      const std::size_t tot_plr = B_c * K_det * ne * rank;
      pack_plr_val_to_tape_kernel<T>
          <<<static_cast<unsigned int>((tot_plr + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, k_tot, k_start, K_det, rank, plr_sparse.val,
              tape_.plr.data() + offset * K_det * ne * rank);
    }

    fir_slater::launch_fir_lowrank_slogdet_jet_sparse<T>(
        ctx, arena, g, K_det, k_start, k_tot, rank, s_scale, a1e_val, a1e_grad, a1e_lap,
        plr_sparse, P + lay_.off_lowrank_v, d_sign_c, d_log_abs_c, d_grad_c, d_lap_c,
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
    detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, d_metric_c, d_log_abs_c,
                                                 d_grad_c, d_lap_c);
  }
  if (lay_.nj.enabled) {
    fir_jas::launch_fir_nj_jet_accum_csr<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, d_spins_.data(),
                                            d_metric_c, pair_rbf_8p_u, g_cur_5p, d_log_abs_c,
                                            d_grad_c, d_lap_c);
  }
  if (lay_.reg.enabled) {
    fir_jas::launch_fir_reg_jastrow_jet_accum<T>(ctx, arena, g, cfg_, lay_, P, d_spins_.data(),
                                                 g_cur_5p, a_sparse, d_log_abs_c, d_grad_c,
                                                 d_lap_c);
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
  if (B == 0) return;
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
    eval_jet_chunk(ctx, B_c, d_R + b0 * D, d_sign ? (d_sign + b0) : nullptr,
                   d_log_abs ? (d_log_abs + b0) : nullptr,
                   d_grad_r ? (d_grad_r + b0 * D) : nullptr, d_lap_r + b0,
                   d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr, rec_level, b0);
  });
  if (rec_level != TapeLevel::kNone) tape_.batch = B;
}

// =============================================================================
// 4. Reverse-Mode Parameter VJP + P-SPRING `O` + Bit-Consistent Sparse KFAC
// =============================================================================

template <typename T>
void GpuFirNodusFormer<T>::eval_param_grad_chunk(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t B_total,
                                                 const T* d_R_c,
                                                 const T* d_weights_c,
                                                 T* d_grad_params_acc,
                                                 bool first_chunk,
                                                 DeviceMatrixView<T> d_spring_O_c,
                                                 DeviceKfacStats<T>* kfac_stats,
                                                 T* d_sign_c,
                                                 T* d_log_abs_c,
                                                 TapeLevel reuse_level,
                                                 std::size_t offset,
                                                 const FirCsrChunk* cached_csr) const {
  (void)first_chunk;
  if (B_c == 0) return;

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

  const bool has_caller_spring = !d_spring_O_c.empty();
  const bool unit_seed_kfac_only = (!has_caller_spring && kfac_stats != nullptr);
  const bool use_unit_seed = has_caller_spring || unit_seed_kfac_only;
  const T* slater_weights = use_unit_seed ? nullptr : d_weights_c;
  const T* linear_walker_weights = unit_seed_kfac_only ? d_weights_c : nullptr;
  T* eff_grad_acc = has_caller_spring ? nullptr : d_grad_params_acc;
  DeviceMatrixView<T> spring_buf = d_spring_O_c;
  const bool need_any_vjp = (d_grad_params_acc != nullptr) || has_caller_spring || (kfac_stats != nullptr);

  const bool reuse_bb = (reuse_level == TapeLevel::kBackbone || reuse_level == TapeLevel::kFull);
  const bool reuse_sl = (reuse_level == TapeLevel::kSlater || reuse_level == TapeLevel::kFull);
  if (reuse_bb) {
    checkpoint_stats_.reused_walkers += B_c;
  } else {
    checkpoint_stats_.replayed_backbones += B_c;
  }

  if (has_caller_spring) {
    FERMINET_CUDA_CHECK(cudaMemset2DAsync(spring_buf.data(), spring_buf.ld() * sizeof(T), 0,
                                          spring_buf.cols() * sizeof(T), spring_buf.rows(),
                                          ctx.stream()));
  }

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const unsigned vjp_m = this->vjp_mode(kfac_stats, d_spring_O_c, d_grad_params_acc, reuse_bb);
  const bool probe_wc = (this->walker_bytes_[this->Vjp][vjp_m] == 0 && B_c == 1);
  fir_nbr::ExactCsrGraphs g{};
  if (cached_csr != nullptr) {
    g.B_c = cached_csr->B_c;
    g.ne = ne;
    g.na = na;
    g.E_dir_total = g.E_dir_alloc = cached_csr->E_dir_total;
    g.E_u_total = g.E_u_alloc = cached_csr->E_u_total;
    g.E_en_total = g.E_en_alloc = cached_csr->E_en_total;
    g.E_jas_dir_total = g.E_jas_dir_alloc = cached_csr->E_jas_dir_total;
    g.E_jas_u_total = g.E_jas_u_alloc = cached_csr->E_jas_u_total;
    g.ch0_n_el = cached_csr->ch0_n_el;
    g.n_nb_ch0 = cached_csr->n_nb_ch0;
    g.n_nb_ch1 = cached_csr->n_nb_ch1;
    g.has_en_cutoff = cached_csr->has_en_cutoff;
    g.has_sep_jas = cached_csr->has_sep_jas;
    g.ee_row_ptr = cached_csr->ee_row_ptr;
    g.ee_col_idx = cached_csr->ee_col_idx;
    g.ee_edge_w = cached_csr->ee_edge_w;
    g.ee_edge_src = cached_csr->ee_edge_src;
    g.ee_rev_edge = cached_csr->ee_rev_edge;
    g.ee_edge_to_upair = cached_csr->ee_edge_to_upair;
    g.ee_u_row_ptr = cached_csr->ee_u_row_ptr;
    g.ee_upair_w = cached_csr->ee_upair_w;
    g.ee_upair_ab = cached_csr->ee_upair_ab;
    g.ee_upair_to_fwd = cached_csr->ee_upair_to_fwd;
    g.en_row_ptr = cached_csr->en_row_ptr;
    g.en_col_idx = cached_csr->en_col_idx;
    g.en_edge_bi = cached_csr->en_edge_bi;
    g.jas_row_ptr = cached_csr->jas_row_ptr;
    g.jas_col_idx = cached_csr->jas_col_idx;
    g.jas_edge_to_upair = cached_csr->jas_edge_to_upair;
    g.jas_u_row_ptr = cached_csr->jas_u_row_ptr;
    g.jas_upair_w = cached_csr->jas_upair_w;
    g.jas_upair_ab = cached_csr->jas_upair_ab;
  } else {
    g = fir_nbr::build_exact_csr_graphs<T>(
        ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
        cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c,
        d_atoms_.data(), probe_wc);
  }

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  const bool need_ae = (na > 0) && (need_any_vjp || !reuse_sl);
  T* d_ae = (need_ae && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = need_ae ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (need_ae) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  // Active-edge unordered pair RBFs + cutoff `c_val_u` + single fused `B_u_all`
  const std::size_t B_stride = (1 + n_dense) * H;
  const bool need_ee_rbf = (!reuse_bb || need_any_vjp || (lay_.nj.enabled && !need_sep_jas));
  const bool need_B_u = (!reuse_bb || need_any_vjp);
  T* pair_f_ee_u =
      (need_ee_rbf && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (need_ee_rbf && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (need_B_u && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (need_ee_rbf && g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    if (need_B_u) {
      DeviceArenaScope pw_scope(arena);
      ScopedHighPrecisionMatmul pw_hp(ctx);
      T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256),
             256, 0, ctx.stream()>>>(g.E_jas_u_total, ne,
                                     static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c,
                                     d_spins_.data(), g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u,
                                     nullptr, nullptr);
    }
  }

  // 1e input features & embedding `g0` + Forward Backbone (skipped cleanly on JetTape hit!)
  const std::size_t L = cfg_.num_layers;
  T* f_en_val = nullptr;
  DeviceMatrixView<T> feat_dense{};
  ConstDeviceMatrixView<T> g0_view{};

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y;
  std::vector<DeviceMatrixView<T>> g_prenorm, g_post;
  DeviceMatrixView<T> q0{}, k0{}, v0{}, a0_prenorm{};
  T* alpha_self0 = nullptr;
  T* alpha_edge0 = nullptr;
  std::vector<DeviceMatrixView<T>> da_in, dq_mat, dk_mat, dv_mat, da_after_attn, da_prenorm;
  std::vector<T*> d_alpha_self, d_alpha_edge;

  ConstDeviceMatrixView<T> g_final{};
  ConstDeviceMatrixView<T> a_cur_view{};

  if (reuse_bb) {
    g0_view = ConstDeviceMatrixView<T>(tape_.g0.data() + offset * ne * d_g, B_c * ne, d_g);
    g_final = ConstDeviceMatrixView<T>(tape_.layers[L - 1].post.data() + offset * ne * d_g,
                                       B_c * ne, d_g);
    a_cur_view = ConstDeviceMatrixView<T>(tape_.a_post[n_dense].data() + offset * ne * d_a,
                                          B_c * ne, d_a);
  } else {
    f_en_val =
        (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
    if (!g.has_en_cutoff) feat_dense = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
    DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    if (g.has_en_cutoff) {
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr,
                g.en_edge_bi, g.en_col_idx, f_en_val, nullptr, nullptr);
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr,
              g.en_col_idx, f_en_val, P + lay_.embed.off_w, g0.data());
    } else {
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat_dense.data());
      blas::gemm<T>(ctx, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
    g0_view = g0;

    mlp_y.resize(L);
    g_prenorm.resize(L);
    g_post.resize(L);
    q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    alpha_self0 = arena.alloc<T>(B_c * ne * H);
    alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
    a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    da_in.resize(n_dense);
    dq_mat.resize(n_dense);
    dk_mat.resize(n_dense);
    dv_mat.resize(n_dense);
    d_alpha_self.assign(n_dense, nullptr);
    d_alpha_edge.assign(n_dense, nullptr);
    da_after_attn.resize(n_dense);
    da_prenorm.resize(n_dense);

    DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < L; ++t) {
      ConstDeviceMatrixView<T> g_in = (t == 0) ? g0_view : ConstDeviceMatrixView<T>(g_post[t - 1]);
      const std::size_t n_mlp = lay_.mlp[t].size();
      mlp_y[t].resize((n_mlp > 1) ? (n_mlp - 1) : 0);
      g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      g_post[t] =
          cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

      if (n_mlp == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        ConstDeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          if (p + 1 < n_mlp) {
            mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
            blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                          mlp_y[t][p]);
            launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
            z = mlp_y[t][p];
          } else {
            blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                          tmp_g);
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            launch_fused_tanh_res_g0_rmsnorm_primal<T>(
                ctx, g_in.data(), tmp_g.data(), P + mr.off_b, g0_view.data(), gs_ptr, ns_ptr,
                nullptr, cfg_.use_layer_norm ? g_prenorm[t].data() : nullptr, g_post[t].data(),
                B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post[0], W_qk, qk_mat);
          launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, q0.data(), k0.data());
        } else {
          blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
        }
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
            v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
        if (cfg_.use_layer_norm) {
          launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(),
                                   B_c * ne, d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                              a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        da_in[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
        d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
        da_after_attn[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post[t], W_qk, qk_mat);
          launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_mat[d_idx].data(),
                             dk_mat[d_idx].data());
        } else {
          blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                        dq_mat[d_idx], inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                        dk_mat[d_idx]);
        }
        blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                      dq_mat[d_idx], inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                      dv_mat[d_idx]);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
            dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
            da_after_attn[d_idx].data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, da_after_attn[d_idx],
                      ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1), T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        launch_fused_tanh_res_g0_rmsnorm_primal<T>(
            ctx, da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
            nullptr, da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
    g_final = g_post[L - 1];
    a_cur_view = a_cur;
  }

  // Active-state orbitals, low-rank Slater LU+inv (or JetTape reuse!), and Three-Term Jastrows
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur =
      need_any_vjp ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : DeviceMatrixView<T>{};
  DeviceMatrixView<T> da_cur =
      need_any_vjp ? make_device_arena_matrix<T>(arena, B_c * ne, d_a) : DeviceMatrixView<T>{};
  if (need_any_vjp) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));
  }

  // Shared KFAC `A(g_post[t])` & `col_mean(g_post[t])` carried across layers (eliminates 11
  // redundant `[d_g, d_g]` KFAC-A GEMMs/chunk across `orbital_1e`, `dense_steps`, `attn_l0`, `mlp`!).
  const bool share_kfac_g =
      (need_any_vjp && kfac_stats != nullptr && spring_buf.empty() && d_g > 0);
  T* A_next_g_post = share_kfac_g ? arena.alloc<T>(d_g * d_g) : nullptr;
  T* mean_next_g_post = share_kfac_g ? arena.alloc<T>(d_g) : nullptr;
  bool o1_partition_ok = (A_next_g_post != nullptr && n_ch > 0 && ne > 0);
  bool o1_all_bias = o1_partition_ok;
  if (o1_partition_ok) {
    std::size_t expected_off = 0;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const auto& o1_ref = lay_.orbital_1e[ch];
      if (ns == 0 || s0 != expected_off || o1_ref.blk_idx >= kfac_stats->num_blocks() ||
          !(*kfac_stats)[o1_ref.blk_idx].has_kronecker()) {
        o1_partition_ok = false;
        break;
      }
      if (!o1_ref.has_bias) o1_all_bias = false;
      expected_off += ns;
    }
    if (expected_off != ne) o1_partition_ok = false;
    if (!o1_partition_ok) o1_all_bias = false;
  }

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> g_ch_v, a_ch_v, o1_pre_env, olr_lin, env1_saved, envr_saved;
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = nullptr;
    const T* invT_ro = nullptr;
    const T* plr_ptr = nullptr;
    const double* signs_k = nullptr;
    const double* logdets_k = nullptr;
    double* det_weights = need_any_vjp ? arena.alloc<double>(M_mats) : nullptr;

    if (!reuse_sl) {
      checkpoint_stats_.refactored_matrices += M_mats;
      g_ch_v.resize(n_ch);
      a_ch_v.resize(n_ch);
      o1_pre_env.resize(n_ch);
      olr_lin.resize(n_ch);
      env1_saved.resize(n_ch);
      envr_saved.resize(n_ch);
      const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
      const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
      const bool single_state = (k_tot == K_det && k_start == 0);
      const bool fast_lr_fuse =
          single_state && (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
      const bool fast_1e_fuse =
          single_state && (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
      full_A = arena.alloc<T>(M_mats * ne * ne);
      T* plr_buf = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        if (rank > 0) {
          a_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          fir_slater::gather_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c, ne, ns, s0, d_a, a_cur_view.data(), a_ch_v[ch].data());
          olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          const auto& olr_ref = lay_.orbital_lr[ch];
          blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
                        olr_lin[ch]);
          if (iso_lr) envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          if (fast_lr_fuse) {
            fir_nbr::launch_fir_iso_env_plr_primal<T>(
                ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, 0, K_det, rank, mr,
                cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
                envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr_buf);
          } else {
            DeviceArenaScope er_tmp(arena);
            DeviceMatrixView<T> envr =
                iso_lr ? envr_saved[ch] : make_device_arena_matrix<T>(arena, B_c * ns, mr);
            fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                                 cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
            fir_slater::scatter_orb_env_slice_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr,
                    envr.data(), nullptr, plr_buf);
          }
        }

        g_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch_v[ch].data());
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        const auto& o1_ref = lay_.orbital_1e[ch];
        blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_env[ch]);
        if (iso_1e) env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        if (fast_1e_fuse) {
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, 0, K_det, rank, m1,
              cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
              o1_pre_env[ch].data(), plr_buf, v_act, o1_pre_env[ch].data(),
              env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
        } else {
          DeviceArenaScope e1_tmp(arena);
          DeviceMatrixView<T> env1 =
              iso_1e ? env1_saved[ch] : make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                               cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(),
                  o1_pre_env[ch].data(), full_A);
        }
      }

      if (!fast_1e_fuse && rank > 0) {
        fir_slater::assemble_lowrank_A_kernel<T>
            <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, K_det, ne, rank, plr_buf, v_act, full_A);
      }

      double* signs_k_buf = arena.alloc<double>(M_mats);
      double* logdets_k_buf = arena.alloc<double>(M_mats);
      if (need_any_vjp) {
        fir_slater::launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_mats, ne, full_A, signs_k_buf,
                                                       logdets_k_buf);
      } else {
        fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k_buf,
                                                  logdets_k_buf, nullptr);
      }
      signs_k = signs_k_buf;
      logdets_k = logdets_k_buf;
      plr_ptr = plr_buf;
    } else {
      signs_k = tape_.signs_k.data() + offset * K_det;
      logdets_k = tape_.logdets_k.data() + offset * K_det;
      invT_ro = tape_.ainv.data() + offset * K_det * ne * ne;
      plr_ptr = (rank > 0) ? (tape_.plr.data() + offset * K_det * ne * rank) : nullptr;
    }

    // Three-term Jastrows (forward + VJP + KFAC)
    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
    if (j_simple != nullptr) {
      const T* simple_w = has_caller_spring ? nullptr : d_weights_c;
      fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(
          ctx, arena, B_c, B_total, jp, P, d_R_c, j_simple, need_any_vjp, simple_w, eff_grad_acc,
          spring_buf, kfac_stats);
    }

    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    fir_jas::FirNjVjpCache<T> nj_cache{};
    if (lay_.nj.enabled) {
      nj_cache = fir_jas::launch_fir_nj_csr_forward_for_vjp<T>(
          ctx, arena, g, cfg_, lay_, P, d_R_c, pair_f_jas_u, g_final, slater_weights, j_neural);
    }

    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    fir_jas::FirRegVjpCache<T> reg_cache{};
    if (lay_.reg.enabled) {
      reg_cache = fir_jas::launch_fir_reg_forward_for_vjp<T>(
          ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(), g_final, a_cur_view, j_reg);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c,
            d_log_abs_c, det_weights);

    if (!need_any_vjp) return;

    if (lay_.nj.enabled) {
      fir_jas::launch_fir_nj_csr_vjp_kfac<T>(ctx, arena, g, B_total, cfg_, lay_, P, g_final,
                                             nj_cache, dg_cur, eff_grad_acc, spring_buf, kfac_stats,
                                             linear_walker_weights);
    }
    if (lay_.reg.enabled) {
      fir_jas::launch_fir_reg_vjp_kfac<T>(ctx, arena, B_c, B_total, ne, cfg_, lay_, P,
                                          d_spins_.data(), g_final, a_cur_view, reg_cache,
                                          slater_weights, dg_cur, da_cur, eff_grad_acc, spring_buf,
                                          kfac_stats, linear_walker_weights);
    }

    // Slater `dP`, `lowrank_v` VJP — ZERO `dA` allocation!
    if (!reuse_sl) {
      fir_slater::launch_fir_scale_invT_inplace<T>(ctx, B_c, K_det, ne, det_weights, slater_weights,
                                                   full_A);
    }
    const T* inv_for_vjp = reuse_sl ? invT_ro : full_A;
    const double* dw_for_vjp = reuse_sl ? det_weights : nullptr;
    const T* sw_for_vjp = reuse_sl ? slater_weights : nullptr;

    T* dP = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
    if (rank > 0) {
      fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, K_det, ne, rank, inv_for_vjp,
                                                     dw_for_vjp, sw_for_vjp, v_act, dP);
      DeviceArenaScope dv_scope(arena);
      const std::size_t rn = rank * ne;
      T* dV_act = arena.alloc<T>(M_mats * rn);
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr_ptr,
          rank, static_cast<long long>(ne * rank), inv_for_vjp, ne,
          static_cast<long long>(ne * ne), T(0), dV_act, ne, static_cast<long long>(rn), M_mats);
      if (reuse_sl) {
        scale_dV_by_weights_kernel<T>
            <<<static_cast<unsigned int>((M_mats * rn + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, K_det, rn, det_weights, slater_weights, dV_act);
      }
      const std::size_t sz_v = k_tot * rn;
      const T* dV_commit = dV_act;
      if (lay_.num_states > 1) {
        T* dV_full = arena.alloc<T>(B_c * sz_v);
        fir_slater::scatter_active_dV_kernel<T>
            <<<static_cast<unsigned int>((B_c * sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, k_tot, k_start, K_det, rn, dV_act, dV_full);
        dV_commit = dV_full;
      }
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_commit, lay_.off_lowrank_v,
                                               sz_v, linear_walker_weights, eff_grad_acc,
                                               spring_buf, kfac_stats, lay_.blk_lowrank_v);
    }

    // Orbital & Envelope VJPs (`orbital_1e`, `envelope_1e`, `orbital_lr`, `envelope_lr`)
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceArenaScope ch_scope(arena);
      const auto& o1_ref = lay_.orbital_1e[ch];
      DeviceMatrixView<T> g_ch_cur{};
      DeviceMatrixView<T> o1_pre_cur{};
      const T* env1_ptr = nullptr;
      if (reuse_sl) {
        g_ch_cur = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch_cur.data());
        o1_pre_cur = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        blas::gemm<T>(ctx, g_ch_cur, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                      o1_pre_cur);
        if (o1_ref.has_bias) {
          add_bias_rows_inplace_kernel<T>
              <<<static_cast<unsigned int>((o1_pre_cur.size() + 255) / 256), 256, 0,
                 ctx.stream()>>>(B_c * ns, m1, P + o1_ref.off_b, o1_pre_cur.data());
        }
        env1_ptr = tape_.has_env1 ? (tape_.env1[ch].data() + offset * ns * m1) : nullptr;
      } else {
        g_ch_cur = g_ch_v[ch];
        o1_pre_cur = o1_pre_env[ch];
        env1_ptr = env1_saved[ch].empty() ? nullptr : env1_saved[ch].data();
      }

      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      fir_slater::launch_fir_gather_dorb_from_invT<T>(
          ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, ne, inv_for_vjp, dw_for_vjp, sw_for_vjp,
          dY1.data());
      fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_1e_spec, ch,
                                        cfg_.envelope_cutoff, P, d_ae, d_r_ae, o1_pre_cur, dY1,
                                        dX1, eff_grad_acc, spring_buf, kfac_stats,
                                        linear_walker_weights, env1_ptr);
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      T* o1_a_tmp = o1_partition_ok ? arena.alloc<T>(d_g * d_g) : nullptr;
      T* o1_m_tmp = o1_all_bias ? arena.alloc<T>(d_g) : nullptr;
      fir_linear_vjp_fast<T>(
          ctx, arena, B_c, B_total, ns, g_ch_cur, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
          dX1, dg_ch,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + o1_ref.off_w, d_g, m1)
                       : DeviceMatrixView<T>{},
          (eff_grad_acc && o1_ref.has_bias) ? (eff_grad_acc + o1_ref.off_b) : nullptr, true, false,
          kfac_stats, o1_ref.blk_idx, o1_ref.has_bias, spring_buf, o1_ref.off_w,
          o1_ref.has_bias ? o1_ref.off_b : 0, linear_walker_weights, nullptr, nullptr, nullptr, {},
          o1_a_tmp, o1_m_tmp, nullptr, nullptr);
      if (o1_partition_ok) {
        const T w_ch = static_cast<T>(static_cast<double>(ns) / static_cast<double>(ne));
        accum_scaled_vec_kernel<T>
            <<<static_cast<unsigned int>((d_g * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                d_g * d_g, w_ch, o1_a_tmp, A_next_g_post, ch > 0);
        if (o1_all_bias) {
          accum_scaled_vec_kernel<T>
              <<<static_cast<unsigned int>((d_g + 255) / 256), 256, 0, ctx.stream()>>>(
                  d_g, w_ch, o1_m_tmp, mean_next_g_post, ch > 0);
        }
      }
      fir_slater::scatter_add_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

      if (rank > 0) {
        const auto& olr_ref = lay_.orbital_lr[ch];
        DeviceMatrixView<T> a_ch_cur{};
        DeviceMatrixView<T> olr_lin_cur{};
        const T* envr_ptr = nullptr;
        if (reuse_sl) {
          a_ch_cur = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          fir_slater::gather_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((a_ch_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_a, a_cur_view.data(), a_ch_cur.data());
          olr_lin_cur = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch_cur, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
                        olr_lin_cur);
          envr_ptr = tape_.has_env_lr ? (tape_.env_lr[ch].data() + offset * ns * mr) : nullptr;
        } else {
          a_ch_cur = a_ch_v[ch];
          olr_lin_cur = olr_lin[ch];
          envr_ptr = envr_saved[ch].empty() ? nullptr : envr_saved[ch].data();
        }
        DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_slater::launch_fir_gather_dorb_from_invT<T>(
            ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, nullptr, nullptr, dYr.data());
        fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_lr_spec, ch,
                                          cfg_.envelope_cutoff, P, d_ae, d_r_ae, olr_lin_cur, dYr,
                                          dXr, eff_grad_acc, spring_buf, kfac_stats,
                                          linear_walker_weights, envr_ptr);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ns, a_ch_cur, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
            dXr, da_ch,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + olr_ref.off_w, d_a, mr)
                         : DeviceMatrixView<T>{},
            nullptr, true, false, kfac_stats, olr_ref.blk_idx, false, spring_buf, olr_ref.off_w, 0,
            linear_walker_weights);
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
    }
  }

  // Precompute shared KFAC `pair_f_gram = (2 / (B_total * m_rep_ee)) * P_u^T @ P_u` ONCE!
  T* pair_f_gram = nullptr;
  if (kfac_stats != nullptr && B_total > 0 && g.E_u_total > 0) {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    pair_f_gram = arena.alloc<T>(fir_math::kPairFeatDim * fir_math::kPairFeatDim);
    const T scale = static_cast<T>(2.0 / static_cast<double>(B_total * lay_.m_rep_ee));
    ConstDeviceMatrixView<T> Pu(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim);
    fir_splitk_nt_gemm<T>(
        ctx, arena, Pu, Pu,
        DeviceMatrixView<T>(pair_f_gram, fir_math::kPairFeatDim, fir_math::kPairFeatDim), scale,
        false, nullptr);
  }

  // Reverse-mode Backbone VJP + KFAC
  bool have_A_next_g_post = o1_partition_ok;
  bool have_mean_next_g_post = o1_all_bias;
  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  T* dB_dir_tmp = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    ConstDeviceMatrixView<T> g_post_t =
        reuse_bb ? ConstDeviceMatrixView<T>(tape_.layers[t].post.data() + offset * ne * d_g,
                                            B_c * ne, d_g)
                 : ConstDeviceMatrixView<T>(g_post[t]);

    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];
      DeviceArenaScope att_scope(arena);

      ConstDeviceMatrixView<T> da_in_d{};
      ConstDeviceMatrixView<T> da_pre_d{};
      ConstDeviceMatrixView<T> after_attn_d{};
      const T* dq_ptr = nullptr;
      const T* dk_ptr = nullptr;
      const T* dv_ptr = nullptr;
      const T* as_ptr = nullptr;
      const T* ae_ptr = nullptr;

      if (reuse_bb) {
        da_in_d = ConstDeviceMatrixView<T>(tape_.a_post[rev_d].data() + offset * ne * d_a,
                                           B_c * ne, d_a);
        da_pre_d = cfg_.use_layer_norm
                       ? ConstDeviceMatrixView<T>(
                             tape_.da_prenorm[rev_d].data() + offset * ne * d_a, B_c * ne, d_a)
                       : ConstDeviceMatrixView<T>(
                             tape_.a_post[1 + rev_d].data() + offset * ne * d_a, B_c * ne, d_a);
        DeviceMatrixView<T> dq_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> dk_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> dv_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        T* as_buf = arena.alloc<T>(B_c * ne * H);
        T* ae_buf = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
        DeviceMatrixView<T> aa_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post_t, W_qk, qk_mat);
          launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_buf.data(),
                             dk_buf.data());
        } else {
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_buf,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_buf);
        }
        blas::gemm<T>(ctx, da_in_d, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_buf,
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_buf);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(aa_buf.data(), da_in_d.data(),
                                            aa_buf.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H, true, dq_buf.data(),
            dk_buf.data(), dv_buf.data(), B_u_all, c_val_ee_u, aa_buf.data(), as_buf, ae_buf,
            nullptr);
        after_attn_d = aa_buf;
        dq_ptr = dq_buf.data();
        dk_ptr = dk_buf.data();
        dv_ptr = dv_buf.data();
        as_ptr = as_buf;
        ae_ptr = ae_buf;
      } else {
        da_in_d = da_in[rev_d];
        da_pre_d = da_prenorm[rev_d];
        after_attn_d = da_after_attn[rev_d];
        dq_ptr = dq_mat[rev_d].data();
        dk_ptr = dk_mat[rev_d].data();
        dv_ptr = dv_mat[rev_d].data();
        as_ptr = d_alpha_self[rev_d];
        ae_ptr = d_alpha_edge[rev_d];
      }

      launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
          ctx, arena, B_c, B_total, ne, d_a, da_pre_d.data(), P,
          cfg_.use_layer_norm ? &lay_.dense_norm_a[rev_d] : nullptr, da_cur.data(), nullptr,
          after_attn_d.data(), nullptr, nullptr, dz_a.data(), da_tmp.data(), nullptr, eff_grad_acc,
          spring_buf, kfac_stats, linear_walker_weights);
      std::swap(da_cur, da_tmp);

      // `dense_mlp[rev_d]/w_ga` (`has_bias = true`, `off_b = dm.off_b_a`) & `w_aa` (`has_bias = false`)
      // Share `A(g_post_t)` (already precomputed!), `G(dz_a)`, and weighted `dz_a_w`!
      const bool dm_ga_kron = (kfac_stats != nullptr && spring_buf.empty() &&
                               dm.w_ga.blk_idx < kfac_stats->num_blocks() &&
                               (*kfac_stats)[dm.w_ga.blk_idx].has_kronecker());
      const bool share_g_dza = (dm_ga_kron && dm.w_aa.blk_idx < kfac_stats->num_blocks() &&
                                (*kfac_stats)[dm.w_aa.blk_idx].has_kronecker());
      T* G_dza_buf = share_g_dza ? arena.alloc<T>(d_a * d_a) : nullptr;
      const bool share_dza_w =
          (spring_buf.empty() && eff_grad_acc != nullptr && linear_walker_weights != nullptr);
      T* dza_w_buf = share_dza_w ? arena.alloc<T>(B_c * ne * d_a) : nullptr;
      const bool save_a_from_dm =
          (!have_A_next_g_post && A_next_g_post != nullptr && dm_ga_kron);
      fir_linear_vjp_fast<T>(
          ctx, arena, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
          dz_a, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_ga.off_w, d_g, d_a)
                       : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + dm.off_b_a) : nullptr, true, true, kfac_stats,
          dm.w_ga.blk_idx, true, spring_buf, dm.w_ga.off_w, dm.off_b_a, linear_walker_weights,
          have_A_next_g_post ? A_next_g_post : nullptr,
          have_mean_next_g_post ? mean_next_g_post : nullptr, nullptr, {},
          save_a_from_dm ? A_next_g_post : nullptr, nullptr, G_dza_buf, dza_w_buf);
      if (save_a_from_dm) have_A_next_g_post = true;
      fir_linear_vjp_fast<T>(
          ctx, arena, B_c, B_total, ne, after_attn_d,
          ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), dz_a, da_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_aa.off_w, d_a, d_a)
                       : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, dm.w_aa.blk_idx, false, spring_buf, dm.w_aa.off_w, 0,
          linear_walker_weights, nullptr, nullptr, G_dza_buf,
          dza_w_buf ? ConstDeviceMatrixView<T>(dza_w_buf, B_c * ne, d_a)
                    : ConstDeviceMatrixView<T>{});

      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H, dq_ptr, dk_ptr,
          dv_ptr, da_cur.data(), as_ptr, ae_ptr, nullptr, dQ_tmp.data(), dK_tmp.data(),
          dV_tmp.data(), dB_dir_tmp);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, da.pair_w, pair_f_ee_u, pair_f_gram,
            dB_dir_tmp, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
      }

      if (spring_buf.empty() && d_qk > 0 && d_a > 0) {
        const bool share_g_dq = (kfac_stats != nullptr &&
                                 da.q_w.blk_idx < kfac_stats->num_blocks() &&
                                 (*kfac_stats)[da.q_w.blk_idx].has_kronecker() &&
                                 da.q_w_a.blk_idx < kfac_stats->num_blocks() &&
                                 (*kfac_stats)[da.q_w_a.blk_idx].has_kronecker());
        T* G_dq_buf = share_g_dq ? arena.alloc<T>(d_qk * d_qk) : nullptr;
        const bool share_dq_w = (eff_grad_acc != nullptr && linear_walker_weights != nullptr);
        T* dq_w_buf = share_dq_w ? arena.alloc<T>(B_c * ne * d_qk) : nullptr;
        fir_attn_qkv_vjp_fused<T>(
            ctx, arena, B_c, B_total, ne, g_post_t, P, da.q_w, da.k_w, da.v_w, dQ_tmp, dK_tmp,
            dV_tmp, dg_cur, eff_grad_acc, kfac_stats, linear_walker_weights,
            have_A_next_g_post ? A_next_g_post : nullptr, G_dq_buf, dq_w_buf);
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ne, da_in_d,
            ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
            linear_walker_weights, nullptr, nullptr, G_dq_buf,
            dq_w_buf ? ConstDeviceMatrixView<T>(dq_w_buf, B_c * ne, d_qk)
                     : ConstDeviceMatrixView<T>{});
      } else {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
            dQ_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w.off_w, d_g, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w.blk_idx, false, spring_buf, da.q_w.off_w, 0,
            linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in_d, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
            dQ_tmp, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
            linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
            dK_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.k_w.off_w, d_g, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.k_w.blk_idx, false, spring_buf, da.k_w.off_w, 0,
            linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
            dV_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w.off_w, d_g, d_a)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.v_w.blk_idx, false, spring_buf, da.v_w.off_w, 0,
            linear_walker_weights);
      }
    } else if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      DeviceArenaScope att0_scope(arena);
      const T* q0_ptr = nullptr;
      const T* k0_ptr = nullptr;
      const T* v0_ptr = nullptr;
      const T* a0_pre_ptr = nullptr;
      const T* as0_ptr = nullptr;
      const T* ae0_ptr = nullptr;
      if (reuse_bb) {
        DeviceMatrixView<T> q0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> k0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> v0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        T* as0_buf = arena.alloc<T>(B_c * ne * H);
        T* ae0_buf = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
        DeviceMatrixView<T> a0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post_t, W_qk, qk_mat);
          launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, q0_buf.data(),
                             k0_buf.data());
        } else {
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0_buf,
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0_buf);
        }
        blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0_buf);
        fir_attn::launch_fir_attn_primal_csr<T>(
            ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0_buf.data(),
            k0_buf.data(), v0_buf.data(), B_u_all, c_val_ee_u, a0_buf.data(), as0_buf, ae0_buf,
            nullptr);
        q0_ptr = q0_buf.data();
        k0_ptr = k0_buf.data();
        v0_ptr = v0_buf.data();
        a0_pre_ptr = a0_buf.data();
        as0_ptr = as0_buf;
        ae0_ptr = ae0_buf;
      } else {
        q0_ptr = q0.data();
        k0_ptr = k0.data();
        v0_ptr = v0.data();
        a0_pre_ptr = a0_prenorm.data();
        as0_ptr = alpha_self0;
        ae0_ptr = alpha_edge0;
      }

      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
            ctx, arena, B_c, B_total, ne, d_a, a0_pre_ptr, P, &lay_.norm_a0, da_cur.data(),
            nullptr, nullptr, nullptr, nullptr, nullptr, da_tmp.data(), nullptr, eff_grad_acc,
            spring_buf, kfac_stats, linear_walker_weights);
        da_pre = da_tmp;
      }
      fir_attn::launch_fir_attn_vjp_csr<T>(
          ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0_ptr, k0_ptr, v0_ptr,
          da_pre.data(), as0_ptr, ae0_ptr, nullptr, dQ_tmp.data(), dK_tmp.data(), dV_tmp.data(),
          dB_dir_tmp);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, a0.pair_w, pair_f_ee_u, pair_f_gram,
            dB_dir_tmp, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
      }

      if (spring_buf.empty() && d_qk > 0 && d_a > 0) {
        fir_attn_qkv_vjp_fused<T>(
            ctx, arena, B_c, B_total, ne, g_post_t, P, a0.q_w, a0.k_w, a0.v_w, dQ_tmp, dK_tmp,
            dV_tmp, dg_cur, eff_grad_acc, kfac_stats, linear_walker_weights,
            have_A_next_g_post ? A_next_g_post : nullptr, nullptr, nullptr);
      } else {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk),
            dQ_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.q_w.off_w, d_g, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, a0.q_w.blk_idx, false, spring_buf, a0.q_w.off_w, 0,
            linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
            dK_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.k_w.off_w, d_g, d_qk)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, a0.k_w.blk_idx, false, spring_buf, a0.k_w.off_w, 0,
            linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
            dV_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.v_w.off_w, d_g, d_a)
                         : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, a0.v_w.blk_idx, false, spring_buf, a0.v_w.off_w, 0,
            linear_walker_weights);
      }
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) {
      have_A_next_g_post = false;
      have_mean_next_g_post = false;
      continue;
    }

    ConstDeviceMatrixView<T> g_in_mat =
        (t == 0) ? g0_view
                 : (reuse_bb ? ConstDeviceMatrixView<T>(
                                   tape_.layers[t - 1].post.data() + offset * ne * d_g, B_c * ne,
                                   d_g)
                             : ConstDeviceMatrixView<T>(g_post[t - 1]));
    const T* g_pre_ptr =
        cfg_.use_layer_norm
            ? (reuse_bb ? (tape_.layers[t].pre.data() + offset * ne * d_g) : g_prenorm[t].data())
            : g_post_t.data();

    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
        ctx, arena, B_c, B_total, ne, d_g, g_pre_ptr, P,
        cfg_.use_layer_norm ? &lay_.norm_g[t] : nullptr, dg_cur.data(), nullptr, g_in_mat.data(),
        g0_view.data(), gs_ptr, dz.data(), dg_in.data(), (t > 0) ? dg0.data() : nullptr,
        eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);

    if (t > 0) {
      T* dg0_scale_b = arena.alloc<T>(B_c * d_g);
      launch_g0_scale_per_walker_grad<T>(ctx, B_c, ne, d_g, dg_in.data(), g0_view.data(),
                                         dg0_scale_b);
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dg0_scale_b,
                                               lay_.g0_scale[t - 1].off, d_g, linear_walker_weights,
                                               eff_grad_acc, spring_buf, kfac_stats,
                                               lay_.g0_scale[t - 1].blk_idx);
    }

    // Recompute hidden MLP post-tanh activations on-the-fly when reusing JetTape (~3 ms, saves 36% tape VRAM!).
    std::vector<DeviceMatrixView<T>> recomputed_hid;
    if (reuse_bb && n_mlp > 1) {
      recomputed_hid.resize(n_mlp - 1);
      ConstDeviceMatrixView<T> z_rec = g_in_mat;
      for (std::size_t p = 0; p + 1 < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        recomputed_hid[p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z_rec, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                      recomputed_hid[p]);
        launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, recomputed_hid[p].data());
        z_rec = recomputed_hid[p];
      }
    }

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      ConstDeviceMatrixView<T> X_p =
          (p == 0) ? g_in_mat
                   : (reuse_bb ? ConstDeviceMatrixView<T>(recomputed_hid[p - 1])
                               : ConstDeviceMatrixView<T>(mlp_y[t][p - 1]));
      DeviceMatrixView<T> dW_p =
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + mr.off_w, mr.in_dim, mr.out_dim)
                       : DeviceMatrixView<T>{};
      T* db_p = eff_grad_acc ? (eff_grad_acc + mr.off_b) : nullptr;
      if (p == 0) {
        const bool save_for_prev =
            (t > 0 && A_next_g_post != nullptr && mr.in_dim == d_g &&
             mr.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[mr.blk_idx].has_kronecker());
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ne, X_p,
            ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dg_in, dW_p, db_p,
            true, true, kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w, mr.off_b,
            linear_walker_weights, nullptr, nullptr, nullptr, {},
            save_for_prev ? A_next_g_post : nullptr, save_for_prev ? mean_next_g_post : nullptr,
            nullptr, nullptr);
        have_A_next_g_post = save_for_prev;
        have_mean_next_g_post = save_for_prev;
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ne, X_p,
            ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dx, dW_p, db_p,
            true, false, kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w, mr.off_b,
            linear_walker_weights);
        launch_tanh_vjp_inplace<T>(ctx, X_p.data(), dx.data(), dx.size());
        dz = dx;
      }
    }
    std::swap(dg_cur, dg_in);
  }

  add_vec_inplace_kernel<T>
      <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
          dg0.size(), dg_cur.data(), dg0.data());

  // `layers/embed` VJP + KFAC (sparse when `en_cutoff > 0`, dense otherwise)
  {
    DeviceArenaScope emb_vjp_scope(arena);
    if (g.has_en_cutoff) {
      if (reuse_bb) {
        f_en_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
        if (g.E_en_total > 0) {
          fir_nbr::eval_en_feat_csr_kernel<T>
              <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                  g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                  static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr,
                  g.en_edge_bi, g.en_col_idx, f_en_val, nullptr, nullptr);
        }
      }
      fir_nbr::launch_sparse_embed_vjp_kfac<T>(ctx, B_c, B_total, g, d_atom, lay_.feat_spec.d1_in,
                                               d_g, lay_.embed, d_spins_.data(), f_en_val, dg0,
                                               eff_grad_acc, spring_buf, kfac_stats,
                                               linear_walker_weights);
    } else {
      if (reuse_bb) {
        feat_dense = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
        fir_nbr::build_dense_1e_feat_primal_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat_dense.data());
      }
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, feat_dense,
          ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg0, DeviceMatrixView<T>{},
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.embed.off_w, d_in, d_g)
                       : DeviceMatrixView<T>{},
          nullptr, true, false, kfac_stats, lay_.embed.blk_idx, false, spring_buf, lay_.embed.off_w,
          0, linear_walker_weights);
    }
  }

  if (has_caller_spring) {
    if (kfac_stats != nullptr) {
      detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, spring_buf, *kfac_stats);
    }
    if (d_grad_params_acc != nullptr) {
      const T* w_ptr = (d_weights_c != nullptr) ? d_weights_c : ctx.ones_ptr<T>(B_c);
      blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), spring_buf.data(),
                    spring_buf.ld(), w_ptr, T(1), d_grad_params_acc);
    }
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                      std::size_t B,
                                                      const T* d_R,
                                                      const T* d_walker_weights,
                                                      T* d_grad_params_out,
                                                      DeviceMatrixView<T> d_spring_O_out,
                                                      DeviceKfacStats<T>* kfac_stats,
                                                      T* d_sign_out,
                                                      T* d_log_abs_out) const {
  ctx.bind_device();
  if (B == 0) {
    if (d_grad_params_out != nullptr && num_params_ > 0) {
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
    }
    if (kfac_stats != nullptr) {
      if (kfac_stats->empty()) kfac_stats->init(blocks_);
      kfac_stats->zero_async(ctx);
    }
    return;
  }

  maybe_release_idle_caches(ctx, 4ULL << 30);
  const TapeLevel reuse_level = matches_tape(ctx, B, d_R);
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    if (kfac_stats->empty()) kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }

  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const bool reuse_bb = (reuse_level == TapeLevel::kBackbone || reuse_level == TapeLevel::kFull);
  const unsigned mode = this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out, reuse_bb);

  const std::size_t base_cap = (this->vjp_chunk_size() > 0) ? this->vjp_chunk_size() : 256;
  const std::size_t auto_cap =
      std::is_same_v<T, float>
          ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
          : ((ne >= 200) ? 32 : ((ne >= 100) ? 64 : ((ne >= 80) ? 128 : base_cap)));
  std::size_t chunk = std::min(base_cap, auto_cap);

  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  const std::size_t vb = this->walker_bytes_[this->Vjp][mode];
  if (vb > 0 && capture == cudaStreamCaptureStatusNone) {
    const std::size_t avail = ctx.free_and_total_vram().first + ctx.arena().reusable_bytes();
    const std::size_t safe_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail / 3) : (avail / 3);
    chunk = std::min(chunk, std::max<std::size_t>(1, safe_budget / vb));
  }

  std::size_t csr_end = 0;
  bool use_cached_csr = false;
  if (reuse_level != TapeLevel::kNone && tape_.has_csr && !tape_.csr_chunks.empty() && vb > 0 &&
      capture == cudaStreamCaptureStatusNone) {
    std::size_t pos = 0;
    for (std::size_t ci = 0; ci < tape_.csr_chunks.size(); ++ci) {
      const auto& ck = tape_.csr_chunks[ci];
      // Avoid CUDA 12.1 cuBLAS FP32 SIMT cliff at M=N=256, K=B_c*ne==7680 (10x slower!).
      if (std::is_same_v<T, float> && ck.B_c * ne == 7680) break;
      if (ck.b0 != pos || ck.B_c == 0 || ck.B_c > chunk || pos + ck.B_c > B) break;
      pos += ck.B_c;
      if (pos == B) {
        csr_end = ci + 1;
        use_cached_csr = true;
        break;
      }
    }
  }

  if (use_cached_csr) {
    // Cached CSR partitions bypass walker_chunks. Report the actual maximum,
    // including when the previous call used a different VJP cap.
    std::size_t largest = 0;
    for (std::size_t ci = 0; ci < csr_end; ++ci) {
      const auto& ck = tape_.csr_chunks[ci];
      const std::size_t b0 = ck.b0;
      const std::size_t B_c = ck.B_c;
      largest = std::max(largest, B_c);
      DeviceMatrixView<T> o_slice =
          d_spring_O_out.empty()
              ? DeviceMatrixView<T>{}
              : DeviceMatrixView<T>(d_spring_O_out.row_ptr(b0), B_c, num_params_,
                                    d_spring_O_out.ld());
      eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D,
                            d_walker_weights ? (d_walker_weights + b0) : nullptr, d_grad_params_out,
                            (b0 == 0), o_slice, kfac_stats,
                            d_sign_out ? (d_sign_out + b0) : nullptr,
                            d_log_abs_out ? (d_log_abs_out + b0) : nullptr, reuse_level, b0, &ck);
    }
    this->last_chunks_[this->Vjp] = largest;
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (chunk > 1 && std::min(B, chunk) * ne == 7680) {
      chunk = std::max<std::size_t>(1, std::min(B, chunk) / 2);
    }
  }

  this->walker_chunks(ctx, B, chunk, this->Vjp, mode, [&](std::size_t b0, std::size_t B_c) {
    DeviceMatrixView<T> o_slice =
        d_spring_O_out.empty()
            ? DeviceMatrixView<T>{}
            : DeviceMatrixView<T>(d_spring_O_out.row_ptr(b0), B_c, num_params_,
                                  d_spring_O_out.ld());
    eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D,
                          d_walker_weights ? (d_walker_weights + b0) : nullptr, d_grad_params_out,
                          (b0 == 0), o_slice, kfac_stats, d_sign_out ? (d_sign_out + b0) : nullptr,
                          d_log_abs_out ? (d_log_abs_out + b0) : nullptr, reuse_level, b0, nullptr);
  });
}

// =============================================================================
// 5. On-GPU Hartree-Fock Orbital-MSE Pretraining Loss & Gradient
// =============================================================================

template <typename T>
double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                          std::size_t B_c,
                                                          std::size_t B_total,
                                                          const T* d_R_c,
                                                          const T* d_target_alpha_c,
                                                          const T* d_target_beta_c,
                                                          T* d_grad_params_acc) const {
  if (B_c == 0) return 0.0;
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
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);

  const bool probe_wc =
      (this->walker_bytes_[this->Pretrain][need_grad ? 1u : 0u] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_,
      cfg_.ee_cutoff, cfg_.en_cutoff, lay_.effective_jastrow_cutoff, /*need_sep_jas=*/false, d_R_c,
      d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u =
      (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0,
           ctx.stream()>>>(g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(),
                           g.ee_upair_w, g.ee_upair_ab, pair_f_ee_u, nullptr, c_val_ee_u);
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* f_en_val = (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
  DeviceMatrixView<T> feat_dense =
      g.has_en_cutoff ? DeviceMatrixView<T>{} : make_device_arena_matrix<T>(arena, B_c * ne, d_in);
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  if (g.has_en_cutoff) {
    if (g.E_en_total > 0) {
      fir_nbr::eval_en_feat_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_edge_bi,
              g.en_col_idx, f_en_val, nullptr, nullptr);
    }
    fir_nbr::sparse_embed_primal_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr, g.en_col_idx,
            f_en_val, P + lay_.embed.off_w, g0.data());
  } else {
    fir_nbr::build_dense_1e_feat_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
            d_R_c, d_atoms_.data(), d_spins_.data(), z_ptr, feat_dense.data());
    blas::gemm<T>(ctx, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }

  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> da_after_attn(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize((n_mlp > 1) ? (n_mlp - 1) : 0);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        if (p + 1 < n_mlp) {
          mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                        mlp_y[t][p]);
          launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                        tmp_g);
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          launch_fused_tanh_res_g0_rmsnorm_primal<T>(
              ctx, g_in.data(), tmp_g.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, nullptr,
              cfg_.use_layer_norm ? g_prenorm[t].data() : nullptr, g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0,
                    inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(), k0.data(),
          v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0, alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(),
                                 B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(),
                                            a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                            ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      da_in[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(),
                                          a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      da_after_attn[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk),
                    dq_mat[d_idx], inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
                    dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
                    dv_mat[d_idx]);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(),
                                          a_cur.size() * sizeof(T), cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
      fir_attn::launch_fir_attn_primal_csr<T>(
          ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
          dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all, c_val_ee_u,
          da_after_attn[d_idx].data(), d_alpha_self[d_idx], d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a),
                    tmp_a, T(1), T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      launch_fused_tanh_res_g0_rmsnorm_primal<T>(
          ctx, da_after_attn[d_idx].data(), tmp_a.data(), P + dm.off_b_a, nullptr, nullptr, ns_a,
          nullptr, da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_all = B_c * k_tot;
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_pre_env(n_ch), olr_lin(n_ch);
  std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
  const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
  const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
  const bool fast_lr_fuse = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool fast_1e_fuse = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  T* full_A = arena.alloc<T>(M_all * ne * ne);
  T* plr = arena.alloc<T>(M_all * ne * rank);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      a_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
      olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      const auto& olr_ref = lay_.orbital_lr[ch];
      blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
                    olr_lin[ch]);
      if (iso_lr && need_grad) envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      if (fast_lr_fuse) {
        fir_nbr::launch_fir_iso_env_plr_primal<T>(
            ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, 0, k_tot, rank, mr,
            cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr);
      } else {
        DeviceArenaScope er_tmp(arena);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(),
                nullptr, plr);
      }

      g_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, g_final.data(), g_ch_v[ch].data());
      o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      const auto& o1_ref = lay_.orbital_1e[ch];
      blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
                    o1_pre_env[ch]);
      if (iso_1e && need_grad) env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      if (fast_1e_fuse) {
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, 0, k_tot, rank, m1,
            cfg_.envelope_cutoff, P, o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae,
            o1_pre_env[ch].data(), plr, P + lay_.off_lowrank_v, o1_pre_env[ch].data(),
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
      } else {
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch,
                                             cfg_.envelope_cutoff, P, d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(),
                full_A);
      }
    }

    if (!fast_1e_fuse) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_all * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne, rank, plr, P + lay_.off_lowrank_v, full_A);
    }
  }

  const double inv_denom =
      1.0 / static_cast<double>(B_total * lay_.num_states * cfg_.determinants * ne * ne);
  T* cot_A = need_grad ? arena.alloc<T>(M_all * ne * ne) : nullptr;
  double* d_loss_b = arena.alloc<double>(B_c);
  fir_slater::fir_orb_mse_loss_cot_warp_kernel<T>
      <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, lay_.num_states, cfg_.determinants, ne, sys_.n_alpha(), sys_.n_beta(), inv_denom,
          full_A, d_target_alpha_c, d_target_beta_c, cot_A, d_loss_b);

  if (need_grad) {
    DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

    {
      ScopedHighPrecisionMatmul hp_guard(ctx);
      T* dP = (rank > 0) ? arena.alloc<T>(M_all * ne * rank) : nullptr;
      if (rank > 0) {
        fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, k_tot, ne, rank, cot_A, nullptr,
                                                       nullptr, P + lay_.off_lowrank_v, dP);

        const std::size_t sz_v = k_tot * rank * ne;
        T* dV_b = arena.alloc<T>(B_c * sz_v);
        blas::gemm_strided_batched<T>(
            ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr, rank,
            static_cast<long long>(ne * rank), cot_A, ne, static_cast<long long>(ne * ne), T(0),
            dV_b, ne, static_cast<long long>(rank * ne), M_all);
        detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v,
                                                 nullptr, d_grad_params_acc, {}, nullptr,
                                                 lay_.blk_lowrank_v);
      }

      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        DeviceArenaScope ch_scope(arena);
        DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_slater::launch_fir_gather_dorb_from_invT<T>(ctx, B_c, ne, ns, s0, k_tot, 0, k_tot, ne,
                                                        cot_A, nullptr, nullptr, dY1.data());
        fir_nbr::eval_fir_envelope_vjp<T>(
            ctx, arena, B_c, B_total, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff, P, d_ae,
            d_r_ae, o1_pre_env[ch], dY1, dX1, d_grad_params_acc, {}, nullptr, nullptr,
            env1_saved[ch].empty() ? nullptr : env1_saved[ch].data());
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        const auto& o1_ref = lay_.orbital_1e[ch];
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1),
            dX1, dg_ch, DeviceMatrixView<T>(d_grad_params_acc + o1_ref.off_w, d_g, m1),
            o1_ref.has_bias ? (d_grad_params_acc + o1_ref.off_b) : nullptr, true, false, nullptr,
            o1_ref.blk_idx, o1_ref.has_bias, {}, o1_ref.off_w, o1_ref.has_bias ? o1_ref.off_b : 0,
            nullptr);
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

        if (rank > 0) {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(ctx, B_c, ne, ns, s0, k_tot, 0, k_tot,
                                                          rank, dP, nullptr, nullptr, dYr.data());
          fir_nbr::eval_fir_envelope_vjp<T>(
              ctx, arena, B_c, B_total, ne, s0, lay_.env_lr_spec, ch, cfg_.envelope_cutoff, P, d_ae,
              d_r_ae, olr_lin[ch], dYr, dXr, d_grad_params_acc, {}, nullptr, nullptr,
              envr_saved[ch].empty() ? nullptr : envr_saved[ch].data());
          DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          const auto& olr_ref = lay_.orbital_lr[ch];
          detail::linear_vjp_chunked<T>(
              ctx, B_c, B_total, ns, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr),
              dXr, da_ch, DeviceMatrixView<T>(d_grad_params_acc + olr_ref.off_w, d_a, mr), nullptr,
              true, false, nullptr, olr_ref.blk_idx, false, {}, olr_ref.off_w, 0, nullptr);
          fir_slater::scatter_add_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
        }
      }
    }

    DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
    DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    T* dB_dir_tmp = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;

    std::size_t rev_d = n_dense;
    for (std::size_t t = L; t-- > 0;) {
      if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
        --rev_d;
        const auto& da = lay_.dense_attn[rev_d];
        const auto& dm = lay_.dense_mlp[rev_d];

        launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
            ctx, arena, B_c, B_total, ne, d_a, da_prenorm[rev_d].data(), P,
            cfg_.use_layer_norm ? &lay_.dense_norm_a[rev_d] : nullptr, da_cur.data(), nullptr,
            da_after_attn[rev_d].data(), nullptr, nullptr, dz_a.data(), da_tmp.data(), nullptr,
            d_grad_params_acc, {}, nullptr, nullptr);
        std::swap(da_cur, da_tmp);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a),
            dz_a, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + dm.w_ga.off_w, d_g, d_a),
            d_grad_params_acc + dm.off_b_a, true, true, nullptr, dm.w_ga.blk_idx, true, {},
            dm.w_ga.off_w, dm.off_b_a, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_after_attn[rev_d],
            ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), dz_a, da_cur,
            DeviceMatrixView<T>(d_grad_params_acc + dm.w_aa.off_w, d_a, d_a), nullptr, true, true,
            nullptr, dm.w_aa.blk_idx, false, {}, dm.w_aa.off_w, 0, nullptr);

        fir_attn::launch_fir_attn_vjp_csr<T>(
            ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
            dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(), da_cur.data(),
            d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr, dQ_tmp.data(), dK_tmp.data(),
            dV_tmp.data(), dB_dir_tmp);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, da.pair_w, pair_f_ee_u, nullptr, dB_dir_tmp,
            d_grad_params_acc, {}, nullptr, nullptr);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk),
            dQ_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.q_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, da.q_w.blk_idx, false, {}, da.q_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in[rev_d],
            ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp, da_cur,
            DeviceMatrixView<T>(d_grad_params_acc + da.q_w_a.off_w, d_a, d_qk), nullptr, true, true,
            nullptr, da.q_w_a.blk_idx, false, {}, da.q_w_a.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk),
            dK_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.k_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, da.k_w.blk_idx, false, {}, da.k_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a),
            dV_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + da.v_w.off_w, d_g, d_a),
            nullptr, true, true, nullptr, da.v_w.blk_idx, false, {}, da.v_w.off_w, 0, nullptr);
      } else if (t == 0) {
        DeviceMatrixView<T> da_pre = da_cur;
        if (cfg_.use_layer_norm) {
          launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
              ctx, arena, B_c, B_total, ne, d_a, a0_prenorm.data(), P, &lay_.norm_a0, da_cur.data(),
              nullptr, nullptr, nullptr, nullptr, nullptr, da_tmp.data(), nullptr,
              d_grad_params_acc, {}, nullptr, nullptr);
          da_pre = da_tmp;
        }
        const auto& a0 = lay_.attn_l0;
        fir_attn::launch_fir_attn_vjp_csr<T>(
            ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(), k0.data(),
            v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr, dQ_tmp.data(),
            dK_tmp.data(), dV_tmp.data(), dB_dir_tmp);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(
            ctx, arena, g, B_total, lay_.m_rep_ee, H, a0.pair_w, pair_f_ee_u, nullptr, dB_dir_tmp,
            d_grad_params_acc, {}, nullptr, nullptr);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk),
            dQ_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.q_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, a0.q_w.blk_idx, false, {}, a0.q_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk),
            dK_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.k_w.off_w, d_g, d_qk),
            nullptr, true, true, nullptr, a0.k_w.blk_idx, false, {}, a0.k_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a),
            dV_tmp, dg_cur, DeviceMatrixView<T>(d_grad_params_acc + a0.v_w.off_w, d_g, d_a),
            nullptr, true, true, nullptr, a0.v_w.blk_idx, false, {}, a0.v_w.off_w, 0, nullptr);
      }

      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0) continue;

      ConstDeviceMatrixView<T> g_in_mat = (t == 0) ? g0 : g_post[t - 1];
      DeviceArenaScope mlp_vjp_scope(arena);
      DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
      launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
          ctx, arena, B_c, B_total, ne, d_g,
          cfg_.use_layer_norm ? g_prenorm[t].data() : g_post[t].data(), P,
          cfg_.use_layer_norm ? &lay_.norm_g[t] : nullptr, dg_cur.data(), nullptr, g_in_mat.data(),
          g0.data(), gs_ptr, dz.data(), dg_in.data(), (t > 0) ? dg0.data() : nullptr,
          d_grad_params_acc, {}, nullptr, nullptr);

      if (t > 0) {
        T* dg0_scale_b = arena.alloc<T>(B_c * d_g);
        launch_g0_scale_per_walker_grad<T>(ctx, B_c, ne, d_g, dg_in.data(), g0.data(), dg0_scale_b);
        detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dg0_scale_b,
                                                 lay_.g0_scale[t - 1].off, d_g, nullptr,
                                                 d_grad_params_acc, {}, nullptr,
                                                 lay_.g0_scale[t - 1].blk_idx);
      }

      for (std::size_t p = n_mlp; p-- > 0;) {
        const auto& mr = lay_.mlp[t][p];
        ConstDeviceMatrixView<T> X_p =
            (p == 0) ? g_in_mat : ConstDeviceMatrixView<T>(mlp_y[t][p - 1]);
        DeviceMatrixView<T> dW_p(d_grad_params_acc + mr.off_w, mr.in_dim, mr.out_dim);
        T* db_p = d_grad_params_acc + mr.off_b;
        if (p == 0) {
          detail::linear_vjp_chunked<T>(
              ctx, B_c, B_total, ne, X_p,
              ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dg_in, dW_p, db_p,
              true, true, nullptr, mr.blk_idx, true, {}, mr.off_w, mr.off_b, nullptr);
        } else {
          DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
          detail::linear_vjp_chunked<T>(
              ctx, B_c, B_total, ne, X_p,
              ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dx, dW_p, db_p,
              true, false, nullptr, mr.blk_idx, true, {}, mr.off_w, mr.off_b, nullptr);
          launch_tanh_vjp_inplace<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.size());
          dz = dx;
        }
      }
      std::swap(dg_cur, dg_in);
    }

    add_vec_inplace_kernel<T>
        <<<static_cast<unsigned int>((dg0.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            dg0.size(), dg_cur.data(), dg0.data());

    if (g.has_en_cutoff) {
      fir_nbr::launch_sparse_embed_vjp_kfac<T>(ctx, B_c, B_total, g, d_atom, lay_.feat_spec.d1_in,
                                               d_g, lay_.embed, d_spins_.data(), f_en_val, dg0,
                                               d_grad_params_acc, {}, nullptr, nullptr);
    } else {
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, feat_dense,
          ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg0, DeviceMatrixView<T>{},
          DeviceMatrixView<T>(d_grad_params_acc + lay_.embed.off_w, d_in, d_g), nullptr, true,
          false, nullptr, lay_.embed.blk_idx, false, {}, lay_.embed.off_w, 0, nullptr);
    }
  }

  std::vector<double> h_loss(B_c, 0.0);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_loss.data(), d_loss_b, B_c * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double sum_loss = 0.0;
  for (double v : h_loss) sum_loss += v;
  return sum_loss;
}

template <typename T>
double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          const T* d_target_alpha,
                                                          const T* d_target_beta,
                                                          T* d_grad_params_out) const {
  ctx.bind_device();
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0) return 0.0;

  maybe_release_idle_caches(ctx, 6ULL << 30);

  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t n_alpha = sys_.n_alpha();
  const std::size_t n_beta = sys_.n_beta();
  const std::size_t s_a = lay_.num_states * n_alpha * n_alpha;
  const std::size_t s_b = lay_.num_states * n_beta * n_beta;
  const unsigned mode = d_grad_params_out ? 1u : 0u;

  const std::size_t base_cap = (this->vjp_chunk_size() > 0) ? this->vjp_chunk_size() : 256;
  const std::size_t auto_cap =
      std::is_same_v<T, float>
          ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
          : ((ne >= 200) ? 32 : ((ne >= 100) ? 64 : ((ne >= 80) ? 128 : base_cap)));
  std::size_t chunk = std::min(base_cap, auto_cap);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  const std::size_t pb = this->walker_bytes_[this->Pretrain][mode];
  if (pb > 0 && capture == cudaStreamCaptureStatusNone) {
    const std::size_t avail = ctx.free_and_total_vram().first + ctx.arena().reusable_bytes();
    const std::size_t safe_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail / 3) : (avail / 3);
    chunk = std::min(chunk, std::max<std::size_t>(1, safe_budget / pb));
  }
  if constexpr (std::is_same_v<T, float>) {
    if (chunk > 1 && std::min(B, chunk) * ne == 7680) {
      chunk = std::max<std::size_t>(1, std::min(B, chunk) / 2);
    }
  }

  double total_loss = 0.0;
  this->walker_chunks(ctx, B, chunk, this->Pretrain, mode,
                      [&](std::size_t b0, std::size_t B_c) {
                        const T* ta_c =
                            (d_target_alpha != nullptr) ? (d_target_alpha + b0 * s_a) : nullptr;
                        const T* tb_c =
                            (d_target_beta != nullptr) ? (d_target_beta + b0 * s_b) : nullptr;
                        total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c,
                                                                   tb_c, d_grad_params_out);
                      });
  return total_loss;
}

// =============================================================================
// Explicit Instantiations (`float` and `double`)
// =============================================================================

template class GpuFirNodusFormer<float>;
template class GpuFirNodusFormer<double>;

}  // namespace ferminet::cuda
