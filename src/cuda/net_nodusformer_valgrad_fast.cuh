#pragma once

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/net/pair_damping.hpp"
#include "ferminet/net/pair_rbf.hpp"
#include "src/cuda/net_common.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <type_traits>
#include <vector>

namespace ferminet::cuda::nf_valgrad_fast {

// =============================================================================
// Lightweight Env-Gated Substage Profiler (Zero Overhead When Disabled)
// =============================================================================

inline bool profile_vg_enabled() noexcept {
  static const bool enabled = []() {
    const char* env = std::getenv("FERMINET_PROF_VG");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
  }();
  return enabled;
}

// Optional A/B switch: `FERMINET_VG_ENV_TILE=2|4` selects 2-row vs 4-row tiling in `5a2/5a3`.
template <typename T>
inline int vg_env_tile_rows() noexcept {
  static const int tile = []() {
    const char* env = std::getenv("FERMINET_VG_ENV_TILE");
    if (env != nullptr && env[0] == '2')
      return 2;
    if (env != nullptr && env[0] == '4')
      return 4;
    return 4;
  }();
  return tile;
}

struct VgStageProfiler {
  bool active = false;
  cudaStream_t stream = nullptr;
  struct Mark {
    const char* name;
    CudaEventHandle ev;
  };
  std::vector<Mark> marks;

  explicit VgStageProfiler(CudaContext& ctx) : active(profile_vg_enabled()), stream(ctx.stream()) {
    if (active) {
      cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
        active = false;
      }
    }
    if (active) {
      marks.reserve(40);
      mark("start");
    }
  }

  ~VgStageProfiler() noexcept {
    if (!active || std::uncaught_exceptions() != 0)
      return;
    try {
      if (marks.size() >= 2) {
        marks.back().ev.synchronize();
        const float total_ms = marks.back().ev.elapsed_ms(marks.front().ev);
        std::printf("[VG-PROF] total = %.3f ms\n", total_ms);
        for (std::size_t i = 1; i < marks.size(); ++i) {
          const float dt = marks[i].ev.elapsed_ms(marks[i - 1].ev);
          const double pct = (total_ms > 0.0f) ? (100.0 * dt / total_ms) : 0.0;
          std::printf("  %-34s %8.3f ms (%5.1f%%)\n", marks[i].name, dt, pct);
        }
        std::fflush(stdout);
      }
    } catch (...) {
    }
  }

  void mark(const char* name) {
    if (!active)
      return;
    CudaEventHandle ev(0);
    ev.record(stream);
    marks.push_back(Mark{name, std::move(ev)});
  }
};

namespace detail_vg {

constexpr unsigned int kFullMask = 0xffffffffu;
constexpr double kRmsNormEps = 1e-5;
constexpr std::size_t kNumRbfPerSpin = net::kNfNumRbfPerSpin;
constexpr std::size_t kPairFeatDim = net::kNfPairFeatDim;

template <typename T>
__device__ __forceinline__ T vg_fma(T a, T b, T c) {
  if constexpr (std::is_same_v<T, float>)
    return fmaf(a, b, c);
  else
    return fma(a, b, c);
}

template <typename T>
__device__ __forceinline__ T vg_exp(T x) {
  if constexpr (std::is_same_v<T, float>)
    return expf(x);
  else
    return exp(x);
}

template <typename T>
__device__ __forceinline__ T vg_tanh(T x) {
  if constexpr (std::is_same_v<T, float>)
    return tanhf(x);
  else
    return tanh(x);
}

template <typename T>
__device__ __forceinline__ T vg_sqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return sqrtf(x);
  else
    return sqrt(x);
}

template <typename T>
__device__ __forceinline__ T vg_rsqrt(T x) {
  if constexpr (std::is_same_v<T, float>)
    return rsqrtf(x);
  else
    return rsqrt(x);
}

template <typename T>
__device__ __forceinline__ T vg_fabs(T x) {
  if constexpr (std::is_same_v<T, float>)
    return fabsf(x);
  else
    return fabs(x);
}

template <typename T>
__device__ __forceinline__ T vg_log(T x) {
  if constexpr (std::is_same_v<T, float>)
    return logf(x);
  else
    return log(x);
}

template <typename T>
__device__ __forceinline__ T vg_log1p(T x) {
  if constexpr (std::is_same_v<T, float>)
    return log1pf(x);
  else
    return log1p(x);
}

template <typename T>
__device__ __forceinline__ T vg_ldg(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <typename T>
__device__ __forceinline__ void vg_stcs(T* ptr, T val) {
#if defined(__CUDA_ARCH__)
  __stcs(ptr, val);
#else
  *ptr = val;
#endif
}

template <typename T>
__device__ __forceinline__ T vg_ldcs(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldcs(ptr);
#else
  return *ptr;
#endif
}

template <typename T>
__device__ __forceinline__ T vg_warp_sum(T val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(kFullMask, val, off);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T vg_warp_max(T val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const T o = __shfl_xor_sync(kFullMask, val, off);
    if (o > val)
      val = o;
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T vg_halfwarp_sum(T val, unsigned int hw_mask) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    val += __shfl_xor_sync(hw_mask, val, off);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ void vg_atomic_add(T* addr, T val) {
  if constexpr (std::is_same_v<T, float>) {
    atomicAdd(addr, val);
  } else {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 600)
    atomicAdd(addr, val);
#else
    unsigned long long int* a = reinterpret_cast<unsigned long long int*>(addr);
    unsigned long long int old = *a, assumed;
    do {
      assumed = old;
      old = atomicCAS(a, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
  }
}

__device__ __forceinline__ unsigned int upair_row_start_u32(unsigned int i, unsigned int ne) {
  return (i * (2u * ne - 1u - i)) >> 1;
}

template <typename T, bool CoreRbf = false>
__device__ __forceinline__ void vg_eval_rbf_single(int k, T u, T& val, T& d1) {
  net::eval_rbf_single_hd<T, CoreRbf>(k, u, val, &d1, nullptr);
}

template <typename T>
__device__ __forceinline__ void vg_rescale_s_ds(T r, T& s, T& ds) {
  constexpr T kThresh = std::is_same_v<T, float> ? static_cast<T>(0.18) : static_cast<T>(1e-4);
  if (r < kThresh) {
    s = static_cast<T>(1.0 / 11.0);
    s = static_cast<T>(-1.0 / 10.0) + r * s;
    s = static_cast<T>(1.0 / 9.0) + r * s;
    s = static_cast<T>(-1.0 / 8.0) + r * s;
    s = static_cast<T>(1.0 / 7.0) + r * s;
    s = static_cast<T>(-1.0 / 6.0) + r * s;
    s = static_cast<T>(1.0 / 5.0) + r * s;
    s = static_cast<T>(-1.0 / 4.0) + r * s;
    s = static_cast<T>(1.0 / 3.0) + r * s;
    s = static_cast<T>(-1.0 / 2.0) + r * s;
    s = T(1) + r * s;

    ds = static_cast<T>(10.0 / 11.0);
    ds = static_cast<T>(-9.0 / 10.0) + r * ds;
    ds = static_cast<T>(8.0 / 9.0) + r * ds;
    ds = static_cast<T>(-7.0 / 8.0) + r * ds;
    ds = static_cast<T>(6.0 / 7.0) + r * ds;
    ds = static_cast<T>(-5.0 / 6.0) + r * ds;
    ds = static_cast<T>(4.0 / 5.0) + r * ds;
    ds = static_cast<T>(-3.0 / 4.0) + r * ds;
    ds = static_cast<T>(2.0 / 3.0) + r * ds;
    ds = static_cast<T>(-1.0 / 2.0) + r * ds;
  } else {
    const T lp = vg_log1p(r);
    const T inv_r = T(1) / r;
    const T inv_1pr = T(1) / (T(1) + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
  }
}

template <int Tag, typename T, typename KernelFn>
inline bool configure_vg_smem(CudaContext& ctx, KernelFn kernel, std::size_t smem_bytes) {
  (void)Tag;
  const bool need_max_shared = (smem_bytes >= 16384u) || (smem_bytes + 256u > ctx.props().shared_mem_per_block);
  return configure_kernel_smem(ctx, kernel, smem_bytes, need_max_shared);
}

// =============================================================================
// 1. Lean First-Order-Only OBC 1e Feature & Zero-`sqrtf` SMEM Unordered-Pair RBF Kernels
// =============================================================================

template <typename T>
__global__ void build_1e_feat_valgrad_obc_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 detail::GpuFeatureParams fp,
                                                 const T* __restrict__ d_R,
                                                 const T* __restrict__ d_atoms,
                                                 const T* __restrict__ d_spins,
                                                 T* __restrict__ feat_out,
                                                 T* __restrict__ d_ae_out,
                                                 T* __restrict__ d_r_ae_out) {
  const unsigned int atom_slots = (na > 0) ? static_cast<unsigned int>(na) : 1u;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * atom_slots)
    return;

  const unsigned int ne_u = static_cast<unsigned int>(ne);
  const std::size_t bi = idx / atom_slots;
  const unsigned int I = static_cast<unsigned int>(idx % atom_slots);
  const std::size_t atom_dim = fp.zora_features ? 8 : 4;
  const std::size_t d1 = atom_dim * na;
  const std::size_t d_in = d1 + 1;

  if (I == 0u) {
    feat_out[bi * d_in + d1] = d_spins[bi % ne_u];
  }
  if (na == 0)
    return;

  const T* ri = d_R + bi * 3;
  const T* aI = d_atoms + static_cast<std::size_t>(I) * 3;
  const T u0 = ri[0] - aI[0];
  const T u1 = ri[1] - aI[1];
  const T u2 = ri[2] - aI[2];
  const T r = vg_sqrt(u0 * u0 + u1 * u1 + u2 * u2);

  d_ae_out[idx * 3 + 0] = u0;
  d_ae_out[idx * 3 + 1] = u1;
  d_ae_out[idx * 3 + 2] = u2;
  d_r_ae_out[idx] = r;

  T* dst = feat_out + bi * d_in + static_cast<std::size_t>(I) * atom_dim;
  if (!fp.rescale_inputs) {
    dst[0] = r;
    dst[1] = u0;
    dst[2] = u1;
    dst[3] = u2;
  } else {
    T s = T(0), ds = T(0);
    vg_rescale_s_ds<T>(r, s, ds);
    dst[0] = vg_log1p(r);
    dst[1] = u0 * s;
    dst[2] = u1 * s;
    dst[3] = u2 * s;
  }
  if (fp.zora_features) {
    const T z_s = (I < static_cast<unsigned int>(fp.z_scale_len) && fp.d_z_scale != nullptr)
                      ? static_cast<T>(fp.d_z_scale[I])
                      : T(1);
    const T g_z = z_s / (T(1) + z_s * r);
    dst[4] = vg_log1p(z_s * r);
    dst[5] = u0 * g_z;
    dst[6] = u1 * g_z;
    dst[7] = u2 * g_z;
  }
}

// Zero-`sqrtf`, SMEM-cached unordered-pair RBF builder (`16` threads per pair = 100% active lanes!).
// Replaces 32x redundant `unpack_upair_dev` `sqrtf` calls and 50% idle threads!
template <typename T, bool WriteD1 = true, bool CoreRbf = false>
__global__ __launch_bounds__(256) void valgrad_build_upair_rbf_smem_kernel(std::size_t B_c,
                                                                           unsigned int ne,
                                                                           unsigned int n_upairs,
                                                                           const T* __restrict__ d_R,
                                                                           const T* __restrict__ d_spins,
                                                                           T* __restrict__ pair_f_u_out,
                                                                           T* __restrict__ pair_d1_u_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_c)
    return;
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int D = 3u * ne;

  extern __shared__ unsigned char smem_raw[];
  T* s_R = reinterpret_cast<T*>(smem_raw);
  T* s_spins = s_R + D;

  const T* R_b = d_R + b * D;
  for (unsigned int d = tid; d < D; d += 256u)
    s_R[d] = R_b[d];
  for (unsigned int i = tid; i < ne; i += 256u)
    s_spins[i] = d_spins[i];
  __syncthreads();

  const unsigned int hw = tid >> 4;  // 0..15
  const unsigned int k = tid & 15u;  // 0..15 (exact RBF index!)
  const unsigned int pb = static_cast<unsigned int>(blockIdx.x);
  const unsigned int n_pb = static_cast<unsigned int>(gridDim.x);
  const std::size_t base_up = b * static_cast<std::size_t>(n_upairs);

  // Boustrophedon (snake) row assignment balances triangular work across all 16 half-warps (~1.03x max/avg!).
  const unsigned int group_id = pb * 16u + hw;
  const unsigned int group_stride = n_pb * 16u;
  for (unsigned int iter = 0u;; ++iter) {
    const unsigned int base_i = iter * group_stride;
    if (base_i + 1u >= ne)
      break;
    const unsigned int i = (iter & 1u) ? (base_i + (group_stride - 1u - group_id)) : (base_i + group_id);
    if (i + 1u >= ne)
      continue;
    const unsigned int row0 = upair_row_start_u32(i, ne);
    const T rix = s_R[i * 3u + 0u];
    const T riy = s_R[i * 3u + 1u];
    const T riz = s_R[i * 3u + 2u];
    const T sp_i = s_spins[i];
    for (unsigned int j = i + 1u; j < ne; ++j) {
      const std::size_t up_tot = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
      const T vx = s_R[j * 3u + 0u] - rix;
      const T vy = s_R[j * 3u + 1u] - riy;
      const T vz = s_R[j * 3u + 2u] - riz;
      const T u = vx * vx + vy * vy + vz * vz;
      T val = T(0), d1 = T(0);
      vg_eval_rbf_single<T, CoreRbf>(static_cast<int>(k), u, val, d1);
      const bool same = (sp_i * s_spins[j] > T(0));
      T* pf = pair_f_u_out + up_tot * kPairFeatDim;
      pf[same ? k : (k + 16u)] = val;
      pf[same ? (k + 16u) : k] = T(0);
      if constexpr (WriteD1) {
        pair_d1_u_out[up_tot * kNumRbfPerSpin + k] = d1;
      }
    }
  }
}

// =============================================================================
// 2. Zero-Spill (`STACK: 0`) Vectorized Activation & RMSNorm Forward/Backward
// =============================================================================

template <typename T, int kC>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_spec_warp_kernel(const T* __restrict__ x_in,
                                                                                  const T* __restrict__ z_lin,
                                                                                  std::size_t z_ld,
                                                                                  const T* __restrict__ z_bias,
                                                                                  const T* __restrict__ g0,
                                                                                  const T* __restrict__ g0_scale,
                                                                                  const T* __restrict__ norm_scale,
                                                                                  T* __restrict__ tanh_out,
                                                                                  T* __restrict__ prenorm_out,
                                                                                  T* __restrict__ out,
                                                                                  std::size_t rows) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (row >= rows)
    return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);
  const std::size_t zbase = row * z_ld;
  T pre_reg[kItems];
  T ms = T(0);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T th = vg_tanh(z_lin[zbase + c] + vg_ldg(z_bias + c));
    if (tanh_out != nullptr)
      tanh_out[base + c] = th;
    T pre = x_in[base + c] + th;
    if (g0_scale != nullptr && g0 != nullptr) {
      pre = vg_fma(vg_ldg(g0_scale + c), g0[base + c], pre);
    }
    if (prenorm_out != nullptr)
      prenorm_out[base + c] = pre;
    pre_reg[k] = pre;
    if (norm_scale == nullptr) {
      out[base + c] = pre;
    } else {
      ms = vg_fma(pre, pre, ms);
    }
  }
  if (norm_scale == nullptr)
    return;

  constexpr T kInvC = T(1) / static_cast<T>(kC);
  const T s = vg_rsqrt(vg_warp_sum<T>(ms) * kInvC + static_cast<T>(kRmsNormEps));
#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    out[base + c] = vg_ldg(norm_scale + c) * pre_reg[k] * s;
  }
}

template <typename T>
__global__ __launch_bounds__(128) void fused_tanh_res_g0_rmsnorm_strided_warp_kernel(const T* __restrict__ x_in,
                                                                                     const T* __restrict__ z_lin,
                                                                                     std::size_t z_ld,
                                                                                     const T* __restrict__ z_bias,
                                                                                     const T* __restrict__ g0,
                                                                                     const T* __restrict__ g0_scale,
                                                                                     const T* __restrict__ norm_scale,
                                                                                     T* __restrict__ tanh_out,
                                                                                     T* __restrict__ prenorm_out,
                                                                                     T* __restrict__ out,
                                                                                     std::size_t rows,
                                                                                     std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= rows || C == 0)
    return;

  const std::size_t base = row * C;
  const std::size_t zbase = row * z_ld;
  T ms = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T th = vg_tanh(z_lin[zbase + c] + vg_ldg(z_bias + c));
    if (tanh_out != nullptr)
      tanh_out[base + c] = th;
    T pre = x_in[base + c] + th;
    if (g0_scale != nullptr && g0 != nullptr) {
      pre = vg_fma(vg_ldg(g0_scale + c), g0[base + c], pre);
    }
    if (prenorm_out != nullptr)
      prenorm_out[base + c] = pre;
    if (norm_scale == nullptr) {
      out[base + c] = pre;
    } else {
      if (prenorm_out == nullptr)
        out[base + c] = pre;
      ms = vg_fma(pre, pre, ms);
    }
  }
  if (norm_scale == nullptr)
    return;
  const T s = vg_rsqrt(vg_warp_sum<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T pre = (prenorm_out != nullptr) ? prenorm_out[base + c] : out[base + c];
    out[base + c] = vg_ldg(norm_scale + c) * pre * s;
  }
}

template <typename T>
inline void launch_fused_tanh_res_g0_rmsnorm(CudaContext& ctx,
                                             const T* x_in,
                                             const T* z_lin,
                                             std::size_t z_ld,
                                             const T* z_bias,
                                             const T* g0,
                                             const T* g0_scale,
                                             const T* norm_scale,
                                             T* tanh_out,
                                             T* prenorm_out,
                                             T* out,
                                             std::size_t rows,
                                             std::size_t C) {
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256) {
    fused_tanh_res_g0_rmsnorm_spec_warp_kernel<T, 256><<<blks, 128, 0, ctx.stream()>>>(
        x_in, z_lin, z_ld, z_bias, g0, g0_scale, norm_scale, tanh_out, prenorm_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64) {
    fused_tanh_res_g0_rmsnorm_spec_warp_kernel<T, 64><<<blks, 128, 0, ctx.stream()>>>(
        x_in, z_lin, z_ld, z_bias, g0, g0_scale, norm_scale, tanh_out, prenorm_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128) {
    fused_tanh_res_g0_rmsnorm_spec_warp_kernel<T, 128><<<blks, 128, 0, ctx.stream()>>>(
        x_in, z_lin, z_ld, z_bias, g0, g0_scale, norm_scale, tanh_out, prenorm_out, out, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fused_tanh_res_g0_rmsnorm_strided_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(
        x_in, z_lin, z_ld, z_bias, g0, g0_scale, norm_scale, tanh_out, prenorm_out, out, rows, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T, int kC>
__global__ __launch_bounds__(128) void fused_rmsnorm_g0_tanh_vjp_spec_warp_kernel(const T* __restrict__ prenorm,
                                                                                  const T* __restrict__ norm_scale,
                                                                                  const T* __restrict__ dy_in,
                                                                                  const T* __restrict__ g0_scale,
                                                                                  T* __restrict__ dg0_acc,
                                                                                  bool init_dg0_acc,
                                                                                  bool add_dg0_to_dx,
                                                                                  const T* __restrict__ tanh_y,
                                                                                  T* __restrict__ dx_out,
                                                                                  T* __restrict__ dz_out,
                                                                                  std::size_t dz_ld,
                                                                                  std::size_t rows) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
  if (row >= rows)
    return;

  constexpr int kItems = kC / 32;
  const std::size_t base = row * static_cast<std::size_t>(kC);
  const std::size_t dz_base = row * dz_ld;

  if (norm_scale == nullptr) {
#pragma unroll
    for (int k = 0; k < kItems; ++k) {
      const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
      const T dx = dy_in[base + c];
      if (g0_scale != nullptr && dg0_acc != nullptr) {
        dg0_acc[base + c] =
            init_dg0_acc ? (dx * vg_ldg(g0_scale + c)) : vg_fma(dx, vg_ldg(g0_scale + c), dg0_acc[base + c]);
      }
      if (dx_out != nullptr) {
        dx_out[base + c] = add_dg0_to_dx ? (dx + dg0_acc[base + c]) : dx;
      }
      if (dz_out != nullptr && tanh_y != nullptr) {
        const T y = tanh_y[base + c];
        dz_out[dz_base + c] = dx * (T(1) - y * y);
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
    const T ds = dy_in[base + c] * vg_ldg(norm_scale + c);
    xr[k] = xv;
    dysc[k] = ds;
    ms = vg_fma(xv, xv, ms);
    raw_dot = vg_fma(ds, xv, raw_dot);
  }
  const T s = vg_rsqrt(vg_warp_sum<T>(ms) * kInvC + static_cast<T>(kRmsNormEps));
  const T s2_coeff = (s * s) * (vg_warp_sum<T>(raw_dot) * kInvC);

#pragma unroll
  for (int k = 0; k < kItems; ++k) {
    const unsigned int c = static_cast<unsigned int>(k * 32) + lane;
    const T dx = s * vg_fma(-xr[k], s2_coeff, dysc[k]);
    if (g0_scale != nullptr && dg0_acc != nullptr) {
      dg0_acc[base + c] =
          init_dg0_acc ? (dx * vg_ldg(g0_scale + c)) : vg_fma(dx, vg_ldg(g0_scale + c), dg0_acc[base + c]);
    }
    if (dx_out != nullptr) {
      dx_out[base + c] = add_dg0_to_dx ? (dx + dg0_acc[base + c]) : dx;
    }
    if (dz_out != nullptr && tanh_y != nullptr) {
      const T y = tanh_y[base + c];
      dz_out[dz_base + c] = dx * (T(1) - y * y);
    }
  }
}

template <typename T>
__global__ __launch_bounds__(128) void fused_rmsnorm_g0_tanh_vjp_warp_kernel(const T* __restrict__ prenorm,
                                                                             const T* __restrict__ norm_scale,
                                                                             const T* __restrict__ dy_in,
                                                                             const T* __restrict__ g0_scale,
                                                                             T* __restrict__ dg0_acc,
                                                                             bool init_dg0_acc,
                                                                             bool add_dg0_to_dx,
                                                                             const T* __restrict__ tanh_y,
                                                                             T* __restrict__ dx_out,
                                                                             T* __restrict__ dz_out,
                                                                             std::size_t dz_ld,
                                                                             std::size_t rows,
                                                                             std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (row >= rows || C == 0)
    return;

  const std::size_t base = row * C;
  const std::size_t dz_base = row * dz_ld;

  if (norm_scale == nullptr) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T dx = dy_in[base + c];
      if (g0_scale != nullptr && dg0_acc != nullptr) {
        dg0_acc[base + c] =
            init_dg0_acc ? (dx * vg_ldg(g0_scale + c)) : vg_fma(dx, vg_ldg(g0_scale + c), dg0_acc[base + c]);
      }
      if (dx_out != nullptr) {
        dx_out[base + c] = add_dg0_to_dx ? (dx + dg0_acc[base + c]) : dx;
      }
      if (dz_out != nullptr && tanh_y != nullptr) {
        const T y = tanh_y[base + c];
        dz_out[dz_base + c] = dx * (T(1) - y * y);
      }
    }
    return;
  }

  const T inv_c = T(1) / static_cast<T>(C);
  T ms = T(0);
  T raw_dot = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T xv = prenorm[base + c];
    ms = vg_fma(xv, xv, ms);
    raw_dot = vg_fma(dy_in[base + c] * vg_ldg(norm_scale + c), xv, raw_dot);
  }
  const T s = vg_rsqrt(vg_warp_sum<T>(ms) * inv_c + static_cast<T>(kRmsNormEps));
  const T s2_coeff = (s * s) * (vg_warp_sum<T>(raw_dot) * inv_c);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T dx = s * vg_fma(-prenorm[base + c], s2_coeff, dy_in[base + c] * vg_ldg(norm_scale + c));
    if (g0_scale != nullptr && dg0_acc != nullptr) {
      dg0_acc[base + c] =
          init_dg0_acc ? (dx * vg_ldg(g0_scale + c)) : vg_fma(dx, vg_ldg(g0_scale + c), dg0_acc[base + c]);
    }
    if (dx_out != nullptr) {
      dx_out[base + c] = add_dg0_to_dx ? (dx + dg0_acc[base + c]) : dx;
    }
    if (dz_out != nullptr && tanh_y != nullptr) {
      const T y = tanh_y[base + c];
      dz_out[dz_base + c] = dx * (T(1) - y * y);
    }
  }
}

template <typename T>
inline void launch_fused_rmsnorm_g0_tanh_vjp(CudaContext& ctx,
                                             const T* prenorm,
                                             const T* norm_scale,
                                             const T* dy_in,
                                             const T* g0_scale,
                                             T* dg0_acc,
                                             bool init_dg0_acc,
                                             bool add_dg0_to_dx,
                                             const T* tanh_y,
                                             T* dx_out,
                                             T* dz_out,
                                             std::size_t dz_ld,
                                             std::size_t rows,
                                             std::size_t C) {
  const unsigned int blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  if (C == 256) {
    fused_rmsnorm_g0_tanh_vjp_spec_warp_kernel<T, 256>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, g0_scale, dg0_acc, init_dg0_acc, add_dg0_to_dx,
                                         tanh_y, dx_out, dz_out, dz_ld, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64) {
    fused_rmsnorm_g0_tanh_vjp_spec_warp_kernel<T, 64>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, g0_scale, dg0_acc, init_dg0_acc, add_dg0_to_dx,
                                         tanh_y, dx_out, dz_out, dz_ld, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 128) {
    fused_rmsnorm_g0_tanh_vjp_spec_warp_kernel<T, 128>
        <<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, g0_scale, dg0_acc, init_dg0_acc, add_dg0_to_dx,
                                         tanh_y, dx_out, dz_out, dz_ld, rows);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fused_rmsnorm_g0_tanh_vjp_warp_kernel<T><<<blks, 128, 0, ctx.stream()>>>(prenorm, norm_scale, dy_in, g0_scale,
                                                                             dg0_acc, init_dg0_acc, add_dg0_to_dx,
                                                                             tanh_y, dx_out, dz_out, dz_ld, rows, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// Vectorized 128-bit in-place `tanh(z + bias)` & `dz *= (1 - y^2)` kernels.
static __global__ __launch_bounds__(256) void valgrad_tanh_bias_f32x4_kernel(float* __restrict__ z,
                                                                             const float* __restrict__ bias,
                                                                             std::size_t rows,
                                                                             unsigned int C4) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= rows * C4)
    return;
  const unsigned int c4 = static_cast<unsigned int>(idx % C4);
  const float4 b = reinterpret_cast<const float4*>(bias)[c4];
  float4 v = reinterpret_cast<float4*>(z)[idx];
  v.x = tanhf(v.x + b.x);
  v.y = tanhf(v.y + b.y);
  v.z = tanhf(v.z + b.z);
  v.w = tanhf(v.w + b.w);
  reinterpret_cast<float4*>(z)[idx] = v;
}

static __global__ __launch_bounds__(256) void valgrad_tanh_bias_f64x2_kernel(double* __restrict__ z,
                                                                             const double* __restrict__ bias,
                                                                             std::size_t rows,
                                                                             unsigned int C2) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= rows * C2)
    return;
  const unsigned int c2 = static_cast<unsigned int>(idx % C2);
  const double2 b = reinterpret_cast<const double2*>(bias)[c2];
  double2 v = reinterpret_cast<double2*>(z)[idx];
  v.x = tanh(v.x + b.x);
  v.y = tanh(v.y + b.y);
  reinterpret_cast<double2*>(z)[idx] = v;
}

static __global__ __launch_bounds__(256) void valgrad_tanh_vjp_f32x4_kernel(const float* __restrict__ y,
                                                                            float* __restrict__ dz,
                                                                            std::size_t n4) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n4)
    return;
  const float4 yv = reinterpret_cast<const float4*>(y)[idx];
  float4 dv = reinterpret_cast<float4*>(dz)[idx];
  dv.x *= (1.0f - yv.x * yv.x);
  dv.y *= (1.0f - yv.y * yv.y);
  dv.z *= (1.0f - yv.z * yv.z);
  dv.w *= (1.0f - yv.w * yv.w);
  reinterpret_cast<float4*>(dz)[idx] = dv;
}

static __global__ __launch_bounds__(256) void valgrad_tanh_vjp_f64x2_kernel(const double* __restrict__ y,
                                                                            double* __restrict__ dz,
                                                                            std::size_t n2) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (idx >= n2)
    return;
  const double2 yv = reinterpret_cast<const double2*>(y)[idx];
  double2 dv = reinterpret_cast<double2*>(dz)[idx];
  dv.x *= (1.0 - yv.x * yv.x);
  dv.y *= (1.0 - yv.y * yv.y);
  reinterpret_cast<double2*>(dz)[idx] = dv;
}

template <typename T>
inline bool launch_tanh_bias_vec(CudaContext& ctx, T* z, const T* bias, std::size_t rows, std::size_t C) {
  if constexpr (std::is_same_v<T, float>) {
    if ((C & 3u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(z) | reinterpret_cast<std::uintptr_t>(bias)) & 15u) == 0u) {
      const std::size_t n4 = rows * (C >> 2);
      valgrad_tanh_bias_f32x4_kernel<<<static_cast<unsigned int>((n4 + 255) / 256), 256, 0, ctx.stream()>>>(
          z, bias, rows, static_cast<unsigned int>(C >> 2));
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    }
  } else {
    if ((C & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(z) | reinterpret_cast<std::uintptr_t>(bias)) & 15u) == 0u) {
      const std::size_t n2 = rows * (C >> 1);
      valgrad_tanh_bias_f64x2_kernel<<<static_cast<unsigned int>((n2 + 255) / 256), 256, 0, ctx.stream()>>>(
          z, bias, rows, static_cast<unsigned int>(C >> 1));
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    }
  }
  return false;
}

template <typename T>
inline bool launch_tanh_vjp_vec(CudaContext& ctx, const T* y, T* dz, std::size_t total) {
  if constexpr (std::is_same_v<T, float>) {
    if ((total & 3u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(dz)) & 15u) == 0u) {
      const std::size_t n4 = total >> 2;
      valgrad_tanh_vjp_f32x4_kernel<<<static_cast<unsigned int>((n4 + 255) / 256), 256, 0, ctx.stream()>>>(y, dz, n4);
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    }
  } else {
    if ((total & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(dz)) & 15u) == 0u) {
      const std::size_t n2 = total >> 1;
      valgrad_tanh_vjp_f64x2_kernel<<<static_cast<unsigned int>((n2 + 255) / 256), 256, 0, ctx.stream()>>>(y, dz, n2);
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    }
  }
  return false;
}

// =============================================================================
// 3. High-Occupancy 256-Thread Half-SMEM CTA-per-(b, h) Attention Forward & Backward
//    - Zero `unpack_upair_fast_dev` (`sqrtf`)!
//    - Zero 64-bit divisions!
//    - Backward overwrites `s_P` in-place with `s_dZ` and reuses `s_V/s_dO` for `s_Q/s_K`
//      => CUTS SMEM IN HALF (44.7 KB FP64 <= 48 KB default => 5x HIGHER OCCUPANCY!)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(256) void valgrad_attn_fwd_smem_kernel(std::size_t B_c,
                                                                    unsigned int ne,
                                                                    unsigned int H,
                                                                    unsigned int qk_dim,
                                                                    unsigned int v_dim,
                                                                    const T* __restrict__ Q,
                                                                    const T* __restrict__ K,
                                                                    const T* __restrict__ V,
                                                                    unsigned int q_stride,
                                                                    unsigned int k_stride,
                                                                    unsigned int v_stride,
                                                                    const T* __restrict__ b_u_all,
                                                                    unsigned int bias_ld,
                                                                    unsigned int bias_col0,
                                                                    bool bias_head_major,
                                                                    T* __restrict__ out,
                                                                    bool accum_out,
                                                                    T* __restrict__ probs_out) {
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const unsigned int h = static_cast<unsigned int>(bh % H);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const unsigned int LD = ne | 1u;
  const unsigned int n_upairs = (ne * (ne - 1u)) >> 1;
  const unsigned int h_col = bias_col0 + h;
  const unsigned int d_v = H * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_Q = reinterpret_cast<T*>(smem_raw);
  T* s_K = s_Q + ne * qk_dim;
  T* s_V = s_K + ne * qk_dim;
  T* s_P = s_V + ne * v_dim;

  const T* Q_b = Q + (b * ne) * q_stride + h * qk_dim;
  const T* K_b = K + (b * ne) * k_stride + h * qk_dim;
  const T* V_b = V + (b * ne) * v_stride + h * v_dim;

  for (unsigned int idx = tid; idx < ne * qk_dim; idx += 256u) {
    const unsigned int i = idx / qk_dim;
    const unsigned int m = idx % qk_dim;
    s_Q[idx] = Q_b[i * q_stride + m];
    s_K[idx] = K_b[i * k_stride + m];
  }
  for (unsigned int idx = tid; idx < ne * v_dim; idx += 256u) {
    const unsigned int i = idx / v_dim;
    const unsigned int d = idx % v_dim;
    s_V[idx] = V_b[i * v_stride + d];
  }

  // Load unordered-pair bias via row-loop (ZERO `sqrtf`, unit-stride coalesced when `bias_head_major`!).
  if (b_u_all != nullptr && n_upairs > 0u) {
    for (unsigned int i = tid; i < ne; i += 256u) {
      s_P[i * LD + i] = T(0);
    }
    if (bias_head_major) {
      const T* bu_b = b_u_all + (b * bias_ld + h_col) * static_cast<std::size_t>(n_upairs);
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 8u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          const T bv = bu_b[row0 + (j - i - 1u)];
          s_P[i * LD + j] = bv;
          s_P[j * LD + i] = bv;
        }
      }
    } else {
      const T* bu_b = b_u_all + (b * n_upairs) * bias_ld + h_col;
      for (unsigned int i = wid; i + 1u < ne; i += 8u) {
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          const T bv = bu_b[(row0 + (j - i - 1u)) * bias_ld];
          s_P[i * LD + j] = bv;
          s_P[j * LD + i] = bv;
        }
      }
    }
  } else {
    for (unsigned int idx = tid; idx < ne * LD; idx += 256u) {
      s_P[idx] = T(0);
    }
  }
  __syncthreads();

  T* p_bh = probs_out + bh * (static_cast<std::size_t>(ne) * ne);
  T* out_b = out + (b * ne) * d_v + h * v_dim;

  for (unsigned int i = wid; i < ne; i += 8u) {
    T q_reg[16];
    if (qk_dim == 8u) {
#pragma unroll
      for (unsigned int m = 0; m < 8u; ++m)
        q_reg[m] = s_Q[i * 8u + m];
    } else {
      for (unsigned int m = 0; m < qk_dim; ++m)
        q_reg[m] = s_Q[i * qk_dim + m];
    }

    T* p_sm = s_P + i * LD;
    T max_z = static_cast<T>(-INFINITY);
    if (qk_dim == 8u) {
      for (unsigned int j = lane; j < ne; j += 32u) {
        T z = p_sm[j];
        const T* kj = s_K + j * 8u;
#pragma unroll
        for (unsigned int m = 0; m < 8u; ++m)
          z = vg_fma(q_reg[m], kj[m], z);
        p_sm[j] = z;
        if (z > max_z)
          max_z = z;
      }
    } else {
      for (unsigned int j = lane; j < ne; j += 32u) {
        T z = p_sm[j];
        const T* kj = s_K + j * qk_dim;
        for (unsigned int m = 0; m < qk_dim; ++m)
          z = vg_fma(q_reg[m], kj[m], z);
        p_sm[j] = z;
        if (z > max_z)
          max_z = z;
      }
    }
    max_z = vg_warp_max<T>(max_z);

    T sum_e = T(0);
    for (unsigned int j = lane; j < ne; j += 32u) {
      const T e = vg_exp(p_sm[j] - max_z);
      p_sm[j] = e;
      sum_e += e;
    }
    const T inv_s = T(1) / vg_warp_sum<T>(sum_e);

    T* p_row = p_bh + i * ne;
    for (unsigned int j = lane; j < ne; j += 32u) {
      const T p = p_sm[j] * inv_s;
      p_sm[j] = p;
      if (probs_out != nullptr)
        p_row[j] = p;
    }
    __syncwarp();

    T* oi = out_b + i * d_v;
    if (v_dim <= 16u) {
      const unsigned int sub_id = lane >> 4;
      const unsigned int sub_lane = lane & 15u;
      T acc = T(0);
      if (sub_lane < v_dim) {
        for (unsigned int j = sub_id; j < ne; j += 2u) {
          acc = vg_fma(p_sm[j], s_V[j * v_dim + sub_lane], acc);
        }
      }
      acc += __shfl_xor_sync(kFullMask, acc, 16);
      if (sub_id == 0u && sub_lane < v_dim) {
        oi[sub_lane] = accum_out ? (oi[sub_lane] + acc) : acc;
      }
    } else {
      for (unsigned int d = lane; d < v_dim; d += 32u) {
        T acc = accum_out ? oi[d] : T(0);
        for (unsigned int j = 0; j < ne; ++j) {
          acc = vg_fma(p_sm[j], s_V[j * v_dim + d], acc);
        }
        oi[d] = acc;
      }
    }
  }
}

// Half-SMEM 256-Thread Single-Kernel Attention VJP:
//   Phase 1: Load `s_V`, `s_dO`, `s_P` -> compute `dV = s_P^T @ s_dO` (register-tiled!) ->
//            compute `s_dZ` IN-PLACE over `s_P` (keeping `p, dp` in registers, <= 3 regs/lane!).
//   Phase 2: Reuse `s_V/s_dO` SMEM for `s_Q/s_K` -> emit `d_b_u_all` (zero `sqrtf`!) +
//            compute `dQ = s_dZ @ s_K` and `dK = s_dZ^T @ s_Q` (register-tiled, 256 threads!).
//   Total SMEM at `ne=60, qk=8, v=16`: `22.3 KB` FP32 / `44.6 KB` FP64 (<= 48 KB DEFAULT SMEM!).
template <typename T>
__global__ __launch_bounds__(256) void valgrad_attn_bwd_smem_kernel(std::size_t B_c,
                                                                    unsigned int ne,
                                                                    unsigned int H,
                                                                    unsigned int qk_dim,
                                                                    unsigned int v_dim,
                                                                    const T* __restrict__ Q,
                                                                    const T* __restrict__ K,
                                                                    const T* __restrict__ V,
                                                                    unsigned int q_stride,
                                                                    unsigned int k_stride,
                                                                    unsigned int v_stride,
                                                                    const T* __restrict__ P_probs,
                                                                    const T* __restrict__ dOut,
                                                                    T dq_scale,
                                                                    T* __restrict__ dQ_out,
                                                                    T* __restrict__ dK_out,
                                                                    T* __restrict__ dV_out,
                                                                    unsigned int dq_stride,
                                                                    unsigned int dk_stride,
                                                                    unsigned int dv_stride,
                                                                    T* __restrict__ d_b_u_all,
                                                                    unsigned int bias_ld,
                                                                    unsigned int bias_col0,
                                                                    bool bias_head_major,
                                                                    T* __restrict__ dB_ordered = nullptr) {
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const unsigned int h = static_cast<unsigned int>(bh % H);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const unsigned int LD = ne | 1u;
  const unsigned int n_upairs = (ne * (ne - 1u)) >> 1;
  const unsigned int d_v = H * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_P = reinterpret_cast<T*>(smem_raw);  // [ne * LD] (becomes `s_dZ` in-place!)
  T* s_buf = s_P + ne * LD;                 // Phase 1: `s_V[ne*v_dim]` + `s_dO[ne*v_dim]`
                                            // Phase 2: `s_Q[ne*qk_dim]` + `s_K[ne*qk_dim]`
  T* s_V = s_buf;
  T* s_dO = s_V + ne * v_dim;

  // 1. Cooperatively load `s_V`, `s_dO`, and `s_P`.
  const T* V_b = V + (b * ne) * v_stride + h * v_dim;
  const T* dO_b = dOut + (b * ne) * d_v + h * v_dim;
  for (unsigned int idx = tid; idx < ne * v_dim; idx += 256u) {
    const unsigned int i = idx / v_dim;
    const unsigned int d = idx % v_dim;
    s_V[idx] = V_b[i * v_stride + d];
    s_dO[idx] = dO_b[i * d_v + d];
  }
  const T* p_bh = P_probs + bh * (static_cast<std::size_t>(ne) * ne);
  for (unsigned int idx = tid; idx < ne * ne; idx += 256u) {
    const unsigned int i = idx / ne;
    const unsigned int j = idx % ne;
    s_P[i * LD + j] = p_bh[idx];
  }
  __syncthreads();

  // 2. Compute `dV = s_P^T @ s_dO` (2-channel register-tiled when `v_dim` is even => 2x fewer `s_P` loads!).
  T* dV_b = dV_out + (b * ne) * dv_stride + h * v_dim;
  if ((v_dim & 1u) == 0u) {
    const unsigned int half_v = v_dim >> 1;
    for (unsigned int idx = tid; idx < ne * half_v; idx += 256u) {
      const unsigned int j = idx / half_v;
      const unsigned int d0 = (idx % half_v) << 1;
      T a0 = T(0), a1 = T(0);
      for (unsigned int i = 0; i < ne; ++i) {
        const T pij = s_P[i * LD + j];
        a0 = vg_fma(pij, s_dO[i * v_dim + d0], a0);
        a1 = vg_fma(pij, s_dO[i * v_dim + d0 + 1u], a1);
      }
      dV_b[j * dv_stride + d0] = a0;
      dV_b[j * dv_stride + d0 + 1u] = a1;
    }
  } else {
    for (unsigned int idx = tid; idx < ne * v_dim; idx += 256u) {
      const unsigned int j = idx / v_dim;
      const unsigned int d = idx % v_dim;
      T acc = T(0);
      for (unsigned int i = 0; i < ne; ++i) {
        acc = vg_fma(s_P[i * LD + j], s_dO[i * v_dim + d], acc);
      }
      dV_b[j * dv_stride + d] = acc;
    }
  }
  __syncthreads();

  // 3. Compute `s_dZ` IN-PLACE over `s_P` (`ne <= 96` => at most 3 `j` elements per lane in registers!).
  for (unsigned int i = wid; i < ne; i += 8u) {
    T do_reg[32];
    if (v_dim == 16u) {
#pragma unroll
      for (unsigned int d = 0; d < 16u; ++d)
        do_reg[d] = s_dO[i * 16u + d];
    } else {
      for (unsigned int d = 0; d < v_dim; ++d)
        do_reg[d] = s_dO[i * v_dim + d];
    }
    T* p_sm = s_P + i * LD;
    T p_reg[3], dp_reg[3];
    T dot_p = T(0);
    int cnt = 0;
    if (v_dim == 16u) {
      for (unsigned int j = lane; j < ne; j += 32u, ++cnt) {
        const T* vj = s_V + j * 16u;
        T dp = T(0);
#pragma unroll
        for (unsigned int d = 0; d < 16u; ++d)
          dp = vg_fma(do_reg[d], vj[d], dp);
        const T pv = p_sm[j];
        p_reg[cnt] = pv;
        dp_reg[cnt] = dp;
        dot_p = vg_fma(pv, dp, dot_p);
      }
    } else {
      for (unsigned int j = lane; j < ne; j += 32u, ++cnt) {
        const T* vj = s_V + j * v_dim;
        T dp = T(0);
        for (unsigned int d = 0; d < v_dim; ++d)
          dp = vg_fma(do_reg[d], vj[d], dp);
        const T pv = p_sm[j];
        p_reg[cnt] = pv;
        dp_reg[cnt] = dp;
        dot_p = vg_fma(pv, dp, dot_p);
      }
    }
    dot_p = vg_warp_sum<T>(dot_p);
    cnt = 0;
    for (unsigned int j = lane; j < ne; j += 32u, ++cnt) {
      p_sm[j] = p_reg[cnt] * (dp_reg[cnt] - dot_p);
    }
  }
  __syncthreads();

  // 4. Phase 2: Load `s_Q` & `s_K` into dead `s_V/s_dO` SMEM + emit `d_b_u_all` (ZERO `sqrtf`!).
  T* s_Q = s_buf;
  T* s_K = s_Q + ne * qk_dim;
  const T* Q_b = Q + (b * ne) * q_stride + h * qk_dim;
  const T* K_b = K + (b * ne) * k_stride + h * qk_dim;
  for (unsigned int idx = tid; idx < ne * qk_dim; idx += 256u) {
    const unsigned int i = idx / qk_dim;
    const unsigned int m = idx % qk_dim;
    s_Q[idx] = Q_b[i * q_stride + m];
    s_K[idx] = K_b[i * k_stride + m];
  }

  if (d_b_u_all != nullptr && n_upairs > 0u) {
    const unsigned int h_col = bias_col0 + h;
    if (bias_head_major) {
      T* dbu_b = d_b_u_all + (b * bias_ld + h_col) * static_cast<std::size_t>(n_upairs);
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 8u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          dbu_b[row0 + (j - i - 1u)] = s_P[i * LD + j] + s_P[j * LD + i];
        }
      }
    } else {
      T* dbu_b = d_b_u_all + (b * n_upairs) * bias_ld + h_col;
      for (unsigned int i = wid; i + 1u < ne; i += 8u) {
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          dbu_b[(row0 + (j - i - 1u)) * bias_ld] = s_P[i * LD + j] + s_P[j * LD + i];
        }
      }
    }
  }
  if (dB_ordered != nullptr) {
    T* dbo_b = dB_ordered + (b * static_cast<std::size_t>(ne) * ne) * H + h;
    for (unsigned int i = wid; i < ne; i += 8u) {
      const T* dz_i = s_P + i * LD;
      T* dbo_i = dbo_b + (static_cast<std::size_t>(i) * ne) * H;
      for (unsigned int j = lane; j < ne; j += 32u) {
        dbo_i[static_cast<std::size_t>(j) * H] = dz_i[j];
      }
    }
  }
  __syncthreads();

  // 5. Compute `dQ = dq_scale * (s_dZ @ s_K)` and `dK = s_dZ^T @ s_Q` (2-channel register-tiled!).
  T* dQ_b = dQ_out + (b * ne) * dq_stride + h * qk_dim;
  T* dK_b = dK_out + (b * ne) * dk_stride + h * qk_dim;
  if ((qk_dim & 1u) == 0u) {
    const unsigned int half_qk = qk_dim >> 1;
    const unsigned int n_out = ne * half_qk;
    for (unsigned int idx = tid; idx < n_out; idx += 256u) {
      const unsigned int i = idx / half_qk;
      const unsigned int m0 = (idx % half_qk) << 1;
      const T* dz_i = s_P + i * LD;
      T q0 = T(0), q1 = T(0);
      T k0 = T(0), k1 = T(0);
      for (unsigned int j = 0; j < ne; ++j) {
        const T dz_ij = dz_i[j];
        q0 = vg_fma(dz_ij, s_K[j * qk_dim + m0], q0);
        q1 = vg_fma(dz_ij, s_K[j * qk_dim + m0 + 1u], q1);
        const T dz_ji = s_P[j * LD + i];
        k0 = vg_fma(dz_ji, s_Q[j * qk_dim + m0], k0);
        k1 = vg_fma(dz_ji, s_Q[j * qk_dim + m0 + 1u], k1);
      }
      dQ_b[i * dq_stride + m0] = q0 * dq_scale;
      dQ_b[i * dq_stride + m0 + 1u] = q1 * dq_scale;
      dK_b[i * dk_stride + m0] = k0;
      dK_b[i * dk_stride + m0 + 1u] = k1;
    }
  } else {
    for (unsigned int idx = tid; idx < ne * qk_dim; idx += 256u) {
      const unsigned int i = idx / qk_dim;
      const unsigned int m = idx % qk_dim;
      const T* dz_i = s_P + i * LD;
      T qa = T(0), ka = T(0);
      for (unsigned int j = 0; j < ne; ++j) {
        qa = vg_fma(dz_i[j], s_K[j * qk_dim + m], qa);
        ka = vg_fma(s_P[j * LD + i], s_Q[j * qk_dim + m], ka);
      }
      dQ_b[i * dq_stride + m] = qa * dq_scale;
      dK_b[i * dk_stride + m] = ka;
    }
  }
}

// Zero-Spill (`STACK: 0`), Zero-Bank-Conflict Specialized Attention Forward (`ne <= 64, qk=8, v=16`).
// Stores `s_K_T[8 * LD]` transposed & `s_V[ne * 17]` padded -> eliminates 8x/16x SMEM bank conflicts!
template <typename T>
__global__ __launch_bounds__(256) void valgrad_attn_fwd_smem_q8v16_kernel(std::size_t B_c,
                                                                          unsigned int ne,
                                                                          unsigned int H,
                                                                          const T* __restrict__ Q,
                                                                          const T* __restrict__ K,
                                                                          const T* __restrict__ V,
                                                                          unsigned int q_stride,
                                                                          unsigned int k_stride,
                                                                          unsigned int v_stride,
                                                                          const T* __restrict__ b_u_all,
                                                                          unsigned int bias_ld,
                                                                          unsigned int bias_col0,
                                                                          bool bias_head_major,
                                                                          T* __restrict__ out,
                                                                          bool accum_out,
                                                                          T* __restrict__ probs_out) {
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const unsigned int h = static_cast<unsigned int>(bh % H);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const unsigned int LD = ne | 1u;
  constexpr unsigned int kVLd = 17u;
  const unsigned int n_upairs = (ne * (ne - 1u)) >> 1;
  const unsigned int h_col = bias_col0 + h;
  const unsigned int d_v = H * 16u;

  extern __shared__ unsigned char smem_raw[];
  T* s_Q = reinterpret_cast<T*>(smem_raw);  // [ne * 8]
  T* s_K_T = s_Q + ne * 8u;                 // [8 * LD] (transposed, 0 bank conflicts!)
  T* s_V = s_K_T + 8u * LD;                 // [ne * 17] (padded, 0 FP64 bank conflicts!)
  T* s_P = s_V + ne * kVLd;                 // [ne * LD]

  const T* Q_b = Q + (b * ne) * q_stride + h * 8u;
  const T* K_b = K + (b * ne) * k_stride + h * 8u;
  const T* V_b = V + (b * ne) * v_stride + h * 16u;

  for (unsigned int idx = tid; idx < ne * 8u; idx += 256u) {
    const unsigned int i = idx >> 3;
    const unsigned int m = idx & 7u;
    s_Q[idx] = Q_b[i * q_stride + m];
    s_K_T[m * LD + i] = K_b[i * k_stride + m];
  }
  for (unsigned int idx = tid; idx < ne * 16u; idx += 256u) {
    const unsigned int i = idx >> 4;
    const unsigned int d = idx & 15u;
    s_V[i * kVLd + d] = V_b[i * v_stride + d];
  }

  if (b_u_all != nullptr && n_upairs > 0u) {
    for (unsigned int i = tid; i < ne; i += 256u)
      s_P[i * LD + i] = T(0);
    if (bias_head_major) {
      const T* bu_b = b_u_all + (b * bias_ld + h_col) * static_cast<std::size_t>(n_upairs);
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 8u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          const T bv = bu_b[row0 + (j - i - 1u)];
          s_P[i * LD + j] = bv;
          s_P[j * LD + i] = bv;
        }
      }
    } else {
      const T* bu_b = b_u_all + (b * n_upairs) * bias_ld + h_col;
      for (unsigned int i = wid; i + 1u < ne; i += 8u) {
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          const T bv = bu_b[(row0 + (j - i - 1u)) * bias_ld];
          s_P[i * LD + j] = bv;
          s_P[j * LD + i] = bv;
        }
      }
    }
  } else {
    for (unsigned int idx = tid; idx < ne * LD; idx += 256u)
      s_P[idx] = T(0);
  }
  __syncthreads();

  T* p_bh = probs_out + bh * (static_cast<std::size_t>(ne) * ne);
  T* out_b = out + (b * ne) * d_v + h * 16u;
  const unsigned int j0 = lane;
  const unsigned int j1 = lane + 32u;
  const bool hj0 = (j0 < ne);
  const bool hj1 = (j1 < ne);

  for (unsigned int i = wid; i < ne; i += 8u) {
    const T* qi = s_Q + i * 8u;
    const T q0 = qi[0], q1 = qi[1], q2 = qi[2], q3 = qi[3];
    const T q4 = qi[4], q5 = qi[5], q6 = qi[6], q7 = qi[7];

    T* p_sm = s_P + i * LD;
    T z0 = static_cast<T>(-INFINITY);
    T z1 = static_cast<T>(-INFINITY);
    if (hj0) {
      z0 = p_sm[j0];
      z0 = vg_fma(q0, s_K_T[0u * LD + j0], z0);
      z0 = vg_fma(q1, s_K_T[1u * LD + j0], z0);
      z0 = vg_fma(q2, s_K_T[2u * LD + j0], z0);
      z0 = vg_fma(q3, s_K_T[3u * LD + j0], z0);
      z0 = vg_fma(q4, s_K_T[4u * LD + j0], z0);
      z0 = vg_fma(q5, s_K_T[5u * LD + j0], z0);
      z0 = vg_fma(q6, s_K_T[6u * LD + j0], z0);
      z0 = vg_fma(q7, s_K_T[7u * LD + j0], z0);
    }
    if (hj1) {
      z1 = p_sm[j1];
      z1 = vg_fma(q0, s_K_T[0u * LD + j1], z1);
      z1 = vg_fma(q1, s_K_T[1u * LD + j1], z1);
      z1 = vg_fma(q2, s_K_T[2u * LD + j1], z1);
      z1 = vg_fma(q3, s_K_T[3u * LD + j1], z1);
      z1 = vg_fma(q4, s_K_T[4u * LD + j1], z1);
      z1 = vg_fma(q5, s_K_T[5u * LD + j1], z1);
      z1 = vg_fma(q6, s_K_T[6u * LD + j1], z1);
      z1 = vg_fma(q7, s_K_T[7u * LD + j1], z1);
    }
    const T max_z = vg_warp_max<T>((z0 > z1) ? z0 : z1);
    const T e0 = hj0 ? vg_exp(z0 - max_z) : T(0);
    const T e1 = hj1 ? vg_exp(z1 - max_z) : T(0);
    const T inv_s = T(1) / vg_warp_sum<T>(e0 + e1);

    T* p_row = p_bh + i * ne;
    if (hj0) {
      const T p = e0 * inv_s;
      p_sm[j0] = p;
      if (probs_out != nullptr)
        vg_stcs(p_row + j0, p);
    }
    if (hj1) {
      const T p = e1 * inv_s;
      p_sm[j1] = p;
      if (probs_out != nullptr)
        vg_stcs(p_row + j1, p);
    }
    __syncwarp();

    const unsigned int sub_id = lane >> 4;
    const unsigned int sub_lane = lane & 15u;
    T acc = T(0);
    for (unsigned int j = sub_id; j < ne; j += 2u) {
      acc = vg_fma(p_sm[j], s_V[j * kVLd + sub_lane], acc);
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0u) {
      T* oi = out_b + i * d_v;
      oi[sub_lane] = accum_out ? (oi[sub_lane] + acc) : acc;
    }
  }
}

// Zero-Spill (`STACK: 0`), Zero-Bank-Conflict Specialized Attention Backward (`ne <= 64, qk=8, v=16`).
// Stores `s_V_T[16 * LD]` transposed -> eliminates 16-way (FP32) / 32-way (FP64) bank conflicts in `s_dZ`!
template <typename T>
__global__ __launch_bounds__(256) void valgrad_attn_bwd_smem_q8v16_kernel(std::size_t B_c,
                                                                          unsigned int ne,
                                                                          unsigned int H,
                                                                          const T* __restrict__ Q,
                                                                          const T* __restrict__ K,
                                                                          const T* __restrict__ V,
                                                                          unsigned int q_stride,
                                                                          unsigned int k_stride,
                                                                          unsigned int v_stride,
                                                                          const T* __restrict__ P_probs,
                                                                          const T* __restrict__ dOut,
                                                                          T dq_scale,
                                                                          T* __restrict__ dQ_out,
                                                                          T* __restrict__ dK_out,
                                                                          T* __restrict__ dV_out,
                                                                          unsigned int dq_stride,
                                                                          unsigned int dk_stride,
                                                                          unsigned int dv_stride,
                                                                          T* __restrict__ d_b_u_all,
                                                                          unsigned int bias_ld,
                                                                          unsigned int bias_col0,
                                                                          bool bias_head_major,
                                                                          T* __restrict__ dB_ordered = nullptr) {
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const unsigned int h = static_cast<unsigned int>(bh % H);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const unsigned int LD = ne | 1u;
  constexpr unsigned int kVLd = 17u;
  const unsigned int n_upairs = (ne * (ne - 1u)) >> 1;
  const unsigned int d_v = H * 16u;

  extern __shared__ unsigned char smem_raw[];
  T* s_P = reinterpret_cast<T*>(smem_raw);  // [ne * LD]
  T* s_buf = s_P + ne * LD;
  T* s_V_T = s_buf;            // [16 * LD] (transposed, 0 bank conflicts!)
  T* s_dO = s_V_T + 16u * LD;  // [ne * 17]

  const T* V_b = V + (b * ne) * v_stride + h * 16u;
  const T* dO_b = dOut + (b * ne) * d_v + h * 16u;
  for (unsigned int idx = tid; idx < ne * 16u; idx += 256u) {
    const unsigned int i = idx >> 4;
    const unsigned int d = idx & 15u;
    s_V_T[d * LD + i] = V_b[i * v_stride + d];
    s_dO[i * kVLd + d] = dO_b[i * d_v + d];
  }
  const T* p_bh = P_probs + bh * (static_cast<std::size_t>(ne) * ne);
  for (unsigned int i = wid; i < ne; i += 8u) {
    const T* p_row = p_bh + i * ne;
    T* sm_row = s_P + i * LD;
    if (lane < ne)
      sm_row[lane] = vg_ldcs(p_row + lane);
    if (lane + 32u < ne)
      sm_row[lane + 32u] = vg_ldcs(p_row + lane + 32u);
  }
  __syncthreads();

  // 2. 4-channel register-tiled `dV = s_P^T @ s_dO` (`4 * 60 = 240` tasks -> 1 wave of 256!).
  T* dV_b = dV_out + (b * ne) * dv_stride + h * 16u;
  for (unsigned int idx = tid; idx < ne * 4u; idx += 256u) {
    const unsigned int j = idx >> 2;
    const unsigned int d0 = (idx & 3u) << 2;
    T a0 = T(0), a1 = T(0), a2 = T(0), a3 = T(0);
    for (unsigned int i = 0u; i < ne; ++i) {
      const T pij = s_P[i * LD + j];
      const T* doi = s_dO + i * kVLd + d0;
      a0 = vg_fma(pij, doi[0], a0);
      a1 = vg_fma(pij, doi[1], a1);
      a2 = vg_fma(pij, doi[2], a2);
      a3 = vg_fma(pij, doi[3], a3);
    }
    T* dst = dV_b + j * dv_stride + d0;
    if constexpr (std::is_same_v<T, float>) {
      if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
        *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);
      } else {
        dst[0] = a0;
        dst[1] = a1;
        dst[2] = a2;
        dst[3] = a3;
      }
    } else {
      if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
        reinterpret_cast<double2*>(dst)[0] = make_double2(a0, a1);
        reinterpret_cast<double2*>(dst)[1] = make_double2(a2, a3);
      } else {
        dst[0] = a0;
        dst[1] = a1;
        dst[2] = a2;
        dst[3] = a3;
      }
    }
  }
  __syncthreads();

  // 3. Zero-bank-conflict register-only `s_dZ` IN-PLACE over `s_P` (`s_V_T` is unit-stride in `j`!).
  const unsigned int j0 = lane;
  const unsigned int j1 = lane + 32u;
  const bool hj0 = (j0 < ne);
  const bool hj1 = (j1 < ne);
  for (unsigned int i = wid; i < ne; i += 8u) {
    const T* doi = s_dO + i * kVLd;
    const T d0 = doi[0], d1 = doi[1], d2 = doi[2], d3 = doi[3];
    const T d4 = doi[4], d5 = doi[5], d6 = doi[6], d7 = doi[7];
    const T d8 = doi[8], d9 = doi[9], d10 = doi[10], d11 = doi[11];
    const T d12 = doi[12], d13 = doi[13], d14 = doi[14], d15 = doi[15];

    T* p_sm = s_P + i * LD;
    T p0 = T(0), dp0 = T(0), p1 = T(0), dp1 = T(0);
    T dot_p = T(0);
    if (hj0) {
      dp0 = d0 * s_V_T[0u * LD + j0];
      dp0 = vg_fma(d1, s_V_T[1u * LD + j0], dp0);
      dp0 = vg_fma(d2, s_V_T[2u * LD + j0], dp0);
      dp0 = vg_fma(d3, s_V_T[3u * LD + j0], dp0);
      dp0 = vg_fma(d4, s_V_T[4u * LD + j0], dp0);
      dp0 = vg_fma(d5, s_V_T[5u * LD + j0], dp0);
      dp0 = vg_fma(d6, s_V_T[6u * LD + j0], dp0);
      dp0 = vg_fma(d7, s_V_T[7u * LD + j0], dp0);
      dp0 = vg_fma(d8, s_V_T[8u * LD + j0], dp0);
      dp0 = vg_fma(d9, s_V_T[9u * LD + j0], dp0);
      dp0 = vg_fma(d10, s_V_T[10u * LD + j0], dp0);
      dp0 = vg_fma(d11, s_V_T[11u * LD + j0], dp0);
      dp0 = vg_fma(d12, s_V_T[12u * LD + j0], dp0);
      dp0 = vg_fma(d13, s_V_T[13u * LD + j0], dp0);
      dp0 = vg_fma(d14, s_V_T[14u * LD + j0], dp0);
      dp0 = vg_fma(d15, s_V_T[15u * LD + j0], dp0);
      p0 = p_sm[j0];
      dot_p = vg_fma(p0, dp0, dot_p);
    }
    if (hj1) {
      dp1 = d0 * s_V_T[0u * LD + j1];
      dp1 = vg_fma(d1, s_V_T[1u * LD + j1], dp1);
      dp1 = vg_fma(d2, s_V_T[2u * LD + j1], dp1);
      dp1 = vg_fma(d3, s_V_T[3u * LD + j1], dp1);
      dp1 = vg_fma(d4, s_V_T[4u * LD + j1], dp1);
      dp1 = vg_fma(d5, s_V_T[5u * LD + j1], dp1);
      dp1 = vg_fma(d6, s_V_T[6u * LD + j1], dp1);
      dp1 = vg_fma(d7, s_V_T[7u * LD + j1], dp1);
      dp1 = vg_fma(d8, s_V_T[8u * LD + j1], dp1);
      dp1 = vg_fma(d9, s_V_T[9u * LD + j1], dp1);
      dp1 = vg_fma(d10, s_V_T[10u * LD + j1], dp1);
      dp1 = vg_fma(d11, s_V_T[11u * LD + j1], dp1);
      dp1 = vg_fma(d12, s_V_T[12u * LD + j1], dp1);
      dp1 = vg_fma(d13, s_V_T[13u * LD + j1], dp1);
      dp1 = vg_fma(d14, s_V_T[14u * LD + j1], dp1);
      dp1 = vg_fma(d15, s_V_T[15u * LD + j1], dp1);
      p1 = p_sm[j1];
      dot_p = vg_fma(p1, dp1, dot_p);
    }
    dot_p = vg_warp_sum<T>(dot_p);
    if (hj0)
      p_sm[j0] = p0 * (dp0 - dot_p);
    if (hj1)
      p_sm[j1] = p1 * (dp1 - dot_p);
  }
  __syncthreads();

  // 4. Phase 2: Load `s_Q` & `s_K` into dead `s_V_T/s_dO` SMEM + emit `d_b_u_all`.
  T* s_Q = s_buf;
  T* s_K = s_Q + ne * 8u;
  const T* Q_b = Q + (b * ne) * q_stride + h * 8u;
  const T* K_b = K + (b * ne) * k_stride + h * 8u;
  for (unsigned int idx = tid; idx < ne * 8u; idx += 256u) {
    const unsigned int i = idx >> 3;
    const unsigned int m = idx & 7u;
    s_Q[idx] = Q_b[i * q_stride + m];
    s_K[idx] = K_b[i * k_stride + m];
  }
  if (d_b_u_all != nullptr && n_upairs > 0u) {
    const unsigned int h_col = bias_col0 + h;
    if (bias_head_major) {
      T* dbu_b = d_b_u_all + (b * bias_ld + h_col) * static_cast<std::size_t>(n_upairs);
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 8u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          dbu_b[row0 + (j - i - 1u)] = s_P[i * LD + j] + s_P[j * LD + i];
        }
      }
    } else {
      T* dbu_b = d_b_u_all + (b * n_upairs) * bias_ld + h_col;
      for (unsigned int i = wid; i + 1u < ne; i += 8u) {
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          dbu_b[(row0 + (j - i - 1u)) * bias_ld] = s_P[i * LD + j] + s_P[j * LD + i];
        }
      }
    }
  }
  if (dB_ordered != nullptr) {
    T* dbo_b = dB_ordered + (b * static_cast<std::size_t>(ne) * ne) * H + h;
    for (unsigned int i = wid; i < ne; i += 8u) {
      const T* dz_i = s_P + i * LD;
      T* dbo_i = dbo_b + (static_cast<std::size_t>(i) * ne) * H;
      for (unsigned int j = lane; j < ne; j += 32u) {
        dbo_i[static_cast<std::size_t>(j) * H] = dz_i[j];
      }
    }
  }
  __syncthreads();

  // 5. 2-channel register-tiled `dQ` & `dK` (`4 * 60 = 240` tasks -> 1 wave of 256!).
  T* dQ_b = dQ_out + (b * ne) * dq_stride + h * 8u;
  T* dK_b = dK_out + (b * ne) * dk_stride + h * 8u;
  for (unsigned int idx = tid; idx < ne * 4u; idx += 256u) {
    const unsigned int i = idx >> 2;
    const unsigned int m0 = (idx & 3u) << 1;
    const T* dz_i = s_P + i * LD;
    T q0 = T(0), q1 = T(0), k0 = T(0), k1 = T(0);
    for (unsigned int j = 0u; j < ne; ++j) {
      const T dz_ij = dz_i[j];
      const T* kj = s_K + j * 8u + m0;
      q0 = vg_fma(dz_ij, kj[0], q0);
      q1 = vg_fma(dz_ij, kj[1], q1);
      const T dz_ji = s_P[j * LD + i];
      const T* qj = s_Q + j * 8u + m0;
      k0 = vg_fma(dz_ji, qj[0], k0);
      k1 = vg_fma(dz_ji, qj[1], k1);
    }
    T* dq_dst = dQ_b + i * dq_stride + m0;
    T* dk_dst = dK_b + i * dk_stride + m0;
    if constexpr (std::is_same_v<T, double>) {
      if ((reinterpret_cast<std::uintptr_t>(dq_dst) & 15u) == 0u) {
        *reinterpret_cast<double2*>(dq_dst) = make_double2(q0 * dq_scale, q1 * dq_scale);
      } else {
        dq_dst[0] = q0 * dq_scale;
        dq_dst[1] = q1 * dq_scale;
      }
      if ((reinterpret_cast<std::uintptr_t>(dk_dst) & 15u) == 0u) {
        *reinterpret_cast<double2*>(dk_dst) = make_double2(k0, k1);
      } else {
        dk_dst[0] = k0;
        dk_dst[1] = k1;
      }
    } else {
      dq_dst[0] = q0 * dq_scale;
      dq_dst[1] = q1 * dq_scale;
      dk_dst[0] = k0;
      dk_dst[1] = k1;
    }
  }
}

// Fused attention with compile-time Q/K and V head widths (`kVDim` multiple of 16).
// Reuses dead `s_Q/s_K_T` SMEM for padded `s_V_tile[ne * (kVTile + 1)]` + 4x4 register-tiled `P @ V`!
template <typename T, unsigned int kVTile, bool kSmallNe, unsigned int kQk = 8u, unsigned int kVDim = 64u>
__global__ __launch_bounds__(256) void valgrad_attn_fwd_smem_v64_kernel(std::size_t B_c,
                                                                        unsigned int ne,
                                                                        unsigned int H,
                                                                        const T* __restrict__ Q,
                                                                        const T* __restrict__ K,
                                                                        const T* __restrict__ V,
                                                                        unsigned int q_stride,
                                                                        unsigned int k_stride,
                                                                        unsigned int v_stride,
                                                                        const T* __restrict__ b_u_all,
                                                                        unsigned int bias_ld,
                                                                        unsigned int bias_col0,
                                                                        bool bias_head_major,
                                                                        T* __restrict__ out,
                                                                        bool accum_out,
                                                                        T* __restrict__ probs_out) {
  static_assert(kVDim % 16u == 0u && kVTile % 4u == 0u && kVDim % kVTile == 0u);
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const unsigned int h = static_cast<unsigned int>(bh % H);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const unsigned int LD = ne | 1u;
  constexpr unsigned int kVLd = kVTile + 1u;
  const unsigned int n_upairs = (ne * (ne - 1u)) >> 1;
  const unsigned int h_col = bias_col0 + h;
  const unsigned int d_v = H * kVDim;

  extern __shared__ unsigned char smem_raw[];
  T* s_P = reinterpret_cast<T*>(smem_raw);  // [ne * LD]
  T* s_buf = s_P + ne * LD;                 // Phase 1: s_Q[ne*kQk] + s_K_T[kQk*LD]; Phase 2: s_V[ne*kVLd]
  T* s_Q = s_buf;
  T* s_K_T = s_Q + ne * kQk;

  const T* Q_b = Q + (b * ne) * q_stride + h * kQk;
  const T* K_b = K + (b * ne) * k_stride + h * kQk;
  const T* V_b = V + (b * ne) * v_stride + h * kVDim;

  for (unsigned int idx = tid; idx < ne * kQk; idx += 256u) {
    const unsigned int i = idx / kQk;
    const unsigned int m = idx % kQk;
    s_Q[idx] = Q_b[i * q_stride + m];
    s_K_T[m * LD + i] = K_b[i * k_stride + m];
  }

  if (b_u_all != nullptr && n_upairs > 0u) {
    for (unsigned int i = tid; i < ne; i += 256u)
      s_P[i * LD + i] = T(0);
    if (bias_head_major) {
      const T* bu_b = b_u_all + (b * bias_ld + h_col) * static_cast<std::size_t>(n_upairs);
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 8u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          const T bv = bu_b[row0 + (j - i - 1u)];
          s_P[i * LD + j] = bv;
          s_P[j * LD + i] = bv;
        }
      }
    } else {
      const T* bu_b = b_u_all + (b * n_upairs) * bias_ld + h_col;
      for (unsigned int i = wid; i + 1u < ne; i += 8u) {
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          const T bv = bu_b[(row0 + (j - i - 1u)) * bias_ld];
          s_P[i * LD + j] = bv;
          s_P[j * LD + i] = bv;
        }
      }
    }
  } else {
    for (unsigned int idx = tid; idx < ne * LD; idx += 256u)
      s_P[idx] = T(0);
  }
  __syncthreads();

  // Phase 1: Softmax over rows `i` (`kSmallNe`: `ne <= 64` -> 2 reg lanes; else 4 reg lanes `ne <= 128`).
  T* p_bh = (probs_out != nullptr) ? (probs_out + bh * (static_cast<std::size_t>(ne) * ne)) : nullptr;
  const unsigned int j0 = lane;
  const unsigned int j1 = lane + 32u;
  const bool hj0 = (j0 < ne);
  const bool hj1 = (j1 < ne);

  for (unsigned int i = wid; i < ne; i += 8u) {
    const T* qi = s_Q + i * kQk;
    T* p_sm = s_P + i * LD;
    T z0 = static_cast<T>(-INFINITY), z1 = static_cast<T>(-INFINITY);
    if (hj0) {
      z0 = p_sm[j0];
#pragma unroll 8
      for (unsigned int m = 0; m < kQk; ++m)
        z0 = vg_fma(qi[m], s_K_T[m * LD + j0], z0);
    }
    if (hj1) {
      z1 = p_sm[j1];
#pragma unroll 8
      for (unsigned int m = 0; m < kQk; ++m)
        z1 = vg_fma(qi[m], s_K_T[m * LD + j1], z1);
    }
    if constexpr (kSmallNe) {
      const T max_z = vg_warp_max<T>((z0 > z1) ? z0 : z1);
      const T e0 = hj0 ? vg_exp(z0 - max_z) : T(0);
      const T e1 = hj1 ? vg_exp(z1 - max_z) : T(0);
      const T inv_s = T(1) / vg_warp_sum<T>(e0 + e1);
      T* p_row = p_bh + i * ne;
      if (hj0) {
        const T p = e0 * inv_s;
        p_sm[j0] = p;
        if (probs_out != nullptr)
          vg_stcs(p_row + j0, p);
      }
      if (hj1) {
        const T p = e1 * inv_s;
        p_sm[j1] = p;
        if (probs_out != nullptr)
          vg_stcs(p_row + j1, p);
      }
    } else {
      const unsigned int j2 = lane + 64u, j3 = lane + 96u;
      const bool hj2 = (j2 < ne), hj3 = (j3 < ne);
      T z2 = static_cast<T>(-INFINITY), z3 = static_cast<T>(-INFINITY);
      if (hj2) {
        z2 = p_sm[j2];
#pragma unroll 8
        for (unsigned int m = 0; m < kQk; ++m)
          z2 = vg_fma(qi[m], s_K_T[m * LD + j2], z2);
      }
      if (hj3) {
        z3 = p_sm[j3];
#pragma unroll 8
        for (unsigned int m = 0; m < kQk; ++m)
          z3 = vg_fma(qi[m], s_K_T[m * LD + j3], z3);
      }
      T lm = (z0 > z1) ? z0 : z1;
      if (z2 > lm)
        lm = z2;
      if (z3 > lm)
        lm = z3;
      const T max_z = vg_warp_max<T>(lm);
      const T e0 = hj0 ? vg_exp(z0 - max_z) : T(0);
      const T e1 = hj1 ? vg_exp(z1 - max_z) : T(0);
      const T e2 = hj2 ? vg_exp(z2 - max_z) : T(0);
      const T e3 = hj3 ? vg_exp(z3 - max_z) : T(0);
      const T inv_s = T(1) / vg_warp_sum<T>((e0 + e1) + (e2 + e3));
      T* p_row = p_bh + i * ne;
      if (hj0) {
        const T p = e0 * inv_s;
        p_sm[j0] = p;
        if (probs_out != nullptr)
          vg_stcs(p_row + j0, p);
      }
      if (hj1) {
        const T p = e1 * inv_s;
        p_sm[j1] = p;
        if (probs_out != nullptr)
          vg_stcs(p_row + j1, p);
      }
      if (hj2) {
        const T p = e2 * inv_s;
        p_sm[j2] = p;
        if (probs_out != nullptr)
          vg_stcs(p_row + j2, p);
      }
      if (hj3) {
        const T p = e3 * inv_s;
        p_sm[j3] = p;
        if (probs_out != nullptr)
          vg_stcs(p_row + j3, p);
      }
    }
  }
  __syncthreads();

  // Phase 2: Reuse dead `s_Q/s_K_T` SMEM for tiled `s_V[ne * kVLd]` + 4x4 (FP32) / 2x4 (FP64) `Out = P @ V`!
  T* s_V = s_buf;
  T* out_b = out + (b * ne) * d_v + h * kVDim;
  constexpr unsigned int kC4 = kVTile >> 2;
  constexpr unsigned int kRStep = std::is_same_v<T, float> ? 4u : 2u;
  const unsigned int n_rt = (ne + kRStep - 1u) / kRStep;
  const unsigned int n_tasks = n_rt * kC4;

  auto store4 = [&](T* dst, T c0, T c1, T c2, T c3) {
    if constexpr (std::is_same_v<T, float>) {
      if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
        if (accum_out) {
          float4 cur = *reinterpret_cast<const float4*>(dst);
          cur.x += c0;
          cur.y += c1;
          cur.z += c2;
          cur.w += c3;
          *reinterpret_cast<float4*>(dst) = cur;
        } else {
          *reinterpret_cast<float4*>(dst) = make_float4(c0, c1, c2, c3);
        }
        return;
      }
    } else {
      if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
        if (accum_out) {
          double2 cur0 = reinterpret_cast<const double2*>(dst)[0];
          double2 cur1 = reinterpret_cast<const double2*>(dst)[1];
          cur0.x += c0;
          cur0.y += c1;
          cur1.x += c2;
          cur1.y += c3;
          reinterpret_cast<double2*>(dst)[0] = cur0;
          reinterpret_cast<double2*>(dst)[1] = cur1;
        } else {
          reinterpret_cast<double2*>(dst)[0] = make_double2(c0, c1);
          reinterpret_cast<double2*>(dst)[1] = make_double2(c2, c3);
        }
        return;
      }
    }
    if (accum_out) {
      dst[0] += c0;
      dst[1] += c1;
      dst[2] += c2;
      dst[3] += c3;
    } else {
      dst[0] = c0;
      dst[1] = c1;
      dst[2] = c2;
      dst[3] = c3;
    }
  };

  for (unsigned int v0 = 0u; v0 < kVDim; v0 += kVTile) {
    for (unsigned int idx = tid; idx < ne * kVTile; idx += 256u) {
      const unsigned int j = idx / kVTile;
      const unsigned int d = idx % kVTile;
      s_V[j * kVLd + d] = V_b[j * v_stride + v0 + d];
    }
    __syncthreads();

    if (ne <= 32u) {
      const unsigned int n_t1 = ne * kC4;
      for (unsigned int t = tid; t < n_t1; t += 256u) {
        const unsigned int i0 = t / kC4;
        const unsigned int d0 = (t % kC4) << 2;
        const T* p0 = s_P + i0 * LD;
        T a0 = T(0), a1 = T(0), a2 = T(0), a3 = T(0);
        for (unsigned int j = 0u; j < ne; ++j) {
          const T w0 = p0[j];
          const T* vj = s_V + j * kVLd + d0;
          a0 = vg_fma(w0, vj[0], a0);
          a1 = vg_fma(w0, vj[1], a1);
          a2 = vg_fma(w0, vj[2], a2);
          a3 = vg_fma(w0, vj[3], a3);
        }
        store4(out_b + i0 * d_v + v0 + d0, a0, a1, a2, a3);
      }
    } else {
      for (unsigned int t = tid; t < n_tasks; t += 256u) {
        const unsigned int i0 = (t / kC4) * kRStep;
        const unsigned int d0 = (t % kC4) << 2;
        if constexpr (kRStep == 4u) {
          const bool h1 = (i0 + 1u < ne), h2 = (i0 + 2u < ne), h3 = (i0 + 3u < ne);
          const T* p0 = s_P + i0 * LD;
          const T* p1 = h1 ? (p0 + LD) : p0;
          const T* p2 = h2 ? (p0 + 2u * LD) : p0;
          const T* p3 = h3 ? (p0 + 3u * LD) : p0;
          T a00 = T(0), a01 = T(0), a02 = T(0), a03 = T(0);
          T a10 = T(0), a11 = T(0), a12 = T(0), a13 = T(0);
          T a20 = T(0), a21 = T(0), a22 = T(0), a23 = T(0);
          T a30 = T(0), a31 = T(0), a32 = T(0), a33 = T(0);
          for (unsigned int j = 0u; j < ne; ++j) {
            const T w0 = p0[j], w1 = p1[j], w2 = p2[j], w3 = p3[j];
            const T* vj = s_V + j * kVLd + d0;
            const T v0v = vj[0], v1v = vj[1], v2v = vj[2], v3v = vj[3];
            a00 = vg_fma(w0, v0v, a00);
            a01 = vg_fma(w0, v1v, a01);
            a02 = vg_fma(w0, v2v, a02);
            a03 = vg_fma(w0, v3v, a03);
            a10 = vg_fma(w1, v0v, a10);
            a11 = vg_fma(w1, v1v, a11);
            a12 = vg_fma(w1, v2v, a12);
            a13 = vg_fma(w1, v3v, a13);
            a20 = vg_fma(w2, v0v, a20);
            a21 = vg_fma(w2, v1v, a21);
            a22 = vg_fma(w2, v2v, a22);
            a23 = vg_fma(w2, v3v, a23);
            a30 = vg_fma(w3, v0v, a30);
            a31 = vg_fma(w3, v1v, a31);
            a32 = vg_fma(w3, v2v, a32);
            a33 = vg_fma(w3, v3v, a33);
          }
          store4(out_b + i0 * d_v + v0 + d0, a00, a01, a02, a03);
          if (h1)
            store4(out_b + (i0 + 1u) * d_v + v0 + d0, a10, a11, a12, a13);
          if (h2)
            store4(out_b + (i0 + 2u) * d_v + v0 + d0, a20, a21, a22, a23);
          if (h3)
            store4(out_b + (i0 + 3u) * d_v + v0 + d0, a30, a31, a32, a33);
        } else {
          const bool h1 = (i0 + 1u < ne);
          const T* p0 = s_P + i0 * LD;
          const T* p1 = h1 ? (p0 + LD) : p0;
          T a00 = T(0), a01 = T(0), a02 = T(0), a03 = T(0);
          T a10 = T(0), a11 = T(0), a12 = T(0), a13 = T(0);
          for (unsigned int j = 0u; j < ne; ++j) {
            const T w0 = p0[j], w1 = p1[j];
            const T* vj = s_V + j * kVLd + d0;
            const T v0v = vj[0], v1v = vj[1], v2v = vj[2], v3v = vj[3];
            a00 = vg_fma(w0, v0v, a00);
            a01 = vg_fma(w0, v1v, a01);
            a02 = vg_fma(w0, v2v, a02);
            a03 = vg_fma(w0, v3v, a03);
            a10 = vg_fma(w1, v0v, a10);
            a11 = vg_fma(w1, v1v, a11);
            a12 = vg_fma(w1, v2v, a12);
            a13 = vg_fma(w1, v3v, a13);
          }
          store4(out_b + i0 * d_v + v0 + d0, a00, a01, a02, a03);
          if (h1)
            store4(out_b + (i0 + 1u) * d_v + v0 + d0, a10, a11, a12, a13);
        }
      }
    }
    if constexpr (kVTile < kVDim) {
      if (v0 + kVTile < kVDim)
        __syncthreads();
    }
  }
}

// Tiled attention backward with compile-time Q/K & V widths and paired Q/K gradient stores.
// ZERO `s_dP` SMEM! Reuses `s_buf` across Phase 1 (`dV`), Phase 2 (`s_V_T` + `s_dO_row` -> `s_dZ`
// in-place over `s_P`), and Phase 3 (`s_Q/s_K` -> `d_b_u_all`, `dQ`, `dK`)!
template <typename T, bool kFullVT, bool kSmallNe, unsigned int kQk = 8u, unsigned int kVDim = 64u>
__global__ __launch_bounds__(256) void valgrad_attn_bwd_smem_v64_kernel(std::size_t B_c,
                                                                        unsigned int ne,
                                                                        unsigned int H,
                                                                        const T* __restrict__ Q,
                                                                        const T* __restrict__ K,
                                                                        const T* __restrict__ V,
                                                                        unsigned int q_stride,
                                                                        unsigned int k_stride,
                                                                        unsigned int v_stride,
                                                                        const T* __restrict__ P_probs,
                                                                        const T* __restrict__ dOut,
                                                                        T dq_scale,
                                                                        T* __restrict__ dQ_out,
                                                                        T* __restrict__ dK_out,
                                                                        T* __restrict__ dV_out,
                                                                        unsigned int dq_stride,
                                                                        unsigned int dk_stride,
                                                                        unsigned int dv_stride,
                                                                        T* __restrict__ d_b_u_all,
                                                                        unsigned int bias_ld,
                                                                        unsigned int bias_col0,
                                                                        bool bias_head_major,
                                                                        T* __restrict__ dB_ordered = nullptr) {
  static_assert(kVDim % 16u == 0u && kQk % 2u == 0u);
  const std::size_t bh = static_cast<std::size_t>(blockIdx.x);
  if (bh >= B_c * H)
    return;
  const std::size_t b = bh / H;
  const unsigned int h = static_cast<unsigned int>(bh % H);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const unsigned int LD = ne | 1u;
  const unsigned int n_upairs = (ne * (ne - 1u)) >> 1;
  const unsigned int d_v = H * kVDim;

  extern __shared__ unsigned char smem_raw[];
  T* s_P = reinterpret_cast<T*>(smem_raw);  // [ne * LD]
  T* s_buf = s_P + ne * LD;

  // 1. Load `s_P` once.
  const T* p_bh = P_probs + bh * (static_cast<std::size_t>(ne) * ne);
  for (unsigned int i = wid; i < ne; i += 8u) {
    const T* p_row = p_bh + i * ne;
    T* sm_row = s_P + i * LD;
    if (lane < ne)
      sm_row[lane] = vg_ldcs(p_row + lane);
    if (lane + 32u < ne)
      sm_row[lane + 32u] = vg_ldcs(p_row + lane + 32u);
    if constexpr (!kSmallNe) {
      if (lane + 64u < ne)
        sm_row[lane + 64u] = vg_ldcs(p_row + lane + 64u);
      if (lane + 96u < ne)
        sm_row[lane + 96u] = vg_ldcs(p_row + lane + 96u);
    }
  }

  // 2. Phase 1: `dV = s_P^T @ s_dO` tiled (`4x4` FP32 / `2x4` FP64 register-tiled!).
  constexpr unsigned int kDVTile = kFullVT ? kVDim : 16u;
  constexpr unsigned int kDVLd = kDVTile + 1u;
  constexpr unsigned int kC4 = kDVTile >> 2;
  constexpr unsigned int kJStep = std::is_same_v<T, float> ? 4u : 2u;
  const T* dO_b = dOut + (b * ne) * d_v + h * kVDim;
  T* dV_b = dV_out + (b * ne) * dv_stride + h * kVDim;
  const unsigned int n_jt = (ne + kJStep - 1u) / kJStep;
  const unsigned int n_dv_tasks = n_jt * kC4;

  auto store_dv4 = [&](T* dst, T c0, T c1, T c2, T c3) {
    if constexpr (std::is_same_v<T, float>) {
      if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
        *reinterpret_cast<float4*>(dst) = make_float4(c0, c1, c2, c3);
        return;
      }
    } else {
      if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) {
        reinterpret_cast<double2*>(dst)[0] = make_double2(c0, c1);
        reinterpret_cast<double2*>(dst)[1] = make_double2(c2, c3);
        return;
      }
    }
    dst[0] = c0;
    dst[1] = c1;
    dst[2] = c2;
    dst[3] = c3;
  };

  for (unsigned int v0 = 0u; v0 < kVDim; v0 += kDVTile) {
    for (unsigned int idx = tid; idx < ne * kDVTile; idx += 256u) {
      const unsigned int i = idx / kDVTile;
      const unsigned int d = idx % kDVTile;
      s_buf[i * kDVLd + d] = dO_b[i * d_v + v0 + d];
    }
    __syncthreads();

    if (ne <= 32u) {
      const unsigned int n_dv1 = ne * kC4;
      for (unsigned int t = tid; t < n_dv1; t += 256u) {
        const unsigned int j0 = t / kC4;
        const unsigned int d0 = (t % kC4) << 2;
        T a0 = T(0), a1 = T(0), a2 = T(0), a3 = T(0);
        for (unsigned int i = 0u; i < ne; ++i) {
          const T p0 = s_P[i * LD + j0];
          const T* doi = s_buf + i * kDVLd + d0;
          a0 = vg_fma(p0, doi[0], a0);
          a1 = vg_fma(p0, doi[1], a1);
          a2 = vg_fma(p0, doi[2], a2);
          a3 = vg_fma(p0, doi[3], a3);
        }
        store_dv4(dV_b + j0 * dv_stride + v0 + d0, a0, a1, a2, a3);
      }
    } else {
      for (unsigned int t = tid; t < n_dv_tasks; t += 256u) {
        const unsigned int j0 = (t / kC4) * kJStep;
        const unsigned int d0 = (t % kC4) << 2;
        if constexpr (kJStep == 4u) {
          const bool h1 = (j0 + 1u < ne), h2 = (j0 + 2u < ne), h3 = (j0 + 3u < ne);
          T a00 = T(0), a01 = T(0), a02 = T(0), a03 = T(0);
          T a10 = T(0), a11 = T(0), a12 = T(0), a13 = T(0);
          T a20 = T(0), a21 = T(0), a22 = T(0), a23 = T(0);
          T a30 = T(0), a31 = T(0), a32 = T(0), a33 = T(0);
          for (unsigned int i = 0u; i < ne; ++i) {
            const T* pi = s_P + i * LD + j0;
            const T p0 = pi[0];
            const T p1 = h1 ? pi[1] : T(0);
            const T p2 = h2 ? pi[2] : T(0);
            const T p3 = h3 ? pi[3] : T(0);
            const T* doi = s_buf + i * kDVLd + d0;
            const T o0 = doi[0], o1 = doi[1], o2 = doi[2], o3 = doi[3];
            a00 = vg_fma(p0, o0, a00);
            a01 = vg_fma(p0, o1, a01);
            a02 = vg_fma(p0, o2, a02);
            a03 = vg_fma(p0, o3, a03);
            a10 = vg_fma(p1, o0, a10);
            a11 = vg_fma(p1, o1, a11);
            a12 = vg_fma(p1, o2, a12);
            a13 = vg_fma(p1, o3, a13);
            a20 = vg_fma(p2, o0, a20);
            a21 = vg_fma(p2, o1, a21);
            a22 = vg_fma(p2, o2, a22);
            a23 = vg_fma(p2, o3, a23);
            a30 = vg_fma(p3, o0, a30);
            a31 = vg_fma(p3, o1, a31);
            a32 = vg_fma(p3, o2, a32);
            a33 = vg_fma(p3, o3, a33);
          }
          store_dv4(dV_b + j0 * dv_stride + v0 + d0, a00, a01, a02, a03);
          if (h1)
            store_dv4(dV_b + (j0 + 1u) * dv_stride + v0 + d0, a10, a11, a12, a13);
          if (h2)
            store_dv4(dV_b + (j0 + 2u) * dv_stride + v0 + d0, a20, a21, a22, a23);
          if (h3)
            store_dv4(dV_b + (j0 + 3u) * dv_stride + v0 + d0, a30, a31, a32, a33);
        } else {
          const bool h1 = (j0 + 1u < ne);
          T a00 = T(0), a01 = T(0), a02 = T(0), a03 = T(0);
          T a10 = T(0), a11 = T(0), a12 = T(0), a13 = T(0);
          for (unsigned int i = 0u; i < ne; ++i) {
            const T p0 = s_P[i * LD + j0];
            const T p1 = h1 ? s_P[i * LD + j0 + 1u] : T(0);
            const T* doi = s_buf + i * kDVLd + d0;
            const T o0 = doi[0], o1 = doi[1], o2 = doi[2], o3 = doi[3];
            a00 = vg_fma(p0, o0, a00);
            a01 = vg_fma(p0, o1, a01);
            a02 = vg_fma(p0, o2, a02);
            a03 = vg_fma(p0, o3, a03);
            a10 = vg_fma(p1, o0, a10);
            a11 = vg_fma(p1, o1, a11);
            a12 = vg_fma(p1, o2, a12);
            a13 = vg_fma(p1, o3, a13);
          }
          store_dv4(dV_b + j0 * dv_stride + v0 + d0, a00, a01, a02, a03);
          if (h1)
            store_dv4(dV_b + (j0 + 1u) * dv_stride + v0 + d0, a10, a11, a12, a13);
        }
      }
    }
    __syncthreads();
  }

  // 3. Phase 2: Compute `s_dZ` IN-PLACE over `s_P` with ZERO bank conflicts!
  const T* V_b = V + (b * ne) * v_stride + h * kVDim;
  const unsigned int j0 = lane;
  const unsigned int j1 = lane + 32u;
  const bool hj0 = (j0 < ne);
  const bool hj1 = (j1 < ne);

  if constexpr (kFullVT) {
    T* s_V_T = s_buf;
    T* s_dO_row = s_V_T + kVDim * LD;
    for (unsigned int idx = tid; idx < ne * kVDim; idx += 256u) {
      const unsigned int j = idx / kVDim;
      const unsigned int d = idx % kVDim;
      s_V_T[d * LD + j] = V_b[j * v_stride + d];
    }
    __syncthreads();

    T* my_do = s_dO_row + wid * (kVDim + 1u);
    for (unsigned int i = wid; i < ne; i += 8u) {
      const T* doi_g = dO_b + i * d_v;
#pragma unroll
      for (unsigned int d = lane; d < kVDim; d += 32u)
        my_do[d] = doi_g[d];
      __syncwarp();

      if constexpr (kSmallNe) {
        T dp0 = T(0), dp1 = T(0);
#pragma unroll 4
        for (unsigned int d0 = 0u; d0 < kVDim; d0 += 8u) {
          const T w0 = my_do[d0 + 0u], w1 = my_do[d0 + 1u], w2 = my_do[d0 + 2u], w3 = my_do[d0 + 3u];
          const T w4 = my_do[d0 + 4u], w5 = my_do[d0 + 5u], w6 = my_do[d0 + 6u], w7 = my_do[d0 + 7u];
          if (hj0) {
            dp0 = vg_fma(w0, s_V_T[(d0 + 0u) * LD + j0], dp0);
            dp0 = vg_fma(w1, s_V_T[(d0 + 1u) * LD + j0], dp0);
            dp0 = vg_fma(w2, s_V_T[(d0 + 2u) * LD + j0], dp0);
            dp0 = vg_fma(w3, s_V_T[(d0 + 3u) * LD + j0], dp0);
            dp0 = vg_fma(w4, s_V_T[(d0 + 4u) * LD + j0], dp0);
            dp0 = vg_fma(w5, s_V_T[(d0 + 5u) * LD + j0], dp0);
            dp0 = vg_fma(w6, s_V_T[(d0 + 6u) * LD + j0], dp0);
            dp0 = vg_fma(w7, s_V_T[(d0 + 7u) * LD + j0], dp0);
          }
          if (hj1) {
            dp1 = vg_fma(w0, s_V_T[(d0 + 0u) * LD + j1], dp1);
            dp1 = vg_fma(w1, s_V_T[(d0 + 1u) * LD + j1], dp1);
            dp1 = vg_fma(w2, s_V_T[(d0 + 2u) * LD + j1], dp1);
            dp1 = vg_fma(w3, s_V_T[(d0 + 3u) * LD + j1], dp1);
            dp1 = vg_fma(w4, s_V_T[(d0 + 4u) * LD + j1], dp1);
            dp1 = vg_fma(w5, s_V_T[(d0 + 5u) * LD + j1], dp1);
            dp1 = vg_fma(w6, s_V_T[(d0 + 6u) * LD + j1], dp1);
            dp1 = vg_fma(w7, s_V_T[(d0 + 7u) * LD + j1], dp1);
          }
        }
        T* p_sm = s_P + i * LD;
        T p0 = T(0), p1 = T(0), dot_p = T(0);
        if (hj0) {
          p0 = p_sm[j0];
          dot_p = vg_fma(p0, dp0, dot_p);
        }
        if (hj1) {
          p1 = p_sm[j1];
          dot_p = vg_fma(p1, dp1, dot_p);
        }
        dot_p = vg_warp_sum<T>(dot_p);
        if (hj0)
          p_sm[j0] = p0 * (dp0 - dot_p);
        if (hj1)
          p_sm[j1] = p1 * (dp1 - dot_p);
      } else {
        const unsigned int j2 = lane + 64u, j3 = lane + 96u;
        const bool hj2 = (j2 < ne), hj3 = (j3 < ne);
        T dp0 = T(0), dp1 = T(0), dp2 = T(0), dp3 = T(0);
        for (unsigned int d0 = 0u; d0 < kVDim; d0 += 8u) {
          const T w0 = my_do[d0 + 0u], w1 = my_do[d0 + 1u], w2 = my_do[d0 + 2u], w3 = my_do[d0 + 3u];
          const T w4 = my_do[d0 + 4u], w5 = my_do[d0 + 5u], w6 = my_do[d0 + 6u], w7 = my_do[d0 + 7u];
          if (hj0) {
            dp0 = vg_fma(w0, s_V_T[(d0 + 0u) * LD + j0], dp0);
            dp0 = vg_fma(w1, s_V_T[(d0 + 1u) * LD + j0], dp0);
            dp0 = vg_fma(w2, s_V_T[(d0 + 2u) * LD + j0], dp0);
            dp0 = vg_fma(w3, s_V_T[(d0 + 3u) * LD + j0], dp0);
            dp0 = vg_fma(w4, s_V_T[(d0 + 4u) * LD + j0], dp0);
            dp0 = vg_fma(w5, s_V_T[(d0 + 5u) * LD + j0], dp0);
            dp0 = vg_fma(w6, s_V_T[(d0 + 6u) * LD + j0], dp0);
            dp0 = vg_fma(w7, s_V_T[(d0 + 7u) * LD + j0], dp0);
          }
          if (hj1) {
            dp1 = vg_fma(w0, s_V_T[(d0 + 0u) * LD + j1], dp1);
            dp1 = vg_fma(w1, s_V_T[(d0 + 1u) * LD + j1], dp1);
            dp1 = vg_fma(w2, s_V_T[(d0 + 2u) * LD + j1], dp1);
            dp1 = vg_fma(w3, s_V_T[(d0 + 3u) * LD + j1], dp1);
            dp1 = vg_fma(w4, s_V_T[(d0 + 4u) * LD + j1], dp1);
            dp1 = vg_fma(w5, s_V_T[(d0 + 5u) * LD + j1], dp1);
            dp1 = vg_fma(w6, s_V_T[(d0 + 6u) * LD + j1], dp1);
            dp1 = vg_fma(w7, s_V_T[(d0 + 7u) * LD + j1], dp1);
          }
          if (hj2) {
            dp2 = vg_fma(w0, s_V_T[(d0 + 0u) * LD + j2], dp2);
            dp2 = vg_fma(w1, s_V_T[(d0 + 1u) * LD + j2], dp2);
            dp2 = vg_fma(w2, s_V_T[(d0 + 2u) * LD + j2], dp2);
            dp2 = vg_fma(w3, s_V_T[(d0 + 3u) * LD + j2], dp2);
            dp2 = vg_fma(w4, s_V_T[(d0 + 4u) * LD + j2], dp2);
            dp2 = vg_fma(w5, s_V_T[(d0 + 5u) * LD + j2], dp2);
            dp2 = vg_fma(w6, s_V_T[(d0 + 6u) * LD + j2], dp2);
            dp2 = vg_fma(w7, s_V_T[(d0 + 7u) * LD + j2], dp2);
          }
          if (hj3) {
            dp3 = vg_fma(w0, s_V_T[(d0 + 0u) * LD + j3], dp3);
            dp3 = vg_fma(w1, s_V_T[(d0 + 1u) * LD + j3], dp3);
            dp3 = vg_fma(w2, s_V_T[(d0 + 2u) * LD + j3], dp3);
            dp3 = vg_fma(w3, s_V_T[(d0 + 3u) * LD + j3], dp3);
            dp3 = vg_fma(w4, s_V_T[(d0 + 4u) * LD + j3], dp3);
            dp3 = vg_fma(w5, s_V_T[(d0 + 5u) * LD + j3], dp3);
            dp3 = vg_fma(w6, s_V_T[(d0 + 6u) * LD + j3], dp3);
            dp3 = vg_fma(w7, s_V_T[(d0 + 7u) * LD + j3], dp3);
          }
        }
        T* p_sm = s_P + i * LD;
        T p0 = T(0), p1 = T(0), p2 = T(0), p3 = T(0), dot_p = T(0);
        if (hj0) {
          p0 = p_sm[j0];
          dot_p = vg_fma(p0, dp0, dot_p);
        }
        if (hj1) {
          p1 = p_sm[j1];
          dot_p = vg_fma(p1, dp1, dot_p);
        }
        if (hj2) {
          p2 = p_sm[j2];
          dot_p = vg_fma(p2, dp2, dot_p);
        }
        if (hj3) {
          p3 = p_sm[j3];
          dot_p = vg_fma(p3, dp3, dot_p);
        }
        dot_p = vg_warp_sum<T>(dot_p);
        if (hj0)
          p_sm[j0] = p0 * (dp0 - dot_p);
        if (hj1)
          p_sm[j1] = p1 * (dp1 - dot_p);
        if (hj2)
          p_sm[j2] = p2 * (dp2 - dot_p);
        if (hj3)
          p_sm[j3] = p3 * (dp3 - dot_p);
      }
    }
  } else {
    const unsigned int j2 = lane + 64u, j3 = lane + 96u;
    const bool hj2 = (j2 < ne), hj3 = (j3 < ne);
    T* s_V_tile = s_buf;
    T* s_dO_row = s_V_tile + 16u * LD;
    T* my_do = s_dO_row + wid * 17u;
    for (unsigned int i_base = 0u; i_base < ne; i_base += 8u) {
      const unsigned int i = i_base + wid;
      const bool active = (i < ne);
      T dp0 = T(0), dp1 = T(0), dp2 = T(0), dp3 = T(0);
      for (unsigned int v0 = 0u; v0 < kVDim; v0 += 16u) {
        for (unsigned int idx = tid; idx < ne * 16u; idx += 256u) {
          const unsigned int j = idx >> 4;
          const unsigned int d = idx & 15u;
          s_V_tile[d * LD + j] = V_b[j * v_stride + v0 + d];
        }
        if (active && lane < 16u)
          my_do[lane] = dO_b[i * d_v + v0 + lane];
        __syncthreads();
        if (active) {
          for (unsigned int d0 = 0u; d0 < 16u; d0 += 8u) {
            const T w0 = my_do[d0 + 0u], w1 = my_do[d0 + 1u], w2 = my_do[d0 + 2u], w3 = my_do[d0 + 3u];
            const T w4 = my_do[d0 + 4u], w5 = my_do[d0 + 5u], w6 = my_do[d0 + 6u], w7 = my_do[d0 + 7u];
            if (hj0) {
              dp0 = vg_fma(w0, s_V_tile[(d0 + 0u) * LD + j0], dp0);
              dp0 = vg_fma(w1, s_V_tile[(d0 + 1u) * LD + j0], dp0);
              dp0 = vg_fma(w2, s_V_tile[(d0 + 2u) * LD + j0], dp0);
              dp0 = vg_fma(w3, s_V_tile[(d0 + 3u) * LD + j0], dp0);
              dp0 = vg_fma(w4, s_V_tile[(d0 + 4u) * LD + j0], dp0);
              dp0 = vg_fma(w5, s_V_tile[(d0 + 5u) * LD + j0], dp0);
              dp0 = vg_fma(w6, s_V_tile[(d0 + 6u) * LD + j0], dp0);
              dp0 = vg_fma(w7, s_V_tile[(d0 + 7u) * LD + j0], dp0);
            }
            if (hj1) {
              dp1 = vg_fma(w0, s_V_tile[(d0 + 0u) * LD + j1], dp1);
              dp1 = vg_fma(w1, s_V_tile[(d0 + 1u) * LD + j1], dp1);
              dp1 = vg_fma(w2, s_V_tile[(d0 + 2u) * LD + j1], dp1);
              dp1 = vg_fma(w3, s_V_tile[(d0 + 3u) * LD + j1], dp1);
              dp1 = vg_fma(w4, s_V_tile[(d0 + 4u) * LD + j1], dp1);
              dp1 = vg_fma(w5, s_V_tile[(d0 + 5u) * LD + j1], dp1);
              dp1 = vg_fma(w6, s_V_tile[(d0 + 6u) * LD + j1], dp1);
              dp1 = vg_fma(w7, s_V_tile[(d0 + 7u) * LD + j1], dp1);
            }
            if (hj2) {
              dp2 = vg_fma(w0, s_V_tile[(d0 + 0u) * LD + j2], dp2);
              dp2 = vg_fma(w1, s_V_tile[(d0 + 1u) * LD + j2], dp2);
              dp2 = vg_fma(w2, s_V_tile[(d0 + 2u) * LD + j2], dp2);
              dp2 = vg_fma(w3, s_V_tile[(d0 + 3u) * LD + j2], dp2);
              dp2 = vg_fma(w4, s_V_tile[(d0 + 4u) * LD + j2], dp2);
              dp2 = vg_fma(w5, s_V_tile[(d0 + 5u) * LD + j2], dp2);
              dp2 = vg_fma(w6, s_V_tile[(d0 + 6u) * LD + j2], dp2);
              dp2 = vg_fma(w7, s_V_tile[(d0 + 7u) * LD + j2], dp2);
            }
            if (hj3) {
              dp3 = vg_fma(w0, s_V_tile[(d0 + 0u) * LD + j3], dp3);
              dp3 = vg_fma(w1, s_V_tile[(d0 + 1u) * LD + j3], dp3);
              dp3 = vg_fma(w2, s_V_tile[(d0 + 2u) * LD + j3], dp3);
              dp3 = vg_fma(w3, s_V_tile[(d0 + 3u) * LD + j3], dp3);
              dp3 = vg_fma(w4, s_V_tile[(d0 + 4u) * LD + j3], dp3);
              dp3 = vg_fma(w5, s_V_tile[(d0 + 5u) * LD + j3], dp3);
              dp3 = vg_fma(w6, s_V_tile[(d0 + 6u) * LD + j3], dp3);
              dp3 = vg_fma(w7, s_V_tile[(d0 + 7u) * LD + j3], dp3);
            }
          }
        }
        __syncthreads();
      }
      if (active) {
        T* p_sm = s_P + i * LD;
        T p0 = T(0), p1 = T(0), p2 = T(0), p3 = T(0), dot_p = T(0);
        if (hj0) {
          p0 = p_sm[j0];
          dot_p = vg_fma(p0, dp0, dot_p);
        }
        if (hj1) {
          p1 = p_sm[j1];
          dot_p = vg_fma(p1, dp1, dot_p);
        }
        if (hj2) {
          p2 = p_sm[j2];
          dot_p = vg_fma(p2, dp2, dot_p);
        }
        if (hj3) {
          p3 = p_sm[j3];
          dot_p = vg_fma(p3, dp3, dot_p);
        }
        dot_p = vg_warp_sum<T>(dot_p);
        if (hj0)
          p_sm[j0] = p0 * (dp0 - dot_p);
        if (hj1)
          p_sm[j1] = p1 * (dp1 - dot_p);
        if (hj2)
          p_sm[j2] = p2 * (dp2 - dot_p);
        if (hj3)
          p_sm[j3] = p3 * (dp3 - dot_p);
      }
    }
  }
  __syncthreads();

  // 4. Phase 3: Load `s_Q` & `s_K` into dead `s_buf` + emit `d_b_u_all` + compute `dQ, dK`!
  T* s_Q = s_buf;
  T* s_K = s_Q + ne * kQk;
  const T* Q_b = Q + (b * ne) * q_stride + h * kQk;
  const T* K_b = K + (b * ne) * k_stride + h * kQk;
  for (unsigned int idx = tid; idx < ne * kQk; idx += 256u) {
    const unsigned int i = idx / kQk;
    const unsigned int m = idx % kQk;
    s_Q[idx] = Q_b[i * q_stride + m];
    s_K[idx] = K_b[i * k_stride + m];
  }
  if (d_b_u_all != nullptr && n_upairs > 0u) {
    const unsigned int h_col = bias_col0 + h;
    if (bias_head_major) {
      T* dbu_b = d_b_u_all + (b * bias_ld + h_col) * static_cast<std::size_t>(n_upairs);
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 8u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          dbu_b[row0 + (j - i - 1u)] = s_P[i * LD + j] + s_P[j * LD + i];
        }
      }
    } else {
      T* dbu_b = d_b_u_all + (b * n_upairs) * bias_ld + h_col;
      for (unsigned int i = wid; i + 1u < ne; i += 8u) {
        const unsigned int row0 = upair_row_start_u32(i, ne);
        for (unsigned int j = i + 1u + lane; j < ne; j += 32u) {
          dbu_b[(row0 + (j - i - 1u)) * bias_ld] = s_P[i * LD + j] + s_P[j * LD + i];
        }
      }
    }
  }
  if (dB_ordered != nullptr) {
    T* dbo_b = dB_ordered + (b * static_cast<std::size_t>(ne) * ne) * H + h;
    for (unsigned int i = wid; i < ne; i += 8u) {
      const T* dz_i = s_P + i * LD;
      T* dbo_i = dbo_b + (static_cast<std::size_t>(i) * ne) * H;
      for (unsigned int j = lane; j < ne; j += 32u) {
        dbo_i[static_cast<std::size_t>(j) * H] = dz_i[j];
      }
    }
  }
  __syncthreads();

  T* dQ_b = dQ_out + (b * ne) * dq_stride + h * kQk;
  T* dK_b = dK_out + (b * ne) * dk_stride + h * kQk;
  for (unsigned int idx = tid; idx < ne * (kQk / 2); idx += 256u) {
    const unsigned int i = idx / (kQk / 2);
    const unsigned int m0 = (idx % (kQk / 2)) * 2;
    const T* dz_i = s_P + i * LD;
    T q0 = T(0), q1 = T(0), k0 = T(0), k1 = T(0);
    for (unsigned int j = 0u; j < ne; ++j) {
      const T dz_ij = dz_i[j];
      const T* kj = s_K + j * kQk + m0;
      q0 = vg_fma(dz_ij, kj[0], q0);
      q1 = vg_fma(dz_ij, kj[1], q1);
      const T dz_ji = s_P[j * LD + i];
      const T* qj = s_Q + j * kQk + m0;
      k0 = vg_fma(dz_ji, qj[0], k0);
      k1 = vg_fma(dz_ji, qj[1], k1);
    }
    T* dq_dst = dQ_b + i * dq_stride + m0;
    T* dk_dst = dK_b + i * dk_stride + m0;
    if constexpr (std::is_same_v<T, double>) {
      if ((reinterpret_cast<std::uintptr_t>(dq_dst) & 15u) == 0u) {
        *reinterpret_cast<double2*>(dq_dst) = make_double2(q0 * dq_scale, q1 * dq_scale);
      } else {
        dq_dst[0] = q0 * dq_scale;
        dq_dst[1] = q1 * dq_scale;
      }
      if ((reinterpret_cast<std::uintptr_t>(dk_dst) & 15u) == 0u) {
        *reinterpret_cast<double2*>(dk_dst) = make_double2(k0, k1);
      } else {
        dk_dst[0] = k0;
        dk_dst[1] = k1;
      }
    } else {
      dq_dst[0] = q0 * dq_scale;
      dq_dst[1] = q1 * dq_scale;
      dk_dst[0] = k0;
      dk_dst[1] = k1;
    }
  }
}

template <typename T>
inline unsigned int pick_attn_fwd_q8v64_vtile(CudaContext& ctx, std::size_t ne) {
  const std::size_t LD = ne | std::size_t{1};
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t smem64 = (ne * LD + std::max(ne * 8 + 8 * LD, ne * 65)) * sizeof(T);
  if (smem64 + 256 <= def_smem)
    return 64u;
  const std::size_t smem32 = (ne * LD + std::max(ne * 8 + 8 * LD, ne * 33)) * sizeof(T);
  if (smem32 + 256 <= def_smem)
    return 32u;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  if (smem64 + 256 <= max_smem && std::is_same_v<T, float>)
    return 64u;
  if (smem32 + 256 <= max_smem)
    return 32u;
  const std::size_t smem16 = (ne * LD + std::max(ne * 8 + 8 * LD, ne * 17)) * sizeof(T);
  if (smem16 + 256 <= max_smem)
    return 16u;
  return 0u;
}

// One block per head. Reuse the padded score scratch across Q/K and full V tiles.
template <typename T, unsigned int kQk, unsigned int kVDim>
inline std::size_t qkv_fwd_smem_bytes(std::size_t ne) {
  const std::size_t ld = ne | std::size_t{1};
  const std::size_t p1 = static_cast<std::size_t>(kQk) * (ne + ld);
  const std::size_t p2 = ne * static_cast<std::size_t>(kVDim + 1u);
  return (ne * ld + std::max(p1, p2)) * sizeof(T);
}

template <typename T, unsigned int kQk, unsigned int kVDim>
inline std::size_t qkv_bwd_smem_bytes(std::size_t ne) {
  const std::size_t ld = ne | std::size_t{1};
  const std::size_t p1 = ne * static_cast<std::size_t>(kVDim + 1u);
  const std::size_t p2 = static_cast<std::size_t>(kVDim) * ld + 8u * static_cast<std::size_t>(kVDim + 1u);
  const std::size_t p3 = 2u * ne * static_cast<std::size_t>(kQk);
  return (ne * ld + std::max(p1, std::max(p2, p3))) * sizeof(T);
}

template <typename T>
inline std::size_t q64v64_smem_bytes(std::size_t ne) {
  return std::max(qkv_fwd_smem_bytes<T, 64u, 64u>(ne), qkv_bwd_smem_bytes<T, 64u, 64u>(ne));
}

template <typename T>
inline bool can_use_attn_fwd_smem(CudaContext& ctx, std::size_t ne, std::size_t qk_dim, std::size_t v_dim) {
  if (ne > 0 && ne <= 64) {
    if (qk_dim == 64 && v_dim == 64) {
      return configure_vg_smem<141, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 64u, true, 64u, 64u>,
                                       qkv_fwd_smem_bytes<T, 64u, 64u>(ne));
    }
    if (qk_dim == 32 && v_dim == 32) {
      return configure_vg_smem<143, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 32u, true, 32u, 32u>,
                                       qkv_fwd_smem_bytes<T, 32u, 32u>(ne));
    }
    if (qk_dim == 48 && v_dim == 48) {
      return configure_vg_smem<145, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 48u, true, 48u, 48u>,
                                       qkv_fwd_smem_bytes<T, 48u, 48u>(ne));
    }
  }
  if (ne == 0 || ne > 128 || qk_dim == 0 || qk_dim > 16 || v_dim == 0 || v_dim > 128)
    return false;
  const std::size_t LD = ne | std::size_t{1};
  if (ne <= 64 && qk_dim == 8 && v_dim == 16) {
    const std::size_t smem = (ne * 8 + 8 * LD + ne * 17 + ne * LD) * sizeof(T);
    return configure_vg_smem<111, T>(ctx, valgrad_attn_fwd_smem_q8v16_kernel<T>, smem);
  }
  if (qk_dim == 8 && v_dim == 64) {
    const unsigned int vt = pick_attn_fwd_q8v64_vtile<T>(ctx, ne);
    const bool small = (ne <= 64);
    if (vt == 64u) {
      const std::size_t smem = (ne * LD + std::max(ne * 8 + 8 * LD, ne * 65)) * sizeof(T);
      return small ? configure_vg_smem<121, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 64u, true>, smem)
                   : configure_vg_smem<131, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 64u, false>, smem);
    } else if (vt == 32u) {
      const std::size_t smem = (ne * LD + std::max(ne * 8 + 8 * LD, ne * 33)) * sizeof(T);
      return small ? configure_vg_smem<122, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 32u, true>, smem)
                   : configure_vg_smem<132, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 32u, false>, smem);
    } else if (vt == 16u) {
      const std::size_t smem = (ne * LD + std::max(ne * 8 + 8 * LD, ne * 17)) * sizeof(T);
      return small ? configure_vg_smem<123, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 16u, true>, smem)
                   : configure_vg_smem<133, T>(ctx, valgrad_attn_fwd_smem_v64_kernel<T, 16u, false>, smem);
    }
    return false;
  }
  if (ne > 96 || v_dim > 32)
    return false;
  const std::size_t smem = (2 * ne * qk_dim + ne * v_dim + ne * LD) * sizeof(T);
  return configure_vg_smem<101, T>(ctx, valgrad_attn_fwd_smem_kernel<T>, smem);
}

template <typename T>
inline void launch_attn_fwd_smem(CudaContext& ctx,
                                 std::size_t B_c,
                                 std::size_t ne,
                                 std::size_t H,
                                 std::size_t qk_dim,
                                 std::size_t v_dim,
                                 const T* Q,
                                 const T* K,
                                 const T* V,
                                 std::size_t q_stride,
                                 std::size_t k_stride,
                                 std::size_t v_stride,
                                 const T* b_u_all,
                                 std::size_t bias_ld,
                                 std::size_t bias_col0,
                                 T* out,
                                 bool accum_out,
                                 T* probs_out,
                                 bool bias_head_major = false) {
  const std::size_t LD = ne | std::size_t{1};
  if (qk_dim == 64 && v_dim == 64) {
    valgrad_attn_fwd_smem_v64_kernel<T, 64u, true, 64u, 64u>
        <<<static_cast<unsigned int>(B_c * H), 256, qkv_fwd_smem_bytes<T, 64u, 64u>(ne), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
            static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride),
            static_cast<unsigned int>(v_stride), b_u_all, static_cast<unsigned int>(bias_ld),
            static_cast<unsigned int>(bias_col0), bias_head_major, out, accum_out, probs_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (qk_dim == 32 && v_dim == 32) {
    valgrad_attn_fwd_smem_v64_kernel<T, 32u, true, 32u, 32u>
        <<<static_cast<unsigned int>(B_c * H), 256, qkv_fwd_smem_bytes<T, 32u, 32u>(ne), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
            static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride),
            static_cast<unsigned int>(v_stride), b_u_all, static_cast<unsigned int>(bias_ld),
            static_cast<unsigned int>(bias_col0), bias_head_major, out, accum_out, probs_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (qk_dim == 48 && v_dim == 48) {
    valgrad_attn_fwd_smem_v64_kernel<T, 48u, true, 48u, 48u>
        <<<static_cast<unsigned int>(B_c * H), 256, qkv_fwd_smem_bytes<T, 48u, 48u>(ne), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
            static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride),
            static_cast<unsigned int>(v_stride), b_u_all, static_cast<unsigned int>(bias_ld),
            static_cast<unsigned int>(bias_col0), bias_head_major, out, accum_out, probs_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (ne <= 64 && qk_dim == 8 && v_dim == 16) {
    const std::size_t smem = (ne * 8 + 8 * LD + ne * 17 + ne * LD) * sizeof(T);
    valgrad_attn_fwd_smem_q8v16_kernel<T><<<static_cast<unsigned int>(B_c * H), 256, smem, ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V, static_cast<unsigned int>(q_stride),
        static_cast<unsigned int>(k_stride), static_cast<unsigned int>(v_stride), b_u_all,
        static_cast<unsigned int>(bias_ld), static_cast<unsigned int>(bias_col0), bias_head_major, out, accum_out,
        probs_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (qk_dim == 8 && v_dim == 64) {
    const unsigned int vt = pick_attn_fwd_q8v64_vtile<T>(ctx, ne);
    const bool small = (ne <= 64);
    auto run_fwd = [&](auto vt_tag, auto sm_tag) {
      constexpr unsigned int kVT = decltype(vt_tag)::value;
      constexpr bool kSm = decltype(sm_tag)::value;
      const std::size_t smem = (ne * LD + std::max<std::size_t>(ne * 8 + 8 * LD, ne * (kVT + 1))) * sizeof(T);
      valgrad_attn_fwd_smem_v64_kernel<T, kVT, kSm><<<static_cast<unsigned int>(B_c * H), 256, smem, ctx.stream()>>>(
          B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
          static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride), static_cast<unsigned int>(v_stride),
          b_u_all, static_cast<unsigned int>(bias_ld), static_cast<unsigned int>(bias_col0), bias_head_major, out,
          accum_out, probs_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    };
    if (vt == 64u) {
      if (small)
        run_fwd(std::integral_constant<unsigned int, 64u>{}, std::true_type{});
      else
        run_fwd(std::integral_constant<unsigned int, 64u>{}, std::false_type{});
    } else if (vt == 32u) {
      if (small)
        run_fwd(std::integral_constant<unsigned int, 32u>{}, std::true_type{});
      else
        run_fwd(std::integral_constant<unsigned int, 32u>{}, std::false_type{});
    } else {
      if (small)
        run_fwd(std::integral_constant<unsigned int, 16u>{}, std::true_type{});
      else
        run_fwd(std::integral_constant<unsigned int, 16u>{}, std::false_type{});
    }
    return;
  }
  const std::size_t smem = (2 * ne * qk_dim + ne * v_dim + ne * LD) * sizeof(T);
  valgrad_attn_fwd_smem_kernel<T><<<static_cast<unsigned int>(B_c * H), 256, smem, ctx.stream()>>>(
      B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), static_cast<unsigned int>(qk_dim),
      static_cast<unsigned int>(v_dim), Q, K, V, static_cast<unsigned int>(q_stride),
      static_cast<unsigned int>(k_stride), static_cast<unsigned int>(v_stride), b_u_all,
      static_cast<unsigned int>(bias_ld), static_cast<unsigned int>(bias_col0), bias_head_major, out, accum_out,
      probs_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
inline int pick_attn_bwd_q8v64_mode(CudaContext& ctx, std::size_t ne) {
  const std::size_t LD = ne | std::size_t{1};
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t full_buf = std::max<std::size_t>(ne * 65, 64 * LD + 8 * 65);
  const std::size_t smem_full = (ne * LD + full_buf) * sizeof(T);
  if (smem_full + 256 <= max_smem)
    return 2;  // kFullVT = true
  const std::size_t low_buf = std::max<std::size_t>(ne * 17, 16 * LD + 8 * 17);
  const std::size_t smem_low = (ne * LD + low_buf) * sizeof(T);
  if (smem_low + 256 <= max_smem)
    return 1;  // kFullVT = false
  return 0;
}

template <typename T>
inline bool can_use_attn_bwd_smem(CudaContext& ctx, std::size_t ne, std::size_t qk_dim, std::size_t v_dim) {
  if (ne > 0 && ne <= 64) {
    if (qk_dim == 64 && v_dim == 64) {
      return configure_vg_smem<142, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, true, true, 64u, 64u>,
                                       qkv_bwd_smem_bytes<T, 64u, 64u>(ne));
    }
    if (qk_dim == 32 && v_dim == 32) {
      return configure_vg_smem<144, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, true, true, 32u, 32u>,
                                       qkv_bwd_smem_bytes<T, 32u, 32u>(ne));
    }
    if (qk_dim == 48 && v_dim == 48) {
      return configure_vg_smem<146, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, true, true, 48u, 48u>,
                                       qkv_bwd_smem_bytes<T, 48u, 48u>(ne));
    }
  }
  if (ne == 0 || ne > 128 || qk_dim == 0 || qk_dim > 16 || v_dim == 0 || v_dim > 128)
    return false;
  const std::size_t LD = ne | std::size_t{1};
  if (ne <= 64 && qk_dim == 8 && v_dim == 16) {
    const std::size_t smem = (ne * LD + 16 * LD + ne * 17) * sizeof(T);
    return configure_vg_smem<112, T>(ctx, valgrad_attn_bwd_smem_q8v16_kernel<T>, smem);
  }
  if (qk_dim == 8 && v_dim == 64) {
    const int mode = pick_attn_bwd_q8v64_mode<T>(ctx, ne);
    const bool small = (ne <= 64);
    if (mode == 2) {
      const std::size_t smem = (ne * LD + std::max<std::size_t>(ne * 65, 64 * LD + 8 * 65)) * sizeof(T);
      return small ? configure_vg_smem<124, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, true, true>, smem)
                   : configure_vg_smem<134, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, true, false>, smem);
    } else if (mode == 1) {
      const std::size_t smem = (ne * LD + std::max<std::size_t>(ne * 17, 16 * LD + 8 * 17)) * sizeof(T);
      return small ? configure_vg_smem<125, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, false, true>, smem)
                   : configure_vg_smem<135, T>(ctx, valgrad_attn_bwd_smem_v64_kernel<T, false, false>, smem);
    }
    return false;
  }
  if (ne > 96 || v_dim > 32)
    return false;
  const std::size_t buf_elems = std::max(2 * ne * v_dim, 2 * ne * qk_dim);
  const std::size_t smem = (ne * LD + buf_elems) * sizeof(T);
  return configure_vg_smem<102, T>(ctx, valgrad_attn_bwd_smem_kernel<T>, smem);
}

template <typename T>
inline void launch_attn_bwd_smem(CudaContext& ctx,
                                 std::size_t B_c,
                                 std::size_t ne,
                                 std::size_t H,
                                 std::size_t qk_dim,
                                 std::size_t v_dim,
                                 const T* Q,
                                 const T* K,
                                 const T* V,
                                 std::size_t q_stride,
                                 std::size_t k_stride,
                                 std::size_t v_stride,
                                 const T* P_probs,
                                 const T* dOut,
                                 T dq_scale,
                                 T* dQ_out,
                                 T* dK_out,
                                 T* dV_out,
                                 std::size_t dq_stride,
                                 std::size_t dk_stride,
                                 std::size_t dv_stride,
                                 T* d_b_u_all,
                                 std::size_t bias_ld,
                                 std::size_t bias_col0,
                                 bool bias_head_major = false,
                                 T* dB_ordered = nullptr) {
  const std::size_t LD = ne | std::size_t{1};
  if (qk_dim == 64 && v_dim == 64) {
    valgrad_attn_bwd_smem_v64_kernel<T, true, true, 64u, 64u>
        <<<static_cast<unsigned int>(B_c * H), 256, qkv_bwd_smem_bytes<T, 64u, 64u>(ne), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
            static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride),
            static_cast<unsigned int>(v_stride), P_probs, dOut, dq_scale, dQ_out, dK_out, dV_out,
            static_cast<unsigned int>(dq_stride), static_cast<unsigned int>(dk_stride),
            static_cast<unsigned int>(dv_stride), d_b_u_all, static_cast<unsigned int>(bias_ld),
            static_cast<unsigned int>(bias_col0), bias_head_major, dB_ordered);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (qk_dim == 32 && v_dim == 32) {
    valgrad_attn_bwd_smem_v64_kernel<T, true, true, 32u, 32u>
        <<<static_cast<unsigned int>(B_c * H), 256, qkv_bwd_smem_bytes<T, 32u, 32u>(ne), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
            static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride),
            static_cast<unsigned int>(v_stride), P_probs, dOut, dq_scale, dQ_out, dK_out, dV_out,
            static_cast<unsigned int>(dq_stride), static_cast<unsigned int>(dk_stride),
            static_cast<unsigned int>(dv_stride), d_b_u_all, static_cast<unsigned int>(bias_ld),
            static_cast<unsigned int>(bias_col0), bias_head_major, dB_ordered);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (qk_dim == 48 && v_dim == 48) {
    valgrad_attn_bwd_smem_v64_kernel<T, true, true, 48u, 48u>
        <<<static_cast<unsigned int>(B_c * H), 256, qkv_bwd_smem_bytes<T, 48u, 48u>(ne), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
            static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride),
            static_cast<unsigned int>(v_stride), P_probs, dOut, dq_scale, dQ_out, dK_out, dV_out,
            static_cast<unsigned int>(dq_stride), static_cast<unsigned int>(dk_stride),
            static_cast<unsigned int>(dv_stride), d_b_u_all, static_cast<unsigned int>(bias_ld),
            static_cast<unsigned int>(bias_col0), bias_head_major, dB_ordered);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (ne <= 64 && qk_dim == 8 && v_dim == 16) {
    const std::size_t smem = (ne * LD + 16 * LD + ne * 17) * sizeof(T);
    valgrad_attn_bwd_smem_q8v16_kernel<T><<<static_cast<unsigned int>(B_c * H), 256, smem, ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V, static_cast<unsigned int>(q_stride),
        static_cast<unsigned int>(k_stride), static_cast<unsigned int>(v_stride), P_probs, dOut, dq_scale, dQ_out,
        dK_out, dV_out, static_cast<unsigned int>(dq_stride), static_cast<unsigned int>(dk_stride),
        static_cast<unsigned int>(dv_stride), d_b_u_all, static_cast<unsigned int>(bias_ld),
        static_cast<unsigned int>(bias_col0), bias_head_major, dB_ordered);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (qk_dim == 8 && v_dim == 64) {
    const int mode = pick_attn_bwd_q8v64_mode<T>(ctx, ne);
    const bool small = (ne <= 64);
    auto run_bwd = [&](auto full_tag, auto sm_tag) {
      constexpr bool kFull = decltype(full_tag)::value;
      constexpr bool kSm = decltype(sm_tag)::value;
      const std::size_t smem = kFull ? (ne * LD + std::max<std::size_t>(ne * 65, 64 * LD + 8 * 65)) * sizeof(T)
                                     : (ne * LD + std::max<std::size_t>(ne * 17, 16 * LD + 8 * 17)) * sizeof(T);
      valgrad_attn_bwd_smem_v64_kernel<T, kFull, kSm><<<static_cast<unsigned int>(B_c * H), 256, smem, ctx.stream()>>>(
          B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), Q, K, V,
          static_cast<unsigned int>(q_stride), static_cast<unsigned int>(k_stride), static_cast<unsigned int>(v_stride),
          P_probs, dOut, dq_scale, dQ_out, dK_out, dV_out, static_cast<unsigned int>(dq_stride),
          static_cast<unsigned int>(dk_stride), static_cast<unsigned int>(dv_stride), d_b_u_all,
          static_cast<unsigned int>(bias_ld), static_cast<unsigned int>(bias_col0), bias_head_major, dB_ordered);
      FERMINET_CUDA_LAUNCH_CHECK();
    };
    if (mode == 2) {
      if (small)
        run_bwd(std::true_type{}, std::true_type{});
      else
        run_bwd(std::true_type{}, std::false_type{});
    } else {
      if (small)
        run_bwd(std::false_type{}, std::true_type{});
      else
        run_bwd(std::false_type{}, std::false_type{});
    }
    return;
  }
  const std::size_t buf_elems = std::max(2 * ne * v_dim, 2 * ne * qk_dim);
  const std::size_t smem = (ne * LD + buf_elems) * sizeof(T);
  valgrad_attn_bwd_smem_kernel<T><<<static_cast<unsigned int>(B_c * H), 256, smem, ctx.stream()>>>(
      B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(H), static_cast<unsigned int>(qk_dim),
      static_cast<unsigned int>(v_dim), Q, K, V, static_cast<unsigned int>(q_stride),
      static_cast<unsigned int>(k_stride), static_cast<unsigned int>(v_stride), P_probs, dOut, dq_scale, dQ_out, dK_out,
      dV_out, static_cast<unsigned int>(dq_stride), static_cast<unsigned int>(dk_stride),
      static_cast<unsigned int>(dv_stride), d_b_u_all, static_cast<unsigned int>(bias_ld),
      static_cast<unsigned int>(bias_col0), bias_head_major, dB_ordered);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// =============================================================================
// 4. Ultra-Fast 128-Thread In-Place LAPACK `DGETRI` (`32 < N <= 79`)
//    - HALF SMEM (`17.8 KB` FP32 / `34.6 KB` FP64 -> 48 warps/SM FP32, 24 warps/SM FP64!)
//    - 128 threads (`16 x 8` grid) -> 2x occupancy + 2x4 zero-spill Schur + 1-step panel/swap!
//    - Bank-conflict-free `s_panel` (`kPanelLD = 9`), precomputed `1/diag`, zero stack spills!
//    - Outputs `(A^{-1})^T` IN-PLACE coalesced without any second `N x N` SMEM matrix!
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128) void valgrad_block_slogdet_invT_dgetri_kernel(std::size_t M_mats,
                                                                                unsigned int N,
                                                                                T* __restrict__ full_A_inout,
                                                                                double* __restrict__ signs_out,
                                                                                double* __restrict__ logdets_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);  // 0..127
  const unsigned int wid = tid >> 5;                                // 0..3
  const unsigned int lane = tid & 31u;                              // 0..31
  const unsigned int ty = tid >> 3;                                 // 0..15
  const unsigned int tx = tid & 7u;                                 // 0..7
  const unsigned int nn = N * N;
  const unsigned int LD = N | 1u;
  constexpr unsigned int kNB = 8u;
  constexpr unsigned int kPanelLD = 9u;

  extern __shared__ unsigned char smem_raw[];
  int* s_piv = reinterpret_cast<int*>(smem_raw);          // [128]
  int* s_inv_piv = s_piv + 128;                           // [128]
  int* s_meta = s_inv_piv + 128;                          // [0]=piv_r,[1]=sgn,[2]=sing
  T* s_inv_diag = reinterpret_cast<T*>(smem_raw + 1056);  // [1]
  T* lu = reinterpret_cast<T*>(smem_raw + 1152);          // [N * LD]
  T* s_panel = lu + N * LD;                               // [N * 9]

  T* mat = full_A_inout + m * static_cast<std::size_t>(nn);
  bool bad_input = false;
  for (unsigned int r = wid; r < N; r += 4u) {
    const T* src = mat + r * N;
    T* dst = lu + r * LD;
    for (unsigned int c = lane; c < N; c += 32u) {
      const T v = src[c];
      if (!isfinite(v))
        bad_input = true;
      dst[c] = v;
    }
  }
  if (tid < N)
    s_piv[tid] = static_cast<int>(tid);
  if (tid == 0u) {
    s_meta[1] = 1;
    s_meta[2] = 0;
  }
  if (__syncthreads_or(bad_input)) {
    if (tid == 0u) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    for (unsigned int idx = tid; idx < nn; idx += 128u)
      mat[idx] = T(0);
    return;
  }

  // ---------------------------------------------------------------------------
  // Phase 1: Panel-Blocked LU (`kNB = 8`), 128-Thread Zero-Spill 2x4 Schur!
  // ---------------------------------------------------------------------------
  constexpr double kMinPivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;

  for (unsigned int k0 = 0u; k0 < N; k0 += kNB) {
    const unsigned int nb = ((N - k0) < kNB) ? (N - k0) : kNB;
    const unsigned int col_end = k0 + nb;

    for (unsigned int p = 0u; p < nb; ++p) {
      const unsigned int k = k0 + p;

      if (wid == 0u) {
        T best_v = T(-1);
        int best_r = static_cast<int>(k);
        for (unsigned int r = k + lane; r < N; r += 32u) {
          const T v = vg_fabs(lu[r * LD + k]);
          if (v > best_v || (v == best_v && static_cast<int>(r) < best_r)) {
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
        if (lane == 0u) {
          const double bv = static_cast<double>(best_v);
          if (!(bv >= kMinPivot) || !isfinite(bv)) {
            s_meta[2] = 1;
          } else {
            s_meta[0] = best_r;
            if (best_r != static_cast<int>(k)) {
              s_meta[1] = -s_meta[1];
              const int tp = s_piv[k];
              s_piv[k] = s_piv[best_r];
              s_piv[best_r] = tp;
            }
            const T diag = lu[static_cast<unsigned int>(best_r) * LD + k];
            if (diag < T(0))
              s_meta[1] = -s_meta[1];
            s_inv_diag[0] = T(1) / diag;
          }
        }
      }
      __syncthreads();

      if (s_meta[2] != 0) {
        if (tid == 0u) {
          signs_out[m] = 0.0;
          logdets_out[m] = -INFINITY;
        }
        for (unsigned int idx = tid; idx < nn; idx += 128u)
          mat[idx] = T(0);
        return;
      }

      const unsigned int p_row = static_cast<unsigned int>(s_meta[0]);
      if (p_row != k) {
        if (tid < N) {
          const T tmp = lu[k * LD + tid];
          lu[k * LD + tid] = lu[p_row * LD + tid];
          lu[p_row * LD + tid] = tmp;
        }
        __syncthreads();
      }

      const T inv_d = s_inv_diag[0];
      const unsigned int r = k + 1u + tid;
      if (r < N) {
        const T f = lu[r * LD + k] * inv_d;
        lu[r * LD + k] = f;
        for (unsigned int c = k + 1u; c < col_end; ++c) {
          lu[r * LD + c] = vg_fma(-f, lu[k * LD + c], lu[r * LD + c]);
        }
      }
      __syncthreads();
    }

    if (col_end < N) {
      // 1b. Zero-spill scalar-register `L_11 U_12 = A_12` (single step since `N <= 79 < 128`!).
      const unsigned int c = col_end + tid;
      if (c < N) {
        const T u0 = lu[(k0 + 0u) * LD + c];
        T u1 = lu[(k0 + 1u) * LD + c];
        u1 = vg_fma(-lu[(k0 + 1u) * LD + (k0 + 0u)], u0, u1);
        lu[(k0 + 1u) * LD + c] = u1;

        T u2 = lu[(k0 + 2u) * LD + c];
        u2 = vg_fma(-lu[(k0 + 2u) * LD + (k0 + 0u)], u0, u2);
        u2 = vg_fma(-lu[(k0 + 2u) * LD + (k0 + 1u)], u1, u2);
        lu[(k0 + 2u) * LD + c] = u2;

        T u3 = lu[(k0 + 3u) * LD + c];
        u3 = vg_fma(-lu[(k0 + 3u) * LD + (k0 + 0u)], u0, u3);
        u3 = vg_fma(-lu[(k0 + 3u) * LD + (k0 + 1u)], u1, u3);
        u3 = vg_fma(-lu[(k0 + 3u) * LD + (k0 + 2u)], u2, u3);
        lu[(k0 + 3u) * LD + c] = u3;

        T u4 = lu[(k0 + 4u) * LD + c];
        u4 = vg_fma(-lu[(k0 + 4u) * LD + (k0 + 0u)], u0, u4);
        u4 = vg_fma(-lu[(k0 + 4u) * LD + (k0 + 1u)], u1, u4);
        u4 = vg_fma(-lu[(k0 + 4u) * LD + (k0 + 2u)], u2, u4);
        u4 = vg_fma(-lu[(k0 + 4u) * LD + (k0 + 3u)], u3, u4);
        lu[(k0 + 4u) * LD + c] = u4;

        T u5 = lu[(k0 + 5u) * LD + c];
        u5 = vg_fma(-lu[(k0 + 5u) * LD + (k0 + 0u)], u0, u5);
        u5 = vg_fma(-lu[(k0 + 5u) * LD + (k0 + 1u)], u1, u5);
        u5 = vg_fma(-lu[(k0 + 5u) * LD + (k0 + 2u)], u2, u5);
        u5 = vg_fma(-lu[(k0 + 5u) * LD + (k0 + 3u)], u3, u5);
        u5 = vg_fma(-lu[(k0 + 5u) * LD + (k0 + 4u)], u4, u5);
        lu[(k0 + 5u) * LD + c] = u5;

        T u6 = lu[(k0 + 6u) * LD + c];
        u6 = vg_fma(-lu[(k0 + 6u) * LD + (k0 + 0u)], u0, u6);
        u6 = vg_fma(-lu[(k0 + 6u) * LD + (k0 + 1u)], u1, u6);
        u6 = vg_fma(-lu[(k0 + 6u) * LD + (k0 + 2u)], u2, u6);
        u6 = vg_fma(-lu[(k0 + 6u) * LD + (k0 + 3u)], u3, u6);
        u6 = vg_fma(-lu[(k0 + 6u) * LD + (k0 + 4u)], u4, u6);
        u6 = vg_fma(-lu[(k0 + 6u) * LD + (k0 + 5u)], u5, u6);
        lu[(k0 + 6u) * LD + c] = u6;

        T u7 = lu[(k0 + 7u) * LD + c];
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 0u)], u0, u7);
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 1u)], u1, u7);
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 2u)], u2, u7);
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 3u)], u3, u7);
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 4u)], u4, u7);
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 5u)], u5, u7);
        u7 = vg_fma(-lu[(k0 + 7u) * LD + (k0 + 6u)], u6, u7);
        lu[(k0 + 7u) * LD + c] = u7;
      }
      __syncthreads();

      // 1c. Zero-Spill 16x8 Thread Grid, 2x4 Register-Tiled Schur `A_22 -= L_21 U_12`!
      for (unsigned int r0 = col_end + ty; r0 < N; r0 += 32u) {
        const unsigned int r1 = r0 + 16u;
        const bool hr1 = (r1 < N);
        const T* lr0 = lu + r0 * LD + k0;
        const T* lr1 = hr1 ? (lu + r1 * LD + k0) : lr0;

        for (unsigned int c0 = col_end + tx; c0 < N; c0 += 32u) {
          const unsigned int c1 = c0 + 8u, c2 = c0 + 16u, c3 = c0 + 24u;
          const bool hc1 = (c1 < N), hc2 = (c2 < N), hc3 = (c3 < N);

          T a00 = lu[r0 * LD + c0];
          T a01 = hc1 ? lu[r0 * LD + c1] : T(0);
          T a02 = hc2 ? lu[r0 * LD + c2] : T(0);
          T a03 = hc3 ? lu[r0 * LD + c3] : T(0);

          T a10 = hr1 ? lu[r1 * LD + c0] : T(0);
          T a11 = (hr1 && hc1) ? lu[r1 * LD + c1] : T(0);
          T a12 = (hr1 && hc2) ? lu[r1 * LD + c2] : T(0);
          T a13 = (hr1 && hc3) ? lu[r1 * LD + c3] : T(0);

#pragma unroll
          for (unsigned int j = 0u; j < kNB; ++j) {
            const T l0 = lr0[j], l1 = lr1[j];
            const T* uj = lu + (k0 + j) * LD;
            const T u0 = uj[c0];
            const T u1 = hc1 ? uj[c1] : T(0);
            const T u2 = hc2 ? uj[c2] : T(0);
            const T u3 = hc3 ? uj[c3] : T(0);

            a00 = vg_fma(-l0, u0, a00);
            a01 = vg_fma(-l0, u1, a01);
            a02 = vg_fma(-l0, u2, a02);
            a03 = vg_fma(-l0, u3, a03);
            a10 = vg_fma(-l1, u0, a10);
            a11 = vg_fma(-l1, u1, a11);
            a12 = vg_fma(-l1, u2, a12);
            a13 = vg_fma(-l1, u3, a13);
          }

          lu[r0 * LD + c0] = a00;
          if (hc1)
            lu[r0 * LD + c1] = a01;
          if (hc2)
            lu[r0 * LD + c2] = a02;
          if (hc3)
            lu[r0 * LD + c3] = a03;
          if (hr1) {
            lu[r1 * LD + c0] = a10;
            if (hc1)
              lu[r1 * LD + c1] = a11;
            if (hc2)
              lu[r1 * LD + c2] = a12;
            if (hc3)
              lu[r1 * LD + c3] = a13;
          }
        }
      }
      __syncthreads();
    }
  }

  // Logdet reduction in warp 0 (overlapping inverse-piv setup in warp 1!).
  if (wid == 0u) {
    double ld_loc = 0.0;
    for (unsigned int k = lane; k < N; k += 32u) {
      ld_loc += log(fabs(static_cast<double>(lu[k * LD + k])));
    }
    ld_loc = vg_warp_sum<double>(ld_loc);
    if (lane == 0u) {
      signs_out[m] = static_cast<double>(s_meta[1]);
      logdets_out[m] = ld_loc;
    }
  } else if (wid == 1u) {
    for (unsigned int c = lane; c < N; c += 32u) {
      s_inv_piv[s_piv[c]] = static_cast<int>(c);
    }
  }
  __syncthreads();

  // ---------------------------------------------------------------------------
  // Phase 2: In-Place Blocked Upper-Triangular Inversion `U <- U^{-1}` (`1/3 N^3`!)
  // ---------------------------------------------------------------------------
  for (unsigned int k0 = 0u; k0 < N; k0 += kNB) {
    const unsigned int nb = ((N - k0) < kNB) ? (N - k0) : kNB;

    // 2a. 16x8-thread `s_panel[0:k0, 0:nb] = U_11^{-1} * U_12` (`kPanelLD=9`, 0 bank conflicts!).
    if (k0 > 0u) {
      if (tx < nb) {
        const unsigned int col = k0 + tx;
        for (unsigned int r = ty; r < k0; r += 16u) {
          const T* ur = lu + r * LD;
          T acc = T(0);
          for (unsigned int q = r; q < k0; ++q) {
            acc = vg_fma(ur[q], lu[q * LD + col], acc);
          }
          s_panel[r * kPanelLD + tx] = acc;
        }
      }
      __syncthreads();
    }

    // 2b. Invert `nb x nb` diagonal upper-triangular block `U_22 <- U_22^{-1}` in warp 0!
    if (wid == 0u) {
      if (lane < nb) {
        lu[(k0 + lane) * LD + (k0 + lane)] = T(1) / lu[(k0 + lane) * LD + (k0 + lane)];
      }
      __syncwarp();
      for (unsigned int j = 1u; j < nb; ++j) {
        T new_v = T(0);
        if (lane < j) {
          const T* ui = lu + (k0 + lane) * LD;
          T sum = T(0);
          for (unsigned int q = lane; q < j; ++q) {
            sum = vg_fma(ui[k0 + q], lu[(k0 + q) * LD + (k0 + j)], sum);
          }
          new_v = -lu[(k0 + j) * LD + (k0 + j)] * sum;
        }
        __syncwarp();
        if (lane < j) {
          lu[(k0 + lane) * LD + (k0 + j)] = new_v;
        }
        __syncwarp();
      }
    }
    __syncthreads();

    // 2c. `U_12 <- -s_panel * U_22^{-1}` (upper-triangular `q <= tx`!).
    if (k0 > 0u) {
      if (tx < nb) {
        const unsigned int col = k0 + tx;
        for (unsigned int r = ty; r < k0; r += 16u) {
          const T* sp = s_panel + r * kPanelLD;
          T acc = T(0);
          for (unsigned int q = 0u; q <= tx; ++q) {
            acc = vg_fma(sp[q], lu[(k0 + q) * LD + col], acc);
          }
          lu[r * LD + col] = -acc;
        }
      }
      __syncthreads();
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 3: In-Place Blocked `X L = U^{-1}` (LAPACK `DGETRI`, right-to-left `kNB=8`!)
  // ---------------------------------------------------------------------------
  const unsigned int num_blks = (N + kNB - 1u) >> 3;
  for (unsigned int p_blk = num_blks; p_blk-- > 0u;) {
    const unsigned int j0 = p_blk << 3;
    const unsigned int nb = ((N - j0) < kNB) ? (N - j0) : kNB;
    const unsigned int j1 = j0 + nb;

    // 3a. Copy strict lower triangle of `L[j0:N, j0:j1]` to `s_panel` and zero in `lu`.
    if (tx < nb) {
      const unsigned int col = j0 + tx;
      for (unsigned int r = j0 + ty; r < N; r += 16u) {
        const bool strict_l = (r > col);
        s_panel[(r - j0) * kPanelLD + tx] = strict_l ? lu[r * LD + col] : T(0);
        if (strict_l)
          lu[r * LD + col] = T(0);
      }
    }
    __syncthreads();

    // 3b. 2-Row Register-Tiled `lu[0:N, j0:j1] -= lu[0:N, j1:N] @ s_panel[nb:N-j0, 0:nb]`.
    if (j1 < N) {
      const unsigned int col = j0 + tx;
      for (unsigned int r0 = ty; r0 < N; r0 += 32u) {
        const unsigned int r1 = r0 + 16u;
        const bool hr1 = (r1 < N);
        const T* lr0 = lu + r0 * LD;
        const T* lr1 = hr1 ? (lu + r1 * LD) : lr0;

        T a0 = lr0[col];
        T a1 = hr1 ? lr1[col] : T(0);

        for (unsigned int k = j1; k < N; ++k) {
          const T sk = s_panel[(k - j0) * kPanelLD + tx];
          a0 = vg_fma(-lr0[k], sk, a0);
          a1 = vg_fma(-lr1[k], sk, a1);
        }
        lu[r0 * LD + col] = a0;
        if (hr1)
          lu[r1 * LD + col] = a1;
      }
      __syncthreads();
    }

    // 3c. Zero-spill scalar-register `X[:, j0:j1] L_22 = X_tmp[:, j0:j1]` (single step!).
    if (tid < N) {
      T* xr = lu + tid * LD + j0;
      if (nb == kNB) {
        T x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
        T x4 = xr[4], x5 = xr[5], x6 = xr[6], x7 = xr[7];

        x6 = vg_fma(-x7, s_panel[7u * kPanelLD + 6u], x6);

        x5 = vg_fma(-x6, s_panel[6u * kPanelLD + 5u], x5);
        x5 = vg_fma(-x7, s_panel[7u * kPanelLD + 5u], x5);

        x4 = vg_fma(-x5, s_panel[5u * kPanelLD + 4u], x4);
        x4 = vg_fma(-x6, s_panel[6u * kPanelLD + 4u], x4);
        x4 = vg_fma(-x7, s_panel[7u * kPanelLD + 4u], x4);

        x3 = vg_fma(-x4, s_panel[4u * kPanelLD + 3u], x3);
        x3 = vg_fma(-x5, s_panel[5u * kPanelLD + 3u], x3);
        x3 = vg_fma(-x6, s_panel[6u * kPanelLD + 3u], x3);
        x3 = vg_fma(-x7, s_panel[7u * kPanelLD + 3u], x3);

        x2 = vg_fma(-x3, s_panel[3u * kPanelLD + 2u], x2);
        x2 = vg_fma(-x4, s_panel[4u * kPanelLD + 2u], x2);
        x2 = vg_fma(-x5, s_panel[5u * kPanelLD + 2u], x2);
        x2 = vg_fma(-x6, s_panel[6u * kPanelLD + 2u], x2);
        x2 = vg_fma(-x7, s_panel[7u * kPanelLD + 2u], x2);

        x1 = vg_fma(-x2, s_panel[2u * kPanelLD + 1u], x1);
        x1 = vg_fma(-x3, s_panel[3u * kPanelLD + 1u], x1);
        x1 = vg_fma(-x4, s_panel[4u * kPanelLD + 1u], x1);
        x1 = vg_fma(-x5, s_panel[5u * kPanelLD + 1u], x1);
        x1 = vg_fma(-x6, s_panel[6u * kPanelLD + 1u], x1);
        x1 = vg_fma(-x7, s_panel[7u * kPanelLD + 1u], x1);

        x0 = vg_fma(-x1, s_panel[1u * kPanelLD + 0u], x0);
        x0 = vg_fma(-x2, s_panel[2u * kPanelLD + 0u], x0);
        x0 = vg_fma(-x3, s_panel[3u * kPanelLD + 0u], x0);
        x0 = vg_fma(-x4, s_panel[4u * kPanelLD + 0u], x0);
        x0 = vg_fma(-x5, s_panel[5u * kPanelLD + 0u], x0);
        x0 = vg_fma(-x6, s_panel[6u * kPanelLD + 0u], x0);
        x0 = vg_fma(-x7, s_panel[7u * kPanelLD + 0u], x0);

        xr[0] = x0;
        xr[1] = x1;
        xr[2] = x2;
        xr[3] = x3;
        xr[4] = x4;
        xr[5] = x5;
        xr[6] = x6;
      } else {
        for (int q = static_cast<int>(nb) - 2; q >= 0; --q) {
          T acc = xr[q];
          for (unsigned int s = static_cast<unsigned int>(q) + 1u; s < nb; ++s) {
            acc = vg_fma(-xr[s], s_panel[s * kPanelLD + static_cast<unsigned int>(q)], acc);
          }
          xr[q] = acc;
        }
      }
    }
    __syncthreads();
  }

  // ---------------------------------------------------------------------------
  // Phase 4: Direct Coalesced Write of `(A^{-1})^T` (ZERO second `N x N` SMEM!)
  // ---------------------------------------------------------------------------
  for (unsigned int row = wid; row < N; row += 4u) {
    const unsigned int inv_p = static_cast<unsigned int>(s_inv_piv[row]);
    T* dst = mat + row * N;
    for (unsigned int col = lane; col < N; col += 32u) {
      dst[col] = lu[col * LD + inv_p];
    }
  }
}

// Ultra-Fast Sub-Warp (`N <= 16`, 8 matrices/CTA!) & Warp (`16 < N <= 32`, 4 matrices/CTA)
// In-Place LU + DGETRI with parallel warp `log` reduction (ZERO serial FP64 `log`!).
template <typename T, unsigned int kLanes>
__global__ __launch_bounds__(128) void valgrad_warp_slogdet_invT_inplace_kernel(std::size_t M_mats,
                                                                                unsigned int N,
                                                                                T* __restrict__ full_A_inout,
                                                                                double* __restrict__ signs_out,
                                                                                double* __restrict__ logdets_out) {
  constexpr unsigned int kSubPerCta = 128u / kLanes;
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int sid = tid / kLanes;
  const unsigned int sl = tid & (kLanes - 1u);
  const unsigned int sub_mask = (kLanes == 32u) ? kFullMask : (((tid & 31u) < 16u) ? 0x0000ffffu : 0xffff0000u);
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kSubPerCta + sid;
  if (m >= M_mats)
    return;

  const unsigned int nn = N * N;
  const unsigned int LD = N | 1u;
  const std::size_t s_stride = static_cast<std::size_t>(N * LD + kLanes);

  extern __shared__ unsigned char smem_raw[];
  int* s_piv_all = reinterpret_cast<int*>(smem_raw);
  int* s_piv = s_piv_all + sid * (2u * kLanes);
  int* s_inv_piv = s_piv + kLanes;
  T* s_t_base = reinterpret_cast<T*>(smem_raw + 1024u);
  T* lu = s_t_base + sid * s_stride;
  T* s_fac = lu + N * LD;

  T* mat = full_A_inout + m * static_cast<std::size_t>(nn);
  bool bad_input = false;
  for (unsigned int r = 0u; r < N; ++r) {
    if (sl < N) {
      const T v = mat[r * N + sl];
      if (!isfinite(v))
        bad_input = true;
      lu[r * LD + sl] = v;
    }
  }
  if (sl < N)
    s_piv[sl] = static_cast<int>(sl);
  if (__any_sync(sub_mask, bad_input)) {
    if (sl == 0u) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    for (unsigned int idx = sl; idx < nn; idx += kLanes)
      mat[idx] = T(0);
    return;
  }

  constexpr T kMinPivot = std::is_same_v<T, float> ? static_cast<T>(1.0e-30f) : static_cast<T>(1.0e-300);
  int sgn = 1;

  // Phase 1: Sub-Warp Partial-Pivoted LU (native `T` pivot, ZERO serial `log`!)
  for (unsigned int k = 0u; k < N; ++k) {
    T best_v = (sl >= k && sl < N) ? vg_fabs(lu[sl * LD + k]) : T(-1);
    int best_r = static_cast<int>(sl);
#pragma unroll
    for (int off = static_cast<int>(kLanes >> 1); off > 0; off >>= 1) {
      const T ov = __shfl_xor_sync(sub_mask, best_v, off);
      const int orow = __shfl_xor_sync(sub_mask, best_r, off);
      if (ov > best_v || (ov == best_v && orow < best_r)) {
        best_v = ov;
        best_r = orow;
      }
    }
    if (!(best_v >= kMinPivot) || !isfinite(best_v)) {
      if (sl == 0u) {
        signs_out[m] = 0.0;
        logdets_out[m] = -INFINITY;
      }
      for (unsigned int idx = sl; idx < nn; idx += kLanes)
        mat[idx] = T(0);
      return;
    }
    const unsigned int p_row = static_cast<unsigned int>(best_r);
    if (p_row != k) {
      sgn = -sgn;
      if (sl < N) {
        const T tmp = lu[k * LD + sl];
        lu[k * LD + sl] = lu[p_row * LD + sl];
        lu[p_row * LD + sl] = tmp;
      }
      if (sl == 0u) {
        const int tp = s_piv[k];
        s_piv[k] = s_piv[p_row];
        s_piv[p_row] = tp;
      }
      __syncwarp(sub_mask);
    }
    const T diag = lu[k * LD + k];
    if (diag < T(0))
      sgn = -sgn;
    const T inv_d = T(1) / diag;

    if (sl > k && sl < N) {
      const T f = lu[sl * LD + k] * inv_d;
      lu[sl * LD + k] = f;
      s_fac[sl] = f;
    }
    __syncwarp(sub_mask);

    if (sl > k && sl < N) {
      const T uk_c = lu[k * LD + sl];
      for (unsigned int r = k + 1u; r < N; ++r) {
        lu[r * LD + sl] = vg_fma(-s_fac[r], uk_c, lu[r * LD + sl]);
      }
    }
    __syncwarp(sub_mask);
  }

  // Parallel logdet reduction across all `N` lanes simultaneously!
  double ld_loc = (sl < N) ? log(fabs(static_cast<double>(lu[sl * LD + sl]))) : 0.0;
#pragma unroll
  for (int off = static_cast<int>(kLanes >> 1); off > 0; off >>= 1) {
    ld_loc += __shfl_xor_sync(sub_mask, ld_loc, off);
  }
  if (sl == 0u) {
    signs_out[m] = static_cast<double>(sgn);
    logdets_out[m] = ld_loc;
  }
  if (sl < N)
    s_inv_piv[s_piv[sl]] = static_cast<int>(sl);

  // Phase 2: In-Place `U <- U^{-1}`
  if (sl < N)
    lu[sl * LD + sl] = T(1) / lu[sl * LD + sl];
  __syncwarp(sub_mask);
  for (unsigned int j = 1u; j < N; ++j) {
    T new_v = T(0);
    if (sl < j) {
      const T* ui = lu + sl * LD;
      T sum = T(0);
      for (unsigned int q = sl; q < j; ++q) {
        sum = vg_fma(ui[q], lu[q * LD + j], sum);
      }
      new_v = -lu[j * LD + j] * sum;
    }
    __syncwarp(sub_mask);
    if (sl < j)
      lu[sl * LD + j] = new_v;
    __syncwarp(sub_mask);
  }

  // Phase 3: In-Place Right-to-Left `X L = U^{-1}`
  for (unsigned int j = N; j-- > 0u;) {
    if (sl > j && sl < N) {
      s_fac[sl] = lu[sl * LD + j];
      lu[sl * LD + j] = T(0);
    }
    __syncwarp(sub_mask);
    T acc = (sl < N) ? lu[sl * LD + j] : T(0);
    if (sl < N) {
      const T* lr = lu + sl * LD;
      for (unsigned int k = j + 1u; k < N; ++k) {
        acc = vg_fma(-lr[k], s_fac[k], acc);
      }
    }
    __syncwarp(sub_mask);
    if (sl < N)
      lu[sl * LD + j] = acc;
    __syncwarp(sub_mask);
  }

  // Phase 4: Direct Coalesced Write of `(A^{-1})^T`
  for (unsigned int row = 0u; row < N; ++row) {
    const unsigned int inv_p = static_cast<unsigned int>(s_inv_piv[row]);
    if (sl < N) {
      mat[row * N + sl] = lu[sl * LD + inv_p];
    }
  }
}

template <typename T>
inline bool can_use_block_slogdet_invT_inplace(CudaContext& ctx, std::size_t ne) {
  if (ne == 0 || ne > 128)
    return false;
  const std::size_t LD = ne | std::size_t{1};
  if (ne <= 16) {
    const std::size_t smem = 1024 + 8 * (ne * LD + 16) * sizeof(T);
    return configure_vg_smem<105, T>(ctx, valgrad_warp_slogdet_invT_inplace_kernel<T, 16u>, smem);
  }
  if (ne <= 32) {
    const std::size_t smem = 1024 + 4 * (ne * LD + 32) * sizeof(T);
    return configure_vg_smem<104, T>(ctx, valgrad_warp_slogdet_invT_inplace_kernel<T, 32u>, smem);
  }
  const std::size_t smem = 1152 + (ne * LD + ne * 9) * sizeof(T);
  return configure_vg_smem<103, T>(ctx, valgrad_block_slogdet_invT_dgetri_kernel<T>, smem);
}

template <typename T>
inline void launch_block_slogdet_invT_inplace(CudaContext& ctx,
                                              std::size_t M_mats,
                                              std::size_t ne,
                                              T* full_A_inout,
                                              double* signs_k,
                                              double* logdets_k) {
  const std::size_t LD = ne | std::size_t{1};
  if (ne <= 16) {
    const std::size_t smem = 1024 + 8 * (ne * LD + 16) * sizeof(T);
    valgrad_warp_slogdet_invT_inplace_kernel<T, 16u>
        <<<static_cast<unsigned int>((M_mats + 7) / 8), 128, smem, ctx.stream()>>>(
            M_mats, static_cast<unsigned int>(ne), full_A_inout, signs_k, logdets_k);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (ne <= 32) {
    const std::size_t smem = 1024 + 4 * (ne * LD + 32) * sizeof(T);
    valgrad_warp_slogdet_invT_inplace_kernel<T, 32u>
        <<<static_cast<unsigned int>((M_mats + 3) / 4), 128, smem, ctx.stream()>>>(
            M_mats, static_cast<unsigned int>(ne), full_A_inout, signs_k, logdets_k);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  const std::size_t smem = 1152 + (ne * LD + ne * 9) * sizeof(T);
  valgrad_block_slogdet_invT_dgetri_kernel<T><<<static_cast<unsigned int>(M_mats), 128, smem, ctx.stream()>>>(
      M_mats, static_cast<unsigned int>(ne), full_A_inout, signs_k, logdets_k);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// Ultra-lean 1-warp-per-walker logsumexp & determinant weight kernel (`~0.005 ms`):
// Eliminates the full-matrix `472 MB`/`944 MB` read+write scaling pass over `full_A` by emitting
// `wk_out[B_c * k_tot]` (`128 KB`), which `lowrank_dP` and `cached_iso_orb_bwd` apply on the fly!
template <typename T>
__global__ __launch_bounds__(128) void compute_logsumexp_weights_kernel(
    std::size_t B_c,
    unsigned int k_tot,
    unsigned int K_det,
    const double* __restrict__ signs_k,
    const double* __restrict__ logdets_k,
    const T* __restrict__ j_neural,
    double state_scale,
    T* __restrict__ sign_out,
    T* __restrict__ log_abs_out,
    double* __restrict__ wk_out,
    unsigned int state_idx,
    const T* __restrict__ det_log_weights = nullptr) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (b >= B_c)
    return;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);

  const unsigned int k_base = state_idx * K_det;
  const std::size_t row0 = b * k_tot;
  const std::size_t k0 = row0 + k_base;

  double w_bar = 0.0;
  if (det_log_weights != nullptr && K_det > 0u) {
    double w_loc = 0.0;
    for (unsigned int k = lane; k < K_det; k += 32u) {
      w_loc += static_cast<double>(det_log_weights[k_base + k]);
    }
    w_bar = vg_warp_sum<double>(w_loc) / static_cast<double>(K_det);
  }

  double loc_max = -INFINITY;
  for (unsigned int k = lane; k < K_det; k += 32u) {
    const double raw_ld = logdets_k[k0 + k];
    const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
                              ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                              : raw_ld;
    if (eff_ld > loc_max)
      loc_max = eff_ld;
  }
  const double max_ld = vg_warp_max<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (unsigned int k = lane; k < K_det; k += 32u) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld = (det_log_weights != nullptr)
                                  ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                  : raw_ld;
        loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
      }
    }
  }
  const double sum_s = vg_warp_sum<double>(loc_sum);

  if (lane == 0u) {
    const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
    if (j_neural != nullptr)
      la += static_cast<double>(j_neural[b]);
    la += state_scale;
    if (sign_out != nullptr)
      sign_out[b] = static_cast<T>(sgn);
    if (log_abs_out != nullptr)
      log_abs_out[b] = static_cast<T>(la);
  }

  const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
  for (unsigned int k = lane; k < k_tot; k += 32u) {
    const bool active = (k >= k_base && k < k_base + K_det);
    const std::size_t m = row0 + k;
    if (active && inv_sum != 0.0 && isfinite(logdets_k[m])) {
      const double eff_ld = (det_log_weights != nullptr)
                                ? (logdets_k[m] + (static_cast<double>(det_log_weights[k]) - w_bar))
                                : logdets_k[m];
      wk_out[m] = signs_k[m] * exp(eff_ld - max_ld) * inv_sum;
    } else {
      wk_out[m] = 0.0;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(256) void combine_logsumexp_inplace_scale_kernel(
    std::size_t B_c,
    unsigned int k_tot,
    unsigned int K_det,
    unsigned int ne,
    const double* __restrict__ signs_k,
    const double* __restrict__ logdets_k,
    const T* __restrict__ j_neural,
    double state_scale,
    T* __restrict__ sign_out,
    T* __restrict__ log_abs_out,
    T* __restrict__ dA_inplace,
    unsigned int state_idx,
    const T* __restrict__ det_log_weights = nullptr) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= B_c * k_tot)
    return;
  const std::size_t b = m / k_tot;
  const unsigned int k_idx = static_cast<unsigned int>(m % k_tot);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int lane = tid & 31u;

  __shared__ double s_wk;
  if (tid < 32u) {
    const unsigned int k_base = state_idx * K_det;
    const std::size_t k0 = b * k_tot + k_base;
    double w_bar = 0.0;
    if (det_log_weights != nullptr && K_det > 0u) {
      double w_loc = 0.0;
      for (unsigned int k = lane; k < K_det; k += 32u) {
        w_loc += static_cast<double>(det_log_weights[k_base + k]);
      }
      w_bar = vg_warp_sum<double>(w_loc) / static_cast<double>(K_det);
    }
    double loc_max = -INFINITY;
    for (unsigned int k = lane; k < K_det; k += 32u) {
      const double raw_ld = logdets_k[k0 + k];
      const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
                                ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                : raw_ld;
      if (eff_ld > loc_max)
        loc_max = eff_ld;
    }
    const double max_ld = vg_warp_max<double>(loc_max);

    double loc_sum = 0.0;
    if (isfinite(max_ld)) {
      for (unsigned int k = lane; k < K_det; k += 32u) {
        const double raw_ld = logdets_k[k0 + k];
        if (isfinite(raw_ld)) {
          const double eff_ld = (det_log_weights != nullptr)
                                    ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                    : raw_ld;
          loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
        }
      }
    }
    const double sum_s = vg_warp_sum<double>(loc_sum);

    if (lane == 0u) {
      if (k_idx == 0u) {
        const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
        double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
        if (j_neural != nullptr)
          la += static_cast<double>(j_neural[b]);
        la += state_scale;
        if (sign_out != nullptr)
          sign_out[b] = static_cast<T>(sgn);
        if (log_abs_out != nullptr)
          log_abs_out[b] = static_cast<T>(la);
      }
      const bool active = (k_idx >= k_base && k_idx < k_base + K_det);
      const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
      if (active && inv_sum != 0.0 && isfinite(logdets_k[m])) {
        const double eff_ld = (det_log_weights != nullptr)
                                  ? (logdets_k[m] + (static_cast<double>(det_log_weights[k_idx]) - w_bar))
                                  : logdets_k[m];
        s_wk = signs_k[m] * exp(eff_ld - max_ld) * inv_sum;
      } else {
        s_wk = 0.0;
      }
    }
  }
  __syncthreads();

  const double wk = s_wk;
  const unsigned int nn = ne * ne;
  T* mat = dA_inplace + m * static_cast<std::size_t>(nn);
  if constexpr (std::is_same_v<T, float>) {
    if ((nn & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(mat) & 15u) == 0u) {
      float4* m4 = reinterpret_cast<float4*>(mat);
      const unsigned int n4 = nn >> 2;
      if (wk == 0.0) {
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (unsigned int idx = tid; idx < n4; idx += 256u)
          m4[idx] = z4;
      } else {
        for (unsigned int idx = tid; idx < n4; idx += 256u) {
          float4 v = m4[idx];
          v.x = static_cast<float>(wk * static_cast<double>(v.x));
          v.y = static_cast<float>(wk * static_cast<double>(v.y));
          v.z = static_cast<float>(wk * static_cast<double>(v.z));
          v.w = static_cast<float>(wk * static_cast<double>(v.w));
          m4[idx] = v;
        }
      }
      return;
    }
  } else {
    if ((nn & 1u) == 0u && (reinterpret_cast<std::uintptr_t>(mat) & 15u) == 0u) {
      double2* m2 = reinterpret_cast<double2*>(mat);
      const unsigned int n2 = nn >> 1;
      if (wk == 0.0) {
        const double2 z2 = make_double2(0.0, 0.0);
        for (unsigned int idx = tid; idx < n2; idx += 256u)
          m2[idx] = z2;
      } else {
        for (unsigned int idx = tid; idx < n2; idx += 256u) {
          double2 v = m2[idx];
          v.x *= wk;
          v.y *= wk;
          m2[idx] = v;
        }
      }
      return;
    }
  }
  if (wk == 0.0) {
    for (unsigned int idx = tid; idx < nn; idx += 256u)
      mat[idx] = T(0);
  } else {
    for (unsigned int idx = tid; idx < nn; idx += 256u) {
      mat[idx] = static_cast<T>(wk * static_cast<double>(mat[idx]));
    }
  }
}

// =============================================================================
// 5. Row-Tiled (`kTileRows = 2` or `4`) Fused Orbital + Isotropic Envelope Forward
//    + In-Place Cached Backward + 2x4 Register-Tiled `dP`
// =============================================================================

template <typename T, int kTileRows>
__global__ __launch_bounds__(256) void valgrad_iso_env_lr_fwd_tiled_kernel(std::size_t B_c,
                                                                           unsigned int ne,
                                                                           unsigned int na,
                                                                           unsigned int ns0,
                                                                           unsigned int s1,
                                                                           unsigned int ns1,
                                                                           unsigned int k_tot,
                                                                           unsigned int rank,
                                                                           bool is_null_env,
                                                                           const T* __restrict__ pi0,
                                                                           const T* __restrict__ sig0,
                                                                           const T* __restrict__ pi1,
                                                                           const T* __restrict__ sig1,
                                                                           const T* __restrict__ d_ae,
                                                                           const T* __restrict__ d_r_ae,
                                                                           const T* __restrict__ olr_spin,
                                                                           T* __restrict__ env_lr_v,
                                                                           T* __restrict__ env_lr_coord,
                                                                           T* __restrict__ plr_out) {
  constexpr unsigned int kTR = static_cast<unsigned int>(kTileRows);
  const unsigned int mr = k_tot * rank;
  const unsigned int col = blockIdx.x * 256u + threadIdx.x;
  const std::size_t n_tiles0 = (B_c * ns0 + kTR - 1u) / kTR;
  const std::size_t n_tiles1 = (ns1 > 0u) ? ((B_c * ns1 + kTR - 1u) / kTR) : 0;
  const std::size_t ty = static_cast<std::size_t>(blockIdx.y);
  if (ty >= n_tiles0 + n_tiles1)
    return;

  const bool ch1 = (ty >= n_tiles0);
  const std::size_t local_t = ch1 ? (ty - n_tiles0) : ty;
  const std::size_t ns = ch1 ? ns1 : ns0;
  const std::size_t row_off = ch1 ? (B_c * ns0) : 0;
  const std::size_t row0 = local_t * kTR;
  const unsigned int n_rows = static_cast<unsigned int>((B_c * ns - row0 < kTR) ? (B_c * ns - row0) : kTR);

  extern __shared__ unsigned char smem_raw[];
  T* s_r = reinterpret_cast<T*>(smem_raw);  // [kTR * na]
  T* s_dr = s_r + kTR * na;                 // [kTR * na * 3]

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  if (!is_null_env && na > 0u) {
    constexpr T kTiny = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
    for (unsigned int idx = tid; idx < n_rows * na; idx += 256u) {
      const unsigned int u = idx / na;
      const unsigned int I = idx % na;
      const std::size_t r_ch = row0 + u;
      const std::size_t b = r_ch / ns;
      const unsigned int ig = (ch1 ? s1 : 0u) + static_cast<unsigned int>(r_ch % ns);
      const std::size_t bi = b * ne + ig;
      const T r = d_r_ae[bi * na + I];
      s_r[u * na + I] = r;
      if (r > kTiny) {
        const T inv_r = T(1) / r;
        s_dr[(u * na + I) * 3u + 0u] = d_ae[(bi * na + I) * 3u + 0u] * inv_r;
        s_dr[(u * na + I) * 3u + 1u] = d_ae[(bi * na + I) * 3u + 1u] * inv_r;
        s_dr[(u * na + I) * 3u + 2u] = d_ae[(bi * na + I) * 3u + 2u] * inv_r;
      } else {
        s_dr[(u * na + I) * 3u + 0u] = T(0);
        s_dr[(u * na + I) * 3u + 1u] = T(0);
        s_dr[(u * na + I) * 3u + 2u] = T(0);
      }
    }
    __syncthreads();
  }

  if (col >= mr)
    return;

  const T* pi = ch1 ? pi1 : pi0;
  const T* sig = ch1 ? sig1 : sig0;
  const unsigned int k = col / rank;
  const unsigned int r_idx = col % rank;

  T ev[kTileRows];
  T d0[kTileRows];
  T d1[kTileRows];
  T d2[kTileRows];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    ev[u] = T(1);
    d0[u] = T(0);
    d1[u] = T(0);
    d2[u] = T(0);
  }

  if (!is_null_env && na > 0u) {
#pragma unroll
    for (int u = 0; u < kTileRows; ++u)
      ev[u] = T(0);
    if (n_rows == kTR) {
      for (unsigned int I = 0u; I < na; ++I) {
        const std::size_t pm = static_cast<std::size_t>(I) * mr + col;
        const T s = vg_ldg(sig + pm);
        const T w = vg_ldg(pi + pm);
        const T sw = -s * w;
#pragma unroll
        for (unsigned int u = 0u; u < kTR; ++u) {
          const T e = vg_exp(-s * s_r[u * na + I]);
          ev[u] = vg_fma(w, e, ev[u]);
          const T rad = sw * e;
          const unsigned int di = (u * na + I) * 3u;
          d0[u] = vg_fma(rad, s_dr[di + 0u], d0[u]);
          d1[u] = vg_fma(rad, s_dr[di + 1u], d1[u]);
          d2[u] = vg_fma(rad, s_dr[di + 2u], d2[u]);
        }
      }
    } else {
      for (unsigned int I = 0u; I < na; ++I) {
        const std::size_t pm = static_cast<std::size_t>(I) * mr + col;
        const T s = vg_ldg(sig + pm);
        const T w = vg_ldg(pi + pm);
        const T sw = -s * w;
#pragma unroll
        for (unsigned int u = 0u; u < kTR; ++u) {
          if (u < n_rows) {
            const T e = vg_exp(-s * s_r[u * na + I]);
            ev[u] = vg_fma(w, e, ev[u]);
            const T rad = sw * e;
            const unsigned int di = (u * na + I) * 3u;
            d0[u] = vg_fma(rad, s_dr[di + 0u], d0[u]);
            d1[u] = vg_fma(rad, s_dr[di + 1u], d1[u]);
            d2[u] = vg_fma(rad, s_dr[di + 2u], d2[u]);
          }
        }
      }
    }
  }

#pragma unroll
  for (unsigned int u = 0u; u < kTR; ++u) {
    if (u < n_rows) {
      const std::size_t r_ch = row0 + u;
      const std::size_t src_row = row_off + r_ch;
      const std::size_t b = r_ch / ns;
      const unsigned int ig = (ch1 ? s1 : 0u) + static_cast<unsigned int>(r_ch % ns);
      const T lv = olr_spin[src_row * mr + col];
      if (!is_null_env && na > 0u) {
        if (env_lr_v != nullptr)
          vg_stcs(env_lr_v + src_row * mr + col, ev[u]);
        if (env_lr_coord != nullptr) {
          T* ec = env_lr_coord + src_row * 3 * mr;
          vg_stcs(ec + col, d0[u]);
          vg_stcs(ec + mr + col, d1[u]);
          vg_stcs(ec + 2 * mr + col, d2[u]);
        }
      }
      plr_out[((b * k_tot + k) * ne + ig) * rank + r_idx] = lv * ev[u];
    }
  }
}

template <typename T, int kTileRows>
__global__ __launch_bounds__(256) void valgrad_iso_env_1e_and_lowrank_A_tiled_kernel(std::size_t B_c,
                                                                                     unsigned int ne,
                                                                                     unsigned int na,
                                                                                     unsigned int ns0,
                                                                                     unsigned int s1,
                                                                                     unsigned int ns1,
                                                                                     unsigned int k_tot,
                                                                                     unsigned int rank,
                                                                                     bool is_null_env,
                                                                                     T* __restrict__ o1_spin,
                                                                                     const T* __restrict__ bias0,
                                                                                     const T* __restrict__ bias1,
                                                                                     const T* __restrict__ pi0,
                                                                                     const T* __restrict__ sig0,
                                                                                     const T* __restrict__ pi1,
                                                                                     const T* __restrict__ sig1,
                                                                                     const T* __restrict__ d_ae,
                                                                                     const T* __restrict__ d_r_ae,
                                                                                     const T* __restrict__ plr_in,
                                                                                     const T* __restrict__ v_mat,
                                                                                     T* __restrict__ env1_v,
                                                                                     T* __restrict__ env1_coord,
                                                                                     T* __restrict__ full_A_out) {
  constexpr unsigned int kTR = static_cast<unsigned int>(kTileRows);
  const unsigned int m1 = k_tot * ne;
  const unsigned int col = blockIdx.x * 256u + threadIdx.x;
  const std::size_t n_tiles0 = (B_c * ns0 + kTR - 1u) / kTR;
  const std::size_t n_tiles1 = (ns1 > 0u) ? ((B_c * ns1 + kTR - 1u) / kTR) : 0;
  const std::size_t ty = static_cast<std::size_t>(blockIdx.y);
  if (ty >= n_tiles0 + n_tiles1)
    return;

  const bool ch1 = (ty >= n_tiles0);
  const std::size_t local_t = ch1 ? (ty - n_tiles0) : ty;
  const std::size_t ns = ch1 ? ns1 : ns0;
  const std::size_t row_off = ch1 ? (B_c * ns0) : 0;
  const std::size_t row0 = local_t * kTR;
  const unsigned int n_rows = static_cast<unsigned int>((B_c * ns - row0 < kTR) ? (B_c * ns - row0) : kTR);

  const unsigned int kr = k_tot * rank;
  extern __shared__ unsigned char smem_raw[];
  T* s_r = reinterpret_cast<T*>(smem_raw);  // [kTR * na]
  T* s_dr = s_r + kTR * na;                 // [kTR * na * 3]
  T* s_plr = s_dr + 3u * kTR * na;          // [kTR * k_tot * rank]

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  if (!is_null_env && na > 0u) {
    constexpr T kTiny = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
    for (unsigned int idx = tid; idx < n_rows * na; idx += 256u) {
      const unsigned int u = idx / na;
      const unsigned int I = idx % na;
      const std::size_t r_ch = row0 + u;
      const std::size_t b = r_ch / ns;
      const unsigned int ig = (ch1 ? s1 : 0u) + static_cast<unsigned int>(r_ch % ns);
      const std::size_t bi = b * ne + ig;
      const T r = d_r_ae[bi * na + I];
      s_r[u * na + I] = r;
      if (r > kTiny) {
        const T inv_r = T(1) / r;
        s_dr[(u * na + I) * 3u + 0u] = d_ae[(bi * na + I) * 3u + 0u] * inv_r;
        s_dr[(u * na + I) * 3u + 1u] = d_ae[(bi * na + I) * 3u + 1u] * inv_r;
        s_dr[(u * na + I) * 3u + 2u] = d_ae[(bi * na + I) * 3u + 2u] * inv_r;
      } else {
        s_dr[(u * na + I) * 3u + 0u] = T(0);
        s_dr[(u * na + I) * 3u + 1u] = T(0);
        s_dr[(u * na + I) * 3u + 2u] = T(0);
      }
    }
  }
  for (unsigned int idx = tid; idx < n_rows * kr; idx += 256u) {
    const unsigned int u = idx / kr;
    const unsigned int rem = idx % kr;
    const unsigned int k = rem / rank;
    const unsigned int r_idx = rem % rank;
    const std::size_t r_ch = row0 + u;
    const std::size_t b = r_ch / ns;
    const unsigned int ig = (ch1 ? s1 : 0u) + static_cast<unsigned int>(r_ch % ns);
    s_plr[idx] = plr_in[((b * k_tot + k) * ne + ig) * rank + r_idx];
  }
  __syncthreads();

  if (col >= m1)
    return;

  const T* bias = ch1 ? bias1 : bias0;
  const T* pi = ch1 ? pi1 : pi0;
  const T* sig = ch1 ? sig1 : sig0;
  const T b_val = (bias != nullptr) ? vg_ldg(bias + col) : T(0);
  const unsigned int k = col / ne;
  const unsigned int j = col % ne;

  T ev[kTileRows];
  T d0[kTileRows];
  T d1[kTileRows];
  T d2[kTileRows];
#pragma unroll
  for (int u = 0; u < kTileRows; ++u) {
    ev[u] = T(1);
    d0[u] = T(0);
    d1[u] = T(0);
    d2[u] = T(0);
  }

  if (!is_null_env && na > 0u) {
#pragma unroll
    for (int u = 0; u < kTileRows; ++u)
      ev[u] = T(0);
    if (n_rows == kTR) {
      for (unsigned int I = 0u; I < na; ++I) {
        const std::size_t pm = static_cast<std::size_t>(I) * m1 + col;
        const T s = vg_ldg(sig + pm);
        const T w = vg_ldg(pi + pm);
        const T sw = -s * w;
#pragma unroll
        for (unsigned int u = 0u; u < kTR; ++u) {
          const T e = vg_exp(-s * s_r[u * na + I]);
          ev[u] = vg_fma(w, e, ev[u]);
          const T rad = sw * e;
          const unsigned int di = (u * na + I) * 3u;
          d0[u] = vg_fma(rad, s_dr[di + 0u], d0[u]);
          d1[u] = vg_fma(rad, s_dr[di + 1u], d1[u]);
          d2[u] = vg_fma(rad, s_dr[di + 2u], d2[u]);
        }
      }
    } else {
      for (unsigned int I = 0u; I < na; ++I) {
        const std::size_t pm = static_cast<std::size_t>(I) * m1 + col;
        const T s = vg_ldg(sig + pm);
        const T w = vg_ldg(pi + pm);
        const T sw = -s * w;
#pragma unroll
        for (unsigned int u = 0u; u < kTR; ++u) {
          if (u < n_rows) {
            const T e = vg_exp(-s * s_r[u * na + I]);
            ev[u] = vg_fma(w, e, ev[u]);
            const T rad = sw * e;
            const unsigned int di = (u * na + I) * 3u;
            d0[u] = vg_fma(rad, s_dr[di + 0u], d0[u]);
            d1[u] = vg_fma(rad, s_dr[di + 1u], d1[u]);
            d2[u] = vg_fma(rad, s_dr[di + 2u], d2[u]);
          }
        }
      }
    }
  }

  T acc[kTileRows];
#pragma unroll
  for (unsigned int u = 0u; u < kTR; ++u) {
    acc[u] = T(0);
    if (u < n_rows) {
      const std::size_t src_row = row_off + row0 + u;
      T lv = o1_spin[src_row * m1 + col];
      if (bias != nullptr) {
        lv += b_val;
        o1_spin[src_row * m1 + col] = lv;
      }
      if (!is_null_env && na > 0u) {
        if (env1_v != nullptr)
          vg_stcs(env1_v + src_row * m1 + col, ev[u]);
        if (env1_coord != nullptr) {
          T* ec = env1_coord + src_row * 3 * m1;
          vg_stcs(ec + col, d0[u]);
          vg_stcs(ec + m1 + col, d1[u]);
          vg_stcs(ec + 2 * m1 + col, d2[u]);
        }
      }
      acc[u] = lv * ev[u];
    }
  }

  const T* v_k = v_mat + static_cast<std::size_t>(k) * rank * ne + j;
  if (n_rows == kTR) {
    for (unsigned int r = 0u; r < rank; ++r) {
      const T vrj = vg_ldg(v_k + r * ne);
#pragma unroll
      for (unsigned int u = 0u; u < kTR; ++u) {
        acc[u] = vg_fma(s_plr[u * kr + k * rank + r], vrj, acc[u]);
      }
    }
  } else {
    for (unsigned int r = 0u; r < rank; ++r) {
      const T vrj = vg_ldg(v_k + r * ne);
#pragma unroll
      for (unsigned int u = 0u; u < kTR; ++u) {
        if (u < n_rows) {
          acc[u] = vg_fma(s_plr[u * kr + k * rank + r], vrj, acc[u]);
        }
      }
    }
  }

#pragma unroll
  for (unsigned int u = 0u; u < kTR; ++u) {
    if (u < n_rows) {
      const std::size_t r_ch = row0 + u;
      const std::size_t b = r_ch / ns;
      const unsigned int ig = (ch1 ? s1 : 0u) + static_cast<unsigned int>(r_ch % ns);
      vg_stcs(full_A_out + ((b * k_tot + k) * ne + ig) * ne + j, acc[u]);
    }
  }
}

template <typename T>
inline void launch_iso_env_lr_fwd(CudaContext& ctx,
                                  std::size_t B_c,
                                  std::size_t ne,
                                  std::size_t na,
                                  std::size_t ns0,
                                  std::size_t s1,
                                  std::size_t ns1,
                                  std::size_t k_tot,
                                  std::size_t rank,
                                  bool is_null_env,
                                  const T* pi0,
                                  const T* sig0,
                                  const T* pi1,
                                  const T* sig1,
                                  const T* d_ae,
                                  const T* d_r_ae,
                                  const T* olr_spin,
                                  T* env_lr_v,
                                  T* env_lr_coord,
                                  T* plr_out) {
  const std::size_t mr = k_tot * rank;
  const std::size_t t2 = (B_c * ns0 + 1) / 2 + ((ns1 > 0) ? ((B_c * ns1 + 1) / 2) : 0);
  if (vg_env_tile_rows<T>() == 2 && t2 <= 65535) {
    const dim3 grid(static_cast<unsigned int>((mr + 255) / 256), static_cast<unsigned int>(t2));
    valgrad_iso_env_lr_fwd_tiled_kernel<T, 2><<<grid, 256, (8 * na) * sizeof(T), ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(na), static_cast<unsigned int>(ns0),
        static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot),
        static_cast<unsigned int>(rank), is_null_env, pi0, sig0, pi1, sig1, d_ae, d_r_ae, olr_spin, env_lr_v,
        env_lr_coord, plr_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    const std::size_t t4 = (B_c * ns0 + 3) / 4 + ((ns1 > 0) ? ((B_c * ns1 + 3) / 4) : 0);
    const dim3 grid(static_cast<unsigned int>((mr + 255) / 256), static_cast<unsigned int>(t4));
    valgrad_iso_env_lr_fwd_tiled_kernel<T, 4><<<grid, 256, (16 * na) * sizeof(T), ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(na), static_cast<unsigned int>(ns0),
        static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot),
        static_cast<unsigned int>(rank), is_null_env, pi0, sig0, pi1, sig1, d_ae, d_r_ae, olr_spin, env_lr_v,
        env_lr_coord, plr_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
inline void launch_iso_env_1e_and_lowrank_A(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t na,
                                            std::size_t ns0,
                                            std::size_t s1,
                                            std::size_t ns1,
                                            std::size_t k_tot,
                                            std::size_t rank,
                                            bool is_null_env,
                                            T* o1_spin,
                                            const T* bias0,
                                            const T* bias1,
                                            const T* pi0,
                                            const T* sig0,
                                            const T* pi1,
                                            const T* sig1,
                                            const T* d_ae,
                                            const T* d_r_ae,
                                            const T* plr_in,
                                            const T* v_mat,
                                            T* env1_v,
                                            T* env1_coord,
                                            T* full_A_out) {
  const std::size_t m1 = k_tot * ne;
  const std::size_t t2 = (B_c * ns0 + 1) / 2 + ((ns1 > 0) ? ((B_c * ns1 + 1) / 2) : 0);
  if (vg_env_tile_rows<T>() == 2 && t2 <= 65535) {
    const dim3 grid(static_cast<unsigned int>((m1 + 255) / 256), static_cast<unsigned int>(t2));
    valgrad_iso_env_1e_and_lowrank_A_tiled_kernel<T, 2>
        <<<grid, 256, (8 * na + 2 * k_tot * rank) * sizeof(T), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(na), static_cast<unsigned int>(ns0),
            static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot),
            static_cast<unsigned int>(rank), is_null_env, o1_spin, bias0, bias1, pi0, sig0, pi1, sig1, d_ae, d_r_ae,
            plr_in, v_mat, env1_v, env1_coord, full_A_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    const std::size_t t4 = (B_c * ns0 + 3) / 4 + ((ns1 > 0) ? ((B_c * ns1 + 3) / 4) : 0);
    const dim3 grid(static_cast<unsigned int>((m1 + 255) / 256), static_cast<unsigned int>(t4));
    valgrad_iso_env_1e_and_lowrank_A_tiled_kernel<T, 4>
        <<<grid, 256, (16 * na + 4 * k_tot * rank) * sizeof(T), ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(na), static_cast<unsigned int>(ns0),
            static_cast<unsigned int>(s1), static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot),
            static_cast<unsigned int>(rank), is_null_env, o1_spin, bias0, bias1, pi0, sig0, pi1, sig1, d_ae, d_r_ae,
            plr_in, v_mat, env1_v, env1_coord, full_A_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// Fast 128-Thread 2-Row x 4-Col Register-Tiled SMEM `dP = (wk * dA) @ V^T` (`rank % 4 == 0`):
// 4x fewer global reads of `dA`, 2x fewer SMEM reads of `s_V`, coalesced `float4`/`double2` stores!
template <typename T>
__global__ __launch_bounds__(128) void valgrad_lowrank_dP_smem_r4_kernel(std::size_t M_mats,
                                                                         unsigned int k_tot,
                                                                         unsigned int ne,
                                                                         unsigned int rank,
                                                                         const T* __restrict__ dA,
                                                                         const double* __restrict__ wk_k,
                                                                         const T* __restrict__ v_mat,
                                                                         T* __restrict__ dP_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const unsigned int k = static_cast<unsigned int>(m % k_tot);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int LD_v = ne | 1u;

  T* dP_m = dP_out + m * (static_cast<std::size_t>(ne) * rank);
  const double wk_d = (wk_k != nullptr) ? wk_k[m] : 1.0;
  if (wk_k != nullptr && wk_d == 0.0) {
    const unsigned int nr = ne * rank;
    for (unsigned int idx = tid; idx < nr; idx += 128u)
      dP_m[idx] = T(0);
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_V = reinterpret_cast<T*>(smem_raw);  // [rank * LD_v]

  const T* v_k = v_mat + static_cast<std::size_t>(k) * rank * ne;
  for (unsigned int idx = tid; idx < rank * ne; idx += 128u) {
    const unsigned int r = idx / ne;
    const unsigned int j = idx % ne;
    s_V[r * LD_v + j] = v_k[idx];
  }
  __syncthreads();

  const T* dA_m = dA + m * (static_cast<std::size_t>(ne) * ne);

  const unsigned int r4 = rank >> 2;
  const unsigned int r_tiles = (ne + 1u) >> 1;
  const unsigned int total = r_tiles * r4;
  for (unsigned int t = tid; t < total; t += 128u) {
    const unsigned int i0 = (t / r4) << 1;
    const unsigned int r0 = (t % r4) << 2;
    const bool h1 = (i0 + 1u < ne);
    const T* a0 = dA_m + i0 * ne;
    const T* a1 = h1 ? (a0 + ne) : a0;
    const T* v0 = s_V + (r0 + 0u) * LD_v;
    const T* v1 = s_V + (r0 + 1u) * LD_v;
    const T* v2 = s_V + (r0 + 2u) * LD_v;
    const T* v3 = s_V + (r0 + 3u) * LD_v;
    T c00 = T(0), c01 = T(0), c02 = T(0), c03 = T(0);
    T c10 = T(0), c11 = T(0), c12 = T(0), c13 = T(0);
    for (unsigned int j = 0u; j < ne; ++j) {
      const T da0 = a0[j];
      const T da1 = a1[j];
      const T vj0 = v0[j], vj1 = v1[j], vj2 = v2[j], vj3 = v3[j];
      c00 = vg_fma(da0, vj0, c00);
      c01 = vg_fma(da0, vj1, c01);
      c02 = vg_fma(da0, vj2, c02);
      c03 = vg_fma(da0, vj3, c03);
      c10 = vg_fma(da1, vj0, c10);
      c11 = vg_fma(da1, vj1, c11);
      c12 = vg_fma(da1, vj2, c12);
      c13 = vg_fma(da1, vj3, c13);
    }
    if (wk_k != nullptr) {
      c00 = static_cast<T>(wk_d * static_cast<double>(c00));
      c01 = static_cast<T>(wk_d * static_cast<double>(c01));
      c02 = static_cast<T>(wk_d * static_cast<double>(c02));
      c03 = static_cast<T>(wk_d * static_cast<double>(c03));
      c10 = static_cast<T>(wk_d * static_cast<double>(c10));
      c11 = static_cast<T>(wk_d * static_cast<double>(c11));
      c12 = static_cast<T>(wk_d * static_cast<double>(c12));
      c13 = static_cast<T>(wk_d * static_cast<double>(c13));
    }
    T* dst0 = dP_m + i0 * rank + r0;
    if constexpr (std::is_same_v<T, float>) {
      if ((reinterpret_cast<std::uintptr_t>(dst0) & 15u) == 0u) {
        *reinterpret_cast<float4*>(dst0) = make_float4(c00, c01, c02, c03);
      } else {
        dst0[0] = c00;
        dst0[1] = c01;
        dst0[2] = c02;
        dst0[3] = c03;
      }
      if (h1) {
        T* dst1 = dP_m + (i0 + 1u) * rank + r0;
        if ((reinterpret_cast<std::uintptr_t>(dst1) & 15u) == 0u) {
          *reinterpret_cast<float4*>(dst1) = make_float4(c10, c11, c12, c13);
        } else {
          dst1[0] = c10;
          dst1[1] = c11;
          dst1[2] = c12;
          dst1[3] = c13;
        }
      }
    } else {
      if ((reinterpret_cast<std::uintptr_t>(dst0) & 15u) == 0u) {
        reinterpret_cast<double2*>(dst0)[0] = make_double2(c00, c01);
        reinterpret_cast<double2*>(dst0)[1] = make_double2(c02, c03);
      } else {
        dst0[0] = c00;
        dst0[1] = c01;
        dst0[2] = c02;
        dst0[3] = c03;
      }
      if (h1) {
        T* dst1 = dP_m + (i0 + 1u) * rank + r0;
        if ((reinterpret_cast<std::uintptr_t>(dst1) & 15u) == 0u) {
          reinterpret_cast<double2*>(dst1)[0] = make_double2(c10, c11);
          reinterpret_cast<double2*>(dst1)[1] = make_double2(c12, c13);
        } else {
          dst1[0] = c10;
          dst1[1] = c11;
          dst1[2] = c12;
          dst1[3] = c13;
        }
      }
    }
  }
}

// Fast 32-Bit 4-Row Register-Tiled SMEM `dP = (wk * dA) @ V^T` (4x reuse of `s_V[r][j]`!).
template <typename T>
__global__ __launch_bounds__(256) void valgrad_lowrank_dP_smem_kernel(std::size_t M_mats,
                                                                      unsigned int k_tot,
                                                                      unsigned int ne,
                                                                      unsigned int rank,
                                                                      const T* __restrict__ dA,
                                                                      const double* __restrict__ wk_k,
                                                                      const T* __restrict__ v_mat,
                                                                      T* __restrict__ dP_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const unsigned int k = static_cast<unsigned int>(m % k_tot);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);

  T* dP_m = dP_out + m * (static_cast<std::size_t>(ne) * rank);
  const double wk_d = (wk_k != nullptr) ? wk_k[m] : 1.0;
  if (wk_k != nullptr && wk_d == 0.0) {
    const unsigned int nr = ne * rank;
    for (unsigned int idx = tid; idx < nr; idx += 256u)
      dP_m[idx] = T(0);
    return;
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_V = reinterpret_cast<T*>(smem_raw);  // [rank * ne]

  const T* v_k = v_mat + static_cast<std::size_t>(k) * rank * ne;
  for (unsigned int idx = tid; idx < rank * ne; idx += 256u) {
    s_V[idx] = v_k[idx];
  }
  __syncthreads();

  const T* dA_m = dA + m * (static_cast<std::size_t>(ne) * ne);

  // Each thread computes `4` rows `(i0..i0+3)` for ONE column `r` -> 4x reuse of `s_V[r][j]`!
  const unsigned int r_tiles = (ne + 3u) >> 2;
  const unsigned int total = r_tiles * rank;
  for (unsigned int t = tid; t < total; t += 256u) {
    const unsigned int i0 = (t / rank) << 2;
    const unsigned int r = t % rank;
    const T* vr = s_V + r * ne;
    const bool h1 = (i0 + 1u < ne);
    const bool h2 = (i0 + 2u < ne);
    const bool h3 = (i0 + 3u < ne);
    const T* a0 = dA_m + i0 * ne;
    const T* a1 = h1 ? (a0 + ne) : a0;
    const T* a2 = h2 ? (a0 + 2u * ne) : a0;
    const T* a3 = h3 ? (a0 + 3u * ne) : a0;
    T c0 = T(0), c1 = T(0), c2 = T(0), c3 = T(0);
    for (unsigned int j = 0u; j < ne; ++j) {
      const T vj = vr[j];
      c0 = vg_fma(a0[j], vj, c0);
      c1 = vg_fma(a1[j], vj, c1);
      c2 = vg_fma(a2[j], vj, c2);
      c3 = vg_fma(a3[j], vj, c3);
    }
    if (wk_k != nullptr) {
      c0 = static_cast<T>(wk_d * static_cast<double>(c0));
      c1 = static_cast<T>(wk_d * static_cast<double>(c1));
      c2 = static_cast<T>(wk_d * static_cast<double>(c2));
      c3 = static_cast<T>(wk_d * static_cast<double>(c3));
    }
    dP_m[i0 * rank + r] = c0;
    if (h1)
      dP_m[(i0 + 1u) * rank + r] = c1;
    if (h2)
      dP_m[(i0 + 2u) * rank + r] = c2;
    if (h3)
      dP_m[(i0 + 3u) * rank + r] = c3;
  }
}

template <typename T>
inline bool launch_lowrank_dP_smem(CudaContext& ctx,
                                   std::size_t M_mats,
                                   std::size_t k_tot,
                                   std::size_t ne,
                                   std::size_t rank,
                                   const T* dA,
                                   const double* wk_k,
                                   const T* v_mat,
                                   T* dP_out) {
  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  if ((rank & 3u) == 0u && rank > 0) {
    const std::size_t LD_v = ne | std::size_t{1};
    const std::size_t smem = rank * LD_v * sizeof(T);
    if (smem <= def_smem) {
      valgrad_lowrank_dP_smem_r4_kernel<T><<<static_cast<unsigned int>(M_mats), 128, smem, ctx.stream()>>>(
          M_mats, static_cast<unsigned int>(k_tot), static_cast<unsigned int>(ne), static_cast<unsigned int>(rank), dA,
          wk_k, v_mat, dP_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      return true;
    }
  }
  const std::size_t smem = rank * ne * sizeof(T);
  if (smem <= def_smem) {
    valgrad_lowrank_dP_smem_kernel<T><<<static_cast<unsigned int>(M_mats), 256, smem, ctx.stream()>>>(
        M_mats, static_cast<unsigned int>(k_tot), static_cast<unsigned int>(ne), static_cast<unsigned int>(rank), dA,
        wk_k, v_mat, dP_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return true;
  }
  return false;
}

// Fused Orbital + Cached Isotropic Envelope Backward (SAFE FOR `dX_spin_out == env_v` IN-PLACE!).
// Applies optional per-determinant weight `wk_k[b * k_tot + k]` on the fly (eliminates `5c`!).
template <typename T, int kThreads>
__global__ __launch_bounds__(kThreads) void valgrad_cached_iso_orb_bwd_kernel(std::size_t B_c,
                                                                              unsigned int ne,
                                                                              unsigned int ns0,
                                                                              unsigned int s1,
                                                                              unsigned int ns1,
                                                                              unsigned int k_tot,
                                                                              unsigned int M,
                                                                              bool is_null_env,
                                                                              const T* __restrict__ dM_b_k_ne_M,
                                                                              const double* __restrict__ wk_k,
                                                                              const T* __restrict__ o_spin,
                                                                              const T* env_v,
                                                                              const T* __restrict__ env_coord,
                                                                              T* dX_spin_out,
                                                                              T* __restrict__ d_grad_c) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x);
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const unsigned int ig = static_cast<unsigned int>(bi % ne);
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int wid = tid >> 5;
  const unsigned int lane = tid & 31u;

  const bool ch1 = (ns1 > 0u && ig >= s1);
  const std::size_t src_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const unsigned int cols = k_tot * M;

  const T* o_row = o_spin + src_row * cols;
  const T* ev_row = (!is_null_env && env_v != nullptr) ? (env_v + src_row * cols) : nullptr;
  const T* ec_row = (!is_null_env && env_coord != nullptr) ? (env_coord + src_row * 3 * cols) : nullptr;
  T* dx_row = dX_spin_out + src_row * cols;
  const double* wk_b = (wk_k != nullptr) ? (wk_k + b * k_tot) : nullptr;

  T g0 = T(0), g1 = T(0), g2 = T(0);
  if constexpr (std::is_same_v<T, float>) {
    if ((M & 3u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(dx_row) | reinterpret_cast<std::uintptr_t>(o_row)) & 15u) == 0u) {
      const unsigned int M4 = M >> 2;
      const unsigned int cols4 = cols >> 2;
      unsigned int k = tid / M4;
      unsigned int j4 = tid % M4;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M4;
      const unsigned int dj = static_cast<unsigned int>(kThreads) % M4;
      const float4* o4 = reinterpret_cast<const float4*>(o_row);
      const float4* ev4 = (ev_row != nullptr) ? reinterpret_cast<const float4*>(ev_row) : nullptr;
      const float4* ec04 = (ec_row != nullptr) ? reinterpret_cast<const float4*>(ec_row) : nullptr;
      const float4* ec14 = (ec_row != nullptr) ? reinterpret_cast<const float4*>(ec_row + cols) : nullptr;
      const float4* ec24 = (ec_row != nullptr) ? reinterpret_cast<const float4*>(ec_row + 2u * cols) : nullptr;
      float4* dx4 = reinterpret_cast<float4*>(dx_row);
      for (unsigned int c4 = tid; c4 < cols4; c4 += static_cast<unsigned int>(kThreads)) {
        float4 dy = reinterpret_cast<const float4*>(dM_b_k_ne_M + ((b * k_tot + k) * ne + ig) * M)[j4];
        if (wk_b != nullptr) {
          const double wd = vg_ldg(wk_b + k);
          dy.x = static_cast<float>(wd * static_cast<double>(dy.x));
          dy.y = static_cast<float>(wd * static_cast<double>(dy.y));
          dy.z = static_cast<float>(wd * static_cast<double>(dy.z));
          dy.w = static_cast<float>(wd * static_cast<double>(dy.w));
        }
        if (is_null_env || ev4 == nullptr) {
          dx4[c4] = dy;
        } else {
          const float4 ev = __ldcs(ev4 + c4);
          dx4[c4] = make_float4(dy.x * ev.x, dy.y * ev.y, dy.z * ev.z, dy.w * ev.w);
          if (ec04 != nullptr) {
            const float4 ov = __ldcs(o4 + c4);
            const float wx = dy.x * ov.x, wy = dy.y * ov.y, wz = dy.z * ov.z, ww = dy.w * ov.w;
            const float4 e0 = __ldcs(ec04 + c4);
            const float4 e1 = __ldcs(ec14 + c4);
            const float4 e2 = __ldcs(ec24 + c4);
            g0 = fmaf(wx, e0.x, fmaf(wy, e0.y, fmaf(wz, e0.z, fmaf(ww, e0.w, g0))));
            g1 = fmaf(wx, e1.x, fmaf(wy, e1.y, fmaf(wz, e1.z, fmaf(ww, e1.w, g1))));
            g2 = fmaf(wx, e2.x, fmaf(wy, e2.y, fmaf(wz, e2.z, fmaf(ww, e2.w, g2))));
          }
        }
        j4 += dj;
        if (j4 >= M4) {
          j4 -= M4;
          ++k;
        }
        k += dk;
      }
    } else {
      unsigned int k = tid / M;
      unsigned int j = tid % M;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M;
      const unsigned int dj = static_cast<unsigned int>(kThreads) % M;
      for (unsigned int col = tid; col < cols; col += static_cast<unsigned int>(kThreads)) {
        T dy = dM_b_k_ne_M[((b * k_tot + k) * ne + ig) * M + j];
        if (wk_b != nullptr)
          dy = static_cast<T>(vg_ldg(wk_b + k) * static_cast<double>(dy));
        if (is_null_env || ev_row == nullptr) {
          dx_row[col] = dy;
        } else {
          const T ev = vg_ldcs(ev_row + col);
          dx_row[col] = dy * ev;
          if (ec_row != nullptr) {
            const T w = dy * vg_ldcs(o_row + col);
            g0 = vg_fma(w, vg_ldcs(ec_row + col), g0);
            g1 = vg_fma(w, vg_ldcs(ec_row + cols + col), g1);
            g2 = vg_fma(w, vg_ldcs(ec_row + 2u * cols + col), g2);
          }
        }
        j += dj;
        if (j >= M) {
          j -= M;
          ++k;
        }
        k += dk;
      }
    }
  } else {
    if ((M & 1u) == 0u &&
        ((reinterpret_cast<std::uintptr_t>(dx_row) | reinterpret_cast<std::uintptr_t>(o_row)) & 15u) == 0u) {
      const unsigned int M2 = M >> 1;
      const unsigned int cols2 = cols >> 1;
      unsigned int k = tid / M2;
      unsigned int j2 = tid % M2;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M2;
      const unsigned int dj = static_cast<unsigned int>(kThreads) % M2;
      const double2* o2 = reinterpret_cast<const double2*>(o_row);
      const double2* ev2 = (ev_row != nullptr) ? reinterpret_cast<const double2*>(ev_row) : nullptr;
      const double2* ec02 = (ec_row != nullptr) ? reinterpret_cast<const double2*>(ec_row) : nullptr;
      const double2* ec12 = (ec_row != nullptr) ? reinterpret_cast<const double2*>(ec_row + cols) : nullptr;
      const double2* ec22 = (ec_row != nullptr) ? reinterpret_cast<const double2*>(ec_row + 2u * cols) : nullptr;
      double2* dx2 = reinterpret_cast<double2*>(dx_row);
      for (unsigned int c2 = tid; c2 < cols2; c2 += static_cast<unsigned int>(kThreads)) {
        double2 dy = reinterpret_cast<const double2*>(dM_b_k_ne_M + ((b * k_tot + k) * ne + ig) * M)[j2];
        if (wk_b != nullptr) {
          const double wd = vg_ldg(wk_b + k);
          dy.x *= wd;
          dy.y *= wd;
        }
        if (is_null_env || ev2 == nullptr) {
          dx2[c2] = dy;
        } else {
          const double2 ev = __ldcs(ev2 + c2);
          dx2[c2] = make_double2(dy.x * ev.x, dy.y * ev.y);
          if (ec02 != nullptr) {
            const double2 ov = __ldcs(o2 + c2);
            const double wx = dy.x * ov.x, wy = dy.y * ov.y;
            const double2 e0 = __ldcs(ec02 + c2);
            const double2 e1 = __ldcs(ec12 + c2);
            const double2 e2 = __ldcs(ec22 + c2);
            g0 = fma(wx, e0.x, fma(wy, e0.y, g0));
            g1 = fma(wx, e1.x, fma(wy, e1.y, g1));
            g2 = fma(wx, e2.x, fma(wy, e2.y, g2));
          }
        }
        j2 += dj;
        if (j2 >= M2) {
          j2 -= M2;
          ++k;
        }
        k += dk;
      }
    } else {
      unsigned int k = tid / M;
      unsigned int j = tid % M;
      const unsigned int dk = static_cast<unsigned int>(kThreads) / M;
      const unsigned int dj = static_cast<unsigned int>(kThreads) % M;
      for (unsigned int col = tid; col < cols; col += static_cast<unsigned int>(kThreads)) {
        T dy = dM_b_k_ne_M[((b * k_tot + k) * ne + ig) * M + j];
        if (wk_b != nullptr)
          dy *= vg_ldg(wk_b + k);
        if (is_null_env || ev_row == nullptr) {
          dx_row[col] = dy;
        } else {
          const T ev = vg_ldcs(ev_row + col);
          dx_row[col] = dy * ev;
          if (ec_row != nullptr) {
            const T w = dy * vg_ldcs(o_row + col);
            g0 = vg_fma(w, vg_ldcs(ec_row + col), g0);
            g1 = vg_fma(w, vg_ldcs(ec_row + cols + col), g1);
            g2 = vg_fma(w, vg_ldcs(ec_row + 2u * cols + col), g2);
          }
        }
        j += dj;
        if (j >= M) {
          j -= M;
          ++k;
        }
        k += dk;
      }
    }
  }

  if (is_null_env || ec_row == nullptr)
    return;

  g0 = vg_warp_sum<T>(g0);
  g1 = vg_warp_sum<T>(g1);
  g2 = vg_warp_sum<T>(g2);
  constexpr int kWarps = kThreads / 32;
  __shared__ T s_g[3][kWarps];
  if (lane == 0u) {
    s_g[0][wid] = g0;
    s_g[1][wid] = g1;
    s_g[2][wid] = g2;
  }
  __syncthreads();
  if (tid < 3u) {
    T tot = T(0);
#pragma unroll
    for (int w = 0; w < kWarps; ++w)
      tot += s_g[tid][w];
    d_grad_c[bi * 3 + tid] += tot;
  }
}

template <typename T>
__global__ void interleave_spins_ga_bwd_kernel(std::size_t B_c,
                                               unsigned int ne,
                                               unsigned int ns0,
                                               unsigned int s1,
                                               unsigned int ns1,
                                               unsigned int d_g,
                                               unsigned int d_a,
                                               bool accum_g,
                                               const T* __restrict__ dg_spin,
                                               const T* __restrict__ da_spin,
                                               T* __restrict__ dg_out,
                                               T* __restrict__ da_out) {
  const unsigned int tot_c = d_g + d_a;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * tot_c)
    return;
  const unsigned int c = static_cast<unsigned int>(idx % tot_c);
  const std::size_t bi = idx / tot_c;
  const std::size_t b = bi / ne;
  const unsigned int ig = static_cast<unsigned int>(bi % ne);
  const bool ch1 = (ns1 > 0u && ig >= s1);
  const std::size_t src_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  if (c < d_g) {
    const T v = dg_spin[src_row * d_g + c];
    if (accum_g)
      dg_out[bi * d_g + c] += v;
    else
      dg_out[bi * d_g + c] = v;
  } else {
    const unsigned int ac = c - d_g;
    da_out[bi * d_a + ac] = da_spin[src_row * d_a + ac];
  }
}

// =============================================================================
// 6. Zero-`sqrtf` SMEM Neural Pair Jastrow (`pctx`, `act+w2+sum+bwd`, `dpctx->du`)
// =============================================================================

// Zero-`sqrtf` SMEM `pctx` builder (replaces 64x redundant `unpack_upair_dev` `sqrtf` calls!).
template <typename T>
__global__ __launch_bounds__(256) void valgrad_build_nj_pctx_upair_smem_kernel(std::size_t B_c,
                                                                               unsigned int ne,
                                                                               unsigned int n_upairs,
                                                                               unsigned int d_u,
                                                                               const T* __restrict__ pair_f_u,
                                                                               const T* __restrict__ u_ctx,
                                                                               T* __restrict__ pctx_u_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_c)
    return;
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int nu = ne * d_u;
  const unsigned int pair_in = static_cast<unsigned int>(kPairFeatDim) + 2u * d_u;

  extern __shared__ unsigned char smem_raw[];
  T* s_u = reinterpret_cast<T*>(smem_raw);
  const T* u_b = u_ctx + b * nu;
  for (unsigned int idx = tid; idx < nu; idx += 256u)
    s_u[idx] = u_b[idx];
  __syncthreads();

  const unsigned int pb = static_cast<unsigned int>(blockIdx.x);
  const unsigned int n_pb = static_cast<unsigned int>(gridDim.x);
  const std::size_t base_up = b * static_cast<std::size_t>(n_upairs);

  if (d_u <= 16u) {
    const unsigned int hw = tid >> 4;  // 0..15
    const unsigned int lane16 = tid & 15u;
    const unsigned int group_id = pb * 16u + hw;
    const unsigned int group_stride = n_pb * 16u;
    for (unsigned int iter = 0u;; ++iter) {
      const unsigned int base_i = iter * group_stride;
      if (base_i + 1u >= ne)
        break;
      const unsigned int i = (iter & 1u) ? (base_i + (group_stride - 1u - group_id)) : (base_i + group_id);
      if (i + 1u >= ne)
        continue;
      const unsigned int row0 = upair_row_start_u32(i, ne);
      const T ui = (lane16 < d_u) ? s_u[i * d_u + lane16] : T(0);
      for (unsigned int j = i + 1u; j < ne; ++j) {
        const std::size_t up_tot = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
        const T* pf = pair_f_u + up_tot * kPairFeatDim;
        T* dst = pctx_u_out + up_tot * pair_in;
        dst[lane16] = pf[lane16];
        dst[lane16 + 16u] = pf[lane16 + 16u];
        if (lane16 < d_u) {
          const T uj = s_u[j * d_u + lane16];
          dst[32u + lane16] = T(0.5) * (ui + uj);
          const T diff = ui - uj;
          dst[32u + d_u + lane16] = T(0.5) * diff * diff;
        }
      }
    }
  } else {
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int group_id = pb * 8u + wid;
    const unsigned int group_stride = n_pb * 8u;
    for (unsigned int iter = 0u;; ++iter) {
      const unsigned int base_i = iter * group_stride;
      if (base_i + 1u >= ne)
        break;
      const unsigned int i = (iter & 1u) ? (base_i + (group_stride - 1u - group_id)) : (base_i + group_id);
      if (i + 1u >= ne)
        continue;
      const unsigned int row0 = upair_row_start_u32(i, ne);
      for (unsigned int j = i + 1u; j < ne; ++j) {
        const std::size_t up_tot = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
        const T* pf = pair_f_u + up_tot * kPairFeatDim;
        T* dst = pctx_u_out + up_tot * pair_in;
        dst[lane] = pf[lane];
        for (unsigned int c = lane; c < d_u; c += 32u) {
          const T ui = s_u[i * d_u + c];
          const T uj = s_u[j * d_u + c];
          dst[32u + c] = T(0.5) * (ui + uj);
          const T diff = ui - uj;
          dst[32u + d_u + c] = T(0.5) * diff * diff;
        }
      }
    }
  }
}

// Zero-Spill (`STACK: 0`) Specialized Mega-Fused NJ `act + W2 + sum + bwd` for `d_h == 48`!
template <typename T>
__global__ __launch_bounds__(256) void nj_fused_act_w2_sum_bwd_upair_h48_kernel(std::size_t B_c,
                                                                                unsigned int ne,
                                                                                unsigned int n_upairs,
                                                                                T scale,
                                                                                net::PairDamping<T> damping,
                                                                                const T* __restrict__ d_R,
                                                                                const T* __restrict__ b1,
                                                                                const T* __restrict__ w2,
                                                                                T* __restrict__ nj_h_u_inout,
                                                                                T* __restrict__ j_neural_out,
                                                                                T* __restrict__ nj_du_coeff_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_c || n_upairs == 0u)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int hw = tid >> 4;       // 0..15
  const unsigned int lane16 = tid & 15u;  // 0..15
  const unsigned int hw_mask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
  const int hw_root = static_cast<int>(tid & ~15u);

  const unsigned int D = 3u * ne;
  extern __shared__ unsigned char smem_raw[];
  T* s_R = reinterpret_cast<T*>(smem_raw);
  __shared__ double s_warp_j[8];

  const T* R_b = d_R + b * D;
  for (unsigned int d = tid; d < D; d += 256u)
    s_R[d] = R_b[d];
  __syncthreads();

  const T b0 = vg_ldg(b1 + lane16);
  const T b1v = vg_ldg(b1 + lane16 + 16u);
  const T b2 = vg_ldg(b1 + lane16 + 32u);
  const T w0 = vg_ldg(w2 + lane16);
  const T w1 = vg_ldg(w2 + lane16 + 16u);
  const T w2v = vg_ldg(w2 + lane16 + 32u);

  const unsigned int pb = static_cast<unsigned int>(blockIdx.x);
  const unsigned int n_pb = static_cast<unsigned int>(gridDim.x);
  const unsigned int group_id = pb * 16u + hw;
  const unsigned int group_stride = n_pb * 16u;
  const std::size_t base_up = b * static_cast<std::size_t>(n_upairs);

  double j_sum = 0.0;
  for (unsigned int iter = 0u;; ++iter) {
    const unsigned int base_i = iter * group_stride;
    if (base_i + 1u >= ne)
      break;
    const unsigned int i = (iter & 1u) ? (base_i + (group_stride - 1u - group_id)) : (base_i + group_id);
    if (i + 1u >= ne)
      continue;
    const unsigned int row0 = upair_row_start_u32(i, ne);
    const T rix = s_R[i * 3u + 0u];
    const T riy = s_R[i * 3u + 1u];
    const T riz = s_R[i * 3u + 2u];
    for (unsigned int j = i + 1u; j < ne; ++j) {
      const std::size_t row = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
      T* h_row = nj_h_u_inout + row * 48u;

      const T h0 = vg_tanh(h_row[lane16] + b0);
      const T h1 = vg_tanh(h_row[lane16 + 16u] + b1v);
      const T h2 = vg_tanh(h_row[lane16 + 32u] + b2);
      const T z_part = vg_fma(h2, w2v, vg_fma(h1, w1, h0 * w0));
      const T z = vg_halfwarp_sum<T>(z_part, hw_mask);

      T dz = T(0);
      if (lane16 == 0u) {
        const T vx = s_R[j * 3u + 0u] - rix;
        const T vy = s_R[j * 3u + 1u] - riy;
        const T vz = s_R[j * 3u + 2u] - riz;
        const T u_sq = vx * vx + vy * vy + vz * vz;
        const auto radial = damping.eval(scale, u_sq);
        const T gd = radial.value;
        const T tv = vg_tanh(z);
        j_sum += static_cast<double>(gd * tv);
        dz = gd * (T(1) - tv * tv);
        nj_du_coeff_out[row] = radial.first * tv;
      }
      dz = __shfl_sync(hw_mask, dz, hw_root);
      h_row[lane16] = (dz * w0) * (T(1) - h0 * h0);
      h_row[lane16 + 16u] = (dz * w1) * (T(1) - h1 * h1);
      h_row[lane16 + 32u] = (dz * w2v) * (T(1) - h2 * h2);
    }
  }

  if (j_neural_out != nullptr) {
    j_sum = vg_warp_sum<double>(j_sum);
    if ((tid & 31u) == 0u)
      s_warp_j[tid >> 5] = j_sum;
    __syncthreads();
    if (tid == 0u) {
      double tot = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        tot += s_warp_j[w];
      if (n_pb == 1u) {
        j_neural_out[b] = static_cast<T>(tot);
      } else {
        vg_atomic_add<T>(j_neural_out + b, static_cast<T>(tot));
      }
    }
  }
}

// 256-Thread Zero-`sqrtf` Generic Mega-Fused NJ `act + W2 + sum + bwd`!
template <typename T>
__global__ __launch_bounds__(256) void nj_fused_act_w2_sum_bwd_upair_kernel(std::size_t B_c,
                                                                            unsigned int ne,
                                                                            unsigned int n_upairs,
                                                                            unsigned int d_h,
                                                                            T scale,
                                                                            net::PairDamping<T> damping,
                                                                            const T* __restrict__ d_R,
                                                                            const T* __restrict__ b1,
                                                                            const T* __restrict__ w2,
                                                                            T* __restrict__ nj_h_u_inout,
                                                                            T* __restrict__ j_neural_out,
                                                                            T* __restrict__ nj_du_coeff_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_c || n_upairs == 0u)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int hw = tid >> 4;
  const unsigned int lane16 = tid & 15u;
  const unsigned int hw_mask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
  const int hw_root = static_cast<int>(tid & ~15u);

  const unsigned int D = 3u * ne;
  extern __shared__ unsigned char smem_raw[];
  T* s_b1 = reinterpret_cast<T*>(smem_raw);
  T* s_w2 = s_b1 + d_h;
  T* s_R = s_w2 + d_h;
  __shared__ double s_warp_j[8];

  for (unsigned int c = tid; c < d_h; c += 256u) {
    s_b1[c] = b1[c];
    s_w2[c] = w2[c];
  }
  const T* R_b = d_R + b * D;
  for (unsigned int d = tid; d < D; d += 256u)
    s_R[d] = R_b[d];
  __syncthreads();

  const unsigned int pb = static_cast<unsigned int>(blockIdx.x);
  const unsigned int n_pb = static_cast<unsigned int>(gridDim.x);
  const unsigned int group_id = pb * 16u + hw;
  const unsigned int group_stride = n_pb * 16u;
  const std::size_t base_up = b * static_cast<std::size_t>(n_upairs);

  double j_sum = 0.0;
  for (unsigned int iter = 0u;; ++iter) {
    const unsigned int base_i = iter * group_stride;
    if (base_i + 1u >= ne)
      break;
    const unsigned int i = (iter & 1u) ? (base_i + (group_stride - 1u - group_id)) : (base_i + group_id);
    if (i + 1u >= ne)
      continue;
    const unsigned int row0 = upair_row_start_u32(i, ne);
    const T rix = s_R[i * 3u + 0u];
    const T riy = s_R[i * 3u + 1u];
    const T riz = s_R[i * 3u + 2u];
    for (unsigned int j = i + 1u; j < ne; ++j) {
      const std::size_t row = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
      T* h_row = nj_h_u_inout + row * d_h;
      T z_part = T(0);
      for (unsigned int c = lane16; c < d_h; c += 16u) {
        const T hv = vg_tanh(h_row[c] + s_b1[c]);
        h_row[c] = hv;
        z_part = vg_fma(hv, s_w2[c], z_part);
      }
      const T z = vg_halfwarp_sum<T>(z_part, hw_mask);
      T dz = T(0);
      if (lane16 == 0u) {
        const T vx = s_R[j * 3u + 0u] - rix;
        const T vy = s_R[j * 3u + 1u] - riy;
        const T vz = s_R[j * 3u + 2u] - riz;
        const T u_sq = vx * vx + vy * vy + vz * vz;
        const auto radial = damping.eval(scale, u_sq);
        const T gd = radial.value;
        const T tv = vg_tanh(z);
        j_sum += static_cast<double>(gd * tv);
        dz = gd * (T(1) - tv * tv);
        nj_du_coeff_out[row] = radial.first * tv;
      }
      dz = __shfl_sync(hw_mask, dz, hw_root);
      for (unsigned int c = lane16; c < d_h; c += 16u) {
        const T hv = h_row[c];
        h_row[c] = (dz * s_w2[c]) * (T(1) - hv * hv);
      }
    }
  }

  if (j_neural_out != nullptr) {
    j_sum = vg_warp_sum<double>(j_sum);
    if ((tid & 31u) == 0u)
      s_warp_j[tid >> 5] = j_sum;
    __syncthreads();
    if (tid == 0u) {
      double tot = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        tot += s_warp_j[w];
      if (n_pb == 1u) {
        j_neural_out[b] = static_cast<T>(tot);
      } else {
        vg_atomic_add<T>(j_neural_out + b, static_cast<T>(tot));
      }
    }
  }
}

template <typename T>
inline void launch_nj_fused_act_w2_sum_bwd_upair(CudaContext& ctx,
                                                 dim3 grid,
                                                 std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t n_upairs,
                                                 std::size_t d_h,
                                                 T scale,
                                                 net::PairDamping<T> damping,
                                                 const T* d_R,
                                                 const T* b1,
                                                 const T* w2,
                                                 T* nj_h_u_inout,
                                                 T* j_neural_out,
                                                 T* nj_du_coeff_out) {
  if (d_h == 48) {
    const std::size_t smem = (3 * ne) * sizeof(T);
    nj_fused_act_w2_sum_bwd_upair_h48_kernel<T>
        <<<grid, 256, smem, ctx.stream()>>>(B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs),
                                            scale, damping, d_R, b1, w2, nj_h_u_inout, j_neural_out, nj_du_coeff_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    const std::size_t smem = (2 * d_h + 3 * ne) * sizeof(T);
    nj_fused_act_w2_sum_bwd_upair_kernel<T><<<grid, 256, smem, ctx.stream()>>>(
        B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), static_cast<unsigned int>(d_h), scale,
        damping, d_R, b1, w2, nj_h_u_inout, j_neural_out, nj_du_coeff_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// Contention-Free Row-Strided SMEM `dpctx_u -> du` (ZERO `sqrtf`, ZERO same-`i` atomic serialization!).
template <typename T>
__global__ __launch_bounds__(256) void nj_dpctx_upair_to_du_smem_kernel(std::size_t B_c,
                                                                        unsigned int ne,
                                                                        unsigned int n_upairs,
                                                                        unsigned int d_u,
                                                                        const T* __restrict__ u_ctx,
                                                                        const T* __restrict__ dpctx_u,
                                                                        T* __restrict__ du_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int nu = ne * d_u;
  const unsigned int pair_in = static_cast<unsigned int>(kPairFeatDim) + 2u * d_u;

  extern __shared__ unsigned char smem_raw[];
  T* s_u = reinterpret_cast<T*>(smem_raw);
  T* s_du = s_u + nu;

  const T* u_b = u_ctx + b * nu;
  for (unsigned int idx = tid; idx < nu; idx += 256u) {
    s_u[idx] = u_b[idx];
    s_du[idx] = T(0);
  }
  __syncthreads();

  const std::size_t base_up = b * static_cast<std::size_t>(n_upairs);
  if (d_u <= 16u) {
    const unsigned int g = tid >> 4;
    const unsigned int c = tid & 15u;
    if (c < d_u) {
      for (unsigned int iter = 0u;; ++iter) {
        const unsigned int base_i = iter * 16u;
        if (base_i + 1u >= ne)
          break;
        const unsigned int i = (iter & 1u) ? (base_i + (15u - g)) : (base_i + g);
        if (i + 1u >= ne)
          continue;
        const unsigned int row0 = upair_row_start_u32(i, ne);
        const T ui = s_u[i * d_u + c];
        T acc_i = T(0);
        for (unsigned int j = i + 1u; j < ne; ++j) {
          const std::size_t up_tot = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
          const T* row = dpctx_u + up_tot * pair_in + kPairFeatDim;
          const T half_ds = T(0.5) * row[c];
          const T dq = row[d_u + c];
          const T diff = ui - s_u[j * d_u + c];
          acc_i = vg_fma(dq, diff, acc_i + half_ds);
          vg_atomic_add<T>(&s_du[j * d_u + c], vg_fma(-dq, diff, half_ds));
        }
        vg_atomic_add<T>(&s_du[i * d_u + c], acc_i);
      }
    }
  } else {
    const unsigned int wid = tid >> 5;
    const unsigned int lane = tid & 31u;
    for (unsigned int iter = 0u;; ++iter) {
      const unsigned int base_i = iter * 8u;
      if (base_i + 1u >= ne)
        break;
      const unsigned int i = (iter & 1u) ? (base_i + (7u - wid)) : (base_i + wid);
      if (i + 1u >= ne)
        continue;
      const unsigned int row0 = upair_row_start_u32(i, ne);
      for (unsigned int c = lane; c < d_u; c += 32u) {
        const T ui = s_u[i * d_u + c];
        T acc_i = T(0);
        for (unsigned int j = i + 1u; j < ne; ++j) {
          const std::size_t up_tot = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
          const T* row = dpctx_u + up_tot * pair_in + kPairFeatDim;
          const T half_ds = T(0.5) * row[c];
          const T dq = row[d_u + c];
          const T diff = ui - s_u[j * d_u + c];
          acc_i = vg_fma(dq, diff, acc_i + half_ds);
          vg_atomic_add<T>(&s_du[j * d_u + c], vg_fma(-dq, diff, half_ds));
        }
        vg_atomic_add<T>(&s_du[i * d_u + c], acc_i);
      }
    }
  }
  __syncthreads();

  T* dst = du_out + b * nu;
  for (unsigned int idx = tid; idx < nu; idx += 256u)
    dst[idx] = s_du[idx];
}

// =============================================================================
// 7. Contention-Free Row-Strided SMEM Coord VJP + Fused Simple-EE + OBC 1e VJP
// =============================================================================

template <typename T>
__global__ __launch_bounds__(256) void valgrad_accum_coord_vjp_obc_smem_kernel(std::size_t B_c,
                                                                               unsigned int ne,
                                                                               unsigned int na,
                                                                               unsigned int n_upairs,
                                                                               detail::GpuFeatureParams fp,
                                                                               const T* __restrict__ d_R,
                                                                               const T* __restrict__ d_spins,
                                                                               const T* __restrict__ d_ae,
                                                                               const T* __restrict__ d_r_ae,
                                                                               const T* __restrict__ d_feat,
                                                                               const T* __restrict__ pair_d1_u,
                                                                               const T* __restrict__ d_pair_f_u,
                                                                               unsigned int dpf_ld,
                                                                               const T* __restrict__ nj_du_coeff,
                                                                               bool add_simple_ee,
                                                                               int n_alpha,
                                                                               const T* __restrict__ p_ee_par,
                                                                               const T* __restrict__ p_ee_anti,
                                                                               T* __restrict__ d_log_abs_inout,
                                                                               T* __restrict__ d_grad_c_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int D = 3u * ne;

  extern __shared__ unsigned char smem_raw[];
  T* s_R = reinterpret_cast<T*>(smem_raw);
  T* s_grad = s_R + D;
  T* s_spins = s_grad + D;
  __shared__ double s_jee[8];

  const T* R_b = d_R + b * D;
  for (unsigned int d = tid; d < D; d += 256u) {
    s_R[d] = R_b[d];
    s_grad[d] = T(0);
  }
  for (unsigned int i = tid; i < ne; i += 256u)
    s_spins[i] = d_spins[i];
  __syncthreads();

  const T a_par = (add_simple_ee && p_ee_par != nullptr) ? vg_fabs(*p_ee_par) : T(0);
  const T a_anti = (add_simple_ee && p_ee_anti != nullptr) ? vg_fabs(*p_ee_anti) : T(0);
  const T ca2_par = static_cast<T>(0.25) * a_par * a_par;
  const T ca2_anti = static_cast<T>(0.50) * a_anti * a_anti;
  constexpr T kTinyR = std::is_same_v<T, float> ? static_cast<T>(1e-20f) : static_cast<T>(1e-30);

  double jee_loc = 0.0;

  // Row-strided pair loop (`i = hw; i < ne; i += 16`):
  //   - ZERO `unpack_upair_fast_dev` (`sqrtf`)!
  //   - `i`'s gradient accumulated in REGISTERS (ZERO same-`i` atomic serialization!)
  //   - `j`'s gradient atomicAdded across 16 distinct rows `i`!
  const bool has_rbf_grad = (d_pair_f_u != nullptr && pair_d1_u != nullptr);
  if (n_upairs > 0u && (has_rbf_grad || nj_du_coeff != nullptr || add_simple_ee)) {
    const unsigned int hw = tid >> 4;
    const unsigned int lane16 = tid & 15u;
    const unsigned int hw_mask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
    const std::size_t base_up = b * static_cast<std::size_t>(n_upairs);

    for (unsigned int iter = 0u;; ++iter) {
      const unsigned int base_i = iter * 16u;
      if (base_i + 1u >= ne)
        break;
      const unsigned int i = (iter & 1u) ? (base_i + (15u - hw)) : (base_i + hw);
      if (i + 1u >= ne)
        continue;
      const unsigned int row0 = upair_row_start_u32(i, ne);
      const T rix = s_R[i * 3u + 0u];
      const T riy = s_R[i * 3u + 1u];
      const T riz = s_R[i * 3u + 2u];
      const T sp_i = s_spins[i];
      const bool i_alpha = (static_cast<int>(i) < n_alpha);
      T gix = T(0), giy = T(0), giz = T(0);

      for (unsigned int j = i + 1u; j < ne; ++j) {
        const std::size_t row = base_up + static_cast<std::size_t>(row0 + (j - i - 1u));
        T du_coeff = T(0);
        if (has_rbf_grad) {
          const bool same = (sp_i * s_spins[j] > T(0));
          const unsigned int off = same ? 0u : static_cast<unsigned int>(kNumRbfPerSpin);
          const T prod = d_pair_f_u[row * dpf_ld + off + lane16] * pair_d1_u[row * kNumRbfPerSpin + lane16];
          du_coeff = vg_halfwarp_sum<T>(prod, hw_mask);
        }

        if (lane16 == 0u) {
          if (nj_du_coeff != nullptr)
            du_coeff += nj_du_coeff[row];
          const T dx = rix - s_R[j * 3u + 0u];
          const T dy = riy - s_R[j * 3u + 1u];
          const T dz = riz - s_R[j * 3u + 2u];

          T fx = T(2) * du_coeff * dx;
          T fy = T(2) * du_coeff * dy;
          T fz = T(2) * du_coeff * dz;

          if (add_simple_ee) {
            const T r = vg_sqrt(dx * dx + dy * dy + dz * dz);
            const bool same_ee = ((static_cast<int>(j) < n_alpha) == i_alpha);
            const T alp = same_ee ? a_par : a_anti;
            const T ca2 = same_ee ? ca2_par : ca2_anti;
            const T inv_apr = T(1) / (alp + r);
            jee_loc -= static_cast<double>(ca2 * inv_apr);
            if (r > kTinyR) {
              const T s = (ca2 * inv_apr * inv_apr) / r;
              fx = vg_fma(s, dx, fx);
              fy = vg_fma(s, dy, fy);
              fz = vg_fma(s, dz, fz);
            }
          }

          gix += fx;
          giy += fy;
          giz += fz;
          vg_atomic_add<T>(&s_grad[j * 3u + 0u], -fx);
          vg_atomic_add<T>(&s_grad[j * 3u + 1u], -fy);
          vg_atomic_add<T>(&s_grad[j * 3u + 2u], -fz);
        }
      }
      if (lane16 == 0u) {
        vg_atomic_add<T>(&s_grad[i * 3u + 0u], gix);
        vg_atomic_add<T>(&s_grad[i * 3u + 1u], giy);
        vg_atomic_add<T>(&s_grad[i * 3u + 2u], giz);
      }
    }
  }
  __syncthreads();

  // 2. OBC 1e feature coordinate VJP (`d_feat` contracted with analytic `d(feat)/dr_i`).
  if (na > 0u && d_feat != nullptr) {
    constexpr T kTiny1e = std::is_same_v<T, float> ? static_cast<T>(1e-30f) : static_cast<T>(1e-30);
    const unsigned int atom_dim = fp.zora_features ? 8u : 4u;
    const unsigned int d1 = atom_dim * na;
    for (unsigned int i = tid; i < ne; i += 256u) {
      const std::size_t bi = b * ne + i;
      const T* df_i = d_feat + bi * d1;
      const T* ae_i = d_ae + bi * na * 3u;
      const T* r_i = d_r_ae + bi * na;
      T g0 = T(0), g1 = T(0), g2 = T(0);
      for (unsigned int I = 0u; I < na; ++I) {
        const T* df_a = df_i + I * atom_dim;
        const T df0 = df_a[0];
        const T df1 = df_a[1];
        const T df2 = df_a[2];
        const T df3 = df_a[3];
        const T u0 = ae_i[I * 3u + 0u];
        const T u1 = ae_i[I * 3u + 1u];
        const T u2 = ae_i[I * 3u + 2u];
        const T r = r_i[I];
        const T inv_r = (r > kTiny1e) ? (T(1) / r) : T(0);
        const T dr0 = u0 * inv_r;
        const T dr1 = u1 * inv_r;
        const T dr2 = u2 * inv_r;
        if (!fp.rescale_inputs) {
          g0 = vg_fma(df0, dr0, g0 + df1);
          g1 = vg_fma(df0, dr1, g1 + df2);
          g2 = vg_fma(df0, dr2, g2 + df3);
        } else {
          T s = T(0), ds = T(0);
          vg_rescale_s_ds<T>(r, s, ds);
          const T inv_1pr = T(1) / (T(1) + r);
          const T dot_dfu = df1 * u0 + df2 * u1 + df3 * u2;
          const T rad = vg_fma(ds, dot_dfu, df0 * inv_1pr);
          g0 = vg_fma(rad, dr0, vg_fma(s, df1, g0));
          g1 = vg_fma(rad, dr1, vg_fma(s, df2, g1));
          g2 = vg_fma(rad, dr2, vg_fma(s, df3, g2));
        }
        if (fp.zora_features) {
          const T df4 = df_a[4];
          const T df5 = df_a[5];
          const T df6 = df_a[6];
          const T df7 = df_a[7];
          const T z_s = (I < static_cast<unsigned int>(fp.z_scale_len) && fp.d_z_scale != nullptr)
                            ? static_cast<T>(fp.d_z_scale[I])
                            : T(1);
          const T g_z = z_s / (T(1) + z_s * r);
          const T dot_z = df5 * u0 + df6 * u1 + df7 * u2;
          const T rad_z = g_z * (df4 - g_z * dot_z);
          g0 = vg_fma(rad_z, dr0, vg_fma(g_z, df5, g0));
          g1 = vg_fma(rad_z, dr1, vg_fma(g_z, df6, g1));
          g2 = vg_fma(rad_z, dr2, vg_fma(g_z, df7, g2));
        }
      }
      s_grad[i * 3u + 0u] += g0;
      s_grad[i * 3u + 1u] += g1;
      s_grad[i * 3u + 2u] += g2;
    }
    __syncthreads();
  }

  T* g_dst = d_grad_c_inout + b * D;
  for (unsigned int d = tid; d < D; d += 256u)
    g_dst[d] += s_grad[d];

  if (add_simple_ee && d_log_abs_inout != nullptr) {
    jee_loc = vg_warp_sum<double>(jee_loc);
    if ((tid & 31u) == 0u)
      s_jee[tid >> 5] = jee_loc;
    __syncthreads();
    if (tid == 0u) {
      double tot = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        tot += s_jee[w];
      d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + tot);
    }
  }
}

}  // namespace detail_vg

using detail_vg::build_1e_feat_valgrad_obc_kernel;
using detail_vg::can_use_attn_bwd_smem;
using detail_vg::can_use_attn_fwd_smem;
using detail_vg::can_use_block_slogdet_invT_inplace;
using detail_vg::combine_logsumexp_inplace_scale_kernel;
using detail_vg::compute_logsumexp_weights_kernel;
using detail_vg::fused_rmsnorm_g0_tanh_vjp_warp_kernel;
using detail_vg::fused_tanh_res_g0_rmsnorm_strided_warp_kernel;
using detail_vg::interleave_spins_ga_bwd_kernel;
using detail_vg::launch_attn_bwd_smem;
using detail_vg::launch_attn_fwd_smem;
using detail_vg::launch_block_slogdet_invT_inplace;
using detail_vg::launch_fused_rmsnorm_g0_tanh_vjp;
using detail_vg::launch_fused_tanh_res_g0_rmsnorm;
using detail_vg::launch_iso_env_1e_and_lowrank_A;
using detail_vg::launch_iso_env_lr_fwd;
using detail_vg::launch_lowrank_dP_smem;
using detail_vg::launch_nj_fused_act_w2_sum_bwd_upair;
using detail_vg::launch_tanh_bias_vec;
using detail_vg::launch_tanh_vjp_vec;
using detail_vg::nj_dpctx_upair_to_du_smem_kernel;
using detail_vg::nj_fused_act_w2_sum_bwd_upair_kernel;
using detail_vg::valgrad_accum_coord_vjp_obc_smem_kernel;
using detail_vg::valgrad_build_nj_pctx_upair_smem_kernel;
using detail_vg::valgrad_build_upair_rbf_smem_kernel;
using detail_vg::valgrad_cached_iso_orb_bwd_kernel;
using detail_vg::valgrad_lowrank_dP_smem_kernel;

}  // namespace ferminet::cuda::nf_valgrad_fast
