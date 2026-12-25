#pragma once

#include "net_fir_nodusformer_nbr.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ferminet::cuda::fir_attn {

namespace detail {

constexpr int kAttnWarpsPerCta = 4;
constexpr int kAttnThreads = kAttnWarpsPerCta * 32;  // 128
constexpr std::size_t kMaxCacheDeg = 256;

template <typename T>
__device__ __forceinline__ T ldg_t(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <typename T>
__device__ __forceinline__ T subwarp8_sum(T val) {
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    val += __shfl_xor_sync(fir_math::kFullMask, val, off);
  }
  return val;
}

inline bool is_aligned16(const void* ptr) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

template <typename T>
__device__ __forceinline__ T fast_exp_t(T x) {
  if constexpr (std::is_same_v<T, float>) {
#if defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
  } else {
    return exp(x);
  }
}

template <typename T>
struct Vec2Trait;

template <>
struct Vec2Trait<float> {
  using Vec = float2;
  static __device__ __forceinline__ Vec make(float x, float y) { return make_float2(x, y); }
};

template <>
struct Vec2Trait<double> {
  using Vec = double2;
  static __device__ __forceinline__ Vec make(double x, double y) { return make_double2(x, y); }
};

template <typename T>
__device__ __forceinline__ typename Vec2Trait<T>::Vec ldg_v2(const T* ptr, int lane) {
  using V2 = typename Vec2Trait<T>::Vec;
  return ldg_t(reinterpret_cast<const V2*>(ptr) + lane);
}

template <typename T>
__device__ __forceinline__ void stg_v2(T* ptr, int lane, T x, T y) {
  using V2 = typename Vec2Trait<T>::Vec;
  reinterpret_cast<V2*>(ptr)[lane] = Vec2Trait<T>::make(x, y);
}

template <typename T>
struct Vec128Trait;

template <>
struct Vec128Trait<float> {
  using Vec = float4;
  static constexpr int kWidth = 4;
};

template <>
struct Vec128Trait<double> {
  using Vec = double2;
  static constexpr int kWidth = 2;
};

}  // namespace detail

// =============================================================================
// 1. 1-Hop Sparse Forward-Laplacian Jet View & Slot-Packed Operations
// =============================================================================
//
// Layout across a chunk of `B_c` walkers (`bn = B_c * ne`, `S_tot = bn + E_dir_total`):
//   - `val`: `[bn, C]` row-major
//   - `lap`: `[bn, C]` row-major
//   - `jac`: `[S_tot, 3, C]` row-major (`[3 * S_tot, C]` packed matrix)
//     - Self-slots `0 .. bn - 1`: `s = b * ne + i` (`dep = i` for center `i`)
//     - Neighbor-slots `bn .. bn + E_dir_total - 1`: `s = bn + p` (`dep = col_idx[p]` for `p = (i -> j)`)
// `make_fir_sparse_jet` allocates `[val(bn), lap(bn), jac(3 * s_alloc)] x C` in ONE contiguous
// buffer so `launch_sparse_linear_jet` executes a SINGLE cuBLAS GEMM over `(2*bn + 3*S_tot)` rows.

template <typename T>
struct FirSparseJetView {
  T* val = nullptr;
  T* lap = nullptr;
  T* jac = nullptr;
  std::size_t B_c = 0;
  std::size_t ne = 0;
  std::size_t E_dir_total = 0;
  std::size_t S_tot = 0;
  std::size_t C = 0;

  constexpr bool empty() const noexcept { return val == nullptr || B_c == 0 || ne == 0 || C == 0; }
  constexpr bool is_contiguous() const noexcept {
    const std::size_t bn = B_c * ne;
    return val != nullptr && lap == val + bn * C && jac == lap + bn * C;
  }
};

template <typename T>
inline FirSparseJetView<T> make_fir_sparse_jet(DeviceArena& arena,
                                               std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t E_dir_total,
                                               std::size_t E_dir_alloc,
                                               std::size_t C) {
  FirSparseJetView<T> v{};
  v.B_c = B_c;
  v.ne = ne;
  v.E_dir_total = E_dir_total;
  v.S_tot = B_c * ne + E_dir_total;
  v.C = C;
  const std::size_t bn = B_c * ne;
  const std::size_t s_alloc = bn + std::max(E_dir_total, E_dir_alloc);
  if (bn > 0 && C > 0) {
    T* base = arena.alloc<T>((2 * bn + 3 * s_alloc) * C);
    v.val = base;
    v.lap = base + bn * C;
    v.jac = base + 2 * bn * C;
  }
  return v;
}

template <typename T>
__global__ void add_bias_rows_kernel(std::size_t rows,
                                     std::size_t cols,
                                     const T* __restrict__ bias,
                                     T* __restrict__ mat) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= rows)
    return;
  T* dst = mat + row * cols;
  for (std::size_t c = static_cast<std::size_t>(lane); c < cols; c += 32) {
    dst[c] += detail::ldg_t(bias + c);
  }
}

/// Exact packed linear Jet on `FirSparseJetView<T>`:
/// `out = alpha * x @ W + beta * out` (+ optional `bias` added to `out.val`).
/// When `x` and `out` are contiguous (`lap == val + bn*C && jac == lap + bn*C`) and
/// `x.S_tot == out.S_tot`, runs ONE cuBLAS GEMM over `(2*bn + 3*S_tot)` rows!
template <typename T>
inline void launch_sparse_linear_jet(CudaContext& ctx,
                                     const FirSparseJetView<T>& x,
                                     ConstDeviceMatrixView<T> W,
                                     const T* d_bias,
                                     const FirSparseJetView<T>& out,
                                     T alpha = T(1),
                                     T beta = T(0)) {
  const std::size_t bn = x.B_c * x.ne;
  const std::size_t c_in = x.C;
  const std::size_t c_out = out.C;
  if (bn == 0 || c_in == 0 || c_out == 0)
    return;

  const bool x_contig = (x.lap == x.val + bn * c_in) && (x.jac == x.lap + bn * c_in);
  const bool out_contig = (out.lap == out.val + bn * c_out) && (out.jac == out.lap + bn * c_out);
  if (x_contig && out_contig && x.S_tot == out.S_tot) {
    const std::size_t total_rows = 2 * bn + 3 * x.S_tot;
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.val, total_rows, c_in), W,
                  DeviceMatrixView<T>(out.val, total_rows, c_out), alpha, beta);
  } else {
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.val, bn, c_in), W, DeviceMatrixView<T>(out.val, bn, c_out), alpha,
                  beta);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.lap, bn, c_in), W, DeviceMatrixView<T>(out.lap, bn, c_out), alpha,
                  beta);
    if (x.S_tot > 0) {
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.jac, 3 * x.S_tot, c_in), W,
                    DeviceMatrixView<T>(out.jac, 3 * out.S_tot, c_out), alpha, beta);
    }
  }
  if (d_bias != nullptr) {
    const unsigned int grid = static_cast<unsigned int>((bn * 32 + 127) / 128);
    add_bias_rows_kernel<T><<<grid, 128, 0, ctx.stream()>>>(bn, c_out, d_bias, out.val);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
__global__ void add_5p_to_sparse_jet_warp_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t C,
                                                 T scale,
                                                 ConstDeviceJetView<T> x_5p,
                                                 T* __restrict__ y_val,
                                                 T* __restrict__ y_lap,
                                                 T* __restrict__ y_jac) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic0 = i * C;
  const T* xv = x_5p.val_ptr(b) + ic0;
  const T* xl = x_5p.lap_ptr(b) + ic0;
  const T* xg0 = x_5p.grad_ptr(b, 0) + ic0;
  const T* xg1 = x_5p.grad_ptr(b, 1) + ic0;
  const T* xg2 = x_5p.grad_ptr(b, 2) + ic0;

  T* yv = y_val + bi * C;
  T* yl = y_lap + bi * C;
  T* yj0 = y_jac + (bi * 3 + 0) * C;
  T* yj1 = y_jac + (bi * 3 + 1) * C;
  T* yj2 = y_jac + (bi * 3 + 2) * C;

  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    yv[c] = fir_math::fma_t(scale, detail::ldg_t(xv + c), yv[c]);
    yl[c] = fir_math::fma_t(scale, detail::ldg_t(xl + c), yl[c]);
    yj0[c] = fir_math::fma_t(scale, detail::ldg_t(xg0 + c), yj0[c]);
    yj1[c] = fir_math::fma_t(scale, detail::ldg_t(xg1 + c), yj1[c]);
    yj2[c] = fir_math::fma_t(scale, detail::ldg_t(xg2 + c), yj2[c]);
  }
}

/// Add a 5-plane 1e Jet (`[B_c, 5, ne, C]`) into `y_sparse`: adds `val`/`lap` to `[B_c*ne, C]`
/// and `grad[0..2]` ONLY to self-slots `0 .. B_c*ne - 1` (neighbor slots untouched!).
template <typename T>
inline void launch_add_5p_to_sparse_jet(CudaContext& ctx,
                                        ConstDeviceJetView<T> x_5p,
                                        const FirSparseJetView<T>& y_sparse,
                                        T scale = T(1)) {
  const std::size_t bn = y_sparse.B_c * y_sparse.ne;
  if (bn == 0 || y_sparse.C == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((bn * 32 + 127) / 128);
  add_5p_to_sparse_jet_warp_kernel<T><<<grid, 128, 0, ctx.stream()>>>(y_sparse.B_c, y_sparse.ne, y_sparse.C, scale,
                                                                      x_5p, y_sparse.val, y_sparse.lap, y_sparse.jac);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// -----------------------------------------------------------------------------
// Native-T Vectorized Sparse Tanh-Residual & RMSNorm Forward-Laplacian Kernels
// -----------------------------------------------------------------------------

namespace norm_detail {

// Vectorized 128-bit single-pass fused `a_sparse = rmsnorm(a_sparse + tanh(ha_sparse + 5p(hg_5p) + b_a))`
// specialized for exact `C == 256` (water benchmarks: H=4, hd=64) and `C == 64` (default: H=4, hd=16).
// Safe in-place on `a_sparse`! Native `T` throughout, 128-bit coalesced `float4`/`double2` loads/stores!
template <typename T, int kC, bool UseNorm>
__global__ __launch_bounds__(
    128,
    (std::is_same_v<T, float> || kC == 64 || !UseNorm)
        ? 4
        : 2) void fused_sparse_tanh_res_rmsnorm_jet_vec_kernel(std::size_t B_c,
                                                               std::size_t ne,
                                                               T eps,
                                                               const std::size_t* __restrict__ ee_row_ptr,
                                                               ConstDeviceJetView<T> hg_5p,
                                                               const T* __restrict__ ha_val,
                                                               const T* __restrict__ ha_lap,
                                                               const T* __restrict__ ha_jac,
                                                               const T* __restrict__ b_a,
                                                               const T* __restrict__ gamma,
                                                               T* __restrict__ a_val,
                                                               T* __restrict__ a_lap,
                                                               T* __restrict__ a_jac,
                                                               T* __restrict__ prenorm_val_out,
                                                               T* __restrict__ tanh_val_out,
                                                               T* __restrict__ attended_val_out) {
  static_assert(kC == 64 || kC == 256);
  constexpr int kPerLane = kC / 32;  // 2 for C=64, 8 for C=256
  using Vec = std::conditional_t<std::is_same_v<T, float>, std::conditional_t<kC == 256, float4, float2>, double2>;
  constexpr int kVecW = sizeof(Vec) / sizeof(T);
  constexpr int kNumVec = kPerLane / kVecW;
  constexpr T kInvC = T(1) / static_cast<T>(kC);

  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic0 = i * static_cast<std::size_t>(kC);
  const std::size_t row_v = static_cast<std::size_t>(kC / kVecW);  // 32 or 64

  auto load_vec = [&](const T* row_ptr, T dst[kPerLane]) {
    const Vec* vp = reinterpret_cast<const Vec*>(row_ptr);
#pragma unroll
    for (int v = 0; v < kNumVec; ++v) {
      const Vec x = vp[v * 32 + lane];
      if constexpr (kVecW == 4) {
        dst[v * 4 + 0] = x.x;
        dst[v * 4 + 1] = x.y;
        dst[v * 4 + 2] = x.z;
        dst[v * 4 + 3] = x.w;
      } else {
        dst[v * 2 + 0] = x.x;
        dst[v * 2 + 1] = x.y;
      }
    }
  };
  auto store_vec = [&](T* row_ptr, const T src[kPerLane]) {
    Vec* vp = reinterpret_cast<Vec*>(row_ptr);
#pragma unroll
    for (int v = 0; v < kNumVec; ++v) {
      Vec x;
      if constexpr (kVecW == 4) {
        x.x = src[v * 4 + 0];
        x.y = src[v * 4 + 1];
        x.z = src[v * 4 + 2];
        x.w = src[v * 4 + 3];
      } else {
        x.x = src[v * 2 + 0];
        x.y = src[v * 2 + 1];
      }
      vp[v * 32 + lane] = x;
    }
  };
  auto load_scalar_cols = [&](const T* row_ptr, T dst[kPerLane]) {
#pragma unroll
    for (int v = 0; v < kNumVec; ++v) {
      const std::size_t c0 = static_cast<std::size_t>((v * 32 + lane) * kVecW);
#pragma unroll
      for (int u = 0; u < kVecW; ++u) {
        dst[v * kVecW + u] = detail::ldg_t(row_ptr + c0 + static_cast<std::size_t>(u));
      }
    }
  };

  T sc_r[kPerLane];
  T b_r[kPerLane];
  if constexpr (UseNorm) {
    if (gamma != nullptr) {
      load_scalar_cols(gamma, sc_r);
    } else {
#pragma unroll
      for (int k = 0; k < kPerLane; ++k)
        sc_r[k] = T(1);
    }
  }
  if (b_a != nullptr) {
    load_scalar_cols(b_a, b_r);
  } else {
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
      b_r[k] = T(0);
  }

  T ha_v[kPerLane], hg_v[kPerLane], a_v[kPerLane];
  load_vec(ha_val + bi * static_cast<std::size_t>(kC), ha_v);
  load_scalar_cols(hg_5p.val_ptr(b) + ic0, hg_v);
  load_vec(a_val + bi * static_cast<std::size_t>(kC), a_v);

  if (attended_val_out != nullptr) {
    store_vec(attended_val_out + bi * static_cast<std::size_t>(kC), a_v);
  }

  T dt_r[kPerLane];
  T d2t_r[kPerLane];
  T xhat_r[kPerLane];
  T tv_r[kPerLane];
  T gn2_tanh[kPerLane];
  T scross_r[kPerLane];
  T m_loc = T(0);

#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const T zv = hg_v[k] + ha_v[k] + b_r[k];
    const T tv = fir_math::tanh_t(zv);
    tv_r[k] = tv;
    const T dt = T(1) - tv * tv;
    dt_r[k] = dt;
    d2t_r[k] = T(-2) * tv * dt;
    const T pre = a_v[k] + tv;
    xhat_r[k] = pre;
    gn2_tanh[k] = T(0);
    scross_r[k] = T(0);
    if constexpr (UseNorm) {
      m_loc = fir_math::fma_t(pre, pre, m_loc);
    }
  }
  if (tanh_val_out != nullptr) {
    store_vec(tanh_val_out + bi * static_cast<std::size_t>(kC), tv_r);
  }
  if (prenorm_val_out != nullptr) {
    store_vec(prenorm_val_out + bi * static_cast<std::size_t>(kC), xhat_r);
  }

  T s = T(1);
  if constexpr (UseNorm) {
    const T m = fir_math::warp_sum<T>(m_loc) * kInvC;
    s = fir_math::rsqrt_t(m + eps);
    T yv_out[kPerLane];
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      xhat_r[k] *= s;
      yv_out[k] = sc_r[k] * xhat_r[k];
      sc_r[k] *= s;  // keep `gamma * s` in-place (saves `kPerLane` regs!)
    }
    store_vec(a_val + bi * static_cast<std::size_t>(kC), yv_out);
  } else {
    store_vec(a_val + bi * static_cast<std::size_t>(kC), xhat_r);
  }

  T sum_quad = T(0);
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];

  // Self-slot (`slot = bi`): add `hg_5p.grad(b, d)`
#pragma unroll 1
  for (int d = 0; d < 3; ++d) {
    const std::size_t row_off = (bi * 3 + static_cast<std::size_t>(d)) * static_cast<std::size_t>(kC);
    T ha_g[kPerLane], hg_g[kPerLane], ag[kPerLane];
    load_vec(ha_jac + row_off, ha_g);
    load_scalar_cols(hg_5p.grad_ptr(b, static_cast<std::size_t>(d)) + ic0, hg_g);
    load_vec(a_jac + row_off, ag);
    T a_loc = T(0), g2_loc = T(0);
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      const T dz = hg_g[k] + ha_g[k];
      gn2_tanh[k] = fir_math::fma_t(dz, dz, gn2_tanh[k]);
      const T g = fir_math::fma_t(dt_r[k], dz, ag[k]);
      ag[k] = g;
      if constexpr (UseNorm) {
        a_loc = fir_math::fma_t(xhat_r[k], g, a_loc);
        g2_loc = fir_math::fma_t(g, g, g2_loc);
      }
    }
    if constexpr (UseNorm) {
      const T alpha = fir_math::warp_sum<T>(a_loc) * kInvC;
      const T gn2 = fir_math::warp_sum<T>(g2_loc) * kInvC;
      sum_quad += T(3) * alpha * alpha - gn2;
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) {
        scross_r[k] = fir_math::fma_t(alpha, ag[k], scross_r[k]);
        ag[k] = sc_r[k] * fir_math::fma_t(-alpha, xhat_r[k], ag[k]);
      }
      store_vec(a_jac + row_off, ag);
    } else {
      store_vec(a_jac + row_off, ag);
    }
  }

  // Active neighbor slots `s = bn + p`, `p in [p0, p1)`:
  for (std::size_t p = p0; p < p1; ++p) {
    const std::size_t slot = bn + p;
    const std::size_t base_off = slot * 3 * static_cast<std::size_t>(kC);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = base_off + static_cast<std::size_t>(d) * static_cast<std::size_t>(kC);
      T dz_r[kPerLane], ag[kPerLane];
      load_vec(ha_jac + row_off, dz_r);
      load_vec(a_jac + row_off, ag);
      T a_loc = T(0), g2_loc = T(0);
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) {
        const T dz = dz_r[k];
        gn2_tanh[k] = fir_math::fma_t(dz, dz, gn2_tanh[k]);
        const T g = fir_math::fma_t(dt_r[k], dz, ag[k]);
        ag[k] = g;
        if constexpr (UseNorm) {
          a_loc = fir_math::fma_t(xhat_r[k], g, a_loc);
          g2_loc = fir_math::fma_t(g, g, g2_loc);
        }
      }
      if constexpr (UseNorm) {
        const T alpha = fir_math::warp_sum<T>(a_loc) * kInvC;
        const T gn2 = fir_math::warp_sum<T>(g2_loc) * kInvC;
        sum_quad += T(3) * alpha * alpha - gn2;
#pragma unroll
        for (int k = 0; k < kPerLane; ++k) {
          scross_r[k] = fir_math::fma_t(alpha, ag[k], scross_r[k]);
          ag[k] = sc_r[k] * fir_math::fma_t(-alpha, xhat_r[k], ag[k]);
        }
        store_vec(a_jac + row_off, ag);
      } else {
        store_vec(a_jac + row_off, ag);
      }
    }
  }

  // Finalize Laplacian
  T ha_l[kPerLane], hg_l[kPerLane], al[kPerLane];
  load_vec(ha_lap + bi * static_cast<std::size_t>(kC), ha_l);
  load_scalar_cols(hg_5p.lap_ptr(b) + ic0, hg_l);
  load_vec(a_lap + bi * static_cast<std::size_t>(kC), al);

  T beta_loc = T(0);
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const T zlap = hg_l[k] + ha_l[k];
    const T anew_l = al[k] + fir_math::fma_t(dt_r[k], zlap, d2t_r[k] * gn2_tanh[k]);
    al[k] = anew_l;
    if constexpr (UseNorm) {
      beta_loc = fir_math::fma_t(xhat_r[k], anew_l, beta_loc);
    }
  }

  if constexpr (UseNorm) {
    const T beta_lap = fir_math::warp_sum<T>(beta_loc) * kInvC;
    const T s_quad = s * sum_quad;
    const T neg_2s = T(-2) * s;
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      // `sc_r[k]` already holds `gamma * s`: factor out `s` identically!
      const T lhat_div_s =
          fir_math::fma_t(-beta_lap, xhat_r[k], al[k]) + fir_math::fma_t(s_quad, xhat_r[k], neg_2s * scross_r[k]);
      al[k] = sc_r[k] * lhat_div_s;
    }
    store_vec(a_lap + bi * static_cast<std::size_t>(kC), al);
  } else {
    store_vec(a_lap + bi * static_cast<std::size_t>(kC), al);
  }
  (void)row_v;
}

// Register-resident arbitrary `C <= 32 * kMaxPerLane` fused `tanh_res (+ optional rmsnorm)` kernel!
template <typename T, int kMaxPerLane, bool UseNorm>
__global__ void fused_sparse_tanh_res_rmsnorm_jet_small_kernel(std::size_t B_c,
                                                               std::size_t ne,
                                                               std::size_t C,
                                                               T eps,
                                                               const std::size_t* __restrict__ ee_row_ptr,
                                                               ConstDeviceJetView<T> hg_5p,
                                                               const T* __restrict__ ha_val,
                                                               const T* __restrict__ ha_lap,
                                                               const T* __restrict__ ha_jac,
                                                               const T* __restrict__ b_a,
                                                               const T* __restrict__ gamma,
                                                               T* __restrict__ a_val,
                                                               T* __restrict__ a_lap,
                                                               T* __restrict__ a_jac,
                                                               T* __restrict__ prenorm_val_out,
                                                               T* __restrict__ tanh_val_out,
                                                               T* __restrict__ attended_val_out) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic0 = i * C;
  const T inv_c = T(1) / static_cast<T>(C);

  T sc_r[kMaxPerLane];
  T dt_r[kMaxPerLane];
  T d2t_r[kMaxPerLane];
  T xhat_r[kMaxPerLane];
  T gn2_tanh[kMaxPerLane];
  T scross_r[kMaxPerLane];
  T m_loc = T(0);

#pragma unroll
  for (int k = 0; k < kMaxPerLane; ++k) {
    const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
    gn2_tanh[k] = T(0);
    scross_r[k] = T(0);
    if (c < C) {
      sc_r[k] = (UseNorm && gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
      const T bc = (b_a != nullptr) ? detail::ldg_t(b_a + c) : T(0);
      const T zv = detail::ldg_t(hg_5p.val_ptr(b) + ic0 + c) + ha_val[bi * C + c] + bc;
      const T tv = fir_math::tanh_t(zv);
      if (tanh_val_out != nullptr)
        tanh_val_out[bi * C + c] = tv;
      const T dt = T(1) - tv * tv;
      dt_r[k] = dt;
      d2t_r[k] = T(-2) * tv * dt;
      const T av = a_val[bi * C + c];
      if (attended_val_out != nullptr)
        attended_val_out[bi * C + c] = av;
      const T pre = av + tv;
      if (prenorm_val_out != nullptr)
        prenorm_val_out[bi * C + c] = pre;
      xhat_r[k] = pre;
      if constexpr (UseNorm) {
        m_loc = fir_math::fma_t(pre, pre, m_loc);
      } else {
        a_val[bi * C + c] = pre;
      }
    } else {
      sc_r[k] = T(0);
      dt_r[k] = T(0);
      d2t_r[k] = T(0);
      xhat_r[k] = T(0);
    }
  }

  T s = T(1), s2 = T(1);
  if constexpr (UseNorm) {
    const T m = fir_math::warp_sum<T>(m_loc) * inv_c;
    s = fir_math::rsqrt_t(m + eps);
    s2 = s * s;
#pragma unroll
    for (int k = 0; k < kMaxPerLane; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
      xhat_r[k] *= s;
      if (c < C)
        a_val[bi * C + c] = sc_r[k] * xhat_r[k];
    }
  }

  T sum_quad = T(0);
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = (slot * 3 + static_cast<std::size_t>(d)) * C;
      const T* hgg = (u_idx == 0) ? (hg_5p.grad_ptr(b, static_cast<std::size_t>(d)) + ic0) : nullptr;
      T ag[kMaxPerLane];
      T a_loc = T(0), g2_loc = T(0);
#pragma unroll
      for (int k = 0; k < kMaxPerLane; ++k) {
        const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          T dz = ha_jac[row_off + c];
          if (hgg != nullptr)
            dz += detail::ldg_t(hgg + c);
          gn2_tanh[k] = fir_math::fma_t(dz, dz, gn2_tanh[k]);
          const T g = fir_math::fma_t(dt_r[k], dz, a_jac[row_off + c]);
          ag[k] = g;
          if constexpr (UseNorm) {
            a_loc = fir_math::fma_t(xhat_r[k], g, a_loc);
            g2_loc = fir_math::fma_t(g, g, g2_loc);
          } else {
            a_jac[row_off + c] = g;
          }
        } else {
          ag[k] = T(0);
        }
      }
      if constexpr (UseNorm) {
        const T alpha = fir_math::warp_sum<T>(a_loc) * inv_c;
        const T gn2 = fir_math::warp_sum<T>(g2_loc) * inv_c;
        sum_quad += T(3) * alpha * alpha - gn2;
#pragma unroll
        for (int k = 0; k < kMaxPerLane; ++k) {
          const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
          if (c < C) {
            scross_r[k] = fir_math::fma_t(alpha, ag[k], scross_r[k]);
            a_jac[row_off + c] = sc_r[k] * s * fir_math::fma_t(-alpha, xhat_r[k], ag[k]);
          }
        }
      }
    }
  }

  T al_r[kMaxPerLane];
  T beta_loc = T(0);
#pragma unroll
  for (int k = 0; k < kMaxPerLane; ++k) {
    const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
    if (c < C) {
      const T zlap = detail::ldg_t(hg_5p.lap_ptr(b) + ic0 + c) + ha_lap[bi * C + c];
      const T al = a_lap[bi * C + c] + fir_math::fma_t(dt_r[k], zlap, d2t_r[k] * gn2_tanh[k]);
      al_r[k] = al;
      if constexpr (UseNorm) {
        beta_loc = fir_math::fma_t(xhat_r[k], al, beta_loc);
      } else {
        a_lap[bi * C + c] = al;
      }
    } else {
      al_r[k] = T(0);
    }
  }
  if constexpr (UseNorm) {
    const T beta_lap = fir_math::warp_sum<T>(beta_loc) * inv_c;
    const T coeff_xhat = s2 * sum_quad;
    const T neg_2s2 = T(-2) * s2;
#pragma unroll
    for (int k = 0; k < kMaxPerLane; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
      if (c < C) {
        const T lhat = s * fir_math::fma_t(-beta_lap, xhat_r[k], al_r[k]) +
                       fir_math::fma_t(coeff_xhat, xhat_r[k], neg_2s2 * scross_r[k]);
        a_lap[bi * C + c] = sc_r[k] * lhat;
      }
    }
  }
}

// Arbitrary-width (`C > 256`) fused `tanh_res (+ optional rmsnorm)` using scratch `[bn, C]` buffers.
template <typename T, bool UseNorm>
__global__ void fused_sparse_tanh_res_rmsnorm_jet_general_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t C,
    T eps,
    const std::size_t* __restrict__ ee_row_ptr,
    ConstDeviceJetView<T> hg_5p,
    const T* __restrict__ ha_val,
    const T* __restrict__ ha_lap,
    const T* __restrict__ ha_jac,
    const T* __restrict__ b_a,
    const T* __restrict__ gamma,
    T* __restrict__ scratch_buf,  // `[3 * bn * C]`: `dt`, `gn2`, `scross` (plus `xhat` in 4th if UseNorm)
    T* __restrict__ a_val,
    T* __restrict__ a_lap,
    T* __restrict__ a_jac,
    T* __restrict__ prenorm_val_out,
    T* __restrict__ tanh_val_out,
    T* __restrict__ attended_val_out) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic0 = i * C;
  const T inv_c = T(1) / static_cast<T>(C);

  T* dt_buf = scratch_buf + (0 * bn + bi) * C;
  T* gn2_buf = scratch_buf + (1 * bn + bi) * C;
  T* sc_buf = scratch_buf + (2 * bn + bi) * C;
  T* xh_buf = UseNorm ? (scratch_buf + (3 * bn + bi) * C) : nullptr;

  T m_loc = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T bc = (b_a != nullptr) ? detail::ldg_t(b_a + c) : T(0);
    const T zv = detail::ldg_t(hg_5p.val_ptr(b) + ic0 + c) + ha_val[bi * C + c] + bc;
    const T tv = fir_math::tanh_t(zv);
    if (tanh_val_out != nullptr)
      tanh_val_out[bi * C + c] = tv;
    dt_buf[c] = tv;  // temporarily store `tv` to recover `dt` & `d2t`
    gn2_buf[c] = T(0);
    if constexpr (UseNorm)
      sc_buf[c] = T(0);
    const T av = a_val[bi * C + c];
    if (attended_val_out != nullptr)
      attended_val_out[bi * C + c] = av;
    const T pre = av + tv;
    if (prenorm_val_out != nullptr)
      prenorm_val_out[bi * C + c] = pre;
    if constexpr (UseNorm) {
      xh_buf[c] = pre;
      m_loc = fir_math::fma_t(pre, pre, m_loc);
    } else {
      a_val[bi * C + c] = pre;
    }
  }

  T s = T(1), s2 = T(1);
  if constexpr (UseNorm) {
    s = fir_math::rsqrt_t(fir_math::warp_sum<T>(m_loc) * inv_c + eps);
    s2 = s * s;
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T xh = xh_buf[c] * s;
      xh_buf[c] = xh;
      const T gc = (gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
      a_val[bi * C + c] = gc * xh;
    }
  }

  T sum_quad = T(0);
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = (slot * 3 + static_cast<std::size_t>(d)) * C;
      const T* hgg = (u_idx == 0) ? (hg_5p.grad_ptr(b, static_cast<std::size_t>(d)) + ic0) : nullptr;
      if constexpr (UseNorm) {
        T a_loc = T(0), g2_loc = T(0);
        for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
          const T tv = dt_buf[c];
          const T dt = T(1) - tv * tv;
          T dz = ha_jac[row_off + c];
          if (hgg != nullptr)
            dz += detail::ldg_t(hgg + c);
          gn2_buf[c] = fir_math::fma_t(dz, dz, gn2_buf[c]);
          const T g = fir_math::fma_t(dt, dz, a_jac[row_off + c]);
          a_jac[row_off + c] = g;
          a_loc = fir_math::fma_t(xh_buf[c], g, a_loc);
          g2_loc = fir_math::fma_t(g, g, g2_loc);
        }
        const T alpha = fir_math::warp_sum<T>(a_loc) * inv_c;
        const T gn2 = fir_math::warp_sum<T>(g2_loc) * inv_c;
        sum_quad += T(3) * alpha * alpha - gn2;
        for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
          const T g = a_jac[row_off + c];
          sc_buf[c] = fir_math::fma_t(alpha, g, sc_buf[c]);
          const T gc = (gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
          a_jac[row_off + c] = gc * s * fir_math::fma_t(-alpha, xh_buf[c], g);
        }
      } else {
        for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
          const T tv = dt_buf[c];
          const T dt = T(1) - tv * tv;
          T dz = ha_jac[row_off + c];
          if (hgg != nullptr)
            dz += detail::ldg_t(hgg + c);
          gn2_buf[c] = fir_math::fma_t(dz, dz, gn2_buf[c]);
          a_jac[row_off + c] = fir_math::fma_t(dt, dz, a_jac[row_off + c]);
        }
      }
    }
  }

  T beta_loc = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T tv = dt_buf[c];
    const T dt = T(1) - tv * tv;
    const T d2t = T(-2) * tv * dt;
    const T zlap = detail::ldg_t(hg_5p.lap_ptr(b) + ic0 + c) + ha_lap[bi * C + c];
    const T al = a_lap[bi * C + c] + fir_math::fma_t(dt, zlap, d2t * gn2_buf[c]);
    a_lap[bi * C + c] = al;
    if constexpr (UseNorm) {
      beta_loc = fir_math::fma_t(xh_buf[c], al, beta_loc);
    }
  }
  if constexpr (UseNorm) {
    const T beta_lap = fir_math::warp_sum<T>(beta_loc) * inv_c;
    const T coeff_xhat = s2 * sum_quad;
    const T neg_2s2 = T(-2) * s2;
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      const T gc = (gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
      const T xh = xh_buf[c];
      const T lhat =
          s * fir_math::fma_t(-beta_lap, xh, a_lap[bi * C + c]) + fir_math::fma_t(coeff_xhat, xh, neg_2s2 * sc_buf[c]);
      a_lap[bi * C + c] = gc * lhat;
    }
  }
}

// Vectorized 128-bit standalone sparse RMSNorm Forward-Laplacian for exact `C == 64` or `C == 256`!
// Safe in-place `y == x`!
template <typename T, int kC>
__global__ __launch_bounds__(128, (std::is_same_v<T, float> || kC == 64) ? 4 : 2) void sparse_rmsnorm_jet_vec_kernel(
    std::size_t B_c,
    std::size_t ne,
    T eps,
    const std::size_t* __restrict__ ee_row_ptr,
    const T* __restrict__ gamma,
    const T* __restrict__ x_val,
    const T* __restrict__ x_lap,
    const T* __restrict__ x_jac,
    T* __restrict__ y_val,
    T* __restrict__ y_lap,
    T* __restrict__ y_jac,
    T* __restrict__ prenorm_val_out) {
  static_assert(kC == 64 || kC == 256);
  constexpr int kPerLane = kC / 32;
  using Vec = std::conditional_t<std::is_same_v<T, float>, std::conditional_t<kC == 256, float4, float2>, double2>;
  constexpr int kVecW = sizeof(Vec) / sizeof(T);
  constexpr int kNumVec = kPerLane / kVecW;
  constexpr T kInvC = T(1) / static_cast<T>(kC);

  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  auto load_vec = [&](const T* row_ptr, T dst[kPerLane]) {
    const Vec* vp = reinterpret_cast<const Vec*>(row_ptr);
#pragma unroll
    for (int v = 0; v < kNumVec; ++v) {
      const Vec x = vp[v * 32 + lane];
      if constexpr (kVecW == 4) {
        dst[v * 4 + 0] = x.x;
        dst[v * 4 + 1] = x.y;
        dst[v * 4 + 2] = x.z;
        dst[v * 4 + 3] = x.w;
      } else {
        dst[v * 2 + 0] = x.x;
        dst[v * 2 + 1] = x.y;
      }
    }
  };
  auto store_vec = [&](T* row_ptr, const T src[kPerLane]) {
    Vec* vp = reinterpret_cast<Vec*>(row_ptr);
#pragma unroll
    for (int v = 0; v < kNumVec; ++v) {
      Vec x;
      if constexpr (kVecW == 4) {
        x.x = src[v * 4 + 0];
        x.y = src[v * 4 + 1];
        x.z = src[v * 4 + 2];
        x.w = src[v * 4 + 3];
      } else {
        x.x = src[v * 2 + 0];
        x.y = src[v * 2 + 1];
      }
      vp[v * 32 + lane] = x;
    }
  };

  T sc_r[kPerLane];
  if (gamma != nullptr) {
#pragma unroll
    for (int v = 0; v < kNumVec; ++v) {
      const std::size_t c0 = static_cast<std::size_t>((v * 32 + lane) * kVecW);
#pragma unroll
      for (int u = 0; u < kVecW; ++u) {
        sc_r[v * kVecW + u] = detail::ldg_t(gamma + c0 + static_cast<std::size_t>(u));
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < kPerLane; ++k)
      sc_r[k] = T(1);
  }

  T xhat_r[kPerLane], xlap_r[kPerLane], scross_r[kPerLane];
  load_vec(x_val + bi * static_cast<std::size_t>(kC), xhat_r);
  load_vec(x_lap + bi * static_cast<std::size_t>(kC), xlap_r);
  if (prenorm_val_out != nullptr) {
    store_vec(prenorm_val_out + bi * static_cast<std::size_t>(kC), xhat_r);
  }

  T m_loc = T(0);
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    scross_r[k] = T(0);
    m_loc = fir_math::fma_t(xhat_r[k], xhat_r[k], m_loc);
  }
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(m_loc) * kInvC + eps);

  T beta_loc = T(0);
  T yv_out[kPerLane];
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    xhat_r[k] *= s;
    yv_out[k] = sc_r[k] * xhat_r[k];
    sc_r[k] *= s;  // keep `gamma * s` in-place (eliminates `sc_s_r`, 0 spills in FP64!)
    beta_loc = fir_math::fma_t(xhat_r[k], xlap_r[k], beta_loc);
  }
  store_vec(y_val + bi * static_cast<std::size_t>(kC), yv_out);
  const T beta_lap = fir_math::warp_sum<T>(beta_loc) * kInvC;

  T sum_quad = T(0);
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    const std::size_t base_off = slot * 3 * static_cast<std::size_t>(kC);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = base_off + static_cast<std::size_t>(d) * static_cast<std::size_t>(kC);
      T dx_r[kPerLane];
      load_vec(x_jac + row_off, dx_r);
      T a_loc = T(0), g2_loc = T(0);
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) {
        a_loc = fir_math::fma_t(xhat_r[k], dx_r[k], a_loc);
        g2_loc = fir_math::fma_t(dx_r[k], dx_r[k], g2_loc);
      }
      const T alpha = fir_math::warp_sum<T>(a_loc) * kInvC;
      const T gn2 = fir_math::warp_sum<T>(g2_loc) * kInvC;
      sum_quad += T(3) * alpha * alpha - gn2;
#pragma unroll
      for (int k = 0; k < kPerLane; ++k) {
        scross_r[k] = fir_math::fma_t(alpha, dx_r[k], scross_r[k]);
        dx_r[k] = sc_r[k] * fir_math::fma_t(-alpha, xhat_r[k], dx_r[k]);
      }
      store_vec(y_jac + row_off, dx_r);
    }
  }

  const T s_quad = s * sum_quad;
  const T neg_2s = T(-2) * s;
#pragma unroll
  for (int k = 0; k < kPerLane; ++k) {
    const T lhat_div_s =
        fir_math::fma_t(-beta_lap, xhat_r[k], xlap_r[k]) + fir_math::fma_t(s_quad, xhat_r[k], neg_2s * scross_r[k]);
    xlap_r[k] = sc_r[k] * lhat_div_s;
  }
  store_vec(y_lap + bi * static_cast<std::size_t>(kC), xlap_r);
}

}  // namespace norm_detail

/// Fused `a_sparse = rmsnorm_opt(a_sparse + tanh_jet(ha_sparse + 5p(hg_5p) + b_a))` strictly over
/// active 1-hop slots in a SINGLE HBM pass! Native `T`, 128-bit vectorized for `C == 64, 256`.
/// Optional trailing primal caches (`prenorm_val_out`, `tanh_val_out`, `attended_val_out`) are
/// `[B_c*ne, C]` row-major buffers for JetTape reuse (zero overhead when `nullptr`).
template <typename T>
inline void launch_fused_sparse_tanh_res_rmsnorm_jet(CudaContext& ctx,
                                                     DeviceArena& arena,
                                                     const fir_nbr::ExactCsrGraphs& g,
                                                     ConstDeviceJetView<T> hg_5p,
                                                     const FirSparseJetView<T>& ha_sparse,
                                                     const T* b_a,
                                                     const T* gamma,
                                                     double eps,
                                                     bool apply_norm,
                                                     const FirSparseJetView<T>& a_sparse_inout,
                                                     T* prenorm_val_out = nullptr,
                                                     T* tanh_val_out = nullptr,
                                                     T* attended_val_out = nullptr) {
  const std::size_t bn = a_sparse_inout.B_c * a_sparse_inout.ne;
  const std::size_t C = a_sparse_inout.C;
  if (bn == 0 || C == 0)
    return;

  const unsigned int grid = static_cast<unsigned int>((bn * 32 + 127) / 128);
  const T eps_t = static_cast<T>(eps);
  const bool vec_align = detail::is_aligned16(ha_sparse.val) && detail::is_aligned16(ha_sparse.lap) &&
                         detail::is_aligned16(ha_sparse.jac) && detail::is_aligned16(a_sparse_inout.val) &&
                         detail::is_aligned16(a_sparse_inout.lap) && detail::is_aligned16(a_sparse_inout.jac) &&
                         (prenorm_val_out == nullptr || detail::is_aligned16(prenorm_val_out)) &&
                         (tanh_val_out == nullptr || detail::is_aligned16(tanh_val_out)) &&
                         (attended_val_out == nullptr || detail::is_aligned16(attended_val_out));

  auto dispatch = [&](auto use_norm_tag) {
    constexpr bool kNorm = decltype(use_norm_tag)::value;
    if (C == 256 && vec_align) {
      norm_detail::fused_sparse_tanh_res_rmsnorm_jet_vec_kernel<T, 256, kNorm><<<grid, 128, 0, ctx.stream()>>>(
          a_sparse_inout.B_c, a_sparse_inout.ne, eps_t, g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap,
          ha_sparse.jac, b_a, gamma, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, prenorm_val_out,
          tanh_val_out, attended_val_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (C == 64 && vec_align) {
      norm_detail::fused_sparse_tanh_res_rmsnorm_jet_vec_kernel<T, 64, kNorm><<<grid, 128, 0, ctx.stream()>>>(
          a_sparse_inout.B_c, a_sparse_inout.ne, eps_t, g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap,
          ha_sparse.jac, b_a, gamma, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, prenorm_val_out,
          tanh_val_out, attended_val_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (C <= 128) {
      norm_detail::fused_sparse_tanh_res_rmsnorm_jet_small_kernel<T, 4, kNorm><<<grid, 128, 0, ctx.stream()>>>(
          a_sparse_inout.B_c, a_sparse_inout.ne, C, eps_t, g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap,
          ha_sparse.jac, b_a, gamma, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, prenorm_val_out,
          tanh_val_out, attended_val_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (C <= 256) {
      norm_detail::fused_sparse_tanh_res_rmsnorm_jet_small_kernel<T, 8, kNorm><<<grid, 128, 0, ctx.stream()>>>(
          a_sparse_inout.B_c, a_sparse_inout.ne, C, eps_t, g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap,
          ha_sparse.jac, b_a, gamma, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, prenorm_val_out,
          tanh_val_out, attended_val_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      DeviceArenaScope scope(arena);
      T* scratch = arena.alloc<T>((kNorm ? 4 : 3) * bn * C);
      norm_detail::fused_sparse_tanh_res_rmsnorm_jet_general_kernel<T, kNorm><<<grid, 128, 0, ctx.stream()>>>(
          a_sparse_inout.B_c, a_sparse_inout.ne, C, eps_t, g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap,
          ha_sparse.jac, b_a, gamma, scratch, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac,
          prenorm_val_out, tanh_val_out, attended_val_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };
  if (apply_norm) {
    dispatch(std::true_type{});
  } else {
    dispatch(std::false_type{});
  }
}

/// Fused `a_sparse += tanh_jet(ha_sparse + 5p(hg_5p) + b_a)` strictly over active 1-hop slots!
/// Upgraded to warp-per-token native-`T` with 128-bit vectorized loads/stores (zero 64-bit `/` or `%`).
template <typename T>
__global__ void sparse_tanh_res_jet_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t C,
                                           const std::size_t* __restrict__ ee_row_ptr,
                                           ConstDeviceJetView<T> hg_5p,
                                           const T* __restrict__ ha_val,
                                           const T* __restrict__ ha_lap,
                                           const T* __restrict__ ha_jac,
                                           const T* __restrict__ b_a,
                                           T* __restrict__ a_val,
                                           T* __restrict__ a_lap,
                                           T* __restrict__ a_jac) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic0 = i * C;
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];

  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T bias_c = (b_a != nullptr) ? detail::ldg_t(b_a + c) : T(0);
    const T zv = detail::ldg_t(hg_5p.val_ptr(b) + ic0 + c) + ha_val[bi * C + c] + bias_c;
    const T tv = fir_math::tanh_t(zv);
    const T s2 = T(1) - tv * tv;
    const T tpp = T(-2) * tv * s2;

    T gn2 = T(0);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const std::size_t joff = (bi * 3 + static_cast<std::size_t>(d)) * C + c;
      const T dz = detail::ldg_t(hg_5p.grad_ptr(b, static_cast<std::size_t>(d)) + ic0 + c) + ha_jac[joff];
      gn2 = fir_math::fma_t(dz, dz, gn2);
      a_jac[joff] = fir_math::fma_t(s2, dz, a_jac[joff]);
    }
    for (std::size_t p = p0; p < p1; ++p) {
      const std::size_t s = bn + p;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const std::size_t joff = (s * 3 + static_cast<std::size_t>(d)) * C + c;
        const T dz = ha_jac[joff];
        gn2 = fir_math::fma_t(dz, dz, gn2);
        a_jac[joff] = fir_math::fma_t(s2, dz, a_jac[joff]);
      }
    }
    const T zlap = detail::ldg_t(hg_5p.lap_ptr(b) + ic0 + c) + ha_lap[bi * C + c];
    a_val[bi * C + c] += tv;
    a_lap[bi * C + c] += fir_math::fma_t(s2, zlap, tpp * gn2);
  }
}

template <typename T>
inline void launch_sparse_tanh_res_jet(CudaContext& ctx,
                                       const fir_nbr::ExactCsrGraphs& g,
                                       ConstDeviceJetView<T> hg_5p,
                                       const FirSparseJetView<T>& ha_sparse,
                                       const T* b_a,
                                       const FirSparseJetView<T>& a_sparse_inout) {
  const std::size_t bn = a_sparse_inout.B_c * a_sparse_inout.ne;
  const std::size_t C = a_sparse_inout.C;
  if (bn == 0 || C == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((bn * 32 + 127) / 128);
  const bool vec_align = detail::is_aligned16(ha_sparse.val) && detail::is_aligned16(ha_sparse.lap) &&
                         detail::is_aligned16(ha_sparse.jac) && detail::is_aligned16(a_sparse_inout.val) &&
                         detail::is_aligned16(a_sparse_inout.lap) && detail::is_aligned16(a_sparse_inout.jac);
  if (C == 256 && vec_align) {
    norm_detail::fused_sparse_tanh_res_rmsnorm_jet_vec_kernel<T, 256, false><<<grid, 128, 0, ctx.stream()>>>(
        a_sparse_inout.B_c, a_sparse_inout.ne, T(0), g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap, ha_sparse.jac,
        b_a, nullptr, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, nullptr, nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64 && vec_align) {
    norm_detail::fused_sparse_tanh_res_rmsnorm_jet_vec_kernel<T, 64, false><<<grid, 128, 0, ctx.stream()>>>(
        a_sparse_inout.B_c, a_sparse_inout.ne, T(0), g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap, ha_sparse.jac,
        b_a, nullptr, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, nullptr, nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    sparse_tanh_res_jet_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
        a_sparse_inout.B_c, a_sparse_inout.ne, C, g.ee_row_ptr, hg_5p, ha_sparse.val, ha_sparse.lap, ha_sparse.jac, b_a,
        a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Exact 1-hop sparse RMSNorm Forward-Laplacian (1 warp per token `bi`, safe in-place `y == x`!).
/// Native `T` throughout, register-cached `gamma`!
template <typename T, int kMaxPerLane = 8>
__global__ void sparse_rmsnorm_jet_warp_small_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t C,
                                                     T eps,
                                                     const std::size_t* __restrict__ ee_row_ptr,
                                                     const T* __restrict__ gamma,
                                                     const T* __restrict__ x_val,
                                                     const T* __restrict__ x_lap,
                                                     const T* __restrict__ x_jac,
                                                     T* __restrict__ y_val,
                                                     T* __restrict__ y_lap,
                                                     T* __restrict__ y_jac,
                                                     T* __restrict__ prenorm_val_out) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  const T inv_c = T(1) / static_cast<T>(C);
  T sc_reg[kMaxPerLane];
  T x_reg[kMaxPerLane];
  T xlap_reg[kMaxPerLane];
  T scross_reg[kMaxPerLane];
  T m_loc = T(0);

#pragma unroll
  for (int k = 0; k < kMaxPerLane; ++k) {
    const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
    scross_reg[k] = T(0);
    if (c < C) {
      sc_reg[k] = (gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
      const T xv = x_val[bi * C + c];
      if (prenorm_val_out != nullptr)
        prenorm_val_out[bi * C + c] = xv;
      x_reg[k] = xv;
      xlap_reg[k] = x_lap[bi * C + c];
      m_loc = fir_math::fma_t(xv, xv, m_loc);
    } else {
      sc_reg[k] = T(0);
      x_reg[k] = T(0);
      xlap_reg[k] = T(0);
    }
  }
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(m_loc) * inv_c + eps);
  const T s2 = s * s;

  T beta_loc = T(0);
#pragma unroll
  for (int k = 0; k < kMaxPerLane; ++k) {
    const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
    x_reg[k] *= s;
    if (c < C) {
      y_val[bi * C + c] = sc_reg[k] * x_reg[k];
      beta_loc = fir_math::fma_t(x_reg[k], xlap_reg[k], beta_loc);
    }
  }
  const T beta_lap = fir_math::warp_sum<T>(beta_loc) * inv_c;

  T sum_quad = T(0);
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = (slot * 3 + static_cast<std::size_t>(d)) * C;
      T dx_reg[kMaxPerLane];
      T a_loc = T(0), g_loc = T(0);
#pragma unroll
      for (int k = 0; k < kMaxPerLane; ++k) {
        const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          const T dx = x_jac[row_off + c];
          dx_reg[k] = dx;
          a_loc = fir_math::fma_t(x_reg[k], dx, a_loc);
          g_loc = fir_math::fma_t(dx, dx, g_loc);
        } else {
          dx_reg[k] = T(0);
        }
      }
      const T alpha = fir_math::warp_sum<T>(a_loc) * inv_c;
      const T gn2 = fir_math::warp_sum<T>(g_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - gn2;
#pragma unroll
      for (int k = 0; k < kMaxPerLane; ++k) {
        const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
        if (c < C) {
          scross_reg[k] = fir_math::fma_t(alpha, dx_reg[k], scross_reg[k]);
          y_jac[row_off + c] = sc_reg[k] * s * fir_math::fma_t(-alpha, x_reg[k], dx_reg[k]);
        }
      }
    }
  }

  const T coeff_xhat = s2 * sum_quad;
  const T neg_2s2 = T(-2) * s2;
#pragma unroll
  for (int k = 0; k < kMaxPerLane; ++k) {
    const std::size_t c = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
    if (c < C) {
      const T xhat = x_reg[k];
      const T lhat = s * fir_math::fma_t(-beta_lap, xhat, xlap_reg[k]) +
                     fir_math::fma_t(coeff_xhat, xhat, neg_2s2 * scross_reg[k]);
      y_lap[bi * C + c] = sc_reg[k] * lhat;
    }
  }
}

/// General arbitrary-width (`C > 256`) sparse RMSNorm Forward-Laplacian (native `T`, safe in-place!).
template <typename T>
__global__ void sparse_rmsnorm_jet_warp_general_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t C,
                                                       T eps,
                                                       const std::size_t* __restrict__ ee_row_ptr,
                                                       const T* __restrict__ gamma,
                                                       const T* __restrict__ x_val,
                                                       const T* __restrict__ x_lap,
                                                       const T* __restrict__ x_jac,
                                                       T* __restrict__ scross_buf,
                                                       T* __restrict__ y_val,
                                                       T* __restrict__ y_lap,
                                                       T* __restrict__ y_jac,
                                                       T* __restrict__ prenorm_val_out) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn)
    return;

  const T inv_c = T(1) / static_cast<T>(C);
  T* sc = scross_buf + bi * C;

  T m_loc = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T xv = x_val[bi * C + c];
    if (prenorm_val_out != nullptr)
      prenorm_val_out[bi * C + c] = xv;
    m_loc = fir_math::fma_t(xv, xv, m_loc);
    sc[c] = T(0);
  }
  const T s = fir_math::rsqrt_t(fir_math::warp_sum<T>(m_loc) * inv_c + eps);
  const T s2 = s * s;

  T beta_loc = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T xhat = s * x_val[bi * C + c];
    beta_loc = fir_math::fma_t(xhat, x_lap[bi * C + c], beta_loc);
  }
  const T beta_lap = fir_math::warp_sum<T>(beta_loc) * inv_c;

  T sum_quad = T(0);
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = (slot * 3 + static_cast<std::size_t>(d)) * C;
      T a_loc = T(0), g_loc = T(0);
      for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
        const T xhat = s * x_val[bi * C + c];
        const T dx = x_jac[row_off + c];
        a_loc = fir_math::fma_t(xhat, dx, a_loc);
        g_loc = fir_math::fma_t(dx, dx, g_loc);
      }
      const T alpha = fir_math::warp_sum<T>(a_loc) * inv_c;
      const T gn2 = fir_math::warp_sum<T>(g_loc) * inv_c;
      sum_quad += T(3) * alpha * alpha - gn2;
      for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
        const T xhat = s * x_val[bi * C + c];
        const T dx = x_jac[row_off + c];
        sc[c] = fir_math::fma_t(alpha, dx, sc[c]);
        const T gc = (gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
        y_jac[row_off + c] = gc * s * fir_math::fma_t(-alpha, xhat, dx);
      }
    }
  }

  const T coeff_xhat = s2 * sum_quad;
  const T neg_2s2 = T(-2) * s2;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const T gc = (gamma != nullptr) ? detail::ldg_t(gamma + c) : T(1);
    const T xhat = s * x_val[bi * C + c];
    const T xlap = x_lap[bi * C + c];
    const T lhat = s * fir_math::fma_t(-beta_lap, xhat, xlap) + fir_math::fma_t(coeff_xhat, xhat, neg_2s2 * sc[c]);
    y_val[bi * C + c] = gc * xhat;
    y_lap[bi * C + c] = gc * lhat;
  }
}

template <typename T>
inline void launch_sparse_rmsnorm_jet(CudaContext& ctx,
                                      DeviceArena& arena,
                                      const fir_nbr::ExactCsrGraphs& g,
                                      const FirSparseJetView<T>& x_sparse,
                                      const T* gamma,
                                      double eps,
                                      const FirSparseJetView<T>& y_sparse,
                                      T* prenorm_val_out = nullptr) {
  const std::size_t bn = x_sparse.B_c * x_sparse.ne;
  const std::size_t C = x_sparse.C;
  if (bn == 0 || C == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((bn * 32 + 127) / 128);
  const T eps_t = static_cast<T>(eps);
  const bool vec_align = detail::is_aligned16(x_sparse.val) && detail::is_aligned16(x_sparse.lap) &&
                         detail::is_aligned16(x_sparse.jac) && detail::is_aligned16(y_sparse.val) &&
                         detail::is_aligned16(y_sparse.lap) && detail::is_aligned16(y_sparse.jac) &&
                         (prenorm_val_out == nullptr || detail::is_aligned16(prenorm_val_out));
  if (C == 256 && vec_align) {
    norm_detail::sparse_rmsnorm_jet_vec_kernel<T, 256><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, eps_t, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap, x_sparse.jac, y_sparse.val,
        y_sparse.lap, y_sparse.jac, prenorm_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C == 64 && vec_align) {
    norm_detail::sparse_rmsnorm_jet_vec_kernel<T, 64><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, eps_t, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap, x_sparse.jac, y_sparse.val,
        y_sparse.lap, y_sparse.jac, prenorm_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 128) {
    sparse_rmsnorm_jet_warp_small_kernel<T, 4><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, C, eps_t, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap, x_sparse.jac,
        y_sparse.val, y_sparse.lap, y_sparse.jac, prenorm_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (C <= 256) {
    sparse_rmsnorm_jet_warp_small_kernel<T, 8><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, C, eps_t, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap, x_sparse.jac,
        y_sparse.val, y_sparse.lap, y_sparse.jac, prenorm_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    DeviceArenaScope scope(arena);
    T* sc_buf = arena.alloc<T>(bn * C);
    sparse_rmsnorm_jet_warp_general_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, C, eps_t, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap, x_sparse.jac, sc_buf,
        y_sparse.val, y_sparse.lap, y_sparse.jac, prenorm_val_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// -----------------------------------------------------------------------------
// Spin-Channel Sparse `orbital_lr` Projection + 1e `env_lr_5p` Fusion
// -----------------------------------------------------------------------------

static __global__ void count_spin_ch_edges_per_walker_kernel(std::size_t B_c,
                                                             std::size_t ne,
                                                             std::size_t row_off,
                                                             std::size_t n_el,
                                                             const std::size_t* __restrict__ ee_row_ptr,
                                                             std::size_t* __restrict__ ch_edge_cnt_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  const std::size_t r0 = ee_row_ptr[b * ne + row_off];
  const std::size_t r1 = ee_row_ptr[b * ne + row_off + n_el];
  ch_edge_cnt_out[b] = r1 - r0;
}

template <typename T>
__global__ void gather_spin_ch_sparse_val_lap_jac_kernel(std::size_t B_c,
                                                         std::size_t ne,
                                                         std::size_t row_off,
                                                         std::size_t n_el,
                                                         std::size_t C,
                                                         const std::size_t* __restrict__ ee_row_ptr,
                                                         const std::size_t* __restrict__ ch_edge_off,
                                                         const T* __restrict__ src_val,
                                                         const T* __restrict__ src_lap,
                                                         const T* __restrict__ src_jac,
                                                         T* __restrict__ dst_val,
                                                         T* __restrict__ dst_lap,
                                                         T* __restrict__ dst_jac,
                                                         std::size_t ch_bn) {
  (void)B_c;
  (void)ee_row_ptr;
  (void)ch_edge_off;
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= ch_bn)
    return;

  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi = b * ne + row_off + i_loc;

  const T* sv = src_val + bi * C;
  const T* sl = src_lap + bi * C;
  const T* sj0 = src_jac + (bi * 3 + 0) * C;
  const T* sj1 = src_jac + (bi * 3 + 1) * C;
  const T* sj2 = src_jac + (bi * 3 + 2) * C;

  T* dv = dst_val + row * C;
  T* dl = dst_lap + row * C;
  T* dj0 = dst_jac + (row * 3 + 0) * C;
  T* dj1 = dst_jac + (row * 3 + 1) * C;
  T* dj2 = dst_jac + (row * 3 + 2) * C;

  using Vec = typename detail::Vec128Trait<T>::Vec;
  constexpr std::size_t kW = detail::Vec128Trait<T>::kWidth;
  if ((C & (kW - 1)) == 0 && ((reinterpret_cast<std::uintptr_t>(sv) | reinterpret_cast<std::uintptr_t>(dv) |
                               reinterpret_cast<std::uintptr_t>(sl) | reinterpret_cast<std::uintptr_t>(dl) |
                               reinterpret_cast<std::uintptr_t>(sj0) | reinterpret_cast<std::uintptr_t>(dj0)) &
                              15u) == 0u) {
    const std::size_t nv = C / kW;
    for (std::size_t v = static_cast<std::size_t>(lane); v < nv; v += 32) {
      reinterpret_cast<Vec*>(dv)[v] = reinterpret_cast<const Vec*>(sv)[v];
      reinterpret_cast<Vec*>(dl)[v] = reinterpret_cast<const Vec*>(sl)[v];
      reinterpret_cast<Vec*>(dj0)[v] = reinterpret_cast<const Vec*>(sj0)[v];
      reinterpret_cast<Vec*>(dj1)[v] = reinterpret_cast<const Vec*>(sj1)[v];
      reinterpret_cast<Vec*>(dj2)[v] = reinterpret_cast<const Vec*>(sj2)[v];
    }
  } else {
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
      dv[c] = sv[c];
      dl[c] = sl[c];
      dj0[c] = sj0[c];
      dj1[c] = sj1[c];
      dj2[c] = sj2[c];
    }
  }
}

/// Division-free contiguous 128-bit vectorized neighbor Jacobian gather per walker!
template <typename T>
__global__ void gather_spin_ch_sparse_nb_jac_kernel(std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t row_off,
                                                    std::size_t n_el,
                                                    std::size_t C,
                                                    std::size_t bn_all,
                                                    std::size_t ch_bn,
                                                    const std::size_t* __restrict__ ee_row_ptr,
                                                    const std::size_t* __restrict__ ch_edge_off,
                                                    const T* __restrict__ src_jac,
                                                    T* __restrict__ dst_jac) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  using Vec = typename detail::Vec128Trait<T>::Vec;
  constexpr std::size_t kW = detail::Vec128Trait<T>::kWidth;

  for (std::size_t b = static_cast<std::size_t>(blockIdx.y); b < B_c; b += gridDim.y) {
    const std::size_t p_start = ee_row_ptr[b * ne + row_off];
    const std::size_t p_end = ee_row_ptr[b * ne + row_off + n_el];
    const std::size_t cnt = p_end - p_start;
    if (cnt == 0)
      continue;

    const std::size_t tot = cnt * 3 * C;
    const T* src_ptr = src_jac + (bn_all + p_start) * (3 * C);
    T* dst_ptr = dst_jac + (ch_bn + ch_edge_off[b]) * (3 * C);

    if ((tot & (kW - 1)) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(src_ptr) | reinterpret_cast<std::uintptr_t>(dst_ptr)) & 15u) == 0u) {
      const std::size_t n_vec = tot / kW;
      const Vec* sv = reinterpret_cast<const Vec*>(src_ptr);
      Vec* dv = reinterpret_cast<Vec*>(dst_ptr);
      for (std::size_t idx = tid; idx < n_vec; idx += stride) {
        dv[idx] = detail::ldg_t(sv + idx);
      }
    } else {
      for (std::size_t idx = tid; idx < tot; idx += stride) {
        dst_ptr[idx] = detail::ldg_t(src_ptr + idx);
      }
    }
  }
}

template <typename T>
__global__ void scatter_fuse_env_lr_self_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t row_off,
                                                std::size_t n_el,
                                                std::size_t D_out,
                                                const T* __restrict__ olr_val,
                                                const T* __restrict__ olr_lap,
                                                const T* __restrict__ olr_jac,
                                                ConstDeviceJetView<T> env_lr_5p,
                                                T* __restrict__ plr_val,
                                                T* __restrict__ plr_lap,
                                                T* __restrict__ plr_jac) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= B_c * n_el)
    return;

  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi = b * ne + row_off + i_loc;

  const T* pv_p = olr_val + row * D_out;
  const T* pl_p = olr_lap + row * D_out;
  const T* pg0_p = olr_jac + (row * 3 + 0) * D_out;
  const T* pg1_p = olr_jac + (row * 3 + 1) * D_out;
  const T* pg2_p = olr_jac + (row * 3 + 2) * D_out;

  const T* ev_p = env_lr_5p.val_ptr(row);
  const T* eg0_p = env_lr_5p.grad_ptr(row, 0);
  const T* eg1_p = env_lr_5p.grad_ptr(row, 1);
  const T* eg2_p = env_lr_5p.grad_ptr(row, 2);
  const T* el_p = env_lr_5p.lap_ptr(row);

  T* out_v = plr_val + bi * D_out;
  T* out_l = plr_lap + bi * D_out;
  T* out_j0 = plr_jac + (bi * 3 + 0) * D_out;
  T* out_j1 = plr_jac + (bi * 3 + 1) * D_out;
  T* out_j2 = plr_jac + (bi * 3 + 2) * D_out;

  for (std::size_t m = static_cast<std::size_t>(lane); m < D_out; m += 32) {
    const T pv = pv_p[m], pl = pl_p[m];
    const T pg0 = pg0_p[m], pg1 = pg1_p[m], pg2 = pg2_p[m];
    const T ev = detail::ldg_t(ev_p + m), el = detail::ldg_t(el_p + m);
    const T eg0 = detail::ldg_t(eg0_p + m), eg1 = detail::ldg_t(eg1_p + m), eg2 = detail::ldg_t(eg2_p + m);

    out_v[m] = pv * ev;
    out_j0[m] = fir_math::fma_t(pg0, ev, pv * eg0);
    out_j1[m] = fir_math::fma_t(pg1, ev, pv * eg1);
    out_j2[m] = fir_math::fma_t(pg2, ev, pv * eg2);
    out_l[m] = fir_math::fma_t(pl, ev, fir_math::fma_t(pv, el, T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2)));
  }
}

/// Division-free warp-per-edge 128-bit vectorized neighbor scatter + `env_lr` fusion!
template <typename T>
__global__ void scatter_fuse_env_lr_nb_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t row_off,
                                              std::size_t n_el,
                                              std::size_t D_out,
                                              std::size_t bn_all,
                                              std::size_t ch_bn,
                                              const std::size_t* __restrict__ ee_row_ptr,
                                              const int* __restrict__ ee_edge_src,
                                              const std::size_t* __restrict__ ch_edge_off,
                                              const T* __restrict__ olr_jac,
                                              ConstDeviceJetView<T> env_lr_5p,
                                              T* __restrict__ plr_jac) {
  const std::size_t warp_in_w = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const std::size_t warps_per_w = (static_cast<std::size_t>(gridDim.x) * blockDim.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  using Vec = typename detail::Vec128Trait<T>::Vec;
  constexpr std::size_t kW = detail::Vec128Trait<T>::kWidth;

  for (std::size_t b = static_cast<std::size_t>(blockIdx.y); b < B_c; b += gridDim.y) {
    const std::size_t p_start = ee_row_ptr[b * ne + row_off];
    const std::size_t p_end = ee_row_ptr[b * ne + row_off + n_el];
    const std::size_t cnt = p_end - p_start;
    if (cnt == 0)
      continue;
    const std::size_t src_base = ch_bn + ch_edge_off[b];

    for (std::size_t k = warp_in_w; k < cnt; k += warps_per_w) {
      const std::size_t p = p_start + k;
      const std::size_t i = static_cast<std::size_t>(ee_edge_src[p]);
      const std::size_t row = b * n_el + (i - row_off);
      const T* ev_p = env_lr_5p.val_ptr(row);
      const std::size_t s_src = src_base + k;
      const std::size_t s_dst = bn_all + p;

      const T* s0 = olr_jac + (s_src * 3 + 0) * D_out;
      const T* s1 = olr_jac + (s_src * 3 + 1) * D_out;
      const T* s2 = olr_jac + (s_src * 3 + 2) * D_out;
      T* d0 = plr_jac + (s_dst * 3 + 0) * D_out;
      T* d1 = plr_jac + (s_dst * 3 + 1) * D_out;
      T* d2 = plr_jac + (s_dst * 3 + 2) * D_out;

      if ((D_out & (kW - 1)) == 0 && ((reinterpret_cast<std::uintptr_t>(ev_p) | reinterpret_cast<std::uintptr_t>(s0) |
                                       reinterpret_cast<std::uintptr_t>(d0)) &
                                      15u) == 0u) {
        const std::size_t nv = D_out / kW;
        for (std::size_t v = static_cast<std::size_t>(lane); v < nv; v += 32) {
          const Vec ev = detail::ldg_t(reinterpret_cast<const Vec*>(ev_p) + v);
          const Vec v0 = reinterpret_cast<const Vec*>(s0)[v];
          const Vec v1 = reinterpret_cast<const Vec*>(s1)[v];
          const Vec v2 = reinterpret_cast<const Vec*>(s2)[v];
          Vec o0, o1, o2;
          if constexpr (kW == 4) {
            o0 = make_float4(v0.x * ev.x, v0.y * ev.y, v0.z * ev.z, v0.w * ev.w);
            o1 = make_float4(v1.x * ev.x, v1.y * ev.y, v1.z * ev.z, v1.w * ev.w);
            o2 = make_float4(v2.x * ev.x, v2.y * ev.y, v2.z * ev.z, v2.w * ev.w);
          } else {
            o0 = make_double2(v0.x * ev.x, v0.y * ev.y);
            o1 = make_double2(v1.x * ev.x, v1.y * ev.y);
            o2 = make_double2(v2.x * ev.x, v2.y * ev.y);
          }
          reinterpret_cast<Vec*>(d0)[v] = o0;
          reinterpret_cast<Vec*>(d1)[v] = o1;
          reinterpret_cast<Vec*>(d2)[v] = o2;
        }
      } else {
        for (std::size_t m = static_cast<std::size_t>(lane); m < D_out; m += 32) {
          const T ev = detail::ldg_t(ev_p + m);
          d0[m] = s0[m] * ev;
          d1[m] = s1[m] * ev;
          d2[m] = s2[m] * ev;
        }
      }
    }
  }
}

template <typename T>
__global__ void fuse_env_lr_self_inplace_kernel(std::size_t bn_all,
                                                std::size_t D_out,
                                                ConstDeviceJetView<T> env_lr_5p,
                                                T* __restrict__ plr_val,
                                                T* __restrict__ plr_lap,
                                                T* __restrict__ plr_jac) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (bi >= bn_all)
    return;

  T* pv_p = plr_val + bi * D_out;
  T* pl_p = plr_lap + bi * D_out;
  T* pg0_p = plr_jac + (bi * 3 + 0) * D_out;
  T* pg1_p = plr_jac + (bi * 3 + 1) * D_out;
  T* pg2_p = plr_jac + (bi * 3 + 2) * D_out;

  const T* ev_p = env_lr_5p.val_ptr(bi);
  const T* eg0_p = env_lr_5p.grad_ptr(bi, 0);
  const T* eg1_p = env_lr_5p.grad_ptr(bi, 1);
  const T* eg2_p = env_lr_5p.grad_ptr(bi, 2);
  const T* el_p = env_lr_5p.lap_ptr(bi);

  for (std::size_t m = static_cast<std::size_t>(lane); m < D_out; m += 32) {
    const T pv = pv_p[m], pl = pl_p[m];
    const T pg0 = pg0_p[m], pg1 = pg1_p[m], pg2 = pg2_p[m];
    const T ev = detail::ldg_t(ev_p + m), el = detail::ldg_t(el_p + m);
    const T eg0 = detail::ldg_t(eg0_p + m), eg1 = detail::ldg_t(eg1_p + m), eg2 = detail::ldg_t(eg2_p + m);

    pv_p[m] = pv * ev;
    pg0_p[m] = fir_math::fma_t(pg0, ev, pv * eg0);
    pg1_p[m] = fir_math::fma_t(pg1, ev, pv * eg1);
    pg2_p[m] = fir_math::fma_t(pg2, ev, pv * eg2);
    pl_p[m] = fir_math::fma_t(pl, ev, fir_math::fma_t(pv, el, T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2)));
  }
}

template <typename T>
__global__ void fuse_env_lr_inplace_nb_kernel(std::size_t E_dir_total,
                                              std::size_t ne,
                                              std::size_t D_out,
                                              std::size_t bn_all,
                                              const int* __restrict__ ee_edge_w,
                                              const int* __restrict__ ee_edge_src,
                                              ConstDeviceJetView<T> env_lr_5p,
                                              T* __restrict__ plr_jac) {
  const std::size_t p = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (p >= E_dir_total)
    return;

  const std::size_t bi = static_cast<std::size_t>(ee_edge_w[p]) * ne + static_cast<std::size_t>(ee_edge_src[p]);
  const T* ev_p = env_lr_5p.val_ptr(bi);
  const std::size_t s = bn_all + p;
  T* j0 = plr_jac + (s * 3 + 0) * D_out;
  T* j1 = plr_jac + (s * 3 + 1) * D_out;
  T* j2 = plr_jac + (s * 3 + 2) * D_out;

  using Vec = typename detail::Vec128Trait<T>::Vec;
  constexpr std::size_t kW = detail::Vec128Trait<T>::kWidth;
  if ((D_out & (kW - 1)) == 0 &&
      ((reinterpret_cast<std::uintptr_t>(ev_p) | reinterpret_cast<std::uintptr_t>(j0)) & 15u) == 0u) {
    const std::size_t nv = D_out / kW;
    for (std::size_t v = static_cast<std::size_t>(lane); v < nv; v += 32) {
      const Vec ev = detail::ldg_t(reinterpret_cast<const Vec*>(ev_p) + v);
      Vec v0 = reinterpret_cast<Vec*>(j0)[v];
      Vec v1 = reinterpret_cast<Vec*>(j1)[v];
      Vec v2 = reinterpret_cast<Vec*>(j2)[v];
      if constexpr (kW == 4) {
        v0 = make_float4(v0.x * ev.x, v0.y * ev.y, v0.z * ev.z, v0.w * ev.w);
        v1 = make_float4(v1.x * ev.x, v1.y * ev.y, v1.z * ev.z, v1.w * ev.w);
        v2 = make_float4(v2.x * ev.x, v2.y * ev.y, v2.z * ev.z, v2.w * ev.w);
      } else {
        v0 = make_double2(v0.x * ev.x, v0.y * ev.y);
        v1 = make_double2(v1.x * ev.x, v1.y * ev.y);
        v2 = make_double2(v2.x * ev.x, v2.y * ev.y);
      }
      reinterpret_cast<Vec*>(j0)[v] = v0;
      reinterpret_cast<Vec*>(j1)[v] = v1;
      reinterpret_cast<Vec*>(j2)[v] = v2;
    }
  } else {
    for (std::size_t m = static_cast<std::size_t>(lane); m < D_out; m += 32) {
      const T ev = detail::ldg_t(ev_p + m);
      j0[m] *= ev;
      j1[m] *= ev;
      j2[m] *= ev;
    }
  }
}

/// Project `a_sparse` through `orbital_lr[ch_idx]` and fuse with 1e `env_lr_5p` into `plr_sparse`!
/// Performs ZERO `ctx.synchronize()` when `n_nb_ch_hint != SIZE_MAX` OR when `g.spin_ch_nb_edges`
/// was precomputed by `build_exact_csr_graphs`! Runs ONE contiguous cuBLAS GEMM per channel.
template <typename T>
inline void launch_project_and_fuse_orbital_lr_sparse(CudaContext& ctx,
                                                      DeviceArena& arena,
                                                      const fir_nbr::ExactCsrGraphs& g,
                                                      std::size_t row_off,
                                                      std::size_t n_el,
                                                      bool single_channel,
                                                      const FirSparseJetView<T>& a_sparse,
                                                      ConstDeviceMatrixView<T> W_lr,
                                                      ConstDeviceJetView<T> env_lr_5p,
                                                      const FirSparseJetView<T>& plr_sparse,
                                                      std::size_t n_nb_ch_hint = SIZE_MAX) {
  const std::size_t B_c = a_sparse.B_c;
  const std::size_t ne = a_sparse.ne;
  const std::size_t d_a = a_sparse.C;
  const std::size_t D_out = plr_sparse.C;
  const std::size_t bn_all = B_c * ne;
  if (B_c == 0 || n_el == 0 || D_out == 0)
    return;

  ScopedHighPrecisionMatmul high_prec(ctx);

  if (single_channel) {
    launch_sparse_linear_jet<T>(ctx, a_sparse, W_lr, nullptr, plr_sparse);
    fuse_env_lr_self_inplace_kernel<T><<<static_cast<unsigned int>((bn_all * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        bn_all, D_out, env_lr_5p, plr_sparse.val, plr_sparse.lap, plr_sparse.jac);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (g.E_dir_total > 0) {
      fuse_env_lr_inplace_nb_kernel<T>
          <<<static_cast<unsigned int>((g.E_dir_total * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              g.E_dir_total, ne, D_out, bn_all, g.ee_edge_w, g.ee_edge_src, env_lr_5p, plr_sparse.jac);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // Multi-channel (`n_ch == 2`): compact channel's active slots, run ONE packed GEMM, scatter+fuse!
  DeviceArenaScope scope(arena);
  const std::size_t ch_bn = B_c * n_el;
  std::size_t* ch_cnt = arena.alloc<std::size_t>(B_c);
  std::size_t* ch_off = arena.alloc<std::size_t>(B_c + 1);
  count_spin_ch_edges_per_walker_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, row_off, n_el, g.ee_row_ptr, ch_cnt);
  FERMINET_CUDA_LAUNCH_CHECK();
  fir_nbr::exclusive_scan_size_t(ctx, arena, ch_cnt, ch_off, B_c);

  std::size_t E_ch = n_nb_ch_hint;
  if (E_ch == SIZE_MAX) {
    E_ch = g.spin_ch_nb_edges(row_off, n_el);
  }
  if (E_ch == SIZE_MAX) {
    if (g.E_dir_total == 0) {
      E_ch = 0;
    } else {
      std::size_t* h_tot = ctx.staging_ptr<std::size_t>(1);
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(h_tot, ch_off + B_c, sizeof(std::size_t), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      E_ch = *h_tot;
    }
  }

  const std::size_t E_ch_alloc =
      (g.E_dir_alloc > g.E_dir_total) ? std::max<std::size_t>(E_ch, (g.E_dir_alloc + 1) / 2) : E_ch;
  const std::size_t S_ch = ch_bn + E_ch;
  const std::size_t S_ch_alloc = ch_bn + E_ch_alloc;

  // Contiguous `[val(ch_bn), lap(ch_bn), jac(3*S_ch_alloc)]` buffers -> ONE cuBLAS GEMM!
  T* a_ch_base = arena.alloc<T>((2 * ch_bn + 3 * S_ch_alloc) * d_a);
  T* a_ch_val = a_ch_base;
  T* a_ch_lap = a_ch_base + ch_bn * d_a;
  T* a_ch_jac = a_ch_base + 2 * ch_bn * d_a;

  gather_spin_ch_sparse_val_lap_jac_kernel<T>
      <<<static_cast<unsigned int>((ch_bn * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, ne, row_off, n_el, d_a, g.ee_row_ptr, ch_off, a_sparse.val, a_sparse.lap, a_sparse.jac, a_ch_val,
          a_ch_lap, a_ch_jac, ch_bn);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (E_ch > 0) {
    const std::size_t avg_e = E_ch / std::max<std::size_t>(1, B_c) + 1;
    const unsigned int gy = static_cast<unsigned int>(std::min<std::size_t>(B_c, 65535));
    const std::size_t max_gx = (B_c >= 64) ? 16 : 64;
    const unsigned int gx = static_cast<unsigned int>(std::min<std::size_t>(
        max_gx, std::max<std::size_t>(1, (avg_e * 3 * d_a / detail::Vec128Trait<T>::kWidth + 255) / 256)));
    gather_spin_ch_sparse_nb_jac_kernel<T><<<dim3(gx, gy), 256, 0, ctx.stream()>>>(
        B_c, ne, row_off, n_el, d_a, bn_all, ch_bn, g.ee_row_ptr, ch_off, a_sparse.jac, a_ch_jac);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  T* olr_base = arena.alloc<T>((2 * ch_bn + 3 * S_ch_alloc) * D_out);
  T* olr_val = olr_base;
  T* olr_lap = olr_base + ch_bn * D_out;
  T* olr_jac = olr_base + 2 * ch_bn * D_out;

  blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_ch_base, 2 * ch_bn + 3 * S_ch, d_a), W_lr,
                DeviceMatrixView<T>(olr_base, 2 * ch_bn + 3 * S_ch, D_out));

  scatter_fuse_env_lr_self_kernel<T><<<static_cast<unsigned int>((ch_bn * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      B_c, ne, row_off, n_el, D_out, olr_val, olr_lap, olr_jac, env_lr_5p, plr_sparse.val, plr_sparse.lap,
      plr_sparse.jac);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (E_ch > 0) {
    const std::size_t avg_e = E_ch / std::max<std::size_t>(1, B_c) + 1;
    const unsigned int gy = static_cast<unsigned int>(std::min<std::size_t>(B_c, 65535));
    const unsigned int gx =
        static_cast<unsigned int>(std::min<std::size_t>(64, std::max<std::size_t>(1, (avg_e + 3) / 4)));
    scatter_fuse_env_lr_nb_kernel<T><<<dim3(gx, gy), 128, 0, ctx.stream()>>>(B_c, ne, row_off, n_el, D_out, bn_all,
                                                                             ch_bn, g.ee_row_ptr, g.ee_edge_src, ch_off,
                                                                             olr_jac, env_lr_5p, plr_sparse.jac);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// =============================================================================
// 2. Pack Concatenated `pair_w` Matrix (`[32, (1 + n_dense) * H]`) for 1-GEMM Pair Bias
// =============================================================================

template <typename T>
__global__ void pack_pair_w_cat_kernel(std::size_t H,
                                       std::size_t num_layers_attn,
                                       std::size_t layer_idx,
                                       const T* __restrict__ W_src,
                                       T* __restrict__ W_cat_dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= fir_math::kPairFeatDim * H)
    return;
  const std::size_t h = idx % H;
  const std::size_t m = idx / H;
  W_cat_dst[m * (num_layers_attn * H) + layer_idx * H + h] = W_src[idx];
}

template <typename T>
inline T* build_pair_w_cat(CudaContext& ctx,
                           DeviceArena& arena,
                           const net::FirNodusFormerWavefunction::Layout& lay,
                           std::size_t H,
                           const T* P) {
  const std::size_t n_attn = 1 + lay.dense_attn.size();
  const std::size_t stride = n_attn * H;
  T* W_cat = arena.alloc<T>(fir_math::kPairFeatDim * stride);
  const unsigned int blks = static_cast<unsigned int>((fir_math::kPairFeatDim * H + 255) / 256);
  pack_pair_w_cat_kernel<T><<<blks, 256, 0, ctx.stream()>>>(H, n_attn, 0, P + lay.attn_l0.pair_w.off_w, W_cat);
  FERMINET_CUDA_LAUNCH_CHECK();
  for (std::size_t d = 0; d < lay.dense_attn.size(); ++d) {
    pack_pair_w_cat_kernel<T>
        <<<blks, 256, 0, ctx.stream()>>>(H, n_attn, 1 + d, P + lay.dense_attn[d].pair_w.off_w, W_cat);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  return W_cat;
}

// =============================================================================
// 3 & 4. Self-Anchored Cutoff-Weighted Sparse Attention (Fixed-Cap & Exact-CSR)
// =============================================================================

namespace attn_pv_detail {

// Fast primal kernel (`d_qk <= 8 && d_v <= 64`):
// - `(b, h)`-grouped warp order (4x L1 cache reuse on `K`/`V`!)
// - 32-neighbor parallel prefetch of `(j, b, c)` + SMEM `s_j/s_a/s_c` caching (1x `Q.K+b+exp`)
// - `fast_exp_t<T>` (`__expf` MUFU.EX2 in FP32, exact `exp` in FP64)
// - 4-neighbor unrolled `Vec2` (`float2`/`double2`) register `o_r` for exact `d_v == 64`!
template <typename T, bool IsCsr, int kVChunks, bool ExactQk8, bool ExactV64Vec = false>
__global__ __launch_bounds__(128, std::is_same_v<T, float> ? 4 : 2) void fir_attn_primal_fast_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t H,
    std::size_t runtime_d_qk,
    std::size_t d_v,
    std::size_t ee_nbr_cap,
    std::size_t ee_upair_cap,
    std::size_t B_stride,
    std::size_t B_col0,
    std::size_t cap_deg,
    bool accum_out,
    const int* __restrict__ ee_nbr_cnt,
    const int* __restrict__ ee_nbr_idx,
    const int* __restrict__ ee_nbr_to_upair,
    const std::size_t* __restrict__ ee_row_ptr,
    const int* __restrict__ ee_col_idx,
    const std::size_t* __restrict__ ee_edge_to_upair,
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const T* __restrict__ B_u,
    const T* __restrict__ c_val_u,
    T* __restrict__ O_out,
    T* __restrict__ alpha_self_out,
    T* __restrict__ alpha_edge_out,
    T* __restrict__ edivz_edge_out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sg = lane >> 3;  // 0..3
  const int sr = lane & 7;   // 0..7
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne * H)
    return;

  // `(b, h)`-grouped warp mapping: adjacent warps in a CTA share `K[b,:,h,:]` & `V[b,:,h,:]` in L1!
  const int d_qk = ExactQk8 ? 8 : static_cast<int>(runtime_d_qk);
  const std::size_t bh = warp_id / ne;
  const std::size_t i = warp_id % ne;
  const std::size_t b = bh / H;
  const std::size_t h = bh % H;
  const std::size_t b_ne = b * ne;
  const std::size_t bi = b_ne + i;
  const std::size_t d_qk_all = H * static_cast<std::size_t>(d_qk);
  const std::size_t h_dqk = h * static_cast<std::size_t>(d_qk);
  const std::size_t d_a = H * d_v;
  const std::size_t h_dv = h * d_v;

  extern __shared__ unsigned char smem_raw[];
  const std::size_t per_warp_bytes = ((8 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
  unsigned char* w_raw = smem_raw + static_cast<std::size_t>(wid) * per_warp_bytes;
  T* s_qi = reinterpret_cast<T*>(w_raw);
  T* s_a = s_qi + 8;
  T* s_c = s_a + cap_deg;
  int* s_j = reinterpret_cast<int*>(s_c + cap_deg);

  const T* qi = Q + bi * d_qk_all + h_dqk;
  const T* ki = K + bi * d_qk_all + h_dqk;
  const T* vi = V + bi * d_a + h_dv;

  std::size_t p0 = 0;
  int deg = 0;
  const int* nbr_i = nullptr;
  const int* u_map = nullptr;
  const std::size_t u_base = b * ee_upair_cap;
  if constexpr (IsCsr) {
    p0 = ee_row_ptr[bi];
    deg = static_cast<int>(ee_row_ptr[bi + 1] - p0);
  } else {
    deg = ee_nbr_cnt[bi];
    nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
    u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  }

  // Pass 0: load `qi` into SMEM + self logit `ell_self = dot(q_i, k_i)`
  T ell_self_loc = T(0);
  if (lane < 8) {
    const T qv = (ExactQk8 || lane < d_qk) ? detail::ldg_t(qi + lane) : T(0);
    s_qi[lane] = qv;
    if (ExactQk8 || lane < d_qk) {
      ell_self_loc = qv * detail::ldg_t(ki + lane);
    }
  }
  ell_self_loc = detail::subwarp8_sum<T>(ell_self_loc);
  const T ell_self = __shfl_sync(fir_math::kFullMask, ell_self_loc, 0);
  __syncwarp();

  const T q_sr = (ExactQk8 || sr < d_qk) ? s_qi[sr] : T(0);

  // Pass 1: 32-neighbor parallel prefetch of `(j, b, c)` + 4-nbr subwarp `Q.K` -> `m_i`, cache `s_j/s_a/s_c`
  T max_loc = (lane == 0) ? ell_self : fir_math::neg_inf_t<T>();
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = 0;
    T b_t = T(0), c_t = T(0);
    if (s < deg) {
      std::size_t ug = 0;
      bool valid_u = false;
      if constexpr (IsCsr) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        j_t = ee_col_idx[p];
        ug = ee_edge_to_upair[p];
        valid_u = true;
      } else {
        j_t = nbr_i[s];
        const int u_loc = u_map[s];
        valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
        if (valid_u)
          ug = u_base + static_cast<std::size_t>(u_loc);
      }
      if (valid_u) {
        b_t = detail::ldg_t(B_u + ug * B_stride + B_col0 + h);
        c_t = detail::ldg_t(c_val_u + ug);
      }
      if (s < n_cached) {
        s_j[s] = j_t;
        s_c[s] = c_t;
      }
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t0 = 0; t0 < n_chunk; t0 += 4) {
      const int t_sg = t0 + sg;
      const bool valid_t = (t_sg < n_chunk);
      const int t_cl = valid_t ? t_sg : 0;
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t_cl);
      const T bc = __shfl_sync(fir_math::kFullMask, b_t, t_cl);
      const T cc = __shfl_sync(fir_math::kFullMask, c_t, t_cl);
      T dot = T(0);
      if (valid_t && (ExactQk8 || sr < d_qk)) {
        const T* kj = K + (b_ne + static_cast<std::size_t>(jc)) * d_qk_all + h_dqk;
        dot = q_sr * detail::ldg_t(kj + sr);
      }
      dot = detail::subwarp8_sum<T>(dot);
      if (sr == 0 && valid_t) {
        const T ell = dot + bc;
        if (cc > T(0) && ell > max_loc)
          max_loc = ell;
        const int s_cur = s0 + t_sg;
        if (s_cur < n_cached)
          s_a[s_cur] = ell;
      }
    }
  }
  const T m_i = fir_math::warp_max<T>(max_loc);
  __syncwarp();

  // Pass 1b: 1x `fast_exp_t` over cached neighbors (+ rare `s >= cap_deg` fallback)
  const T w_self = detail::fast_exp_t<T>(ell_self - m_i);
  T z_loc = (lane == 0) ? w_self : T(0);
  const bool save_edivz = (edivz_edge_out != nullptr);

  for (int s = lane; s < n_cached; s += 32) {
    const T c_s = s_c[s];
    const T e_s = (c_s > T(0)) ? detail::fast_exp_t<T>(s_a[s] - m_i) : T(0);
    const T w_s = c_s * e_s;
    s_a[s] = w_s;
    if (save_edivz)
      s_c[s] = e_s;
    z_loc += w_s;
  }
  if (deg > n_cached) {
    for (int s0 = n_cached; s0 < deg; s0 += 4) {
      const int s = s0 + sg;
      const bool valid_s = (s < deg);
      T dot = T(0);
      std::size_t ug = 0;
      bool valid_u = false;
      if (valid_s) {
        int j = 0;
        if constexpr (IsCsr) {
          const std::size_t p = p0 + static_cast<std::size_t>(s);
          j = ee_col_idx[p];
          ug = ee_edge_to_upair[p];
          valid_u = true;
        } else {
          j = nbr_i[s];
          const int u_loc = u_map[s];
          valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
          if (valid_u)
            ug = u_base + static_cast<std::size_t>(u_loc);
        }
        if (ExactQk8 || sr < d_qk) {
          const T* kj = K + (b_ne + static_cast<std::size_t>(j)) * d_qk_all + h_dqk;
          dot = q_sr * detail::ldg_t(kj + sr);
        }
      }
      dot = detail::subwarp8_sum<T>(dot);
      if (sr == 0 && valid_s) {
        const T bij = valid_u ? detail::ldg_t(B_u + ug * B_stride + B_col0 + h) : T(0);
        const T cij = valid_u ? detail::ldg_t(c_val_u + ug) : T(0);
        if (cij > T(0))
          z_loc += cij * detail::fast_exp_t<T>((dot + bij) - m_i);
      }
    }
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);
  const T a_self = w_self * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr) {
    alpha_self_out[bi * H + h] = a_self;
  }
  for (int s = lane; s < n_cached; s += 32) {
    const T a_s = s_a[s] * inv_Z;
    s_a[s] = a_s;
    if (alpha_edge_out != nullptr || save_edivz) {
      const std::size_t e_off = IsCsr ? ((p0 + static_cast<std::size_t>(s)) * H + h)
                                      : ((bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h);
      if (alpha_edge_out != nullptr)
        alpha_edge_out[e_off] = a_s;
      if (save_edivz)
        edivz_edge_out[e_off] = s_c[s] * inv_Z;
    }
  }
  __syncwarp();

  // Pass 2: 4-neighbor unrolled `Vec2` (when ExactV64Vec) register-resident `o_r`!
  T o_r[kVChunks];
  if constexpr (ExactV64Vec) {
    const auto vi2 = detail::ldg_v2<T>(vi, lane);
    o_r[0] = a_self * vi2.x;
    o_r[1] = a_self * vi2.y;
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      o_r[k] = (c < d_v) ? (a_self * detail::ldg_t(vi + c)) : T(0);
    }
  }

  const T* V_bh = V + b_ne * d_a + h_dv;
  int s = 0;
  for (; s + 3 < n_cached; s += 4) {
    const T* vj0 = V_bh + static_cast<std::size_t>(s_j[s + 0]) * d_a;
    const T* vj1 = V_bh + static_cast<std::size_t>(s_j[s + 1]) * d_a;
    const T* vj2 = V_bh + static_cast<std::size_t>(s_j[s + 2]) * d_a;
    const T* vj3 = V_bh + static_cast<std::size_t>(s_j[s + 3]) * d_a;
    const T a0 = s_a[s + 0], a1 = s_a[s + 1], a2 = s_a[s + 2], a3 = s_a[s + 3];
    if constexpr (ExactV64Vec) {
      const auto v0 = detail::ldg_v2<T>(vj0, lane);
      const auto v1 = detail::ldg_v2<T>(vj1, lane);
      const auto v2 = detail::ldg_v2<T>(vj2, lane);
      const auto v3 = detail::ldg_v2<T>(vj3, lane);
      o_r[0] = fir_math::fma_t(a3, v3.x,
                               fir_math::fma_t(a2, v2.x, fir_math::fma_t(a1, v1.x, fir_math::fma_t(a0, v0.x, o_r[0]))));
      o_r[1] = fir_math::fma_t(a3, v3.y,
                               fir_math::fma_t(a2, v2.y, fir_math::fma_t(a1, v1.y, fir_math::fma_t(a0, v0.y, o_r[1]))));
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v) {
          o_r[k] = fir_math::fma_t(
              a3, detail::ldg_t(vj3 + c),
              fir_math::fma_t(
                  a2, detail::ldg_t(vj2 + c),
                  fir_math::fma_t(a1, detail::ldg_t(vj1 + c), fir_math::fma_t(a0, detail::ldg_t(vj0 + c), o_r[k]))));
        }
      }
    }
  }
  for (; s < n_cached; ++s) {
    const T* vj0 = V_bh + static_cast<std::size_t>(s_j[s]) * d_a;
    const T a0 = s_a[s];
    if constexpr (ExactV64Vec) {
      const auto v0 = detail::ldg_v2<T>(vj0, lane);
      o_r[0] = fir_math::fma_t(a0, v0.x, o_r[0]);
      o_r[1] = fir_math::fma_t(a0, v0.y, o_r[1]);
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v)
          o_r[k] = fir_math::fma_t(a0, detail::ldg_t(vj0 + c), o_r[k]);
      }
    }
  }

  // Rare overflow tail (`deg > cap_deg`):
  for (int s_ov = n_cached; s_ov < deg; ++s_ov) {
    int j = 0;
    std::size_t ug = 0;
    std::size_t e_off = 0;
    bool valid_u = false;
    if constexpr (IsCsr) {
      const std::size_t p = p0 + static_cast<std::size_t>(s_ov);
      j = ee_col_idx[p];
      ug = ee_edge_to_upair[p];
      e_off = p * H + h;
      valid_u = true;
    } else {
      j = nbr_i[s_ov];
      const int u_loc = u_map[s_ov];
      e_off = (bi * ee_nbr_cap + static_cast<std::size_t>(s_ov)) * H + h;
      valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
      if (valid_u)
        ug = u_base + static_cast<std::size_t>(u_loc);
    }
    const T* kj = K + (b_ne + static_cast<std::size_t>(j)) * d_qk_all + h_dqk;
    T dot = (lane < 8 && (ExactQk8 || lane < d_qk)) ? (s_qi[lane] * detail::ldg_t(kj + lane)) : T(0);
    dot = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dot), 0);
    const T bij = valid_u ? detail::ldg_t(B_u + ug * B_stride + B_col0 + h) : T(0);
    const T cij = valid_u ? detail::ldg_t(c_val_u + ug) : T(0);
    const T edivz = detail::fast_exp_t<T>((dot + bij) - m_i) * inv_Z;
    const T a_ov = cij * edivz;
    if (lane == 0) {
      if (alpha_edge_out != nullptr)
        alpha_edge_out[e_off] = a_ov;
      if (save_edivz)
        edivz_edge_out[e_off] = edivz;
    }
    const T* vj = V_bh + static_cast<std::size_t>(j) * d_a;
    if constexpr (ExactV64Vec) {
      const auto v0 = detail::ldg_v2<T>(vj, lane);
      o_r[0] = fir_math::fma_t(a_ov, v0.x, o_r[0]);
      o_r[1] = fir_math::fma_t(a_ov, v0.y, o_r[1]);
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v)
          o_r[k] = fir_math::fma_t(a_ov, detail::ldg_t(vj + c), o_r[k]);
      }
    }
  }

  T* o_dst = O_out + bi * d_a + h_dv;
  if constexpr (ExactV64Vec) {
    if (accum_out) {
      const auto prev = detail::ldg_v2<T>(o_dst, lane);
      detail::stg_v2<T>(o_dst, lane, prev.x + o_r[0], prev.y + o_r[1]);
    } else {
      detail::stg_v2<T>(o_dst, lane, o_r[0], o_r[1]);
    }
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v) {
        o_dst[c] = accum_out ? (o_dst[c] + o_r[k]) : o_r[k];
      }
    }
  }
}

// General primal fallback (`d_qk > 8 || d_v > 64`): native `T`, cached SMEM weights, slabbed V (zero RMW!)
template <typename T, bool IsCsr>
__global__ void fir_attn_primal_general_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t H,
                                               std::size_t d_qk,
                                               std::size_t d_v,
                                               std::size_t ee_nbr_cap,
                                               std::size_t ee_upair_cap,
                                               std::size_t B_stride,
                                               std::size_t B_col0,
                                               std::size_t cap_deg,
                                               bool accum_out,
                                               const int* __restrict__ ee_nbr_cnt,
                                               const int* __restrict__ ee_nbr_idx,
                                               const int* __restrict__ ee_nbr_to_upair,
                                               const std::size_t* __restrict__ ee_row_ptr,
                                               const int* __restrict__ ee_col_idx,
                                               const std::size_t* __restrict__ ee_edge_to_upair,
                                               const T* __restrict__ Q,
                                               const T* __restrict__ K,
                                               const T* __restrict__ V,
                                               const T* __restrict__ B_u,
                                               const T* __restrict__ c_val_u,
                                               T* __restrict__ O_out,
                                               T* __restrict__ alpha_self_out,
                                               T* __restrict__ alpha_edge_out,
                                               T* __restrict__ edivz_edge_out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne * H)
    return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  extern __shared__ unsigned char smem_raw[];
  T* s_a = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * (2 * cap_deg);
  T* s_c = s_a + cap_deg;

  const T* qi = Q + bi * d_qk_all + h * d_qk;
  const T* ki = K + bi * d_qk_all + h * d_qk;
  const T* vi = V + bi * d_a + h * d_v;

  std::size_t p0 = 0;
  int deg = 0;
  const int* nbr_i = nullptr;
  const int* u_map = nullptr;
  const std::size_t u_base = b * ee_upair_cap;
  if constexpr (IsCsr) {
    p0 = ee_row_ptr[bi];
    deg = static_cast<int>(ee_row_ptr[bi + 1] - p0);
  } else {
    deg = ee_nbr_cnt[bi];
    nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
    u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  }

  T ell_self = T(0);
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    ell_self = fir_math::fma_t(detail::ldg_t(qi + r), detail::ldg_t(ki + r), ell_self);
  }
  ell_self = fir_math::warp_sum<T>(ell_self);

  T max_loc = (lane == 0) ? ell_self : fir_math::neg_inf_t<T>();
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);
  for (int s = 0; s < deg; ++s) {
    int j = 0;
    std::size_t ug = 0;
    bool valid_u = false;
    if constexpr (IsCsr) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j = ee_col_idx[p];
      ug = ee_edge_to_upair[p];
      valid_u = true;
    } else {
      j = nbr_i[s];
      const int u_loc = u_map[s];
      valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
      if (valid_u)
        ug = u_base + static_cast<std::size_t>(u_loc);
    }
    const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(detail::ldg_t(qi + r), detail::ldg_t(kj + r), dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    if (lane == 0) {
      const T bij = valid_u ? detail::ldg_t(B_u + ug * B_stride + B_col0 + h) : T(0);
      const T cij = valid_u ? detail::ldg_t(c_val_u + ug) : T(0);
      const T ell = dot + bij;
      if (cij > T(0) && ell > max_loc)
        max_loc = ell;
      if (s < n_cached) {
        s_a[s] = ell;
        s_c[s] = cij;
      }
    }
  }
  const T m_i = __shfl_sync(fir_math::kFullMask, max_loc, 0);
  __syncwarp();

  const T w_self = fir_math::exp_t(ell_self - m_i);
  T z_loc = (lane == 0) ? w_self : T(0);
  const bool save_edivz = (edivz_edge_out != nullptr);
  for (int s = lane; s < n_cached; s += 32) {
    const T c_s = s_c[s];
    const T e_s = (c_s > T(0)) ? fir_math::exp_t(s_a[s] - m_i) : T(0);
    const T w_s = c_s * e_s;
    s_a[s] = w_s;
    if (save_edivz)
      s_c[s] = e_s;
    z_loc += w_s;
  }
  for (int s = n_cached; s < deg; ++s) {
    int j = 0;
    std::size_t ug = 0;
    bool valid_u = false;
    if constexpr (IsCsr) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j = ee_col_idx[p];
      ug = ee_edge_to_upair[p];
      valid_u = true;
    } else {
      j = nbr_i[s];
      const int u_loc = u_map[s];
      valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
      if (valid_u)
        ug = u_base + static_cast<std::size_t>(u_loc);
    }
    const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(detail::ldg_t(qi + r), detail::ldg_t(kj + r), dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    if (lane == 0) {
      const T bij = valid_u ? detail::ldg_t(B_u + ug * B_stride + B_col0 + h) : T(0);
      const T cij = valid_u ? detail::ldg_t(c_val_u + ug) : T(0);
      if (cij > T(0))
        z_loc += cij * fir_math::exp_t((dot + bij) - m_i);
    }
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);
  const T a_self = w_self * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr) {
    alpha_self_out[bi * H + h] = a_self;
  }
  for (int s = lane; s < n_cached; s += 32) {
    const T a_s = s_a[s] * inv_Z;
    s_a[s] = a_s;
    const std::size_t e_off = IsCsr ? ((p0 + static_cast<std::size_t>(s)) * H + h)
                                    : ((bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h);
    if (alpha_edge_out != nullptr)
      alpha_edge_out[e_off] = a_s;
    if (save_edivz)
      edivz_edge_out[e_off] = s_c[s] * inv_Z;
  }
  __syncwarp();

  T* o_dst = O_out + bi * d_a + h * d_v;
  for (std::size_t c0 = 0; c0 < d_v; c0 += 64) {
    const std::size_t c_a = c0 + static_cast<std::size_t>(lane);
    const std::size_t c_b = c_a + 32;
    T o0 = (c_a < d_v) ? (a_self * detail::ldg_t(vi + c_a)) : T(0);
    T o1 = (c_b < d_v) ? (a_self * detail::ldg_t(vi + c_b)) : T(0);
    for (int s = 0; s < deg; ++s) {
      int j = 0;
      T a_s = T(0);
      if constexpr (IsCsr) {
        j = ee_col_idx[p0 + static_cast<std::size_t>(s)];
      } else {
        j = nbr_i[s];
      }
      if (s < n_cached) {
        a_s = s_a[s];
      } else {
        std::size_t ug = 0;
        bool valid_u = false;
        if constexpr (IsCsr) {
          ug = ee_edge_to_upair[p0 + static_cast<std::size_t>(s)];
          valid_u = true;
        } else {
          const int u_loc = u_map[s];
          valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
          if (valid_u)
            ug = u_base + static_cast<std::size_t>(u_loc);
        }
        const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
        T dot = T(0);
        for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
          dot = fir_math::fma_t(detail::ldg_t(qi + r), detail::ldg_t(kj + r), dot);
        }
        dot = fir_math::warp_sum<T>(dot);
        const T bij = valid_u ? detail::ldg_t(B_u + ug * B_stride + B_col0 + h) : T(0);
        const T cij = valid_u ? detail::ldg_t(c_val_u + ug) : T(0);
        const T edivz = fir_math::exp_t((dot + bij) - m_i) * inv_Z;
        a_s = cij * edivz;
        if (c0 == 0 && lane == 0) {
          const std::size_t e_off = IsCsr ? ((p0 + static_cast<std::size_t>(s)) * H + h)
                                          : ((bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h);
          if (alpha_edge_out != nullptr)
            alpha_edge_out[e_off] = a_s;
          if (save_edivz)
            edivz_edge_out[e_off] = edivz;
        }
      }
      const T* vj = V + (b * ne + static_cast<std::size_t>(j)) * d_a + h * d_v;
      if (c_a < d_v)
        o0 = fir_math::fma_t(a_s, detail::ldg_t(vj + c_a), o0);
      if (c_b < d_v)
        o1 = fir_math::fma_t(a_s, detail::ldg_t(vj + c_b), o1);
    }
    if (c_a < d_v)
      o_dst[c_a] = accum_out ? (o_dst[c_a] + o0) : o0;
    if (c_b < d_v)
      o_dst[c_b] = accum_out ? (o_dst[c_b] + o1) : o1;
  }
}

// Fast VJP-Q kernel (`d_qk <= 8 && d_v <= 64`):
// - `(b, h)`-grouped warp order (4x L1 cache reuse on `V`/`K`, ZERO `__syncthreads()`!)
// - 4-neighbor pipelined `Vec2` (`float2`/`double2`) coalesced `dot(dO_i, V_j)` for exact `d_v == 64`
// - Caches `s_da`, `s_a`, `s_j` in SMEM (eliminates 2nd pass over `V`/`nbr_i`/`alpha_edge` for `deg <= 256`!)
// - 8-lane subwarp 4-neighbor parallel `dQ` in registers + `edivz_edge == nullptr` recovery via `c_val_u`
template <typename T, bool IsCsr, int kVChunks, bool ExactQk8, bool ExactV64Vec = false>
__global__ __launch_bounds__(128, std::is_same_v<T, float> ? 4 : 2) void fir_attn_vjp_q_fast_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t H,
    std::size_t runtime_d_qk,
    std::size_t d_v,
    std::size_t ee_nbr_cap,
    std::size_t ee_upair_cap,
    std::size_t B_stride,
    std::size_t B_col0,
    std::size_t cap_deg,
    T inv_sqrt_qk,
    const int* __restrict__ ee_nbr_cnt,
    const int* __restrict__ ee_nbr_idx,
    const int* __restrict__ ee_nbr_to_upair,
    const std::size_t* __restrict__ ee_row_ptr,
    const int* __restrict__ ee_col_idx,
    const std::size_t* __restrict__ ee_edge_to_upair,
    const T* __restrict__ K,
    const T* __restrict__ V,
    const T* __restrict__ dO,
    const T* __restrict__ alpha_self,
    const T* __restrict__ alpha_edge,
    const T* __restrict__ edivz_edge,
    const T* __restrict__ c_val_u,
    T* __restrict__ dQ_out,
    T* __restrict__ dl_self_out,
    T* __restrict__ dl_edge_out,
    T* __restrict__ dB_u_acc,
    T* __restrict__ dc_u_acc) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sg = lane >> 3;
  const int sr = lane & 7;
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne * H)
    return;

  const int d_qk = ExactQk8 ? 8 : static_cast<int>(runtime_d_qk);
  const std::size_t bh = warp_id / ne;
  const std::size_t i = warp_id % ne;
  const std::size_t b = bh / H;
  const std::size_t h = bh % H;
  const std::size_t b_ne = b * ne;
  const std::size_t bi = b_ne + i;
  const std::size_t d_qk_all = H * static_cast<std::size_t>(d_qk);
  const std::size_t h_dqk = h * static_cast<std::size_t>(d_qk);
  const std::size_t d_a = H * d_v;
  const std::size_t h_dv = h * d_v;

  extern __shared__ unsigned char smem_raw[];
  const std::size_t per_warp_bytes = ((2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
  unsigned char* w_raw = smem_raw + static_cast<std::size_t>(wid) * per_warp_bytes;
  T* s_da = reinterpret_cast<T*>(w_raw);
  T* s_a = s_da + cap_deg;
  int* s_j = reinterpret_cast<int*>(s_a + cap_deg);

  const T* dOi = dO + bi * d_a + h_dv;
  const T* vi = V + bi * d_a + h_dv;
  const T* ki = K + bi * d_qk_all + h_dqk;

  std::size_t p0 = 0;
  int deg = 0;
  const int* nbr_i = nullptr;
  const int* u_map = nullptr;
  const std::size_t u_base = b * ee_upair_cap;
  if constexpr (IsCsr) {
    p0 = ee_row_ptr[bi];
    deg = static_cast<int>(ee_row_ptr[bi + 1] - p0);
  } else {
    deg = ee_nbr_cnt[bi];
    nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
    u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  }

  // Keep `dO_i` resident in registers across Pass 1!
  T dO_r[kVChunks];
  T da_self_loc = T(0);
  if constexpr (ExactV64Vec) {
    const auto do2 = detail::ldg_v2<T>(dOi, lane);
    const auto vi2 = detail::ldg_v2<T>(vi, lane);
    dO_r[0] = do2.x;
    dO_r[1] = do2.y;
    da_self_loc = fir_math::fma_t(do2.x, vi2.x, do2.y * vi2.y);
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v) {
        const T dov = detail::ldg_t(dOi + c);
        dO_r[k] = dov;
        da_self_loc = fir_math::fma_t(dov, detail::ldg_t(vi + c), da_self_loc);
      } else {
        dO_r[k] = T(0);
      }
    }
  }
  const T da_self = fir_math::warp_sum<T>(da_self_loc);
  const T a_self = detail::ldg_t(alpha_self + bi * H + h);

  // Pass 1: 4-neighbor pipelined coalesced `dot(dO_i, V_j)` -> `mu_i`, cache `s_da/s_a/s_j`
  T mu_acc = a_self * da_self;
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);
  const T* V_bh = V + b_ne * d_a + h_dv;

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = 0;
    T a_t = T(0);
    if (s < deg) {
      if constexpr (IsCsr) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        j_t = ee_col_idx[p];
        a_t = detail::ldg_t(alpha_edge + p * H + h);
      } else {
        j_t = nbr_i[s];
        a_t = detail::ldg_t(alpha_edge + (bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h);
      }
      if (s < n_cached) {
        s_j[s] = j_t;
        s_a[s] = a_t;
      }
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    int t = 0;
    for (; t + 3 < n_chunk; t += 4) {
      const int jc0 = __shfl_sync(fir_math::kFullMask, j_t, t + 0);
      const int jc1 = __shfl_sync(fir_math::kFullMask, j_t, t + 1);
      const int jc2 = __shfl_sync(fir_math::kFullMask, j_t, t + 2);
      const int jc3 = __shfl_sync(fir_math::kFullMask, j_t, t + 3);
      const T ac0 = __shfl_sync(fir_math::kFullMask, a_t, t + 0);
      const T ac1 = __shfl_sync(fir_math::kFullMask, a_t, t + 1);
      const T ac2 = __shfl_sync(fir_math::kFullMask, a_t, t + 2);
      const T ac3 = __shfl_sync(fir_math::kFullMask, a_t, t + 3);
      const T* vj0 = V_bh + static_cast<std::size_t>(jc0) * d_a;
      const T* vj1 = V_bh + static_cast<std::size_t>(jc1) * d_a;
      const T* vj2 = V_bh + static_cast<std::size_t>(jc2) * d_a;
      const T* vj3 = V_bh + static_cast<std::size_t>(jc3) * d_a;
      T da0 = T(0), da1 = T(0), da2 = T(0), da3 = T(0);
      if constexpr (ExactV64Vec) {
        const auto v0 = detail::ldg_v2<T>(vj0, lane);
        const auto v1 = detail::ldg_v2<T>(vj1, lane);
        const auto v2 = detail::ldg_v2<T>(vj2, lane);
        const auto v3 = detail::ldg_v2<T>(vj3, lane);
        da0 = fir_math::fma_t(dO_r[0], v0.x, dO_r[1] * v0.y);
        da1 = fir_math::fma_t(dO_r[0], v1.x, dO_r[1] * v1.y);
        da2 = fir_math::fma_t(dO_r[0], v2.x, dO_r[1] * v2.y);
        da3 = fir_math::fma_t(dO_r[0], v3.x, dO_r[1] * v3.y);
      } else {
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const std::size_t c = static_cast<std::size_t>(lane + k * 32);
          if (c < d_v) {
            da0 = fir_math::fma_t(dO_r[k], detail::ldg_t(vj0 + c), da0);
            da1 = fir_math::fma_t(dO_r[k], detail::ldg_t(vj1 + c), da1);
            da2 = fir_math::fma_t(dO_r[k], detail::ldg_t(vj2 + c), da2);
            da3 = fir_math::fma_t(dO_r[k], detail::ldg_t(vj3 + c), da3);
          }
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        da0 += __shfl_xor_sync(fir_math::kFullMask, da0, off);
        da1 += __shfl_xor_sync(fir_math::kFullMask, da1, off);
        da2 += __shfl_xor_sync(fir_math::kFullMask, da2, off);
        da3 += __shfl_xor_sync(fir_math::kFullMask, da3, off);
      }
      if (lane == 0) {
        mu_acc = fir_math::fma_t(
            ac3, da3, fir_math::fma_t(ac2, da2, fir_math::fma_t(ac1, da1, fir_math::fma_t(ac0, da0, mu_acc))));
        if (s0 + t + 3 < n_cached) {
          s_da[s0 + t + 0] = da0;
          s_da[s0 + t + 1] = da1;
          s_da[s0 + t + 2] = da2;
          s_da[s0 + t + 3] = da3;
        } else {
          if (s0 + t + 0 < n_cached)
            s_da[s0 + t + 0] = da0;
          if (s0 + t + 1 < n_cached)
            s_da[s0 + t + 1] = da1;
          if (s0 + t + 2 < n_cached)
            s_da[s0 + t + 2] = da2;
        }
      }
    }
    for (; t < n_chunk; ++t) {
      const int jc0 = __shfl_sync(fir_math::kFullMask, j_t, t);
      const T ac0 = __shfl_sync(fir_math::kFullMask, a_t, t);
      const T* vj0 = V_bh + static_cast<std::size_t>(jc0) * d_a;
      T da0 = T(0);
      if constexpr (ExactV64Vec) {
        const auto v0 = detail::ldg_v2<T>(vj0, lane);
        da0 = fir_math::fma_t(dO_r[0], v0.x, dO_r[1] * v0.y);
      } else {
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const std::size_t c = static_cast<std::size_t>(lane + k * 32);
          if (c < d_v)
            da0 = fir_math::fma_t(dO_r[k], detail::ldg_t(vj0 + c), da0);
        }
      }
      da0 = fir_math::warp_sum<T>(da0);
      if (lane == 0) {
        mu_acc = fir_math::fma_t(ac0, da0, mu_acc);
        if (s0 + t < n_cached)
          s_da[s0 + t] = da0;
      }
    }
  }
  const T mu_i = __shfl_sync(fir_math::kFullMask, mu_acc, 0);
  const T dl_self = a_self * (da_self - mu_i);
  if (lane == 0) {
    dl_self_out[bi * H + h] = dl_self;
  }
  __syncwarp();

  // Pass 2: `dl_edge`, `dB_u_acc`, `dc_u_acc`, and register-resident `dQ` (ZERO `__syncthreads()`!)
  T dq_sub = (sg == 0 && (ExactQk8 || sr < d_qk)) ? (dl_self * detail::ldg_t(ki + sr)) : T(0);
  const bool need_dc = (dc_u_acc != nullptr) && (edivz_edge != nullptr || c_val_u != nullptr);
  const T* K_bh = K + b_ne * d_qk_all + h_dqk;

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    int j_t = 0;
    T da_t = T(0);
    T a_t = T(0);
    std::size_t e_off = 0;
    std::size_t ug = 0;
    bool valid_u = false;

    if (s < deg) {
      if (s < n_cached) {
        j_t = s_j[s];
        da_t = s_da[s];
        a_t = s_a[s];
      }
      if constexpr (IsCsr) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        if (s >= n_cached)
          j_t = ee_col_idx[p];
        e_off = p * H + h;
        if (dB_u_acc != nullptr || need_dc) {
          ug = ee_edge_to_upair[p];
          valid_u = true;
        }
      } else {
        if (s >= n_cached)
          j_t = nbr_i[s];
        e_off = (bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h;
        if (dB_u_acc != nullptr || need_dc) {
          const int u_loc = u_map[s];
          valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
          if (valid_u)
            ug = u_base + static_cast<std::size_t>(u_loc);
        }
      }
      if (s >= n_cached) {
        a_t = detail::ldg_t(alpha_edge + e_off);
      }
    }

    if (s0 >= n_cached) {
      for (int t = 0; t < n_chunk; ++t) {
        const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
        const T* vj = V_bh + static_cast<std::size_t>(jc) * d_a;
        T da_loc = T(0);
        if constexpr (ExactV64Vec) {
          const auto v0 = detail::ldg_v2<T>(vj, lane);
          da_loc = fir_math::fma_t(dO_r[0], v0.x, dO_r[1] * v0.y);
        } else {
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            const std::size_t c = static_cast<std::size_t>(lane + k * 32);
            if (c < d_v)
              da_loc = fir_math::fma_t(dO_r[k], detail::ldg_t(vj + c), da_loc);
          }
        }
        const T da_val = fir_math::warp_sum<T>(da_loc);
        if (lane == t)
          da_t = da_val;
      }
    }

    T dl_t = T(0);
    if (s < deg) {
      const T diff = da_t - mu_i;
      dl_t = a_t * diff;
      dl_edge_out[e_off] = dl_t;
      if (valid_u) {
        if (dB_u_acc != nullptr) {
          fir_math::atomic_add_t<T>(&dB_u_acc[ug * B_stride + B_col0 + h], dl_t);
        }
        if (need_dc) {
          T edivz = T(0);
          if (edivz_edge != nullptr) {
            edivz = detail::ldg_t(edivz_edge + e_off);
          } else {
            const T cv = detail::ldg_t(c_val_u + ug);
            edivz = (cv > T(0)) ? (a_t / cv) : T(0);
          }
          fir_math::atomic_add_t<T>(&dc_u_acc[ug], edivz * diff);
        }
      }
    }

    // 4-neighbor parallel coalesced `dQ += dl * K_j` via 8-lane subwarps
    for (int t0 = 0; t0 < n_chunk; t0 += 4) {
      const int t_sg = t0 + sg;
      const int t_clamped = (t_sg < n_chunk) ? t_sg : 0;
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t_clamped);
      const T dlc = __shfl_sync(fir_math::kFullMask, dl_t, t_clamped);
      if (t_sg < n_chunk && (ExactQk8 || sr < d_qk)) {
        const T* kj = K_bh + static_cast<std::size_t>(jc) * d_qk_all;
        dq_sub = fir_math::fma_t(dlc, detail::ldg_t(kj + sr), dq_sub);
      }
    }
  }

  dq_sub += __shfl_xor_sync(fir_math::kFullMask, dq_sub, 8);
  dq_sub += __shfl_xor_sync(fir_math::kFullMask, dq_sub, 16);
  if (lane < d_qk) {
    dQ_out[bi * d_qk_all + h_dqk + static_cast<std::size_t>(lane)] = dq_sub * inv_sqrt_qk;
  }
}

// General VJP-Q fallback (`d_qk > 8 || d_v > 64`): native `T`, coalesced warp dot-product over `d_v`,
// SMEM cached `da`/`a`, `edivz_edge == nullptr` recovery via `c_val_u`, 4-head `dc_u` reduction!
template <typename T, bool IsCsr>
__global__ void fir_attn_vjp_q_general_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t H,
                                              std::size_t d_qk,
                                              std::size_t d_v,
                                              std::size_t ee_nbr_cap,
                                              std::size_t ee_upair_cap,
                                              std::size_t B_stride,
                                              std::size_t B_col0,
                                              std::size_t cap_deg,
                                              T inv_sqrt_qk,
                                              const int* __restrict__ ee_nbr_cnt,
                                              const int* __restrict__ ee_nbr_idx,
                                              const int* __restrict__ ee_nbr_to_upair,
                                              const std::size_t* __restrict__ ee_row_ptr,
                                              const int* __restrict__ ee_col_idx,
                                              const std::size_t* __restrict__ ee_edge_to_upair,
                                              const T* __restrict__ K,
                                              const T* __restrict__ V,
                                              const T* __restrict__ dO,
                                              const T* __restrict__ alpha_self,
                                              const T* __restrict__ alpha_edge,
                                              const T* __restrict__ edivz_edge,
                                              const T* __restrict__ c_val_u,
                                              T* __restrict__ dQ_out,
                                              T* __restrict__ dl_self_out,
                                              T* __restrict__ dl_edge_out,
                                              T* __restrict__ dB_u_acc,
                                              T* __restrict__ dc_u_acc) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne * H)
    return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  extern __shared__ unsigned char smem_raw[];
  T* s_dc_cta = reinterpret_cast<T*>(smem_raw);
  T* ws = s_dc_cta + 128 + static_cast<std::size_t>(wid) * (2 * cap_deg);
  T* s_da = ws;
  T* s_a = ws + cap_deg;

  const T* dOi = dO + bi * d_a + h * d_v;
  const T* vi = V + bi * d_a + h * d_v;
  const T* ki = K + bi * d_qk_all + h * d_qk;

  std::size_t p0 = 0;
  int deg = 0;
  const int* nbr_i = nullptr;
  const int* u_map = nullptr;
  const std::size_t u_base = b * ee_upair_cap;
  if constexpr (IsCsr) {
    p0 = ee_row_ptr[bi];
    deg = static_cast<int>(ee_row_ptr[bi + 1] - p0);
  } else {
    deg = ee_nbr_cnt[bi];
    nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
    u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  }

  T da_self = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    da_self = fir_math::fma_t(detail::ldg_t(dOi + c), detail::ldg_t(vi + c), da_self);
  }
  da_self = fir_math::warp_sum<T>(da_self);
  const T a_self = detail::ldg_t(alpha_self + bi * H + h);

  T mu_acc = a_self * da_self;
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);
  for (int s = 0; s < deg; ++s) {
    int j = 0;
    T a_s = T(0);
    if constexpr (IsCsr) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j = ee_col_idx[p];
      a_s = detail::ldg_t(alpha_edge + p * H + h);
    } else {
      j = nbr_i[s];
      a_s = detail::ldg_t(alpha_edge + (bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h);
    }
    const T* vj = V + (b * ne + static_cast<std::size_t>(j)) * d_a + h * d_v;
    T da = T(0);
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      da = fir_math::fma_t(detail::ldg_t(dOi + c), detail::ldg_t(vj + c), da);
    }
    da = fir_math::warp_sum<T>(da);
    if (lane == 0) {
      mu_acc = fir_math::fma_t(a_s, da, mu_acc);
      if (s < n_cached) {
        s_da[s] = da;
        s_a[s] = a_s;
      }
    }
  }
  const T mu_i = __shfl_sync(fir_math::kFullMask, mu_acc, 0);
  const T dl_self = a_self * (da_self - mu_i);
  if (lane == 0)
    dl_self_out[bi * H + h] = dl_self;
  __syncwarp();

  T* dq_dst = dQ_out + bi * d_qk_all + h * d_qk;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dq_dst[r] = dl_self * detail::ldg_t(ki + r);
  }

  const bool need_dc = (dc_u_acc != nullptr) && (edivz_edge != nullptr || c_val_u != nullptr);
  const bool same_bi_4h = (H == 4) && need_dc;

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    int j_t = 0;
    T da_t = T(0);
    T a_t = T(0);
    std::size_t e_off = 0;
    std::size_t ug = 0;
    bool valid_u = false;

    if (s < deg) {
      if constexpr (IsCsr) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        j_t = ee_col_idx[p];
        e_off = p * H + h;
        if (dB_u_acc != nullptr || need_dc) {
          ug = ee_edge_to_upair[p];
          valid_u = true;
        }
      } else {
        j_t = nbr_i[s];
        e_off = (bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h;
        if (dB_u_acc != nullptr || need_dc) {
          const int u_loc = u_map[s];
          valid_u = (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap));
          if (valid_u)
            ug = u_base + static_cast<std::size_t>(u_loc);
        }
      }
      if (s < n_cached) {
        da_t = s_da[s];
        a_t = s_a[s];
      } else {
        a_t = detail::ldg_t(alpha_edge + e_off);
      }
    }
    if (s0 >= n_cached) {
      for (int t = 0; t < n_chunk; ++t) {
        const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
        const T* vj = V + (b * ne + static_cast<std::size_t>(jc)) * d_a + h * d_v;
        T da_loc = T(0);
        for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
          da_loc = fir_math::fma_t(detail::ldg_t(dOi + c), detail::ldg_t(vj + c), da_loc);
        }
        const T da_val = fir_math::warp_sum<T>(da_loc);
        if (lane == t)
          da_t = da_val;
      }
    }

    T dl_t = T(0);
    T dc_val = T(0);
    if (s < deg) {
      const T diff = da_t - mu_i;
      dl_t = a_t * diff;
      dl_edge_out[e_off] = dl_t;
      if (valid_u) {
        if (dB_u_acc != nullptr) {
          fir_math::atomic_add_t<T>(&dB_u_acc[ug * B_stride + B_col0 + h], dl_t);
        }
        if (need_dc) {
          T edivz = T(0);
          if (edivz_edge != nullptr) {
            edivz = detail::ldg_t(edivz_edge + e_off);
          } else {
            const T cv = detail::ldg_t(c_val_u + ug);
            edivz = (cv > T(0)) ? (a_t / cv) : T(0);
          }
          dc_val = edivz * diff;
        }
      }
    }
    if (same_bi_4h) {
      s_dc_cta[wid * 32 + lane] = (s < deg && valid_u) ? dc_val : T(0);
      __syncthreads();
      if (wid == 0 && s < deg && valid_u) {
        const T sum4 =
            s_dc_cta[0 * 32 + lane] + s_dc_cta[1 * 32 + lane] + s_dc_cta[2 * 32 + lane] + s_dc_cta[3 * 32 + lane];
        fir_math::atomic_add_t<T>(&dc_u_acc[ug], sum4);
      }
      __syncthreads();
    } else if (need_dc && s < deg && valid_u) {
      fir_math::atomic_add_t<T>(&dc_u_acc[ug], dc_val);
    }

    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const T dlc = __shfl_sync(fir_math::kFullMask, dl_t, t);
      const T* kj = K + (b * ne + static_cast<std::size_t>(jc)) * d_qk_all + h * d_qk;
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        dq_dst[r] = fir_math::fma_t(dlc, detail::ldg_t(kj + r), dq_dst[r]);
      }
    }
  }
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dq_dst[r] *= inv_sqrt_qk;
  }
}

// Fast VJP-KV kernel (`d_qk <= 8 && d_v <= 64`, ZERO atomics, ZERO global RMW!):
// - `(b, h)`-grouped warp order (4x L1 cache reuse on `Q` & `dO`!)
// - 4-neighbor unrolled `Vec2` (`float2`/`double2`) register `dv_r` + 4-nbr 8-lane subwarp `dk_sub`!
template <typename T, bool IsCsr, int kVChunks, bool ExactQk8, bool ExactV64Vec = false>
__global__ __launch_bounds__(128, std::is_same_v<T, float> ? 4 : 2) void fir_attn_vjp_kv_fast_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t H,
    std::size_t runtime_d_qk,
    std::size_t d_v,
    std::size_t ee_nbr_cap,
    const int* __restrict__ ee_nbr_cnt,
    const int* __restrict__ ee_nbr_idx,
    const int* __restrict__ ee_nbr_rev_slot,
    const std::size_t* __restrict__ ee_row_ptr,
    const int* __restrict__ ee_col_idx,
    const std::size_t* __restrict__ ee_rev_edge,
    const T* __restrict__ Q,
    const T* __restrict__ dO,
    const T* __restrict__ alpha_self,
    const T* __restrict__ alpha_edge,
    const T* __restrict__ dl_self,
    const T* __restrict__ dl_edge,
    T* __restrict__ dK_out,
    T* __restrict__ dV_out) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sg = lane >> 3;
  const int sr = lane & 7;
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne * H)
    return;

  const int d_qk = ExactQk8 ? 8 : static_cast<int>(runtime_d_qk);
  const std::size_t bh = warp_id / ne;
  const std::size_t j = warp_id % ne;
  const std::size_t b = bh / H;
  const std::size_t h = bh % H;
  const std::size_t b_ne = b * ne;
  const std::size_t bj = b_ne + j;
  const std::size_t d_qk_all = H * static_cast<std::size_t>(d_qk);
  const std::size_t h_dqk = h * static_cast<std::size_t>(d_qk);
  const std::size_t d_a = H * d_v;
  const std::size_t h_dv = h * d_v;

  const T dls = detail::ldg_t(dl_self + bj * H + h);
  const T als = detail::ldg_t(alpha_self + bj * H + h);
  const T* Q_bh = Q + b_ne * d_qk_all + h_dqk;
  const T* dO_bh = dO + b_ne * d_a + h_dv;
  const T* qj = Q_bh + j * d_qk_all;
  const T* dOj = dO_bh + j * d_a;

  T dk_sub = (sg == 0 && (ExactQk8 || sr < d_qk)) ? (dls * detail::ldg_t(qj + sr)) : T(0);
  T dv_r[kVChunks];
  if constexpr (ExactV64Vec) {
    const auto doj2 = detail::ldg_v2<T>(dOj, lane);
    dv_r[0] = als * doj2.x;
    dv_r[1] = als * doj2.y;
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      dv_r[k] = (c < d_v) ? (als * detail::ldg_t(dOj + c)) : T(0);
    }
  }

  std::size_t p0 = 0;
  int deg = 0;
  const int* nbr_j = nullptr;
  const int* rev_j = nullptr;
  if constexpr (IsCsr) {
    p0 = ee_row_ptr[bj];
    deg = static_cast<int>(ee_row_ptr[bj + 1] - p0);
  } else {
    deg = ee_nbr_cnt[bj];
    nbr_j = (ee_nbr_cap > 0) ? (ee_nbr_idx + bj * ee_nbr_cap) : nullptr;
    rev_j = (ee_nbr_cap > 0) ? (ee_nbr_rev_slot + bj * ee_nbr_cap) : nullptr;
  }

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int i_t = -1;
    T dl_t = T(0);
    T al_t = T(0);
    if (s < deg) {
      if constexpr (IsCsr) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        i_t = ee_col_idx[p];
        const std::size_t p_rev = ee_rev_edge[p];
        dl_t = detail::ldg_t(dl_edge + p_rev * H + h);
        al_t = detail::ldg_t(alpha_edge + p_rev * H + h);
      } else {
        const int i = nbr_j[s];
        const int s_rev = rev_j[s];
        if (s_rev >= 0 && s_rev < static_cast<int>(ee_nbr_cap)) {
          i_t = i;
          const std::size_t e_rev =
              ((b_ne + static_cast<std::size_t>(i)) * ee_nbr_cap + static_cast<std::size_t>(s_rev)) * H + h;
          dl_t = detail::ldg_t(dl_edge + e_rev);
          al_t = detail::ldg_t(alpha_edge + e_rev);
        }
      }
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    // 4-neighbor parallel coalesced `dK` update
    for (int t0 = 0; t0 < n_chunk; t0 += 4) {
      const int t_sg = t0 + sg;
      const int t_clamped = (t_sg < n_chunk) ? t_sg : 0;
      const int ic = __shfl_sync(fir_math::kFullMask, i_t, t_clamped);
      const T dlc = __shfl_sync(fir_math::kFullMask, dl_t, t_clamped);
      if (t_sg < n_chunk && ic >= 0 && (ExactQk8 || sr < d_qk)) {
        const T* qi = Q_bh + static_cast<std::size_t>(ic) * d_qk_all;
        dk_sub = fir_math::fma_t(dlc, detail::ldg_t(qi + sr), dk_sub);
      }
    }
    // 4-neighbor pipelined `Vec2` coalesced `dV` update (in registers!)
    int t = 0;
    for (; t + 3 < n_chunk; t += 4) {
      const int ic0 = __shfl_sync(fir_math::kFullMask, i_t, t + 0);
      const int ic1 = __shfl_sync(fir_math::kFullMask, i_t, t + 1);
      const int ic2 = __shfl_sync(fir_math::kFullMask, i_t, t + 2);
      const int ic3 = __shfl_sync(fir_math::kFullMask, i_t, t + 3);
      const T alc0 = __shfl_sync(fir_math::kFullMask, al_t, t + 0);
      const T alc1 = __shfl_sync(fir_math::kFullMask, al_t, t + 1);
      const T alc2 = __shfl_sync(fir_math::kFullMask, al_t, t + 2);
      const T alc3 = __shfl_sync(fir_math::kFullMask, al_t, t + 3);
      if constexpr (ExactV64Vec) {
        if ((ic0 | ic1 | ic2 | ic3) >= 0) {
          const auto d0 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic0) * d_a, lane);
          const auto d1 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic1) * d_a, lane);
          const auto d2 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic2) * d_a, lane);
          const auto d3 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic3) * d_a, lane);
          dv_r[0] = fir_math::fma_t(
              alc3, d3.x,
              fir_math::fma_t(alc2, d2.x, fir_math::fma_t(alc1, d1.x, fir_math::fma_t(alc0, d0.x, dv_r[0]))));
          dv_r[1] = fir_math::fma_t(
              alc3, d3.y,
              fir_math::fma_t(alc2, d2.y, fir_math::fma_t(alc1, d1.y, fir_math::fma_t(alc0, d0.y, dv_r[1]))));
        } else {
          if (ic0 >= 0) {
            const auto d0 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic0) * d_a, lane);
            dv_r[0] = fir_math::fma_t(alc0, d0.x, dv_r[0]);
            dv_r[1] = fir_math::fma_t(alc0, d0.y, dv_r[1]);
          }
          if (ic1 >= 0) {
            const auto d1 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic1) * d_a, lane);
            dv_r[0] = fir_math::fma_t(alc1, d1.x, dv_r[0]);
            dv_r[1] = fir_math::fma_t(alc1, d1.y, dv_r[1]);
          }
          if (ic2 >= 0) {
            const auto d2 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic2) * d_a, lane);
            dv_r[0] = fir_math::fma_t(alc2, d2.x, dv_r[0]);
            dv_r[1] = fir_math::fma_t(alc2, d2.y, dv_r[1]);
          }
          if (ic3 >= 0) {
            const auto d3 = detail::ldg_v2<T>(dO_bh + static_cast<std::size_t>(ic3) * d_a, lane);
            dv_r[0] = fir_math::fma_t(alc3, d3.x, dv_r[0]);
            dv_r[1] = fir_math::fma_t(alc3, d3.y, dv_r[1]);
          }
        }
      } else {
        const T* dOi0 = (ic0 >= 0) ? (dO_bh + static_cast<std::size_t>(ic0) * d_a) : nullptr;
        const T* dOi1 = (ic1 >= 0) ? (dO_bh + static_cast<std::size_t>(ic1) * d_a) : nullptr;
        const T* dOi2 = (ic2 >= 0) ? (dO_bh + static_cast<std::size_t>(ic2) * d_a) : nullptr;
        const T* dOi3 = (ic3 >= 0) ? (dO_bh + static_cast<std::size_t>(ic3) * d_a) : nullptr;
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const std::size_t c = static_cast<std::size_t>(lane + k * 32);
          if (c < d_v) {
            if (dOi0 != nullptr)
              dv_r[k] = fir_math::fma_t(alc0, detail::ldg_t(dOi0 + c), dv_r[k]);
            if (dOi1 != nullptr)
              dv_r[k] = fir_math::fma_t(alc1, detail::ldg_t(dOi1 + c), dv_r[k]);
            if (dOi2 != nullptr)
              dv_r[k] = fir_math::fma_t(alc2, detail::ldg_t(dOi2 + c), dv_r[k]);
            if (dOi3 != nullptr)
              dv_r[k] = fir_math::fma_t(alc3, detail::ldg_t(dOi3 + c), dv_r[k]);
          }
        }
      }
    }
    for (; t < n_chunk; ++t) {
      const int ic0 = __shfl_sync(fir_math::kFullMask, i_t, t);
      const T alc0 = __shfl_sync(fir_math::kFullMask, al_t, t);
      if (ic0 >= 0) {
        const T* dOi0 = dO_bh + static_cast<std::size_t>(ic0) * d_a;
        if constexpr (ExactV64Vec) {
          const auto d0 = detail::ldg_v2<T>(dOi0, lane);
          dv_r[0] = fir_math::fma_t(alc0, d0.x, dv_r[0]);
          dv_r[1] = fir_math::fma_t(alc0, d0.y, dv_r[1]);
        } else {
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            const std::size_t c = static_cast<std::size_t>(lane + k * 32);
            if (c < d_v)
              dv_r[k] = fir_math::fma_t(alc0, detail::ldg_t(dOi0 + c), dv_r[k]);
          }
        }
      }
    }
  }

  dk_sub += __shfl_xor_sync(fir_math::kFullMask, dk_sub, 8);
  dk_sub += __shfl_xor_sync(fir_math::kFullMask, dk_sub, 16);
  if (lane < d_qk) {
    dK_out[bj * d_qk_all + h_dqk + static_cast<std::size_t>(lane)] = dk_sub;
  }
  T* dv_dst = dV_out + bj * d_a + h_dv;
  if constexpr (ExactV64Vec) {
    detail::stg_v2<T>(dv_dst, lane, dv_r[0], dv_r[1]);
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v)
        dv_dst[c] = dv_r[k];
    }
  }
}

// General VJP-KV fallback (`d_qk > 8 || d_v > 64`): native `T`, slabbed in registers (ZERO global RMW!)
template <typename T, bool IsCsr>
__global__ void fir_attn_vjp_kv_general_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t H,
                                               std::size_t d_qk,
                                               std::size_t d_v,
                                               std::size_t ee_nbr_cap,
                                               const int* __restrict__ ee_nbr_cnt,
                                               const int* __restrict__ ee_nbr_idx,
                                               const int* __restrict__ ee_nbr_rev_slot,
                                               const std::size_t* __restrict__ ee_row_ptr,
                                               const int* __restrict__ ee_col_idx,
                                               const std::size_t* __restrict__ ee_rev_edge,
                                               const T* __restrict__ Q,
                                               const T* __restrict__ dO,
                                               const T* __restrict__ alpha_self,
                                               const T* __restrict__ alpha_edge,
                                               const T* __restrict__ dl_self,
                                               const T* __restrict__ dl_edge,
                                               T* __restrict__ dK_out,
                                               T* __restrict__ dV_out) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  if (warp_id >= B_c * ne * H)
    return;

  const std::size_t h = warp_id % H;
  const std::size_t bj = warp_id / H;
  const std::size_t b = bj / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const T dls = detail::ldg_t(dl_self + bj * H + h);
  const T als = detail::ldg_t(alpha_self + bj * H + h);
  const T* qj = Q + bj * d_qk_all + h * d_qk;
  const T* dOj = dO + bj * d_a + h * d_v;
  T* dk_dst = dK_out + bj * d_qk_all + h * d_qk;
  T* dv_dst = dV_out + bj * d_a + h * d_v;

  std::size_t p0 = 0;
  int deg = 0;
  const int* nbr_j = nullptr;
  const int* rev_j = nullptr;
  if constexpr (IsCsr) {
    p0 = ee_row_ptr[bj];
    deg = static_cast<int>(ee_row_ptr[bj + 1] - p0);
  } else {
    deg = ee_nbr_cnt[bj];
    nbr_j = (ee_nbr_cap > 0) ? (ee_nbr_idx + bj * ee_nbr_cap) : nullptr;
    rev_j = (ee_nbr_cap > 0) ? (ee_nbr_rev_slot + bj * ee_nbr_cap) : nullptr;
  }

  for (std::size_t r0 = 0; r0 < d_qk; r0 += 32) {
    const std::size_t r = r0 + static_cast<std::size_t>(lane);
    T acc = (r < d_qk) ? (dls * detail::ldg_t(qj + r)) : T(0);
    for (int s0 = 0; s0 < deg; s0 += 32) {
      const int s = s0 + lane;
      int i_t = -1;
      T dl_t = T(0);
      if (s < deg) {
        if constexpr (IsCsr) {
          const std::size_t p = p0 + static_cast<std::size_t>(s);
          i_t = ee_col_idx[p];
          dl_t = detail::ldg_t(dl_edge + ee_rev_edge[p] * H + h);
        } else {
          const int i = nbr_j[s];
          const int s_rev = rev_j[s];
          if (s_rev >= 0 && s_rev < static_cast<int>(ee_nbr_cap)) {
            i_t = i;
            dl_t = detail::ldg_t(
                dl_edge + ((b * ne + static_cast<std::size_t>(i)) * ee_nbr_cap + static_cast<std::size_t>(s_rev)) * H +
                h);
          }
        }
      }
      const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
      for (int t = 0; t < n_chunk; ++t) {
        const int ic = __shfl_sync(fir_math::kFullMask, i_t, t);
        const T dlc = __shfl_sync(fir_math::kFullMask, dl_t, t);
        if (ic >= 0 && r < d_qk) {
          const T* qi = Q + (b * ne + static_cast<std::size_t>(ic)) * d_qk_all + h * d_qk;
          acc = fir_math::fma_t(dlc, detail::ldg_t(qi + r), acc);
        }
      }
    }
    if (r < d_qk)
      dk_dst[r] = acc;
  }

  for (std::size_t c0 = 0; c0 < d_v; c0 += 64) {
    const std::size_t ca = c0 + static_cast<std::size_t>(lane);
    const std::size_t cb = ca + 32;
    T a0 = (ca < d_v) ? (als * detail::ldg_t(dOj + ca)) : T(0);
    T a1 = (cb < d_v) ? (als * detail::ldg_t(dOj + cb)) : T(0);
    for (int s0 = 0; s0 < deg; s0 += 32) {
      const int s = s0 + lane;
      int i_t = -1;
      T al_t = T(0);
      if (s < deg) {
        if constexpr (IsCsr) {
          const std::size_t p = p0 + static_cast<std::size_t>(s);
          i_t = ee_col_idx[p];
          al_t = detail::ldg_t(alpha_edge + ee_rev_edge[p] * H + h);
        } else {
          const int i = nbr_j[s];
          const int s_rev = rev_j[s];
          if (s_rev >= 0 && s_rev < static_cast<int>(ee_nbr_cap)) {
            i_t = i;
            al_t = detail::ldg_t(
                alpha_edge +
                ((b * ne + static_cast<std::size_t>(i)) * ee_nbr_cap + static_cast<std::size_t>(s_rev)) * H + h);
          }
        }
      }
      const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
      for (int t = 0; t < n_chunk; ++t) {
        const int ic = __shfl_sync(fir_math::kFullMask, i_t, t);
        const T alc = __shfl_sync(fir_math::kFullMask, al_t, t);
        if (ic >= 0) {
          const T* dOi = dO + (b * ne + static_cast<std::size_t>(ic)) * d_a + h * d_v;
          if (ca < d_v)
            a0 = fir_math::fma_t(alc, detail::ldg_t(dOi + ca), a0);
          if (cb < d_v)
            a1 = fir_math::fma_t(alc, detail::ldg_t(dOi + cb), a1);
        }
      }
    }
    if (ca < d_v)
      dv_dst[ca] = a0;
    if (cb < d_v)
      dv_dst[cb] = a1;
  }
}

template <typename T, bool IsCsr>
inline void dispatch_primal(CudaContext& ctx,
                            std::size_t B_c,
                            std::size_t ne,
                            std::size_t H,
                            std::size_t d_qk,
                            std::size_t d_v,
                            std::size_t ee_nbr_cap,
                            std::size_t ee_upair_cap,
                            std::size_t B_stride,
                            std::size_t B_col0,
                            bool accum_out,
                            const int* ee_nbr_cnt,
                            const int* ee_nbr_idx,
                            const int* ee_nbr_to_upair,
                            const std::size_t* ee_row_ptr,
                            const int* ee_col_idx,
                            const std::size_t* ee_edge_to_upair,
                            const T* Q,
                            const T* K,
                            const T* V,
                            const T* B_u,
                            const T* c_val_u,
                            T* O_out,
                            T* alpha_self_out,
                            T* alpha_edge_out,
                            T* edivz_edge_out) {
  const std::size_t warps = B_c * ne * H;
  if (warps == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
  const std::size_t max_deg = IsCsr ? (ne > 0 ? ne - 1 : 0) : ee_nbr_cap;
  const std::size_t cap_deg = std::min<std::size_t>(max_deg, detail::kMaxCacheDeg);

  if (d_qk <= 8 && d_v <= 64) {
    const std::size_t per_warp_bytes = ((8 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
    const std::size_t smem_bytes = 4 * per_warp_bytes;
    const bool vec64 = (d_v == 64) && detail::is_aligned16(V) && detail::is_aligned16(O_out);
    if (vec64) {
      if (d_qk == 8) {
        fir_attn_primal_fast_kernel<T, IsCsr, 2, true, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out,
            alpha_self_out, alpha_edge_out, edivz_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        fir_attn_primal_fast_kernel<T, IsCsr, 2, false, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out,
            alpha_self_out, alpha_edge_out, edivz_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (d_v <= 32) {
      if (d_qk == 8) {
        fir_attn_primal_fast_kernel<T, IsCsr, 1, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out,
            alpha_self_out, alpha_edge_out, edivz_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        fir_attn_primal_fast_kernel<T, IsCsr, 1, false, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out,
            alpha_self_out, alpha_edge_out, edivz_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (d_qk == 8) {
        fir_attn_primal_fast_kernel<T, IsCsr, 2, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out,
            alpha_self_out, alpha_edge_out, edivz_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        fir_attn_primal_fast_kernel<T, IsCsr, 2, false, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out,
            alpha_self_out, alpha_edge_out, edivz_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  } else {
    const std::size_t smem_bytes = 4 * (2 * cap_deg) * sizeof(T);
    fir_attn_primal_general_kernel<T, IsCsr><<<grid, 128, smem_bytes, ctx.stream()>>>(
        B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, accum_out, ee_nbr_cnt, ee_nbr_idx,
        ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out, alpha_self_out,
        alpha_edge_out, edivz_edge_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T, bool IsCsr>
inline void dispatch_vjp(CudaContext& ctx,
                         std::size_t B_c,
                         std::size_t ne,
                         std::size_t H,
                         std::size_t d_qk,
                         std::size_t d_v,
                         std::size_t ee_nbr_cap,
                         std::size_t ee_upair_cap,
                         std::size_t B_stride,
                         std::size_t B_col0,
                         const int* ee_nbr_cnt,
                         const int* ee_nbr_idx,
                         const int* ee_nbr_to_upair,
                         const int* ee_nbr_rev_slot,
                         const std::size_t* ee_row_ptr,
                         const int* ee_col_idx,
                         const std::size_t* ee_edge_to_upair,
                         const std::size_t* ee_rev_edge,
                         const T* Q,
                         const T* K,
                         const T* V,
                         const T* dO,
                         const T* alpha_self,
                         const T* alpha_edge,
                         const T* edivz_edge,
                         const T* c_val_u,
                         T* dQ_out,
                         T* dK_out,
                         T* dV_out,
                         T* dl_self,
                         T* dl_edge,
                         T* dB_u_acc,
                         T* dc_u_acc) {
  const std::size_t warps = B_c * ne * H;
  if (warps == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(d_qk)));
  const std::size_t max_deg = IsCsr ? (ne > 0 ? ne - 1 : 0) : ee_nbr_cap;
  const std::size_t cap_deg = std::min<std::size_t>(max_deg, detail::kMaxCacheDeg);
  const std::size_t smem_q = (128 + 4 * 2 * cap_deg) * sizeof(T);

  if (d_qk <= 8 && d_v <= 64) {
    const std::size_t per_warp_q = ((2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
    const std::size_t smem_q_fast = 4 * per_warp_q;
    const bool vec64_q = (d_v == 64) && detail::is_aligned16(V) && detail::is_aligned16(dO);
    const bool vec64_kv = (d_v == 64) && detail::is_aligned16(dO) && detail::is_aligned16(dV_out);
    if (vec64_q && vec64_kv) {
      if (d_qk == 8) {
        fir_attn_vjp_q_fast_kernel<T, IsCsr, 2, true, true><<<grid, 128, smem_q_fast, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge,
            edivz_edge, c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
        fir_attn_vjp_kv_fast_kernel<T, IsCsr, 2, true, true><<<grid, 128, 0, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx,
            ee_rev_edge, Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        fir_attn_vjp_q_fast_kernel<T, IsCsr, 2, false, true><<<grid, 128, smem_q_fast, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge,
            edivz_edge, c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
        fir_attn_vjp_kv_fast_kernel<T, IsCsr, 2, false, true><<<grid, 128, 0, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx,
            ee_rev_edge, Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (d_v <= 32) {
      if (d_qk == 8) {
        fir_attn_vjp_q_fast_kernel<T, IsCsr, 1, true, false><<<grid, 128, smem_q_fast, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge,
            edivz_edge, c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
        fir_attn_vjp_kv_fast_kernel<T, IsCsr, 1, true, false><<<grid, 128, 0, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx,
            ee_rev_edge, Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        fir_attn_vjp_q_fast_kernel<T, IsCsr, 1, false, false><<<grid, 128, smem_q_fast, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge,
            edivz_edge, c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
        fir_attn_vjp_kv_fast_kernel<T, IsCsr, 1, false, false><<<grid, 128, 0, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx,
            ee_rev_edge, Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (d_qk == 8) {
        fir_attn_vjp_q_fast_kernel<T, IsCsr, 2, true, false><<<grid, 128, smem_q_fast, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge,
            edivz_edge, c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
        fir_attn_vjp_kv_fast_kernel<T, IsCsr, 2, true, false><<<grid, 128, 0, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx,
            ee_rev_edge, Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        fir_attn_vjp_q_fast_kernel<T, IsCsr, 2, false, false><<<grid, 128, smem_q_fast, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt,
            ee_nbr_idx, ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge,
            edivz_edge, c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
        fir_attn_vjp_kv_fast_kernel<T, IsCsr, 2, false, false><<<grid, 128, 0, ctx.stream()>>>(
            B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx,
            ee_rev_edge, Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  } else {
    fir_attn_vjp_q_general_kernel<T, IsCsr><<<grid, 128, smem_q, ctx.stream()>>>(
        B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_upair_cap, B_stride, B_col0, cap_deg, inv_sqrt_qk, ee_nbr_cnt, ee_nbr_idx,
        ee_nbr_to_upair, ee_row_ptr, ee_col_idx, ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge, edivz_edge,
        c_val_u, dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
    FERMINET_CUDA_LAUNCH_CHECK();
    fir_attn_vjp_kv_general_kernel<T, IsCsr><<<grid, 128, 0, ctx.stream()>>>(
        B_c, ne, H, d_qk, d_v, ee_nbr_cap, ee_nbr_cnt, ee_nbr_idx, ee_nbr_rev_slot, ee_row_ptr, ee_col_idx, ee_rev_edge,
        Q, dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

}  // namespace attn_pv_detail

template <typename T>
inline void launch_fir_attn_primal_fixed_cap(CudaContext& ctx,
                                             const fir_nbr::FixedCapGraphs& g,
                                             std::size_t H,
                                             std::size_t d_qk,
                                             std::size_t d_v,
                                             std::size_t B_stride,
                                             std::size_t B_col0,
                                             bool accum_out,
                                             const T* Q,
                                             const T* K,
                                             const T* V,
                                             const T* B_u,
                                             const T* c_val_u,
                                             T* O_out,
                                             T* alpha_self_out = nullptr,
                                             T* alpha_edge_out = nullptr,
                                             T* edivz_edge_out = nullptr) {
  attn_pv_detail::dispatch_primal<T, false>(ctx, g.B_c, g.ne, H, d_qk, d_v, g.ee_nbr_cap, g.ee_upair_cap, B_stride,
                                            B_col0, accum_out, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, nullptr,
                                            nullptr, nullptr, Q, K, V, B_u, c_val_u, O_out, alpha_self_out,
                                            alpha_edge_out, edivz_edge_out);
}

/// Fixed-Cap Attention VJP. Supports `edivz_edge == nullptr` when `c_val_u != nullptr`
/// (recovers `edivz = alpha_edge / c_val_u` on the fly, eliminating all `edivz_edge` buffers!).
template <typename T>
inline void launch_fir_attn_vjp_fixed_cap(CudaContext& ctx,
                                          DeviceArena& arena,
                                          const fir_nbr::FixedCapGraphs& g,
                                          std::size_t H,
                                          std::size_t d_qk,
                                          std::size_t d_v,
                                          std::size_t B_stride,
                                          std::size_t B_col0,
                                          const T* Q,
                                          const T* K,
                                          const T* V,
                                          const T* dO,
                                          const T* alpha_self,
                                          const T* alpha_edge,
                                          const T* edivz_edge,
                                          T* dQ_out,
                                          T* dK_out,
                                          T* dV_out,
                                          T* dB_u_acc,
                                          T* dc_u_acc,
                                          const T* c_val_u = nullptr) {
  if (g.B_c * g.ne * H == 0)
    return;
  DeviceArenaScope scope(arena);
  T* dl_self = arena.alloc<T>(g.B_c * g.ne * H);
  T* dl_edge = (g.ee_nbr_cap > 0) ? arena.alloc<T>(g.B_c * g.ne * g.ee_nbr_cap * H) : nullptr;
  attn_pv_detail::dispatch_vjp<T, false>(ctx, g.B_c, g.ne, H, d_qk, d_v, g.ee_nbr_cap, g.ee_upair_cap, B_stride, B_col0,
                                         g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, g.ee_nbr_rev_slot, nullptr,
                                         nullptr, nullptr, nullptr, Q, K, V, dO, alpha_self, alpha_edge, edivz_edge,
                                         c_val_u, dQ_out, dK_out, dV_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
}

template <typename T>
inline void launch_fir_attn_primal_csr(CudaContext& ctx,
                                       const fir_nbr::ExactCsrGraphs& g,
                                       std::size_t H,
                                       std::size_t d_qk,
                                       std::size_t d_v,
                                       std::size_t B_stride,
                                       std::size_t B_col0,
                                       bool accum_out,
                                       const T* Q,
                                       const T* K,
                                       const T* V,
                                       const T* B_u,
                                       const T* c_val_u,
                                       T* O_out,
                                       T* alpha_self_out = nullptr,
                                       T* alpha_edge_out = nullptr,
                                       T* edivz_edge_out = nullptr) {
  attn_pv_detail::dispatch_primal<T, true>(ctx, g.B_c, g.ne, H, d_qk, d_v, 0, 0, B_stride, B_col0, accum_out, nullptr,
                                           nullptr, nullptr, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q, K, V,
                                           B_u, c_val_u, O_out, alpha_self_out, alpha_edge_out, edivz_edge_out);
}

/// Exact-CSR Attention VJP. Supports `edivz_edge == nullptr` when `c_val_u != nullptr`
/// (recovers `edivz = alpha_edge / c_val_u` on the fly, eliminating all `edivz_edge` buffers!).
template <typename T>
inline void launch_fir_attn_vjp_csr(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const fir_nbr::ExactCsrGraphs& g,
                                    std::size_t H,
                                    std::size_t d_qk,
                                    std::size_t d_v,
                                    std::size_t B_stride,
                                    std::size_t B_col0,
                                    const T* Q,
                                    const T* K,
                                    const T* V,
                                    const T* dO,
                                    const T* alpha_self,
                                    const T* alpha_edge,
                                    const T* edivz_edge,
                                    T* dQ_out,
                                    T* dK_out,
                                    T* dV_out,
                                    T* dB_dir_out,
                                    T* dB_u_acc = nullptr,
                                    T* dc_u_acc = nullptr,
                                    const T* c_val_u = nullptr) {
  if (g.B_c * g.ne * H == 0)
    return;
  DeviceArenaScope scope(arena);
  T* dl_self = arena.alloc<T>(g.B_c * g.ne * H);
  T* dB_dir_tmp = (dB_dir_out == nullptr && g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : dB_dir_out;
  attn_pv_detail::dispatch_vjp<T, true>(ctx, g.B_c, g.ne, H, d_qk, d_v, 0, 0, B_stride, B_col0, nullptr, nullptr,
                                        nullptr, nullptr, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, g.ee_rev_edge,
                                        Q, K, V, dO, alpha_self, alpha_edge, edivz_edge, c_val_u, dQ_out, dK_out,
                                        dV_out, dl_self, dB_dir_tmp, dB_u_acc, dc_u_acc);
}

// =============================================================================
// 5. Exact-CSR `pair_w` Parameter VJP + Bit-Consistent Sparse KFAC (`2/(B*M_rep)`)
// =============================================================================

template <typename T>
__global__ void symmetrize_db_dir_to_upair_kernel(std::size_t E_u_total,
                                                  std::size_t H,
                                                  const std::size_t* __restrict__ ee_upair_to_fwd,
                                                  const std::size_t* __restrict__ ee_rev_edge,
                                                  const int* __restrict__ ee_upair_w,
                                                  const T* __restrict__ dB_dir,
                                                  const T* __restrict__ walker_weights,
                                                  T* __restrict__ dB_sym_u_out,
                                                  T* __restrict__ dB_sym_u_w_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_u_total * H)
    return;
  const std::size_t h = (H == 4) ? (idx & 3u) : (idx % H);
  const std::size_t u = (H == 4) ? (idx >> 2) : (idx / H);
  const std::size_t p_fwd = ee_upair_to_fwd[u];
  const std::size_t p_rev = ee_rev_edge[p_fwd];
  const T s = detail::ldg_t(dB_dir + p_fwd * H + h) + detail::ldg_t(dB_dir + p_rev * H + h);
  if (dB_sym_u_out != nullptr)
    dB_sym_u_out[idx] = s;
  if (dB_sym_u_w_out != nullptr) {
    const T wb = (walker_weights != nullptr) ? detail::ldg_t(walker_weights + ee_upair_w[u]) : T(1);
    dB_sym_u_w_out[idx] = wb * s;
  }
}

template <typename T>
__global__ void add_matrix_inplace_kernel(std::size_t n, const T* __restrict__ src, T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] += src[idx];
}

/// Zero-atomic SMEM-tiled per-walker `spring_dO` for `pair_w` (`[32, H]`), native `T`,
/// coalesced loads of `pair_f_u` & `dB_sym_u` over contiguous walker slices `[u0, u1)`!
template <typename T>
__global__ void pair_w_spring_O_segmented_tiled_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t H,
                                                       std::size_t off_w,
                                                       const std::size_t* __restrict__ ee_u_row_ptr,
                                                       const T* __restrict__ pair_f_u,
                                                       const T* __restrict__ dB_sym_u,
                                                       DeviceMatrixView<T> spring_dO) {
  constexpr int kUTile = 32;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t wh = fir_math::kPairFeatDim * H;

  extern __shared__ unsigned char smem_raw[];
  T* s_pf = reinterpret_cast<T*>(smem_raw);          // [kUTile * 32]
  T* s_db = s_pf + kUTile * fir_math::kPairFeatDim;  // [kUTile * H]

  const std::size_t u0 = ee_u_row_ptr[b * ne];
  const std::size_t u1 = ee_u_row_ptr[(b + 1) * ne];

  const int m = (tid < static_cast<int>(wh)) ? (tid / static_cast<int>(H)) : 0;
  const int h = (tid < static_cast<int>(wh)) ? (tid % static_cast<int>(H)) : 0;
  T acc = T(0);

  for (std::size_t ut = u0; ut < u1; ut += kUTile) {
    const int n_u = static_cast<int>((u1 - ut < kUTile) ? (u1 - ut) : kUTile);
    for (int idx = tid; idx < n_u * static_cast<int>(fir_math::kPairFeatDim); idx += blockDim.x) {
      s_pf[idx] = detail::ldg_t(pair_f_u + ut * fir_math::kPairFeatDim + static_cast<std::size_t>(idx));
    }
    for (int idx = tid; idx < n_u * static_cast<int>(H); idx += blockDim.x) {
      s_db[idx] = detail::ldg_t(dB_sym_u + ut * H + static_cast<std::size_t>(idx));
    }
    __syncthreads();
    if (tid < static_cast<int>(wh)) {
      for (int t = 0; t < n_u; ++t) {
        acc = fir_math::fma_t(s_pf[t * static_cast<int>(fir_math::kPairFeatDim) + m], s_db[t * static_cast<int>(H) + h],
                              acc);
      }
    }
    __syncthreads();
  }
  if (tid < static_cast<int>(wh)) {
    spring_dO.row_ptr(b)[off_w + static_cast<std::size_t>(tid)] = acc;
  }
}

template <typename T>
__global__ void pair_w_spring_O_segmented_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t H,
                                                 std::size_t off_w,
                                                 const std::size_t* __restrict__ ee_u_row_ptr,
                                                 const T* __restrict__ pair_f_u,
                                                 const T* __restrict__ dB_sym_u,
                                                 DeviceMatrixView<T> spring_dO) {
  const std::size_t wh = fir_math::kPairFeatDim * H;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * wh)
    return;
  const std::size_t b = idx / wh;
  const std::size_t mh = idx % wh;
  const std::size_t m = mh / H;
  const std::size_t h = mh % H;

  const std::size_t u0 = ee_u_row_ptr[b * ne];
  const std::size_t u1 = ee_u_row_ptr[(b + 1) * ne];
  T acc = T(0);
  for (std::size_t u = u0; u < u1; ++u) {
    acc = fir_math::fma_t(detail::ldg_t(pair_f_u + u * fir_math::kPairFeatDim + m), detail::ldg_t(dB_sym_u + u * H + h),
                          acc);
  }
  spring_dO.row_ptr(b)[off_w + mh] = acc;
}

template <typename T>
inline void launch_fir_pair_w_vjp_kfac_csr(CudaContext& ctx,
                                           DeviceArena& arena,
                                           const fir_nbr::ExactCsrGraphs& g,
                                           std::size_t B_total,
                                           std::size_t m_rep_ee,
                                           std::size_t H,
                                           const net::FirNodusFormerWavefunction::LinearRef& pw_ref,
                                           const T* pair_f_u,
                                           const T* pair_f_gram_precomp,
                                           const T* dB_dir,
                                           T* eff_grad_acc,
                                           DeviceMatrixView<T> spring_buf,
                                           DeviceKfacStats<T>* kfac_stats,
                                           const T* linear_walker_weights) {
  if (g.E_u_total == 0)
    return;  // Spec §7.2: 0 active edges -> zero gradient, zero KFAC!

  // 1. Exact bit-consistent sparse KFAC (`A`: `2/(B_total*M_rep) * P_u^T P_u`,
  //    `G`: `2/(B_total*M_rep) * dB_dir^T dB_dir`).
  if (kfac_stats != nullptr && B_total > 0 && pw_ref.blk_idx < kfac_stats->num_blocks() &&
      (*kfac_stats)[pw_ref.blk_idx].has_kronecker()) {
    auto& kp = (*kfac_stats)[pw_ref.blk_idx].kron[0];
    const T scale = static_cast<T>(2.0 / static_cast<double>(B_total * m_rep_ee));
    if (pair_f_gram_precomp != nullptr) {
      const std::size_t a_sz = fir_math::kPairFeatDim * fir_math::kPairFeatDim;
      add_matrix_inplace_kernel<T><<<static_cast<unsigned int>((a_sz + 255) / 256), 256, 0, ctx.stream()>>>(
          a_sz, pair_f_gram_precomp, kp.A_view().data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      ConstDeviceMatrixView<T> Pu(pair_f_u, g.E_u_total, fir_math::kPairFeatDim);
      blas::gemm<T>(ctx, Pu, Pu, kp.A_view(), scale, T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    }
    ConstDeviceMatrixView<T> dBd(dB_dir, g.E_dir_total, H);
    blas::gemm<T>(ctx, dBd, dBd, kp.G_view(), scale, T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
  }

  const bool need_grad = (eff_grad_acc != nullptr);
  const bool need_spring = !spring_buf.empty();
  if (!need_grad && !need_spring)
    return;

  DeviceArenaScope scope(arena);
  T* dB_sym_u = arena.alloc<T>(g.E_u_alloc * H);
  const bool need_sep_w = need_grad && (linear_walker_weights != nullptr);
  T* dB_sym_u_w = need_sep_w ? arena.alloc<T>(g.E_u_alloc * H) : nullptr;

  symmetrize_db_dir_to_upair_kernel<T>
      <<<static_cast<unsigned int>((g.E_u_total * H + 255) / 256), 256, 0, ctx.stream()>>>(
          g.E_u_total, H, g.ee_upair_to_fwd, g.ee_rev_edge, g.ee_upair_w, dB_dir, linear_walker_weights, dB_sym_u,
          dB_sym_u_w);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (need_spring) {
    const std::size_t wh = fir_math::kPairFeatDim * H;
    const std::size_t smem_bytes = 32 * (fir_math::kPairFeatDim + H) * sizeof(T);
    if (wh <= 256 && configure_kernel_smem(ctx, pair_w_spring_O_segmented_tiled_kernel<T>, smem_bytes, false)) {
      const unsigned int bdim = static_cast<unsigned int>((wh + 31) & ~std::size_t(31));
      pair_w_spring_O_segmented_tiled_kernel<T><<<static_cast<unsigned int>(g.B_c), bdim, smem_bytes, ctx.stream()>>>(
          g.B_c, g.ne, H, pw_ref.off_w, g.ee_u_row_ptr, pair_f_u, dB_sym_u, spring_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      const std::size_t tot = g.B_c * wh;
      pair_w_spring_O_segmented_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, H, pw_ref.off_w, g.ee_u_row_ptr, pair_f_u, dB_sym_u, spring_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (need_grad) {
    ConstDeviceMatrixView<T> Pu(pair_f_u, g.E_u_total, fir_math::kPairFeatDim);
    ConstDeviceMatrixView<T> dBs(need_sep_w ? dB_sym_u_w : dB_sym_u, g.E_u_total, H);
    DeviceMatrixView<T> dW(eff_grad_acc + pw_ref.off_w, fir_math::kPairFeatDim, H);
    blas::gemm<T>(ctx, Pu, dBs, dW, T(1), T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
  }
}

// =============================================================================
// 6. Pair RBF + Cutoff Spatial Coord VJP (`eval_val_grad`, Fixed-Cap & Exact-CSR)
// =============================================================================

template <typename T>
__global__ void pair_u_scalar_fixed_cap_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t upair_cap,
                                               T cutoff,
                                               const T* __restrict__ d_R,
                                               const T* __restrict__ d_spins,
                                               const int* __restrict__ edge_cnt,
                                               const std::uint32_t* __restrict__ upair_ab,
                                               const T* __restrict__ d_pair_f_u,
                                               const T* __restrict__ pair_d1_u,
                                               const T* __restrict__ dc_u,
                                               T* __restrict__ d_u_scalar_out) {
  const std::size_t up = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (up >= B_c * upair_cap)
    return;
  const std::size_t b = up / upair_cap;
  const int u_loc = static_cast<int>(up % upair_cap);
  if (u_loc >= edge_cnt[b]) {
    d_u_scalar_out[up] = T(0);
    return;
  }

  const std::uint32_t ab = upair_ab[up];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
  const T u_sq = vx * vx + vy * vy + vz * vz;

  T acc = T(0);
  if (dc_u != nullptr) {
    T g = T(0), g1 = T(0), g2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, cutoff, g, g1, g2);
    acc = fir_math::fma_t(dc_u[up], g1, acc);
  }
  if (d_pair_f_u != nullptr && pair_d1_u != nullptr) {
    const std::size_t off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
    const T* df = d_pair_f_u + up * fir_math::kPairFeatDim + off;
    const T* d1 = pair_d1_u + up * fir_math::kNumRbfPerSpin;
#pragma unroll
    for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
      acc = fir_math::fma_t(df[k], d1[k], acc);
    }
  }
  d_u_scalar_out[up] = acc;
}

/// Zero-atomic per-electron coordinate gradient gather from `d_u_scalar` on Fixed-Cap e-e graph!
template <typename T>
__global__ void accum_ee_pair_coord_grad_fixed_cap_kernel(std::size_t B_c,
                                                          std::size_t ne,
                                                          std::size_t ee_nbr_cap,
                                                          std::size_t ee_upair_cap,
                                                          const int* __restrict__ ee_nbr_cnt,
                                                          const int* __restrict__ ee_nbr_idx,
                                                          const int* __restrict__ ee_nbr_to_upair,
                                                          const T* __restrict__ d_R,
                                                          const T* __restrict__ d_metric,
                                                          const T* __restrict__ d_u_scalar,
                                                          T* __restrict__ grad_r_acc) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const int deg = ee_nbr_cnt[bi];
  const int* nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
  const int* u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (int s = 0; s < deg; ++s) {
    const int u_loc = u_map[s];
    if (u_loc < 0 || u_loc >= static_cast<int>(ee_upair_cap))
      continue;
    const T du2 = T(2) * detail::ldg_t(d_u_scalar + b * ee_upair_cap + static_cast<std::size_t>(u_loc));
    const int j = nbr_i[s];
    const T* rj = d_R + (b * ne + static_cast<std::size_t>(j)) * 3;
    const T dx = rix - rj[0];
    const T dy = riy - rj[1];
    const T dz = riz - rj[2];
    if (!d_metric) {
      g0 = fir_math::fma_t(du2, dx, g0);
      g1 = fir_math::fma_t(du2, dy, g1);
      g2 = fir_math::fma_t(du2, dz, g2);
    } else {
      const T* Li = d_metric + bi * 9;
      g0 = fir_math::fma_t(du2, dx * Li[0] + dy * Li[3] + dz * Li[6], g0);
      g1 = fir_math::fma_t(du2, dx * Li[1] + dy * Li[4] + dz * Li[7], g1);
      g2 = fir_math::fma_t(du2, dx * Li[2] + dy * Li[5] + dz * Li[8], g2);
    }
  }
  grad_r_acc[bi * 3 + 0] += g0;
  grad_r_acc[bi * 3 + 1] += g1;
  grad_r_acc[bi * 3 + 2] += g2;
}

template <typename T>
__global__ void pair_u_scalar_csr_kernel(std::size_t E_u_total,
                                         std::size_t ne,
                                         T cutoff,
                                         const T* __restrict__ d_R,
                                         const T* __restrict__ d_spins,
                                         const int* __restrict__ upair_w,
                                         const std::uint32_t* __restrict__ upair_ab,
                                         const T* __restrict__ d_pair_f_u,
                                         const T* __restrict__ pair_d1_u,
                                         const T* __restrict__ dc_u,
                                         T* __restrict__ d_u_scalar_out) {
  const std::size_t u = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= E_u_total)
    return;

  const std::size_t b = static_cast<std::size_t>(upair_w[u]);
  const std::uint32_t ab = upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
  const T u_sq = vx * vx + vy * vy + vz * vz;

  T acc = T(0);
  if (dc_u != nullptr) {
    T g = T(0), g1 = T(0), g2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, cutoff, g, g1, g2);
    acc = fir_math::fma_t(dc_u[u], g1, acc);
  }
  if (d_pair_f_u != nullptr && pair_d1_u != nullptr) {
    const std::size_t off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
    const T* df = d_pair_f_u + u * fir_math::kPairFeatDim + off;
    const T* d1 = pair_d1_u + u * fir_math::kNumRbfPerSpin;
#pragma unroll
    for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
      acc = fir_math::fma_t(df[k], d1[k], acc);
    }
  }
  d_u_scalar_out[u] = acc;
}

/// Zero-atomic per-electron coordinate gradient gather from `d_u_scalar` on Exact-CSR graph!
template <typename T>
__global__ void accum_pair_coord_grad_csr_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 const std::size_t* __restrict__ row_ptr,
                                                 const int* __restrict__ col_idx,
                                                 const std::size_t* __restrict__ edge_to_upair,
                                                 const T* __restrict__ d_R,
                                                 const T* __restrict__ d_metric,
                                                 const T* __restrict__ d_u_scalar,
                                                 T* __restrict__ grad_r_acc) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t p0 = row_ptr[bi];
  const std::size_t p1 = row_ptr[bi + 1];
  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t p = p0; p < p1; ++p) {
    const T du2 = T(2) * detail::ldg_t(d_u_scalar + edge_to_upair[p]);
    const int j = col_idx[p];
    const T* rj = d_R + (b * ne + static_cast<std::size_t>(j)) * 3;
    const T dx = rix - rj[0];
    const T dy = riy - rj[1];
    const T dz = riz - rj[2];
    if (!d_metric) {
      g0 = fir_math::fma_t(du2, dx, g0);
      g1 = fir_math::fma_t(du2, dy, g1);
      g2 = fir_math::fma_t(du2, dz, g2);
    } else {
      const T* Li = d_metric + bi * 9;
      g0 = fir_math::fma_t(du2, dx * Li[0] + dy * Li[3] + dz * Li[6], g0);
      g1 = fir_math::fma_t(du2, dx * Li[1] + dy * Li[4] + dz * Li[7], g1);
      g2 = fir_math::fma_t(du2, dx * Li[2] + dy * Li[5] + dz * Li[8], g2);
    }
  }
  grad_r_acc[bi * 3 + 0] += g0;
  grad_r_acc[bi * 3 + 1] += g1;
  grad_r_acc[bi * 3 + 2] += g2;
}

// =============================================================================
// 7. Exact Singularity-Free Quotient-Rule Forward-Laplacian Attention Kernels
// =============================================================================

namespace attn_jet_detail {

// -----------------------------------------------------------------------------
// Specialization 1 (`attn_l0`): Fast path (`d_qk <= 8 && d_v <= 64`)
// - `(b, h)`-grouped warp order (4x L1 reuse on `K_5p`/`V_5p`!)
// - 32-nbr prefetch + `fast_exp_t<T>` + SMEM `s_j/s_edivz/s_a` cache
// - `Vec2` (`float2`/`double2`) loads/stores on `V_5p`/`out` for exact `d_v == 64`!
// -----------------------------------------------------------------------------
template <typename T, int kVChunks, bool ExactQk8, bool ExactV64Vec = false>
__global__ __launch_bounds__(128, std::is_same_v<T, float> ? 4 : 3) void fir_attn_l0_jet_csr_fast_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t H,
    std::size_t runtime_d_qk,
    std::size_t d_v,
    std::size_t B_stride,
    std::size_t B_col0,
    std::size_t cap_deg,
    const std::size_t* __restrict__ ee_row_ptr,
    const int* __restrict__ ee_col_idx,
    const std::size_t* __restrict__ ee_edge_to_upair,
    ConstDeviceJetView<T> Q_5p,
    ConstDeviceJetView<T> K_5p,
    ConstDeviceJetView<T> V_5p,
    const T* __restrict__ c_8p_u,
    const T* __restrict__ b_8p_u,
    T* __restrict__ out_val,
    T* __restrict__ out_lap,
    T* __restrict__ out_jac,
    T* __restrict__ alpha_self_out,
    T* __restrict__ alpha_edge_out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sg = lane >> 3;  // 0..3
  const int sr = lane & 7;   // 0..7
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * H)
    return;

  const int d_qk = ExactQk8 ? 8 : static_cast<int>(runtime_d_qk);
  const std::size_t bh = warp_id / ne;
  const std::size_t i = warp_id % ne;
  const std::size_t b = bh / H;
  const std::size_t h = bh % H;
  const std::size_t bi = b * ne + i;
  const std::size_t d_qk_all = H * static_cast<std::size_t>(d_qk);
  const std::size_t h_dqk = h * static_cast<std::size_t>(d_qk);
  const std::size_t d_a = H * d_v;
  const std::size_t h_dv = h * d_v;
  const std::size_t q_off = i * d_qk_all + h_dqk;
  const std::size_t v_off = i * d_a + h_dv;

  extern __shared__ unsigned char smem_raw[];
  const std::size_t per_warp_bytes = ((136 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
  unsigned char* w_raw = smem_raw + static_cast<std::size_t>(wid) * per_warp_bytes;
  T* s_qv = reinterpret_cast<T*>(w_raw);  // [8]
  T* s_qg0 = s_qv + 8;                    // [8]
  T* s_qg1 = s_qg0 + 8;                   // [8]
  T* s_qg2 = s_qg1 + 8;                   // [8]
  T* s_ql = s_qg2 + 8;                    // [8]
  T* s_nb_sc = s_ql + 8;                  // [4 * 8]
  T* s_cb_c = s_nb_sc + 32;               // [32]
  T* s_cb_b = s_cb_c + 32;                // [32]
  T* s_edivz = s_cb_b + 32;               // [cap_deg]
  T* s_a = s_edivz + cap_deg;             // [cap_deg]
  int* s_j = reinterpret_cast<int*>(s_a + cap_deg);

  const T* qi_v = Q_5p.val_ptr(b) + q_off;
  const T* qi_g0 = Q_5p.grad_ptr(b, 0) + q_off;
  const T* qi_g1 = Q_5p.grad_ptr(b, 1) + q_off;
  const T* qi_g2 = Q_5p.grad_ptr(b, 2) + q_off;
  const T* qi_l = Q_5p.lap_ptr(b) + q_off;

  const T* kv_bh = K_5p.val_ptr(b) + h_dqk;
  const T* kg0_bh = K_5p.grad_ptr(b, 0) + h_dqk;
  const T* kg1_bh = K_5p.grad_ptr(b, 1) + h_dqk;
  const T* kg2_bh = K_5p.grad_ptr(b, 2) + h_dqk;
  const T* kl_bh = K_5p.lap_ptr(b) + h_dqk;

  const T* vv_bh = V_5p.val_ptr(b) + h_dv;
  const T* vg0_bh = V_5p.grad_ptr(b, 0) + h_dv;
  const T* vg1_bh = V_5p.grad_ptr(b, 1) + h_dv;
  const T* vg2_bh = V_5p.grad_ptr(b, 2) + h_dv;
  const T* vl_bh = V_5p.lap_ptr(b) + h_dv;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const int deg = static_cast<int>(p1 - p0);
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);

  // Pass 0: cache `qi` in SMEM + self-edge (`j = i`) logit & derivatives
  T ell_ii_l = T(0), dl_ii_0l = T(0), dl_ii_1l = T(0), dl_ii_2l = T(0), lap_l_ii_l = T(0);
  if (lane < 8) {
    if (ExactQk8 || lane < d_qk) {
      const T qv = detail::ldg_t(qi_v + lane);
      const T q0 = detail::ldg_t(qi_g0 + lane);
      const T q1 = detail::ldg_t(qi_g1 + lane);
      const T q2 = detail::ldg_t(qi_g2 + lane);
      const T ql = detail::ldg_t(qi_l + lane);
      s_qv[lane] = qv;
      s_qg0[lane] = q0;
      s_qg1[lane] = q1;
      s_qg2[lane] = q2;
      s_ql[lane] = ql;

      const T kv = detail::ldg_t(kv_bh + i * d_qk_all + lane);
      const T k0 = detail::ldg_t(kg0_bh + i * d_qk_all + lane);
      const T k1 = detail::ldg_t(kg1_bh + i * d_qk_all + lane);
      const T k2 = detail::ldg_t(kg2_bh + i * d_qk_all + lane);
      const T kl = detail::ldg_t(kl_bh + i * d_qk_all + lane);
      ell_ii_l = qv * kv;
      dl_ii_0l = fir_math::fma_t(q0, kv, qv * k0);
      dl_ii_1l = fir_math::fma_t(q1, kv, qv * k1);
      dl_ii_2l = fir_math::fma_t(q2, kv, qv * k2);
      lap_l_ii_l = ql * kv + qv * kl + T(2) * (q0 * k0 + q1 * k1 + q2 * k2);
    } else {
      s_qv[lane] = T(0);
      s_qg0[lane] = T(0);
      s_qg1[lane] = T(0);
      s_qg2[lane] = T(0);
      s_ql[lane] = T(0);
    }
  }
  const T ell_ii = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(ell_ii_l), 0);
  const T dl_ii_0 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dl_ii_0l), 0);
  const T dl_ii_1 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dl_ii_1l), 0);
  const T dl_ii_2 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dl_ii_2l), 0);
  const T lap_l_ii = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(lap_l_ii_l), 0);
  const T gl2_ii = dl_ii_0 * dl_ii_0 + dl_ii_1 * dl_ii_1 + dl_ii_2 * dl_ii_2;
  __syncwarp();

  const T q_sr = s_qv[sr];

  // Pass 1: 32-neighbor parallel prefetch of `(j, bv, cv)` + 4-nbr subwarp `Q.K` -> `m_i`
  T max_loc = (lane == 0) ? ell_ii : fir_math::neg_inf_t<T>();
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = 0;
    T b_t = T(0), c_t = T(0);
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_t = ee_col_idx[p];
      const std::size_t u = ee_edge_to_upair[p];
      b_t = detail::ldg_t(b_8p_u + (u * 8 + 0) * B_stride + B_col0 + h);
      c_t = detail::ldg_t(c_8p_u + u * 8 + 0);
      if (s < n_cached) {
        s_j[s] = j_t;
        s_a[s] = c_t;
      }
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t0 = 0; t0 < n_chunk; t0 += 4) {
      const int t_sg = t0 + sg;
      const bool valid_t = (t_sg < n_chunk);
      const int t_cl = valid_t ? t_sg : 0;
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t_cl);
      const T bc = __shfl_sync(fir_math::kFullMask, b_t, t_cl);
      T dot = T(0);
      if (valid_t && (ExactQk8 || sr < d_qk)) {
        dot = q_sr * detail::ldg_t(kv_bh + static_cast<std::size_t>(jc) * d_qk_all + sr);
      }
      dot = detail::subwarp8_sum<T>(dot);
      if (sr == 0 && valid_t) {
        const T ell = dot + bc;
        if (ell > max_loc)
          max_loc = ell;
        const int s_cur = s0 + t_sg;
        if (s_cur < n_cached)
          s_edivz[s_cur] = ell;
      }
    }
  }
  const T m_i = fir_math::warp_max<T>(max_loc);
  __syncwarp();

  // Pass 1b: 1x `fast_exp_t` over cached neighbors -> `inv_Z`, `s_edivz[s] = e_s/Z`, `s_a[s] = c_s*e_s/Z`
  const T w_ii = detail::fast_exp_t<T>(ell_ii - m_i);
  T z_loc = (lane == 0) ? w_ii : T(0);
  for (int s = lane; s < n_cached; s += 32) {
    const T e_s = detail::fast_exp_t<T>(s_edivz[s] - m_i);
    const T w_s = s_a[s] * e_s;
    s_edivz[s] = e_s;
    s_a[s] = w_s;
    z_loc += w_s;
  }
  if (deg > n_cached) {
    for (int s0 = n_cached; s0 < deg; s0 += 4) {
      const int s = s0 + sg;
      const bool valid_s = (s < deg);
      T dot = T(0);
      std::size_t u_s = 0;
      if (valid_s) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
        u_s = ee_edge_to_upair[p];
        if (ExactQk8 || sr < d_qk) {
          dot = q_sr * detail::ldg_t(kv_bh + j * d_qk_all + sr);
        }
      }
      dot = detail::subwarp8_sum<T>(dot);
      if (sr == 0 && valid_s) {
        const T bv = detail::ldg_t(b_8p_u + (u_s * 8 + 0) * B_stride + B_col0 + h);
        const T cv = detail::ldg_t(c_8p_u + u_s * 8 + 0);
        z_loc += cv * detail::fast_exp_t<T>((dot + bv) - m_i);
      }
    }
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);
  const T a_ii = w_ii * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr) {
    alpha_self_out[bi * H + h] = a_ii;
  }
  for (int s = lane; s < n_cached; s += 32) {
    s_edivz[s] *= inv_Z;
    const T a_s = s_a[s] * inv_Z;
    s_a[s] = a_s;
    if (alpha_edge_out != nullptr)
      alpha_edge_out[(p0 + static_cast<std::size_t>(s)) * H + h] = a_s;
  }
  __syncwarp();

  // Pass 2: 4-neighbor unrolled `Vec2` primal output `ov_r[kVChunks]` IN REGISTERS!
  T ov_r[kVChunks];
  if constexpr (ExactV64Vec) {
    const auto vi2 = detail::ldg_v2<T>(vv_bh + i * d_a, lane);
    ov_r[0] = a_ii * vi2.x;
    ov_r[1] = a_ii * vi2.y;
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      ov_r[k] = (c < d_v) ? (a_ii * detail::ldg_t(vv_bh + i * d_a + c)) : T(0);
    }
  }
  int s_v = 0;
  for (; s_v + 3 < n_cached; s_v += 4) {
    const T* vj0 = vv_bh + static_cast<std::size_t>(s_j[s_v + 0]) * d_a;
    const T* vj1 = vv_bh + static_cast<std::size_t>(s_j[s_v + 1]) * d_a;
    const T* vj2 = vv_bh + static_cast<std::size_t>(s_j[s_v + 2]) * d_a;
    const T* vj3 = vv_bh + static_cast<std::size_t>(s_j[s_v + 3]) * d_a;
    const T a0 = s_a[s_v + 0], a1 = s_a[s_v + 1], a2 = s_a[s_v + 2], a3 = s_a[s_v + 3];
    if constexpr (ExactV64Vec) {
      const auto v0 = detail::ldg_v2<T>(vj0, lane);
      const auto v1 = detail::ldg_v2<T>(vj1, lane);
      const auto v2 = detail::ldg_v2<T>(vj2, lane);
      const auto v3 = detail::ldg_v2<T>(vj3, lane);
      ov_r[0] = fir_math::fma_t(
          a3, v3.x, fir_math::fma_t(a2, v2.x, fir_math::fma_t(a1, v1.x, fir_math::fma_t(a0, v0.x, ov_r[0]))));
      ov_r[1] = fir_math::fma_t(
          a3, v3.y, fir_math::fma_t(a2, v2.y, fir_math::fma_t(a1, v1.y, fir_math::fma_t(a0, v0.y, ov_r[1]))));
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v) {
          ov_r[k] = fir_math::fma_t(
              a3, detail::ldg_t(vj3 + c),
              fir_math::fma_t(
                  a2, detail::ldg_t(vj2 + c),
                  fir_math::fma_t(a1, detail::ldg_t(vj1 + c), fir_math::fma_t(a0, detail::ldg_t(vj0 + c), ov_r[k]))));
        }
      }
    }
  }
  for (; s_v < n_cached; ++s_v) {
    const T* vj0 = vv_bh + static_cast<std::size_t>(s_j[s_v]) * d_a;
    const T a0 = s_a[s_v];
    if constexpr (ExactV64Vec) {
      const auto v0 = detail::ldg_v2<T>(vj0, lane);
      ov_r[0] = fir_math::fma_t(a0, v0.x, ov_r[0]);
      ov_r[1] = fir_math::fma_t(a0, v0.y, ov_r[1]);
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v)
          ov_r[k] = fir_math::fma_t(a0, detail::ldg_t(vj0 + c), ov_r[k]);
      }
    }
  }
  for (int s_ov = n_cached; s_ov < deg; ++s_ov) {
    const std::size_t p = p0 + static_cast<std::size_t>(s_ov);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    T dot = (lane < 8 && (ExactQk8 || lane < d_qk)) ? (s_qv[lane] * detail::ldg_t(kv_bh + j * d_qk_all + lane)) : T(0);
    dot = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dot), 0);
    const T bv = detail::ldg_t(b_8p_u + (u * 8 + 0) * B_stride + B_col0 + h);
    const T cv = detail::ldg_t(c_8p_u + u * 8 + 0);
    const T a_ov = (cv * detail::fast_exp_t<T>((dot + bv) - m_i)) * inv_Z;
    if (lane == 0 && alpha_edge_out != nullptr)
      alpha_edge_out[p * H + h] = a_ov;
    const T* vj = vv_bh + j * d_a;
    if constexpr (ExactV64Vec) {
      const auto v0 = detail::ldg_v2<T>(vj, lane);
      ov_r[0] = fir_math::fma_t(a_ov, v0.x, ov_r[0]);
      ov_r[1] = fir_math::fma_t(a_ov, v0.y, ov_r[1]);
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v)
          ov_r[k] = fir_math::fma_t(a_ov, detail::ldg_t(vj + c), ov_r[k]);
      }
    }
  }

  T* ov_dst = out_val + bi * d_a + h_dv;
  if constexpr (ExactV64Vec) {
    detail::stg_v2<T>(ov_dst, lane, ov_r[0], ov_r[1]);
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v)
        ov_dst[c] = ov_r[k];
    }
  }

  // Pass 3: Quotient-rule Jacobians & Laplacian (4-neighbor 8-lane subwarps, `Vec2` V/out!)
  T gZ_self_0 = a_ii * dl_ii_0;
  T gZ_self_1 = a_ii * dl_ii_1;
  T gZ_self_2 = a_ii * dl_ii_2;
  const T lw_ii_div_z = a_ii * (lap_l_ii + gl2_ii);
  T L_Z = lw_ii_div_z;

  T dself_r[3][kVChunks];
  T ol_r[kVChunks];
  if constexpr (ExactV64Vec) {
    const auto v2 = detail::ldg_v2<T>(vv_bh + i * d_a, lane);
    const auto g02 = detail::ldg_v2<T>(vg0_bh + i * d_a, lane);
    const auto g12 = detail::ldg_v2<T>(vg1_bh + i * d_a, lane);
    const auto g22 = detail::ldg_v2<T>(vg2_bh + i * d_a, lane);
    const auto l2 = detail::ldg_v2<T>(vl_bh + i * d_a, lane);
    const T dvc0 = v2.x - ov_r[0], dvc1 = v2.y - ov_r[1];
    dself_r[0][0] = fir_math::fma_t(gZ_self_0, dvc0, a_ii * g02.x);
    dself_r[0][1] = fir_math::fma_t(gZ_self_0, dvc1, a_ii * g02.y);
    dself_r[1][0] = fir_math::fma_t(gZ_self_1, dvc0, a_ii * g12.x);
    dself_r[1][1] = fir_math::fma_t(gZ_self_1, dvc1, a_ii * g12.y);
    dself_r[2][0] = fir_math::fma_t(gZ_self_2, dvc0, a_ii * g22.x);
    dself_r[2][1] = fir_math::fma_t(gZ_self_2, dvc1, a_ii * g22.y);
    ol_r[0] = lw_ii_div_z * v2.x + T(2) * (gZ_self_0 * g02.x + gZ_self_1 * g12.x + gZ_self_2 * g22.x) + a_ii * l2.x;
    ol_r[1] = lw_ii_div_z * v2.y + T(2) * (gZ_self_0 * g02.y + gZ_self_1 * g12.y + gZ_self_2 * g22.y) + a_ii * l2.y;
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v) {
        const T vc = detail::ldg_t(vv_bh + i * d_a + c);
        const T dv0 = detail::ldg_t(vg0_bh + i * d_a + c);
        const T dv1 = detail::ldg_t(vg1_bh + i * d_a + c);
        const T dv2 = detail::ldg_t(vg2_bh + i * d_a + c);
        const T lv = detail::ldg_t(vl_bh + i * d_a + c);
        const T dvc = vc - ov_r[k];
        dself_r[0][k] = fir_math::fma_t(gZ_self_0, dvc, a_ii * dv0);
        dself_r[1][k] = fir_math::fma_t(gZ_self_1, dvc, a_ii * dv1);
        dself_r[2][k] = fir_math::fma_t(gZ_self_2, dvc, a_ii * dv2);
        ol_r[k] = lw_ii_div_z * vc + T(2) * (gZ_self_0 * dv0 + gZ_self_1 * dv1 + gZ_self_2 * dv2) + a_ii * lv;
      } else {
        dself_r[0][k] = dself_r[1][k] = dself_r[2][k] = ol_r[k] = T(0);
      }
    }
  }
  (void)v_off;

  for (int s0 = 0; s0 < deg; s0 += 4) {
    const int s = s0 + sg;
    const bool valid_s = (s < deg);
    int j_sg = 0;
    T dq0 = T(0), dq1 = T(0), dq2 = T(0);
    T dk0 = T(0), dk1 = T(0), dk2 = T(0);
    T lap_l = T(0), dot_qk = T(0);

    if (valid_s) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_sg = (s < n_cached) ? s_j[s] : ee_col_idx[p];
      const std::size_t u_sg = ee_edge_to_upair[p];
      s_cb_c[lane] = detail::ldg_t(c_8p_u + u_sg * 8 + static_cast<std::size_t>(sr));
      s_cb_b[lane] = detail::ldg_t(b_8p_u + (u_sg * 8 + static_cast<std::size_t>(sr)) * B_stride + B_col0 + h);
      if (ExactQk8 || sr < d_qk) {
        const std::size_t kj_row = static_cast<std::size_t>(j_sg) * d_qk_all + sr;
        const T kv = detail::ldg_t(kv_bh + kj_row);
        const T k0 = detail::ldg_t(kg0_bh + kj_row);
        const T k1 = detail::ldg_t(kg1_bh + kj_row);
        const T k2 = detail::ldg_t(kg2_bh + kj_row);
        const T kl = detail::ldg_t(kl_bh + kj_row);
        dq0 = s_qg0[sr] * kv;
        dq1 = s_qg1[sr] * kv;
        dq2 = s_qg2[sr] * kv;
        dk0 = q_sr * k0;
        dk1 = q_sr * k1;
        dk2 = q_sr * k2;
        lap_l = fir_math::fma_t(s_ql[sr], kv, q_sr * kl);
        if (s0 >= n_cached)
          dot_qk = q_sr * kv;
      }
    }

    dq0 = detail::subwarp8_sum<T>(dq0);
    dq1 = detail::subwarp8_sum<T>(dq1);
    dq2 = detail::subwarp8_sum<T>(dq2);
    dk0 = detail::subwarp8_sum<T>(dk0);
    dk1 = detail::subwarp8_sum<T>(dk1);
    dk2 = detail::subwarp8_sum<T>(dk2);
    lap_l = detail::subwarp8_sum<T>(lap_l);
    if (s0 >= n_cached)
      dot_qk = detail::subwarp8_sum<T>(dot_qk);

    const int sb = sg << 3;
    __syncwarp();
    if (sr == 0 && valid_s) {
      const T* c8 = s_cb_c + sb;
      const T* b8 = s_cb_b + sb;
      const bool swap_ab = (i > static_cast<std::size_t>(j_sg));
      const int off_i = swap_ab ? 4 : 1;
      const int off_j = swap_ab ? 1 : 4;
      const T cgi0 = c8[off_i + 0], cgi1 = c8[off_i + 1], cgi2 = c8[off_i + 2];
      const T cgj0 = c8[off_j + 0], cgj1 = c8[off_j + 1], cgj2 = c8[off_j + 2];
      const T bgi0 = b8[off_i + 0], bgi1 = b8[off_i + 1], bgi2 = b8[off_i + 2];
      const T bgj0 = b8[off_j + 0], bgj1 = b8[off_j + 1], bgj2 = b8[off_j + 2];
      const T clap = c8[7];
      const T blap = b8[7];

      dq0 += bgi0;
      dq1 += bgi1;
      dq2 += bgi2;
      dk0 += bgj0;
      dk1 += bgj1;
      dk2 += bgj2;
      lap_l += blap;

      T edivz = T(0), a_t = T(0);
      if (s < n_cached) {
        edivz = s_edivz[s];
        a_t = s_a[s];
      } else {
        edivz = detail::fast_exp_t<T>((dot_qk + b8[0]) - m_i) * inv_Z;
        a_t = c8[0] * edivz;
      }

      const T gl2 = dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dk0 * dk0 + dk1 * dk1 + dk2 * dk2;
      const T cross_cl = cgi0 * dq0 + cgi1 * dq1 + cgi2 * dq2 + cgj0 * dk0 + cgj1 * dk1 + cgj2 * dk2;

      T* dst_sc = s_nb_sc + sg * 8;
      dst_sc[0] = a_t;
      dst_sc[1] = fir_math::fma_t(cgi0, edivz, a_t * dq0);
      dst_sc[2] = fir_math::fma_t(cgi1, edivz, a_t * dq1);
      dst_sc[3] = fir_math::fma_t(cgi2, edivz, a_t * dq2);
      dst_sc[4] = fir_math::fma_t(cgj0, edivz, a_t * dk0);
      dst_sc[5] = fir_math::fma_t(cgj1, edivz, a_t * dk1);
      dst_sc[6] = fir_math::fma_t(cgj2, edivz, a_t * dk2);
      dst_sc[7] = clap * edivz + T(2) * edivz * cross_cl + a_t * (lap_l + gl2);
    }
    __syncwarp();

    const int n_chunk = (deg - s0 < 4) ? (deg - s0) : 4;
    for (int t = 0; t < n_chunk; ++t) {
      const std::size_t p_cur = p0 + static_cast<std::size_t>(s0 + t);
      const int jc = __shfl_sync(fir_math::kFullMask, j_sg, t << 3);
      const T* sc = s_nb_sc + t * 8;
      const T ac = sc[0];
      const T dw0 = sc[1], dw1 = sc[2], dw2 = sc[3];
      const T gz0 = sc[4], gz1 = sc[5], gz2 = sc[6];
      const T lwz = sc[7];

      gZ_self_0 += dw0;
      gZ_self_1 += dw1;
      gZ_self_2 += dw2;
      L_Z += lwz;

      const std::size_t vj_row = static_cast<std::size_t>(jc) * d_a;
      const std::size_t s_nb = bn + p_cur;
      T* de_0 = out_jac + (s_nb * 3 + 0) * d_a + h_dv;
      T* de_1 = out_jac + (s_nb * 3 + 1) * d_a + h_dv;
      T* de_2 = out_jac + (s_nb * 3 + 2) * d_a + h_dv;

      if constexpr (ExactV64Vec) {
        const auto v2 = detail::ldg_v2<T>(vv_bh + vj_row, lane);
        const auto g02 = detail::ldg_v2<T>(vg0_bh + vj_row, lane);
        const auto g12 = detail::ldg_v2<T>(vg1_bh + vj_row, lane);
        const auto g22 = detail::ldg_v2<T>(vg2_bh + vj_row, lane);
        const auto l2 = detail::ldg_v2<T>(vl_bh + vj_row, lane);
        const T dvc0 = v2.x - ov_r[0], dvc1 = v2.y - ov_r[1];

        const T doe0x = fir_math::fma_t(gz0, dvc0, ac * g02.x);
        const T doe0y = fir_math::fma_t(gz0, dvc1, ac * g02.y);
        const T doe1x = fir_math::fma_t(gz1, dvc0, ac * g12.x);
        const T doe1y = fir_math::fma_t(gz1, dvc1, ac * g12.y);
        const T doe2x = fir_math::fma_t(gz2, dvc0, ac * g22.x);
        const T doe2y = fir_math::fma_t(gz2, dvc1, ac * g22.y);
        detail::stg_v2<T>(de_0, lane, doe0x, doe0y);
        detail::stg_v2<T>(de_1, lane, doe1x, doe1y);
        detail::stg_v2<T>(de_2, lane, doe2x, doe2y);

        dself_r[0][0] = fir_math::fma_t(dw0, dvc0, dself_r[0][0]);
        dself_r[0][1] = fir_math::fma_t(dw0, dvc1, dself_r[0][1]);
        dself_r[1][0] = fir_math::fma_t(dw1, dvc0, dself_r[1][0]);
        dself_r[1][1] = fir_math::fma_t(dw1, dvc1, dself_r[1][1]);
        dself_r[2][0] = fir_math::fma_t(dw2, dvc0, dself_r[2][0]);
        dself_r[2][1] = fir_math::fma_t(dw2, dvc1, dself_r[2][1]);

        ol_r[0] +=
            lwz * v2.x + ac * l2.x + T(2) * (gz0 * (g02.x - doe0x) + gz1 * (g12.x - doe1x) + gz2 * (g22.x - doe2x));
        ol_r[1] +=
            lwz * v2.y + ac * l2.y + T(2) * (gz0 * (g02.y - doe0y) + gz1 * (g12.y - doe1y) + gz2 * (g22.y - doe2y));
      } else {
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const std::size_t c = static_cast<std::size_t>(lane + k * 32);
          if (c < d_v) {
            const T vc = detail::ldg_t(vv_bh + vj_row + c);
            const T dv0 = detail::ldg_t(vg0_bh + vj_row + c);
            const T dv1 = detail::ldg_t(vg1_bh + vj_row + c);
            const T dv2 = detail::ldg_t(vg2_bh + vj_row + c);
            const T lv = detail::ldg_t(vl_bh + vj_row + c);
            const T dvc = vc - ov_r[k];

            const T doe0 = fir_math::fma_t(gz0, dvc, ac * dv0);
            const T doe1 = fir_math::fma_t(gz1, dvc, ac * dv1);
            const T doe2 = fir_math::fma_t(gz2, dvc, ac * dv2);
            de_0[c] = doe0;
            de_1[c] = doe1;
            de_2[c] = doe2;

            dself_r[0][k] = fir_math::fma_t(dw0, dvc, dself_r[0][k]);
            dself_r[1][k] = fir_math::fma_t(dw1, dvc, dself_r[1][k]);
            dself_r[2][k] = fir_math::fma_t(dw2, dvc, dself_r[2][k]);

            ol_r[k] += lwz * vc + ac * lv + T(2) * (gz0 * (dv0 - doe0) + gz1 * (dv1 - doe1) + gz2 * (dv2 - doe2));
          }
        }
      }
    }
    __syncwarp();
  }

  // Finalize self-slot & Laplacian (ONE global write!)
  T* ol_dst = out_lap + bi * d_a + h_dv;
  T* dself_0 = out_jac + (bi * 3 + 0) * d_a + h_dv;
  T* dself_1 = out_jac + (bi * 3 + 1) * d_a + h_dv;
  T* dself_2 = out_jac + (bi * 3 + 2) * d_a + h_dv;

  if constexpr (ExactV64Vec) {
    detail::stg_v2<T>(dself_0, lane, dself_r[0][0], dself_r[0][1]);
    detail::stg_v2<T>(dself_1, lane, dself_r[1][0], dself_r[1][1]);
    detail::stg_v2<T>(dself_2, lane, dself_r[2][0], dself_r[2][1]);
    const T ol0 = ol_r[0] - L_Z * ov_r[0] -
                  T(2) * (gZ_self_0 * dself_r[0][0] + gZ_self_1 * dself_r[1][0] + gZ_self_2 * dself_r[2][0]);
    const T ol1 = ol_r[1] - L_Z * ov_r[1] -
                  T(2) * (gZ_self_0 * dself_r[0][1] + gZ_self_1 * dself_r[1][1] + gZ_self_2 * dself_r[2][1]);
    detail::stg_v2<T>(ol_dst, lane, ol0, ol1);
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v) {
        const T ds0 = dself_r[0][k];
        const T ds1 = dself_r[1][k];
        const T ds2 = dself_r[2][k];
        dself_0[c] = ds0;
        dself_1[c] = ds1;
        dself_2[c] = ds2;
        ol_dst[c] = ol_r[k] - L_Z * ov_r[k] - T(2) * (gZ_self_0 * ds0 + gZ_self_1 * ds1 + gZ_self_2 * ds2);
      }
    }
  }
}

// General `attn_l0` Jet fallback (`d_qk > 8 || d_v > 64`): native `T`, 1x `Q.K+b+exp` cached in SMEM!
template <typename T>
__global__ void fir_attn_l0_jet_csr_general_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t H,
                                                   std::size_t d_qk,
                                                   std::size_t d_v,
                                                   std::size_t B_stride,
                                                   std::size_t B_col0,
                                                   std::size_t cap_deg,
                                                   const std::size_t* __restrict__ ee_row_ptr,
                                                   const int* __restrict__ ee_col_idx,
                                                   const std::size_t* __restrict__ ee_edge_to_upair,
                                                   ConstDeviceJetView<T> Q_5p,
                                                   ConstDeviceJetView<T> K_5p,
                                                   ConstDeviceJetView<T> V_5p,
                                                   const T* __restrict__ c_8p_u,
                                                   const T* __restrict__ b_8p_u,
                                                   T* __restrict__ out_val,
                                                   T* __restrict__ out_lap,
                                                   T* __restrict__ out_jac,
                                                   T* __restrict__ alpha_self_out,
                                                   T* __restrict__ alpha_edge_out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * H)
    return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;
  const std::size_t q_off = i * d_qk_all + h * d_qk;
  const std::size_t v_off = i * d_a + h * d_v;

  extern __shared__ unsigned char smem_raw[];
  T* s_edivz = reinterpret_cast<T*>(smem_raw) + static_cast<std::size_t>(wid) * (2 * cap_deg);
  T* s_a = s_edivz + cap_deg;

  const T* qi_v = Q_5p.val_ptr(b) + q_off;
  const T* qi_g0 = Q_5p.grad_ptr(b, 0) + q_off;
  const T* qi_g1 = Q_5p.grad_ptr(b, 1) + q_off;
  const T* qi_g2 = Q_5p.grad_ptr(b, 2) + q_off;
  const T* qi_l = Q_5p.lap_ptr(b) + q_off;
  const T* ki_v = K_5p.val_ptr(b) + q_off;
  const T* ki_g0 = K_5p.grad_ptr(b, 0) + q_off;
  const T* ki_g1 = K_5p.grad_ptr(b, 1) + q_off;
  const T* ki_g2 = K_5p.grad_ptr(b, 2) + q_off;
  const T* ki_l = K_5p.lap_ptr(b) + q_off;
  const T* vi_v = V_5p.val_ptr(b) + v_off;
  const T* vi_g0 = V_5p.grad_ptr(b, 0) + v_off;
  const T* vi_g1 = V_5p.grad_ptr(b, 1) + v_off;
  const T* vi_g2 = V_5p.grad_ptr(b, 2) + v_off;
  const T* vi_l = V_5p.lap_ptr(b) + v_off;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const int deg = static_cast<int>(p1 - p0);
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);

  T ell_ii = T(0), dl_ii_0 = T(0), dl_ii_1 = T(0), dl_ii_2 = T(0), lap_l_ii = T(0);
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    const T qv = qi_v[r], q0 = qi_g0[r], q1 = qi_g1[r], q2 = qi_g2[r], ql = qi_l[r];
    const T kv = ki_v[r], k0 = ki_g0[r], k1 = ki_g1[r], k2 = ki_g2[r], kl = ki_l[r];
    ell_ii = fir_math::fma_t(qv, kv, ell_ii);
    dl_ii_0 += q0 * kv + qv * k0;
    dl_ii_1 += q1 * kv + qv * k1;
    dl_ii_2 += q2 * kv + qv * k2;
    lap_l_ii += ql * kv + qv * kl + T(2) * (q0 * k0 + q1 * k1 + q2 * k2);
  }
  ell_ii = fir_math::warp_sum<T>(ell_ii);
  dl_ii_0 = fir_math::warp_sum<T>(dl_ii_0);
  dl_ii_1 = fir_math::warp_sum<T>(dl_ii_1);
  dl_ii_2 = fir_math::warp_sum<T>(dl_ii_2);
  lap_l_ii = fir_math::warp_sum<T>(lap_l_ii);
  const T gl2_ii = dl_ii_0 * dl_ii_0 + dl_ii_1 * dl_ii_1 + dl_ii_2 * dl_ii_2;

  T max_loc = (lane == 0) ? ell_ii : fir_math::neg_inf_t<T>();
  for (int s = 0; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(qi_v[r], kj_v[r], dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    if (lane == 0) {
      const T ell = dot + b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h];
      if (ell > max_loc)
        max_loc = ell;
      if (s < n_cached) {
        s_edivz[s] = ell;
        s_a[s] = c_8p_u[u * 8 + 0];
      }
    }
  }
  const T m_i = __shfl_sync(fir_math::kFullMask, max_loc, 0);
  __syncwarp();

  const T w_ii = fir_math::exp_t(ell_ii - m_i);
  T z_loc = (lane == 0) ? w_ii : T(0);
  for (int s = lane; s < n_cached; s += 32) {
    const T e_s = fir_math::exp_t(s_edivz[s] - m_i);
    const T w_s = s_a[s] * e_s;
    s_edivz[s] = e_s;
    s_a[s] = w_s;
    z_loc += w_s;
  }
  for (int s = n_cached; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(qi_v[r], kj_v[r], dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    if (lane == 0) {
      z_loc += c_8p_u[u * 8 + 0] * fir_math::exp_t((dot + b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]) - m_i);
    }
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);
  const T a_ii = w_ii * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr)
    alpha_self_out[bi * H + h] = a_ii;
  for (int s = lane; s < n_cached; s += 32) {
    s_edivz[s] *= inv_Z;
    const T a_s = s_a[s] * inv_Z;
    s_a[s] = a_s;
    if (alpha_edge_out != nullptr)
      alpha_edge_out[(p0 + static_cast<std::size_t>(s)) * H + h] = a_s;
  }
  __syncwarp();

  T* ov_dst = out_val + bi * d_a + h * d_v;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    T acc = a_ii * vi_v[c];
    for (int s = 0; s < n_cached; ++s) {
      const std::size_t j = static_cast<std::size_t>(ee_col_idx[p0 + static_cast<std::size_t>(s)]);
      acc = fir_math::fma_t(s_a[s], V_5p.val_ptr(b)[j * d_a + h * d_v + c], acc);
    }
    ov_dst[c] = acc;
  }
  for (int s = n_cached; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(qi_v[r], kj_v[r], dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    const T a_s =
        (c_8p_u[u * 8 + 0] * fir_math::exp_t((dot + b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]) - m_i)) * inv_Z;
    if (lane == 0 && alpha_edge_out != nullptr)
      alpha_edge_out[p * H + h] = a_s;
    const T* vj_v = V_5p.val_ptr(b) + j * d_a + h * d_v;
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      ov_dst[c] = fir_math::fma_t(a_s, vj_v[c], ov_dst[c]);
    }
  }
  __syncwarp();

  T gZ_self_0 = a_ii * dl_ii_0, gZ_self_1 = a_ii * dl_ii_1, gZ_self_2 = a_ii * dl_ii_2;
  const T lw_ii_div_z = a_ii * (lap_l_ii + gl2_ii);
  T L_Z = lw_ii_div_z;

  T* ol_dst = out_lap + bi * d_a + h * d_v;
  T* dself_0 = out_jac + (bi * 3 + 0) * d_a + h * d_v;
  T* dself_1 = out_jac + (bi * 3 + 1) * d_a + h * d_v;
  T* dself_2 = out_jac + (bi * 3 + 2) * d_a + h * d_v;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const T oc = ov_dst[c], vc = vi_v[c], dvc = vc - oc;
    const T dv0 = vi_g0[c], dv1 = vi_g1[c], dv2 = vi_g2[c], lv = vi_l[c];
    dself_0[c] = fir_math::fma_t(gZ_self_0, dvc, a_ii * dv0);
    dself_1[c] = fir_math::fma_t(gZ_self_1, dvc, a_ii * dv1);
    dself_2[c] = fir_math::fma_t(gZ_self_2, dvc, a_ii * dv2);
    ol_dst[c] = lw_ii_div_z * vc + T(2) * (gZ_self_0 * dv0 + gZ_self_1 * dv1 + gZ_self_2 * dv2) + a_ii * lv;
  }

  for (int s = 0; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const bool swap_ab = (i > j);
    const std::size_t off_i = swap_ab ? 4 : 1;
    const std::size_t off_j = swap_ab ? 1 : 4;

    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    const T* kj_g0 = K_5p.grad_ptr(b, 0) + j * d_qk_all + h * d_qk;
    const T* kj_g1 = K_5p.grad_ptr(b, 1) + j * d_qk_all + h * d_qk;
    const T* kj_g2 = K_5p.grad_ptr(b, 2) + j * d_qk_all + h * d_qk;
    const T* kj_l = K_5p.lap_ptr(b) + j * d_qk_all + h * d_qk;

    T dot = T(0), dq0 = T(0), dq1 = T(0), dq2 = T(0);
    T dk0 = T(0), dk1 = T(0), dk2 = T(0), lap_l = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      const T qv = qi_v[r], kv = kj_v[r];
      if (s >= n_cached)
        dot = fir_math::fma_t(qv, kv, dot);
      dq0 = fir_math::fma_t(qi_g0[r], kv, dq0);
      dq1 = fir_math::fma_t(qi_g1[r], kv, dq1);
      dq2 = fir_math::fma_t(qi_g2[r], kv, dq2);
      dk0 = fir_math::fma_t(qv, kj_g0[r], dk0);
      dk1 = fir_math::fma_t(qv, kj_g1[r], dk1);
      dk2 = fir_math::fma_t(qv, kj_g2[r], dk2);
      lap_l += qi_l[r] * kv + qv * kj_l[r];
    }
    if (s >= n_cached)
      dot = fir_math::warp_sum<T>(dot);
    dq0 = fir_math::warp_sum<T>(dq0) + b_8p_u[(u * 8 + off_i + 0) * B_stride + B_col0 + h];
    dq1 = fir_math::warp_sum<T>(dq1) + b_8p_u[(u * 8 + off_i + 1) * B_stride + B_col0 + h];
    dq2 = fir_math::warp_sum<T>(dq2) + b_8p_u[(u * 8 + off_i + 2) * B_stride + B_col0 + h];
    dk0 = fir_math::warp_sum<T>(dk0) + b_8p_u[(u * 8 + off_j + 0) * B_stride + B_col0 + h];
    dk1 = fir_math::warp_sum<T>(dk1) + b_8p_u[(u * 8 + off_j + 1) * B_stride + B_col0 + h];
    dk2 = fir_math::warp_sum<T>(dk2) + b_8p_u[(u * 8 + off_j + 2) * B_stride + B_col0 + h];
    lap_l = fir_math::warp_sum<T>(lap_l) + b_8p_u[(u * 8 + 7) * B_stride + B_col0 + h];

    T edivz = T(0), ac = T(0);
    if (s < n_cached) {
      edivz = s_edivz[s];
      ac = s_a[s];
    } else {
      const T bv = b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h];
      edivz = fir_math::exp_t((dot + bv) - m_i) * inv_Z;
      ac = c_8p_u[u * 8 + 0] * edivz;
    }

    const T cgi0 = c_8p_u[u * 8 + off_i + 0], cgi1 = c_8p_u[u * 8 + off_i + 1], cgi2 = c_8p_u[u * 8 + off_i + 2];
    const T cgj0 = c_8p_u[u * 8 + off_j + 0], cgj1 = c_8p_u[u * 8 + off_j + 1], cgj2 = c_8p_u[u * 8 + off_j + 2];
    const T clap = c_8p_u[u * 8 + 7];

    const T dw0 = cgi0 * edivz + ac * dq0, dw1 = cgi1 * edivz + ac * dq1, dw2 = cgi2 * edivz + ac * dq2;
    const T gz0 = cgj0 * edivz + ac * dk0, gz1 = cgj1 * edivz + ac * dk1, gz2 = cgj2 * edivz + ac * dk2;
    const T gl2 = dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dk0 * dk0 + dk1 * dk1 + dk2 * dk2;
    const T cross_cl = cgi0 * dq0 + cgi1 * dq1 + cgi2 * dq2 + cgj0 * dk0 + cgj1 * dk1 + cgj2 * dk2;
    const T lwz = clap * edivz + T(2) * edivz * cross_cl + ac * (lap_l + gl2);

    gZ_self_0 += dw0;
    gZ_self_1 += dw1;
    gZ_self_2 += dw2;
    L_Z += lwz;

    const std::size_t vj_off = j * d_a + h * d_v;
    const T* vj_v = V_5p.val_ptr(b) + vj_off;
    const T* vj_g0 = V_5p.grad_ptr(b, 0) + vj_off;
    const T* vj_g1 = V_5p.grad_ptr(b, 1) + vj_off;
    const T* vj_g2 = V_5p.grad_ptr(b, 2) + vj_off;
    const T* vj_l = V_5p.lap_ptr(b) + vj_off;
    const std::size_t s_nb = bn + p;
    T* de_0 = out_jac + (s_nb * 3 + 0) * d_a + h * d_v;
    T* de_1 = out_jac + (s_nb * 3 + 1) * d_a + h * d_v;
    T* de_2 = out_jac + (s_nb * 3 + 2) * d_a + h * d_v;

    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      const T vc = vj_v[c], dvc = vc - ov_dst[c];
      const T dv0 = vj_g0[c], dv1 = vj_g1[c], dv2 = vj_g2[c], lv = vj_l[c];
      const T doe0 = gz0 * dvc + ac * dv0;
      const T doe1 = gz1 * dvc + ac * dv1;
      const T doe2 = gz2 * dvc + ac * dv2;
      de_0[c] = doe0;
      de_1[c] = doe1;
      de_2[c] = doe2;
      dself_0[c] += dw0 * dvc;
      dself_1[c] += dw1 * dvc;
      dself_2[c] += dw2 * dvc;
      ol_dst[c] += lwz * vc + ac * lv + T(2) * (gz0 * (dv0 - doe0) + gz1 * (dv1 - doe1) + gz2 * (dv2 - doe2));
    }
  }

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    ol_dst[c] =
        ol_dst[c] - L_Z * ov_dst[c] - T(2) * (gZ_self_0 * dself_0[c] + gZ_self_1 * dself_1[c] + gZ_self_2 * dself_2[c]);
  }
}

// -----------------------------------------------------------------------------
// Specialization 2 (Factored `dense_step`): Fast path (`d_qk <= 8 && d_v <= 64`)
// - `(b, h)`-grouped warp order (4x L1 cache reuse on `K_5p`/`V_5p`!)
// - 32-neighbor prefetch + `fast_exp_t<T>` + SMEM `s_j/s_edivz/s_a` cache
// - `Vec2` (`float2`/`double2`) loads/stores on `V_5p`/`a_sparse` for exact `d_v == 64` (2x fewer LSU ops!)
// - Register-slimmed staged Pass 4b + direct SMEM `s_nb_sc` reads -> 3 CTAs/SM in FP64 (+50% occ!)
// -----------------------------------------------------------------------------
template <typename T, int kVChunks, bool ExactQk8, bool ExactV64Vec = false>
__global__ __launch_bounds__(
    128,
    std::is_same_v<T, float>
        ? ((ExactQk8 || !ExactV64Vec) ? 4 : 3)
        : (kVChunks == 1 ? 3
                         : 2)) void fir_dense_attn_jet_csr_fast_kernel(std::size_t B_c,
                                                                       std::size_t ne,
                                                                       std::size_t H,
                                                                       std::size_t runtime_d_qk,
                                                                       std::size_t d_v,
                                                                       std::size_t B_stride,
                                                                       std::size_t B_col0,
                                                                       std::size_t cap_deg,
                                                                       const std::size_t* __restrict__ ee_row_ptr,
                                                                       const int* __restrict__ ee_col_idx,
                                                                       const std::size_t* __restrict__ ee_edge_to_upair,
                                                                       const T* __restrict__ Q_val,
                                                                       const T* __restrict__ Q_lap,
                                                                       const T* __restrict__ Q_jac,
                                                                       ConstDeviceJetView<T> K_5p,
                                                                       ConstDeviceJetView<T> V_5p,
                                                                       const T* __restrict__ c_8p_u,
                                                                       const T* __restrict__ b_8p_u,
                                                                       T* __restrict__ a_val_inout,
                                                                       T* __restrict__ a_lap_inout,
                                                                       T* __restrict__ a_jac_inout,
                                                                       T* __restrict__ alpha_self_out,
                                                                       T* __restrict__ alpha_edge_out) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int sg = lane >> 3;  // 0..3
  const int sr = lane & 7;   // 0..7
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * H)
    return;

  const int d_qk = ExactQk8 ? 8 : static_cast<int>(runtime_d_qk);
  const std::size_t bh = warp_id / ne;
  const std::size_t i = warp_id % ne;
  const std::size_t b = bh / H;
  const std::size_t h = bh % H;
  const std::size_t bi = b * ne + i;
  const std::size_t d_qk_all = H * static_cast<std::size_t>(d_qk);
  const std::size_t h_dqk = h * static_cast<std::size_t>(d_qk);
  const std::size_t d_a = H * d_v;
  const std::size_t h_dv = h * d_v;

  // Per-warp SMEM: `(236 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int)` (<= 28.0 KB/CTA @ cap_deg=256 FP64)
  extern __shared__ unsigned char smem_raw[];
  const std::size_t per_warp_bytes = ((236 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
  unsigned char* w_raw = smem_raw + static_cast<std::size_t>(wid) * per_warp_bytes;
  T* s_qv = reinterpret_cast<T*>(w_raw);  // [8]
  T* s_ql = s_qv + 8;                     // [8]
  T* s_qg0 = s_ql + 8;                    // [8]
  T* s_qg1 = s_qg0 + 8;                   // [8]
  T* s_qg2 = s_qg1 + 8;                   // [8]
  T* s_kbar = s_qg2 + 8;                  // [8]
  T* s_Gcov = s_kbar + 8;                 // [64]
  T* s_nb_sc = s_Gcov + 64;               // [4 * 14 = 56]
  T* s_dqi_kb = s_nb_sc + 56;             // [4]
  T* s_cb_c = s_dqi_kb + 4;               // [32]
  T* s_cb_b = s_cb_c + 32;                // [32]
  T* s_edivz = s_cb_b + 32;               // [cap_deg]
  T* s_a = s_edivz + cap_deg;             // [cap_deg]
  int* s_j = reinterpret_cast<int*>(s_a + cap_deg);

  const T* kv_bh = K_5p.val_ptr(b) + h_dqk;
  const T* vv_bh = V_5p.val_ptr(b) + h_dv;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const int deg = static_cast<int>(p1 - p0);
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);

  // Pass 0: load `qi` into SMEM + self logit `ell_ii`
  T ell_ii_l = T(0);
  T ki_lane = T(0);
  if (lane < 8) {
    if (ExactQk8 || lane < d_qk) {
      const T qv = detail::ldg_t(Q_val + bi * d_qk_all + h_dqk + lane);
      s_qv[lane] = qv;
      s_ql[lane] = detail::ldg_t(Q_lap + bi * d_qk_all + h_dqk + lane);
      s_qg0[lane] = detail::ldg_t(Q_jac + (bi * 3 + 0) * d_qk_all + h_dqk + lane);
      s_qg1[lane] = detail::ldg_t(Q_jac + (bi * 3 + 1) * d_qk_all + h_dqk + lane);
      s_qg2[lane] = detail::ldg_t(Q_jac + (bi * 3 + 2) * d_qk_all + h_dqk + lane);
      ki_lane = detail::ldg_t(kv_bh + i * d_qk_all + lane);
      ell_ii_l = qv * ki_lane;
    } else {
      s_qv[lane] = T(0);
      s_ql[lane] = T(0);
      s_qg0[lane] = T(0);
      s_qg1[lane] = T(0);
      s_qg2[lane] = T(0);
    }
  }
  const T ell_ii = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(ell_ii_l), 0);
  __syncwarp();

  const T q_sr = s_qv[sr];

  // Pass 1: 32-neighbor parallel prefetch of `(j, bv, cv)` + 4-nbr subwarp `Q.K` -> `m_i`
  T max_loc = (lane == 0) ? ell_ii : fir_math::neg_inf_t<T>();
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = 0;
    T b_t = T(0), c_t = T(0);
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_t = ee_col_idx[p];
      const std::size_t u = ee_edge_to_upair[p];
      b_t = detail::ldg_t(b_8p_u + (u * 8 + 0) * B_stride + B_col0 + h);
      c_t = detail::ldg_t(c_8p_u + u * 8 + 0);
      if (s < n_cached) {
        s_j[s] = j_t;
        s_a[s] = c_t;
      }
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t0 = 0; t0 < n_chunk; t0 += 4) {
      const int t_sg = t0 + sg;
      const bool valid_t = (t_sg < n_chunk);
      const int t_cl = valid_t ? t_sg : 0;
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t_cl);
      const T bc = __shfl_sync(fir_math::kFullMask, b_t, t_cl);
      T dot = T(0);
      if (valid_t && (ExactQk8 || sr < d_qk)) {
        dot = q_sr * detail::ldg_t(kv_bh + static_cast<std::size_t>(jc) * d_qk_all + sr);
      }
      dot = detail::subwarp8_sum<T>(dot);
      if (sr == 0 && valid_t) {
        const T ell = dot + bc;
        if (ell > max_loc)
          max_loc = ell;
        const int s_cur = s0 + t_sg;
        if (s_cur < n_cached)
          s_edivz[s_cur] = ell;
      }
    }
  }
  const T m_i = fir_math::warp_max<T>(max_loc);
  __syncwarp();

  // Pass 1b: 1x `fast_exp_t` over cached neighbors -> `inv_Z`, `s_edivz[s] = e_s/Z`, `s_a[s] = a_s`
  const T w_ii = detail::fast_exp_t<T>(ell_ii - m_i);
  T z_loc = (lane == 0) ? w_ii : T(0);
  for (int s = lane; s < n_cached; s += 32) {
    const T e_s = detail::fast_exp_t<T>(s_edivz[s] - m_i);
    const T w_s = s_a[s] * e_s;
    s_edivz[s] = e_s;
    s_a[s] = w_s;
    z_loc += w_s;
  }
  if (deg > n_cached) {
    for (int s0 = n_cached; s0 < deg; s0 += 4) {
      const int s = s0 + sg;
      const bool valid_s = (s < deg);
      T dot = T(0);
      std::size_t u_s = 0;
      if (valid_s) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
        u_s = ee_edge_to_upair[p];
        if (ExactQk8 || sr < d_qk) {
          dot = q_sr * detail::ldg_t(kv_bh + j * d_qk_all + sr);
        }
      }
      dot = detail::subwarp8_sum<T>(dot);
      if (sr == 0 && valid_s) {
        const T bv = detail::ldg_t(b_8p_u + (u_s * 8 + 0) * B_stride + B_col0 + h);
        const T cv = detail::ldg_t(c_8p_u + u_s * 8 + 0);
        z_loc += cv * detail::fast_exp_t<T>((dot + bv) - m_i);
      }
    }
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);
  const T a_ii = w_ii * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr) {
    alpha_self_out[bi * H + h] = a_ii;
  }
  for (int s = lane; s < n_cached; s += 32) {
    s_edivz[s] *= inv_Z;
    const T a_s = s_a[s] * inv_Z;
    s_a[s] = a_s;
    if (alpha_edge_out != nullptr)
      alpha_edge_out[(p0 + static_cast<std::size_t>(s)) * H + h] = a_s;
  }
  __syncwarp();

  // Pass 2: Fused single pass for `s_kbar[0..7]`, `oi_r[kVChunks]`, AND `Mcov_r[kVChunks][8]`!
  T kbar_sub = (sg == 0) ? (a_ii * ki_lane) : T(0);
  T oi_r[kVChunks];
  T Mcov_r[kVChunks][8];
  {
    T vi_r[kVChunks];
    if constexpr (ExactV64Vec) {
      const auto vi2 = detail::ldg_v2<T>(vv_bh + i * d_a, lane);
      vi_r[0] = vi2.x;
      vi_r[1] = vi2.y;
      oi_r[0] = a_ii * vi2.x;
      oi_r[1] = a_ii * vi2.y;
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        const T vc = (c < d_v) ? detail::ldg_t(vv_bh + i * d_a + c) : T(0);
        vi_r[k] = vc;
        oi_r[k] = a_ii * vc;
      }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const T akir = a_ii * __shfl_sync(fir_math::kFullMask, ki_lane, r);
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        Mcov_r[k][r] = akir * vi_r[k];
      }
    }
  }

  for (int s0 = 0; s0 < deg; s0 += 4) {
    const int s = s0 + sg;
    const bool valid_s = (s < deg);
    int j_sg = 0;
    T kj_lane = T(0);
    T a_sg = T(0);
    T dot_fb = T(0);
    std::size_t u_sg = 0;
    if (valid_s) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_sg = (s < n_cached) ? s_j[s] : ee_col_idx[p];
      if (ExactQk8 || sr < d_qk) {
        kj_lane = detail::ldg_t(kv_bh + static_cast<std::size_t>(j_sg) * d_qk_all + sr);
      }
      if (s < n_cached) {
        a_sg = s_a[s];
      } else {
        u_sg = ee_edge_to_upair[p];
        dot_fb = q_sr * kj_lane;
      }
    }
    if (s0 >= n_cached) {
      dot_fb = detail::subwarp8_sum<T>(dot_fb);
      if (sr == 0 && valid_s) {
        const T bv = detail::ldg_t(b_8p_u + (u_sg * 8 + 0) * B_stride + B_col0 + h);
        const T cv = detail::ldg_t(c_8p_u + u_sg * 8 + 0);
        a_sg = (cv * detail::fast_exp_t<T>((dot_fb + bv) - m_i)) * inv_Z;
        if (alpha_edge_out != nullptr) {
          alpha_edge_out[(p0 + static_cast<std::size_t>(s)) * H + h] = a_sg;
        }
      }
      a_sg = __shfl_sync(fir_math::kFullMask, a_sg, sg << 3);
    }
    if (valid_s) {
      kbar_sub = fir_math::fma_t(a_sg, kj_lane, kbar_sub);
    }

    const int n_chunk = (deg - s0 < 4) ? (deg - s0) : 4;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_sg, t << 3);
      const T ac = __shfl_sync(fir_math::kFullMask, a_sg, t << 3);
      const T* vj_v = vv_bh + static_cast<std::size_t>(jc) * d_a;
      T vj_r[kVChunks];
      if constexpr (ExactV64Vec) {
        const auto v2 = detail::ldg_v2<T>(vj_v, lane);
        vj_r[0] = v2.x;
        vj_r[1] = v2.y;
        oi_r[0] = fir_math::fma_t(ac, v2.x, oi_r[0]);
        oi_r[1] = fir_math::fma_t(ac, v2.y, oi_r[1]);
      } else {
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const std::size_t c = static_cast<std::size_t>(lane + k * 32);
          const T vc = (c < d_v) ? detail::ldg_t(vj_v + c) : T(0);
          vj_r[k] = vc;
          oi_r[k] = fir_math::fma_t(ac, vc, oi_r[k]);
        }
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const T kr = __shfl_sync(fir_math::kFullMask, kj_lane, (t << 3) | r);
        if (ExactQk8 || r < d_qk) {
          const T ac_kr = ac * kr;
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            Mcov_r[k][r] = fir_math::fma_t(ac_kr, vj_r[k], Mcov_r[k][r]);
          }
        }
      }
    }
  }
  kbar_sub += __shfl_xor_sync(fir_math::kFullMask, kbar_sub, 8);
  kbar_sub += __shfl_xor_sync(fir_math::kFullMask, kbar_sub, 16);
  if (lane < 8) {
    s_kbar[lane] = (ExactQk8 || lane < d_qk) ? kbar_sub : T(0);
  }
  __syncwarp();

#pragma unroll
  for (int r = 0; r < 8; ++r) {
    if (ExactQk8 || r < d_qk) {
      const T kbr = s_kbar[r];
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        Mcov_r[k][r] = fir_math::fma_t(-kbr, oi_r[k], Mcov_r[k][r]);
      }
    }
  }

  // Pass 3: Build `s_Gcov[8, 8]` in 2 registers/lane (ZERO divisions, ZERO SMEM RMW in loop!)
  {
    const int r1_lo = lane >> 3;
    const int r1_hi = 4 + r1_lo;
    const int r2_col = lane & 7;
    T g0_acc = s_qg0[r1_lo] * s_qg0[r2_col] + s_qg1[r1_lo] * s_qg1[r2_col] + s_qg2[r1_lo] * s_qg2[r2_col];
    T g1_acc = s_qg0[r1_hi] * s_qg0[r2_col] + s_qg1[r1_hi] * s_qg1[r2_col] + s_qg2[r1_hi] * s_qg2[r2_col];

    for (std::size_t p = p0; p < p1; ++p) {
      const std::size_t slot = bn + p;
      const T qv_c = (sg < 3 && (ExactQk8 || sr < d_qk))
                         ? detail::ldg_t(Q_jac + (slot * 3 + static_cast<std::size_t>(sg)) * d_qk_all + h_dqk + sr)
                         : T(0);
#pragma unroll
      for (int dc = 0; dc < 3; ++dc) {
        const T a_lo = __shfl_sync(fir_math::kFullMask, qv_c, (dc << 3) | r1_lo);
        const T a_hi = __shfl_sync(fir_math::kFullMask, qv_c, (dc << 3) | r1_hi);
        const T b_r2 = __shfl_sync(fir_math::kFullMask, qv_c, (dc << 3) | r2_col);
        g0_acc = fir_math::fma_t(a_lo, b_r2, g0_acc);
        g1_acc = fir_math::fma_t(a_hi, b_r2, g1_acc);
      }
    }
    s_Gcov[lane] = g0_acc;
    s_Gcov[lane + 32] = g1_acc;
  }
  __syncwarp();

  // Pass 4a: Self-edge (`j = i`) contributions to `L_Z`, `LN_r`, `doself_r`, `rho_sum`
  T L_Z = T(0);
  T rho_sum0 = T(0), rho_sum1 = T(0), rho_sum2 = T(0);
  T LN_r[kVChunks];
  T doself_r[3][kVChunks];
  {
    T bkv_i0 = T(0), bkv_i1 = T(0), bkv_i2 = T(0);
    T dqk_i0 = T(0), dqk_i1 = T(0), dqk_i2 = T(0);
    T dqi_kb0 = T(0), dqi_kb1 = T(0), dqi_kb2 = T(0);
    T lap_l_ii = T(0), gk_ii = T(0);
    if (lane < 8 && (ExactQk8 || lane < d_qk)) {
      const T qv = s_qv[lane], ql = s_ql[lane];
      const T q0 = s_qg0[lane], q1 = s_qg1[lane], q2 = s_qg2[lane];
      const T kb = s_kbar[lane];
      const T kv = ki_lane;
      const std::size_t ki_row = i * d_qk_all + lane;
      const T k0 = detail::ldg_t(K_5p.grad_ptr(b, 0) + h_dqk + ki_row);
      const T k1 = detail::ldg_t(K_5p.grad_ptr(b, 1) + h_dqk + ki_row);
      const T k2 = detail::ldg_t(K_5p.grad_ptr(b, 2) + h_dqk + ki_row);
      const T kl = detail::ldg_t(K_5p.lap_ptr(b) + h_dqk + ki_row);
      bkv_i0 = qv * k0;
      bkv_i1 = qv * k1;
      bkv_i2 = qv * k2;
      dqk_i0 = q0 * kv;
      dqk_i1 = q1 * kv;
      dqk_i2 = q2 * kv;
      dqi_kb0 = q0 * kb;
      dqi_kb1 = q1 * kb;
      dqi_kb2 = q2 * kb;
      lap_l_ii = ql * kv + qv * kl + T(2) * (q0 * k0 + q1 * k1 + q2 * k2);
    }
#pragma unroll
    for (int r2 = 0; r2 < 8; ++r2) {
      const T kv_r2 = __shfl_sync(fir_math::kFullMask, ki_lane, r2);
      if (lane < 8 && (ExactQk8 || (lane < d_qk && r2 < d_qk))) {
        gk_ii = fir_math::fma_t(s_Gcov[lane * 8 + r2], kv_r2, gk_ii);
      }
    }
    T kGk_ii = (lane < 8 && (ExactQk8 || lane < d_qk)) ? (ki_lane * gk_ii) : T(0);

    bkv_i0 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(bkv_i0), 0);
    bkv_i1 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(bkv_i1), 0);
    bkv_i2 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(bkv_i2), 0);
    dqk_i0 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dqk_i0), 0);
    dqk_i1 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dqk_i1), 0);
    dqk_i2 = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(dqk_i2), 0);
    dqi_kb0 = detail::subwarp8_sum<T>(dqi_kb0);
    dqi_kb1 = detail::subwarp8_sum<T>(dqi_kb1);
    dqi_kb2 = detail::subwarp8_sum<T>(dqi_kb2);
    if (lane == 0) {
      s_dqi_kb[0] = dqi_kb0;
      s_dqi_kb[1] = dqi_kb1;
      s_dqi_kb[2] = dqi_kb2;
    }
    __syncwarp();
    lap_l_ii = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(lap_l_ii), 0);
    kGk_ii = __shfl_sync(fir_math::kFullMask, detail::subwarp8_sum<T>(kGk_ii), 0);

    const T rho_self0 = a_ii * bkv_i0;
    const T rho_self1 = a_ii * bkv_i1;
    const T rho_self2 = a_ii * bkv_i2;
    const T gl2_ii = kGk_ii + bkv_i0 * (bkv_i0 + T(2) * dqk_i0) + bkv_i1 * (bkv_i1 + T(2) * dqk_i1) +
                     bkv_i2 * (bkv_i2 + T(2) * dqk_i2);
    const T lw_ii_div_z = a_ii * (lap_l_ii + gl2_ii);
    const T dw_ii_div_z0 = a_ii * (dqk_i0 + bkv_i0);
    const T dw_ii_div_z1 = a_ii * (dqk_i1 + bkv_i1);
    const T dw_ii_div_z2 = a_ii * (dqk_i2 + bkv_i2);

    L_Z = lw_ii_div_z;
    rho_sum0 = rho_self0;
    rho_sum1 = rho_self1;
    rho_sum2 = rho_self2;

    const std::size_t vi_row = i * d_a;
    if constexpr (ExactV64Vec) {
      const auto v2 = detail::ldg_v2<T>(vv_bh + vi_row, lane);
      const auto g02 = detail::ldg_v2<T>(V_5p.grad_ptr(b, 0) + h_dv + vi_row, lane);
      const auto g12 = detail::ldg_v2<T>(V_5p.grad_ptr(b, 1) + h_dv + vi_row, lane);
      const auto g22 = detail::ldg_v2<T>(V_5p.grad_ptr(b, 2) + h_dv + vi_row, lane);
      const auto l2 = detail::ldg_v2<T>(V_5p.lap_ptr(b) + h_dv + vi_row, lane);
      const T dvc0 = v2.x - oi_r[0], dvc1 = v2.y - oi_r[1];
      LN_r[0] = lw_ii_div_z * v2.x + T(2) * (dw_ii_div_z0 * g02.x + dw_ii_div_z1 * g12.x + dw_ii_div_z2 * g22.x) +
                a_ii * l2.x;
      LN_r[1] = lw_ii_div_z * v2.y + T(2) * (dw_ii_div_z0 * g02.y + dw_ii_div_z1 * g12.y + dw_ii_div_z2 * g22.y) +
                a_ii * l2.y;
      doself_r[0][0] = fir_math::fma_t(rho_self0, dvc0, a_ii * g02.x);
      doself_r[0][1] = fir_math::fma_t(rho_self0, dvc1, a_ii * g02.y);
      doself_r[1][0] = fir_math::fma_t(rho_self1, dvc0, a_ii * g12.x);
      doself_r[1][1] = fir_math::fma_t(rho_self1, dvc1, a_ii * g12.y);
      doself_r[2][0] = fir_math::fma_t(rho_self2, dvc0, a_ii * g22.x);
      doself_r[2][1] = fir_math::fma_t(rho_self2, dvc1, a_ii * g22.y);
    } else {
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        const std::size_t c = static_cast<std::size_t>(lane + k * 32);
        if (c < d_v) {
          const T vc = detail::ldg_t(vv_bh + vi_row + c);
          const T dvc = vc - oi_r[k];
          const T dv0 = detail::ldg_t(V_5p.grad_ptr(b, 0) + h_dv + vi_row + c);
          const T dv1 = detail::ldg_t(V_5p.grad_ptr(b, 1) + h_dv + vi_row + c);
          const T dv2 = detail::ldg_t(V_5p.grad_ptr(b, 2) + h_dv + vi_row + c);
          const T lv = detail::ldg_t(V_5p.lap_ptr(b) + h_dv + vi_row + c);
          LN_r[k] =
              lw_ii_div_z * vc + T(2) * (dw_ii_div_z0 * dv0 + dw_ii_div_z1 * dv1 + dw_ii_div_z2 * dv2) + a_ii * lv;
          doself_r[0][k] = fir_math::fma_t(rho_self0, dvc, a_ii * dv0);
          doself_r[1][k] = fir_math::fma_t(rho_self1, dvc, a_ii * dv1);
          doself_r[2][k] = fir_math::fma_t(rho_self2, dvc, a_ii * dv2);
        } else {
          LN_r[k] = doself_r[0][k] = doself_r[1][k] = doself_r[2][k] = T(0);
        }
      }
    }
  }

  // Pass 4b: Register-slimmed staged 4-neighbor 8-lane subwarps + `Vec2` V/a_jac!
  for (int s0 = 0; s0 < deg; s0 += 4) {
    const int s = s0 + sg;
    const bool valid_s = (s < deg);
    int j_sg = 0;
    T p0r = T(0), p1r = T(0), p2r = T(0);
    T kv = T(0);

    {
      // Stage 1: load `(p0r..p2r, kv, k0..k2, kl)` & immediately reduce/stage `bkv0..2, lap_l` so `k0..k2, kl` die!
      T bkv0 = T(0), bkv1 = T(0), bkv2 = T(0), lap_l = T(0);
      if (valid_s) {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        j_sg = (s < n_cached) ? s_j[s] : ee_col_idx[p];
        const std::size_t u_sg = ee_edge_to_upair[p];
        s_cb_c[lane] = detail::ldg_t(c_8p_u + u_sg * 8 + static_cast<std::size_t>(sr));
        s_cb_b[lane] = detail::ldg_t(b_8p_u + (u_sg * 8 + static_cast<std::size_t>(sr)) * B_stride + B_col0 + h);
        if (ExactQk8 || sr < d_qk) {
          const std::size_t s_nb = bn + p;
          const std::size_t h_off = h_dqk + static_cast<std::size_t>(sr);
          p0r = detail::ldg_t(Q_jac + (s_nb * 3 + 0) * d_qk_all + h_off);
          p1r = detail::ldg_t(Q_jac + (s_nb * 3 + 1) * d_qk_all + h_off);
          p2r = detail::ldg_t(Q_jac + (s_nb * 3 + 2) * d_qk_all + h_off);

          const std::size_t kj_row = static_cast<std::size_t>(j_sg) * d_qk_all + sr;
          kv = detail::ldg_t(kv_bh + kj_row);
          const T k0 = detail::ldg_t(K_5p.grad_ptr(b, 0) + h_dqk + kj_row);
          const T k1 = detail::ldg_t(K_5p.grad_ptr(b, 1) + h_dqk + kj_row);
          const T k2 = detail::ldg_t(K_5p.grad_ptr(b, 2) + h_dqk + kj_row);
          const T kl = detail::ldg_t(K_5p.lap_ptr(b) + h_dqk + kj_row);

          bkv0 = q_sr * k0;
          bkv1 = q_sr * k1;
          bkv2 = q_sr * k2;
          lap_l = s_ql[sr] * kv + q_sr * kl + T(2) * (p0r * k0 + p1r * k1 + p2r * k2);
        }
      }
      bkv0 = detail::subwarp8_sum<T>(bkv0);
      bkv1 = detail::subwarp8_sum<T>(bkv1);
      bkv2 = detail::subwarp8_sum<T>(bkv2);
      lap_l = detail::subwarp8_sum<T>(lap_l);
      if (sr == 0 && valid_s) {
        T* dst_sc = s_nb_sc + sg * 14;
        dst_sc[0] = bkv0;
        dst_sc[1] = bkv1;
        dst_sc[2] = bkv2;
        dst_sc[3] = lap_l;
      }
    }

    {
      // Stage 2: reduce/stage `dq_kb0..2` immediately!
      const T kb_sr = s_kbar[sr];
      const T dq_kb0 = detail::subwarp8_sum<T>(p0r * kb_sr);
      const T dq_kb1 = detail::subwarp8_sum<T>(p1r * kb_sr);
      const T dq_kb2 = detail::subwarp8_sum<T>(p2r * kb_sr);
      if (sr == 0 && valid_s) {
        T* dst_sc = s_nb_sc + sg * 14;
        dst_sc[4] = dq_kb0;
        dst_sc[5] = dq_kb1;
        dst_sc[6] = dq_kb2;
      }
    }

    {
      // Stage 3: `dqp_kj0..2`, `dqi_kj0..2`, `kGk`, optional `dot_qk`, and final `s_nb_sc[0..13]`!
      const T dqp_kj0 = detail::subwarp8_sum<T>(p0r * kv);
      const T dqp_kj1 = detail::subwarp8_sum<T>(p1r * kv);
      const T dqp_kj2 = detail::subwarp8_sum<T>(p2r * kv);
      const T dqi_kj0 = detail::subwarp8_sum<T>(s_qg0[sr] * kv);
      const T dqi_kj1 = detail::subwarp8_sum<T>(s_qg1[sr] * kv);
      const T dqi_kj2 = detail::subwarp8_sum<T>(s_qg2[sr] * kv);
      const T dot_qk = (s0 >= n_cached) ? detail::subwarp8_sum<T>(q_sr * kv) : T(0);

      const int sb = sg << 3;
      T gk = T(0);
#pragma unroll
      for (int r2 = 0; r2 < 8; ++r2) {
        const T kv_r2 = __shfl_sync(fir_math::kFullMask, kv, sb | r2);
        if (ExactQk8 || r2 < d_qk) {
          gk = fir_math::fma_t(s_Gcov[sr * 8 + r2], kv_r2, gk);
        }
      }
      const T kGk = detail::subwarp8_sum<T>((valid_s && (ExactQk8 || sr < d_qk)) ? (kv * gk) : T(0));

      __syncwarp();
      if (sr == 0 && valid_s) {
        T* dst_sc = s_nb_sc + sg * 14;
        T bkv0 = dst_sc[0], bkv1 = dst_sc[1], bkv2 = dst_sc[2], lap_l = dst_sc[3];
        const T dq_kb0 = dst_sc[4], dq_kb1 = dst_sc[5], dq_kb2 = dst_sc[6];

        const T* c8 = s_cb_c + sb;
        const T* b8 = s_cb_b + sb;
        const bool swap_ab = (i > static_cast<std::size_t>(j_sg));
        const int off_i = swap_ab ? 4 : 1;
        const int off_j = swap_ab ? 1 : 4;
        const T cgi0 = c8[off_i + 0], cgi1 = c8[off_i + 1], cgi2 = c8[off_i + 2];
        const T cgj0 = c8[off_j + 0], cgj1 = c8[off_j + 1], cgj2 = c8[off_j + 2];
        const T bgi0 = b8[off_i + 0], bgi1 = b8[off_i + 1], bgi2 = b8[off_i + 2];
        const T bgj0 = b8[off_j + 0], bgj1 = b8[off_j + 1], bgj2 = b8[off_j + 2];

        bkv0 += bgj0;
        bkv1 += bgj1;
        bkv2 += bgj2;
        lap_l += b8[7];

        T edivz = T(0), a_ij = T(0);
        if (s < n_cached) {
          edivz = s_edivz[s];
          a_ij = s_a[s];
        } else {
          edivz = detail::fast_exp_t<T>((dot_qk + b8[0]) - m_i) * inv_Z;
          a_ij = c8[0] * edivz;
        }

        const T rloc0 = fir_math::fma_t(cgj0, edivz, a_ij * bkv0);
        const T rloc1 = fir_math::fma_t(cgj1, edivz, a_ij * bkv1);
        const T rloc2 = fir_math::fma_t(cgj2, edivz, a_ij * bkv2);
        const T dli0 = dqi_kj0 + bgi0, dli1 = dqi_kj1 + bgi1, dli2 = dqi_kj2 + bgi2;
        const T dlj0 = dqp_kj0 + bkv0, dlj1 = dqp_kj1 + bkv1, dlj2 = dqp_kj2 + bkv2;
        const T gl2 = kGk + bkv0 * (bkv0 + T(2) * dqp_kj0) + bgi0 * (bgi0 + T(2) * dqi_kj0) +
                      bkv1 * (bkv1 + T(2) * dqp_kj1) + bgi1 * (bgi1 + T(2) * dqi_kj1) + bkv2 * (bkv2 + T(2) * dqp_kj2) +
                      bgi2 * (bgi2 + T(2) * dqi_kj2);
        const T cross_cl = cgi0 * dli0 + cgi1 * dli1 + cgi2 * dli2 + cgj0 * dlj0 + cgj1 * dlj1 + cgj2 * dlj2;

        dst_sc[0] = a_ij;
        dst_sc[1] = rloc0;
        dst_sc[2] = rloc1;
        dst_sc[3] = rloc2;
        dst_sc[4] = dq_kb0 + rloc0;
        dst_sc[5] = dq_kb1 + rloc1;
        dst_sc[6] = dq_kb2 + rloc2;
        dst_sc[7] = fir_math::fma_t(cgi0, edivz, a_ij * bgi0);
        dst_sc[8] = fir_math::fma_t(cgi1, edivz, a_ij * bgi1);
        dst_sc[9] = fir_math::fma_t(cgi2, edivz, a_ij * bgi2);
        dst_sc[10] = fir_math::fma_t(cgj0, edivz, a_ij * dlj0);
        dst_sc[11] = fir_math::fma_t(cgj1, edivz, a_ij * dlj1);
        dst_sc[12] = fir_math::fma_t(cgj2, edivz, a_ij * dlj2);
        dst_sc[13] = c8[7] * edivz + T(2) * edivz * cross_cl + a_ij * (lap_l + gl2);
      }
    }
    __syncwarp();

    const int n_chunk = (deg - s0 < 4) ? (deg - s0) : 4;
    for (int t = 0; t < n_chunk; ++t) {
      const std::size_t p_cur = p0 + static_cast<std::size_t>(s0 + t);
      const int jc = __shfl_sync(fir_math::kFullMask, j_sg, t << 3);
      const T* sc = s_nb_sc + t * 14;

      // Accumulate scalars directly from SMEM (do NOT hoist all 14 into live registers!)
      rho_sum0 += sc[7];
      rho_sum1 += sc[8];
      rho_sum2 += sc[9];
      L_Z += sc[13];

      T m0[kVChunks], m1[kVChunks], m2[kVChunks];
#pragma unroll
      for (int k = 0; k < kVChunks; ++k) {
        m0[k] = T(0);
        m1[k] = T(0);
        m2[k] = T(0);
      }
      const int tb = t << 3;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const T q0r = __shfl_sync(fir_math::kFullMask, p0r, tb | r);
        const T q1r = __shfl_sync(fir_math::kFullMask, p1r, tb | r);
        const T q2r = __shfl_sync(fir_math::kFullMask, p2r, tb | r);
        if (ExactQk8 || r < d_qk) {
#pragma unroll
          for (int k = 0; k < kVChunks; ++k) {
            const T mrc = Mcov_r[k][r];
            m0[k] = fir_math::fma_t(q0r, mrc, m0[k]);
            m1[k] = fir_math::fma_t(q1r, mrc, m1[k]);
            m2[k] = fir_math::fma_t(q2r, mrc, m2[k]);
          }
        }
      }

      const std::size_t vj_row = static_cast<std::size_t>(jc) * d_a;
      const std::size_t s_nb = bn + p_cur;
      T* ae_0 = a_jac_inout + (s_nb * 3 + 0) * d_a + h_dv;
      T* ae_1 = a_jac_inout + (s_nb * 3 + 1) * d_a + h_dv;
      T* ae_2 = a_jac_inout + (s_nb * 3 + 2) * d_a + h_dv;

      if constexpr (ExactV64Vec) {
        const T a_ij = sc[0];
        T dvc0, dvc1;
        {
          const auto v2 = detail::ldg_v2<T>(vv_bh + vj_row, lane);
          dvc0 = v2.x - oi_r[0];
          dvc1 = v2.y - oi_r[1];
          LN_r[0] = fir_math::fma_t(sc[13], v2.x, LN_r[0]);
          LN_r[1] = fir_math::fma_t(sc[13], v2.y, LN_r[1]);
          doself_r[0][0] = fir_math::fma_t(sc[7], dvc0, doself_r[0][0]);
          doself_r[0][1] = fir_math::fma_t(sc[7], dvc1, doself_r[0][1]);
          doself_r[1][0] = fir_math::fma_t(sc[8], dvc0, doself_r[1][0]);
          doself_r[1][1] = fir_math::fma_t(sc[8], dvc1, doself_r[1][1]);
          doself_r[2][0] = fir_math::fma_t(sc[9], dvc0, doself_r[2][0]);
          doself_r[2][1] = fir_math::fma_t(sc[9], dvc1, doself_r[2][1]);
        }
        {
          const auto g02 = detail::ldg_v2<T>(V_5p.grad_ptr(b, 0) + h_dv + vj_row, lane);
          const T doe0x = m0[0] + fir_math::fma_t(sc[1], dvc0, a_ij * g02.x);
          const T doe0y = m0[1] + fir_math::fma_t(sc[1], dvc1, a_ij * g02.y);
          const auto p0v = detail::ldg_v2<T>(ae_0, lane);
          detail::stg_v2<T>(ae_0, lane, p0v.x + doe0x, p0v.y + doe0y);
          LN_r[0] = fir_math::fma_t(T(2), fir_math::fma_t(sc[10], g02.x, -sc[4] * doe0x), LN_r[0]);
          LN_r[1] = fir_math::fma_t(T(2), fir_math::fma_t(sc[10], g02.y, -sc[4] * doe0y), LN_r[1]);
        }
        {
          const auto g12 = detail::ldg_v2<T>(V_5p.grad_ptr(b, 1) + h_dv + vj_row, lane);
          const T doe1x = m1[0] + fir_math::fma_t(sc[2], dvc0, a_ij * g12.x);
          const T doe1y = m1[1] + fir_math::fma_t(sc[2], dvc1, a_ij * g12.y);
          const auto p1v = detail::ldg_v2<T>(ae_1, lane);
          detail::stg_v2<T>(ae_1, lane, p1v.x + doe1x, p1v.y + doe1y);
          LN_r[0] = fir_math::fma_t(T(2), fir_math::fma_t(sc[11], g12.x, -sc[5] * doe1x), LN_r[0]);
          LN_r[1] = fir_math::fma_t(T(2), fir_math::fma_t(sc[11], g12.y, -sc[5] * doe1y), LN_r[1]);
        }
        {
          const auto g22 = detail::ldg_v2<T>(V_5p.grad_ptr(b, 2) + h_dv + vj_row, lane);
          const T doe2x = m2[0] + fir_math::fma_t(sc[3], dvc0, a_ij * g22.x);
          const T doe2y = m2[1] + fir_math::fma_t(sc[3], dvc1, a_ij * g22.y);
          const auto p2v = detail::ldg_v2<T>(ae_2, lane);
          detail::stg_v2<T>(ae_2, lane, p2v.x + doe2x, p2v.y + doe2y);
          LN_r[0] = fir_math::fma_t(T(2), fir_math::fma_t(sc[12], g22.x, -sc[6] * doe2x), LN_r[0]);
          LN_r[1] = fir_math::fma_t(T(2), fir_math::fma_t(sc[12], g22.y, -sc[6] * doe2y), LN_r[1]);
        }
        {
          const auto l2 = detail::ldg_v2<T>(V_5p.lap_ptr(b) + h_dv + vj_row, lane);
          LN_r[0] = fir_math::fma_t(a_ij, l2.x, LN_r[0]);
          LN_r[1] = fir_math::fma_t(a_ij, l2.y, LN_r[1]);
        }
      } else {
        const T a_ij = sc[0];
#pragma unroll
        for (int k = 0; k < kVChunks; ++k) {
          const std::size_t c = static_cast<std::size_t>(lane + k * 32);
          if (c < d_v) {
            const T vc = detail::ldg_t(vv_bh + vj_row + c);
            const T dvc = vc - oi_r[k];
            LN_r[k] = fir_math::fma_t(sc[13], vc, LN_r[k]);
            doself_r[0][k] = fir_math::fma_t(sc[7], dvc, doself_r[0][k]);
            doself_r[1][k] = fir_math::fma_t(sc[8], dvc, doself_r[1][k]);
            doself_r[2][k] = fir_math::fma_t(sc[9], dvc, doself_r[2][k]);

            const T dv0 = detail::ldg_t(V_5p.grad_ptr(b, 0) + h_dv + vj_row + c);
            const T doe0 = m0[k] + fir_math::fma_t(sc[1], dvc, a_ij * dv0);
            ae_0[c] += doe0;
            LN_r[k] = fir_math::fma_t(T(2), fir_math::fma_t(sc[10], dv0, -sc[4] * doe0), LN_r[k]);

            const T dv1 = detail::ldg_t(V_5p.grad_ptr(b, 1) + h_dv + vj_row + c);
            const T doe1 = m1[k] + fir_math::fma_t(sc[2], dvc, a_ij * dv1);
            ae_1[c] += doe1;
            LN_r[k] = fir_math::fma_t(T(2), fir_math::fma_t(sc[11], dv1, -sc[5] * doe1), LN_r[k]);

            const T dv2 = detail::ldg_t(V_5p.grad_ptr(b, 2) + h_dv + vj_row + c);
            const T doe2 = m2[k] + fir_math::fma_t(sc[3], dvc, a_ij * dv2);
            ae_2[c] += doe2;
            LN_r[k] = fir_math::fma_t(T(2), fir_math::fma_t(sc[12], dv2, -sc[6] * doe2), LN_r[k]);

            const T lv = detail::ldg_t(V_5p.lap_ptr(b) + h_dv + vj_row + c);
            LN_r[k] = fir_math::fma_t(a_ij, lv, LN_r[k]);
          }
        }
      }
    }
    __syncwarp();
  }

  // Pass 5: Finalize self-slot & Laplacian, accumulating `(o_i, do_i, lap_o_i)` into `a_sparse`!
  const T gZ_self0 = s_dqi_kb[0] + rho_sum0;
  const T gZ_self1 = s_dqi_kb[1] + rho_sum1;
  const T gZ_self2 = s_dqi_kb[2] + rho_sum2;

  T* av_dst = a_val_inout + bi * d_a + h_dv;
  T* al_dst = a_lap_inout + bi * d_a + h_dv;
  T* as_0 = a_jac_inout + (bi * 3 + 0) * d_a + h_dv;
  T* as_1 = a_jac_inout + (bi * 3 + 1) * d_a + h_dv;
  T* as_2 = a_jac_inout + (bi * 3 + 2) * d_a + h_dv;

  if constexpr (ExactV64Vec) {
    T m0x = T(0), m0y = T(0), m1x = T(0), m1y = T(0), m2x = T(0), m2y = T(0);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (ExactQk8 || r < d_qk) {
        const T q0r = s_qg0[r], q1r = s_qg1[r], q2r = s_qg2[r];
        const T m0c = Mcov_r[0][r], m1c = Mcov_r[1][r];
        m0x = fir_math::fma_t(q0r, m0c, m0x);
        m0y = fir_math::fma_t(q0r, m1c, m0y);
        m1x = fir_math::fma_t(q1r, m0c, m1x);
        m1y = fir_math::fma_t(q1r, m1c, m1y);
        m2x = fir_math::fma_t(q2r, m0c, m2x);
        m2y = fir_math::fma_t(q2r, m1c, m2y);
      }
    }
    const T dos0x = m0x + doself_r[0][0], dos0y = m0y + doself_r[0][1];
    const T dos1x = m1x + doself_r[1][0], dos1y = m1y + doself_r[1][1];
    const T dos2x = m2x + doself_r[2][0], dos2y = m2y + doself_r[2][1];
    const T lap_ox = LN_r[0] - L_Z * oi_r[0] - T(2) * (gZ_self0 * dos0x + gZ_self1 * dos1x + gZ_self2 * dos2x);
    const T lap_oy = LN_r[1] - L_Z * oi_r[1] - T(2) * (gZ_self0 * dos0y + gZ_self1 * dos1y + gZ_self2 * dos2y);
    const auto pv = detail::ldg_v2<T>(av_dst, lane);
    detail::stg_v2<T>(av_dst, lane, pv.x + oi_r[0], pv.y + oi_r[1]);
    const auto ps0 = detail::ldg_v2<T>(as_0, lane);
    detail::stg_v2<T>(as_0, lane, ps0.x + dos0x, ps0.y + dos0y);
    const auto ps1 = detail::ldg_v2<T>(as_1, lane);
    detail::stg_v2<T>(as_1, lane, ps1.x + dos1x, ps1.y + dos1y);
    const auto ps2 = detail::ldg_v2<T>(as_2, lane);
    detail::stg_v2<T>(as_2, lane, ps2.x + dos2x, ps2.y + dos2y);
    const auto pl = detail::ldg_v2<T>(al_dst, lane);
    detail::stg_v2<T>(al_dst, lane, pl.x + lap_ox, pl.y + lap_oy);
  } else {
#pragma unroll
    for (int k = 0; k < kVChunks; ++k) {
      const std::size_t c = static_cast<std::size_t>(lane + k * 32);
      if (c < d_v) {
        T m0 = T(0), m1 = T(0), m2 = T(0);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (ExactQk8 || r < d_qk) {
            const T mrc = Mcov_r[k][r];
            m0 = fir_math::fma_t(s_qg0[r], mrc, m0);
            m1 = fir_math::fma_t(s_qg1[r], mrc, m1);
            m2 = fir_math::fma_t(s_qg2[r], mrc, m2);
          }
        }
        const T dos0 = m0 + doself_r[0][k];
        const T dos1 = m1 + doself_r[1][k];
        const T dos2 = m2 + doself_r[2][k];
        const T lap_o = LN_r[k] - L_Z * oi_r[k] - T(2) * (gZ_self0 * dos0 + gZ_self1 * dos1 + gZ_self2 * dos2);
        av_dst[c] += oi_r[k];
        as_0[c] += dos0;
        as_1[c] += dos1;
        as_2[c] += dos2;
        al_dst[c] += lap_o;
      }
    }
  }
}

// General `dense_step` Jet fallback (`d_qk > 8 || d_v > 64`): native `T`, 1x `Q.K+b+exp` cached!
template <typename T>
__global__ void fir_dense_attn_jet_csr_general_kernel(std::size_t B_c,
                                                      std::size_t ne,
                                                      std::size_t H,
                                                      std::size_t d_qk,
                                                      std::size_t d_v,
                                                      std::size_t B_stride,
                                                      std::size_t B_col0,
                                                      std::size_t cap_deg,
                                                      std::size_t per_warp_elems,
                                                      const std::size_t* __restrict__ ee_row_ptr,
                                                      const int* __restrict__ ee_col_idx,
                                                      const std::size_t* __restrict__ ee_edge_to_upair,
                                                      const T* __restrict__ Q_val,
                                                      const T* __restrict__ Q_lap,
                                                      const T* __restrict__ Q_jac,
                                                      ConstDeviceJetView<T> K_5p,
                                                      ConstDeviceJetView<T> V_5p,
                                                      const T* __restrict__ c_8p_u,
                                                      const T* __restrict__ b_8p_u,
                                                      T* __restrict__ gmem_scratch,
                                                      T* __restrict__ a_val_inout,
                                                      T* __restrict__ a_lap_inout,
                                                      T* __restrict__ a_jac_inout,
                                                      T* __restrict__ alpha_self_out,
                                                      T* __restrict__ alpha_edge_out) {
  const std::size_t warp_in_blk = static_cast<std::size_t>(threadIdx.x >> 5);
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * H)
    return;

  extern __shared__ unsigned char smem_raw[];
  T* ws = (gmem_scratch != nullptr) ? (gmem_scratch + warp_id * per_warp_elems)
                                    : (reinterpret_cast<T*>(smem_raw) + warp_in_blk * per_warp_elems);

  T* s_kbar = ws;
  T* s_oi = s_kbar + d_qk;
  T* s_LN = s_oi + d_v;
  T* s_doself = s_LN + d_v;
  T* s_Mcov = s_doself + 3 * d_v;
  T* s_Gcov = s_Mcov + d_qk * d_v;
  T* s_edivz = s_Gcov + d_qk * d_qk;
  T* s_a = s_edivz + cap_deg;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const T* qi_v = Q_val + bi * d_qk_all + h * d_qk;
  const T* qi_l = Q_lap + bi * d_qk_all + h * d_qk;
  const T* qi_g0 = Q_jac + (bi * 3 + 0) * d_qk_all + h * d_qk;
  const T* qi_g1 = Q_jac + (bi * 3 + 1) * d_qk_all + h * d_qk;
  const T* qi_g2 = Q_jac + (bi * 3 + 2) * d_qk_all + h * d_qk;

  const std::size_t ki_off = i * d_qk_all + h * d_qk;
  const T* ki_v = K_5p.val_ptr(b) + ki_off;
  const T* ki_g0 = K_5p.grad_ptr(b, 0) + ki_off;
  const T* ki_g1 = K_5p.grad_ptr(b, 1) + ki_off;
  const T* ki_g2 = K_5p.grad_ptr(b, 2) + ki_off;
  const T* ki_l = K_5p.lap_ptr(b) + ki_off;

  const std::size_t vi_off = i * d_a + h * d_v;
  const T* vi_v = V_5p.val_ptr(b) + vi_off;
  const T* vi_g0 = V_5p.grad_ptr(b, 0) + vi_off;
  const T* vi_g1 = V_5p.grad_ptr(b, 1) + vi_off;
  const T* vi_g2 = V_5p.grad_ptr(b, 2) + vi_off;
  const T* vi_l = V_5p.lap_ptr(b) + vi_off;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const int deg = static_cast<int>(p1 - p0);
  const int n_cached = (deg < static_cast<int>(cap_deg)) ? deg : static_cast<int>(cap_deg);

  const std::size_t zero_end = d_qk + 5 * d_v + d_qk * d_v + d_qk * d_qk;
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < zero_end; idx += 32) {
    ws[idx] = T(0);
  }
  __syncwarp();

  T ell_ii = T(0);
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    ell_ii = fir_math::fma_t(qi_v[r], ki_v[r], ell_ii);
  }
  ell_ii = fir_math::warp_sum<T>(ell_ii);

  T max_loc = (lane == 0) ? ell_ii : fir_math::neg_inf_t<T>();
  for (int s = 0; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(qi_v[r], kj_v[r], dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    if (lane == 0) {
      const T ell = dot + b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h];
      if (ell > max_loc)
        max_loc = ell;
      if (s < n_cached) {
        s_edivz[s] = ell;
        s_a[s] = c_8p_u[u * 8 + 0];
      }
    }
  }
  const T m_i = __shfl_sync(fir_math::kFullMask, max_loc, 0);
  __syncwarp();

  const T w_ii = fir_math::exp_t(ell_ii - m_i);
  T z_loc = (lane == 0) ? w_ii : T(0);
  for (int s = lane; s < n_cached; s += 32) {
    const T e_s = fir_math::exp_t(s_edivz[s] - m_i);
    const T w_s = s_a[s] * e_s;
    s_edivz[s] = e_s;
    s_a[s] = w_s;
    z_loc += w_s;
  }
  for (int s = n_cached; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    T dot = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      dot = fir_math::fma_t(qi_v[r], kj_v[r], dot);
    }
    dot = fir_math::warp_sum<T>(dot);
    if (lane == 0) {
      z_loc += c_8p_u[u * 8 + 0] * fir_math::exp_t((dot + b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]) - m_i);
    }
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);
  const T a_ii = w_ii * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr)
    alpha_self_out[bi * H + h] = a_ii;
  for (int s = lane; s < n_cached; s += 32) {
    s_edivz[s] *= inv_Z;
    const T a_s = s_a[s] * inv_Z;
    s_a[s] = a_s;
    if (alpha_edge_out != nullptr)
      alpha_edge_out[(p0 + static_cast<std::size_t>(s)) * H + h] = a_s;
  }
  __syncwarp();

  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    s_kbar[r] = a_ii * ki_v[r];
  }
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    s_oi[c] = a_ii * vi_v[c];
  }
  for (std::size_t r = 0; r < d_qk; ++r) {
    const T ak = a_ii * ki_v[r];
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      s_Mcov[r * d_v + c] = ak * vi_v[c];
    }
  }
  for (int s = 0; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    const T* vj_v = V_5p.val_ptr(b) + j * d_a + h * d_v;
    T a_s = T(0);
    if (s < n_cached) {
      a_s = s_a[s];
    } else {
      const std::size_t u = ee_edge_to_upair[p];
      T dot = T(0);
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        dot = fir_math::fma_t(qi_v[r], kj_v[r], dot);
      }
      dot = fir_math::warp_sum<T>(dot);
      a_s = (c_8p_u[u * 8 + 0] * fir_math::exp_t((dot + b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]) - m_i)) * inv_Z;
      if (lane == 0 && alpha_edge_out != nullptr)
        alpha_edge_out[p * H + h] = a_s;
    }
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      s_kbar[r] = fir_math::fma_t(a_s, kj_v[r], s_kbar[r]);
    }
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      s_oi[c] = fir_math::fma_t(a_s, vj_v[c], s_oi[c]);
    }
    for (std::size_t r = 0; r < d_qk; ++r) {
      const T ak = a_s * kj_v[r];
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        s_Mcov[r * d_v + c] = fir_math::fma_t(ak, vj_v[c], s_Mcov[r * d_v + c]);
      }
    }
  }
  __syncwarp();
  for (std::size_t r = 0; r < d_qk; ++r) {
    const T kbr = s_kbar[r];
    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      s_Mcov[r * d_v + c] = fir_math::fma_t(-kbr, s_oi[c], s_Mcov[r * d_v + c]);
    }
  }

  for (int u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + static_cast<std::size_t>(u_idx - 1));
    const T* d0 = Q_jac + (slot * 3 + 0) * d_qk_all + h * d_qk;
    const T* d1 = Q_jac + (slot * 3 + 1) * d_qk_all + h * d_qk;
    const T* d2 = Q_jac + (slot * 3 + 2) * d_qk_all + h * d_qk;
    for (std::size_t r1 = 0; r1 < d_qk; ++r1) {
      const T d0a = d0[r1], d1a = d1[r1], d2a = d2[r1];
      for (std::size_t r2 = static_cast<std::size_t>(lane); r2 < d_qk; r2 += 32) {
        s_Gcov[r1 * d_qk + r2] += d0a * d0[r2] + d1a * d1[r2] + d2a * d2[r2];
      }
    }
  }
  __syncwarp();

  T bkv_i0 = T(0), bkv_i1 = T(0), bkv_i2 = T(0);
  T dqk_i0 = T(0), dqk_i1 = T(0), dqk_i2 = T(0);
  T dqi_kb0 = T(0), dqi_kb1 = T(0), dqi_kb2 = T(0);
  T lap_l_ii = T(0), kGk_ii = T(0);
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    const T qv = qi_v[r], q0 = qi_g0[r], q1 = qi_g1[r], q2 = qi_g2[r], ql = qi_l[r];
    const T kv = ki_v[r], k0 = ki_g0[r], k1 = ki_g1[r], k2 = ki_g2[r], kl = ki_l[r];
    const T kb = s_kbar[r];
    bkv_i0 += qv * k0;
    bkv_i1 += qv * k1;
    bkv_i2 += qv * k2;
    dqk_i0 += q0 * kv;
    dqk_i1 += q1 * kv;
    dqk_i2 += q2 * kv;
    dqi_kb0 += q0 * kb;
    dqi_kb1 += q1 * kb;
    dqi_kb2 += q2 * kb;
    lap_l_ii += ql * kv + qv * kl + T(2) * (q0 * k0 + q1 * k1 + q2 * k2);
    T gk = T(0);
    for (std::size_t r2 = 0; r2 < d_qk; ++r2)
      gk = fir_math::fma_t(s_Gcov[r * d_qk + r2], ki_v[r2], gk);
    kGk_ii = fir_math::fma_t(kv, gk, kGk_ii);
  }
  bkv_i0 = fir_math::warp_sum<T>(bkv_i0);
  bkv_i1 = fir_math::warp_sum<T>(bkv_i1);
  bkv_i2 = fir_math::warp_sum<T>(bkv_i2);
  dqk_i0 = fir_math::warp_sum<T>(dqk_i0);
  dqk_i1 = fir_math::warp_sum<T>(dqk_i1);
  dqk_i2 = fir_math::warp_sum<T>(dqk_i2);
  dqi_kb0 = fir_math::warp_sum<T>(dqi_kb0);
  dqi_kb1 = fir_math::warp_sum<T>(dqi_kb1);
  dqi_kb2 = fir_math::warp_sum<T>(dqi_kb2);
  lap_l_ii = fir_math::warp_sum<T>(lap_l_ii);
  kGk_ii = fir_math::warp_sum<T>(kGk_ii);

  const T rho_self0 = a_ii * bkv_i0, rho_self1 = a_ii * bkv_i1, rho_self2 = a_ii * bkv_i2;
  const T dl_ii0 = dqk_i0 + bkv_i0, dl_ii1 = dqk_i1 + bkv_i1, dl_ii2 = dqk_i2 + bkv_i2;
  const T gl2_ii = kGk_ii + bkv_i0 * (bkv_i0 + T(2) * dqk_i0) + bkv_i1 * (bkv_i1 + T(2) * dqk_i1) +
                   bkv_i2 * (bkv_i2 + T(2) * dqk_i2);
  const T lw_ii_div_z = a_ii * (lap_l_ii + gl2_ii);
  const T dw_ii_div_z0 = a_ii * dl_ii0, dw_ii_div_z1 = a_ii * dl_ii1, dw_ii_div_z2 = a_ii * dl_ii2;

  T L_Z = lw_ii_div_z;
  T rho_sum0 = rho_self0, rho_sum1 = rho_self1, rho_sum2 = rho_self2;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const T vc = vi_v[c], dvc = vc - s_oi[c];
    const T dv0 = vi_g0[c], dv1 = vi_g1[c], dv2 = vi_g2[c], lv = vi_l[c];
    s_LN[c] = lw_ii_div_z * vc + T(2) * (dw_ii_div_z0 * dv0 + dw_ii_div_z1 * dv1 + dw_ii_div_z2 * dv2) + a_ii * lv;
    s_doself[0 * d_v + c] = rho_self0 * dvc + a_ii * dv0;
    s_doself[1 * d_v + c] = rho_self1 * dvc + a_ii * dv1;
    s_doself[2 * d_v + c] = rho_self2 * dvc + a_ii * dv2;
  }

  for (int s = 0; s < deg; ++s) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const bool swap_ab = (i > j);
    const std::size_t off_i = swap_ab ? 4 : 1;
    const std::size_t off_j = swap_ab ? 1 : 4;
    const std::size_t s_nb = bn + p;

    const T* dqp0 = Q_jac + (s_nb * 3 + 0) * d_qk_all + h * d_qk;
    const T* dqp1 = Q_jac + (s_nb * 3 + 1) * d_qk_all + h * d_qk;
    const T* dqp2 = Q_jac + (s_nb * 3 + 2) * d_qk_all + h * d_qk;
    const std::size_t kj_off = j * d_qk_all + h * d_qk;
    const T* kj_v = K_5p.val_ptr(b) + kj_off;
    const T* kj_g0 = K_5p.grad_ptr(b, 0) + kj_off;
    const T* kj_g1 = K_5p.grad_ptr(b, 1) + kj_off;
    const T* kj_g2 = K_5p.grad_ptr(b, 2) + kj_off;
    const T* kj_l = K_5p.lap_ptr(b) + kj_off;

    T dot_qk = T(0), dq_kb0 = T(0), dq_kb1 = T(0), dq_kb2 = T(0);
    T bkv0 = T(0), bkv1 = T(0), bkv2 = T(0);
    T dqp_kj0 = T(0), dqp_kj1 = T(0), dqp_kj2 = T(0);
    T dqi_kj0 = T(0), dqi_kj1 = T(0), dqi_kj2 = T(0);
    T lap_l = T(0), kGk = T(0);
    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      const T qv = qi_v[r], ql = qi_l[r], kv = kj_v[r];
      const T k0 = kj_g0[r], k1 = kj_g1[r], k2 = kj_g2[r], kl = kj_l[r];
      const T p0r = dqp0[r], p1r = dqp1[r], p2r = dqp2[r], kb = s_kbar[r];
      if (s >= n_cached)
        dot_qk = fir_math::fma_t(qv, kv, dot_qk);
      dq_kb0 += p0r * kb;
      dq_kb1 += p1r * kb;
      dq_kb2 += p2r * kb;
      bkv0 += qv * k0;
      bkv1 += qv * k1;
      bkv2 += qv * k2;
      dqp_kj0 += p0r * kv;
      dqp_kj1 += p1r * kv;
      dqp_kj2 += p2r * kv;
      dqi_kj0 += qi_g0[r] * kv;
      dqi_kj1 += qi_g1[r] * kv;
      dqi_kj2 += qi_g2[r] * kv;
      lap_l += ql * kv + qv * kl + T(2) * (p0r * k0 + p1r * k1 + p2r * k2);
      T gk = T(0);
      for (std::size_t r2 = 0; r2 < d_qk; ++r2)
        gk = fir_math::fma_t(s_Gcov[r * d_qk + r2], kj_v[r2], gk);
      kGk = fir_math::fma_t(kv, gk, kGk);
    }
    if (s >= n_cached)
      dot_qk = fir_math::warp_sum<T>(dot_qk);
    dq_kb0 = fir_math::warp_sum<T>(dq_kb0);
    dq_kb1 = fir_math::warp_sum<T>(dq_kb1);
    dq_kb2 = fir_math::warp_sum<T>(dq_kb2);
    bkv0 = fir_math::warp_sum<T>(bkv0) + b_8p_u[(u * 8 + off_j + 0) * B_stride + B_col0 + h];
    bkv1 = fir_math::warp_sum<T>(bkv1) + b_8p_u[(u * 8 + off_j + 1) * B_stride + B_col0 + h];
    bkv2 = fir_math::warp_sum<T>(bkv2) + b_8p_u[(u * 8 + off_j + 2) * B_stride + B_col0 + h];
    dqp_kj0 = fir_math::warp_sum<T>(dqp_kj0);
    dqp_kj1 = fir_math::warp_sum<T>(dqp_kj1);
    dqp_kj2 = fir_math::warp_sum<T>(dqp_kj2);
    dqi_kj0 = fir_math::warp_sum<T>(dqi_kj0);
    dqi_kj1 = fir_math::warp_sum<T>(dqi_kj1);
    dqi_kj2 = fir_math::warp_sum<T>(dqi_kj2);
    lap_l = fir_math::warp_sum<T>(lap_l) + b_8p_u[(u * 8 + 7) * B_stride + B_col0 + h];
    kGk = fir_math::warp_sum<T>(kGk);

    const T bgi0 = b_8p_u[(u * 8 + off_i + 0) * B_stride + B_col0 + h];
    const T bgi1 = b_8p_u[(u * 8 + off_i + 1) * B_stride + B_col0 + h];
    const T bgi2 = b_8p_u[(u * 8 + off_i + 2) * B_stride + B_col0 + h];
    const T cgi0 = c_8p_u[u * 8 + off_i + 0], cgi1 = c_8p_u[u * 8 + off_i + 1], cgi2 = c_8p_u[u * 8 + off_i + 2];
    const T cgj0 = c_8p_u[u * 8 + off_j + 0], cgj1 = c_8p_u[u * 8 + off_j + 1], cgj2 = c_8p_u[u * 8 + off_j + 2];
    const T clap = c_8p_u[u * 8 + 7];

    T edivz = T(0), a_ij = T(0);
    if (s < n_cached) {
      edivz = s_edivz[s];
      a_ij = s_a[s];
    } else {
      const T bv = b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h];
      edivz = fir_math::exp_t((dot_qk + bv) - m_i) * inv_Z;
      a_ij = c_8p_u[u * 8 + 0] * edivz;
    }

    const T rloc0 = cgj0 * edivz + a_ij * bkv0;
    const T rloc1 = cgj1 * edivz + a_ij * bkv1;
    const T rloc2 = cgj2 * edivz + a_ij * bkv2;
    const T gZe0 = dq_kb0 + rloc0, gZe1 = dq_kb1 + rloc1, gZe2 = dq_kb2 + rloc2;
    const T rho_i0 = cgi0 * edivz + a_ij * bgi0;
    const T rho_i1 = cgi1 * edivz + a_ij * bgi1;
    const T rho_i2 = cgi2 * edivz + a_ij * bgi2;
    rho_sum0 += rho_i0;
    rho_sum1 += rho_i1;
    rho_sum2 += rho_i2;

    const T dli0 = dqi_kj0 + bgi0, dli1 = dqi_kj1 + bgi1, dli2 = dqi_kj2 + bgi2;
    const T dlj0 = dqp_kj0 + bkv0, dlj1 = dqp_kj1 + bkv1, dlj2 = dqp_kj2 + bkv2;
    const T gl2 = kGk + bkv0 * (bkv0 + T(2) * dqp_kj0) + bgi0 * (bgi0 + T(2) * dqi_kj0) +
                  bkv1 * (bkv1 + T(2) * dqp_kj1) + bgi1 * (bgi1 + T(2) * dqi_kj1) + bkv2 * (bkv2 + T(2) * dqp_kj2) +
                  bgi2 * (bgi2 + T(2) * dqi_kj2);
    const T cross_cl = cgi0 * dli0 + cgi1 * dli1 + cgi2 * dli2 + cgj0 * dlj0 + cgj1 * dlj1 + cgj2 * dlj2;
    const T lw_div_z = clap * edivz + T(2) * edivz * cross_cl + a_ij * (lap_l + gl2);
    const T dwj0 = cgj0 * edivz + a_ij * dlj0;
    const T dwj1 = cgj1 * edivz + a_ij * dlj1;
    const T dwj2 = cgj2 * edivz + a_ij * dlj2;
    L_Z += lw_div_z;

    const std::size_t vj_off = j * d_a + h * d_v;
    const T* vj_v = V_5p.val_ptr(b) + vj_off;
    const T* vj_g0 = V_5p.grad_ptr(b, 0) + vj_off;
    const T* vj_g1 = V_5p.grad_ptr(b, 1) + vj_off;
    const T* vj_g2 = V_5p.grad_ptr(b, 2) + vj_off;
    const T* vj_l = V_5p.lap_ptr(b) + vj_off;
    T* ae_0 = a_jac_inout + (s_nb * 3 + 0) * d_a + h * d_v;
    T* ae_1 = a_jac_inout + (s_nb * 3 + 1) * d_a + h * d_v;
    T* ae_2 = a_jac_inout + (s_nb * 3 + 2) * d_a + h * d_v;

    for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
      T m0 = T(0), m1 = T(0), m2 = T(0);
      for (std::size_t r = 0; r < d_qk; ++r) {
        const T mrc = s_Mcov[r * d_v + c];
        m0 = fir_math::fma_t(dqp0[r], mrc, m0);
        m1 = fir_math::fma_t(dqp1[r], mrc, m1);
        m2 = fir_math::fma_t(dqp2[r], mrc, m2);
      }
      const T vc = vj_v[c], dvc = vc - s_oi[c];
      const T dv0 = vj_g0[c], dv1 = vj_g1[c], dv2 = vj_g2[c], lv = vj_l[c];
      const T doe0 = m0 + rloc0 * dvc + a_ij * dv0;
      const T doe1 = m1 + rloc1 * dvc + a_ij * dv1;
      const T doe2 = m2 + rloc2 * dvc + a_ij * dv2;
      ae_0[c] += doe0;
      ae_1[c] += doe1;
      ae_2[c] += doe2;
      s_doself[0 * d_v + c] += rho_i0 * dvc;
      s_doself[1 * d_v + c] += rho_i1 * dvc;
      s_doself[2 * d_v + c] += rho_i2 * dvc;
      s_LN[c] += lw_div_z * vc + a_ij * lv +
                 T(2) * (dwj0 * dv0 + dwj1 * dv1 + dwj2 * dv2 - (gZe0 * doe0 + gZe1 * doe1 + gZe2 * doe2));
    }
  }

  const T gZ_self0 = dqi_kb0 + rho_sum0;
  const T gZ_self1 = dqi_kb1 + rho_sum1;
  const T gZ_self2 = dqi_kb2 + rho_sum2;
  T* av_dst = a_val_inout + bi * d_a + h * d_v;
  T* al_dst = a_lap_inout + bi * d_a + h * d_v;
  T* as_0 = a_jac_inout + (bi * 3 + 0) * d_a + h * d_v;
  T* as_1 = a_jac_inout + (bi * 3 + 1) * d_a + h * d_v;
  T* as_2 = a_jac_inout + (bi * 3 + 2) * d_a + h * d_v;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    T m0 = T(0), m1 = T(0), m2 = T(0);
    for (std::size_t r = 0; r < d_qk; ++r) {
      const T mrc = s_Mcov[r * d_v + c];
      m0 = fir_math::fma_t(qi_g0[r], mrc, m0);
      m1 = fir_math::fma_t(qi_g1[r], mrc, m1);
      m2 = fir_math::fma_t(qi_g2[r], mrc, m2);
    }
    const T dos0 = m0 + s_doself[0 * d_v + c];
    const T dos1 = m1 + s_doself[1 * d_v + c];
    const T dos2 = m2 + s_doself[2 * d_v + c];
    const T lap_o = s_LN[c] - L_Z * s_oi[c] - T(2) * (gZ_self0 * dos0 + gZ_self1 * dos1 + gZ_self2 * dos2);
    av_dst[c] += s_oi[c];
    as_0[c] += dos0;
    as_1[c] += dos1;
    as_2[c] += dos2;
    al_dst[c] += lap_o;
  }
}

}  // namespace attn_jet_detail

/// Specialization 1 (`attn_l0`, `O(H(N+E)(d_qk + d_v))`, singularity-free quotient-rule Jet).
/// Optional trailing `alpha_self_out` (`[B_c*ne, H]`) and `alpha_edge_out` (`[E_dir_total, H]`)
/// record primal attention weights for JetTape reuse (zero overhead when `nullptr`).
template <typename T>
inline void launch_fir_attn_l0_jet_csr(CudaContext& ctx,
                                       const fir_nbr::ExactCsrGraphs& g,
                                       std::size_t H,
                                       std::size_t d_qk,
                                       std::size_t d_v,
                                       std::size_t B_stride,
                                       std::size_t B_col0,
                                       ConstDeviceJetView<T> Q_5p,
                                       ConstDeviceJetView<T> K_5p,
                                       ConstDeviceJetView<T> V_5p,
                                       const T* c_8p_u,
                                       const T* b_8p_u,
                                       const FirSparseJetView<T>& out_sparse,
                                       T* alpha_self_out = nullptr,
                                       T* alpha_edge_out = nullptr) {
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0)
    return;
  const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
  const std::size_t cap_deg = std::min<std::size_t>(g.ne > 0 ? g.ne - 1 : 0, detail::kMaxCacheDeg);

  if (d_qk <= 8 && d_v <= 64) {
    const std::size_t per_warp_bytes = ((136 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
    const std::size_t smem_bytes = 4 * per_warp_bytes;
    const bool vec64 = (d_v == 64) && detail::is_aligned16(V_5p.val_ptr(0)) && detail::is_aligned16(out_sparse.val) &&
                       detail::is_aligned16(out_sparse.lap) && detail::is_aligned16(out_sparse.jac);
    if (vec64) {
      if (d_qk == 8) {
        attn_jet_detail::fir_attn_l0_jet_csr_fast_kernel<T, 2, true, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
            K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attn_jet_detail::fir_attn_l0_jet_csr_fast_kernel<T, 2, false, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
            K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (d_v <= 32) {
      if (d_qk == 8) {
        attn_jet_detail::fir_attn_l0_jet_csr_fast_kernel<T, 1, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
            K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attn_jet_detail::fir_attn_l0_jet_csr_fast_kernel<T, 1, false, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
            K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (d_qk == 8) {
        attn_jet_detail::fir_attn_l0_jet_csr_fast_kernel<T, 2, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
            K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attn_jet_detail::fir_attn_l0_jet_csr_fast_kernel<T, 2, false, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
            K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  } else {
    const std::size_t smem_bytes = 4 * (2 * cap_deg) * sizeof(T);
    attn_jet_detail::fir_attn_l0_jet_csr_general_kernel<T><<<grid, 128, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_5p,
        K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac, alpha_self_out, alpha_edge_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Specialization 2 (Factored `dense_step`, `O(H(N+E)(d_qk^2 + d_qk d_v))`, ZERO `O(n_nb^2)` loop!).
/// Accumulates `(o_i, do_i, lap_o_i)` into `a_sparse_inout` (`a += o`)!
/// Optional trailing `alpha_self_out` (`[B_c*ne, H]`) and `alpha_edge_out` (`[E_dir_total, H]`)
/// record primal attention weights for JetTape reuse (zero overhead when `nullptr`).
template <typename T>
inline void launch_fir_dense_attn_jet_csr(CudaContext& ctx,
                                          DeviceArena& arena,
                                          const fir_nbr::ExactCsrGraphs& g,
                                          std::size_t H,
                                          std::size_t d_qk,
                                          std::size_t d_v,
                                          std::size_t B_stride,
                                          std::size_t B_col0,
                                          const FirSparseJetView<T>& Q_sparse,
                                          ConstDeviceJetView<T> K_5p,
                                          ConstDeviceJetView<T> V_5p,
                                          const T* c_8p_u,
                                          const T* b_8p_u,
                                          const FirSparseJetView<T>& a_sparse_inout,
                                          T* alpha_self_out = nullptr,
                                          T* alpha_edge_out = nullptr) {
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0)
    return;

  const std::size_t cap_deg = std::min<std::size_t>(g.ne > 0 ? g.ne - 1 : 0, detail::kMaxCacheDeg);

  if (d_qk <= 8 && d_v <= 64) {
    const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
    const std::size_t per_warp_bytes = ((236 + 2 * cap_deg) * sizeof(T) + cap_deg * sizeof(int) + 7) & ~std::size_t(7);
    const std::size_t smem_bytes = 4 * per_warp_bytes;
    const bool vec64 = (d_v == 64) && detail::is_aligned16(V_5p.val_ptr(0)) &&
                       detail::is_aligned16(a_sparse_inout.val) && detail::is_aligned16(a_sparse_inout.lap) &&
                       detail::is_aligned16(a_sparse_inout.jac);
    if (vec64) {
      if (d_qk == 8) {
        attn_jet_detail::fir_dense_attn_jet_csr_fast_kernel<T, 2, true, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
            Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse_inout.val,
            a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attn_jet_detail::fir_dense_attn_jet_csr_fast_kernel<T, 2, false, true><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
            Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse_inout.val,
            a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else if (d_v <= 32) {
      if (d_qk == 8) {
        attn_jet_detail::fir_dense_attn_jet_csr_fast_kernel<T, 1, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
            Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse_inout.val,
            a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attn_jet_detail::fir_dense_attn_jet_csr_fast_kernel<T, 1, false, false>
            <<<grid, 128, smem_bytes, ctx.stream()>>>(
                g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
                Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse_inout.val,
                a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (d_qk == 8) {
        attn_jet_detail::fir_dense_attn_jet_csr_fast_kernel<T, 2, true, false><<<grid, 128, smem_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
            Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse_inout.val,
            a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        attn_jet_detail::fir_dense_attn_jet_csr_fast_kernel<T, 2, false, false>
            <<<grid, 128, smem_bytes, ctx.stream()>>>(
                g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
                Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, a_sparse_inout.val,
                a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    return;
  }

  // General fallback (`d_qk > 8 || d_v > 64`)
  const std::size_t per_warp_elems = d_qk + 5 * d_v + d_qk * d_v + d_qk * d_qk + 2 * cap_deg;
  const std::size_t per_warp_bytes = per_warp_elems * sizeof(T);
  auto kern = attn_jet_detail::fir_dense_attn_jet_csr_general_kernel<T>;

  if (configure_kernel_smem(ctx, kern, 4 * per_warp_bytes)) {
    const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
    kern<<<grid, 128, 4 * per_warp_bytes, ctx.stream()>>>(
        g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, per_warp_elems, g.ee_row_ptr, g.ee_col_idx,
        g.ee_edge_to_upair, Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, nullptr,
        a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (configure_kernel_smem(ctx, kern, per_warp_bytes)) {
    kern<<<static_cast<unsigned int>(warps), 32, per_warp_bytes, ctx.stream()>>>(
        g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, per_warp_elems, g.ee_row_ptr, g.ee_col_idx,
        g.ee_edge_to_upair, Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, nullptr,
        a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    DeviceArenaScope scope(arena);
    T* gmem_ws = arena.alloc<T>(warps * per_warp_elems);
    const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
    kern<<<grid, 128, 0, ctx.stream()>>>(g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, cap_deg, per_warp_elems,
                                         g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair, Q_sparse.val, Q_sparse.lap,
                                         Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u, gmem_ws, a_sparse_inout.val,
                                         a_sparse_inout.lap, a_sparse_inout.jac, alpha_self_out, alpha_edge_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

}  // namespace ferminet::cuda::fir_attn
