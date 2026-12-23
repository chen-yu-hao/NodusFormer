#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "ferminet/net/pair_rbf.hpp"

namespace ferminet::cuda::primitives {

inline constexpr unsigned int kFullWarpMask = 0xffffffffu;

// =============================================================================
// 1. Warp & Block Reductions
// =============================================================================

template <typename T>
__device__ __forceinline__ T warp_sum(T val) noexcept {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullWarpMask, val, offset);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T warp_max(T val) noexcept {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const T other = __shfl_xor_sync(kFullWarpMask, val, offset);
    if (other > val) val = other;
  }
  return val;
}

/// Block-wide sum reduction using `smem_warps[32]` (requires `blockDim.x <= 1024`).
template <typename T>
__device__ __forceinline__ T block_sum(T val, T* smem_warps) noexcept {
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int wid = tid >> 5u;
  const unsigned int nwarps = (blockDim.x + 31u) >> 5u;

  val = warp_sum(val);
  if (lane == 0u) {
    smem_warps[wid] = val;
  }
  __syncthreads();

  T out = (tid < nwarps) ? smem_warps[tid] : T(0);
  if (wid == 0u) {
    out = warp_sum(out);
    if (lane == 0u) smem_warps[0] = out;
  }
  __syncthreads();
  return smem_warps[0];
}

// =============================================================================
// 2. Shared Pair RBF, Rescale 1e, and ZORA 1e Primitives
// =============================================================================

template <typename T, bool CoreRbf>
__device__ __forceinline__ void eval_rbf_single(
    int k, T u, T& val, T* d1_out = nullptr, T* d2_out = nullptr) noexcept {
  ferminet::net::eval_rbf_single_hd<T, CoreRbf>(k, u, val, d1_out, d2_out);
}

/// Smooth `s(r) = log1p(r) / r` with 1st/2nd radial derivatives (Taylor series for `r < 1e-4`).
__device__ __forceinline__ void eval_rescale_1e(
    double r, double& s, double& ds, double& d2s) noexcept {
  if (r < 1.0e-4) {
    const double r2 = r * r;
    const double r3 = r2 * r;
    const double r4 = r2 * r2;
    const double r5 = r4 * r;
    const double r6 = r3 * r3;
    s = 1.0 - 0.5 * r + (1.0 / 3.0) * r2 - 0.25 * r3 + 0.2 * r4 - (1.0 / 6.0) * r5 +
        (1.0 / 7.0) * r6;
    ds = -0.5 + (2.0 / 3.0) * r - 0.75 * r2 + 0.8 * r3 - (5.0 / 6.0) * r4 + (6.0 / 7.0) * r5;
    d2s = (2.0 / 3.0) - 1.5 * r + 2.4 * r2 - (10.0 / 3.0) * r3 + (30.0 / 7.0) * r4;
  } else {
    const double lp = log1p(r);
    const double inv_r = 1.0 / r;
    const double inv_1pr = 1.0 / (1.0 + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
    d2s = (2.0 * lp * inv_r - (2.0 + 3.0 * r) * inv_1pr * inv_1pr) * inv_r * inv_r;
  }
}

/// Primal ZORA 1e features for one `(electron, atom)` pair: `[log1p(z*r), u_x*g, u_y*g, u_z*g]`.
__device__ __forceinline__ void eval_zora_1e(
    double z, double r, const double u_val[3], double out_4[4]) noexcept {
  const double zr = z * r;
  const double g = z / (1.0 + zr);
  out_4[0] = log1p(zr);
  out_4[1] = u_val[0] * g;
  out_4[2] = u_val[1] * g;
  out_4[3] = u_val[2] * g;
}

/// 5-plane Forward-Laplacian Jet ZORA 1e features `[5][4]` (`val`, `grad[0..2]`, `lap`).
__device__ __forceinline__ void eval_zora_1e_5p(double z,
                                                const double u_val[3],
                                                const double u_grad[3][3],
                                                const double u_lap[3],
                                                double r_val,
                                                const double r_grad[3],
                                                double r_lap,
                                                double feat_5x4[5][4]) noexcept {
  const double zr = z * r_val;
  const double g = z / (1.0 + zr);
  const double dg = -g * g;
  const double d2g = 2.0 * g * g * g;
  const double gr_norm2 = r_grad[0] * r_grad[0] + r_grad[1] * r_grad[1] + r_grad[2] * r_grad[2];

  feat_5x4[0][0] = log1p(zr);
  feat_5x4[1][0] = g * r_grad[0];
  feat_5x4[2][0] = g * r_grad[1];
  feat_5x4[3][0] = g * r_grad[2];
  feat_5x4[4][0] = g * r_lap + dg * gr_norm2;

  const double gg0 = dg * r_grad[0];
  const double gg1 = dg * r_grad[1];
  const double gg2 = dg * r_grad[2];
  const double lap_g = dg * r_lap + d2g * gr_norm2;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    feat_5x4[0][1 + a] = u_val[a] * g;
    const double gu0 = u_grad[0][a], gu1 = u_grad[1][a], gu2 = u_grad[2][a];
    feat_5x4[1][1 + a] = gu0 * g + u_val[a] * gg0;
    feat_5x4[2][1 + a] = gu1 * g + u_val[a] * gg1;
    feat_5x4[3][1 + a] = gu2 * g + u_val[a] * gg2;
    feat_5x4[4][1 + a] =
        u_lap[a] * g + u_val[a] * lap_g + 2.0 * (gu0 * gg0 + gu1 * gg1 + gu2 * gg2);
  }
}

// =============================================================================
// 3. Warp-Cooperative RMSNorm Forward & VJP Primitives
// =============================================================================

template <typename T>
__device__ __forceinline__ void rmsnorm_forward_row(const T* __restrict__ x_row,
                                                    const T* __restrict__ gamma,
                                                    std::size_t C,
                                                    double eps,
                                                    T* __restrict__ y_row,
                                                    int lane) noexcept {
  const double inv_c = 1.0 / static_cast<double>(C);
  double sum_u2 = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32u) {
    const double u = static_cast<double>(x_row[c]);
    sum_u2 = fma(u, u, sum_u2);
  }
  const double s = rsqrt(warp_sum(sum_u2) * inv_c + eps);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32u) {
    const double g = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    y_row[c] = static_cast<T>(g * (static_cast<double>(x_row[c]) * s));
  }
}

template <typename T>
__device__ __forceinline__ void rmsnorm_vjp_row(const T* __restrict__ x_row,
                                                const T* __restrict__ gamma,
                                                const T* __restrict__ dy_row,
                                                std::size_t C,
                                                double eps,
                                                T* __restrict__ dx_row,
                                                T* __restrict__ xhat_dy_out,
                                                bool accum_dx,
                                                int lane) noexcept {
  const double inv_c = 1.0 / static_cast<double>(C);
  double sum_u2 = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32u) {
    const double u = static_cast<double>(x_row[c]);
    sum_u2 = fma(u, u, sum_u2);
  }
  const double s = rsqrt(warp_sum(sum_u2) * inv_c + eps);

  double sum_dxh_xh = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32u) {
    const double xh = static_cast<double>(x_row[c]) * s;
    const double dyc = static_cast<double>(dy_row[c]);
    if (xhat_dy_out != nullptr) {
      xhat_dy_out[c] = static_cast<T>(dyc * xh);
    }
    const double dxh = (gamma != nullptr) ? (dyc * static_cast<double>(gamma[c])) : dyc;
    sum_dxh_xh = fma(dxh, xh, sum_dxh_xh);
  }
  const double mean_dxh_xh = warp_sum(sum_dxh_xh) * inv_c;

  if (dx_row != nullptr) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32u) {
      const double xh = static_cast<double>(x_row[c]) * s;
      const double dyc = static_cast<double>(dy_row[c]);
      const double dxh = (gamma != nullptr) ? (dyc * static_cast<double>(gamma[c])) : dyc;
      const T val = static_cast<T>(s * (dxh - xh * mean_dxh_xh));
      dx_row[c] = accum_dx ? (dx_row[c] + val) : val;
    }
  }
}

}  // namespace ferminet::cuda::primitives
