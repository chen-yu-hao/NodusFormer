#include "ferminet/cuda/kernels.hpp"

#include <curand_kernel.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ferminet::cuda {

namespace {

constexpr unsigned int kFullWarpMask = 0xffffffffu;

__device__ __forceinline__ double warp_allreduce_sum(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(kFullWarpMask, val, offset);
  }
  return val;
}

__device__ __forceinline__ double warp_allreduce_max(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double other = __shfl_xor_sync(kFullWarpMask, val, offset);
    if (other > val)
      val = other;
  }
  return val;
}

// =============================================================================
// 1. Stateless Philox4x32-10 Kernels
// =============================================================================

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
  constexpr std::uint32_t kPhiloxM0 = 0xD2511F53u;
  constexpr std::uint32_t kPhiloxM1 = 0xCD9E8D57u;
  constexpr std::uint32_t kPhiloxW0 = 0x9E3779B9u;
  constexpr std::uint32_t kPhiloxW1 = 0xBB67AE85u;

#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const std::uint32_t hi0 = __umulhi(kPhiloxM0, ctr.x);
    const std::uint32_t lo0 = kPhiloxM0 * ctr.x;
    const std::uint32_t hi1 = __umulhi(kPhiloxM1, ctr.z);
    const std::uint32_t lo1 = kPhiloxM1 * ctr.z;
    ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    key.x += kPhiloxW0;
    key.y += kPhiloxW1;
  }
  return ctr;
}

__device__ __forceinline__ double u32_pair_to_open01(std::uint32_t lo, std::uint32_t hi) {
  const std::uint64_t u53 = ((static_cast<std::uint64_t>(hi) << 32) | lo) >> 11;
  return (static_cast<double>(u53) + 0.5) * 0x1.0p-53;  // strictly in (0, 1)
}

template <typename T>
__global__ void rng_uniform_kernel(T* out,
                                   std::size_t n,
                                   std::uint64_t seed,
                                   std::uint64_t step,
                                   std::uint64_t subseq) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t base = idx * 2;
  if (base >= n)
    return;

  const uint2 key = make_uint2(static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
  const uint4 ctr = make_uint4(static_cast<std::uint32_t>(idx), static_cast<std::uint32_t>(idx >> 32),
                               static_cast<std::uint32_t>(step ^ (subseq * 0x9E3779B97F4A7C15ULL)),
                               static_cast<std::uint32_t>((step >> 32) ^ subseq));
  const uint4 r = philox4x32_10(ctr, key);
  out[base] = static_cast<T>(u32_pair_to_open01(r.x, r.y));
  if (base + 1 < n) {
    out[base + 1] = static_cast<T>(u32_pair_to_open01(r.z, r.w));
  }
}

template <typename T>
__global__ void rng_normal_kernel(T* out,
                                  std::size_t n,
                                  std::uint64_t seed,
                                  std::uint64_t step,
                                  std::uint64_t subseq,
                                  T mean,
                                  T stddev) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t base = idx * 2;
  if (base >= n)
    return;

  const uint2 key =
      make_uint2(static_cast<std::uint32_t>(seed ^ 0xA5A5A5A5ULL), static_cast<std::uint32_t>(seed >> 32));
  const uint4 ctr = make_uint4(static_cast<std::uint32_t>(idx), static_cast<std::uint32_t>(idx >> 32),
                               static_cast<std::uint32_t>(step ^ (subseq * 0xBF58476D1CE4E5B9ULL)),
                               static_cast<std::uint32_t>((step >> 32) ^ subseq));
  const uint4 r = philox4x32_10(ctr, key);
  const double u1 = u32_pair_to_open01(r.x, r.y);
  const double u2 = u32_pair_to_open01(r.z, r.w);
  const double mag = std::sqrt(-2.0 * std::log(u1));
  const double angle = 6.283185307179586476925286766559 * u2;
  double s = 0.0, c = 0.0;
  sincos(angle, &s, &c);
  out[base] = static_cast<T>(static_cast<double>(mean) + static_cast<double>(stddev) * mag * c);
  if (base + 1 < n) {
    out[base + 1] = static_cast<T>(static_cast<double>(mean) + static_cast<double>(stddev) * mag * s);
  }
}

// =============================================================================
// 2. Coordinate Seeding & Structural Jet Kernels
// =============================================================================

template <typename T>
__global__ void seed_coordinates_jet_kernel(const T* positions, const T* metric_chol_LT, DeviceJetView<T> out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = out.batch_size();
  const std::size_t D = out.coord_dim();
  const std::size_t planes = D + 2;
  const std::size_t total = B * planes * D;
  if (idx >= total)
    return;

  const std::size_t m = idx % D;
  const std::size_t tmp = idx / D;
  const std::size_t p = tmp % planes;
  const std::size_t b = tmp / planes;

  T val = T(0);
  if (p == 0) {
    val = positions[b * D + m];
  } else if (p <= D) {
    const std::size_t d = p - 1;
    if (metric_chol_LT == nullptr) {
      val = (d == m) ? T(1) : T(0);
    } else {
      const std::size_t e_m = m / 3;
      const std::size_t e_d = d / 3;
      if (e_m == e_d) {
        const std::size_t ne = D / 3;
        const std::size_t a = m % 3;
        const std::size_t col = d % 3;
        val = metric_chol_LT[(b * ne + e_m) * 9 + 3 * a + col];
      }
    }
  }
  out.data()[idx] = val;
}

template <typename T>
__global__ void add_vec_kernel(const T* a, const T* b, T* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = a[i] + b[i];
}

template <typename T>
__global__ void add_bias_jet_kernel(const T* bias, DeviceJetView<T> x) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = x.batch_size();
  const std::size_t M = x.flat_dim();
  const std::size_t C = x.channels();
  if (idx >= B * M)
    return;
  const std::size_t b = idx / M;
  const std::size_t m = idx % M;
  x.val_ptr(b)[m] += bias[m % C];
}

// =============================================================================
// 3. Batched Matmul Jet Permute/Scatter Helpers (O(1) Launches!)
// =============================================================================

/// Add transposed `[B_eff, D, N, M]` (`Tmp`) into `C_grad` `[B_eff, D, M, N]` (inside `C` planes `1..D`).
template <typename T>
__global__ void add_transposed_grad_kernel(const T* tmp_bdnm,
                                           std::size_t B_eff,
                                           std::size_t D,
                                           std::size_t M,
                                           std::size_t N,
                                           DeviceJetView<T> C) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_eff * D * M * N;
  if (idx >= total)
    return;
  const std::size_t n = idx % N;
  std::size_t rem = idx / N;
  const std::size_t m = rem % M;
  rem /= M;
  const std::size_t d = rem % D;
  const std::size_t bh = rem / D;

  C.grad_ptr(bh, d)[m * N + n] += tmp_bdnm[((bh * D + d) * N + n) * M + m];
}

/// Add `[B_eff, M, D, N]` (`Tmp`) into `C_grad` `[B_eff, D, M, N]`.
template <typename T>
__global__ void add_bmdn_to_cgrad_kernel(const T* tmp_bmdn,
                                         std::size_t B_eff,
                                         std::size_t D,
                                         std::size_t M,
                                         std::size_t N,
                                         DeviceJetView<T> C) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_eff * D * M * N;
  if (idx >= total)
    return;
  const std::size_t n = idx % N;
  std::size_t rem = idx / N;
  const std::size_t m = rem % M;
  rem /= M;
  const std::size_t d = rem % D;
  const std::size_t bh = rem / D;

  C.grad_ptr(bh, d)[m * N + n] += tmp_bmdn[((bh * M + m) * D + d) * N + n];
}

// =============================================================================
// 4. Register-Fused Elementwise Nonlinearity Jet & VJP Kernels
// =============================================================================

enum class UnaryOpKind {
  kTanh,
  kSilu,
  kGelu,
  kSoftplus,
  kExp,
};

template <UnaryOpKind Op>
__device__ __forceinline__ void eval_unary_scalar(double x, double& y, double& d1, double& d2) {
  if constexpr (Op == UnaryOpKind::kTanh) {
    const double t = std::tanh(x);
    y = t;
    d1 = 1.0 - t * t;
    d2 = -2.0 * t * d1;
  } else if constexpr (Op == UnaryOpKind::kSilu) {
    const double s = (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
    const double om = 1.0 - s;
    y = x * s;
    d1 = s * (1.0 + x * om);
    d2 = s * om * (2.0 + x * (1.0 - 2.0 * s));
  } else if constexpr (Op == UnaryOpKind::kGelu) {
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
    constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
    const double cdf = 0.5 * erfc(-x * kInvSqrt2);
    const double pdf = kInvSqrt2Pi * std::exp(-0.5 * x * x);
    y = x * cdf;
    d1 = cdf + x * pdf;
    d2 = (2.0 - x * x) * pdf;
  } else if constexpr (Op == UnaryOpKind::kSoftplus) {
    y = fmax(x, 0.0) + log1p(std::exp(-std::abs(x)));
    const double s = (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
    d1 = s;
    d2 = s * (1.0 - s);
  } else if constexpr (Op == UnaryOpKind::kExp) {
    const double e = std::exp(x);
    y = e;
    d1 = e;
    d2 = e;
  }
}

template <typename T, UnaryOpKind Op>
__global__ void unary_jet_kernel(ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t b = blockIdx.y;
  const std::size_t M = in.flat_dim();
  if (b >= in.batch_size() || m >= M)
    return;

  const std::size_t D = in.coord_dim();
  const T* in_w = in.walker_ptr(b);
  T* out_w = out.walker_ptr(b);

  double y = 0.0, d1 = 0.0, d2 = 0.0;
  eval_unary_scalar<Op>(static_cast<double>(in_w[m]), y, d1, d2);
  out_w[m] = static_cast<T>(y);

  double gn2 = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const std::size_t off = (1 + d) * M + m;
    const double g = static_cast<double>(in_w[off]);
    out_w[off] = static_cast<T>(d1 * g);
    gn2 = fma(g, g, gn2);
  }
  const std::size_t lap_off = (D + 1) * M + m;
  const double in_lap = static_cast<double>(in_w[lap_off]);
  out_w[lap_off] = static_cast<T>(fma(d1, in_lap, d2 * gn2));
}

template <typename T, UnaryOpKind Op>
__global__ void unary_vjp_kernel(const T* x, const T* dy, T* dx, std::size_t n, bool accum) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  double y = 0.0, d1 = 0.0, d2 = 0.0;
  eval_unary_scalar<Op>(static_cast<double>(x[i]), y, d1, d2);
  const T res = static_cast<T>(static_cast<double>(dy[i]) * d1);
  dx[i] = accum ? (dx[i] + res) : res;
}

template <typename T>
__global__ void tanh_vjp_from_output_kernel(const T* y, const T* dy, T* dx, std::size_t n, bool accum) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const T yi = y[i];
  const T res = dy[i] * (T(1) - yi * yi);
  dx[i] = accum ? (dx[i] + res) : res;
}

template <typename T>
__global__ void mul_jet_kernel(ConstDeviceJetView<T> a, ConstDeviceJetView<T> b, DeviceJetView<T> out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t w = blockIdx.y;
  const std::size_t M = a.flat_dim();
  if (w >= a.batch_size() || m >= M)
    return;

  const std::size_t D = a.coord_dim();
  const T* aw = a.walker_ptr(w);
  const T* bw = b.walker_ptr(w);
  T* ow = out.walker_ptr(w);

  const double av = static_cast<double>(aw[m]);
  const double bv = static_cast<double>(bw[m]);
  double gdot = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const std::size_t off = (1 + d) * M + m;
    const double ga = static_cast<double>(aw[off]);
    const double gb = static_cast<double>(bw[off]);
    gdot = fma(ga, gb, gdot);
    ow[off] = static_cast<T>(ga * bv + av * gb);
  }
  const std::size_t lap_off = (D + 1) * M + m;
  const double al = static_cast<double>(aw[lap_off]);
  const double bl = static_cast<double>(bw[lap_off]);
  ow[m] = static_cast<T>(av * bv);
  ow[lap_off] = static_cast<T>(al * bv + av * bl + 2.0 * gdot);
}

template <typename T>
__global__ void mul_vjp_kernel(const T* a, const T* b, const T* dout, T* da, T* db, std::size_t n, bool accum) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const T av = a[i];
  const T bv = b[i];
  const T g = dout[i];
  if (da != nullptr)
    da[i] = accum ? (da[i] + g * bv) : (g * bv);
  if (db != nullptr)
    db[i] = accum ? (db[i] + g * av) : (g * av);
}

// =============================================================================
// 5. Batched Linear VJP Helpers (Column Reduction, KFAC Bias Border, SPRING Scatter)
// =============================================================================

template <typename T>
__global__ void kfac_bias_border_scatter_kernel(const T* col_mean,
                                                std::size_t cin,
                                                DeviceMatrixView<T> A_acc,
                                                T scale_a) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i > cin)
    return;
  if (i == cin) {
    A_acc(cin, cin) += scale_a;
    return;
  }
  const T v = col_mean[i];
  A_acc(i, cin) += v;
  A_acc(cin, i) += v;
}

template <typename T>
__global__ void scale_contiguous_walkers_kernel(const T* src,
                                                const T* walker_weights,
                                                std::size_t elements_per_walker,
                                                T* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= elements_per_walker)
    return;
  const std::size_t offset = blockIdx.y * elements_per_walker + i;
  dst[offset] = walker_weights[blockIdx.y] * src[offset];
}

template <typename T>
__global__ void scale_walker_rows_kernel(ConstDeviceMatrixView<T> src,
                                         const T* walker_weights,
                                         std::size_t B,
                                         std::size_t T_tok,
                                         T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t Cout = src.cols();
  const std::size_t total = B * T_tok * Cout;
  if (idx >= total)
    return;
  const std::size_t c = idx % Cout;
  const std::size_t bt = idx / Cout;
  const std::size_t b = bt / T_tok;
  dst[idx] = walker_weights[b] * src(bt, c);
}

template <typename T>
__global__ void scatter_spring_b_kernel(ConstDeviceMatrixView<T> dY,
                                        std::size_t B,
                                        std::size_t T_tok,
                                        DeviceMatrixView<T> dO,
                                        std::size_t b_offset) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t cout = dY.cols();
  if (idx >= B * cout)
    return;
  const std::size_t b = idx / cout;
  const std::size_t c = idx % cout;
  T sum = T(0);
  for (std::size_t t = 0; t < T_tok; ++t) {
    sum += dY(b * T_tok + t, c);
  }
  dO(b, b_offset + c) = sum;
}

// =============================================================================
// 6. Warp-Reduced LayerNorm, Softmax & Multi-Head Attention Kernels
// =============================================================================

/// 1 warp (32 threads) per `(b, t)` token row! Supports arbitrary channel width `C` via
/// dynamic workspace or register chunking (`MAX_PER_LANE = 16` -> `C <= 512` in pure registers!).
template <typename T, int kMaxPerLane = 16>
__global__ void layernorm_jet_warp_kernel(ConstDeviceJetView<T> in,
                                          const T* gamma,
                                          const T* beta,
                                          double eps,
                                          DeviceJetView<T> out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t B = in.batch_size();
  const std::size_t T_tok = in.num_tokens();
  const std::size_t C = in.channels();
  const std::size_t D = in.coord_dim();
  if (warp_id >= B * T_tok || C == 0)
    return;

  const std::size_t b = warp_id / T_tok;
  const std::size_t t = warp_id % T_tok;
  const std::size_t row_off = t * C;
  const double inv_c = 1.0 / static_cast<double>(C);

  const T* x_row = in.val_ptr(b) + row_off;
  const T* lx_row = in.lap_ptr(b) + row_off;
  T* y_row = out.val_ptr(b) + row_off;
  T* ly_row = out.lap_ptr(b) + row_off;

  double u_reg[kMaxPerLane];
  double lap_u_reg[kMaxPerLane];
  double gn2_u_reg[kMaxPerLane];
  double cross_reg[kMaxPerLane];

  double sum_x = 0.0;
  double sum_lx = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    sum_x += static_cast<double>(x_row[c]);
    sum_lx += static_cast<double>(lx_row[c]);
  }
  const double mean = warp_allreduce_sum(sum_x) * inv_c;
  const double mean_lap = warp_allreduce_sum(sum_lx) * inv_c;

  double sum_u2 = 0.0;
  int n_items = 0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double uc = static_cast<double>(x_row[c]) - mean;
    u_reg[n_items] = uc;
    lap_u_reg[n_items] = static_cast<double>(lx_row[c]) - mean_lap;
    gn2_u_reg[n_items] = 0.0;
    cross_reg[n_items] = 0.0;
    sum_u2 = fma(uc, uc, sum_u2);
    ++n_items;
  }
  const double var = warp_allreduce_sum(sum_u2) * inv_c;
  const double s = rsqrt(var + eps);
  const double s3 = s * s * s;
  const double s5 = s3 * s * s;

  double dv_norm2 = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const T* gx_row = in.grad_ptr(b, d) + row_off;
    T* gy_row = out.grad_ptr(b, d) + row_off;

    double sum_gx = 0.0;
    double sum_u_gx = 0.0;
    int idx = 0;
    for (std::size_t c = lane; c < C; c += 32, ++idx) {
      const double gxc = static_cast<double>(gx_row[c]);
      sum_gx += gxc;
      sum_u_gx = fma(u_reg[idx], gxc, sum_u_gx);
    }
    const double d_mu = warp_allreduce_sum(sum_gx) * inv_c;
    const double dv = 2.0 * inv_c * warp_allreduce_sum(sum_u_gx);
    dv_norm2 = fma(dv, dv, dv_norm2);
    const double ds = -0.5 * s3 * dv;

    idx = 0;
    for (std::size_t c = lane; c < C; c += 32, ++idx) {
      const double du = static_cast<double>(gx_row[c]) - d_mu;
      gn2_u_reg[idx] = fma(du, du, gn2_u_reg[idx]);
      cross_reg[idx] = fma(ds, du, cross_reg[idx]);
      const double dxh = ds * u_reg[idx] + s * du;
      const double g_sc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
      gy_row[c] = static_cast<T>(g_sc * dxh);
    }
  }

  double local_lap_v = 0.0;
  for (int idx = 0; idx < n_items; ++idx) {
    local_lap_v += gn2_u_reg[idx] + u_reg[idx] * lap_u_reg[idx];
  }
  const double lap_v = 2.0 * inv_c * warp_allreduce_sum(local_lap_v);
  const double lap_s = 0.75 * s5 * dv_norm2 - 0.5 * s3 * lap_v;

  int idx = 0;
  for (std::size_t c = lane; c < C; c += 32, ++idx) {
    const double g_sc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    const double b_off = (beta != nullptr) ? static_cast<double>(beta[c]) : 0.0;
    y_row[c] = static_cast<T>(g_sc * (s * u_reg[idx]) + b_off);
    const double lap_xh = lap_s * u_reg[idx] + 2.0 * cross_reg[idx] + s * lap_u_reg[idx];
    ly_row[c] = static_cast<T>(g_sc * lap_xh);
  }
}

template <typename T, int kMaxPerLane = 16>
__global__ void rmsnorm_jet_warp_kernel(ConstDeviceJetView<T> in, const T* gamma, double eps, DeviceJetView<T> out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t B = in.batch_size();
  const std::size_t T_tok = in.num_tokens();
  const std::size_t C = in.channels();
  const std::size_t D = in.coord_dim();
  if (warp_id >= B * T_tok || C == 0)
    return;

  const std::size_t b = warp_id / T_tok;
  const std::size_t t = warp_id % T_tok;
  const std::size_t row_off = t * C;
  const double inv_c = 1.0 / static_cast<double>(C);

  const T* x_row = in.val_ptr(b) + row_off;
  const T* lx_row = in.lap_ptr(b) + row_off;
  T* y_row = out.val_ptr(b) + row_off;
  T* ly_row = out.lap_ptr(b) + row_off;

  double u_reg[kMaxPerLane];
  double lap_u_reg[kMaxPerLane];
  double gn2_u_reg[kMaxPerLane];
  double cross_reg[kMaxPerLane];

  double sum_u2 = 0.0;
  int n_items = 0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double uc = static_cast<double>(x_row[c]);
    u_reg[n_items] = uc;
    lap_u_reg[n_items] = static_cast<double>(lx_row[c]);
    gn2_u_reg[n_items] = 0.0;
    cross_reg[n_items] = 0.0;
    sum_u2 = fma(uc, uc, sum_u2);
    ++n_items;
  }
  const double ms = warp_allreduce_sum(sum_u2) * inv_c;
  const double s = rsqrt(ms + eps);
  const double s3 = s * s * s;
  const double s5 = s3 * s * s;

  double dv_norm2 = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const T* gx_row = in.grad_ptr(b, d) + row_off;
    T* gy_row = out.grad_ptr(b, d) + row_off;

    double sum_u_gx = 0.0;
    int idx = 0;
    for (std::size_t c = lane; c < C; c += 32, ++idx) {
      const double gxc = static_cast<double>(gx_row[c]);
      sum_u_gx = fma(u_reg[idx], gxc, sum_u_gx);
    }
    const double dv = 2.0 * inv_c * warp_allreduce_sum(sum_u_gx);
    dv_norm2 = fma(dv, dv, dv_norm2);
    const double ds = -0.5 * s3 * dv;

    idx = 0;
    for (std::size_t c = lane; c < C; c += 32, ++idx) {
      const double du = static_cast<double>(gx_row[c]);
      gn2_u_reg[idx] = fma(du, du, gn2_u_reg[idx]);
      cross_reg[idx] = fma(ds, du, cross_reg[idx]);
      const double dxh = ds * u_reg[idx] + s * du;
      const double g_sc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
      gy_row[c] = static_cast<T>(g_sc * dxh);
    }
  }

  double local_lap_v = 0.0;
  for (int idx = 0; idx < n_items; ++idx) {
    local_lap_v += gn2_u_reg[idx] + u_reg[idx] * lap_u_reg[idx];
  }
  const double lap_v = 2.0 * inv_c * warp_allreduce_sum(local_lap_v);
  const double lap_s = 0.75 * s5 * dv_norm2 - 0.5 * s3 * lap_v;

  int idx = 0;
  for (std::size_t c = lane; c < C; c += 32, ++idx) {
    const double g_sc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    y_row[c] = static_cast<T>(g_sc * (s * u_reg[idx]));
    const double lap_xh = lap_s * u_reg[idx] + 2.0 * cross_reg[idx] + s * lap_u_reg[idx];
    ly_row[c] = static_cast<T>(g_sc * lap_xh);
  }
}

template <typename T>
__global__ void rmsnorm_vjp_warp_kernel(ConstDeviceMatrixView<T> X,
                                        const T* gamma,
                                        double eps,
                                        ConstDeviceMatrixView<T> dY,
                                        DeviceMatrixView<T> dX,
                                        T* xhat_store,
                                        bool accum_dx) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t rows = X.rows();
  const std::size_t C = X.cols();
  if (row >= rows || C == 0)
    return;

  const double inv_c = 1.0 / static_cast<double>(C);
  double sum_u2 = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double u = static_cast<double>(X(row, c));
    sum_u2 = fma(u, u, sum_u2);
  }
  const double s = rsqrt(warp_allreduce_sum(sum_u2) * inv_c + eps);

  double sum_dxh_xh = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = static_cast<double>(X(row, c)) * s;
    const double dyc = static_cast<double>(dY(row, c));
    if (xhat_store != nullptr) {
      xhat_store[row * C + c] = static_cast<T>(dyc * xh);
    }
    const double dxh = (gamma != nullptr) ? (dyc * static_cast<double>(gamma[c])) : dyc;
    sum_dxh_xh = fma(dxh, xh, sum_dxh_xh);
  }
  const double mean_dxh_xh = warp_allreduce_sum(sum_dxh_xh) * inv_c;

  if (!dX.empty()) {
    for (std::size_t c = lane; c < C; c += 32) {
      const double xh = static_cast<double>(X(row, c)) * s;
      const double dyc = static_cast<double>(dY(row, c));
      const double dxh = (gamma != nullptr) ? (dyc * static_cast<double>(gamma[c])) : dyc;
      const T val = static_cast<T>(s * (dxh - xh * mean_dxh_xh));
      dX(row, c) = accum_dx ? (dX(row, c) + val) : val;
    }
  }
}

template <typename T>
__global__ void layernorm_vjp_warp_kernel(ConstDeviceMatrixView<T> X,
                                          const T* gamma,
                                          double eps,
                                          ConstDeviceMatrixView<T> dY,
                                          DeviceMatrixView<T> dX,
                                          T* xhat_store,
                                          bool accum_dx) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t rows = X.rows();
  const std::size_t C = X.cols();
  if (row >= rows || C == 0)
    return;

  const double inv_c = 1.0 / static_cast<double>(C);
  double sum_x = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    sum_x += static_cast<double>(X(row, c));
  }
  const double mean = warp_allreduce_sum(sum_x) * inv_c;

  double sum_u2 = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double u = static_cast<double>(X(row, c)) - mean;
    sum_u2 = fma(u, u, sum_u2);
  }
  const double s = rsqrt(warp_allreduce_sum(sum_u2) * inv_c + eps);

  double sum_dxh = 0.0;
  double sum_dxh_xh = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(X(row, c)) - mean) * s;
    const double dyc = static_cast<double>(dY(row, c));
    if (xhat_store != nullptr) {
      xhat_store[row * C + c] = static_cast<T>(dyc * xh);
    }
    const double dxh = (gamma != nullptr) ? (dyc * static_cast<double>(gamma[c])) : dyc;
    sum_dxh += dxh;
    sum_dxh_xh = fma(dxh, xh, sum_dxh_xh);
  }
  const double mean_dxh = warp_allreduce_sum(sum_dxh) * inv_c;
  const double mean_dxh_xh = warp_allreduce_sum(sum_dxh_xh) * inv_c;

  if (!dX.empty()) {
    for (std::size_t c = lane; c < C; c += 32) {
      const double xh = (static_cast<double>(X(row, c)) - mean) * s;
      const double dyc = static_cast<double>(dY(row, c));
      const double dxh = (gamma != nullptr) ? (dyc * static_cast<double>(gamma[c])) : dyc;
      const T val = static_cast<T>(s * (dxh - mean_dxh - xh * mean_dxh_xh));
      dX(row, c) = accum_dx ? (dX(row, c) + val) : val;
    }
  }
}

template <typename T, int kMaxPerLane = 16>
__global__ void softmax_jet_warp_kernel(ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t B = in.batch_size();
  const std::size_t T_tok = in.num_tokens();
  const std::size_t K = in.channels();
  const std::size_t D = in.coord_dim();
  if (warp_id >= B * T_tok || K == 0)
    return;

  const std::size_t b = warp_id / T_tok;
  const std::size_t t = warp_id % T_tok;
  const std::size_t row_off = t * K;

  const T* s_row = in.val_ptr(b) + row_off;
  const T* ls_row = in.lap_ptr(b) + row_off;
  T* p_out = out.val_ptr(b) + row_off;
  T* lp_out = out.lap_ptr(b) + row_off;

  double p_reg[kMaxPerLane];
  double q_reg[kMaxPerLane];

  double local_max = -1.0e300;
  for (std::size_t k = lane; k < K; k += 32) {
    const double v = static_cast<double>(s_row[k]);
    if (v > local_max)
      local_max = v;
  }
  const double max_s = warp_allreduce_max(local_max);

  double local_sum = 0.0;
  int n_items = 0;
  for (std::size_t k = lane; k < K; k += 32) {
    const double ek = std::exp(static_cast<double>(s_row[k]) - max_s);
    p_reg[n_items] = ek;
    q_reg[n_items] = static_cast<double>(ls_row[k]);
    local_sum += ek;
    ++n_items;
  }
  const double inv_sum = 1.0 / warp_allreduce_sum(local_sum);
  for (int idx = 0; idx < n_items; ++idx) {
    p_reg[idx] *= inv_sum;
  }

  for (std::size_t d = 0; d < D; ++d) {
    const T* gs_row = in.grad_ptr(b, d) + row_off;
    T* gp_row = out.grad_ptr(b, d) + row_off;

    double local_gbar = 0.0;
    int idx = 0;
    for (std::size_t k = lane; k < K; k += 32, ++idx) {
      local_gbar = fma(p_reg[idx], static_cast<double>(gs_row[k]), local_gbar);
    }
    const double g_bar = warp_allreduce_sum(local_gbar);

    idx = 0;
    for (std::size_t k = lane; k < K; k += 32, ++idx) {
      const double u_dk = static_cast<double>(gs_row[k]) - g_bar;
      q_reg[idx] = fma(u_dk, u_dk, q_reg[idx]);
      gp_row[k] = static_cast<T>(p_reg[idx] * u_dk);
    }
  }

  double local_qbar = 0.0;
  for (int idx = 0; idx < n_items; ++idx) {
    local_qbar = fma(p_reg[idx], q_reg[idx], local_qbar);
  }
  const double q_bar = warp_allreduce_sum(local_qbar);

  int idx = 0;
  for (std::size_t k = lane; k < K; k += 32, ++idx) {
    p_out[k] = static_cast<T>(p_reg[idx]);
    lp_out[k] = static_cast<T>(p_reg[idx] * (q_reg[idx] - q_bar));
  }
}

template <typename T>
__global__ void softmax_fwd_warp_kernel(ConstDeviceMatrixView<T> S, DeviceMatrixView<T> P) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t rows = S.rows();
  const std::size_t K = S.cols();
  if (row >= rows || K == 0)
    return;

  double local_max = -1.0e300;
  for (std::size_t k = lane; k < K; k += 32) {
    const double v = static_cast<double>(S(row, k));
    if (v > local_max)
      local_max = v;
  }
  const double max_s = warp_allreduce_max(local_max);

  double local_sum = 0.0;
  for (std::size_t k = lane; k < K; k += 32) {
    local_sum += std::exp(static_cast<double>(S(row, k)) - max_s);
  }
  const double inv_sum = 1.0 / warp_allreduce_sum(local_sum);
  for (std::size_t k = lane; k < K; k += 32) {
    P(row, k) = static_cast<T>(std::exp(static_cast<double>(S(row, k)) - max_s) * inv_sum);
  }
}

template <typename T>
__global__ void softmax_vjp_from_probs_warp_kernel(ConstDeviceMatrixView<T> P,
                                                   ConstDeviceMatrixView<T> dP,
                                                   DeviceMatrixView<T> dS,
                                                   bool accum) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t rows = P.rows();
  const std::size_t K = P.cols();
  if (row >= rows || K == 0)
    return;

  double local_dot = 0.0;
  for (std::size_t k = lane; k < K; k += 32) {
    local_dot = fma(static_cast<double>(P(row, k)), static_cast<double>(dP(row, k)), local_dot);
  }
  const double dot_p_dp = warp_allreduce_sum(local_dot);

  for (std::size_t k = lane; k < K; k += 32) {
    const double pk = static_cast<double>(P(row, k));
    const double dpk = static_cast<double>(dP(row, k));
    const T val = static_cast<T>(pk * (dpk - dot_p_dp));
    dS(row, k) = accum ? (dS(row, k) + val) : val;
  }
}

/// Split heads on Jet `[B, P, T_tok, H, d_h]` -> `[B * H, P, T_tok, d_h]`.
template <typename T>
__global__ void split_jet_heads_kernel(const T* src,
                                       T* dst,
                                       std::size_t B,
                                       std::size_t planes,
                                       std::size_t T_tok,
                                       std::size_t H,
                                       std::size_t dh) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * H * planes * T_tok * dh;
  if (idx >= total)
    return;

  const std::size_t c = idx % dh;
  std::size_t rem = idx / dh;
  const std::size_t t = rem % T_tok;
  rem /= T_tok;
  const std::size_t p = rem % planes;
  rem /= planes;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t src_idx = (((b * planes + p) * T_tok + t) * H + h) * dh + c;
  dst[idx] = src[src_idx];
}

/// Merge heads on Jet `[B * H, P, T_tok, d_h]` -> `[B, P, T_tok, H, d_h]`.
template <typename T>
__global__ void merge_jet_heads_kernel(const T* src,
                                       T* dst,
                                       std::size_t B,
                                       std::size_t planes,
                                       std::size_t T_tok,
                                       std::size_t H,
                                       std::size_t dh) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B * planes * T_tok * H * dh;
  if (idx >= total)
    return;

  const std::size_t c = idx % dh;
  std::size_t rem = idx / dh;
  const std::size_t h = rem % H;
  rem /= H;
  const std::size_t t = rem % T_tok;
  rem /= T_tok;
  const std::size_t p = rem % planes;
  const std::size_t b = rem / planes;

  const std::size_t src_idx = (((b * H + h) * planes + p) * T_tok + t) * dh + c;
  dst[idx] = src[src_idx];
}

// Assign one CTA tile to a (walker, head). The dense and interleaved
// layouts both have contiguous head channels, so aligned heads move in
// 16-byte transactions and no per-element walker/plane division is needed.
template <class Pack, bool Merge, bool WideGrad>
__global__ void transpose_head_tiles(const Pack* src,
                                     Pack* dst,
                                     int heads,
                                     int width,
                                     std::size_t rows,
                                     std::size_t tiles,
                                     std::size_t combined_stride,
                                     std::size_t token_heads) {
  const std::size_t hbatch = blockIdx.x / tiles;
  const std::size_t elem = (blockIdx.x - hbatch * tiles) * blockDim.x + threadIdx.x;
  if (elem >= rows * width)
    return;
  const std::size_t row = elem / width;
  const std::size_t headmajor = hbatch * rows * width + elem;
  auto group = hbatch % heads;
  if constexpr (WideGrad) {
    // Output groups are (head, token); input groups are (token, head).
    const auto tokens = heads / token_heads;
    group = (group % tokens) * token_heads + group / tokens;
  }
  const std::size_t interleaved = hbatch / heads * combined_stride + (row * heads + group) * width + elem % width;
  if constexpr (Merge)
    dst[interleaved] = src[headmajor];
  else
    dst[headmajor] = src[interleaved];
}

template <bool Merge, bool WideGrad = false, class T>
void transpose_attention_planes(CudaContext& ctx,
                                const T* src,
                                T* dst,
                                std::size_t batch,
                                std::size_t heads,
                                std::size_t width,
                                std::size_t rows,
                                std::size_t combined_stride,
                                std::size_t token_heads = 1) {
  const auto launch = [&](auto* packed_dst, const auto* packed_src) {
    using Pack = std::remove_pointer_t<decltype(packed_dst)>;
    constexpr auto elements_per_pack = sizeof(Pack) / sizeof(T);
    const auto packed_width = width / elements_per_pack;
    const auto tiles = (rows * packed_width + 255) / 256;
    transpose_head_tiles<Pack, Merge, WideGrad><<<batch * heads * tiles, 256, 0, ctx.stream()>>>(
        packed_src, packed_dst, heads, packed_width, rows, tiles, combined_stride / elements_per_pack, token_heads);
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  if (width % (sizeof(uint4) / sizeof(T)) == 0 && reinterpret_cast<std::uintptr_t>(src) % alignof(uint4) == 0 &&
      reinterpret_cast<std::uintptr_t>(dst) % alignof(uint4) == 0) {
    launch(reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src));
  } else {
    launch(dst, src);
  }
}

template <bool Merge, class T>
void transpose_attention_heads(CudaContext& ctx, DeviceJetView<T> combined, DeviceJetView<T> split) {
  transpose_attention_planes<Merge>(ctx, Merge ? split.data() : combined.data(), Merge ? combined.data() : split.data(),
                                    combined.batch_size(), split.batch_size() / combined.batch_size(), split.channels(),
                                    combined.num_planes() * combined.num_tokens(), combined.walker_stride());
}

// [walker, coordinate, token, channel] -> [walker, token, coordinate, channel]
template <class T>
void pack_jet_gradients(CudaContext& ctx, ConstDeviceJetView<T> jet, T* packed, std::size_t heads = 1) {
  if (heads > 1) {
    transpose_attention_planes<false, true>(ctx, jet.grad_ptr(0, 0), packed, jet.batch_size(), jet.num_tokens() * heads,
                                            jet.channels() / heads, jet.coord_dim(), jet.walker_stride(), heads);
  } else {
    transpose_attention_planes<false>(ctx, jet.grad_ptr(0, 0), packed, jet.batch_size(), jet.num_tokens(),
                                      jet.channels(), jet.coord_dim(), jet.walker_stride());
  }
}

template <typename T>
__global__ void copy_or_accum_2d_kernel(const T* __restrict__ src,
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
  if (accum) {
    dst[r * dst_ld + c] += v;
  } else {
    dst[r * dst_ld + c] = v;
  }
}

template <typename T>
inline bool is_cublas_align4(const T* ptr, std::size_t ld) noexcept {
  if constexpr (!std::is_same_v<T, float>) {
    return true;
  } else {
    return (reinterpret_cast<std::uintptr_t>(ptr) % 16u == 0u) && (ld % 4u == 0u);
  }
}

// =============================================================================
// 7. Warp-Fused FP64-Promoted Slater `slogdet` + Inverse + `logdet_matmul` Kernels
// =============================================================================

template <typename T, int kMaxN, int kWarpsPerBlock>
__global__ void slater_lu_only_fp64_kernel(ConstDeviceJetView<T> A_mats, int N, double* signs_out, double* logabs_out) {
  __shared__ double smem_A[kWarpsPerBlock][kMaxN * kMaxN];
  __shared__ double smem_fac[kWarpsPerBlock][32];

  const int warp_in_block = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t mat_idx = static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
  if (mat_idx >= A_mats.batch_size())
    return;

  const int NN = N * N;
  double* s_A = smem_A[warp_in_block];
  double* s_fac = smem_fac[warp_in_block];

  const T* A_val = A_mats.val_ptr(mat_idx);
  for (int idx = lane; idx < NN; idx += 32) {
    s_A[idx] = static_cast<double>(A_val[idx]);
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;

  for (int p = 0; p < N; ++p) {
    double my_abs = (lane >= p && lane < N) ? std::abs(s_A[lane * N + p]) : -1.0;
    int my_row = lane;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const double other_abs = __shfl_xor_sync(kFullWarpMask, my_abs, offset);
      const int other_row = __shfl_xor_sync(kFullWarpMask, my_row, offset);
      if (other_abs > my_abs || (other_abs == my_abs && other_row < my_row)) {
        my_abs = other_abs;
        my_row = other_row;
      }
    }

    if (!(my_abs > 0.0)) {
      sign = 0.0;
      logabs = -INFINITY;
      break;
    }

    const int piv_row = my_row;
    if (piv_row != p) {
      sign = -sign;
      if (lane >= p && lane < N) {
        const double ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[piv_row * N + lane];
        s_A[piv_row * N + lane] = ta;
      }
      __syncwarp();
    }

    const double piv = s_A[p * N + p];
    if (piv < 0.0)
      sign = -sign;
    logabs += std::log(std::abs(piv));
    if (p + 1 < N) {
      const double inv_piv = 1.0 / piv;
      if (lane > p && lane < N) {
        s_fac[lane] = s_A[lane * N + p] * inv_piv;
      }
      __syncwarp();

      for (int idx = lane; idx < NN; idx += 32) {
        const int r = idx / N;
        const int c = idx % N;
        if (r > p && c > p) {
          s_A[idx] = fma(-s_fac[r], s_A[p * N + c], s_A[idx]);
        }
      }
      __syncwarp();
    }
  }

  if (lane == 0) {
    signs_out[mat_idx] = sign;
    logabs_out[mat_idx] = logabs;
  }
}

template <typename T, int kMaxN, int kWarpsPerBlock>
__global__ void slater_per_matrix_fp64_kernel(ConstDeviceJetView<T> A_mats,
                                              int N,
                                              double* signs_out,
                                              double* logabs_out,
                                              double* grads_out,
                                              double* laps_out,
                                              double* A_inv_T_out) {
  __shared__ double smem_A[kWarpsPerBlock][kMaxN * kMaxN];
  __shared__ double smem_inv[kWarpsPerBlock][kMaxN * kMaxN];
  __shared__ double smem_H[kWarpsPerBlock][kMaxN * kMaxN];
  __shared__ double smem_fac[kWarpsPerBlock][32];

  const int warp_in_block = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t mat_idx = static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
  if (mat_idx >= A_mats.batch_size())
    return;

  const int NN = N * N;
  const std::size_t D = A_mats.coord_dim();
  double* s_A = smem_A[warp_in_block];
  double* s_inv = smem_inv[warp_in_block];
  double* s_H = smem_H[warp_in_block];
  double* s_fac = smem_fac[warp_in_block];

  const T* A_val = A_mats.val_ptr(mat_idx);
  for (int idx = lane; idx < NN; idx += 32) {
    const int r = idx / N;
    const int c = idx % N;
    s_A[idx] = static_cast<double>(A_val[idx]);
    s_inv[idx] = (r == c) ? 1.0 : 0.0;
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;

  for (int p = 0; p < N; ++p) {
    double my_abs = (lane >= p && lane < N) ? std::abs(s_A[lane * N + p]) : -1.0;
    int my_row = lane;

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const double other_abs = __shfl_xor_sync(kFullWarpMask, my_abs, offset);
      const int other_row = __shfl_xor_sync(kFullWarpMask, my_row, offset);
      if (other_abs > my_abs || (other_abs == my_abs && other_row < my_row)) {
        my_abs = other_abs;
        my_row = other_row;
      }
    }

    if (!(my_abs > 0.0)) {
      singular = true;
      sign = 0.0;
      logabs = -INFINITY;
      break;
    }

    const int piv_row = my_row;
    if (piv_row != p) {
      sign = -sign;
      if (lane < N) {
        const double ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[piv_row * N + lane];
        s_A[piv_row * N + lane] = ta;

        const double ti = s_inv[p * N + lane];
        s_inv[p * N + lane] = s_inv[piv_row * N + lane];
        s_inv[piv_row * N + lane] = ti;
      }
      __syncwarp();
    }

    const double piv = s_A[p * N + p];
    if (piv < 0.0)
      sign = -sign;
    logabs += std::log(std::abs(piv));
    const double inv_piv = 1.0 / piv;
    __syncwarp();

    if (lane < N) {
      s_A[p * N + lane] = (lane == p) ? 1.0 : (s_A[p * N + lane] * inv_piv);
      s_inv[p * N + lane] *= inv_piv;
      s_fac[lane] = (lane == p) ? 0.0 : s_A[lane * N + p];
    }
    __syncwarp();

    for (int idx = lane; idx < NN; idx += 32) {
      const int r = idx / N;
      if (r != p) {
        const int c = idx % N;
        const double f = s_fac[r];
        s_A[idx] = (c == p) ? 0.0 : fma(-f, s_A[p * N + c], s_A[idx]);
        s_inv[idx] = fma(-f, s_inv[p * N + c], s_inv[idx]);
      }
    }
    __syncwarp();
  }

  if (lane == 0) {
    signs_out[mat_idx] = sign;
    logabs_out[mat_idx] = logabs;
  }

  if (singular) {
    if (A_inv_T_out != nullptr) {
      for (int idx = lane; idx < NN; idx += 32) {
        A_inv_T_out[mat_idx * static_cast<std::size_t>(NN) + idx] = 0.0;
      }
    }
    if (grads_out != nullptr) {
      for (std::size_t d = lane; d < D; d += 32) {
        grads_out[mat_idx * D + d] = 0.0;
      }
    }
    if (laps_out != nullptr && lane == 0) {
      laps_out[mat_idx] = 0.0;
    }
    return;
  }

  if (A_inv_T_out != nullptr) {
    for (int idx = lane; idx < NN; idx += 32) {
      const int i = idx / N;
      const int j = idx % N;
      A_inv_T_out[mat_idx * static_cast<std::size_t>(NN) + idx] = s_inv[j * N + i];
    }
  }

  if (grads_out == nullptr && laps_out == nullptr)
    return;

  const T* A_lap = A_mats.lap_ptr(mat_idx);
  double local_tr_lap = 0.0;
  for (int idx = lane; idx < NN; idx += 32) {
    const int i = idx / N;
    const int j = idx % N;
    local_tr_lap = fma(s_inv[j * N + i], static_cast<double>(A_lap[idx]), local_tr_lap);
  }
  const double tr_ainv_lap = warp_allreduce_sum(local_tr_lap);

  double sum_tr_h2 = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const T* dA = A_mats.grad_ptr(mat_idx, d);
    for (int idx = lane; idx < NN; idx += 32) {
      s_A[idx] = static_cast<double>(dA[idx]);
    }
    __syncwarp();

    double local_tr_h = 0.0;
    for (int idx = lane; idx < NN; idx += 32) {
      const int i = idx / N;
      const int j = idx % N;
      double acc = 0.0;
      for (int m = 0; m < N; ++m) {
        acc = fma(s_A[i * N + m], s_inv[m * N + j], acc);
      }
      s_H[idx] = acc;
      if (i == j)
        local_tr_h += acc;
    }
    __syncwarp();

    const double tr_h = warp_allreduce_sum(local_tr_h);
    if (grads_out != nullptr && lane == 0) {
      grads_out[mat_idx * D + d] = tr_h;
    }

    if (laps_out != nullptr) {
      double local_h2 = 0.0;
      for (int idx = lane; idx < NN; idx += 32) {
        const int i = idx / N;
        const int j = idx % N;
        local_h2 = fma(s_H[i * N + j], s_H[j * N + i], local_h2);
      }
      sum_tr_h2 += warp_allreduce_sum(local_h2);
    }
    __syncwarp();
  }

  if (laps_out != nullptr && lane == 0) {
    laps_out[mat_idx] = tr_ainv_lap - sum_tr_h2;
  }
}

/// Arbitrary-`N` (`N > 32`, e.g. heavy all-electron atoms Kr 36e, Sn 50e, Xe 54e, Au 79e)
/// block-cooperative FP64 Slater `slogdet` + Gauss-Jordan inverse + Forward-Laplacian Jet!
template <typename T>
__global__ void slater_per_matrix_large_fp64_kernel(ConstDeviceJetView<T> A_mats,
                                                    int N,
                                                    double* work_buf,
                                                    double* signs_out,
                                                    double* logabs_out,
                                                    double* grads_out,
                                                    double* laps_out,
                                                    double* A_inv_T_out) {
  const std::size_t mat_idx = blockIdx.x;
  if (mat_idx >= A_mats.batch_size())
    return;

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;
  const std::size_t NN = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  const std::size_t D = A_mats.coord_dim();
  const std::size_t stride_m = 3ULL * NN + static_cast<std::size_t>(N);
  double* g_A = work_buf + mat_idx * stride_m;
  double* g_inv = g_A + NN;
  double* g_H = g_inv + NN;
  double* g_fac = g_H + NN;

  __shared__ double smem_red[256];
  __shared__ int smem_idx[256];
  __shared__ double s_sign;
  __shared__ double s_logabs;
  __shared__ int s_singular;
  __shared__ int s_piv_row;
  __shared__ double s_inv_piv;

  if (tid == 0) {
    s_sign = 1.0;
    s_logabs = 0.0;
    s_singular = 0;
  }
  const T* A_val = A_mats.val_ptr(mat_idx);
  for (std::size_t idx = tid; idx < NN; idx += bdim) {
    const std::size_t r = idx / static_cast<std::size_t>(N);
    const std::size_t c = idx % static_cast<std::size_t>(N);
    g_A[idx] = static_cast<double>(A_val[idx]);
    g_inv[idx] = (r == c) ? 1.0 : 0.0;
  }
  __syncthreads();

  for (int p = 0; p < N; ++p) {
    double best_abs = -1.0;
    int best_r = p;
    for (int r = p + tid; r < N; r += bdim) {
      const double a = fabs(g_A[r * N + p]);
      if (a > best_abs || (a == best_abs && r < best_r)) {
        best_abs = a;
        best_r = r;
      }
    }
    smem_red[tid] = best_abs;
    smem_idx[tid] = best_r;
    __syncthreads();

    for (int off = bdim / 2; off > 0; off >>= 1) {
      if (tid < off) {
        const double oa = smem_red[tid + off];
        const int orow = smem_idx[tid + off];
        if (oa > smem_red[tid] || (oa == smem_red[tid] && orow < smem_idx[tid])) {
          smem_red[tid] = oa;
          smem_idx[tid] = orow;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      if (!(smem_red[0] > 0.0) || !isfinite(smem_red[0])) {
        s_singular = 1;
        s_sign = 0.0;
        s_logabs = -INFINITY;
      } else {
        s_piv_row = smem_idx[0];
        if (s_piv_row != p)
          s_sign = -s_sign;
      }
    }
    __syncthreads();
    if (s_singular)
      break;

    const int piv_row = s_piv_row;
    if (piv_row != p) {
      for (int c = tid; c < N; c += bdim) {
        const double ta = g_A[p * N + c];
        g_A[p * N + c] = g_A[piv_row * N + c];
        g_A[piv_row * N + c] = ta;
        const double ti = g_inv[p * N + c];
        g_inv[p * N + c] = g_inv[piv_row * N + c];
        g_inv[piv_row * N + c] = ti;
      }
      __syncthreads();
    }

    if (tid == 0) {
      const double piv = g_A[p * N + p];
      if (piv < 0.0)
        s_sign = -s_sign;
      s_logabs += log(fabs(piv));
      s_inv_piv = 1.0 / piv;
    }
    __syncthreads();

    const double inv_piv = s_inv_piv;
    for (int i = tid; i < N; i += bdim) {
      g_A[p * N + i] = (i == p) ? 1.0 : (g_A[p * N + i] * inv_piv);
      g_inv[p * N + i] *= inv_piv;
      g_fac[i] = (i == p) ? 0.0 : g_A[i * N + p];
    }
    __syncthreads();

    for (std::size_t idx = tid; idx < NN; idx += bdim) {
      const int r = static_cast<int>(idx / static_cast<std::size_t>(N));
      if (r != p) {
        const int c = static_cast<int>(idx % static_cast<std::size_t>(N));
        const double f = g_fac[r];
        g_A[idx] = (c == p) ? 0.0 : fma(-f, g_A[p * N + c], g_A[idx]);
        g_inv[idx] = fma(-f, g_inv[p * N + c], g_inv[idx]);
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    signs_out[mat_idx] = s_sign;
    logabs_out[mat_idx] = s_logabs;
  }
  if (s_singular) {
    if (A_inv_T_out != nullptr) {
      for (std::size_t idx = tid; idx < NN; idx += bdim)
        A_inv_T_out[mat_idx * NN + idx] = 0.0;
    }
    if (grads_out != nullptr) {
      for (std::size_t d = tid; d < D; d += bdim)
        grads_out[mat_idx * D + d] = 0.0;
    }
    if (laps_out != nullptr && tid == 0)
      laps_out[mat_idx] = 0.0;
    return;
  }

  if (A_inv_T_out != nullptr) {
    for (std::size_t idx = tid; idx < NN; idx += bdim) {
      const std::size_t i = idx / static_cast<std::size_t>(N);
      const std::size_t j = idx % static_cast<std::size_t>(N);
      A_inv_T_out[mat_idx * NN + idx] = g_inv[j * static_cast<std::size_t>(N) + i];
    }
  }
  if (grads_out == nullptr && laps_out == nullptr)
    return;

  auto block_sum = [&](double val) -> double {
    smem_red[tid] = val;
    __syncthreads();
    for (int off = bdim / 2; off > 0; off >>= 1) {
      if (tid < off)
        smem_red[tid] += smem_red[tid + off];
      __syncthreads();
    }
    return smem_red[0];
  };

  const T* A_lap = A_mats.lap_ptr(mat_idx);
  double loc_lap = 0.0;
  for (std::size_t idx = tid; idx < NN; idx += bdim) {
    const std::size_t i = idx / static_cast<std::size_t>(N);
    const std::size_t j = idx % static_cast<std::size_t>(N);
    loc_lap = fma(g_inv[j * static_cast<std::size_t>(N) + i], static_cast<double>(A_lap[idx]), loc_lap);
  }
  const double tr_ainv_lap = block_sum(loc_lap);

  double sum_tr_h2 = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const T* dA = A_mats.grad_ptr(mat_idx, d);
    for (std::size_t idx = tid; idx < NN; idx += bdim)
      g_A[idx] = static_cast<double>(dA[idx]);
    __syncthreads();

    double loc_tr_h = 0.0;
    for (std::size_t idx = tid; idx < NN; idx += bdim) {
      const int i = static_cast<int>(idx / static_cast<std::size_t>(N));
      const int j = static_cast<int>(idx % static_cast<std::size_t>(N));
      double acc = 0.0;
      for (int m = 0; m < N; ++m)
        acc = fma(g_A[i * N + m], g_inv[m * N + j], acc);
      g_H[idx] = acc;
      if (i == j)
        loc_tr_h += acc;
    }
    const double tr_h = block_sum(loc_tr_h);
    if (grads_out != nullptr && tid == 0)
      grads_out[mat_idx * D + d] = tr_h;

    if (laps_out != nullptr) {
      double loc_h2 = 0.0;
      for (std::size_t idx = tid; idx < NN; idx += bdim) {
        const std::size_t i = idx / static_cast<std::size_t>(N);
        const std::size_t j = idx % static_cast<std::size_t>(N);
        loc_h2 = fma(g_H[i * static_cast<std::size_t>(N) + j], g_H[j * static_cast<std::size_t>(N) + i], loc_h2);
      }
      sum_tr_h2 += block_sum(loc_h2);
    }
  }
  if (laps_out != nullptr && tid == 0)
    laps_out[mat_idx] = tr_ainv_lap - sum_tr_h2;
}

// Large Slater matrices have many dense coordinate derivatives. Multiply a tile
// of derivative planes by the same inverse in one strided-batched FP64 GEMM.
template <typename T>
__global__ void pack_slater_derivatives(ConstDeviceJetView<T> matrices,
                                        std::size_t first,
                                        std::size_t planes,
                                        double* packed) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = planes * matrices.channels();
  if (idx < matrices.batch_size() * stride)
    packed[idx] = matrices.grad_ptr(idx / stride, first)[idx % stride];
}

__global__ void slater_derivative_traces(const double* products,
                                         const double* signs,
                                         std::size_t n,
                                         std::size_t first,
                                         std::size_t planes,
                                         std::size_t dims,
                                         double* gradients,
                                         double* squares) {
  const std::size_t b = blockIdx.x / planes, d = first + blockIdx.x % planes;
  const double* h = products + std::size_t(blockIdx.x) * n * n;
  double trace = 0.0, square = 0.0;
  for (std::size_t ij = threadIdx.x; ij < n * n; ij += blockDim.x) {
    const std::size_t i = ij / n, j = ij % n;
    if (i == j)
      trace += h[ij];
    square = fma(h[ij], h[j * n + i], square);
  }
  __shared__ double tr[4], sq[4];
  trace = warp_allreduce_sum(trace);
  square = warp_allreduce_sum(square);
  if (threadIdx.x % 32 == 0) {
    tr[threadIdx.x / 32] = trace;
    sq[threadIdx.x / 32] = square;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (gradients)
      gradients[b * dims + d] = signs[b] ? tr[0] + tr[1] + tr[2] + tr[3] : 0.0;
    squares[b * dims + d] = signs[b] ? sq[0] + sq[1] + sq[2] + sq[3] : 0.0;
  }
}

template <typename T>
__global__ void slater_laplacian_trace(ConstDeviceJetView<T> matrices,
                                       const double* inverse_t,
                                       const double* squares,
                                       const double* signs,
                                       double* lap) {
  const std::size_t b = blockIdx.x, nn = matrices.channels(), dims = matrices.coord_dim();
  const T* a_lap = matrices.lap_ptr(b);
  double value = 0.0;
  for (std::size_t ij = threadIdx.x; ij < nn; ij += 32)
    value = fma(inverse_t[b * nn + ij], static_cast<double>(a_lap[ij]), value);
  value = warp_allreduce_sum(value);
  if (threadIdx.x == 0) {
    double sum = 0.0;
    for (std::size_t d = 0; d < dims; ++d)
      sum += squares[b * dims + d];
    lap[b] = signs[b] ? value - sum : 0.0;
  }
}

template <typename T>
void large_slater_derivatives(CudaContext& ctx,
                              ConstDeviceJetView<T> matrices,
                              std::size_t n,
                              const double* inverse_t,
                              const double* signs,
                              double* gradients,
                              double* lap) {
  const std::size_t dims = matrices.coord_dim(), nn = n * n;
  const std::size_t capacity = std::max<std::size_t>(1, (32ULL << 20) / (nn * sizeof(double)));
  const std::size_t batch = std::min(matrices.batch_size(), capacity);
  const std::size_t tile = std::min(dims, capacity / batch);
  const std::size_t elements = batch * tile * nn;
  double* products = ctx.arena().alloc<double>(elements);
  double* packed = nullptr;
  if constexpr (std::is_same_v<T, float>)
    packed = ctx.arena().alloc<double>(elements);
  double* squares = ctx.arena().alloc<double>(batch * dims);
  for (std::size_t start = 0; start < matrices.batch_size(); start += batch) {
    const std::size_t count = std::min(batch, matrices.batch_size() - start);
    ConstDeviceJetView<T> slice(matrices.walker_ptr(start), count, dims, 1, nn);
    for (std::size_t first = 0; first < dims; first += tile) {
      const std::size_t planes = std::min(tile, dims - first), stride = planes * nn;
      const double* grad;
      std::size_t ld_batch;
      if constexpr (std::is_same_v<T, float>) {
        pack_slater_derivatives<<<static_cast<unsigned int>((count * stride + 255) / 256), 256, 0, ctx.stream()>>>(
            slice, first, planes, packed);
        FERMINET_CUDA_LAUNCH_CHECK();
        grad = packed;
        ld_batch = stride;
      } else {
        grad = slice.grad_ptr(0, first);
        ld_batch = slice.walker_stride();
      }
      blas::gemm_strided_batched<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, planes * n, n, n, 1.0,
                                         grad, n, ld_batch, inverse_t + start * nn, n, nn, 0.0, products, n, stride,
                                         count);
      slater_derivative_traces<<<static_cast<unsigned int>(count * planes), 128, 0, ctx.stream()>>>(
          products, signs + start, n, first, planes, dims, gradients ? gradients + start * dims : nullptr, squares);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    slater_laplacian_trace<<<static_cast<unsigned int>(count), 32, 0, ctx.stream()>>>(
        slice, inverse_t + start * nn, squares, signs + start, lap + start);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

/// Combine spin-channel determinant tuples `(s_a, l_a, g_a, lap_a)` + `(s_b, l_b, g_b, lap_b)`.
__global__ void combine_spin_dets_fp64_kernel(std::size_t M_mats,
                                              std::size_t D,
                                              const double* s_a,
                                              const double* l_a,
                                              const double* g_a,
                                              const double* lap_a,
                                              const double* s_b,
                                              const double* l_b,
                                              const double* g_b,
                                              const double* lap_b,
                                              double* s_tot,
                                              double* l_tot,
                                              double* g_tot,
                                              double* lap_tot) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M_mats)
    return;
  const double sa = (s_a != nullptr) ? s_a[m] : 1.0;
  const double sb = (s_b != nullptr) ? s_b[m] : 1.0;
  if (sa == 0.0 || sb == 0.0) {
    s_tot[m] = 0.0;
    l_tot[m] = -INFINITY;
    if (lap_tot != nullptr)
      lap_tot[m] = 0.0;
    if (g_tot != nullptr) {
      for (std::size_t d = 0; d < D; ++d)
        g_tot[m * D + d] = 0.0;
    }
    return;
  }
  s_tot[m] = sa * sb;
  l_tot[m] = ((l_a != nullptr) ? l_a[m] : 0.0) + ((l_b != nullptr) ? l_b[m] : 0.0);
  if (lap_tot != nullptr) {
    lap_tot[m] = ((lap_a != nullptr) ? lap_a[m] : 0.0) + ((lap_b != nullptr) ? lap_b[m] : 0.0);
  }
  if (g_tot != nullptr) {
    for (std::size_t d = 0; d < D; ++d) {
      const double ga = (g_a != nullptr) ? g_a[m * D + d] : 0.0;
      const double gb = (g_b != nullptr) ? g_b[m * D + d] : 0.0;
      g_tot[m * D + d] = ga + gb;
    }
  }
}

/// 1 warp per walker `b`: FP64 `logdet_matmul` reduction across `K_det` determinants + VJP scaling!
template <typename T>
__global__ void logdet_matmul_walker_warp_kernel(std::size_t B,
                                                 std::size_t K_det,
                                                 std::size_t D,
                                                 const double* det_signs,
                                                 const double* det_logabs,
                                                 const double* det_grads,
                                                 const double* det_laps,
                                                 const T* det_weights,
                                                 const T* upstream_dlog,
                                                 T* sign_out,
                                                 T* logabs_out,
                                                 T* grad_out,
                                                 T* lap_out,
                                                 double* alpha_vjp_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (b >= B)
    return;

  const double* s_b = det_signs + b * K_det;
  const double* l_b = det_logabs + b * K_det;

  double local_max = -INFINITY;
  for (std::size_t k = lane; k < K_det; k += 32) {
    if (s_b[k] != 0.0 && l_b[k] > local_max)
      local_max = l_b[k];
  }
  const double max_log = warp_allreduce_max(local_max);

  if (!isfinite(max_log)) {
    if (lane == 0) {
      sign_out[b] = T(0);
      logabs_out[b] = static_cast<T>(-INFINITY);
      if (lap_out != nullptr)
        lap_out[b] = T(0);
    }
    if (grad_out != nullptr) {
      for (std::size_t d = lane; d < D; d += 32)
        grad_out[b * D + d] = T(0);
    }
    if (alpha_vjp_out != nullptr) {
      for (std::size_t k = lane; k < K_det; k += 32)
        alpha_vjp_out[b * K_det + k] = 0.0;
    }
    return;
  }

  double local_sum_c = 0.0;
  for (std::size_t k = lane; k < K_det; k += 32) {
    const double wk = (det_weights != nullptr) ? static_cast<double>(det_weights[k]) : 1.0;
    if (s_b[k] != 0.0) {
      local_sum_c += wk * s_b[k] * std::exp(l_b[k] - max_log);
    }
  }
  const double sum_c = warp_allreduce_sum(local_sum_c);

  if (sum_c == 0.0) {
    if (lane == 0) {
      sign_out[b] = T(0);
      logabs_out[b] = static_cast<T>(-INFINITY);
      if (lap_out != nullptr)
        lap_out[b] = T(0);
    }
    if (grad_out != nullptr) {
      for (std::size_t d = lane; d < D; d += 32)
        grad_out[b * D + d] = T(0);
    }
    if (alpha_vjp_out != nullptr) {
      for (std::size_t k = lane; k < K_det; k += 32)
        alpha_vjp_out[b * K_det + k] = 0.0;
    }
    return;
  }

  if (lane == 0) {
    sign_out[b] = (sum_c > 0.0) ? T(1) : T(-1);
    logabs_out[b] = static_cast<T>(max_log + std::log(std::abs(sum_c)));
  }

  const double inv_sum = 1.0 / sum_c;
  const double up = (upstream_dlog != nullptr) ? static_cast<double>(upstream_dlog[b]) : 1.0;

  if (alpha_vjp_out != nullptr) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double wk = (det_weights != nullptr) ? static_cast<double>(det_weights[k]) : 1.0;
      const double ck = (s_b[k] != 0.0) ? (wk * s_b[k] * std::exp(l_b[k] - max_log)) : 0.0;
      alpha_vjp_out[b * K_det + k] = up * (ck * inv_sum);
    }
  }

  if (grad_out == nullptr && lap_out == nullptr)
    return;

  // Each lane handles coordinates `d = lane, lane + 32, ... < D`!
  double local_diff_lap = 0.0;
  for (std::size_t d = lane; d < D; d += 32) {
    double g_acc = 0.0;
    for (std::size_t k = 0; k < K_det; ++k) {
      const double wk = (det_weights != nullptr) ? static_cast<double>(det_weights[k]) : 1.0;
      const double ak = (s_b[k] != 0.0) ? (wk * s_b[k] * std::exp(l_b[k] - max_log) * inv_sum) : 0.0;
      g_acc = fma(ak, det_grads[(b * K_det + k) * D + d], g_acc);
    }
    if (grad_out != nullptr) {
      grad_out[b * D + d] = static_cast<T>(g_acc);
    }
    if (lap_out != nullptr) {
      for (std::size_t k = 0; k < K_det; ++k) {
        const double wk = (det_weights != nullptr) ? static_cast<double>(det_weights[k]) : 1.0;
        const double ak = (s_b[k] != 0.0) ? (wk * s_b[k] * std::exp(l_b[k] - max_log) * inv_sum) : 0.0;
        const double diff = det_grads[(b * K_det + k) * D + d] - g_acc;
        local_diff_lap = fma(ak, diff * diff, local_diff_lap);
      }
    }
  }

  if (lap_out != nullptr) {
    const double sum_diff_norm2 = warp_allreduce_sum(local_diff_lap);
    double local_base_lap = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double wk = (det_weights != nullptr) ? static_cast<double>(det_weights[k]) : 1.0;
      const double ak = (s_b[k] != 0.0) ? (wk * s_b[k] * std::exp(l_b[k] - max_log) * inv_sum) : 0.0;
      local_base_lap = fma(ak, det_laps[b * K_det + k], local_base_lap);
    }
    const double total_lap = warp_allreduce_sum(local_base_lap) + sum_diff_norm2;
    if (lane == 0) {
      lap_out[b] = static_cast<T>(total_lap);
    }
  }
}

template <typename T>
__global__ void scale_ainvt_to_abar_kernel(std::size_t M_mats,
                                           std::size_t NN,
                                           const double* alpha_vjp,
                                           const double* A_inv_T,
                                           T* A_bar_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M_mats * NN)
    return;
  const std::size_t m = idx / NN;
  A_bar_out[idx] = static_cast<T>(alpha_vjp[m] * A_inv_T[idx]);
}

/// Convert `[B, D+2, K_det, NN]` -> `[B * K_det, D+2, 1, NN]` so each `(b, k)` is a contiguous matrix!
template <typename T>
__global__ void pack_bk_orbital_jet_kernel(ConstDeviceJetView<T> in, T* out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = in.batch_size();
  const std::size_t planes = in.num_planes();
  const std::size_t K_det = in.num_tokens();
  const std::size_t NN = in.channels();
  const std::size_t total = B * K_det * planes * NN;
  if (idx >= total)
    return;

  const std::size_t c = idx % NN;
  std::size_t rem = idx / NN;
  const std::size_t p = rem % planes;
  rem /= planes;
  const std::size_t k = rem % K_det;
  const std::size_t b = rem / K_det;

  out[idx] = in.data()[((b * planes + p) * K_det + k) * NN + c];
}

// =============================================================================
// 8. Batched Sherman-Morrison Kernels (FP64 Accumulation)
// =============================================================================

template <typename T>
__global__ void sm_row_ratio_batched_kernel(const T* A_inv_batch,
                                            std::size_t N,
                                            const int* inv_indices,
                                            const int* row_indices,
                                            const T* new_rows,
                                            std::size_t num_items,
                                            T* ratios_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= num_items)
    return;

  const std::size_t inv_b = (inv_indices != nullptr) ? static_cast<std::size_t>(inv_indices[m]) : m;
  const std::size_t r_idx = static_cast<std::size_t>(row_indices[m]);
  const T* A_inv = A_inv_batch + inv_b * N * N;
  const T* nr = new_rows + m * N;

  double ratio = 0.0;
  for (std::size_t j = 0; j < N; ++j) {
    ratio = fma(static_cast<double>(nr[j]), static_cast<double>(A_inv[j * N + r_idx]), ratio);
  }
  ratios_out[m] = static_cast<T>(ratio);
}

/// 1 warp per matrix `b`: `O(N^2)` in-place Sherman-Morrison row replacement in shared memory (FP64).
template <typename T>
__global__ void sm_row_update_warp_kernel(T* A_inv_batch,
                                          int N,
                                          const int* row_indices,
                                          const T* new_rows,
                                          const int* accept_mask,
                                          std::size_t batch_size,
                                          T* ratios_out) {
  __shared__ double smem_col[4][32];
  __shared__ double smem_w[4][32];

  const int warp_in_block = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * 4 + warp_in_block;
  if (b >= batch_size)
    return;

  double* col_r = smem_col[warp_in_block];
  double* w = smem_w[warp_in_block];
  T* A_inv = A_inv_batch + b * static_cast<std::size_t>(N * N);
  const T* nr = new_rows + b * static_cast<std::size_t>(N);
  const int r_idx = row_indices[b];

  if (lane < N) {
    col_r[lane] = static_cast<double>(A_inv[lane * N + r_idx]);
    double acc = 0.0;
    for (int i = 0; i < N; ++i) {
      acc = fma(static_cast<double>(nr[i]), static_cast<double>(A_inv[i * N + lane]), acc);
    }
    w[lane] = acc;
  }
  __syncwarp();

  const double ratio = w[r_idx];
  if (ratios_out != nullptr && lane == 0) {
    ratios_out[b] = static_cast<T>(ratio);
  }

  const bool do_accept = (accept_mask == nullptr) || (accept_mask[b] != 0);
  if (!do_accept || ratio == 0.0)
    return;

  if (lane == r_idx) {
    w[r_idx] -= 1.0;
  }
  __syncwarp();

  const double inv_ratio = -1.0 / ratio;
  const int NN = N * N;
  for (int idx = lane; idx < NN; idx += 32) {
    const int i = idx / N;
    const int j = idx % N;
    const double old_v = static_cast<double>(A_inv[idx]);
    A_inv[idx] = static_cast<T>(fma(inv_ratio * col_r[i], w[j], old_v));
  }
}

}  // namespace

// =============================================================================
// Public Host Launchers & Explicit Template Instantiations (`float` & `double`)
// =============================================================================

template <typename T>
void cuda_rng_uniform(CudaContext& ctx,
                      T* d_out,
                      std::size_t n,
                      std::uint64_t seed,
                      std::uint64_t step,
                      std::uint64_t subsequence) {
  if (n == 0)
    return;
  const std::size_t pairs = (n + 1) / 2;
  const unsigned int blocks = static_cast<unsigned int>((pairs + 255) / 256);
  rng_uniform_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(d_out, n, seed, step, subsequence);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_rng_normal(CudaContext& ctx,
                     T* d_out,
                     std::size_t n,
                     std::uint64_t seed,
                     std::uint64_t step,
                     std::uint64_t subsequence,
                     T mean,
                     T stddev) {
  if (n == 0)
    return;
  const std::size_t pairs = (n + 1) / 2;
  const unsigned int blocks = static_cast<unsigned int>((pairs + 255) / 256);
  rng_normal_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(d_out, n, seed, step, subsequence, mean, stddev);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_seed_coordinates_jet(CudaContext& ctx,
                               const T* d_positions_b_x_d,
                               DeviceJetView<T> out,
                               const T* d_metric_chol_LT_b_x_ne_x_9) {
  assert(out.flat_dim() == out.coord_dim());
  if (out.empty())
    return;
  const std::size_t total = out.total_size();
  const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256);
  seed_coordinates_jet_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(d_positions_b_x_d, d_metric_chol_LT_b_x_ne_x_9, out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_copy_jet(CudaContext& ctx, ConstDeviceJetView<T> src, DeviceJetView<T> dst) {
  assert(src.total_size() == dst.total_size());
  if (src.empty() || src.data() == dst.data())
    return;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(dst.data(), src.data(), src.total_size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
}

template <typename T>
void cuda_add_jet(CudaContext& ctx, ConstDeviceJetView<T> a, ConstDeviceJetView<T> b, DeviceJetView<T> out) {
  assert(a.total_size() == b.total_size() && a.total_size() == out.total_size());
  if (a.empty())
    return;
  const std::size_t n = a.total_size();
  add_vec_kernel<T>
      <<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(a.data(), b.data(), out.data(), n);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_axpy_jet(CudaContext& ctx, T alpha, ConstDeviceJetView<T> x, DeviceJetView<T> y) {
  assert(x.total_size() == y.total_size());
  blas::axpy<T>(ctx, x.total_size(), alpha, x.data(), y.data());
}

template <typename T>
void cuda_scale_jet(CudaContext& ctx, T alpha, DeviceJetView<T> x) {
  blas::scal<T>(ctx, x.total_size(), alpha, x.data());
}

template <typename T>
void cuda_add_bias_jet(CudaContext& ctx, const T* d_bias, DeviceJetView<T> x) {
  if (d_bias == nullptr || x.empty())
    return;
  const std::size_t total = x.batch_size() * x.flat_dim();
  add_bias_jet_kernel<T><<<static_cast<unsigned int>((total + 255) / 256), 256, 0, ctx.stream()>>>(d_bias, x);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_linear_jet(CudaContext& ctx,
                     ConstDeviceJetView<T> in,
                     ConstDeviceMatrixView<T> W,
                     const T* d_bias,
                     DeviceJetView<T> out) {
  assert(in.batch_size() == out.batch_size() && in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens());
  assert(in.channels() == W.rows() && out.channels() == W.cols());
  assert(in.data() != out.data());
  if (out.empty())
    return;

  const auto in_mat = in.stacked_matrix();
  auto out_mat = out.stacked_matrix();
  if constexpr (std::is_same_v<T, float>) {
    if (in_mat.rows() >= 64 && W.rows() * W.cols() >= 128 && is_cublas_align4(in_mat.data(), in_mat.ld()) &&
        is_cublas_align4(out_mat.data(), out_mat.ld()) && !is_cublas_align4(W.data(), W.ld())) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t w_ld = (W.cols() + 3u) & ~std::size_t(3u);
      float* w_tmp_ptr = ctx.arena().alloc<float>(W.rows() * w_ld);
      const std::size_t tot_w = W.rows() * W.cols();
      copy_or_accum_2d_kernel<float><<<static_cast<unsigned int>((tot_w + 255) / 256), 256, 0, ctx.stream()>>>(
          W.data(), W.ld(), w_tmp_ptr, w_ld, W.rows(), W.cols(), false);
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<float>(ctx, in_mat, ConstDeviceMatrixView<float>(w_tmp_ptr, W.rows(), W.cols(), w_ld), out_mat, 1.0f,
                        0.0f);
      if (d_bias != nullptr) {
        cuda_add_bias_jet<T>(ctx, d_bias, out);
      }
      return;
    }
  }

  blas::gemm<T>(ctx, in_mat, W, out_mat, T(1), T(0));
  if (d_bias != nullptr) {
    cuda_add_bias_jet<T>(ctx, d_bias, out);
  }
}

template <typename T>
void cuda_linear_jet_strided_walkers(CudaContext& ctx,
                                     ConstDeviceJetView<T> in,
                                     ConstDeviceMatrixView<T> W,
                                     const T* d_bias,
                                     DeviceJetView<T> out) {
  assert(in.batch_size() == out.batch_size() && in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens());
  assert(in.channels() == W.rows() && out.channels() == W.cols());
  assert(in.data() != out.data());
  if (out.empty())
    return;

  const std::size_t rows_per_walker = in.num_planes() * in.num_tokens();
  const std::size_t cin = W.rows();
  const std::size_t cout = W.cols();
  const long long stride_in = static_cast<long long>(in.walker_stride());
  const long long stride_out = static_cast<long long>(out.walker_stride());

  if constexpr (std::is_same_v<T, float>) {
    if (rows_per_walker >= 64 && cin * cout >= 128 && is_cublas_align4(in.data(), cin) &&
        is_cublas_align4(out.data(), cout) && !is_cublas_align4(W.data(), W.ld())) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t w_ld = (cout + 3u) & ~std::size_t(3u);
      float* w_tmp_ptr = ctx.arena().alloc<float>(cin * w_ld);
      const std::size_t tot_w = cin * cout;
      copy_or_accum_2d_kernel<float><<<static_cast<unsigned int>((tot_w + 255) / 256), 256, 0, ctx.stream()>>>(
          W.data(), W.ld(), w_tmp_ptr, w_ld, cin, cout, false);
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm_strided_batched<float>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows_per_walker,
                                        cout, cin, 1.0f, in.data(), cin, stride_in, w_tmp_ptr, w_ld, 0LL, 0.0f,
                                        out.data(), cout, stride_out, in.batch_size());
      if (d_bias != nullptr) {
        cuda_add_bias_jet<T>(ctx, d_bias, out);
      }
      return;
    }
  }

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows_per_walker, cout, cin,
                                T(1), in.data(), cin, stride_in, W.data(), W.ld(), 0LL, T(0), out.data(), cout,
                                stride_out, in.batch_size());
  if (d_bias != nullptr) {
    cuda_add_bias_jet<T>(ctx, d_bias, out);
  }
}

namespace {
template <class T>
struct JetGemmInput {
  const T* data;
  std::size_t ld, stride;
  // Wide projections advance through channels within a walker; compact jets advance by stride.
  std::size_t head_offset;
  JetGemmInput shift(std::size_t offset) const { return {data + offset, ld, stride, head_offset}; }
};

__global__ void set_attention_operands(JetGemmInput<float> x,
                                       JetGemmInput<float> y,
                                       float* out,
                                       std::size_t out_stride,
                                       std::size_t heads,
                                       const float** a,
                                       const float** b,
                                       float** c,
                                       std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto walker = i / heads, head = i % heads;
  a[i] = x.data + (x.head_offset ? walker * x.stride + head * x.head_offset : i * x.stride);
  b[i] = y.data + (y.head_offset ? walker * y.stride + head * y.head_offset : i * y.stride);
  c[i] = out + i * out_stride;
}

template <typename T>
void matmul_jet_impl(CudaContext& ctx,
                     ConstDeviceJetView<T> A,
                     ConstDeviceJetView<T> B,
                     blas::Transpose trans_b,
                     T alpha,
                     DeviceJetView<T> C,
                     std::size_t a_heads,
                     std::size_t b_heads) {
  const std::size_t B_eff = C.batch_size();
  const std::size_t D = A.coord_dim();
  const std::size_t M = A.num_tokens();
  const std::size_t K = A.channels() / a_heads;
  const std::size_t K_b = (trans_b == blas::Transpose::kNoTrans) ? B.num_tokens() : B.channels() / b_heads;
  const std::size_t N = (trans_b == blas::Transpose::kNoTrans) ? B.channels() / b_heads : B.num_tokens();
  assert(A.batch_size() * a_heads == B_eff && B.batch_size() * b_heads == B_eff);
  assert(B.coord_dim() == D && C.coord_dim() == D);
  assert(K == K_b && C.num_tokens() == M && C.channels() == N);
  (void)K_b;

  if (B_eff == 0 || M == 0 || N == 0)
    return;
  if (K == 0 || alpha == T(0)) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(C.data(), 0, C.total_size() * sizeof(T), ctx.stream()));
    return;
  }

  const long long stride_C = C.walker_stride();
  const std::size_t heads = std::max(a_heads, b_heads);
  const JetGemmInput<T> av{A.data(), A.channels(), A.walker_stride(), a_heads > 1 ? K : 0};
  const JetGemmInput<T> bv{B.data(), B.channels(), B.walker_stride(), b_heads > 1 ? B.channels() / b_heads : 0};
  const auto ag = av.shift(A.flat_dim()), bg = bv.shift(B.flat_dim());
  T* C_lap_base = C.lap_ptr(0);
  auto gemm = [&](blas::Transpose op, std::size_t m, std::size_t n, std::size_t k, T scale, JetGemmInput<T> x,
                  JetGemmInput<T> y, T beta, T* out, std::size_t ld, std::size_t stride) {
    if constexpr (std::is_same_v<T, float>) {
      if (x.head_offset || y.head_offset) {
        DeviceArenaScope table(ctx.arena());
        auto a = ctx.arena().alloc<const float*>(B_eff);
        auto b = ctx.arena().alloc<const float*>(B_eff);
        auto c = ctx.arena().alloc<float*>(B_eff);
        set_attention_operands<<<(B_eff + 127) / 128, 128, 0, ctx.stream()>>>(x, y, out, stride, heads, a, b, c, B_eff);
        FERMINET_CUDA_LAUNCH_CHECK();
        // Row-major C = X op(Y) is column-major C^T = op(Y)^T X^T.
        FERMINET_CUBLAS_CHECK(cublasSgemmBatched(ctx.cublas(),
                                                 op == blas::Transpose::kTrans ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                                                 n, m, k, &scale, b, y.ld, a, x.ld, &beta, c, ld, B_eff));
        return;
      }
    }
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, op, m, n, k, scale, x.data, x.ld, x.stride, y.data,
                                  y.ld, y.stride, beta, out, ld, stride, B_eff);
  };

  gemm(trans_b, M, N, K, alpha, av, bv, T(0), C.data(), N, stride_C);
  gemm(trans_b, M, N, K, alpha, av.shift((D + 1) * A.flat_dim()), bv, T(0), C_lap_base, N, stride_C);
  gemm(trans_b, M, N, K, alpha, av, bv.shift((D + 1) * B.flat_dim()), T(1), C_lap_base, N, stride_C);

  if (D == 0)
    return;

  DeviceArenaScope scope(ctx.arena());

  // 3. Gradients Part 1: C_grad[1..D] = alpha * A_grad[1..D] * op(B_val)
  gemm(trans_b, D * M, N, K, alpha, ag, bv, T(0), C.grad_ptr(0, 0), N, stride_C);

  // 4. Gradients Part 2: C_grad[d] += alpha * A_val * op(B_grad[d]) in O(1) launches!
  const std::size_t total_cgrad = B_eff * D * M * N;
  if (trans_b == blas::Transpose::kTrans) {
    // Tmp[B_eff, D*N, M] = alpha * B_grad[D*N, K] * A_val^T[K, M]
    T* d_tmp = ctx.arena().alloc<T>(total_cgrad);
    gemm(blas::Transpose::kTrans, D * N, M, K, alpha, bg, av, T(0), d_tmp, M, D * N * M);
    add_transposed_grad_kernel<T>
        <<<static_cast<unsigned int>((total_cgrad + 255) / 256), 256, 0, ctx.stream()>>>(d_tmp, B_eff, D, M, N, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    // Permute B_grad [B_eff, D, K, N] -> [B_eff, K, D*N], multiply A_val[M, K] * B_perm[K, D*N]
    T* d_bperm = ctx.arena().alloc<T>(B_eff * K * D * N);
    T* d_tmp = ctx.arena().alloc<T>(total_cgrad);
    pack_jet_gradients(ctx, B, d_bperm, b_heads);
    gemm(blas::Transpose::kNoTrans, M, D * N, K, alpha, av, {d_bperm, D * N, K * D * N, 0}, T(0), d_tmp, D * N,
         M * D * N);
    add_bmdn_to_cgrad_kernel<T>
        <<<static_cast<unsigned int>((total_cgrad + 255) / 256), 256, 0, ctx.stream()>>>(d_tmp, B_eff, D, M, N, C);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 5. Laplacian Cross-Gradient: C_lap += 2 * alpha * sum_d A_grad[d] * op(B_grad[d]) in 1 GEMM!
  const std::size_t DK = D * K;
  const std::size_t total_apack = B_eff * M * DK;
  T* d_apack = ctx.arena().alloc<T>(total_apack);
  pack_jet_gradients(ctx, A, d_apack, a_heads);

  if (trans_b == blas::Transpose::kNoTrans) {
    gemm(blas::Transpose::kNoTrans, M, N, DK, T(2) * alpha, {d_apack, DK, M * DK, 0}, bg, T(1), C_lap_base, N,
         stride_C);
  } else {
    const std::size_t total_bpack = B_eff * N * DK;
    T* d_bpack = ctx.arena().alloc<T>(total_bpack);
    pack_jet_gradients(ctx, B, d_bpack, b_heads);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, M, N, DK, T(2) * alpha,
                                  d_apack, DK, static_cast<long long>(M * DK), d_bpack, DK,
                                  static_cast<long long>(N * DK), T(1), C_lap_base, N, stride_C, B_eff);
  }
}

}  // namespace

template <typename T>
void cuda_matmul_jet_batched(CudaContext& ctx,
                             ConstDeviceJetView<T> A,
                             ConstDeviceJetView<T> B,
                             blas::Transpose trans_b,
                             T alpha,
                             DeviceJetView<T> C) {
  matmul_jet_impl(ctx, A, B, trans_b, alpha, C, 1, 1);
}

template <typename T>
void cuda_linear_vjp_batched(CudaContext& ctx,
                             ConstDeviceMatrixView<T> X_bt_x_cin,
                             std::size_t batch_walkers,
                             std::size_t num_tokens,
                             ConstDeviceMatrixView<T> W,
                             ConstDeviceMatrixView<T> dY_bt_x_cout,
                             DeviceMatrixView<T> dX_bt_x_cin,
                             DeviceMatrixView<T> dW,
                             T* d_db,
                             bool accumulate_params,
                             bool accumulate_dx,
                             DeviceMatrixView<T> kfac_A,
                             DeviceMatrixView<T> kfac_G,
                             bool kfac_has_bias,
                             DeviceMatrixView<T> spring_dO,
                             std::size_t spring_w_offset,
                             bool spring_has_bias,
                             std::size_t spring_b_offset,
                             T kfac_scale,
                             const T* d_walker_weights) {
  const std::size_t BT = batch_walkers * num_tokens;
  const std::size_t Cin = W.rows();
  const std::size_t Cout = W.cols();
  assert(X_bt_x_cin.rows() == BT && X_bt_x_cin.cols() == Cin);
  assert(dY_bt_x_cout.rows() == BT && dY_bt_x_cout.cols() == Cout);
  if (BT == 0)
    return;

  DeviceArenaScope scope(ctx.arena());

  // 1. Optional KFAC `(A, G)` accumulation (factor 1 on A, factor 2 on G, scaled by `kfac_scale`):
  if (!kfac_A.empty()) {
    const T inv_bt = kfac_scale / static_cast<T>(BT);
    DeviceMatrixView<T> A_ww = kfac_A.submatrix(0, 0, Cin, Cin);
    if constexpr (std::is_same_v<T, float>) {
      if (BT >= 64 && Cin >= 16 && is_cublas_align4(X_bt_x_cin.data(), X_bt_x_cin.ld()) &&
          !is_cublas_align4(A_ww.data(), A_ww.ld())) {
        const std::size_t a_ld = (Cin + 3u) & ~std::size_t(3u);
        float* a_tmp = ctx.arena().alloc<float>(Cin * a_ld);
        blas::gemm<float>(ctx, X_bt_x_cin, X_bt_x_cin, DeviceMatrixView<float>(a_tmp, Cin, Cin, a_ld), inv_bt, 0.0f,
                          blas::Transpose::kTrans, blas::Transpose::kNoTrans);
        copy_or_accum_2d_kernel<float><<<static_cast<unsigned int>((Cin * Cin + 255) / 256), 256, 0, ctx.stream()>>>(
            a_tmp, a_ld, A_ww.data(), A_ww.ld(), Cin, Cin, true);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        blas::gemm<T>(ctx, X_bt_x_cin, X_bt_x_cin, A_ww, inv_bt, T(1), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
    } else {
      blas::gemm<T>(ctx, X_bt_x_cin, X_bt_x_cin, A_ww, inv_bt, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }
    if (kfac_has_bias) {
      T* d_col_mean = ctx.arena().alloc<T>(Cin);
      blas::gemv<T>(ctx, blas::Transpose::kTrans, BT, Cin, inv_bt, X_bt_x_cin.data(), X_bt_x_cin.ld(),
                    ctx.ones_ptr<T>(BT), T(0), d_col_mean);
      kfac_bias_border_scatter_kernel<T>
          <<<static_cast<unsigned int>((Cin + 256) / 256), 256, 0, ctx.stream()>>>(d_col_mean, Cin, kfac_A, kfac_scale);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
  if (!kfac_G.empty()) {
    const T two_inv_bt = (T(2) * kfac_scale) / static_cast<T>(BT);
    if constexpr (std::is_same_v<T, float>) {
      if (BT >= 64 && Cout >= 16 && is_cublas_align4(dY_bt_x_cout.data(), dY_bt_x_cout.ld()) &&
          !is_cublas_align4(kfac_G.data(), kfac_G.ld())) {
        const std::size_t g_ld = (Cout + 3u) & ~std::size_t(3u);
        float* g_tmp = ctx.arena().alloc<float>(Cout * g_ld);
        if (Cout >= 1024) {
          blas::syrk<float>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY_bt_x_cout.data(), dY_bt_x_cout.ld(),
                            0.0f, g_tmp, g_ld);
        } else {
          blas::gemm<float>(ctx, dY_bt_x_cout, dY_bt_x_cout, DeviceMatrixView<float>(g_tmp, Cout, Cout, g_ld),
                            two_inv_bt, 0.0f, blas::Transpose::kTrans, blas::Transpose::kNoTrans);
        }
        copy_or_accum_2d_kernel<float><<<static_cast<unsigned int>((Cout * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
            g_tmp, g_ld, kfac_G.data(), kfac_G.ld(), Cout, Cout, true);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (Cout >= 1024 && kfac_G.rows() == Cout && kfac_G.cols() == Cout) {
        blas::syrk<T>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY_bt_x_cout.data(), dY_bt_x_cout.ld(), T(1),
                      kfac_G.data(), kfac_G.ld());
      } else {
        blas::gemm<T>(ctx, dY_bt_x_cout, dY_bt_x_cout, kfac_G, two_inv_bt, T(1), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
    } else if (Cout >= 1024 && kfac_G.rows() == Cout && kfac_G.cols() == Cout) {
      blas::syrk<T>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY_bt_x_cout.data(), dY_bt_x_cout.ld(), T(1),
                    kfac_G.data(), kfac_G.ld());
    } else {
      blas::gemm<T>(ctx, dY_bt_x_cout, dY_bt_x_cout, kfac_G, two_inv_bt, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }
  }

  // 2. Optional VRAM-resident GPU P-SPRING per-walker Jacobian `spring_dO` (`[B, P]`):
  // Write directly into `spring_dO.data() + spring_w_offset` via `ldc = Cout, strideC = spring_dO.ld()`!
  if (!spring_dO.empty()) {
    assert(spring_dO.rows() == batch_walkers);
    if (Cin > 0 && Cout > 0) {
      blas::gemm_strided_batched<T>(
          ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, Cin, Cout, num_tokens, T(1), X_bt_x_cin.data(),
          X_bt_x_cin.ld(), static_cast<long long>(num_tokens * X_bt_x_cin.ld()), dY_bt_x_cout.data(), dY_bt_x_cout.ld(),
          static_cast<long long>(num_tokens * dY_bt_x_cout.ld()), T(0), spring_dO.data() + spring_w_offset, Cout,
          static_cast<long long>(spring_dO.ld()), batch_walkers);
    }
    if (spring_has_bias) {
      const std::size_t tot_b = batch_walkers * Cout;
      scatter_spring_b_kernel<T><<<static_cast<unsigned int>((tot_b + 255) / 256), 256, 0, ctx.stream()>>>(
          dY_bt_x_cout, batch_walkers, num_tokens, spring_dO, spring_b_offset);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // 3. Batch-summed parameter gradients `dW` & `db` (walker-weighted when `d_walker_weights != nullptr`):
  if (!dW.empty() || d_db != nullptr) {
    ConstDeviceMatrixView<T> dY_param = dY_bt_x_cout;
    if (d_walker_weights != nullptr) {
      T* d_dy_w = ctx.arena().alloc<T>(BT * Cout);
      const std::size_t width = num_tokens * Cout;
      if (dY_bt_x_cout.ld() == Cout && width >= 256 && batch_walkers <= 65535) {
        // Assign a contiguous slice to each walker without per-element 64-bit division.
        const dim3 grid(static_cast<unsigned int>((width + 255) / 256), static_cast<unsigned int>(batch_walkers));
        scale_contiguous_walkers_kernel<T>
            <<<grid, 256, 0, ctx.stream()>>>(dY_bt_x_cout.data(), d_walker_weights, width, d_dy_w);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        scale_walker_rows_kernel<T><<<static_cast<unsigned int>((BT * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
            dY_bt_x_cout, d_walker_weights, batch_walkers, num_tokens, d_dy_w);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      dY_param = ConstDeviceMatrixView<T>(d_dy_w, BT, Cout, Cout);
    }
    if (!dW.empty()) {
      if constexpr (std::is_same_v<T, float>) {
        if (BT >= 64 && Cin * Cout >= 128 && is_cublas_align4(X_bt_x_cin.data(), X_bt_x_cin.ld()) &&
            is_cublas_align4(dY_param.data(), dY_param.ld()) && !is_cublas_align4(dW.data(), dW.ld())) {
          const std::size_t dw_ld = (Cout + 3u) & ~std::size_t(3u);
          float* dw_tmp = ctx.arena().alloc<float>(Cin * dw_ld);
          blas::gemm<float>(ctx, X_bt_x_cin, dY_param, DeviceMatrixView<float>(dw_tmp, Cin, Cout, dw_ld), 1.0f, 0.0f,
                            blas::Transpose::kTrans, blas::Transpose::kNoTrans);
          copy_or_accum_2d_kernel<float><<<static_cast<unsigned int>((Cin * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
              dw_tmp, dw_ld, dW.data(), dW.ld(), Cin, Cout, accumulate_params);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          blas::gemm<T>(ctx, X_bt_x_cin, dY_param, dW, T(1), accumulate_params ? T(1) : T(0), blas::Transpose::kTrans,
                        blas::Transpose::kNoTrans);
        }
      } else {
        blas::gemm<T>(ctx, X_bt_x_cin, dY_param, dW, T(1), accumulate_params ? T(1) : T(0), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
    }
    if (d_db != nullptr) {
      blas::gemv<T>(ctx, blas::Transpose::kTrans, BT, Cout, T(1), dY_param.data(), dY_param.ld(), ctx.ones_ptr<T>(BT),
                    accumulate_params ? T(1) : T(0), d_db);
    }
  }

  // 4. Downstream input sensitivity `dX = dY * W^T`:
  if (!dX_bt_x_cin.empty()) {
    if constexpr (std::is_same_v<T, float>) {
      if (BT >= 64 && Cin * Cout >= 128 && is_cublas_align4(dY_bt_x_cout.data(), dY_bt_x_cout.ld()) &&
          is_cublas_align4(dX_bt_x_cin.data(), dX_bt_x_cin.ld()) && !is_cublas_align4(W.data(), W.ld())) {
        const std::size_t w_ld = (Cout + 3u) & ~std::size_t(3u);
        float* w_tmp = ctx.arena().alloc<float>(Cin * w_ld);
        copy_or_accum_2d_kernel<float><<<static_cast<unsigned int>((Cin * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
            W.data(), W.ld(), w_tmp, w_ld, Cin, Cout, false);
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<float>(ctx, dY_bt_x_cout, ConstDeviceMatrixView<float>(w_tmp, Cin, Cout, w_ld), dX_bt_x_cin, 1.0f,
                          accumulate_dx ? 1.0f : 0.0f, blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dY_bt_x_cout, W, dX_bt_x_cin, T(1), accumulate_dx ? T(1) : T(0), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      }
    } else {
      blas::gemm<T>(ctx, dY_bt_x_cout, W, dX_bt_x_cin, T(1), accumulate_dx ? T(1) : T(0), blas::Transpose::kNoTrans,
                    blas::Transpose::kTrans);
    }
  }
}

// -----------------------------------------------------------------------------
// Elementwise Launchers
// -----------------------------------------------------------------------------

template <typename T, UnaryOpKind Op>
static void launch_unary_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  assert(in.batch_size() == out.batch_size() && in.coord_dim() == out.coord_dim());
  assert(in.flat_dim() == out.flat_dim());
  if (in.empty())
    return;
  const dim3 blocks(static_cast<unsigned int>((in.flat_dim() + 255) / 256), static_cast<unsigned int>(in.batch_size()));
  unary_jet_kernel<T, Op><<<blocks, 256, 0, ctx.stream()>>>(in, out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T, UnaryOpKind Op>
static void launch_unary_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n, bool accum) {
  if (n == 0)
    return;
  unary_vjp_kernel<T, Op>
      <<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(d_x, d_dy, d_dx, n, accum);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_tanh_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  launch_unary_jet<T, UnaryOpKind::kTanh>(ctx, in, out);
}
template <typename T>
void cuda_tanh_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n, bool accumulate_dx) {
  launch_unary_vjp<T, UnaryOpKind::kTanh>(ctx, d_x, d_dy, d_dx, n, accumulate_dx);
}
template <typename T>
void cuda_tanh_vjp_from_output(CudaContext& ctx,
                               const T* d_y,
                               const T* d_dy,
                               T* d_dx,
                               std::size_t n,
                               bool accumulate_dx) {
  if (n == 0)
    return;
  tanh_vjp_from_output_kernel<T>
      <<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(d_y, d_dy, d_dx, n, accumulate_dx);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_silu_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  launch_unary_jet<T, UnaryOpKind::kSilu>(ctx, in, out);
}
template <typename T>
void cuda_silu_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n, bool accumulate_dx) {
  launch_unary_vjp<T, UnaryOpKind::kSilu>(ctx, d_x, d_dy, d_dx, n, accumulate_dx);
}

template <typename T>
void cuda_gelu_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  launch_unary_jet<T, UnaryOpKind::kGelu>(ctx, in, out);
}
template <typename T>
void cuda_gelu_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n, bool accumulate_dx) {
  launch_unary_vjp<T, UnaryOpKind::kGelu>(ctx, d_x, d_dy, d_dx, n, accumulate_dx);
}

template <typename T>
void cuda_softplus_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  launch_unary_jet<T, UnaryOpKind::kSoftplus>(ctx, in, out);
}
template <typename T>
void cuda_softplus_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n, bool accumulate_dx) {
  launch_unary_vjp<T, UnaryOpKind::kSoftplus>(ctx, d_x, d_dy, d_dx, n, accumulate_dx);
}

template <typename T>
void cuda_exp_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  launch_unary_jet<T, UnaryOpKind::kExp>(ctx, in, out);
}
template <typename T>
void cuda_exp_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n, bool accumulate_dx) {
  launch_unary_vjp<T, UnaryOpKind::kExp>(ctx, d_x, d_dy, d_dx, n, accumulate_dx);
}

template <typename T>
void cuda_mul_jet(CudaContext& ctx, ConstDeviceJetView<T> a, ConstDeviceJetView<T> b, DeviceJetView<T> out) {
  assert(a.batch_size() == b.batch_size() && a.batch_size() == out.batch_size());
  assert(a.coord_dim() == b.coord_dim() && a.coord_dim() == out.coord_dim());
  assert(a.flat_dim() == b.flat_dim() && a.flat_dim() == out.flat_dim());
  if (a.empty())
    return;
  const dim3 blocks(static_cast<unsigned int>((a.flat_dim() + 255) / 256), static_cast<unsigned int>(a.batch_size()));
  mul_jet_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(a, b, out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_mul_vjp(CudaContext& ctx,
                  const T* d_a,
                  const T* d_b,
                  const T* d_dout,
                  T* d_da,
                  T* d_db,
                  std::size_t n,
                  bool accumulate) {
  if (n == 0)
    return;
  mul_vjp_kernel<T><<<static_cast<unsigned int>((n + 255) / 256), 256, 0, ctx.stream()>>>(d_a, d_b, d_dout, d_da, d_db,
                                                                                          n, accumulate);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// -----------------------------------------------------------------------------
// LayerNorm, Softmax & Multi-Head Attention Launchers
// -----------------------------------------------------------------------------

template <typename T>
void cuda_layernorm_jet(CudaContext& ctx,
                        ConstDeviceJetView<T> in,
                        const T* d_gamma,
                        const T* d_beta,
                        double eps,
                        DeviceJetView<T> out) {
  assert(in.batch_size() == out.batch_size() && in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens() && in.channels() == out.channels());
  if (in.empty())
    return;
  const std::size_t warps = in.batch_size() * in.num_tokens();
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  if (in.channels() <= 512) {
    layernorm_jet_warp_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(in, d_gamma, d_beta, eps, out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (in.channels() <= 2048) {
    layernorm_jet_warp_kernel<T, 64><<<blocks, 128, 0, ctx.stream()>>>(in, d_gamma, d_beta, eps, out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    throw std::invalid_argument("cuda_layernorm_jet: channel width > 2048 unsupported");
  }
}

template <typename T>
void cuda_layernorm_vjp(CudaContext& ctx,
                        ConstDeviceMatrixView<T> X_rows_x_c,
                        const T* d_gamma,
                        double eps,
                        ConstDeviceMatrixView<T> dY_rows_x_c,
                        DeviceMatrixView<T> dX_rows_x_c,
                        T* d_dgamma,
                        T* d_dbeta,
                        bool accumulate_params,
                        bool accumulate_dx) {
  const std::size_t rows = X_rows_x_c.rows();
  const std::size_t C = X_rows_x_c.cols();
  if (rows == 0 || C == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  T* d_dy_xh = (d_dgamma != nullptr) ? ctx.arena().alloc<T>(rows * C) : nullptr;
  const unsigned int blocks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  layernorm_vjp_warp_kernel<T>
      <<<blocks, 128, 0, ctx.stream()>>>(X_rows_x_c, d_gamma, eps, dY_rows_x_c, dX_rows_x_c, d_dy_xh, accumulate_dx);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (d_dgamma != nullptr) {
    blas::gemv<T>(ctx, blas::Transpose::kTrans, rows, C, T(1), d_dy_xh, C, ctx.ones_ptr<T>(rows),
                  accumulate_params ? T(1) : T(0), d_dgamma);
  }
  if (d_dbeta != nullptr) {
    blas::gemv<T>(ctx, blas::Transpose::kTrans, rows, C, T(1), dY_rows_x_c.data(), dY_rows_x_c.ld(),
                  ctx.ones_ptr<T>(rows), accumulate_params ? T(1) : T(0), d_dbeta);
  }
}

template <typename T>
void cuda_rmsnorm_jet(CudaContext& ctx, ConstDeviceJetView<T> in, const T* d_gamma, double eps, DeviceJetView<T> out) {
  assert(in.batch_size() == out.batch_size() && in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens() && in.channels() == out.channels());
  if (in.empty())
    return;
  const std::size_t warps = in.batch_size() * in.num_tokens();
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  if (in.channels() <= 512) {
    rmsnorm_jet_warp_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(in, d_gamma, eps, out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (in.channels() <= 2048) {
    rmsnorm_jet_warp_kernel<T, 64><<<blocks, 128, 0, ctx.stream()>>>(in, d_gamma, eps, out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    throw std::invalid_argument("cuda_rmsnorm_jet: channel width > 2048 unsupported");
  }
}

template <typename T>
void cuda_rmsnorm_vjp(CudaContext& ctx,
                      ConstDeviceMatrixView<T> X_rows_x_c,
                      const T* d_gamma,
                      double eps,
                      ConstDeviceMatrixView<T> dY_rows_x_c,
                      DeviceMatrixView<T> dX_rows_x_c,
                      T* d_dgamma,
                      bool accumulate_params,
                      bool accumulate_dx) {
  const std::size_t rows = X_rows_x_c.rows();
  const std::size_t C = X_rows_x_c.cols();
  if (rows == 0 || C == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  T* d_dy_xh = (d_dgamma != nullptr) ? ctx.arena().alloc<T>(rows * C) : nullptr;
  const unsigned int blocks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  rmsnorm_vjp_warp_kernel<T>
      <<<blocks, 128, 0, ctx.stream()>>>(X_rows_x_c, d_gamma, eps, dY_rows_x_c, dX_rows_x_c, d_dy_xh, accumulate_dx);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (d_dgamma != nullptr) {
    blas::gemv<T>(ctx, blas::Transpose::kTrans, rows, C, T(1), d_dy_xh, C, ctx.ones_ptr<T>(rows),
                  accumulate_params ? T(1) : T(0), d_dgamma);
  }
}

template <typename T>
void cuda_softmax_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out) {
  assert(in.batch_size() == out.batch_size() && in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens() && in.channels() == out.channels());
  if (in.empty())
    return;
  const std::size_t warps = in.batch_size() * in.num_tokens();
  const unsigned int blocks = static_cast<unsigned int>((warps * 32 + 127) / 128);
  if (in.channels() <= 512) {
    softmax_jet_warp_kernel<T, 16><<<blocks, 128, 0, ctx.stream()>>>(in, out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (in.channels() <= 2048) {
    softmax_jet_warp_kernel<T, 64><<<blocks, 128, 0, ctx.stream()>>>(in, out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    throw std::invalid_argument("cuda_softmax_jet: channel width > 2048 unsupported");
  }
}

template <typename T>
void cuda_softmax_vjp(CudaContext& ctx,
                      ConstDeviceMatrixView<T> S_rows_x_k,
                      ConstDeviceMatrixView<T> dP_rows_x_k,
                      DeviceMatrixView<T> dS_rows_x_k,
                      bool accumulate_ds) {
  const std::size_t rows = S_rows_x_k.rows();
  const std::size_t K = S_rows_x_k.cols();
  if (rows == 0 || K == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  DeviceMatrixView<T> P = make_device_arena_matrix<T>(ctx.arena(), rows, K);
  const unsigned int blocks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  softmax_fwd_warp_kernel<T><<<blocks, 128, 0, ctx.stream()>>>(S_rows_x_k, P);
  FERMINET_CUDA_LAUNCH_CHECK();
  softmax_vjp_from_probs_warp_kernel<T><<<blocks, 128, 0, ctx.stream()>>>(P, dP_rows_x_k, dS_rows_x_k, accumulate_ds);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_attention_jet_impl(CudaContext& ctx,
                             ConstDeviceJetView<T> query,
                             ConstDeviceJetView<T> key,
                             ConstDeviceJetView<T> value,
                             ConstDeviceMatrixView<T> W_q,
                             ConstDeviceMatrixView<T> W_k,
                             ConstDeviceMatrixView<T> W_v,
                             ConstDeviceMatrixView<T> W_out,
                             std::size_t num_heads,
                             std::size_t head_dim,
                             DeviceJetView<T> out,
                             bool accumulate) {
  const std::size_t B = query.batch_size();
  const std::size_t D = query.coord_dim();
  const std::size_t T_q = query.num_tokens();
  const std::size_t T_kv = key.num_tokens();
  const std::size_t qkv_dim = num_heads * head_dim;
  assert(W_q.cols() == qkv_dim && W_k.cols() == qkv_dim && W_v.cols() == qkv_dim);
  assert(W_out.rows() == qkv_dim && out.channels() == W_out.cols());
  if (B == 0 || T_q == 0 || qkv_dim == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  DeviceJetView<T> Q = make_device_arena_jet<T>(ctx.arena(), B, D, T_q, qkv_dim);
  DeviceJetView<T> K = make_device_arena_jet<T>(ctx.arena(), B, D, T_kv, qkv_dim);
  DeviceJetView<T> V = make_device_arena_jet<T>(ctx.arena(), B, D, T_kv, qkv_dim);

  cuda_linear_jet<T>(ctx, query, W_q, nullptr, Q);
  cuda_linear_jet<T>(ctx, key, W_k, nullptr, K);
  cuda_linear_jet<T>(ctx, value, W_v, nullptr, V);

  const std::size_t B_eff = B * num_heads;
  const bool wide = std::is_same_v<T, float> && accumulate && num_heads > 1 &&
                    ctx.matmul_precision() == MatmulPrecision::kDefaultFp32;
  auto Qh = Q, Kh = K, Vh = V;
  if (!wide) {
    Qh = make_device_arena_jet<T>(ctx.arena(), B_eff, D, T_q, head_dim);
    Kh = make_device_arena_jet<T>(ctx.arena(), B_eff, D, T_kv, head_dim);
    Vh = make_device_arena_jet<T>(ctx.arena(), B_eff, D, T_kv, head_dim);
    transpose_attention_heads<false>(ctx, Q, Qh);
    transpose_attention_heads<false>(ctx, K, Kh);
    transpose_attention_heads<false>(ctx, V, Vh);
  }
  const auto projected_heads = wide ? num_heads : 1;

  DeviceJetView<T> S = make_device_arena_jet<T>(ctx.arena(), B_eff, D, T_q, T_kv);
  DeviceJetView<T> P = make_device_arena_jet<T>(ctx.arena(), B_eff, D, T_q, T_kv);
  DeviceJetView<T> Ah = make_device_arena_jet<T>(ctx.arena(), B_eff, D, T_q, head_dim);

  const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(head_dim)));
  matmul_jet_impl<T>(ctx, Qh, Kh, blas::Transpose::kTrans, scale, S, projected_heads, projected_heads);
  cuda_softmax_jet<T>(ctx, S, P);
  matmul_jet_impl<T>(ctx, P, Vh, blas::Transpose::kNoTrans, T(1), Ah, 1, projected_heads);

  DeviceJetView<T> attn_concat = make_device_arena_jet<T>(ctx.arena(), B, D, T_q, qkv_dim);
  transpose_attention_heads<true>(ctx, attn_concat, Ah);

  if (accumulate) {
    auto out_matrix = out.stacked_matrix();
    blas::gemm<T>(ctx, attn_concat.stacked_matrix(), W_out, out_matrix, T(1), T(1));
  } else {
    cuda_linear_jet<T>(ctx, attn_concat, W_out, nullptr, out);
  }
}

template <typename T>
void cuda_attention_jet(CudaContext& ctx,
                        ConstDeviceJetView<T> query,
                        ConstDeviceJetView<T> key,
                        ConstDeviceJetView<T> value,
                        ConstDeviceMatrixView<T> W_q,
                        ConstDeviceMatrixView<T> W_k,
                        ConstDeviceMatrixView<T> W_v,
                        ConstDeviceMatrixView<T> W_out,
                        std::size_t num_heads,
                        std::size_t head_dim,
                        DeviceJetView<T> out) {
  cuda_attention_jet_impl(ctx, query, key, value, W_q, W_k, W_v, W_out, num_heads, head_dim, out, false);
}

template <typename T>
void cuda_self_attention_add_jet(CudaContext& ctx,
                                 ConstDeviceJetView<T> input,
                                 ConstDeviceMatrixView<T> W_q,
                                 ConstDeviceMatrixView<T> W_k,
                                 ConstDeviceMatrixView<T> W_v,
                                 ConstDeviceMatrixView<T> W_out,
                                 std::size_t num_heads,
                                 std::size_t head_dim,
                                 DeviceJetView<T> out) {
  // The projection consumes input before the output GEMM can overwrite the residual.
  cuda_attention_jet_impl(ctx, input, input, input, W_q, W_k, W_v, W_out, num_heads, head_dim, out, true);
}

template <typename T>
void cuda_attention_vjp(CudaContext& ctx,
                        ConstDeviceMatrixView<T> query_bt_x_c,
                        ConstDeviceMatrixView<T> key_bt_x_c,
                        ConstDeviceMatrixView<T> value_bt_x_c,
                        std::size_t batch_walkers,
                        std::size_t t_q,
                        std::size_t t_kv,
                        ConstDeviceMatrixView<T> W_q,
                        ConstDeviceMatrixView<T> W_k,
                        ConstDeviceMatrixView<T> W_v,
                        ConstDeviceMatrixView<T> W_out,
                        ConstDeviceMatrixView<T> dOut_bt_x_cout,
                        std::size_t num_heads,
                        std::size_t head_dim,
                        DeviceMatrixView<T> d_query,
                        DeviceMatrixView<T> d_key,
                        DeviceMatrixView<T> d_value,
                        DeviceMatrixView<T> dW_q,
                        DeviceMatrixView<T> dW_k,
                        DeviceMatrixView<T> dW_v,
                        DeviceMatrixView<T> dW_out,
                        bool accumulate_params,
                        bool accumulate_dx) {
  const std::size_t B = batch_walkers;
  const std::size_t qkv_dim = num_heads * head_dim;
  if (B == 0 || t_q == 0 || t_kv == 0 || qkv_dim == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  DeviceMatrixView<T> Q = make_device_arena_matrix<T>(ctx.arena(), B * t_q, qkv_dim);
  DeviceMatrixView<T> K = make_device_arena_matrix<T>(ctx.arena(), B * t_kv, qkv_dim);
  DeviceMatrixView<T> V = make_device_arena_matrix<T>(ctx.arena(), B * t_kv, qkv_dim);

  blas::gemm<T>(ctx, query_bt_x_c, W_q, Q, T(1), T(0));
  blas::gemm<T>(ctx, key_bt_x_c, W_k, K, T(1), T(0));
  blas::gemm<T>(ctx, value_bt_x_c, W_v, V, T(1), T(0));

  // Split `[B, 1, T, H, d_h]` -> `[B * H, T, d_h]` using `split_jet_heads_kernel` with `planes = 1`!
  const std::size_t B_eff = B * num_heads;
  T* Qh = ctx.arena().alloc<T>(B_eff * t_q * head_dim);
  T* Kh = ctx.arena().alloc<T>(B_eff * t_kv * head_dim);
  T* Vh = ctx.arena().alloc<T>(B_eff * t_kv * head_dim);

  const std::size_t tot_q = B * t_q * qkv_dim;
  const std::size_t tot_kv = B * t_kv * qkv_dim;
  split_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_q + 255) / 256), 256, 0, ctx.stream()>>>(
      Q.data(), Qh, B, 1, t_q, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_kv + 255) / 256), 256, 0, ctx.stream()>>>(
      K.data(), Kh, B, 1, t_kv, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_kv + 255) / 256), 256, 0, ctx.stream()>>>(
      V.data(), Vh, B, 1, t_kv, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(head_dim)));
  T* Sh = ctx.arena().alloc<T>(B_eff * t_q * t_kv);
  T* Ph = ctx.arena().alloc<T>(B_eff * t_q * t_kv);
  T* Ah = ctx.arena().alloc<T>(B_eff * t_q * head_dim);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, t_q, t_kv, head_dim, scale, Qh,
                                head_dim, static_cast<long long>(t_q * head_dim), Kh, head_dim,
                                static_cast<long long>(t_kv * head_dim), T(0), Sh, t_kv,
                                static_cast<long long>(t_q * t_kv), B_eff);

  const std::size_t s_rows = B_eff * t_q;
  const unsigned int s_blocks = static_cast<unsigned int>((s_rows * 32 + 127) / 128);
  softmax_fwd_warp_kernel<T><<<s_blocks, 128, 0, ctx.stream()>>>(ConstDeviceMatrixView<T>(Sh, s_rows, t_kv),
                                                                 DeviceMatrixView<T>(Ph, s_rows, t_kv));
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, t_q, head_dim, t_kv, T(1),
                                Ph, t_kv, static_cast<long long>(t_q * t_kv), Vh, head_dim,
                                static_cast<long long>(t_kv * head_dim), T(0), Ah, head_dim,
                                static_cast<long long>(t_q * head_dim), B_eff);

  DeviceMatrixView<T> attn_concat = make_device_arena_matrix<T>(ctx.arena(), B * t_q, qkv_dim);
  merge_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_q + 255) / 256), 256, 0, ctx.stream()>>>(
      Ah, attn_concat.data(), B, 1, t_q, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 1. VJP through W_out:
  DeviceMatrixView<T> dAttn = make_device_arena_matrix<T>(ctx.arena(), B * t_q, qkv_dim);
  cuda_linear_vjp_batched<T>(ctx, attn_concat, B, t_q, W_out, dOut_bt_x_cout, dAttn, dW_out, nullptr, accumulate_params,
                             false);

  T* dAh = ctx.arena().alloc<T>(B_eff * t_q * head_dim);
  split_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_q + 255) / 256), 256, 0, ctx.stream()>>>(
      dAttn.data(), dAh, B, 1, t_q, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 2. VJP through Ah = Ph * Vh -> dPh, dVh:
  T* dPh = ctx.arena().alloc<T>(B_eff * t_q * t_kv);
  T* dSh = ctx.arena().alloc<T>(B_eff * t_q * t_kv);
  T* dQh = ctx.arena().alloc<T>(B_eff * t_q * head_dim);
  T* dKh = ctx.arena().alloc<T>(B_eff * t_kv * head_dim);
  T* dVh = ctx.arena().alloc<T>(B_eff * t_kv * head_dim);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, t_q, t_kv, head_dim, T(1), dAh,
                                head_dim, static_cast<long long>(t_q * head_dim), Vh, head_dim,
                                static_cast<long long>(t_kv * head_dim), T(0), dPh, t_kv,
                                static_cast<long long>(t_q * t_kv), B_eff);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, t_kv, head_dim, t_q, T(1), Ph,
                                t_kv, static_cast<long long>(t_q * t_kv), dAh, head_dim,
                                static_cast<long long>(t_q * head_dim), T(0), dVh, head_dim,
                                static_cast<long long>(t_kv * head_dim), B_eff);

  softmax_vjp_from_probs_warp_kernel<T><<<s_blocks, 128, 0, ctx.stream()>>>(
      ConstDeviceMatrixView<T>(Ph, s_rows, t_kv), ConstDeviceMatrixView<T>(dPh, s_rows, t_kv),
      DeviceMatrixView<T>(dSh, s_rows, t_kv), false);
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, t_q, head_dim, t_kv, scale,
                                dSh, t_kv, static_cast<long long>(t_q * t_kv), Kh, head_dim,
                                static_cast<long long>(t_kv * head_dim), T(0), dQh, head_dim,
                                static_cast<long long>(t_q * head_dim), B_eff);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, t_kv, head_dim, t_q, scale,
                                dSh, t_kv, static_cast<long long>(t_q * t_kv), Qh, head_dim,
                                static_cast<long long>(t_q * head_dim), T(0), dKh, head_dim,
                                static_cast<long long>(t_kv * head_dim), B_eff);

  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B * t_q, qkv_dim);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B * t_kv, qkv_dim);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B * t_kv, qkv_dim);

  merge_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_q + 255) / 256), 256, 0, ctx.stream()>>>(
      dQh, dQ.data(), B, 1, t_q, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  merge_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_kv + 255) / 256), 256, 0, ctx.stream()>>>(
      dKh, dK.data(), B, 1, t_kv, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  merge_jet_heads_kernel<T><<<static_cast<unsigned int>((tot_kv + 255) / 256), 256, 0, ctx.stream()>>>(
      dVh, dV.data(), B, 1, t_kv, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  // Zero d_query/d_key/d_value if `!accumulate_dx`, then accumulate (`+=`) all 3 safely!
  if (!accumulate_dx) {
    if (!d_query.empty())
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_query.data(), 0, d_query.size() * sizeof(T), ctx.stream()));
    if (!d_key.empty())
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_key.data(), 0, d_key.size() * sizeof(T), ctx.stream()));
    if (!d_value.empty())
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_value.data(), 0, d_value.size() * sizeof(T), ctx.stream()));
  }

  cuda_linear_vjp_batched<T>(ctx, query_bt_x_c, B, t_q, W_q, dQ, d_query, dW_q, nullptr, accumulate_params, true);
  cuda_linear_vjp_batched<T>(ctx, key_bt_x_c, B, t_kv, W_k, dK, d_key, dW_k, nullptr, accumulate_params, true);
  cuda_linear_vjp_batched<T>(ctx, value_bt_x_c, B, t_kv, W_v, dV, d_value, dW_v, nullptr, accumulate_params, true);
}

// -----------------------------------------------------------------------------
// Warp-Fused FP64-Promoted Slater & Sherman-Morrison Launchers
// -----------------------------------------------------------------------------

template <typename T>
void cuda_slater_per_matrix_fp64(CudaContext& ctx,
                                 ConstDeviceJetView<T> A_mats,
                                 std::size_t N,
                                 double* d_signs_out,
                                 double* d_logabs_out,
                                 double* d_grads_out,
                                 double* d_laps_out,
                                 double* d_A_inv_T_out) {
  const std::size_t M_mats = A_mats.batch_size();
  assert(A_mats.num_tokens() == 1 && A_mats.channels() == N * N);
  if (M_mats == 0)
    return;
  if (N == 0) {
    throw std::invalid_argument("cuda_slater_per_matrix_fp64 requires N >= 1");
  }

  const int n_int = static_cast<int>(N);
  const bool need_grads = (d_grads_out != nullptr);
  const bool need_laps = (d_laps_out != nullptr);
  const bool need_inv_out = (d_A_inv_T_out != nullptr);

  if (N <= 32 && !need_grads && !need_laps && !need_inv_out) {
    if (N <= 8) {
      const unsigned int blocks = static_cast<unsigned int>((M_mats + 3) / 4);
      slater_lu_only_fp64_kernel<T, 8, 4><<<blocks, 128, 0, ctx.stream()>>>(A_mats, n_int, d_signs_out, d_logabs_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (N <= 16) {
      const unsigned int blocks = static_cast<unsigned int>((M_mats + 3) / 4);
      slater_lu_only_fp64_kernel<T, 16, 4><<<blocks, 128, 0, ctx.stream()>>>(A_mats, n_int, d_signs_out, d_logabs_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      const unsigned int blocks = static_cast<unsigned int>((M_mats + 1) / 2);
      slater_lu_only_fp64_kernel<T, 32, 2><<<blocks, 64, 0, ctx.stream()>>>(A_mats, n_int, d_signs_out, d_logabs_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  if (N <= 8) {
    const unsigned int blocks = static_cast<unsigned int>((M_mats + 3) / 4);
    slater_per_matrix_fp64_kernel<T, 8, 4><<<blocks, 128, 0, ctx.stream()>>>(A_mats, n_int, d_signs_out, d_logabs_out,
                                                                             d_grads_out, d_laps_out, d_A_inv_T_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (N <= 16) {
    const unsigned int blocks = static_cast<unsigned int>((M_mats + 3) / 4);
    slater_per_matrix_fp64_kernel<T, 16, 4><<<blocks, 128, 0, ctx.stream()>>>(A_mats, n_int, d_signs_out, d_logabs_out,
                                                                              d_grads_out, d_laps_out, d_A_inv_T_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else if (N <= 32) {
    const unsigned int blocks = static_cast<unsigned int>(M_mats);
    slater_per_matrix_fp64_kernel<T, 32, 1><<<blocks, 32, 0, ctx.stream()>>>(A_mats, n_int, d_signs_out, d_logabs_out,
                                                                             d_grads_out, d_laps_out, d_A_inv_T_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t stride_m = 3ULL * N * N + N;
    double* d_work = ctx.arena().alloc<double>(M_mats * stride_m);
    if (need_laps && A_mats.coord_dim() > 0) {
      double* inverse_t = need_inv_out ? d_A_inv_T_out : ctx.arena().alloc<double>(M_mats * N * N);
      slater_per_matrix_large_fp64_kernel<T><<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
          A_mats, n_int, d_work, d_signs_out, d_logabs_out, nullptr, nullptr, inverse_t);
      FERMINET_CUDA_LAUNCH_CHECK();
      large_slater_derivatives(ctx, A_mats, N, inverse_t, d_signs_out, d_grads_out, d_laps_out);
      return;
    }
    slater_per_matrix_large_fp64_kernel<T><<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
        A_mats, n_int, d_work, d_signs_out, d_logabs_out, d_grads_out, d_laps_out, d_A_inv_T_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void cuda_combine_slater_matrices(CudaContext& ctx,
                                  std::size_t walkers,
                                  std::size_t determinants,
                                  std::size_t dims,
                                  const double* signs,
                                  const double* logs,
                                  const double* grads,
                                  const double* laps,
                                  T* sign,
                                  T* log,
                                  T* grad,
                                  T* lap) {
  const auto blocks = static_cast<unsigned int>((walkers + 3) / 4);
  logdet_matmul_walker_warp_kernel<T><<<blocks, 128, 0, ctx.stream()>>>(
      walkers, determinants, dims, signs, logs, grads, laps, nullptr, nullptr, sign, log, grad, lap, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_slater_slogdet_jet_vjp(CudaContext& ctx,
                                 ConstDeviceJetView<T> A_jet,
                                 std::size_t N,
                                 const T* d_det_weights,
                                 const T* d_upstream_dlog,
                                 T* d_sign_out,
                                 T* d_logabs_out,
                                 T* d_grad_out,
                                 T* d_lap_out,
                                 T* d_A_bar_out) {
  const std::size_t B = A_jet.batch_size();
  const std::size_t D = A_jet.coord_dim();
  const std::size_t K_det = A_jet.num_tokens();
  const std::size_t NN = N * N;
  assert(A_jet.channels() == NN);
  if (B == 0 || K_det == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t M_mats = B * K_det;

  ConstDeviceJetView<T> mats_view;
  if (K_det == 1) {
    mats_view = ConstDeviceJetView<T>(A_jet.data(), B, D, 1, NN);
  } else {
    T* d_packed = ctx.arena().alloc<T>(A_jet.total_size());
    pack_bk_orbital_jet_kernel<T>
        <<<static_cast<unsigned int>((A_jet.total_size() + 255) / 256), 256, 0, ctx.stream()>>>(A_jet, d_packed);
    FERMINET_CUDA_LAUNCH_CHECK();
    mats_view = ConstDeviceJetView<T>(d_packed, M_mats, D, 1, NN);
  }

  const bool need_derivs = (d_grad_out != nullptr) || (d_lap_out != nullptr);
  double* d_det_signs = ctx.arena().alloc<double>(M_mats);
  double* d_det_logabs = ctx.arena().alloc<double>(M_mats);
  double* d_det_grads = need_derivs ? ctx.arena().alloc<double>(M_mats * D) : nullptr;
  double* d_det_laps = (d_lap_out != nullptr) ? ctx.arena().alloc<double>(M_mats) : nullptr;
  double* d_ainvt = (d_A_bar_out != nullptr) ? ctx.arena().alloc<double>(M_mats * NN) : nullptr;
  double* d_alpha = (d_A_bar_out != nullptr) ? ctx.arena().alloc<double>(M_mats) : nullptr;

  cuda_slater_per_matrix_fp64<T>(ctx, mats_view, N, d_det_signs, d_det_logabs, d_det_grads, d_det_laps, d_ainvt);

  const unsigned int w_blocks = static_cast<unsigned int>((B * 32 + 127) / 128);
  logdet_matmul_walker_warp_kernel<T><<<w_blocks, 128, 0, ctx.stream()>>>(
      B, K_det, D, d_det_signs, d_det_logabs, d_det_grads, d_det_laps, d_det_weights, d_upstream_dlog, d_sign_out,
      d_logabs_out, d_grad_out, d_lap_out, d_alpha);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (d_A_bar_out != nullptr) {
    const std::size_t tot = M_mats * NN;
    scale_ainvt_to_abar_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        M_mats, NN, d_alpha, d_ainvt, d_A_bar_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void cuda_slater_spin_block_slogdet_jet_vjp(CudaContext& ctx,
                                            ConstDeviceJetView<T> A_alpha_jet,
                                            std::size_t N_alpha,
                                            ConstDeviceJetView<T> A_beta_jet,
                                            std::size_t N_beta,
                                            const T* d_det_weights,
                                            const T* d_upstream_dlog,
                                            T* d_sign_out,
                                            T* d_logabs_out,
                                            T* d_grad_out,
                                            T* d_lap_out,
                                            T* d_A_alpha_bar_out,
                                            T* d_A_beta_bar_out) {
  if (N_beta == 0) {
    cuda_slater_slogdet_jet_vjp<T>(ctx, A_alpha_jet, N_alpha, d_det_weights, d_upstream_dlog, d_sign_out, d_logabs_out,
                                   d_grad_out, d_lap_out, d_A_alpha_bar_out);
    return;
  }
  if (N_alpha == 0) {
    cuda_slater_slogdet_jet_vjp<T>(ctx, A_beta_jet, N_beta, d_det_weights, d_upstream_dlog, d_sign_out, d_logabs_out,
                                   d_grad_out, d_lap_out, d_A_beta_bar_out);
    return;
  }

  const std::size_t B = A_alpha_jet.batch_size();
  const std::size_t D = A_alpha_jet.coord_dim();
  const std::size_t K_det = A_alpha_jet.num_tokens();
  const std::size_t M_mats = B * K_det;
  const std::size_t NNa = N_alpha * N_alpha;
  const std::size_t NNb = N_beta * N_beta;
  if (M_mats == 0)
    return;

  DeviceArenaScope scope(ctx.arena());

  auto pack_spin = [&](ConstDeviceJetView<T> src, std::size_t NN) {
    if (K_det == 1)
      return ConstDeviceJetView<T>(src.data(), B, D, 1, NN);
    T* buf = ctx.arena().alloc<T>(src.total_size());
    pack_bk_orbital_jet_kernel<T>
        <<<static_cast<unsigned int>((src.total_size() + 255) / 256), 256, 0, ctx.stream()>>>(src, buf);
    FERMINET_CUDA_LAUNCH_CHECK();
    return ConstDeviceJetView<T>(buf, M_mats, D, 1, NN);
  };

  ConstDeviceJetView<T> mats_a = pack_spin(A_alpha_jet, NNa);
  ConstDeviceJetView<T> mats_b = pack_spin(A_beta_jet, NNb);

  const bool need_derivs = (d_grad_out != nullptr) || (d_lap_out != nullptr);
  double* sa = ctx.arena().alloc<double>(M_mats);
  double* la = ctx.arena().alloc<double>(M_mats);
  double* ga = need_derivs ? ctx.arena().alloc<double>(M_mats * D) : nullptr;
  double* lapa = (d_lap_out != nullptr) ? ctx.arena().alloc<double>(M_mats) : nullptr;
  double* invta = (d_A_alpha_bar_out != nullptr) ? ctx.arena().alloc<double>(M_mats * NNa) : nullptr;

  double* sb = ctx.arena().alloc<double>(M_mats);
  double* lb = ctx.arena().alloc<double>(M_mats);
  double* gb = need_derivs ? ctx.arena().alloc<double>(M_mats * D) : nullptr;
  double* lapb = (d_lap_out != nullptr) ? ctx.arena().alloc<double>(M_mats) : nullptr;
  double* invtb = (d_A_beta_bar_out != nullptr) ? ctx.arena().alloc<double>(M_mats * NNb) : nullptr;

  cuda_slater_per_matrix_fp64<T>(ctx, mats_a, N_alpha, sa, la, ga, lapa, invta);
  cuda_slater_per_matrix_fp64<T>(ctx, mats_b, N_beta, sb, lb, gb, lapb, invtb);

  double* s_tot = ctx.arena().alloc<double>(M_mats);
  double* l_tot = ctx.arena().alloc<double>(M_mats);
  double* g_tot = need_derivs ? ctx.arena().alloc<double>(M_mats * D) : nullptr;
  double* lap_tot = (d_lap_out != nullptr) ? ctx.arena().alloc<double>(M_mats) : nullptr;

  combine_spin_dets_fp64_kernel<<<static_cast<unsigned int>((M_mats + 255) / 256), 256, 0, ctx.stream()>>>(
      M_mats, D, sa, la, ga, lapa, sb, lb, gb, lapb, s_tot, l_tot, g_tot, lap_tot);
  FERMINET_CUDA_LAUNCH_CHECK();

  const bool need_vjp = (d_A_alpha_bar_out != nullptr) || (d_A_beta_bar_out != nullptr);
  double* d_alpha = need_vjp ? ctx.arena().alloc<double>(M_mats) : nullptr;

  const unsigned int w_blocks = static_cast<unsigned int>((B * 32 + 127) / 128);
  logdet_matmul_walker_warp_kernel<T><<<w_blocks, 128, 0, ctx.stream()>>>(B, K_det, D, s_tot, l_tot, g_tot, lap_tot,
                                                                          d_det_weights, d_upstream_dlog, d_sign_out,
                                                                          d_logabs_out, d_grad_out, d_lap_out, d_alpha);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (d_A_alpha_bar_out != nullptr) {
    scale_ainvt_to_abar_kernel<T><<<static_cast<unsigned int>((M_mats * NNa + 255) / 256), 256, 0, ctx.stream()>>>(
        M_mats, NNa, d_alpha, invta, d_A_alpha_bar_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (d_A_beta_bar_out != nullptr) {
    scale_ainvt_to_abar_kernel<T><<<static_cast<unsigned int>((M_mats * NNb + 255) / 256), 256, 0, ctx.stream()>>>(
        M_mats, NNb, d_alpha, invtb, d_A_beta_bar_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void cuda_sherman_morrison_row_ratio_batched(CudaContext& ctx,
                                             const T* d_A_inv_batch,
                                             std::size_t N,
                                             const int* d_inv_indices,
                                             const int* d_row_indices,
                                             const T* d_new_rows,
                                             std::size_t num_items,
                                             T* d_ratios_out) {
  if (num_items == 0 || N == 0)
    return;
  sm_row_ratio_batched_kernel<T><<<static_cast<unsigned int>((num_items + 255) / 256), 256, 0, ctx.stream()>>>(
      d_A_inv_batch, N, d_inv_indices, d_row_indices, d_new_rows, num_items, d_ratios_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_sherman_morrison_row_update_batched(CudaContext& ctx,
                                              T* d_A_inv_batch,
                                              std::size_t N,
                                              const int* d_row_indices,
                                              const T* d_new_rows,
                                              const int* d_accept_mask,
                                              std::size_t batch_size,
                                              T* d_ratios_out) {
  if (batch_size == 0 || N == 0)
    return;
  if (N > 32) {
    throw std::invalid_argument("cuda_sherman_morrison_row_update_batched warp kernel requires N <= 32");
  }
  const unsigned int blocks = static_cast<unsigned int>((batch_size + 3) / 4);
  sm_row_update_warp_kernel<T><<<blocks, 128, 0, ctx.stream()>>>(d_A_inv_batch, static_cast<int>(N), d_row_indices,
                                                                 d_new_rows, d_accept_mask, batch_size, d_ratios_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// =============================================================================
// Explicit Template Instantiations (`float` and `double`)
// =============================================================================

#define FERMINET_INSTANTIATE_CUDA_KERNELS(T)                                                                          \
  template void cuda_rng_uniform<T>(CudaContext&, T*, std::size_t, std::uint64_t, std::uint64_t, std::uint64_t);      \
  template void cuda_rng_normal<T>(CudaContext&, T*, std::size_t, std::uint64_t, std::uint64_t, std::uint64_t, T, T); \
  template void cuda_seed_coordinates_jet<T>(CudaContext&, const T*, DeviceJetView<T>, const T*);                     \
  template void cuda_copy_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                              \
  template void cuda_add_jet<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceJetView<T>, DeviceJetView<T>);        \
  template void cuda_axpy_jet<T>(CudaContext&, T, ConstDeviceJetView<T>, DeviceJetView<T>);                           \
  template void cuda_scale_jet<T>(CudaContext&, T, DeviceJetView<T>);                                                 \
  template void cuda_add_bias_jet<T>(CudaContext&, const T*, DeviceJetView<T>);                                       \
  template void cuda_linear_jet<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceMatrixView<T>, const T*,           \
                                   DeviceJetView<T>);                                                                 \
  template void cuda_linear_jet_strided_walkers<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceMatrixView<T>,     \
                                                   const T*, DeviceJetView<T>);                                       \
  template void cuda_matmul_jet_batched<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceJetView<T>,                \
                                           blas::Transpose, T, DeviceJetView<T>);                                     \
  template void cuda_linear_vjp_batched<T>(                                                                           \
      CudaContext&, ConstDeviceMatrixView<T>, std::size_t, std::size_t, ConstDeviceMatrixView<T>,                     \
      ConstDeviceMatrixView<T>, DeviceMatrixView<T>, DeviceMatrixView<T>, T*, bool, bool, DeviceMatrixView<T>,        \
      DeviceMatrixView<T>, bool, DeviceMatrixView<T>, std::size_t, bool, std::size_t, T, const T*);                   \
  template void cuda_tanh_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                              \
  template void cuda_tanh_vjp<T>(CudaContext&, const T*, const T*, T*, std::size_t, bool);                            \
  template void cuda_tanh_vjp_from_output<T>(CudaContext&, const T*, const T*, T*, std::size_t, bool);                \
  template void cuda_silu_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                              \
  template void cuda_silu_vjp<T>(CudaContext&, const T*, const T*, T*, std::size_t, bool);                            \
  template void cuda_gelu_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                              \
  template void cuda_gelu_vjp<T>(CudaContext&, const T*, const T*, T*, std::size_t, bool);                            \
  template void cuda_softplus_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                          \
  template void cuda_softplus_vjp<T>(CudaContext&, const T*, const T*, T*, std::size_t, bool);                        \
  template void cuda_exp_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                               \
  template void cuda_exp_vjp<T>(CudaContext&, const T*, const T*, T*, std::size_t, bool);                             \
  template void cuda_mul_jet<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceJetView<T>, DeviceJetView<T>);        \
  template void cuda_mul_vjp<T>(CudaContext&, const T*, const T*, const T*, T*, T*, std::size_t, bool);               \
  template void cuda_layernorm_jet<T>(CudaContext&, ConstDeviceJetView<T>, const T*, const T*, double,                \
                                      DeviceJetView<T>);                                                              \
  template void cuda_layernorm_vjp<T>(CudaContext&, ConstDeviceMatrixView<T>, const T*, double,                       \
                                      ConstDeviceMatrixView<T>, DeviceMatrixView<T>, T*, T*, bool, bool);             \
  template void cuda_rmsnorm_jet<T>(CudaContext&, ConstDeviceJetView<T>, const T*, double, DeviceJetView<T>);         \
  template void cuda_rmsnorm_vjp<T>(CudaContext&, ConstDeviceMatrixView<T>, const T*, double,                         \
                                    ConstDeviceMatrixView<T>, DeviceMatrixView<T>, T*, bool, bool);                   \
  template void cuda_softmax_jet<T>(CudaContext&, ConstDeviceJetView<T>, DeviceJetView<T>);                           \
  template void cuda_softmax_vjp<T>(CudaContext&, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>,                 \
                                    DeviceMatrixView<T>, bool);                                                       \
  template void cuda_attention_jet<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceJetView<T>,                     \
                                      ConstDeviceJetView<T>, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>,      \
                                      ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, std::size_t, std::size_t,   \
                                      DeviceJetView<T>);                                                              \
  template void cuda_self_attention_add_jet<T>(CudaContext&, ConstDeviceJetView<T>, ConstDeviceMatrixView<T>,         \
                                               ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>,                    \
                                               ConstDeviceMatrixView<T>, std::size_t, std::size_t, DeviceJetView<T>); \
  template void cuda_attention_vjp<T>(                                                                                \
      CudaContext&, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, std::size_t,        \
      std::size_t, std::size_t, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>,         \
      ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, std::size_t, std::size_t, DeviceMatrixView<T>,              \
      DeviceMatrixView<T>, DeviceMatrixView<T>, DeviceMatrixView<T>, DeviceMatrixView<T>, DeviceMatrixView<T>,        \
      DeviceMatrixView<T>, bool, bool);                                                                               \
  template void cuda_slater_per_matrix_fp64<T>(CudaContext&, ConstDeviceJetView<T>, std::size_t, double*, double*,    \
                                               double*, double*, double*);                                            \
  template void cuda_combine_slater_matrices<T>(CudaContext&, std::size_t, std::size_t, std::size_t, const double*,   \
                                                const double*, const double*, const double*, T*, T*, T*, T*);         \
  template void cuda_slater_slogdet_jet_vjp<T>(CudaContext&, ConstDeviceJetView<T>, std::size_t, const T*, const T*,  \
                                               T*, T*, T*, T*, T*);                                                   \
  template void cuda_slater_spin_block_slogdet_jet_vjp<T>(CudaContext&, ConstDeviceJetView<T>, std::size_t,           \
                                                          ConstDeviceJetView<T>, std::size_t, const T*, const T*, T*, \
                                                          T*, T*, T*, T*, T*);                                        \
  template void cuda_sherman_morrison_row_ratio_batched<T>(CudaContext&, const T*, std::size_t, const int*,           \
                                                           const int*, const T*, std::size_t, T*);                    \
  template void cuda_sherman_morrison_row_update_batched<T>(CudaContext&, T*, std::size_t, const int*, const T*,      \
                                                            const int*, std::size_t, T*);

FERMINET_INSTANTIATE_CUDA_KERNELS(float)
FERMINET_INSTANTIATE_CUDA_KERNELS(double)

#undef FERMINET_INSTANTIATE_CUDA_KERNELS

}  // namespace ferminet::cuda
