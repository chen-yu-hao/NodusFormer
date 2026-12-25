#include "ferminet/cuda/net.hpp"
#include "src/cuda/cuda_math_primitives.cuh"
#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr double kLayerNormEps = 1e-5;

__device__ __forceinline__ double warp_sum_pf(double val) {
  return primitives::warp_sum(val);
}

__device__ __forceinline__ double warp_max_pf(double val) {
  return primitives::warp_max(val);
}

// Only the coordinates of electron i contribute derivatives to its embedded feature row.
template <typename T>
__global__ void expand_embedded_jet_kernel(ConstDeviceJetView<T> local, DeviceJetView<T> full) {
  const auto idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= full.total_size())
    return;
  const auto b = idx / full.walker_stride();
  const auto plane = (idx / full.flat_dim()) % full.num_planes();
  const auto offset = idx % full.flat_dim();
  if (plane == 0) {
    full.data()[idx] = local.val_ptr(b)[offset];
  } else if (plane == full.num_planes() - 1) {
    full.data()[idx] = local.lap_ptr(b)[offset];
  } else {
    const auto coord = plane - 1;
    full.data()[idx] = coord / 3 == offset / full.channels() ? local.grad_ptr(b, coord % 3)[offset] : T(0);
  }
}

template <typename T>
__global__ void zero_mat_pf_kernel(DeviceMatrixView<T> mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < mat.rows() * mat.cols())
    mat(idx / mat.cols(), idx % mat.cols()) = T(0);
}

template <typename T>
__global__ void col_sum_mat_pf_kernel(ConstDeviceMatrixView<T> mat, T* dst, bool accum) {
  const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= mat.cols())
    return;
  double sum = 0.0;
  for (std::size_t r = 0; r < mat.rows(); ++r)
    sum += static_cast<double>(mat(r, c));
  dst[c] = accum ? static_cast<T>(static_cast<double>(dst[c]) + sum) : static_cast<T>(sum);
}

template <typename T>
__global__ void add_vec_pf_kernel(const T* a, const T* b, T* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = a[i] + b[i];
}

template <typename T>
__global__ void tanh_bias_pf_kernel(const T* lin_in, const T* bias, T* out, std::size_t rows, std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const double v = static_cast<double>(lin_in[idx]) + static_cast<double>(bias[idx % cols]);
  out[idx] = static_cast<T>(tanh(v));
}

template <typename T>
__global__ void add_bias_pf_kernel(const T* lin_in, const T* bias, T* out, std::size_t rows, std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  out[idx] = static_cast<T>(static_cast<double>(lin_in[idx]) + static_cast<double>(bias[idx % cols]));
}

/// Split `[B_c, T_tok, H, dh]` -> `[B_c * H, T_tok, dh]`.
template <typename T>
__global__ void split_heads_primal_kernel(const T* src,
                                          T* dst,
                                          std::size_t B_c,
                                          std::size_t T_tok,
                                          std::size_t H,
                                          std::size_t dh) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * H * T_tok * dh;
  if (idx >= total)
    return;
  const std::size_t c = idx % dh;
  std::size_t rem = idx / dh;
  const std::size_t t = rem % T_tok;
  rem /= T_tok;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;
  dst[idx] = src[((b * T_tok + t) * H + h) * dh + c];
}

/// Merge `[B_c * H, T_tok, dh]` -> `[B_c, T_tok, H, dh]`.
template <typename T>
__global__ void merge_heads_primal_kernel(const T* src,
                                          T* dst,
                                          std::size_t B_c,
                                          std::size_t T_tok,
                                          std::size_t H,
                                          std::size_t dh) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * T_tok * H * dh;
  if (idx >= total)
    return;
  const std::size_t c = idx % dh;
  std::size_t rem = idx / dh;
  const std::size_t h = rem % H;
  rem /= H;
  const std::size_t t = rem % T_tok;
  const std::size_t b = rem / T_tok;
  dst[idx] = src[((b * H + h) * T_tok + t) * dh + c];
}

template <typename T>
__global__ void softmax_primal_warp_kernel(const T* S, T* P_out, std::size_t rows, std::size_t K) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || K == 0)
    return;

  const T* s_row = S + row * K;
  T* p_row = P_out + row * K;
  double local_max = -1.0e300;
  for (std::size_t k = lane; k < K; k += 32) {
    const double v = static_cast<double>(s_row[k]);
    if (v > local_max)
      local_max = v;
  }
  const double max_s = warp_max_pf(local_max);

  double local_sum = 0.0;
  for (std::size_t k = lane; k < K; k += 32) {
    local_sum += exp(static_cast<double>(s_row[k]) - max_s);
  }
  const double inv_sum = 1.0 / warp_sum_pf(local_sum);
  for (std::size_t k = lane; k < K; k += 32) {
    p_row[k] = static_cast<T>(exp(static_cast<double>(s_row[k]) - max_s) * inv_sum);
  }
}

template <typename T>
__global__ void softmax_vjp_probs_warp_kernel(const T* P, const T* dP, T* dS_out, std::size_t rows, std::size_t K) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || K == 0)
    return;

  const T* p_row = P + row * K;
  const T* dp_row = dP + row * K;
  T* ds_row = dS_out + row * K;

  double local_dot = 0.0;
  for (std::size_t k = lane; k < K; k += 32) {
    local_dot = fma(static_cast<double>(p_row[k]), static_cast<double>(dp_row[k]), local_dot);
  }
  const double dot_val = warp_sum_pf(local_dot);
  for (std::size_t k = lane; k < K; k += 32) {
    ds_row[k] = static_cast<T>(static_cast<double>(p_row[k]) * (static_cast<double>(dp_row[k]) - dot_val));
  }
}

template <typename T>
__global__ void layernorm_primal_warp_kernel(const T* X_in,
                                             const T* scale,
                                             const T* offset,
                                             T* Y_out,
                                             std::size_t rows,
                                             std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  const T* x_r = X_in + row * C;
  T* y_r = Y_out + row * C;
  const double inv_c = 1.0 / static_cast<double>(C);

  double sum_x = 0.0;
  for (std::size_t c = lane; c < C; c += 32)
    sum_x += static_cast<double>(x_r[c]);
  const double mean = warp_sum_pf(sum_x) * inv_c;

  double sum_u2 = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double u = static_cast<double>(x_r[c]) - mean;
    sum_u2 = fma(u, u, sum_u2);
  }
  const double inv_std = rsqrt(warp_sum_pf(sum_u2) * inv_c + kLayerNormEps);

  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(x_r[c]) - mean) * inv_std;
    y_r[c] = static_cast<T>(static_cast<double>(scale[c]) * xh + static_cast<double>(offset[c]));
  }
}

template <typename T>
__global__ void rmsnorm_primal_warp_kernel(const T* X_in, const T* scale, T* Y_out, std::size_t rows, std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  const T* x_r = X_in + row * C;
  T* y_r = Y_out + row * C;
  primitives::rmsnorm_forward_row(x_r, scale, C, kLayerNormEps, y_r, lane);
}

template <typename T>
__global__ void rmsnorm_vjp_tokens_warp_kernel(const T* X_in,
                                               const T* scale,
                                               const T* dY,
                                               T* dX_out,
                                               T* dy_xh_out,
                                               std::size_t rows,
                                               std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  primitives::rmsnorm_vjp_row(X_in + row * C, scale, dY + row * C, C, kLayerNormEps, dX_out + row * C,
                              dy_xh_out + row * C, false, lane);
}

template <typename T>
__global__ void reduce_rms_scale_per_walker_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t C,
                                                   const T* dy_xh,
                                                   T* dscale_b,
                                                   DeviceMatrixView<T> spring_dO,
                                                   std::size_t off_scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C)
    return;
  const std::size_t b = idx / C;
  const std::size_t c = idx % C;

  double sum_sc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    sum_sc += static_cast<double>(dy_xh[(b * ne + i) * C + c]);
  }
  dscale_b[idx] = static_cast<T>(sum_sc);
  if (!spring_dO.empty()) {
    spring_dO(b, off_scale + c) = static_cast<T>(sum_sc);
  }
}

template <typename T>
__global__ void layernorm_vjp_tokens_warp_kernel(const T* X_in,
                                                 const T* scale,
                                                 const T* dY,
                                                 T* dX_out,
                                                 T* dy_xh_out,
                                                 std::size_t rows,
                                                 std::size_t C,
                                                 double eps,
                                                 bool accumulate) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  const T* x_r = X_in + row * C;
  const T* dy_r = dY + row * C;
  T* dx_r = dX_out + row * C;
  T* dyxh_r = dy_xh_out + row * C;
  const double inv_c = 1.0 / static_cast<double>(C);

  double sum_x = 0.0;
  for (std::size_t c = lane; c < C; c += 32)
    sum_x += static_cast<double>(x_r[c]);
  const double mean = warp_sum_pf(sum_x) * inv_c;

  double sum_u2 = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double u = static_cast<double>(x_r[c]) - mean;
    sum_u2 = fma(u, u, sum_u2);
  }
  const double s = rsqrt(warp_sum_pf(sum_u2) * inv_c + eps);

  double sum_dxh = 0.0;
  double sum_dxh_xh = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(x_r[c]) - mean) * s;
    const double dyc = static_cast<double>(dy_r[c]);
    dyxh_r[c] = static_cast<T>(dyc * xh);
    const double dxh = dyc * static_cast<double>(scale[c]);
    sum_dxh += dxh;
    sum_dxh_xh = fma(dxh, xh, sum_dxh_xh);
  }
  const double mean_dxh = warp_sum_pf(sum_dxh) * inv_c;
  const double mean_dxh_xh = warp_sum_pf(sum_dxh_xh) * inv_c;

  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(x_r[c]) - mean) * s;
    const double dxh = static_cast<double>(dy_r[c]) * static_cast<double>(scale[c]);
    dx_r[c] = (accumulate ? dx_r[c] : T(0)) + static_cast<T>(s * (dxh - mean_dxh - xh * mean_dxh_xh));
  }
}

template <typename T>
__global__ void reduce_ln_params_per_walker_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t C,
                                                   const T* dY,
                                                   const T* dy_xh,
                                                   T* doffset_b,
                                                   T* dscale_b,
                                                   DeviceMatrixView<T> spring_dO,
                                                   std::size_t off_offset,
                                                   std::size_t off_scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C)
    return;
  const std::size_t b = idx / C;
  const std::size_t c = idx % C;

  double sum_off = 0.0;
  double sum_sc = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const std::size_t r = (b * ne + i) * C + c;
    sum_off += static_cast<double>(dY[r]);
    sum_sc += static_cast<double>(dy_xh[r]);
  }
  doffset_b[idx] = static_cast<T>(sum_off);
  dscale_b[idx] = static_cast<T>(sum_sc);
  if (!spring_dO.empty()) {
    spring_dO(b, off_offset + c) = static_cast<T>(sum_off);
    spring_dO(b, off_scale + c) = static_cast<T>(sum_sc);
  }
}

template <typename T>
void eval_self_attention_primal_batch(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t num_heads,
                                      std::size_t head_dim,
                                      ConstDeviceMatrixView<T> X,
                                      ConstDeviceMatrixView<T> W_q,
                                      ConstDeviceMatrixView<T> W_k,
                                      ConstDeviceMatrixView<T> W_v,
                                      ConstDeviceMatrixView<T> W_out,
                                      DeviceMatrixView<T> out) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t d_attn = num_heads * head_dim;
  const std::size_t B_eff = B_c * num_heads;
  const std::size_t tot = B_c * ne * d_attn;

  DeviceMatrixView<T> Q = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> K = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> V = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  blas::gemm<T>(ctx, X, W_q, Q);
  blas::gemm<T>(ctx, X, W_k, K);
  blas::gemm<T>(ctx, X, W_v, V);

  T* Qh = ctx.arena().alloc<T>(tot);
  T* Kh = ctx.arena().alloc<T>(tot);
  T* Vh = ctx.arena().alloc<T>(tot);
  const unsigned int blk_tot = static_cast<unsigned int>((tot + 255) / 256);
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(Q.data(), Qh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(K.data(), Kh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(V.data(), Vh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  T* Sh = ctx.arena().alloc<T>(B_eff * ne * ne);
  T* Ph = ctx.arena().alloc<T>(B_eff * ne * ne);
  T* Ah = ctx.arena().alloc<T>(tot);
  const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(head_dim)));

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, head_dim, scale, Qh,
                                head_dim, static_cast<long long>(ne * head_dim), Kh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), Sh, ne, static_cast<long long>(ne * ne),
                                B_eff);

  const std::size_t s_rows = B_eff * ne;
  softmax_primal_warp_kernel<T>
      <<<static_cast<unsigned int>((s_rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(Sh, Ph, s_rows, ne);
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, head_dim, ne, T(1), Ph,
                                ne, static_cast<long long>(ne * ne), Vh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), Ah, head_dim,
                                static_cast<long long>(ne * head_dim), B_eff);

  DeviceMatrixView<T> attn_cat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  merge_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(Ah, attn_cat.data(), B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  blas::gemm<T>(ctx, attn_cat, W_out, out);
}

/// Self-attention reverse-mode VJP routing all 4 linear projections (`attn_output, q_w, k_w, v_w`)
/// through `detail::linear_vjp_chunked` for 100% KFAC `(A, G)` + `spring_dO` support!
template <typename T>
void eval_self_attention_vjp_kfac_spring(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t B_total,
                                         std::size_t ne,
                                         std::size_t num_heads,
                                         std::size_t head_dim,
                                         ConstDeviceMatrixView<T> X,
                                         const net::PsiformerWavefunction::AttentionRef& ar,
                                         const T* P_params,
                                         ConstDeviceMatrixView<T> dOut,
                                         DeviceMatrixView<T> dX_accum,
                                         T* d_grad_params_acc,
                                         DeviceMatrixView<T> spring_dO,
                                         DeviceKfacStats<T>* kfac_stats,
                                         const T* d_walker_weights = nullptr) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t d_attn = num_heads * head_dim;
  const std::size_t B_eff = B_c * num_heads;
  const std::size_t tot = B_c * ne * d_attn;
  const unsigned int blk_tot = static_cast<unsigned int>((tot + 255) / 256);

  ConstDeviceMatrixView<T> W_q(P_params + ar.q_w.off_w, d_attn, d_attn);
  ConstDeviceMatrixView<T> W_k(P_params + ar.k_w.off_w, d_attn, d_attn);
  ConstDeviceMatrixView<T> W_v(P_params + ar.v_w.off_w, d_attn, d_attn);
  ConstDeviceMatrixView<T> W_out(P_params + ar.attn_output.off_w, d_attn, d_attn);

  DeviceMatrixView<T> Q = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> K = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> V = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  blas::gemm<T>(ctx, X, W_q, Q);
  blas::gemm<T>(ctx, X, W_k, K);
  blas::gemm<T>(ctx, X, W_v, V);

  T* Qh = ctx.arena().alloc<T>(tot);
  T* Kh = ctx.arena().alloc<T>(tot);
  T* Vh = ctx.arena().alloc<T>(tot);
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(Q.data(), Qh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(K.data(), Kh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(V.data(), Vh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(head_dim)));
  T* Sh = ctx.arena().alloc<T>(B_eff * ne * ne);
  T* Ph = ctx.arena().alloc<T>(B_eff * ne * ne);
  T* Ah = ctx.arena().alloc<T>(tot);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, head_dim, scale, Qh,
                                head_dim, static_cast<long long>(ne * head_dim), Kh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), Sh, ne, static_cast<long long>(ne * ne),
                                B_eff);

  const std::size_t s_rows = B_eff * ne;
  const unsigned int s_blocks = static_cast<unsigned int>((s_rows * 32 + 127) / 128);
  softmax_primal_warp_kernel<T><<<s_blocks, 128, 0, ctx.stream()>>>(Sh, Ph, s_rows, ne);
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, head_dim, ne, T(1), Ph,
                                ne, static_cast<long long>(ne * ne), Vh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), Ah, head_dim,
                                static_cast<long long>(ne * head_dim), B_eff);

  DeviceMatrixView<T> attn_cat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  merge_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(Ah, attn_cat.data(), B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 1. VJP through `W_out`:
  DeviceMatrixView<T> dAttn = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> dW_out = (d_grad_params_acc != nullptr)
                                   ? DeviceMatrixView<T>(d_grad_params_acc + ar.attn_output.off_w, d_attn, d_attn)
                                   : DeviceMatrixView<T>{};
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, attn_cat, W_out, dOut, dAttn, dW_out, nullptr, true, false,
                                kfac_stats, ar.attn_output.blk_idx, false, spring_dO, ar.attn_output.off_w, 0,
                                d_walker_weights);

  T* dAh = ctx.arena().alloc<T>(tot);
  split_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(dAttn.data(), dAh, B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 2. VJP through `Ah = Ph * Vh` & `Ph = softmax(Sh)` & `Sh = scale * Qh * Kh^T`:
  T* dPh = ctx.arena().alloc<T>(B_eff * ne * ne);
  T* dSh = ctx.arena().alloc<T>(B_eff * ne * ne);
  T* dQh = ctx.arena().alloc<T>(tot);
  T* dKh = ctx.arena().alloc<T>(tot);
  T* dVh = ctx.arena().alloc<T>(tot);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, head_dim, T(1), dAh,
                                head_dim, static_cast<long long>(ne * head_dim), Vh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), dPh, ne, static_cast<long long>(ne * ne),
                                B_eff);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, head_dim, ne, T(1), Ph, ne,
                                static_cast<long long>(ne * ne), dAh, head_dim, static_cast<long long>(ne * head_dim),
                                T(0), dVh, head_dim, static_cast<long long>(ne * head_dim), B_eff);

  softmax_vjp_probs_warp_kernel<T><<<s_blocks, 128, 0, ctx.stream()>>>(Ph, dPh, dSh, s_rows, ne);
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, head_dim, ne, scale, dSh,
                                ne, static_cast<long long>(ne * ne), Kh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), dQh, head_dim,
                                static_cast<long long>(ne * head_dim), B_eff);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, head_dim, ne, scale, dSh,
                                ne, static_cast<long long>(ne * ne), Qh, head_dim,
                                static_cast<long long>(ne * head_dim), T(0), dKh, head_dim,
                                static_cast<long long>(ne * head_dim), B_eff);

  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn);
  merge_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(dQh, dQ.data(), B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  merge_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(dKh, dK.data(), B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();
  merge_heads_primal_kernel<T><<<blk_tot, 256, 0, ctx.stream()>>>(dVh, dV.data(), B_c, ne, num_heads, head_dim);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 3. VJP through `W_q`, `W_k`, `W_v` (accumulating `+=` into `dX_accum`):
  DeviceMatrixView<T> dW_q = (d_grad_params_acc != nullptr)
                                 ? DeviceMatrixView<T>(d_grad_params_acc + ar.q_w.off_w, d_attn, d_attn)
                                 : DeviceMatrixView<T>{};
  DeviceMatrixView<T> dW_k = (d_grad_params_acc != nullptr)
                                 ? DeviceMatrixView<T>(d_grad_params_acc + ar.k_w.off_w, d_attn, d_attn)
                                 : DeviceMatrixView<T>{};
  DeviceMatrixView<T> dW_v = (d_grad_params_acc != nullptr)
                                 ? DeviceMatrixView<T>(d_grad_params_acc + ar.v_w.off_w, d_attn, d_attn)
                                 : DeviceMatrixView<T>{};

  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, X, W_q, dQ, dX_accum, dW_q, nullptr, true, true, kfac_stats,
                                ar.q_w.blk_idx, false, spring_dO, ar.q_w.off_w, 0, d_walker_weights);
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, X, W_k, dK, dX_accum, dW_k, nullptr, true, true, kfac_stats,
                                ar.k_w.blk_idx, false, spring_dO, ar.k_w.off_w, 0, d_walker_weights);
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, X, W_v, dV, dX_accum, dW_v, nullptr, true, true, kfac_stats,
                                ar.v_w.blk_idx, false, spring_dO, ar.v_w.off_w, 0, d_walker_weights);
}

template <typename T>
void eval_norm_vjp_spring(CudaContext& ctx,
                          int norm_kind,
                          std::size_t B_c,
                          std::size_t B_total,
                          std::size_t ne,
                          std::size_t C,
                          const net::PsiformerWavefunction::LayerNormRef& lnr,
                          const T* P_params,
                          ConstDeviceMatrixView<T> ln_in,
                          ConstDeviceMatrixView<T> dY,
                          DeviceMatrixView<T> dX_out,
                          T* d_grad_params_acc,
                          DeviceMatrixView<T> spring_dO,
                          DeviceKfacStats<T>* kfac_stats = nullptr,
                          const T* d_walker_weights = nullptr) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t rows = B_c * ne;
  T* dy_xh = ctx.arena().alloc<T>(rows * C);
  if (norm_kind == 1) {
    layernorm_vjp_tokens_warp_kernel<T><<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        ln_in.data(), P_params + lnr.off_scale, dY.data(), dX_out.data(), dy_xh, rows, C, kLayerNormEps, false);
    FERMINET_CUDA_LAUNCH_CHECK();

    DeviceMatrixView<T> doff_b = make_device_arena_matrix<T>(ctx.arena(), B_c, C);
    DeviceMatrixView<T> dsc_b = make_device_arena_matrix<T>(ctx.arena(), B_c, C);
    reduce_ln_params_per_walker_kernel<T><<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, C, dY.data(), dy_xh, doff_b.data(), dsc_b.data(), spring_dO, lnr.off_offset, lnr.off_scale);
    FERMINET_CUDA_LAUNCH_CHECK();

    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, doff_b.data(), lnr.off_offset, C, d_walker_weights,
                                             d_grad_params_acc, {}, kfac_stats,
                                             spring_dO.empty() ? lnr.blk_offset : static_cast<std::size_t>(-1));
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dsc_b.data(), lnr.off_scale, C, d_walker_weights,
                                             d_grad_params_acc, {}, kfac_stats,
                                             spring_dO.empty() ? lnr.blk_scale : static_cast<std::size_t>(-1));
  } else {
    rmsnorm_vjp_tokens_warp_kernel<T><<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        ln_in.data(), P_params + lnr.off_scale, dY.data(), dX_out.data(), dy_xh, rows, C);
    FERMINET_CUDA_LAUNCH_CHECK();
    DeviceMatrixView<T> dsc_b = make_device_arena_matrix<T>(ctx.arena(), B_c, C);
    reduce_rms_scale_per_walker_kernel<T><<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, C, dy_xh, dsc_b.data(), spring_dO, lnr.off_scale);
    FERMINET_CUDA_LAUNCH_CHECK();
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dsc_b.data(), lnr.off_scale, C, d_walker_weights,
                                             d_grad_params_acc, {}, kfac_stats,
                                             spring_dO.empty() ? lnr.blk_scale : static_cast<std::size_t>(-1));
  }
}

}  // namespace

namespace detail {
template <typename T>
void layernorm_vjp_walkers(CudaContext& ctx,
                           std::size_t B_c,
                           std::size_t ne,
                           ConstDeviceMatrixView<T> ln_in,
                           ConstDeviceMatrixView<T> dY,
                           DeviceMatrixView<T> dX_out,
                           const T* P_params,
                           std::size_t offset,
                           std::size_t scale,
                           double eps,
                           T* d_grad_params_acc,
                           DeviceMatrixView<T> spring_dO,
                           bool accumulate) {
  const std::size_t C = ln_in.cols();
  DeviceArenaScope scope(ctx.arena());
  const std::size_t rows = B_c * ne;
  T* dy_xh = ctx.arena().alloc<T>(rows * C);
  layernorm_vjp_tokens_warp_kernel<T><<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      ln_in.data(), P_params + scale, dY.data(), dX_out.data(), dy_xh, rows, C, eps, accumulate);
  FERMINET_CUDA_LAUNCH_CHECK();

  DeviceMatrixView<T> doff_b = make_device_arena_matrix<T>(ctx.arena(), B_c, C);
  DeviceMatrixView<T> dsc_b = make_device_arena_matrix<T>(ctx.arena(), B_c, C);
  reduce_ln_params_per_walker_kernel<T><<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, C, dY.data(), dy_xh, doff_b.data(), dsc_b.data(), spring_dO, offset, scale);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (d_grad_params_acc) {
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_c, doff_b.data(), offset, C, nullptr, d_grad_params_acc, {},
                                             nullptr, 0);
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_c, dsc_b.data(), scale, C, nullptr, d_grad_params_acc, {},
                                             nullptr, 0);
  }
}

template void layernorm_vjp_walkers<float>(CudaContext&,
                                           std::size_t,
                                           std::size_t,
                                           ConstDeviceMatrixView<float>,
                                           ConstDeviceMatrixView<float>,
                                           DeviceMatrixView<float>,
                                           const float*,
                                           std::size_t,
                                           std::size_t,
                                           double,
                                           float*,
                                           DeviceMatrixView<float>,
                                           bool);
template void layernorm_vjp_walkers<double>(CudaContext&,
                                            std::size_t,
                                            std::size_t,
                                            ConstDeviceMatrixView<double>,
                                            ConstDeviceMatrixView<double>,
                                            DeviceMatrixView<double>,
                                            const double*,
                                            std::size_t,
                                            std::size_t,
                                            double,
                                            double*,
                                            DeviceMatrixView<double>,
                                            bool);
}  // namespace detail

// =============================================================================
// GpuPsiformer<T> Construction & Parameter Synchronization
// =============================================================================

template <typename T>
GpuPsiformer<T>::GpuPsiformer(CudaContext& ctx, SystemSpec sys, net::PsiformerConfig cfg, std::uint64_t init_seed)
    : GpuPsiformer(ctx, net::PsiformerWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
GpuPsiformer<T>::GpuPsiformer(CudaContext& ctx, const net::PsiformerWavefunction& cpu_wf)
    : sys_(cpu_wf.system()), cfg_(cpu_wf.config()), spins_(cpu_wf.spins()) {
  if (cfg_.complex_output) {
    throw std::invalid_argument("GpuPsiformer: complex_output is not supported on GPU");
  }

  norm_kind_ = cpu_wf.norm_kind();
  pre_norm_ = cpu_wf.pre_norm();
  post_norm_ = cpu_wf.post_norm();
  use_final_norm_ = cpu_wf.use_final_norm();

  d_attn_ = cfg_.num_heads * cfg_.heads_dim;
  feat_spec_ = net::FeatureLayerSpec::from_system(sys_, cfg_.feature_layer);
  orb_spec_ = net::make_orbital_det_spec(sys_, d_attn_, cfg_.determinants, cfg_.states,
                                         /*full_det=*/true, cfg_.bias_orbitals, false);

  std::vector<std::size_t> spin_orb_dims;
  for (const auto& hm : orb_spec_.heads)
    spin_orb_dims.push_back(hm.m_orb);

  std::vector<double> dummy_theta;
  std::size_t cur_offset = 0;
  const std::size_t ne = sys_.num_electrons();

  env_spec_ = net::EnvelopeSpec::build(sys_, cfg_.envelope, d_attn_, orb_spec_.active_spin_counts, spin_orb_dims,
                                       cur_offset, blocks_, dummy_theta);
  jas_spec_ = net::JastrowSpec::build(sys_, cfg_.jastrow, cur_offset, blocks_, dummy_theta);

  auto alloc_meta = [&](const std::string& name, std::size_t in_d, std::size_t out_d, bool bias,
                        net::PsiformerWavefunction::LinearRef& ref) {
    ref.in_dim = in_d;
    ref.out_dim = out_d;
    ref.has_bias = bias;
    if (bias) {
      ref.off_b = cur_offset;
      cur_offset += out_d;
    }
    ref.off_w = cur_offset;
    cur_offset += in_d * out_d;
    ref.blk_idx = blocks_.size();
    ParamBlockMeta b;
    b.name = name;
    b.offset = ref.off_w;
    b.size = in_d * out_d + (bias ? out_d : 0);
    b.in_dim = in_d;
    b.out_dim = out_d;
    b.repeat_count = ne;
    b.has_bias = bias;
    b.bias_offset = ref.off_b;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  attn_refs_.resize(cfg_.num_layers);
  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    const std::string pfx = "layers/attention/" + std::to_string(l) + "/";
    alloc_meta(pfx + "attn_output", d_attn_, d_attn_, false, attn_refs_[l].attn_output);
    alloc_meta(pfx + "k_w", d_attn_, d_attn_, false, attn_refs_[l].k_w);
    alloc_meta(pfx + "q_w", d_attn_, d_attn_, false, attn_refs_[l].q_w);
    alloc_meta(pfx + "v_w", d_attn_, d_attn_, false, attn_refs_[l].v_w);
  }

  alloc_meta("layers/embed", feat_spec_.d1_in + 1, d_attn_, false, embed_ref_);

  if (norm_kind_ != 0) {
    auto alloc_ln = [&](const std::string& pfx, net::PsiformerWavefunction::LayerNormRef& lnr) {
      lnr.has_offset = (norm_kind_ == 1);
      if (lnr.has_offset) {
        lnr.off_offset = cur_offset;
        lnr.blk_offset = blocks_.size();
        ParamBlockMeta b;
        b.name = pfx + "offset";
        b.offset = cur_offset;
        b.size = d_attn_;
        b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
        b.shape = {d_attn_};
        blocks_.push_back(std::move(b));
        cur_offset += d_attn_;
      }
      lnr.off_scale = cur_offset;
      lnr.blk_scale = blocks_.size();
      {
        ParamBlockMeta b;
        b.name = pfx + "scale";
        b.offset = cur_offset;
        b.size = d_attn_;
        b.kfac_type = ParamBlockType::ScaleShiftDiagonal;
        b.shape = {d_attn_};
        blocks_.push_back(std::move(b));
        cur_offset += d_attn_;
      }
    };
    if (use_final_norm_) {
      alloc_ln("layers/final_ln/", final_ln_ref_);
    }
    ln_refs_.resize(cfg_.num_layers);
    for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
      alloc_ln("layers/ln/" + std::to_string(l) + "/0/", ln_refs_[l].first);
      alloc_ln("layers/ln/" + std::to_string(l) + "/1/", ln_refs_[l].second);
    }
  }

  mlp_refs_.resize(cfg_.num_layers);
  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    const std::size_t n_mlp = cfg_.mlp_hidden_dims.size() + 1;
    mlp_refs_[l].resize(n_mlp);
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const std::size_t din = (p == 0) ? d_attn_ : cfg_.mlp_hidden_dims[p - 1];
      const std::size_t dout = (p < cfg_.mlp_hidden_dims.size()) ? cfg_.mlp_hidden_dims[p] : d_attn_;
      alloc_meta("layers/mlp/" + std::to_string(l) + "/" + std::to_string(p), din, dout, true, mlp_refs_[l][p]);
    }
  }

  dummy_theta.resize(cur_offset, 0.0);
  core::PCG64 dummy_rng(0ULL);
  orb_spec_.append_orbital_params(cur_offset, blocks_, dummy_theta, dummy_rng);

  num_params_ = cur_offset;
  if (num_params_ != cpu_wf.num_params() || blocks_.size() != cpu_wf.param_blocks().size()) {
    throw std::logic_error("GpuPsiformer: parameter block layout mismatch against CPU PsiformerWavefunction");
  }
  blocks_ = cpu_wf.param_blocks();

  d_params_.resize(num_params_);
  upload_params(ctx, cpu_wf.params_data());

  if (sys_.num_atoms() > 0) {
    const auto atoms_t = sys_.atom_coords_tensor();
    d_atoms_.resize(atoms_t.size());
    detail::upload_fp64_array<T>(ctx, atoms_t.data(), d_atoms_.data(), atoms_t.size());
  }
  d_spins_.resize(spins_.size());
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());

  if (!env_spec_.kpoints.empty()) {
    d_kpoints_.resize(env_spec_.kpoints.size());
    detail::upload_fp64_array<T>(ctx, env_spec_.kpoints.data(), d_kpoints_.data(), env_spec_.kpoints.size());
  }
  if (!feat_spec_.z_scale.empty()) {
    d_z_scales_.upload(feat_spec_.z_scale.data(), feat_spec_.z_scale.size(), ctx.stream());
    ctx.synchronize();
  }
}

template <typename T>
void GpuPsiformer<T>::set_spins(CudaContext& ctx, std::vector<double> spins) {
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("GpuPsiformer::set_spins: length mismatch");
  }
  spins_ = std::move(spins);
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
}

template <typename T>
void GpuPsiformer<T>::upload_params(CudaContext& ctx, const double* h_params) {
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
}

template <typename T>
void GpuPsiformer<T>::download_params(CudaContext& ctx, double* h_params) const {
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, num_params_);
}

// =============================================================================
// 1. Batched Primal Log-Wavefunction (`eval_log_psi_batch`)
// =============================================================================

template <typename T>
void GpuPsiformer<T>::eval_log_psi_chunk(CudaContext& ctx, std::size_t B_c, const T* d_R_c, T* d_sign_c, T* d_log_abs_c)
    const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const T* P = d_params_.data();

  const bool need_ee =
      ((jas_spec_.kind == net::JastrowKind::kSimpleEE || jas_spec_.kind == net::JastrowKind::kSpatialEE) && ne >= 2);
  T* d_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms * 3) : nullptr;
  T* d_r_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms) : nullptr;
  T* d_ee = need_ee ? ctx.arena().alloc<T>(B_c * npairs * 3) : nullptr;
  T* d_r_ee = need_ee ? ctx.arena().alloc<T>(B_c * npairs) : nullptr;
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na_atoms, d_R_c, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  T* d_ae_feat = (feat_spec_.d1_in > 0) ? ctx.arena().alloc<T>(B_c * ne * feat_spec_.d1_in) : nullptr;
  detail::cuda_eval_input_features_primal_batch<T>(ctx, B_c,
                                                   detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()),
                                                   d_ae, d_r_ae, nullptr, nullptr, d_ae_feat, nullptr);

  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_feat);
  detail::cuda_append_spins_primal_batch<T>(ctx, B_c, ne, feat_spec_.d1_in, d_ae_feat, d_spins_.data(), feat.data());

  DeviceMatrixView<T> x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + embed_ref_.off_w, d_feat, d_attn_), x);

  DeviceMatrixView<T> attn_out = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  DeviceMatrixView<T> h_sub =
      pre_norm_ ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_) : DeviceMatrixView<T>{};
  const unsigned int ln_blocks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);

  auto launch_norm = [&](const net::PsiformerWavefunction::LayerNormRef& lnr, const T* src, T* dst) {
    if (norm_kind_ == 1) {
      layernorm_primal_warp_kernel<T>
          <<<ln_blocks, 128, 0, ctx.stream()>>>(src, P + lnr.off_scale, P + lnr.off_offset, dst, B_c * ne, d_attn_);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (norm_kind_ == 2) {
      rmsnorm_primal_warp_kernel<T>
          <<<ln_blocks, 128, 0, ctx.stream()>>>(src, P + lnr.off_scale, dst, B_c * ne, d_attn_);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    DeviceMatrixView<T> attn_in = x;
    if (pre_norm_) {
      launch_norm(ln_refs_[l].first, x.data(), h_sub.data());
      attn_in = h_sub;
    }
    const auto& ar = attn_refs_[l];
    eval_self_attention_primal_batch<T>(ctx, B_c, ne, cfg_.num_heads, cfg_.heads_dim, attn_in,
                                        ConstDeviceMatrixView<T>(P + ar.q_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.k_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.v_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.attn_output.off_w, d_attn_, d_attn_), attn_out);

    blas::axpy<T>(ctx, x.size(), T(1), attn_out.data(), x.data());
    if (post_norm_) {
      launch_norm(ln_refs_[l].first, x.data(), x.data());
    }

    DeviceMatrixView<T> z = x;
    if (pre_norm_) {
      launch_norm(ln_refs_[l].second, x.data(), h_sub.data());
      z = h_sub;
    }
    const std::size_t n_mlp = mlp_refs_[l].size();
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const auto& mr = mlp_refs_[l][p];
      DeviceMatrixView<T> z_nxt = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), z_nxt);
      const unsigned int mb = static_cast<unsigned int>((z_nxt.size() + 255) / 256);
      if (cfg_.mlp_linear_out && (p + 1 == n_mlp)) {
        add_bias_pf_kernel<T>
            <<<mb, 256, 0, ctx.stream()>>>(z_nxt.data(), P + mr.off_b, z_nxt.data(), B_c * ne, mr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        tanh_bias_pf_kernel<T>
            <<<mb, 256, 0, ctx.stream()>>>(z_nxt.data(), P + mr.off_b, z_nxt.data(), B_c * ne, mr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      z = z_nxt;
    }

    blas::axpy<T>(ctx, x.size(), T(1), z.data(), x.data());
    if (post_norm_) {
      launch_norm(ln_refs_[l].second, x.data(), x.data());
    }
  }
  if (use_final_norm_) {
    launch_norm(final_ln_ref_, x.data(), x.data());
  }

  const std::size_t s_idx = this->active_state();
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  detail::cuda_eval_orbitals_and_slater_primal_batch<T>(ctx, B_c, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(),
                                                        s_scale, x, d_ae, d_r_ae, d_ee, d_r_ee, d_sign_c, d_log_abs_c,
                                                        s_idx);
}

template <typename T>
void GpuPsiformer<T>::eval_log_psi_batch(CudaContext& ctx, std::size_t B, const T* d_R, T* d_sign, T* d_log_abs) const {
  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t chunk = this->log_psi_chunk_size_;
  this->walker_chunks(ctx, B, chunk, this->Forward, 0, [&](std::size_t b0, std::size_t B_c) {
    eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, (d_sign != nullptr) ? (d_sign + b0) : nullptr,
                       (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr);
  });
}

// =============================================================================
// 2. Batched Forward-Laplacian Jet (`eval_jet_batch`)
// =============================================================================

template <typename T>
void GpuPsiformer<T>::eval_jet_chunk(CudaContext& ctx,
                                     std::size_t B_c,
                                     const T* d_R_c,
                                     T* d_sign_c,
                                     T* d_log_abs_c,
                                     T* d_grad_c,
                                     T* d_lap_c,
                                     const T* d_metric_c) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const T* P = d_params_.data();

  DeviceJetView<T> x_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_attn_);
  DeviceJetView<T> ae_loc_5p =
      (na_atoms > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na_atoms, 3) : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na_atoms > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na_atoms, 1) : DeviceJetView<T>{};
  {
    DeviceArenaScope embed_scope(ctx.arena());
    auto ae_features =
        feat_spec_.d1_in > 0 ? make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, feat_spec_.d1_in) : DeviceJetView<T>{};
    auto features = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_feat);
    auto embedded = make_device_arena_jet<T>(ctx.arena(), B_c, 3, ne, d_attn_);
    detail::cuda_build_one_electron_feature_jet_batch<T>(
        ctx, B_c, detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()), d_R_c, d_atoms_.data(),
        d_metric_c, ae_features, ae_loc_5p, rae_loc_5p);
    detail::cuda_append_spins_jet_batch<T>(ctx, ae_features, d_spins_.data(), features);
    cuda_linear_jet<T>(ctx, features, ConstDeviceMatrixView<T>(P + embed_ref_.off_w, d_feat, d_attn_), nullptr,
                       embedded);
    expand_embedded_jet_kernel<T>
        <<<static_cast<unsigned int>((x_jet.total_size() + 255) / 256), 256, 0, ctx.stream()>>>(embedded, x_jet);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceJetView<T> ln_tmp =
      (norm_kind_ != 0) ? make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, d_attn_) : DeviceJetView<T>{};

  auto launch_norm_jet = [&](const net::PsiformerWavefunction::LayerNormRef& lnr, ConstDeviceJetView<T> in_j,
                             DeviceJetView<T> out_j) {
    if (norm_kind_ == 1) {
      cuda_layernorm_jet<T>(ctx, in_j, P + lnr.off_scale, P + lnr.off_offset, kLayerNormEps, out_j);
    } else if (norm_kind_ == 2) {
      cuda_rmsnorm_jet<T>(ctx, in_j, P + lnr.off_scale, kLayerNormEps, out_j);
    }
  };

  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    DeviceJetView<T> attn_in = x_jet;
    if (pre_norm_) {
      launch_norm_jet(ln_refs_[l].first, x_jet, ln_tmp);
      attn_in = ln_tmp;
    }
    const auto& ar = attn_refs_[l];
    cuda_self_attention_add_jet<T>(ctx, attn_in, ConstDeviceMatrixView<T>(P + ar.q_w.off_w, d_attn_, d_attn_),
                                   ConstDeviceMatrixView<T>(P + ar.k_w.off_w, d_attn_, d_attn_),
                                   ConstDeviceMatrixView<T>(P + ar.v_w.off_w, d_attn_, d_attn_),
                                   ConstDeviceMatrixView<T>(P + ar.attn_output.off_w, d_attn_, d_attn_), cfg_.num_heads,
                                   cfg_.heads_dim, x_jet);
    if (post_norm_) {
      launch_norm_jet(ln_refs_[l].first, x_jet, ln_tmp);
      std::swap(x_jet, ln_tmp);
    }

    DeviceArenaScope mlp_scope(ctx.arena());
    DeviceJetView<T> z_jet = x_jet;
    if (pre_norm_) {
      launch_norm_jet(ln_refs_[l].second, x_jet, ln_tmp);
      z_jet = ln_tmp;
    }
    const std::size_t n_mlp = mlp_refs_[l].size();
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const auto& mr = mlp_refs_[l][p];
      DeviceJetView<T> z_nxt = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, mr.out_dim);
      cuda_linear_jet<T>(ctx, z_jet, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), P + mr.off_b,
                         z_nxt);
      if (!(cfg_.mlp_linear_out && (p + 1 == n_mlp))) {
        cuda_tanh_jet<T>(ctx, z_nxt, z_nxt);
      }
      z_jet = z_nxt;
    }

    cuda_axpy_jet<T>(ctx, T(1), z_jet, x_jet);
    if (post_norm_) {
      launch_norm_jet(ln_refs_[l].second, x_jet, ln_tmp);
      std::swap(x_jet, ln_tmp);
    }
  }
  if (use_final_norm_) {
    launch_norm_jet(final_ln_ref_, x_jet, ln_tmp);
    cuda_copy_jet<T>(ctx, ln_tmp, x_jet);
  }

  const std::size_t s_idx = this->active_state();
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  detail::cuda_eval_orbitals_and_slater_jet_batch<T>(ctx, B_c, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(),
                                                     s_scale, x_jet, ae_loc_5p, rae_loc_5p, d_R_c, d_metric_c, d_sign_c,
                                                     d_log_abs_c, d_grad_c, d_lap_c, s_idx);
}

template <typename T>
void GpuPsiformer<T>::eval_jet_batch(CudaContext& ctx,
                                     std::size_t B,
                                     const T* d_R,
                                     T* d_sign,
                                     T* d_log_abs,
                                     T* d_grad_r,
                                     T* d_lap_r,
                                     const T* d_metric_chol_LT) const {
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t chunk = this->jet_chunk_size_;
  this->walker_chunks(ctx, B, chunk, this->Jet, d_metric_chol_LT != nullptr, [&](std::size_t b0, std::size_t B_c) {
    eval_jet_chunk(ctx, B_c, d_R + b0 * D, (d_sign != nullptr) ? (d_sign + b0) : nullptr,
                   (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr,
                   (d_grad_r != nullptr) ? (d_grad_r + b0 * D) : nullptr,
                   (d_lap_r != nullptr) ? (d_lap_r + b0) : nullptr,
                   (d_metric_chol_LT != nullptr) ? (d_metric_chol_LT + b0 * ne * 9) : nullptr);
  });
}

// =============================================================================
// 3. Batched Reverse-Mode Parameter VJP & Orbital-MSE Pretraining
// =============================================================================

template <typename T>
void GpuPsiformer<T>::eval_param_grad_chunk(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t B_total,
                                            const T* d_R_c,
                                            const T* d_weights_c,
                                            T* d_grad_params_acc,
                                            bool first_chunk,
                                            DeviceMatrixView<T> d_spring_O_c,
                                            DeviceKfacStats<T>* kfac_stats,
                                            T* d_sign_c,
                                            T* d_log_abs_c) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const T* P = d_params_.data();

  const bool use_spring_O = !d_spring_O_c.empty();
  DeviceMatrixView<T> O_c = d_spring_O_c;
  if (!O_c.empty()) {
    if (O_c.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(O_c.data(), 0, O_c.size() * sizeof(T), ctx.stream()));
    } else {
      zero_mat_pf_kernel<T><<<static_cast<unsigned int>((O_c.size() + 255) / 256), 256, 0, ctx.stream()>>>(O_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  T* inner_dp = use_spring_O ? nullptr : d_grad_params_acc;
  const T* slater_upstream = (use_spring_O || kfac_stats != nullptr) ? nullptr : d_weights_c;
  const T* param_walker_w = (!use_spring_O && kfac_stats != nullptr) ? d_weights_c : nullptr;

  const bool need_ee =
      ((jas_spec_.kind == net::JastrowKind::kSimpleEE || jas_spec_.kind == net::JastrowKind::kSpatialEE) && ne >= 2);
  T* d_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms * 3) : nullptr;
  T* d_r_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms) : nullptr;
  T* d_ee = need_ee ? ctx.arena().alloc<T>(B_c * npairs * 3) : nullptr;
  T* d_r_ee = need_ee ? ctx.arena().alloc<T>(B_c * npairs) : nullptr;
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na_atoms, d_R_c, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  T* d_ae_feat = (feat_spec_.d1_in > 0) ? ctx.arena().alloc<T>(B_c * ne * feat_spec_.d1_in) : nullptr;
  detail::cuda_eval_input_features_primal_batch<T>(ctx, B_c,
                                                   detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()),
                                                   d_ae, d_r_ae, nullptr, nullptr, d_ae_feat, nullptr);

  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_feat);
  detail::cuda_append_spins_primal_batch<T>(ctx, B_c, ne, feat_spec_.d1_in, d_ae_feat, d_spins_.data(), feat.data());

  DeviceMatrixView<T> x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + embed_ref_.off_w, d_feat, d_attn_), x);

  struct BlockCache {
    DeviceMatrixView<T> x_before_attn;
    DeviceMatrixView<T> attn_in;
    DeviceMatrixView<T> post_attn_res;
    DeviceMatrixView<T> x_before_mlp;
    DeviceMatrixView<T> mlp_in;
    std::vector<DeviceMatrixView<T>> mlp_acts;
    DeviceMatrixView<T> post_mlp_res;
  };
  std::vector<BlockCache> caches(cfg_.num_layers);

  DeviceMatrixView<T> attn_out = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  const unsigned int ln_blocks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int vec_blocks = static_cast<unsigned int>((B_c * ne * d_attn_ + 255) / 256);

  auto launch_norm_p = [&](const net::PsiformerWavefunction::LayerNormRef& lnr, const T* src, T* dst) {
    if (norm_kind_ == 1) {
      layernorm_primal_warp_kernel<T>
          <<<ln_blocks, 128, 0, ctx.stream()>>>(src, P + lnr.off_scale, P + lnr.off_offset, dst, B_c * ne, d_attn_);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (norm_kind_ == 2) {
      rmsnorm_primal_warp_kernel<T>
          <<<ln_blocks, 128, 0, ctx.stream()>>>(src, P + lnr.off_scale, dst, B_c * ne, d_attn_);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    auto& bc = caches[l];
    bc.x_before_attn = x;
    if (pre_norm_) {
      bc.attn_in = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_p(ln_refs_[l].first, x.data(), bc.attn_in.data());
    } else {
      bc.attn_in = x;
    }

    const auto& ar = attn_refs_[l];
    eval_self_attention_primal_batch<T>(ctx, B_c, ne, cfg_.num_heads, cfg_.heads_dim, bc.attn_in,
                                        ConstDeviceMatrixView<T>(P + ar.q_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.k_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.v_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.attn_output.off_w, d_attn_, d_attn_), attn_out);

    bc.post_attn_res = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    add_vec_pf_kernel<T>
        <<<vec_blocks, 256, 0, ctx.stream()>>>(x.data(), attn_out.data(), bc.post_attn_res.data(), x.size());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (post_norm_) {
      bc.x_before_mlp = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_p(ln_refs_[l].first, bc.post_attn_res.data(), bc.x_before_mlp.data());
    } else {
      bc.x_before_mlp = bc.post_attn_res;
    }

    if (pre_norm_) {
      bc.mlp_in = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_p(ln_refs_[l].second, bc.x_before_mlp.data(), bc.mlp_in.data());
    } else {
      bc.mlp_in = bc.x_before_mlp;
    }

    const std::size_t n_mlp = mlp_refs_[l].size();
    bc.mlp_acts.resize(n_mlp);
    DeviceMatrixView<T> z = bc.mlp_in;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const auto& mr = mlp_refs_[l][p];
      bc.mlp_acts[p] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), bc.mlp_acts[p]);
      const unsigned int mb = static_cast<unsigned int>((bc.mlp_acts[p].size() + 255) / 256);
      if (cfg_.mlp_linear_out && (p + 1 == n_mlp)) {
        add_bias_pf_kernel<T><<<mb, 256, 0, ctx.stream()>>>(bc.mlp_acts[p].data(), P + mr.off_b, bc.mlp_acts[p].data(),
                                                            B_c * ne, mr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        tanh_bias_pf_kernel<T><<<mb, 256, 0, ctx.stream()>>>(bc.mlp_acts[p].data(), P + mr.off_b, bc.mlp_acts[p].data(),
                                                             B_c * ne, mr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      z = bc.mlp_acts[p];
    }

    bc.post_mlp_res = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    add_vec_pf_kernel<T>
        <<<vec_blocks, 256, 0, ctx.stream()>>>(bc.x_before_mlp.data(), z.data(), bc.post_mlp_res.data(), x.size());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (post_norm_) {
      x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_p(ln_refs_[l].second, bc.post_mlp_res.data(), x.data());
    } else {
      x = bc.post_mlp_res;
    }
  }

  DeviceMatrixView<T> pre_final_x = x;
  if (use_final_norm_) {
    x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    launch_norm_p(final_ln_ref_, pre_final_x.data(), x.data());
  }

  // Head VJP (`orbital`, `envelope`, `jastrow`, `Warp-Slater`):
  DeviceMatrixView<T> dx = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  const std::size_t s_idx = this->active_state();
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  detail::cuda_eval_orbitals_and_slater_vjp_batch<T>(
      ctx, B_c, B_total, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(), s_scale, x, d_ae, d_r_ae, d_ee, d_r_ee,
      slater_upstream, dx, inner_dp, O_c, kfac_stats, d_sign_c, d_log_abs_c, s_idx, param_walker_w);

  if (use_final_norm_) {
    DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, final_ln_ref_, P, pre_final_x, dx, din,
                            inner_dp, O_c, kfac_stats, param_walker_w);
    dx = din;
  }

  // Backprop through Psiformer layers:
  for (std::size_t ll = cfg_.num_layers; ll > 0; --ll) {
    const std::size_t l = ll - 1;
    const auto& bc = caches[l];

    if (post_norm_) {
      DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].second, P, bc.post_mlp_res, dx,
                              din, inner_dp, O_c, kfac_stats, param_walker_w);
      dx = din;
    }

    DeviceMatrixView<T> dx_skip = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(dx_skip.data(), dx.data(), dx.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));

    DeviceMatrixView<T> dz = dx;
    const std::size_t n_mlp = mlp_refs_[l].size();
    for (std::size_t pp = n_mlp; pp > 0; --pp) {
      const std::size_t p = pp - 1;
      const auto& mr = mlp_refs_[l][p];
      ConstDeviceMatrixView<T> z_in = (p == 0) ? bc.mlp_in : bc.mlp_acts[p - 1];
      ConstDeviceMatrixView<T> z_out = bc.mlp_acts[p];

      DeviceMatrixView<T> dpre = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      if (cfg_.mlp_linear_out && (p + 1 == n_mlp)) {
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(dpre.data(), dz.data(), dpre.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        cuda_tanh_vjp_from_output<T>(ctx, z_out.data(), dz.data(), dpre.data(), dpre.size(), false);
      }

      DeviceMatrixView<T> dz_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
      DeviceMatrixView<T> dW = (inner_dp != nullptr) ? DeviceMatrixView<T>(inner_dp + mr.off_w, mr.in_dim, mr.out_dim)
                                                     : DeviceMatrixView<T>{};
      T* db = (inner_dp != nullptr) ? (inner_dp + mr.off_b) : nullptr;
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, z_in, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dpre, dz_prev, dW,
          db, true, false, kfac_stats, mr.blk_idx, true, O_c, mr.off_w, mr.off_b, param_walker_w);
      dz = dz_prev;
    }

    if (pre_norm_) {
      DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].second, P, bc.x_before_mlp, dz,
                              din, inner_dp, O_c, kfac_stats, param_walker_w);
      dz = din;
    }

    blas::axpy<T>(ctx, dx_skip.size(), T(1), dz.data(), dx_skip.data());
    DeviceMatrixView<T> dpost_attn = dx_skip;
    if (post_norm_) {
      dpost_attn = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].first, P, bc.post_attn_res,
                              dx_skip, dpost_attn, inner_dp, O_c, kfac_stats, param_walker_w);
    }

    DeviceMatrixView<T> dx_attn_skip = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx_attn_skip.data(), dpost_attn.data(), dpost_attn.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    DeviceMatrixView<T> dattn_in = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dattn_in.data(), 0, dattn_in.size() * sizeof(T), ctx.stream()));
    eval_self_attention_vjp_kfac_spring<T>(ctx, B_c, B_total, ne, cfg_.num_heads, cfg_.heads_dim, bc.attn_in,
                                           attn_refs_[l], P, dpost_attn, dattn_in, inner_dp, O_c, kfac_stats,
                                           param_walker_w);
    if (pre_norm_) {
      DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].first, P, bc.x_before_attn,
                              dattn_in, din, inner_dp, O_c, kfac_stats, param_walker_w);
      dattn_in = din;
    }
    blas::axpy<T>(ctx, dx_attn_skip.size(), T(1), dattn_in.data(), dx_attn_skip.data());
    dx = dx_attn_skip;
  }

  // Input linear embedding VJP:
  {
    DeviceMatrixView<T> dW_emb = (inner_dp != nullptr)
                                     ? DeviceMatrixView<T>(inner_dp + embed_ref_.off_w, d_feat, d_attn_)
                                     : DeviceMatrixView<T>{};
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, ne, feat, ConstDeviceMatrixView<T>(P + embed_ref_.off_w, d_feat, d_attn_), dx, {}, dW_emb,
        nullptr, true, false, kfac_stats, embed_ref_.blk_idx, false, O_c, embed_ref_.off_w, 0, param_walker_w);
  }

  if (use_spring_O) {
    if (kfac_stats != nullptr) {
      detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, O_c, *kfac_stats);
    }
    if (d_grad_params_acc != nullptr) {
      if (d_weights_c != nullptr) {
        blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), O_c.data(), O_c.ld(), d_weights_c,
                      first_chunk ? T(0) : T(1), d_grad_params_acc);
      } else {
        col_sum_mat_pf_kernel<T><<<static_cast<unsigned int>((num_params_ + 255) / 256), 256, 0, ctx.stream()>>>(
            O_c, d_grad_params_acc, !first_chunk);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

template <typename T>
void GpuPsiformer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                 std::size_t B,
                                                 const T* d_R,
                                                 const T* d_walker_weights,
                                                 T* d_grad_params_out,
                                                 DeviceMatrixView<T> d_spring_O_out,
                                                 DeviceKfacStats<T>* kfac_stats,
                                                 T* d_sign_out,
                                                 T* d_log_abs_out) const {
  if (kfac_stats != nullptr) {
    kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }
  if (B == 0) {
    if (d_grad_params_out != nullptr && num_params_ > 0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
    }
    return;
  }

  if (d_spring_O_out.empty() && d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }

  const std::size_t chunk = this->vjp_chunk_size_;

  const std::size_t D = 3 * sys_.num_electrons();
  this->walker_chunks(
      ctx, B, chunk, this->Vjp, this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out),
      [&](std::size_t b0, std::size_t B_c) {
        DeviceMatrixView<T> O_sub =
            !d_spring_O_out.empty() ? d_spring_O_out.submatrix(b0, 0, B_c, num_params_) : DeviceMatrixView<T>{};
        eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D,
                              (d_walker_weights != nullptr) ? (d_walker_weights + b0) : nullptr, d_grad_params_out,
                              b0 == 0, O_sub, kfac_stats, (d_sign_out != nullptr) ? (d_sign_out + b0) : nullptr,
                              (d_log_abs_out != nullptr) ? (d_log_abs_out + b0) : nullptr);
      });
}

template <typename T>
double GpuPsiformer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                     std::size_t B_c,
                                                     std::size_t B_total,
                                                     const T* d_R_c,
                                                     const T* d_target_alpha_c,
                                                     const T* d_target_beta_c,
                                                     T* d_grad_params_acc) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t npairs = ne * ne;
  const std::size_t d_feat = feat_spec_.d1_in + 1;
  const T* P = d_params_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);

  const bool need_ee =
      ((jas_spec_.kind == net::JastrowKind::kSimpleEE || jas_spec_.kind == net::JastrowKind::kSpatialEE) && ne >= 2);
  T* d_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms * 3) : nullptr;
  T* d_r_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms) : nullptr;
  T* d_ee = need_ee ? ctx.arena().alloc<T>(B_c * npairs * 3) : nullptr;
  T* d_r_ee = need_ee ? ctx.arena().alloc<T>(B_c * npairs) : nullptr;
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na_atoms, d_R_c, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  T* d_ae_feat = (feat_spec_.d1_in > 0) ? ctx.arena().alloc<T>(B_c * ne * feat_spec_.d1_in) : nullptr;
  detail::cuda_eval_input_features_primal_batch<T>(ctx, B_c,
                                                   detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()),
                                                   d_ae, d_r_ae, nullptr, nullptr, d_ae_feat, nullptr);

  DeviceMatrixView<T> feat = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_feat);
  detail::cuda_append_spins_primal_batch<T>(ctx, B_c, ne, feat_spec_.d1_in, d_ae_feat, d_spins_.data(), feat.data());

  DeviceMatrixView<T> x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + embed_ref_.off_w, d_feat, d_attn_), x);

  struct BlockCache {
    DeviceMatrixView<T> x_before_attn, attn_in, post_attn_res, x_before_mlp, mlp_in, post_mlp_res;
    std::vector<DeviceMatrixView<T>> mlp_acts;
  };
  std::vector<BlockCache> caches(cfg_.num_layers);

  DeviceMatrixView<T> attn_out = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
  const unsigned int ln_blocks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int vec_blocks = static_cast<unsigned int>((B_c * ne * d_attn_ + 255) / 256);

  auto launch_norm_m = [&](const net::PsiformerWavefunction::LayerNormRef& lnr, const T* src, T* dst) {
    if (norm_kind_ == 1) {
      layernorm_primal_warp_kernel<T>
          <<<ln_blocks, 128, 0, ctx.stream()>>>(src, P + lnr.off_scale, P + lnr.off_offset, dst, B_c * ne, d_attn_);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else if (norm_kind_ == 2) {
      rmsnorm_primal_warp_kernel<T>
          <<<ln_blocks, 128, 0, ctx.stream()>>>(src, P + lnr.off_scale, dst, B_c * ne, d_attn_);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };

  for (std::size_t l = 0; l < cfg_.num_layers; ++l) {
    auto& bc = caches[l];
    bc.x_before_attn = x;
    if (pre_norm_) {
      bc.attn_in = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_m(ln_refs_[l].first, x.data(), bc.attn_in.data());
    } else {
      bc.attn_in = x;
    }
    const auto& ar = attn_refs_[l];
    eval_self_attention_primal_batch<T>(ctx, B_c, ne, cfg_.num_heads, cfg_.heads_dim, bc.attn_in,
                                        ConstDeviceMatrixView<T>(P + ar.q_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.k_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.v_w.off_w, d_attn_, d_attn_),
                                        ConstDeviceMatrixView<T>(P + ar.attn_output.off_w, d_attn_, d_attn_), attn_out);

    bc.post_attn_res = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    add_vec_pf_kernel<T>
        <<<vec_blocks, 256, 0, ctx.stream()>>>(x.data(), attn_out.data(), bc.post_attn_res.data(), x.size());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (post_norm_) {
      bc.x_before_mlp = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_m(ln_refs_[l].first, bc.post_attn_res.data(), bc.x_before_mlp.data());
    } else {
      bc.x_before_mlp = bc.post_attn_res;
    }

    if (pre_norm_) {
      bc.mlp_in = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_m(ln_refs_[l].second, bc.x_before_mlp.data(), bc.mlp_in.data());
    } else {
      bc.mlp_in = bc.x_before_mlp;
    }

    const std::size_t n_mlp = mlp_refs_[l].size();
    bc.mlp_acts.resize(n_mlp);
    DeviceMatrixView<T> z = bc.mlp_in;
    for (std::size_t p = 0; p < n_mlp; ++p) {
      const auto& mr = mlp_refs_[l][p];
      bc.mlp_acts[p] = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), bc.mlp_acts[p]);
      const unsigned int mb = static_cast<unsigned int>((bc.mlp_acts[p].size() + 255) / 256);
      if (cfg_.mlp_linear_out && (p + 1 == n_mlp)) {
        add_bias_pf_kernel<T><<<mb, 256, 0, ctx.stream()>>>(bc.mlp_acts[p].data(), P + mr.off_b, bc.mlp_acts[p].data(),
                                                            B_c * ne, mr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        tanh_bias_pf_kernel<T><<<mb, 256, 0, ctx.stream()>>>(bc.mlp_acts[p].data(), P + mr.off_b, bc.mlp_acts[p].data(),
                                                             B_c * ne, mr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      z = bc.mlp_acts[p];
    }

    bc.post_mlp_res = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    add_vec_pf_kernel<T>
        <<<vec_blocks, 256, 0, ctx.stream()>>>(bc.x_before_mlp.data(), z.data(), bc.post_mlp_res.data(), x.size());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (post_norm_) {
      x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      launch_norm_m(ln_refs_[l].second, bc.post_mlp_res.data(), x.data());
    } else {
      x = bc.post_mlp_res;
    }
  }

  DeviceMatrixView<T> pre_final_x = x;
  if (use_final_norm_) {
    x = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    launch_norm_m(final_ln_ref_, pre_final_x.data(), x.data());
  }

  DeviceMatrixView<T> dx =
      need_grad ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_) : DeviceMatrixView<T>{};
  const double chunk_loss = detail::cuda_eval_orbitals_mse_vjp_batch<T>(
      ctx, B_c, B_total, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(), x, d_ae, d_r_ae, d_ee, d_r_ee,
      d_target_alpha_c, d_target_beta_c, dx, d_grad_params_acc);

  if (!need_grad)
    return chunk_loss;

  if (use_final_norm_) {
    DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, final_ln_ref_, P, pre_final_x, dx, din,
                            d_grad_params_acc, {});
    dx = din;
  }

  for (std::size_t ll = cfg_.num_layers; ll > 0; --ll) {
    const std::size_t l = ll - 1;
    const auto& bc = caches[l];

    if (post_norm_) {
      DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].second, P, bc.post_mlp_res, dx,
                              din, d_grad_params_acc, {});
      dx = din;
    }

    DeviceMatrixView<T> dx_skip = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(dx_skip.data(), dx.data(), dx.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));

    DeviceMatrixView<T> dz = dx;
    const std::size_t n_mlp = mlp_refs_[l].size();
    for (std::size_t pp = n_mlp; pp > 0; --pp) {
      const std::size_t p = pp - 1;
      const auto& mr = mlp_refs_[l][p];
      ConstDeviceMatrixView<T> z_in = (p == 0) ? bc.mlp_in : bc.mlp_acts[p - 1];
      ConstDeviceMatrixView<T> z_out = bc.mlp_acts[p];

      DeviceMatrixView<T> dpre = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.out_dim);
      if (cfg_.mlp_linear_out && (p + 1 == n_mlp)) {
        FERMINET_CUDA_CHECK(
            cudaMemcpyAsync(dpre.data(), dz.data(), dpre.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        cuda_tanh_vjp_from_output<T>(ctx, z_out.data(), dz.data(), dpre.data(), dpre.size(), false);
      }

      DeviceMatrixView<T> dz_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, mr.in_dim);
      DeviceMatrixView<T> dW(d_grad_params_acc + mr.off_w, mr.in_dim, mr.out_dim);
      cuda_linear_vjp_batched<T>(ctx, z_in, B_c, ne, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim),
                                 dpre, dz_prev, dW, d_grad_params_acc + mr.off_b, true, false);
      dz = dz_prev;
    }

    if (pre_norm_) {
      DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].second, P, bc.x_before_mlp, dz,
                              din, d_grad_params_acc, {});
      dz = din;
    }

    blas::axpy<T>(ctx, dx_skip.size(), T(1), dz.data(), dx_skip.data());
    DeviceMatrixView<T> dpost_attn = dx_skip;
    if (post_norm_) {
      dpost_attn = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].first, P, bc.post_attn_res,
                              dx_skip, dpost_attn, d_grad_params_acc, {});
    }

    DeviceMatrixView<T> dx_attn_skip = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx_attn_skip.data(), dpost_attn.data(), dpost_attn.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
    DeviceMatrixView<T> dattn_in = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dattn_in.data(), 0, dattn_in.size() * sizeof(T), ctx.stream()));
    eval_self_attention_vjp_kfac_spring<T>(ctx, B_c, B_total, ne, cfg_.num_heads, cfg_.heads_dim, bc.attn_in,
                                           attn_refs_[l], P, dpost_attn, dattn_in, d_grad_params_acc, {}, nullptr);
    if (pre_norm_) {
      DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_attn_);
      eval_norm_vjp_spring<T>(ctx, norm_kind_, B_c, B_total, ne, d_attn_, ln_refs_[l].first, P, bc.x_before_attn,
                              dattn_in, din, d_grad_params_acc, {});
      dattn_in = din;
    }
    blas::axpy<T>(ctx, dx_attn_skip.size(), T(1), dattn_in.data(), dx_attn_skip.data());
    dx = dx_attn_skip;
  }

  cuda_linear_vjp_batched<T>(ctx, feat, B_c, ne, ConstDeviceMatrixView<T>(P + embed_ref_.off_w, d_feat, d_attn_), dx,
                             {}, DeviceMatrixView<T>(d_grad_params_acc + embed_ref_.off_w, d_feat, d_attn_), nullptr,
                             true, false);

  return chunk_loss;
}

template <typename T>
double GpuPsiformer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                     std::size_t B,
                                                     const T* d_R,
                                                     const T* d_target_alpha,
                                                     const T* d_target_beta,
                                                     T* d_grad_params_out) const {
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0)
    return 0.0;

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t K_state = orb_spec_.num_states;
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t chunk = this->vjp_chunk_size_;

  double total_loss = 0.0;
  this->walker_chunks(
      ctx, B, chunk, this->Pretrain, d_grad_params_out != nullptr, [&](std::size_t b0, std::size_t B_c) {
        const T* ta_c = (d_target_alpha != nullptr && na > 0) ? (d_target_alpha + b0 * K_state * na * na) : nullptr;
        const T* tb_c = (d_target_beta != nullptr && nb > 0) ? (d_target_beta + b0 * K_state * nb * nb) : nullptr;
        total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c, tb_c, d_grad_params_out);
      });
  return total_loss;
}

template class GpuPsiformer<float>;
template class GpuPsiformer<double>;

}  // namespace ferminet::cuda
