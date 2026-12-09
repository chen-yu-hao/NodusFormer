#pragma once

#include "net_fir_nodusformer_nbr.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ferminet::cuda::fir_attn {

// =============================================================================
// 1. 1-Hop Sparse Forward-Laplacian Jet View & Slot-Packed Operations
// =============================================================================
//
// Layout across a chunk of `B_c` walkers (`bn = B_c * ne`, `S_tot = bn + E_dir_total`):
//   - `val`: `[bn, C]` row-major
//   - `lap`: `[bn, C]` row-major
//   - `jac`: `[S_tot, 3, C]` row-major (`[3 * S_tot, C]` packed matrix for ONE cuBLAS GEMM!)
//     - Self-slots `0 .. bn - 1`: `s = b * ne + i` (`dep = i` for center `i`)
//     - Neighbor-slots `bn .. bn + E_dir_total - 1`: `s = bn + p` (`dep = col_idx[p]` for `p = (i -> j)`)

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
    v.val = arena.alloc<T>(bn * C);
    v.lap = arena.alloc<T>(bn * C);
    v.jac = arena.alloc<T>(s_alloc * 3 * C);
  }
  return v;
}

template <typename T>
__global__ void add_bias_rows_kernel(std::size_t rows,
                                     std::size_t cols,
                                     const T* __restrict__ bias,
                                     T* __restrict__ mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  mat[idx] += bias[idx % cols];
}

/// Exact packed linear Jet on `FirSparseJetView<T>`:
/// `out = alpha * x @ W + beta * out` (+ optional `bias` added to `out.val`).
/// Executes `jac` as ONE cuBLAS GEMM with exact row count `3 * (B_c * ne + E_dir_total)`!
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
  if (bn == 0 || c_in == 0 || c_out == 0) return;

  blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.val, bn, c_in), W,
                DeviceMatrixView<T>(out.val, bn, c_out), alpha, beta);
  blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.lap, bn, c_in), W,
                DeviceMatrixView<T>(out.lap, bn, c_out), alpha, beta);
  if (x.S_tot > 0) {
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(x.jac, 3 * x.S_tot, c_in), W,
                  DeviceMatrixView<T>(out.jac, 3 * out.S_tot, c_out), alpha, beta);
  }
  if (d_bias != nullptr) {
    const std::size_t tot = bn * c_out;
    add_bias_rows_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        bn, c_out, d_bias, out.val);
  }
}

template <typename T>
__global__ void add_5p_to_sparse_jet_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            T scale,
                                            ConstDeviceJetView<T> x_5p,
                                            T* __restrict__ y_val,
                                            T* __restrict__ y_lap,
                                            T* __restrict__ y_jac) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * C) return;
  const std::size_t c = idx % C;
  const std::size_t bi = idx / C;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic = i * C + c;

  y_val[idx] = fir_math::fma_t(scale, x_5p.val_ptr(b)[ic], y_val[idx]);
  y_lap[idx] = fir_math::fma_t(scale, x_5p.lap_ptr(b)[ic], y_lap[idx]);
  y_jac[(bi * 3 + 0) * C + c] =
      fir_math::fma_t(scale, x_5p.grad_ptr(b, 0)[ic], y_jac[(bi * 3 + 0) * C + c]);
  y_jac[(bi * 3 + 1) * C + c] =
      fir_math::fma_t(scale, x_5p.grad_ptr(b, 1)[ic], y_jac[(bi * 3 + 1) * C + c]);
  y_jac[(bi * 3 + 2) * C + c] =
      fir_math::fma_t(scale, x_5p.grad_ptr(b, 2)[ic], y_jac[(bi * 3 + 2) * C + c]);
}

/// Add a 5-plane 1e Jet (`[B_c, 5, ne, C]`) into `y_sparse`: adds `val`/`lap` to `[B_c*ne, C]`
/// and `grad[0..2]` ONLY to self-slots `0 .. B_c*ne - 1` (neighbor slots untouched!).
template <typename T>
inline void launch_add_5p_to_sparse_jet(CudaContext& ctx,
                                        ConstDeviceJetView<T> x_5p,
                                        const FirSparseJetView<T>& y_sparse,
                                        T scale = T(1)) {
  const std::size_t tot = y_sparse.B_c * y_sparse.ne * y_sparse.C;
  if (tot == 0) return;
  add_5p_to_sparse_jet_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          y_sparse.B_c, y_sparse.ne, y_sparse.C, scale, x_5p, y_sparse.val, y_sparse.lap,
          y_sparse.jac);
}

/// Fused `a_sparse += tanh_jet(ha_sparse + 5p(hg_5p) + b_a)` strictly over active 1-hop slots!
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t bn = B_c * ne;
  if (idx >= bn * C) return;

  const std::size_t c = idx % C;
  const std::size_t bi = idx / C;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t ic = i * C + c;

  const T bias_c = (b_a != nullptr) ? b_a[c] : T(0);
  const T zv = hg_5p.val_ptr(b)[ic] + ha_val[idx] + bias_c;
  const T tv = fir_math::tanh_t(zv);
  const T s2 = T(1) - tv * tv;
  const T tpp = T(-2) * tv * s2;

  T gn2 = T(0);
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const std::size_t joff = (bi * 3 + static_cast<std::size_t>(d)) * C + c;
    const T dz = hg_5p.grad_ptr(b, static_cast<std::size_t>(d))[ic] + ha_jac[joff];
    gn2 = fir_math::fma_t(dz, dz, gn2);
    a_jac[joff] = fir_math::fma_t(s2, dz, a_jac[joff]);
  }

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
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

  const T zlap = hg_5p.lap_ptr(b)[ic] + ha_lap[idx];
  a_val[idx] += tv;
  a_lap[idx] += fir_math::fma_t(s2, zlap, tpp * gn2);
}

template <typename T>
inline void launch_sparse_tanh_res_jet(CudaContext& ctx,
                                       const fir_nbr::ExactCsrGraphs& g,
                                       ConstDeviceJetView<T> hg_5p,
                                       const FirSparseJetView<T>& ha_sparse,
                                       const T* b_a,
                                       const FirSparseJetView<T>& a_sparse_inout) {
  const std::size_t tot = a_sparse_inout.B_c * a_sparse_inout.ne * a_sparse_inout.C;
  if (tot == 0) return;
  sparse_tanh_res_jet_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          a_sparse_inout.B_c, a_sparse_inout.ne, a_sparse_inout.C, g.ee_row_ptr, hg_5p,
          ha_sparse.val, ha_sparse.lap, ha_sparse.jac, b_a, a_sparse_inout.val, a_sparse_inout.lap,
          a_sparse_inout.jac);
}

/// Exact 1-hop sparse RMSNorm Forward-Laplacian (1 warp per token `bi`, safe in-place `y == x`!).
/// Fast path (`C <= 256`): zero shared memory, registers only.
template <typename T>
__global__ void sparse_rmsnorm_jet_warp_small_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t C,
                                                     double eps,
                                                     const std::size_t* __restrict__ ee_row_ptr,
                                                     const T* __restrict__ gamma,
                                                     const T* __restrict__ x_val,
                                                     const T* __restrict__ x_lap,
                                                     const T* __restrict__ x_jac,
                                                     T* __restrict__ y_val,
                                                     T* __restrict__ y_lap,
                                                     T* __restrict__ y_jac) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn) return;

  const double inv_c = 1.0 / static_cast<double>(C);
  double x_reg[8];
  double xlap_reg[8];
  double scross_reg[8];
  double m_loc = 0.0;

  int k = 0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32, ++k) {
    const double xv = static_cast<double>(x_val[bi * C + c]);
    x_reg[k] = xv;
    xlap_reg[k] = static_cast<double>(x_lap[bi * C + c]);
    scross_reg[k] = 0.0;
    m_loc += xv * xv;
  }
  const double m = fir_math::warp_sum<double>(m_loc) * inv_c;
  const double s = rsqrt(m + eps);

  double beta_loc = 0.0;
  k = 0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32, ++k) {
    x_reg[k] *= s;  // now holds `xhat_c`
    beta_loc += x_reg[k] * xlap_reg[k];
  }
  const double beta_lap = fir_math::warp_sum<double>(beta_loc) * inv_c;

  double A2 = 0.0;
  double G2 = 0.0;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = (slot * 3 + static_cast<std::size_t>(d)) * C;
      double dx_reg[8];
      double a_loc = 0.0;
      double g_loc = 0.0;
      k = 0;
      for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32, ++k) {
        const double dx = static_cast<double>(x_jac[row_off + c]);
        dx_reg[k] = dx;
        a_loc += x_reg[k] * dx;
        g_loc += dx * dx;
      }
      const double alpha = fir_math::warp_sum<double>(a_loc) * inv_c;
      const double gn2 = fir_math::warp_sum<double>(g_loc) * inv_c;
      A2 += alpha * alpha;
      G2 += gn2;
      k = 0;
      for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32, ++k) {
        scross_reg[k] += alpha * dx_reg[k];
        const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
        y_jac[row_off + c] = static_cast<T>(gc * s * (dx_reg[k] - alpha * x_reg[k]));
      }
    }
  }

  const double s2 = s * s;
  const double coeff_xhat = s2 * (3.0 * A2 - G2);
  k = 0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32, ++k) {
    const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    const double xhat = x_reg[k];
    y_val[bi * C + c] = static_cast<T>(gc * xhat);
    const double lhat =
        s * (xlap_reg[k] - beta_lap * xhat) + coeff_xhat * xhat - 2.0 * s2 * scross_reg[k];
    y_lap[bi * C + c] = static_cast<T>(gc * lhat);
  }
}

/// General arbitrary-width (`C > 256`) sparse RMSNorm Forward-Laplacian (1 warp per token `bi`,
/// using `scross_buf [B_c*ne, C]` in arena scratch; safe in-place `y == x`!).
template <typename T>
__global__ void sparse_rmsnorm_jet_warp_general_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t C,
                                                       double eps,
                                                       const std::size_t* __restrict__ ee_row_ptr,
                                                       const T* __restrict__ gamma,
                                                       const T* __restrict__ x_val,
                                                       const T* __restrict__ x_lap,
                                                       const T* __restrict__ x_jac,
                                                       double* __restrict__ scross_buf,
                                                       T* __restrict__ y_val,
                                                       T* __restrict__ y_lap,
                                                       T* __restrict__ y_jac) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (bi >= bn) return;

  const double inv_c = 1.0 / static_cast<double>(C);
  double* sc = scross_buf + bi * C;

  double m_loc = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double xv = static_cast<double>(x_val[bi * C + c]);
    m_loc += xv * xv;
    sc[c] = 0.0;
  }
  const double m = fir_math::warp_sum<double>(m_loc) * inv_c;
  const double s = rsqrt(m + eps);

  double beta_loc = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double xhat = s * static_cast<double>(x_val[bi * C + c]);
    beta_loc += xhat * static_cast<double>(x_lap[bi * C + c]);
  }
  const double beta_lap = fir_math::warp_sum<double>(beta_loc) * inv_c;

  double A2 = 0.0;
  double G2 = 0.0;
  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    for (int d = 0; d < 3; ++d) {
      const std::size_t row_off = (slot * 3 + static_cast<std::size_t>(d)) * C;
      double a_loc = 0.0;
      double g_loc = 0.0;
      for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
        const double xhat = s * static_cast<double>(x_val[bi * C + c]);
        const double dx = static_cast<double>(x_jac[row_off + c]);
        a_loc += xhat * dx;
        g_loc += dx * dx;
      }
      const double alpha = fir_math::warp_sum<double>(a_loc) * inv_c;
      const double gn2 = fir_math::warp_sum<double>(g_loc) * inv_c;
      A2 += alpha * alpha;
      G2 += gn2;
      for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
        const double xhat = s * static_cast<double>(x_val[bi * C + c]);
        const double dx = static_cast<double>(x_jac[row_off + c]);
        sc[c] += alpha * dx;
        const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
        y_jac[row_off + c] = static_cast<T>(gc * s * (dx - alpha * xhat));
      }
    }
  }

  const double s2 = s * s;
  const double coeff_xhat = s2 * (3.0 * A2 - G2);
  for (std::size_t c = static_cast<std::size_t>(lane); c < C; c += 32) {
    const double gc = (gamma != nullptr) ? static_cast<double>(gamma[c]) : 1.0;
    const double xhat = s * static_cast<double>(x_val[bi * C + c]);
    const double xlap = static_cast<double>(x_lap[bi * C + c]);
    const double lhat =
        s * (xlap - beta_lap * xhat) + coeff_xhat * xhat - 2.0 * s2 * sc[c];
    y_val[bi * C + c] = static_cast<T>(gc * xhat);
    y_lap[bi * C + c] = static_cast<T>(gc * lhat);
  }
}

template <typename T>
inline void launch_sparse_rmsnorm_jet(CudaContext& ctx,
                                      DeviceArena& arena,
                                      const fir_nbr::ExactCsrGraphs& g,
                                      const FirSparseJetView<T>& x_sparse,
                                      const T* gamma,
                                      double eps,
                                      const FirSparseJetView<T>& y_sparse) {
  const std::size_t bn = x_sparse.B_c * x_sparse.ne;
  const std::size_t C = x_sparse.C;
  if (bn == 0 || C == 0) return;
  const unsigned int grid = static_cast<unsigned int>((bn * 32 + 127) / 128);
  if (C <= 256) {
    sparse_rmsnorm_jet_warp_small_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, C, eps, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap,
        x_sparse.jac, y_sparse.val, y_sparse.lap, y_sparse.jac);
  } else {
    DeviceArenaScope scope(arena);
    double* sc_buf = arena.alloc<double>(bn * C);
    sparse_rmsnorm_jet_warp_general_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
        x_sparse.B_c, x_sparse.ne, C, eps, g.ee_row_ptr, gamma, x_sparse.val, x_sparse.lap,
        x_sparse.jac, sc_buf, y_sparse.val, y_sparse.lap, y_sparse.jac);
  }
}

/// Spin-channel sparse `orbital_lr` projection (`a_sparse @ W_lr[c]`) + 1e `env_lr_5p` fusion into
/// `plr_sparse` (`[B_c*ne, k_tot*R]` val/lap, `[S_tot, 3, k_tot*R]` jac)!
static __global__ void count_spin_ch_edges_per_walker_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t row_off,
    std::size_t n_el,
    const std::size_t* __restrict__ ee_row_ptr,
    std::size_t* __restrict__ ch_edge_cnt_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  const std::size_t r0 = ee_row_ptr[b * ne + row_off];
  const std::size_t r1 = ee_row_ptr[b * ne + row_off + n_el];
  ch_edge_cnt_out[b] = r1 - r0;
}

template <typename T>
__global__ void gather_spin_ch_sparse_val_lap_jac_kernel(
    std::size_t B_c,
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot_self = ch_bn * C;
  if (idx < tot_self) {
    const std::size_t c = idx % C;
    const std::size_t row = idx / C;
    const std::size_t b = row / n_el;
    const std::size_t i_loc = row % n_el;
    const std::size_t bi = b * ne + row_off + i_loc;
    dst_val[idx] = src_val[bi * C + c];
    dst_lap[idx] = src_lap[bi * C + c];
    dst_jac[(row * 3 + 0) * C + c] = src_jac[(bi * 3 + 0) * C + c];
    dst_jac[(row * 3 + 1) * C + c] = src_jac[(bi * 3 + 1) * C + c];
    dst_jac[(row * 3 + 2) * C + c] = src_jac[(bi * 3 + 2) * C + c];
  }
}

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
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_c) return;
  const std::size_t p_start = ee_row_ptr[b * ne + row_off];
  const std::size_t p_end = ee_row_ptr[b * ne + row_off + n_el];
  const std::size_t cnt = p_end - p_start;
  const std::size_t dst_base = ch_bn + ch_edge_off[b];

  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t tot = cnt * 3 * C;
  for (std::size_t idx = tid; idx < tot; idx += stride) {
    const std::size_t rem = idx % (3 * C);
    const std::size_t k = idx / (3 * C);
    const std::size_t s_src = bn_all + p_start + k;
    const std::size_t s_dst = dst_base + k;
    dst_jac[s_dst * (3 * C) + rem] = src_jac[s_src * (3 * C) + rem];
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_el * D_out) return;
  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi = b * ne + row_off + i_loc;

  const T pv = olr_val[idx];
  const T pg0 = olr_jac[(row * 3 + 0) * D_out + m];
  const T pg1 = olr_jac[(row * 3 + 1) * D_out + m];
  const T pg2 = olr_jac[(row * 3 + 2) * D_out + m];
  const T pl = olr_lap[idx];

  const T ev = env_lr_5p.val_ptr(row)[m];
  const T eg0 = env_lr_5p.grad_ptr(row, 0)[m];
  const T eg1 = env_lr_5p.grad_ptr(row, 1)[m];
  const T eg2 = env_lr_5p.grad_ptr(row, 2)[m];
  const T el = env_lr_5p.lap_ptr(row)[m];

  plr_val[bi * D_out + m] = pv * ev;
  plr_jac[(bi * 3 + 0) * D_out + m] = fir_math::fma_t(pg0, ev, pv * eg0);
  plr_jac[(bi * 3 + 1) * D_out + m] = fir_math::fma_t(pg1, ev, pv * eg1);
  plr_jac[(bi * 3 + 2) * D_out + m] = fir_math::fma_t(pg2, ev, pv * eg2);
  plr_lap[bi * D_out + m] =
      pl * ev + pv * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);
}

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
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  if (b >= B_c) return;
  const std::size_t p_start = ee_row_ptr[b * ne + row_off];
  const std::size_t p_end = ee_row_ptr[b * ne + row_off + n_el];
  const std::size_t cnt = p_end - p_start;
  const std::size_t src_base = ch_bn + ch_edge_off[b];

  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t tot = cnt * D_out;
  for (std::size_t idx = tid; idx < tot; idx += stride) {
    const std::size_t m = idx % D_out;
    const std::size_t k = idx / D_out;
    const std::size_t p = p_start + k;
    const std::size_t i = static_cast<std::size_t>(ee_edge_src[p]);
    const std::size_t row = b * n_el + (i - row_off);
    const T ev = env_lr_5p.val_ptr(row)[m];
    const std::size_t s_src = src_base + k;
    const std::size_t s_dst = bn_all + p;
    plr_jac[(s_dst * 3 + 0) * D_out + m] = olr_jac[(s_src * 3 + 0) * D_out + m] * ev;
    plr_jac[(s_dst * 3 + 1) * D_out + m] = olr_jac[(s_src * 3 + 1) * D_out + m] * ev;
    plr_jac[(s_dst * 3 + 2) * D_out + m] = olr_jac[(s_src * 3 + 2) * D_out + m] * ev;
  }
}

template <typename T>
__global__ void fuse_env_lr_self_inplace_kernel(std::size_t bn_all,
                                                std::size_t D_out,
                                                ConstDeviceJetView<T> env_lr_5p,
                                                T* __restrict__ plr_val,
                                                T* __restrict__ plr_lap,
                                                T* __restrict__ plr_jac) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bn_all * D_out) return;
  const std::size_t m = idx % D_out;
  const std::size_t bi = idx / D_out;

  const T pv = plr_val[idx];
  const T pg0 = plr_jac[(bi * 3 + 0) * D_out + m];
  const T pg1 = plr_jac[(bi * 3 + 1) * D_out + m];
  const T pg2 = plr_jac[(bi * 3 + 2) * D_out + m];
  const T pl = plr_lap[idx];

  const T ev = env_lr_5p.val_ptr(bi)[m];
  const T eg0 = env_lr_5p.grad_ptr(bi, 0)[m];
  const T eg1 = env_lr_5p.grad_ptr(bi, 1)[m];
  const T eg2 = env_lr_5p.grad_ptr(bi, 2)[m];
  const T el = env_lr_5p.lap_ptr(bi)[m];

  plr_val[idx] = pv * ev;
  plr_jac[(bi * 3 + 0) * D_out + m] = fir_math::fma_t(pg0, ev, pv * eg0);
  plr_jac[(bi * 3 + 1) * D_out + m] = fir_math::fma_t(pg1, ev, pv * eg1);
  plr_jac[(bi * 3 + 2) * D_out + m] = fir_math::fma_t(pg2, ev, pv * eg2);
  plr_lap[idx] = pl * ev + pv * el + T(2) * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2);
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
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_dir_total * D_out) return;
  const std::size_t m = idx % D_out;
  const std::size_t p = idx / D_out;
  const std::size_t bi = static_cast<std::size_t>(ee_edge_w[p]) * ne +
                         static_cast<std::size_t>(ee_edge_src[p]);
  const T ev = env_lr_5p.val_ptr(bi)[m];
  const std::size_t s = bn_all + p;
  plr_jac[(s * 3 + 0) * D_out + m] *= ev;
  plr_jac[(s * 3 + 1) * D_out + m] *= ev;
  plr_jac[(s * 3 + 2) * D_out + m] *= ev;
}

/// Project `a_sparse` through `orbital_lr[ch_idx]` and fuse with 1e `env_lr_5p` into `plr_sparse`!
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
                                                      const FirSparseJetView<T>& plr_sparse) {
  const std::size_t B_c = a_sparse.B_c;
  const std::size_t ne = a_sparse.ne;
  const std::size_t d_a = a_sparse.C;
  const std::size_t D_out = plr_sparse.C;
  const std::size_t bn_all = B_c * ne;
  if (B_c == 0 || n_el == 0 || D_out == 0) return;

  ScopedHighPrecisionMatmul high_prec(ctx);

  if (single_channel) {
    // Fast path: 1 spin channel — direct packed GEMM on `a_sparse` -> `plr_sparse`, then fuse in-place!
    launch_sparse_linear_jet<T>(ctx, a_sparse, W_lr, nullptr, plr_sparse);
    const std::size_t tot_self = bn_all * D_out;
    fuse_env_lr_self_inplace_kernel<T>
        <<<static_cast<unsigned int>((tot_self + 255) / 256), 256, 0, ctx.stream()>>>(
            bn_all, D_out, env_lr_5p, plr_sparse.val, plr_sparse.lap, plr_sparse.jac);
    if (g.E_dir_total > 0) {
      const std::size_t tot_nb = g.E_dir_total * D_out;
      fuse_env_lr_inplace_nb_kernel<T>
          <<<static_cast<unsigned int>((tot_nb + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_dir_total, ne, D_out, bn_all, g.ee_edge_w, g.ee_edge_src, env_lr_5p,
              plr_sparse.jac);
    }
    return;
  }

  // Multi-channel (`n_ch == 2`): compact channel's active slots, run exact packed GEMM, scatter+fuse!
  DeviceArenaScope scope(arena);
  const std::size_t ch_bn = B_c * n_el;
  std::size_t* ch_cnt = arena.alloc<std::size_t>(B_c);
  std::size_t* ch_off = arena.alloc<std::size_t>(B_c + 1);
  count_spin_ch_edges_per_walker_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0,
                                          ctx.stream()>>>(B_c, ne, row_off, n_el, g.ee_row_ptr,
                                                          ch_cnt);
  fir_nbr::exclusive_scan_size_t(ctx, arena, ch_cnt, ch_off, B_c);

  std::size_t* h_tot = ctx.staging_ptr<std::size_t>(1);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_tot, ch_off + B_c, sizeof(std::size_t),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  const std::size_t E_ch = *h_tot;
  const std::size_t E_ch_alloc =
      (g.E_dir_alloc > g.E_dir_total) ? std::max<std::size_t>(E_ch, (g.E_dir_alloc + 1) / 2) : E_ch;
  const std::size_t S_ch = ch_bn + E_ch;
  const std::size_t S_ch_alloc = ch_bn + E_ch_alloc;

  T* a_ch_val = arena.alloc<T>(ch_bn * d_a);
  T* a_ch_lap = arena.alloc<T>(ch_bn * d_a);
  T* a_ch_jac = arena.alloc<T>(S_ch_alloc * 3 * d_a);

  gather_spin_ch_sparse_val_lap_jac_kernel<T>
      <<<static_cast<unsigned int>((ch_bn * d_a + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, row_off, n_el, d_a, g.ee_row_ptr, ch_off, a_sparse.val, a_sparse.lap,
          a_sparse.jac, a_ch_val, a_ch_lap, a_ch_jac, ch_bn);
  if (E_ch > 0) {
    const dim3 grid_g(static_cast<unsigned int>(std::min<std::size_t>(
                          64, std::max<std::size_t>(1, ((E_ch / std::max<std::size_t>(1, B_c) + 1) *
                                                        3 * d_a + 255) / 256))),
                      static_cast<unsigned int>(B_c));
    gather_spin_ch_sparse_nb_jac_kernel<T><<<grid_g, 256, 0, ctx.stream()>>>(
        B_c, ne, row_off, n_el, d_a, bn_all, ch_bn, g.ee_row_ptr, ch_off, a_sparse.jac, a_ch_jac);
  }

  T* olr_val = arena.alloc<T>(ch_bn * D_out);
  T* olr_lap = arena.alloc<T>(ch_bn * D_out);
  T* olr_jac = arena.alloc<T>(S_ch_alloc * 3 * D_out);

  blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_ch_val, ch_bn, d_a), W_lr,
                DeviceMatrixView<T>(olr_val, ch_bn, D_out));
  blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_ch_lap, ch_bn, d_a), W_lr,
                DeviceMatrixView<T>(olr_lap, ch_bn, D_out));
  if (S_ch > 0) {
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_ch_jac, 3 * S_ch, d_a), W_lr,
                  DeviceMatrixView<T>(olr_jac, 3 * S_ch, D_out));
  }

  scatter_fuse_env_lr_self_kernel<T>
      <<<static_cast<unsigned int>((ch_bn * D_out + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, row_off, n_el, D_out, olr_val, olr_lap, olr_jac, env_lr_5p, plr_sparse.val,
          plr_sparse.lap, plr_sparse.jac);
  if (E_ch > 0) {
    const dim3 grid_s(static_cast<unsigned int>(std::min<std::size_t>(
                          64, std::max<std::size_t>(1, ((E_ch / std::max<std::size_t>(1, B_c) + 1) *
                                                        D_out + 255) / 256))),
                      static_cast<unsigned int>(B_c));
    scatter_fuse_env_lr_nb_kernel<T><<<grid_s, 256, 0, ctx.stream()>>>(
        B_c, ne, row_off, n_el, D_out, bn_all, ch_bn, g.ee_row_ptr, g.ee_edge_src, ch_off, olr_jac,
        env_lr_5p, plr_sparse.jac);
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
  if (idx >= fir_math::kPairFeatDim * H) return;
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
  pack_pair_w_cat_kernel<T><<<blks, 256, 0, ctx.stream()>>>(
      H, n_attn, 0, P + lay.attn_l0.pair_w.off_w, W_cat);
  for (std::size_t d = 0; d < lay.dense_attn.size(); ++d) {
    pack_pair_w_cat_kernel<T><<<blks, 256, 0, ctx.stream()>>>(
        H, n_attn, 1 + d, P + lay.dense_attn[d].pair_w.off_w, W_cat);
  }
  return W_cat;
}

// =============================================================================
// 3. Fixed-Cap Self-Anchored Cutoff-Weighted Sparse Attention (Primal & ValGrad VJP)
// =============================================================================

template <typename T>
__global__ void fir_attn_primal_fixed_cap_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t H,
                                                 std::size_t d_qk,
                                                 std::size_t d_v,
                                                 std::size_t ee_nbr_cap,
                                                 std::size_t ee_upair_cap,
                                                 std::size_t B_stride,
                                                 std::size_t B_col0,
                                                 bool accum_out,
                                                 const int* __restrict__ ee_nbr_cnt,
                                                 const int* __restrict__ ee_nbr_idx,
                                                 const int* __restrict__ ee_nbr_to_upair,
                                                 const T* __restrict__ Q,
                                                 const T* __restrict__ K,
                                                 const T* __restrict__ V,
                                                 const T* __restrict__ B_u,
                                                 const T* __restrict__ c_val_u,
                                                 T* __restrict__ O_out,
                                                 T* __restrict__ alpha_self_out,
                                                 T* __restrict__ alpha_edge_out,
                                                 T* __restrict__ edivz_edge_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t total_warps = B_c * ne * H;
  if (warp_id >= total_warps) return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const T* qi = Q + bi * d_qk_all + h * d_qk;
  const T* ki = K + bi * d_qk_all + h * d_qk;
  const T* vi = V + bi * d_a + h * d_v;

  const int deg = ee_nbr_cnt[bi];
  const int* nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
  const int* u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  const std::size_t u_base = b * ee_upair_cap;

  // Self logit `ell_ii = dot(q_i, k_i)` (`b_ii = 0, c_ii = 1`)
  double ell_self = 0.0;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    ell_self += static_cast<double>(qi[r]) * static_cast<double>(ki[r]);
  }
  ell_self = fir_math::warp_sum<double>(ell_self);

  // Pass 1: max logit over `{i} U N_i` (cache first 32 neighbors in registers!)
  double max_loc = (lane == 0) ? ell_self : -INFINITY;
  int j_reg = -1;
  double ell_reg = -INFINITY;
  double c_reg = 0.0;

  for (int s = lane; s < deg; s += 32) {
    const int j = nbr_i[s];
    const int u_loc = u_map[s];
    const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
    double dot = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      dot += static_cast<double>(qi[r]) * static_cast<double>(kj[r]);
    }
    double bij = 0.0;
    double cij = 0.0;
    if (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap)) {
      const std::size_t ug = u_base + static_cast<std::size_t>(u_loc);
      bij = static_cast<double>(B_u[ug * B_stride + B_col0 + h]);
      cij = static_cast<double>(c_val_u[ug]);
    }
    const double ell = dot + bij;
    if (ell > max_loc) max_loc = ell;
    if (s < 32) {
      j_reg = j;
      ell_reg = ell;
      c_reg = cij;
    }
  }
  const double m_i = fir_math::warp_max<double>(max_loc);

  // Pass 2: denominator `Z_i = w_self + sum_s c_s exp(ell_s - m_i)`
  const double w_self = exp(ell_self - m_i);
  double z_loc = (lane == 0) ? w_self : 0.0;
  double e_reg = 0.0;
  double w_reg = 0.0;
  if (deg <= 32) {
    if (lane < deg) {
      e_reg = exp(ell_reg - m_i);
      w_reg = c_reg * e_reg;
      z_loc += w_reg;
    }
  } else {
    for (int s = lane; s < deg; s += 32) {
      double e_s = 0.0, w_s = 0.0;
      if (s < 32) {
        e_s = exp(ell_reg - m_i);
        w_s = c_reg * e_s;
        e_reg = e_s;
        w_reg = w_s;
      } else {
        const int j = nbr_i[s];
        const int u_loc = u_map[s];
        const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
        double dot = 0.0;
        for (std::size_t r = 0; r < d_qk; ++r) {
          dot += static_cast<double>(qi[r]) * static_cast<double>(kj[r]);
        }
        double bij = 0.0, cij = 0.0;
        if (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap)) {
          const std::size_t ug = u_base + static_cast<std::size_t>(u_loc);
          bij = static_cast<double>(B_u[ug * B_stride + B_col0 + h]);
          cij = static_cast<double>(c_val_u[ug]);
        }
        e_s = exp((dot + bij) - m_i);
        w_s = cij * e_s;
      }
      z_loc += w_s;
    }
  }
  const double inv_Z = 1.0 / fir_math::warp_sum<double>(z_loc);
  const double a_self = w_self * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr) {
    alpha_self_out[bi * H + h] = static_cast<T>(a_self);
  }

  // Pass 3: output `o_i[c]` + optional save `alpha_edge`, `edivz_edge`
  T* o_dst = O_out + bi * d_a + h * d_v;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const double init = a_self * static_cast<double>(vi[c]);
    o_dst[c] = accum_out ? static_cast<T>(static_cast<double>(o_dst[c]) + init)
                         : static_cast<T>(init);
  }

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double a_t = 0.0;
    double edivz_t = 0.0;
    if (s < deg) {
      if (s0 == 0) {
        j_t = j_reg;
        a_t = w_reg * inv_Z;
        edivz_t = e_reg * inv_Z;
      } else {
        j_t = nbr_i[s];
        const int u_loc = u_map[s];
        const T* kj = K + (b * ne + static_cast<std::size_t>(j_t)) * d_qk_all + h * d_qk;
        double dot = 0.0;
        for (std::size_t r = 0; r < d_qk; ++r) {
          dot += static_cast<double>(qi[r]) * static_cast<double>(kj[r]);
        }
        double bij = 0.0, cij = 0.0;
        if (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap)) {
          const std::size_t ug = u_base + static_cast<std::size_t>(u_loc);
          bij = static_cast<double>(B_u[ug * B_stride + B_col0 + h]);
          cij = static_cast<double>(c_val_u[ug]);
        }
        const double e_s = exp((dot + bij) - m_i);
        a_t = (cij * e_s) * inv_Z;
        edivz_t = e_s * inv_Z;
      }
      const std::size_t e_off = (bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h;
      if (alpha_edge_out != nullptr) alpha_edge_out[e_off] = static_cast<T>(a_t);
      if (edivz_edge_out != nullptr) edivz_edge_out[e_off] = static_cast<T>(edivz_t);
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double ac = __shfl_sync(fir_math::kFullMask, a_t, t);
      const T* vj = V + (b * ne + static_cast<std::size_t>(jc)) * d_a + h * d_v;
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        o_dst[c] = static_cast<T>(static_cast<double>(o_dst[c]) + ac * static_cast<double>(vj[c]));
      }
    }
  }
}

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
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0) return;
  const unsigned int grid = static_cast<unsigned int>((warps * 32 + 127) / 128);
  fir_attn_primal_fixed_cap_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, g.ee_nbr_cap, g.ee_upair_cap, B_stride, B_col0, accum_out,
      g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, Q, K, V, B_u, c_val_u, O_out, alpha_self_out,
      alpha_edge_out, edivz_edge_out);
}

/// Fixed-Cap Attention VJP Kernel A: computes `dQ` (scaled by `inv_sqrt_qk`), `dl_self`, `dl_edge`,
/// and accumulates `dB_u` and singularity-free `dc_u` (NO `1/c_ij`!).
template <typename T>
__global__ void fir_attn_vjp_q_fixed_cap_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t H,
                                                std::size_t d_qk,
                                                std::size_t d_v,
                                                std::size_t ee_nbr_cap,
                                                std::size_t ee_upair_cap,
                                                std::size_t B_stride,
                                                std::size_t B_col0,
                                                double inv_sqrt_qk,
                                                const int* __restrict__ ee_nbr_cnt,
                                                const int* __restrict__ ee_nbr_idx,
                                                const int* __restrict__ ee_nbr_to_upair,
                                                const T* __restrict__ K,
                                                const T* __restrict__ V,
                                                const T* __restrict__ dO,
                                                const T* __restrict__ alpha_self,
                                                const T* __restrict__ alpha_edge,
                                                const T* __restrict__ edivz_edge,
                                                T* __restrict__ dQ_out,
                                                T* __restrict__ dl_self_out,
                                                T* __restrict__ dl_edge_out,
                                                T* __restrict__ dB_u_acc,
                                                T* __restrict__ dc_u_acc) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * ne * H) return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const T* dOi = dO + bi * d_a + h * d_v;
  const T* vi = V + bi * d_a + h * d_v;
  const T* ki = K + bi * d_qk_all + h * d_qk;

  const int deg = ee_nbr_cnt[bi];
  const int* nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
  const int* u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  const std::size_t u_base = b * ee_upair_cap;

  const double a_self = static_cast<double>(alpha_self[bi * H + h]);
  double da_self = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    da_self += static_cast<double>(dOi[c]) * static_cast<double>(vi[c]);
  }
  da_self = fir_math::warp_sum<double>(da_self);

  // Pass 1: `mu_i = a_self * da_self + sum_s a_s * dot(dO_i, V_j)`
  double mu_loc = (lane == 0) ? (a_self * da_self) : 0.0;
  double da_reg = 0.0;
  double a_reg = 0.0;
  int j_reg = -1;
  for (int s = lane; s < deg; s += 32) {
    const int j = nbr_i[s];
    const T* vj = V + (b * ne + static_cast<std::size_t>(j)) * d_a + h * d_v;
    double da = 0.0;
    for (std::size_t c = 0; c < d_v; ++c) {
      da += static_cast<double>(dOi[c]) * static_cast<double>(vj[c]);
    }
    const double a_s =
        static_cast<double>(alpha_edge[(bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h]);
    mu_loc += a_s * da;
    if (s < 32) {
      da_reg = da;
      a_reg = a_s;
      j_reg = j;
    }
  }
  const double mu_i = fir_math::warp_sum<double>(mu_loc);
  const double dl_self = a_self * (da_self - mu_i);
  if (lane == 0) {
    dl_self_out[bi * H + h] = static_cast<T>(dl_self);
  }

  T* dq_dst = dQ_out + bi * d_qk_all + h * d_qk;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dq_dst[r] = static_cast<T>(dl_self * static_cast<double>(ki[r]));
  }

  // Pass 2: `dl_s`, `dB_u`, `dc_u`, `dQ`
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double dl_t = 0.0;
    if (s < deg) {
      double da = 0.0, a_s = 0.0;
      const std::size_t e_off = (bi * ee_nbr_cap + static_cast<std::size_t>(s)) * H + h;
      if (s0 == 0) {
        j_t = j_reg;
        da = da_reg;
        a_s = a_reg;
      } else {
        j_t = nbr_i[s];
        const T* vj = V + (b * ne + static_cast<std::size_t>(j_t)) * d_a + h * d_v;
        for (std::size_t c = 0; c < d_v; ++c) {
          da += static_cast<double>(dOi[c]) * static_cast<double>(vj[c]);
        }
        a_s = static_cast<double>(alpha_edge[e_off]);
      }
      const double diff = da - mu_i;
      dl_t = a_s * diff;
      dl_edge_out[e_off] = static_cast<T>(dl_t);

      const int u_loc = u_map[s];
      if (u_loc >= 0 && u_loc < static_cast<int>(ee_upair_cap)) {
        const std::size_t ug = u_base + static_cast<std::size_t>(u_loc);
        if (dB_u_acc != nullptr) {
          fir_math::atomic_add_t<T>(&dB_u_acc[ug * B_stride + B_col0 + h], static_cast<T>(dl_t));
        }
        if (dc_u_acc != nullptr && edivz_edge != nullptr) {
          const double edivz = static_cast<double>(edivz_edge[e_off]);
          fir_math::atomic_add_t<T>(&dc_u_acc[ug], static_cast<T>(edivz * diff));
        }
      }
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double dlc = __shfl_sync(fir_math::kFullMask, dl_t, t);
      const T* kj = K + (b * ne + static_cast<std::size_t>(jc)) * d_qk_all + h * d_qk;
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        dq_dst[r] =
            static_cast<T>(static_cast<double>(dq_dst[r]) + dlc * static_cast<double>(kj[r]));
      }
    }
  }

  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dq_dst[r] = static_cast<T>(static_cast<double>(dq_dst[r]) * inv_sqrt_qk);
  }
}

/// Fixed-Cap Attention VJP Kernel B (ZERO ATOMICS via `ee_nbr_rev_slot`!): computes `dK` and `dV`.
template <typename T>
__global__ void fir_attn_vjp_kv_fixed_cap_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t H,
                                                 std::size_t d_qk,
                                                 std::size_t d_v,
                                                 std::size_t ee_nbr_cap,
                                                 const int* __restrict__ ee_nbr_cnt,
                                                 const int* __restrict__ ee_nbr_idx,
                                                 const int* __restrict__ ee_nbr_rev_slot,
                                                 const T* __restrict__ Q,
                                                 const T* __restrict__ dO,
                                                 const T* __restrict__ alpha_self,
                                                 const T* __restrict__ alpha_edge,
                                                 const T* __restrict__ dl_self,
                                                 const T* __restrict__ dl_edge,
                                                 T* __restrict__ dK_out,
                                                 T* __restrict__ dV_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * ne * H) return;

  const std::size_t h = warp_id % H;
  const std::size_t bj = warp_id / H;
  const std::size_t b = bj / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const double dls = static_cast<double>(dl_self[bj * H + h]);
  const double als = static_cast<double>(alpha_self[bj * H + h]);

  const T* qj = Q + bj * d_qk_all + h * d_qk;
  const T* dOj = dO + bj * d_a + h * d_v;
  T* dk_dst = dK_out + bj * d_qk_all + h * d_qk;
  T* dv_dst = dV_out + bj * d_a + h * d_v;

  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dk_dst[r] = static_cast<T>(dls * static_cast<double>(qj[r]));
  }
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    dv_dst[c] = static_cast<T>(als * static_cast<double>(dOj[c]));
  }

  const int deg = ee_nbr_cnt[bj];
  const int* nbr_j = (ee_nbr_cap > 0) ? (ee_nbr_idx + bj * ee_nbr_cap) : nullptr;
  const int* rev_j = (ee_nbr_cap > 0) ? (ee_nbr_rev_slot + bj * ee_nbr_cap) : nullptr;

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int i_t = -1;
    double dl_t = 0.0;
    double al_t = 0.0;
    if (s < deg) {
      const int i = nbr_j[s];
      const int s_rev = rev_j[s];
      if (s_rev >= 0 && s_rev < static_cast<int>(ee_nbr_cap)) {
        i_t = i;
        const std::size_t e_rev =
            ((b * ne + static_cast<std::size_t>(i)) * ee_nbr_cap + static_cast<std::size_t>(s_rev)) *
                H +
            h;
        dl_t = static_cast<double>(dl_edge[e_rev]);
        al_t = static_cast<double>(alpha_edge[e_rev]);
      }
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int ic = __shfl_sync(fir_math::kFullMask, i_t, t);
      const double dlc = __shfl_sync(fir_math::kFullMask, dl_t, t);
      const double alc = __shfl_sync(fir_math::kFullMask, al_t, t);
      if (ic < 0) continue;
      const std::size_t bi = b * ne + static_cast<std::size_t>(ic);
      const T* qi = Q + bi * d_qk_all + h * d_qk;
      const T* dOi = dO + bi * d_a + h * d_v;
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        dk_dst[r] =
            static_cast<T>(static_cast<double>(dk_dst[r]) + dlc * static_cast<double>(qi[r]));
      }
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        dv_dst[c] =
            static_cast<T>(static_cast<double>(dv_dst[c]) + alc * static_cast<double>(dOi[c]));
      }
    }
  }
}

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
                                          T* dc_u_acc) {
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0) return;
  DeviceArenaScope scope(arena);
  T* dl_self = arena.alloc<T>(g.B_c * g.ne * H);
  T* dl_edge = (g.ee_nbr_cap > 0) ? arena.alloc<T>(g.B_c * g.ne * g.ee_nbr_cap * H) : nullptr;
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(d_qk));
  const unsigned int grid = static_cast<unsigned int>((warps * 32 + 127) / 128);

  fir_attn_vjp_q_fixed_cap_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, g.ee_nbr_cap, g.ee_upair_cap, B_stride, B_col0, inv_sqrt_qk,
      g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, K, V, dO, alpha_self, alpha_edge, edivz_edge,
      dQ_out, dl_self, dl_edge, dB_u_acc, dc_u_acc);
  fir_attn_vjp_kv_fixed_cap_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, g.ee_nbr_cap, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_rev_slot, Q,
      dO, alpha_self, alpha_edge, dl_self, dl_edge, dK_out, dV_out);
}

// =============================================================================
// 4. Exact-CSR Self-Anchored Cutoff-Weighted Sparse Attention (Primal & VJP + KFAC)
// =============================================================================

template <typename T>
__global__ void fir_attn_primal_csr_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t H,
                                           std::size_t d_qk,
                                           std::size_t d_v,
                                           std::size_t B_stride,
                                           std::size_t B_col0,
                                           bool accum_out,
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
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * ne * H) return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const T* qi = Q + bi * d_qk_all + h * d_qk;
  const T* ki = K + bi * d_qk_all + h * d_qk;
  const T* vi = V + bi * d_a + h * d_v;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const int deg = static_cast<int>(p1 - p0);

  double ell_self = 0.0;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    ell_self += static_cast<double>(qi[r]) * static_cast<double>(ki[r]);
  }
  ell_self = fir_math::warp_sum<double>(ell_self);

  double max_loc = (lane == 0) ? ell_self : -INFINITY;
  int j_reg = -1;
  double ell_reg = -INFINITY;
  double c_reg = 0.0;

  for (int s = lane; s < deg; s += 32) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const int j = ee_col_idx[p];
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
    double dot = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      dot += static_cast<double>(qi[r]) * static_cast<double>(kj[r]);
    }
    const double bij = static_cast<double>(B_u[u * B_stride + B_col0 + h]);
    const double cij = static_cast<double>(c_val_u[u]);
    const double ell = dot + bij;
    if (ell > max_loc) max_loc = ell;
    if (s < 32) {
      j_reg = j;
      ell_reg = ell;
      c_reg = cij;
    }
  }
  const double m_i = fir_math::warp_max<double>(max_loc);

  const double w_self = exp(ell_self - m_i);
  double z_loc = (lane == 0) ? w_self : 0.0;
  double e_reg = 0.0;
  double w_reg = 0.0;
  if (deg <= 32) {
    if (lane < deg) {
      e_reg = exp(ell_reg - m_i);
      w_reg = c_reg * e_reg;
      z_loc += w_reg;
    }
  } else {
    for (int s = lane; s < deg; s += 32) {
      double e_s = 0.0, w_s = 0.0;
      if (s < 32) {
        e_s = exp(ell_reg - m_i);
        w_s = c_reg * e_s;
        e_reg = e_s;
        w_reg = w_s;
      } else {
        const std::size_t p = p0 + static_cast<std::size_t>(s);
        const int j = ee_col_idx[p];
        const std::size_t u = ee_edge_to_upair[p];
        const T* kj = K + (b * ne + static_cast<std::size_t>(j)) * d_qk_all + h * d_qk;
        double dot = 0.0;
        for (std::size_t r = 0; r < d_qk; ++r) {
          dot += static_cast<double>(qi[r]) * static_cast<double>(kj[r]);
        }
        const double bij = static_cast<double>(B_u[u * B_stride + B_col0 + h]);
        const double cij = static_cast<double>(c_val_u[u]);
        e_s = exp((dot + bij) - m_i);
        w_s = cij * e_s;
      }
      z_loc += w_s;
    }
  }
  const double inv_Z = 1.0 / fir_math::warp_sum<double>(z_loc);
  const double a_self = w_self * inv_Z;
  if (lane == 0 && alpha_self_out != nullptr) {
    alpha_self_out[bi * H + h] = static_cast<T>(a_self);
  }

  T* o_dst = O_out + bi * d_a + h * d_v;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const double init = a_self * static_cast<double>(vi[c]);
    o_dst[c] = accum_out ? static_cast<T>(static_cast<double>(o_dst[c]) + init)
                         : static_cast<T>(init);
  }

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double a_t = 0.0;
    double edivz_t = 0.0;
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      if (s0 == 0) {
        j_t = j_reg;
        a_t = w_reg * inv_Z;
        edivz_t = e_reg * inv_Z;
      } else {
        j_t = ee_col_idx[p];
        const std::size_t u = ee_edge_to_upair[p];
        const T* kj = K + (b * ne + static_cast<std::size_t>(j_t)) * d_qk_all + h * d_qk;
        double dot = 0.0;
        for (std::size_t r = 0; r < d_qk; ++r) {
          dot += static_cast<double>(qi[r]) * static_cast<double>(kj[r]);
        }
        const double bij = static_cast<double>(B_u[u * B_stride + B_col0 + h]);
        const double cij = static_cast<double>(c_val_u[u]);
        const double e_s = exp((dot + bij) - m_i);
        a_t = (cij * e_s) * inv_Z;
        edivz_t = e_s * inv_Z;
      }
      if (alpha_edge_out != nullptr) alpha_edge_out[p * H + h] = static_cast<T>(a_t);
      if (edivz_edge_out != nullptr) edivz_edge_out[p * H + h] = static_cast<T>(edivz_t);
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double ac = __shfl_sync(fir_math::kFullMask, a_t, t);
      const T* vj = V + (b * ne + static_cast<std::size_t>(jc)) * d_a + h * d_v;
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        o_dst[c] = static_cast<T>(static_cast<double>(o_dst[c]) + ac * static_cast<double>(vj[c]));
      }
    }
  }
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
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0) return;
  const unsigned int grid = static_cast<unsigned int>((warps * 32 + 127) / 128);
  fir_attn_primal_csr_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, accum_out, g.ee_row_ptr, g.ee_col_idx,
      g.ee_edge_to_upair, Q, K, V, B_u, c_val_u, O_out, alpha_self_out, alpha_edge_out,
      edivz_edge_out);
}

/// Exact-CSR Attention VJP Kernel A: computes `dQ` (scaled by `inv_sqrt_qk`), `dl_self`,
/// `dB_dir [E_dir_total, H]`, and optional `dB_u_acc` / singularity-free `dc_u_acc` (`val_grad`).
template <typename T>
__global__ void fir_attn_vjp_q_csr_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t H,
                                          std::size_t d_qk,
                                          std::size_t d_v,
                                          std::size_t B_stride,
                                          std::size_t B_col0,
                                          double inv_sqrt_qk,
                                          const std::size_t* __restrict__ ee_row_ptr,
                                          const int* __restrict__ ee_col_idx,
                                          const std::size_t* __restrict__ ee_edge_to_upair,
                                          const T* __restrict__ K,
                                          const T* __restrict__ V,
                                          const T* __restrict__ dO,
                                          const T* __restrict__ alpha_self,
                                          const T* __restrict__ alpha_edge,
                                          const T* __restrict__ edivz_edge,
                                          T* __restrict__ dQ_out,
                                          T* __restrict__ dl_self_out,
                                          T* __restrict__ dB_dir_out,
                                          T* __restrict__ dB_u_acc,
                                          T* __restrict__ dc_u_acc) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * ne * H) return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const T* dOi = dO + bi * d_a + h * d_v;
  const T* vi = V + bi * d_a + h * d_v;
  const T* ki = K + bi * d_qk_all + h * d_qk;

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const int deg = static_cast<int>(p1 - p0);

  const double a_self = static_cast<double>(alpha_self[bi * H + h]);
  double da_self = 0.0;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    da_self += static_cast<double>(dOi[c]) * static_cast<double>(vi[c]);
  }
  da_self = fir_math::warp_sum<double>(da_self);

  double mu_loc = (lane == 0) ? (a_self * da_self) : 0.0;
  double da_reg = 0.0, a_reg = 0.0;
  int j_reg = -1;
  for (int s = lane; s < deg; s += 32) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const int j = ee_col_idx[p];
    const T* vj = V + (b * ne + static_cast<std::size_t>(j)) * d_a + h * d_v;
    double da = 0.0;
    for (std::size_t c = 0; c < d_v; ++c) {
      da += static_cast<double>(dOi[c]) * static_cast<double>(vj[c]);
    }
    const double a_s = static_cast<double>(alpha_edge[p * H + h]);
    mu_loc += a_s * da;
    if (s < 32) {
      da_reg = da;
      a_reg = a_s;
      j_reg = j;
    }
  }
  const double mu_i = fir_math::warp_sum<double>(mu_loc);
  const double dl_self = a_self * (da_self - mu_i);
  if (lane == 0) {
    dl_self_out[bi * H + h] = static_cast<T>(dl_self);
  }

  T* dq_dst = dQ_out + bi * d_qk_all + h * d_qk;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dq_dst[r] = static_cast<T>(dl_self * static_cast<double>(ki[r]));
  }

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double dl_t = 0.0;
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      double da = 0.0, a_s = 0.0;
      if (s0 == 0) {
        j_t = j_reg;
        da = da_reg;
        a_s = a_reg;
      } else {
        j_t = ee_col_idx[p];
        const T* vj = V + (b * ne + static_cast<std::size_t>(j_t)) * d_a + h * d_v;
        for (std::size_t c = 0; c < d_v; ++c) {
          da += static_cast<double>(dOi[c]) * static_cast<double>(vj[c]);
        }
        a_s = static_cast<double>(alpha_edge[p * H + h]);
      }
      const double diff = da - mu_i;
      dl_t = a_s * diff;
      dB_dir_out[p * H + h] = static_cast<T>(dl_t);

      if (dB_u_acc != nullptr || (dc_u_acc != nullptr && edivz_edge != nullptr)) {
        const std::size_t u = ee_edge_to_upair[p];
        if (dB_u_acc != nullptr) {
          fir_math::atomic_add_t<T>(&dB_u_acc[u * B_stride + B_col0 + h], static_cast<T>(dl_t));
        }
        if (dc_u_acc != nullptr && edivz_edge != nullptr) {
          const double edivz = static_cast<double>(edivz_edge[p * H + h]);
          fir_math::atomic_add_t<T>(&dc_u_acc[u], static_cast<T>(edivz * diff));
        }
      }
    }

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double dlc = __shfl_sync(fir_math::kFullMask, dl_t, t);
      const T* kj = K + (b * ne + static_cast<std::size_t>(jc)) * d_qk_all + h * d_qk;
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        dq_dst[r] =
            static_cast<T>(static_cast<double>(dq_dst[r]) + dlc * static_cast<double>(kj[r]));
      }
    }
  }

  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dq_dst[r] = static_cast<T>(static_cast<double>(dq_dst[r]) * inv_sqrt_qk);
  }
}

/// Exact-CSR Attention VJP Kernel B (ZERO ATOMICS via `ee_rev_edge`!): computes `dK` and `dV`.
template <typename T>
__global__ void fir_attn_vjp_kv_csr_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t H,
                                           std::size_t d_qk,
                                           std::size_t d_v,
                                           const std::size_t* __restrict__ ee_row_ptr,
                                           const int* __restrict__ ee_col_idx,
                                           const std::size_t* __restrict__ ee_rev_edge,
                                           const T* __restrict__ Q,
                                           const T* __restrict__ dO,
                                           const T* __restrict__ alpha_self,
                                           const T* __restrict__ alpha_edge,
                                           const T* __restrict__ dl_self,
                                           const T* __restrict__ dB_dir,
                                           T* __restrict__ dK_out,
                                           T* __restrict__ dV_out) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * ne * H) return;

  const std::size_t h = warp_id % H;
  const std::size_t bj = warp_id / H;
  const std::size_t b = bj / ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;

  const double dls = static_cast<double>(dl_self[bj * H + h]);
  const double als = static_cast<double>(alpha_self[bj * H + h]);

  const T* qj = Q + bj * d_qk_all + h * d_qk;
  const T* dOj = dO + bj * d_a + h * d_v;
  T* dk_dst = dK_out + bj * d_qk_all + h * d_qk;
  T* dv_dst = dV_out + bj * d_a + h * d_v;

  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    dk_dst[r] = static_cast<T>(dls * static_cast<double>(qj[r]));
  }
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    dv_dst[c] = static_cast<T>(als * static_cast<double>(dOj[c]));
  }

  const std::size_t p0 = ee_row_ptr[bj];
  const std::size_t p1 = ee_row_ptr[bj + 1];
  const int deg = static_cast<int>(p1 - p0);

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int i_t = -1;
    double dl_t = 0.0;
    double al_t = 0.0;
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      i_t = ee_col_idx[p];
      const std::size_t p_rev = ee_rev_edge[p];
      dl_t = static_cast<double>(dB_dir[p_rev * H + h]);
      al_t = static_cast<double>(alpha_edge[p_rev * H + h]);
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int ic = __shfl_sync(fir_math::kFullMask, i_t, t);
      const double dlc = __shfl_sync(fir_math::kFullMask, dl_t, t);
      const double alc = __shfl_sync(fir_math::kFullMask, al_t, t);
      const std::size_t bi = b * ne + static_cast<std::size_t>(ic);
      const T* qi = Q + bi * d_qk_all + h * d_qk;
      const T* dOi = dO + bi * d_a + h * d_v;
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        dk_dst[r] =
            static_cast<T>(static_cast<double>(dk_dst[r]) + dlc * static_cast<double>(qi[r]));
      }
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        dv_dst[c] =
            static_cast<T>(static_cast<double>(dv_dst[c]) + alc * static_cast<double>(dOi[c]));
      }
    }
  }
}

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
                                    T* dc_u_acc = nullptr) {
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0) return;
  DeviceArenaScope scope(arena);
  T* dl_self = arena.alloc<T>(g.B_c * g.ne * H);
  T* dB_dir_tmp =
      (dB_dir_out == nullptr && g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : dB_dir_out;
  const double inv_sqrt_qk = 1.0 / std::sqrt(static_cast<double>(d_qk));
  const unsigned int grid = static_cast<unsigned int>((warps * 32 + 127) / 128);

  fir_attn_vjp_q_csr_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, inv_sqrt_qk, g.ee_row_ptr, g.ee_col_idx,
      g.ee_edge_to_upair, K, V, dO, alpha_self, alpha_edge, edivz_edge, dQ_out, dl_self, dB_dir_tmp,
      dB_u_acc, dc_u_acc);
  fir_attn_vjp_kv_csr_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, Q, dO, alpha_self,
      alpha_edge, dl_self, dB_dir_tmp, dK_out, dV_out);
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
  if (idx >= E_u_total * H) return;
  const std::size_t h = idx % H;
  const std::size_t u = idx / H;
  const std::size_t p_fwd = ee_upair_to_fwd[u];
  const std::size_t p_rev = ee_rev_edge[p_fwd];
  const T s = dB_dir[p_fwd * H + h] + dB_dir[p_rev * H + h];
  if (dB_sym_u_out != nullptr) dB_sym_u_out[idx] = s;
  if (dB_sym_u_w_out != nullptr) {
    const T wb = (walker_weights != nullptr) ? walker_weights[ee_upair_w[u]] : T(1);
    dB_sym_u_w_out[idx] = wb * s;
  }
}

template <typename T>
__global__ void add_matrix_inplace_kernel(std::size_t n,
                                          const T* __restrict__ src,
                                          T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}

/// Zero-atomic segmented per-walker `spring_dO` for `pair_w` (`[32, H]`), using contiguous
/// walker slices `[ee_u_row_ptr[b*ne], ee_u_row_ptr[(b+1)*ne])`!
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
  if (idx >= B_c * wh) return;
  const std::size_t b = idx / wh;
  const std::size_t mh = idx % wh;
  const std::size_t m = mh / H;
  const std::size_t h = mh % H;

  const std::size_t u0 = ee_u_row_ptr[b * ne];
  const std::size_t u1 = ee_u_row_ptr[(b + 1) * ne];
  double acc = 0.0;
  for (std::size_t u = u0; u < u1; ++u) {
    acc += static_cast<double>(pair_f_u[u * fir_math::kPairFeatDim + m]) *
           static_cast<double>(dB_sym_u[u * H + h]);
  }
  spring_dO.row_ptr(b)[off_w + mh] = static_cast<T>(acc);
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
  if (g.E_u_total == 0) return;  // Spec §7.2: 0 active edges -> zero gradient, zero KFAC!

  // 1. Exact bit-consistent sparse KFAC (`A`: `2/(B_total*M_rep) * P_u^T P_u`,
  //    `G`: `2/(B_total*M_rep) * dB_dir^T dB_dir`).
  if (kfac_stats != nullptr && B_total > 0 && pw_ref.blk_idx < kfac_stats->num_blocks() &&
      (*kfac_stats)[pw_ref.blk_idx].has_kronecker()) {
    auto& kp = (*kfac_stats)[pw_ref.blk_idx].kron[0];
    const T scale = static_cast<T>(2.0 / static_cast<double>(B_total * m_rep_ee));
    if (pair_f_gram_precomp != nullptr) {
      const std::size_t a_sz = fir_math::kPairFeatDim * fir_math::kPairFeatDim;
      add_matrix_inplace_kernel<T>
          <<<static_cast<unsigned int>((a_sz + 255) / 256), 256, 0, ctx.stream()>>>(
              a_sz, pair_f_gram_precomp, kp.A_view().data());
    } else {
      ConstDeviceMatrixView<T> Pu(pair_f_u, g.E_u_total, fir_math::kPairFeatDim);
      blas::gemm<T>(ctx, Pu, Pu, kp.A_view(), scale, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }
    ConstDeviceMatrixView<T> dBd(dB_dir, g.E_dir_total, H);
    blas::gemm<T>(ctx, dBd, dBd, kp.G_view(), scale, T(1), blas::Transpose::kTrans,
                  blas::Transpose::kNoTrans);
  }

  const bool need_grad = (eff_grad_acc != nullptr);
  const bool need_spring = !spring_buf.empty();
  if (!need_grad && !need_spring) return;

  DeviceArenaScope scope(arena);
  T* dB_sym_u = arena.alloc<T>(g.E_u_alloc * H);
  const bool need_sep_w = need_grad && (linear_walker_weights != nullptr);
  T* dB_sym_u_w = need_sep_w ? arena.alloc<T>(g.E_u_alloc * H) : nullptr;

  symmetrize_db_dir_to_upair_kernel<T>
      <<<static_cast<unsigned int>((g.E_u_total * H + 255) / 256), 256, 0, ctx.stream()>>>(
          g.E_u_total, H, g.ee_upair_to_fwd, g.ee_rev_edge, g.ee_upair_w, dB_dir,
          linear_walker_weights, dB_sym_u, dB_sym_u_w);

  if (need_spring) {
    const std::size_t tot = g.B_c * fir_math::kPairFeatDim * H;
    pair_w_spring_O_segmented_kernel<T>
        <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
            g.B_c, g.ne, H, pw_ref.off_w, g.ee_u_row_ptr, pair_f_u, dB_sym_u, spring_buf);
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
  if (up >= B_c * upair_cap) return;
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

  double acc = 0.0;
  if (dc_u != nullptr) {
    T g = T(0), g1 = T(0), g2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, cutoff, g, g1, g2);
    acc += static_cast<double>(dc_u[up]) * static_cast<double>(g1);
  }
  if (d_pair_f_u != nullptr && pair_d1_u != nullptr) {
    const std::size_t off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
    const T* df = d_pair_f_u + up * fir_math::kPairFeatDim + off;
    const T* d1 = pair_d1_u + up * fir_math::kNumRbfPerSpin;
    for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
      acc += static_cast<double>(df[k]) * static_cast<double>(d1[k]);
    }
  }
  d_u_scalar_out[up] = static_cast<T>(acc);
}

/// Zero-atomic per-electron coordinate gradient gather from `d_u_scalar` on Fixed-Cap e-e graph!
template <typename T>
__global__ void accum_ee_pair_coord_grad_fixed_cap_kernel(
    std::size_t B_c,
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
  if (bi >= B_c * ne) return;
  const std::size_t b = bi / ne;
  const int deg = ee_nbr_cnt[bi];
  const int* nbr_i = (ee_nbr_cap > 0) ? (ee_nbr_idx + bi * ee_nbr_cap) : nullptr;
  const int* u_map = (ee_nbr_cap > 0) ? (ee_nbr_to_upair + bi * ee_nbr_cap) : nullptr;
  const T* ri = d_R + bi * 3;

  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  for (int s = 0; s < deg; ++s) {
    const int u_loc = u_map[s];
    if (u_loc < 0 || u_loc >= static_cast<int>(ee_upair_cap)) continue;
    const double du_sc = static_cast<double>(d_u_scalar[b * ee_upair_cap + static_cast<std::size_t>(u_loc)]);
    const int j = nbr_i[s];
    const T* rj = d_R + (b * ne + static_cast<std::size_t>(j)) * 3;
    const double dx = static_cast<double>(ri[0]) - static_cast<double>(rj[0]);
    const double dy = static_cast<double>(ri[1]) - static_cast<double>(rj[1]);
    const double dz = static_cast<double>(ri[2]) - static_cast<double>(rj[2]);
    if (!d_metric) {
      g0 += 2.0 * du_sc * dx;
      g1 += 2.0 * du_sc * dy;
      g2 += 2.0 * du_sc * dz;
    } else {
      const T* Li = d_metric + bi * 9;
      g0 += 2.0 * du_sc * (dx * static_cast<double>(Li[0]) + dy * static_cast<double>(Li[3]) +
                           dz * static_cast<double>(Li[6]));
      g1 += 2.0 * du_sc * (dx * static_cast<double>(Li[1]) + dy * static_cast<double>(Li[4]) +
                           dz * static_cast<double>(Li[7]));
      g2 += 2.0 * du_sc * (dx * static_cast<double>(Li[2]) + dy * static_cast<double>(Li[5]) +
                           dz * static_cast<double>(Li[8]));
    }
  }
  grad_r_acc[bi * 3 + 0] += static_cast<T>(g0);
  grad_r_acc[bi * 3 + 1] += static_cast<T>(g1);
  grad_r_acc[bi * 3 + 2] += static_cast<T>(g2);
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
  if (u >= E_u_total) return;

  const std::size_t b = static_cast<std::size_t>(upair_w[u]);
  const std::uint32_t ab = upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
  const T u_sq = vx * vx + vy * vy + vz * vz;

  double acc = 0.0;
  if (dc_u != nullptr) {
    T g = T(0), g1 = T(0), g2 = T(0);
    fir_math::eval_p4_cutoff_u<T>(u_sq, cutoff, g, g1, g2);
    acc += static_cast<double>(dc_u[u]) * static_cast<double>(g1);
  }
  if (d_pair_f_u != nullptr && pair_d1_u != nullptr) {
    const std::size_t off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
    const T* df = d_pair_f_u + u * fir_math::kPairFeatDim + off;
    const T* d1 = pair_d1_u + u * fir_math::kNumRbfPerSpin;
    for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
      acc += static_cast<double>(df[k]) * static_cast<double>(d1[k]);
    }
  }
  d_u_scalar_out[u] = static_cast<T>(acc);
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
  if (bi >= B_c * ne) return;
  const std::size_t b = bi / ne;
  const std::size_t p0 = row_ptr[bi];
  const std::size_t p1 = row_ptr[bi + 1];
  const T* ri = d_R + bi * 3;

  double g0 = 0.0, g1 = 0.0, g2 = 0.0;
  for (std::size_t p = p0; p < p1; ++p) {
    const double du_sc = static_cast<double>(d_u_scalar[edge_to_upair[p]]);
    const int j = col_idx[p];
    const T* rj = d_R + (b * ne + static_cast<std::size_t>(j)) * 3;
    const double dx = static_cast<double>(ri[0]) - static_cast<double>(rj[0]);
    const double dy = static_cast<double>(ri[1]) - static_cast<double>(rj[1]);
    const double dz = static_cast<double>(ri[2]) - static_cast<double>(rj[2]);
    if (!d_metric) {
      g0 += 2.0 * du_sc * dx;
      g1 += 2.0 * du_sc * dy;
      g2 += 2.0 * du_sc * dz;
    } else {
      const T* Li = d_metric + bi * 9;
      g0 += 2.0 * du_sc * (dx * static_cast<double>(Li[0]) + dy * static_cast<double>(Li[3]) +
                           dz * static_cast<double>(Li[6]));
      g1 += 2.0 * du_sc * (dx * static_cast<double>(Li[1]) + dy * static_cast<double>(Li[4]) +
                           dz * static_cast<double>(Li[7]));
      g2 += 2.0 * du_sc * (dx * static_cast<double>(Li[2]) + dy * static_cast<double>(Li[5]) +
                           dz * static_cast<double>(Li[8]));
    }
  }
  grad_r_acc[bi * 3 + 0] += static_cast<T>(g0);
  grad_r_acc[bi * 3 + 1] += static_cast<T>(g1);
  grad_r_acc[bi * 3 + 2] += static_cast<T>(g2);
}

// =============================================================================
// 7. Exact Singularity-Free Quotient-Rule Forward-Laplacian Attention Kernels
// =============================================================================

/// Specialization 1 (`attn_l0`, `O(H(N+E)(d_qk + d_v))`, zero `n_nb`-sized SMEM, NO `1/c_ij`!).
template <typename T>
__global__ void fir_attn_l0_jet_csr_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t H,
                                           std::size_t d_qk,
                                           std::size_t d_v,
                                           std::size_t B_stride,
                                           std::size_t B_col0,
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
                                           T* __restrict__ out_jac) {
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * H) return;

  const std::size_t h = warp_id % H;
  const std::size_t bi = warp_id / H;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t d_qk_all = H * d_qk;
  const std::size_t d_a = H * d_v;
  const std::size_t q_off = i * d_qk_all + h * d_qk;
  const std::size_t v_off = i * d_a + h * d_v;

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

  // Self-edge (`j = i`) logit & derivatives (warp-reduced across `r < d_qk`):
  double ell_ii = 0.0, dqi_0 = 0.0, dqi_1 = 0.0, dqi_2 = 0.0;
  double dki_0 = 0.0, dki_1 = 0.0, dki_2 = 0.0;
  double lap_l_ii = 0.0;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    const double qv = static_cast<double>(qi_v[r]);
    const double q0 = static_cast<double>(qi_g0[r]);
    const double q1 = static_cast<double>(qi_g1[r]);
    const double q2 = static_cast<double>(qi_g2[r]);
    const double ql = static_cast<double>(qi_l[r]);
    const double kv = static_cast<double>(ki_v[r]);
    const double k0 = static_cast<double>(ki_g0[r]);
    const double k1 = static_cast<double>(ki_g1[r]);
    const double k2 = static_cast<double>(ki_g2[r]);
    const double kl = static_cast<double>(ki_l[r]);
    ell_ii += qv * kv;
    dqi_0 += q0 * kv;
    dqi_1 += q1 * kv;
    dqi_2 += q2 * kv;
    dki_0 += qv * k0;
    dki_1 += qv * k1;
    dki_2 += qv * k2;
    lap_l_ii += ql * kv + qv * kl + 2.0 * (q0 * k0 + q1 * k1 + q2 * k2);
  }
  ell_ii = fir_math::warp_sum<double>(ell_ii);
  const double dl_ii_0 = fir_math::warp_sum<double>(dqi_0 + dki_0);
  const double dl_ii_1 = fir_math::warp_sum<double>(dqi_1 + dki_1);
  const double dl_ii_2 = fir_math::warp_sum<double>(dqi_2 + dki_2);
  lap_l_ii = fir_math::warp_sum<double>(lap_l_ii);
  const double gl2_ii = dl_ii_0 * dl_ii_0 + dl_ii_1 * dl_ii_1 + dl_ii_2 * dl_ii_2;

  // Pass 1: max logit `m_i`
  double max_loc = (lane == 0) ? ell_ii : -INFINITY;
  for (int s = lane; s < deg; s += 32) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    double dot = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
    }
    const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
    const double ell = dot + bv;
    if (ell > max_loc) max_loc = ell;
  }
  const double m_i = fir_math::warp_max<double>(max_loc);

  // Pass 2: denominator `Z_i` and primal output `o_i` (written to `out_val`)
  const double w_ii = exp(ell_ii - m_i);
  double z_loc = (lane == 0) ? w_ii : 0.0;
  for (int s = lane; s < deg; s += 32) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    double dot = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
    }
    const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
    const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
    z_loc += cv * exp((dot + bv) - m_i);
  }
  const double inv_Z = 1.0 / fir_math::warp_sum<double>(z_loc);
  const double a_ii = w_ii * inv_Z;

  T* ov_dst = out_val + bi * d_a + h * d_v;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    ov_dst[c] = static_cast<T>(a_ii * static_cast<double>(vi_v[c]));
  }
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double a_t = 0.0;
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_t = ee_col_idx[p];
      const std::size_t u = ee_edge_to_upair[p];
      const T* kj_v = K_5p.val_ptr(b) + static_cast<std::size_t>(j_t) * d_qk_all + h * d_qk;
      double dot = 0.0;
      for (std::size_t r = 0; r < d_qk; ++r) {
        dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
      }
      const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
      const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
      a_t = (cv * exp((dot + bv) - m_i)) * inv_Z;
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double ac = __shfl_sync(fir_math::kFullMask, a_t, t);
      const T* vj_v = V_5p.val_ptr(b) + static_cast<std::size_t>(jc) * d_a + h * d_v;
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        ov_dst[c] =
            static_cast<T>(static_cast<double>(ov_dst[c]) + ac * static_cast<double>(vj_v[c]));
      }
    }
  }
  __syncwarp();

  // Pass 3: Quotient-rule Jacobians (`do_self` in `out_jac[bi]`, `do_e` in `out_jac[bn + p]`)
  // and Laplacian (`L_N - nb_cross` accumulated in `out_lap[bi]`)!
  double gZ_self_0 = a_ii * dl_ii_0;
  double gZ_self_1 = a_ii * dl_ii_1;
  double gZ_self_2 = a_ii * dl_ii_2;
  const double lw_ii_div_z = a_ii * (lap_l_ii + gl2_ii);
  double L_Z = lw_ii_div_z;

  T* ol_dst = out_lap + bi * d_a + h * d_v;
  T* dself_0 = out_jac + (bi * 3 + 0) * d_a + h * d_v;
  T* dself_1 = out_jac + (bi * 3 + 1) * d_a + h * d_v;
  T* dself_2 = out_jac + (bi * 3 + 2) * d_a + h * d_v;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const double oc = static_cast<double>(ov_dst[c]);
    const double vc = static_cast<double>(vi_v[c]);
    const double dv0 = static_cast<double>(vi_g0[c]);
    const double dv1 = static_cast<double>(vi_g1[c]);
    const double dv2 = static_cast<double>(vi_g2[c]);
    const double lv = static_cast<double>(vi_l[c]);
    const double dvc = vc - oc;
    dself_0[c] = static_cast<T>(gZ_self_0 * dvc + a_ii * dv0);
    dself_1[c] = static_cast<T>(gZ_self_1 * dvc + a_ii * dv1);
    dself_2[c] = static_cast<T>(gZ_self_2 * dvc + a_ii * dv2);
    ol_dst[c] = static_cast<T>(lw_ii_div_z * vc +
                               2.0 * (gZ_self_0 * dv0 + gZ_self_1 * dv1 + gZ_self_2 * dv2) +
                               a_ii * lv);
  }

  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double a_t = 0.0;
    double dwi_z_0 = 0.0, dwi_z_1 = 0.0, dwi_z_2 = 0.0;
    double gZe_0 = 0.0, gZe_1 = 0.0, gZe_2 = 0.0;
    double lw_z_t = 0.0;

    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_t = ee_col_idx[p];
      const std::size_t j = static_cast<std::size_t>(j_t);
      const std::size_t u = ee_edge_to_upair[p];
      const bool swap_ab = (i > j);
      const std::size_t off_i = swap_ab ? 4 : 1;
      const std::size_t off_j = swap_ab ? 1 : 4;

      const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
      const T* kj_g0 = K_5p.grad_ptr(b, 0) + j * d_qk_all + h * d_qk;
      const T* kj_g1 = K_5p.grad_ptr(b, 1) + j * d_qk_all + h * d_qk;
      const T* kj_g2 = K_5p.grad_ptr(b, 2) + j * d_qk_all + h * d_qk;
      const T* kj_l = K_5p.lap_ptr(b) + j * d_qk_all + h * d_qk;

      double ell = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
      double dq0 = static_cast<double>(b_8p_u[(u * 8 + off_i + 0) * B_stride + B_col0 + h]);
      double dq1 = static_cast<double>(b_8p_u[(u * 8 + off_i + 1) * B_stride + B_col0 + h]);
      double dq2 = static_cast<double>(b_8p_u[(u * 8 + off_i + 2) * B_stride + B_col0 + h]);
      double dk0 = static_cast<double>(b_8p_u[(u * 8 + off_j + 0) * B_stride + B_col0 + h]);
      double dk1 = static_cast<double>(b_8p_u[(u * 8 + off_j + 1) * B_stride + B_col0 + h]);
      double dk2 = static_cast<double>(b_8p_u[(u * 8 + off_j + 2) * B_stride + B_col0 + h]);
      double lap_l = static_cast<double>(b_8p_u[(u * 8 + 7) * B_stride + B_col0 + h]);

      for (std::size_t r = 0; r < d_qk; ++r) {
        const double qv = static_cast<double>(qi_v[r]);
        const double kv = static_cast<double>(kj_v[r]);
        ell += qv * kv;
        dq0 += static_cast<double>(qi_g0[r]) * kv;
        dq1 += static_cast<double>(qi_g1[r]) * kv;
        dq2 += static_cast<double>(qi_g2[r]) * kv;
        dk0 += qv * static_cast<double>(kj_g0[r]);
        dk1 += qv * static_cast<double>(kj_g1[r]);
        dk2 += qv * static_cast<double>(kj_g2[r]);
        lap_l += static_cast<double>(qi_l[r]) * kv + qv * static_cast<double>(kj_l[r]);
      }
      const double gl2 = dq0 * dq0 + dq1 * dq1 + dq2 * dq2 + dk0 * dk0 + dk1 * dk1 + dk2 * dk2;

      const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
      const double cgi0 = static_cast<double>(c_8p_u[u * 8 + off_i + 0]);
      const double cgi1 = static_cast<double>(c_8p_u[u * 8 + off_i + 1]);
      const double cgi2 = static_cast<double>(c_8p_u[u * 8 + off_i + 2]);
      const double cgj0 = static_cast<double>(c_8p_u[u * 8 + off_j + 0]);
      const double cgj1 = static_cast<double>(c_8p_u[u * 8 + off_j + 1]);
      const double cgj2 = static_cast<double>(c_8p_u[u * 8 + off_j + 2]);
      const double clap = static_cast<double>(c_8p_u[u * 8 + 7]);

      const double e_ij = exp(ell - m_i);
      const double edivz = e_ij * inv_Z;
      a_t = cv * edivz;

      dwi_z_0 = cgi0 * edivz + a_t * dq0;
      dwi_z_1 = cgi1 * edivz + a_t * dq1;
      dwi_z_2 = cgi2 * edivz + a_t * dq2;
      gZe_0 = cgj0 * edivz + a_t * dk0;
      gZe_1 = cgj1 * edivz + a_t * dk1;
      gZe_2 = cgj2 * edivz + a_t * dk2;

      const double cross_cl =
          cgi0 * dq0 + cgi1 * dq1 + cgi2 * dq2 + cgj0 * dk0 + cgj1 * dk1 + cgj2 * dk2;
      lw_z_t = clap * edivz + 2.0 * edivz * cross_cl + a_t * (lap_l + gl2);
    }

    gZ_self_0 += fir_math::warp_sum<double>(dwi_z_0);
    gZ_self_1 += fir_math::warp_sum<double>(dwi_z_1);
    gZ_self_2 += fir_math::warp_sum<double>(dwi_z_2);
    L_Z += fir_math::warp_sum<double>(lw_z_t);

    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const std::size_t p_cur = p0 + static_cast<std::size_t>(s0 + t);
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double ac = __shfl_sync(fir_math::kFullMask, a_t, t);
      const double dw0 = __shfl_sync(fir_math::kFullMask, dwi_z_0, t);
      const double dw1 = __shfl_sync(fir_math::kFullMask, dwi_z_1, t);
      const double dw2 = __shfl_sync(fir_math::kFullMask, dwi_z_2, t);
      const double gz0 = __shfl_sync(fir_math::kFullMask, gZe_0, t);
      const double gz1 = __shfl_sync(fir_math::kFullMask, gZe_1, t);
      const double gz2 = __shfl_sync(fir_math::kFullMask, gZe_2, t);
      const double lwz = __shfl_sync(fir_math::kFullMask, lw_z_t, t);

      const std::size_t vj_off = static_cast<std::size_t>(jc) * d_a + h * d_v;
      const T* vj_v = V_5p.val_ptr(b) + vj_off;
      const T* vj_g0 = V_5p.grad_ptr(b, 0) + vj_off;
      const T* vj_g1 = V_5p.grad_ptr(b, 1) + vj_off;
      const T* vj_g2 = V_5p.grad_ptr(b, 2) + vj_off;
      const T* vj_l = V_5p.lap_ptr(b) + vj_off;

      const std::size_t s_nb = bn + p_cur;
      T* de_0 = out_jac + (s_nb * 3 + 0) * d_a + h * d_v;
      T* de_1 = out_jac + (s_nb * 3 + 1) * d_a + h * d_v;
      T* de_2 = out_jac + (s_nb * 3 + 2) * d_a + h * d_v;

      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        const double oc = static_cast<double>(ov_dst[c]);
        const double vc = static_cast<double>(vj_v[c]);
        const double dv0 = static_cast<double>(vj_g0[c]);
        const double dv1 = static_cast<double>(vj_g1[c]);
        const double dv2 = static_cast<double>(vj_g2[c]);
        const double lv = static_cast<double>(vj_l[c]);
        const double dvc = vc - oc;

        const double doe0 = gz0 * dvc + ac * dv0;
        const double doe1 = gz1 * dvc + ac * dv1;
        const double doe2 = gz2 * dvc + ac * dv2;
        de_0[c] = static_cast<T>(doe0);
        de_1[c] = static_cast<T>(doe1);
        de_2[c] = static_cast<T>(doe2);

        dself_0[c] = static_cast<T>(static_cast<double>(dself_0[c]) + dw0 * dvc);
        dself_1[c] = static_cast<T>(static_cast<double>(dself_1[c]) + dw1 * dvc);
        dself_2[c] = static_cast<T>(static_cast<double>(dself_2[c]) + dw2 * dvc);

        const double add_l = lwz * vc + 2.0 * (gz0 * dv0 + gz1 * dv1 + gz2 * dv2) + ac * lv -
                             2.0 * (gz0 * doe0 + gz1 * doe1 + gz2 * doe2);
        ol_dst[c] = static_cast<T>(static_cast<double>(ol_dst[c]) + add_l);
      }
    }
  }

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const double oc = static_cast<double>(ov_dst[c]);
    const double ds0 = static_cast<double>(dself_0[c]);
    const double ds1 = static_cast<double>(dself_1[c]);
    const double ds2 = static_cast<double>(dself_2[c]);
    const double lap_o = static_cast<double>(ol_dst[c]) - L_Z * oc -
                         2.0 * (gZ_self_0 * ds0 + gZ_self_1 * ds1 + gZ_self_2 * ds2);
    ol_dst[c] = static_cast<T>(lap_o);
  }
}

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
                                       const FirSparseJetView<T>& out_sparse) {
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0) return;
  const unsigned int grid = static_cast<unsigned int>((warps * 32 + 127) / 128);
  fir_attn_l0_jet_csr_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
      g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, g.ee_row_ptr, g.ee_col_idx, g.ee_edge_to_upair,
      Q_5p, K_5p, V_5p, c_8p_u, b_8p_u, out_sparse.val, out_sparse.lap, out_sparse.jac);
}

/// Specialization 2 (Factored `dense_step`, `O(H(N+E)(d_qk^2 + d_qk d_v))`, ZERO `O(n_nb^2)` loop!).
/// Accumulates `(o_i, do_i, lap_o_i)` into `a_sparse_inout` (`a += o`)!
template <typename T>
__global__ void fir_dense_attn_jet_csr_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t H,
                                              std::size_t d_qk,
                                              std::size_t d_v,
                                              std::size_t B_stride,
                                              std::size_t B_col0,
                                              std::size_t per_warp_doubles,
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
                                              double* __restrict__ gmem_scratch,
                                              T* __restrict__ a_val_inout,
                                              T* __restrict__ a_lap_inout,
                                              T* __restrict__ a_jac_inout) {
  const std::size_t warp_in_blk = static_cast<std::size_t>(threadIdx.x >> 5);
  const std::size_t warp_id =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t bn = B_c * ne;
  if (warp_id >= bn * H) return;

  extern __shared__ double smem_dbl[];
  double* ws = (gmem_scratch != nullptr)
                   ? (gmem_scratch + warp_id * per_warp_doubles)
                   : (smem_dbl + warp_in_blk * per_warp_doubles);

  double* s_kbar = ws;
  double* s_oi = s_kbar + d_qk;
  double* s_LN = s_oi + d_v;
  double* s_doself = s_LN + d_v;          // `[3, d_v]`
  double* s_Mcov = s_doself + 3 * d_v;    // `[d_qk, d_v]`
  double* s_Gcov = s_Mcov + d_qk * d_v;   // `[d_qk, d_qk]`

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

  // Zero warp workspace (`s_kbar`, `s_oi`, `s_LN`, `s_doself`, `s_Mcov`, `s_Gcov`).
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < per_warp_doubles; idx += 32) {
    ws[idx] = 0.0;
  }
  __syncwarp();

  // Self logit `ell_ii`
  double ell_ii = 0.0;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    ell_ii += static_cast<double>(qi_v[r]) * static_cast<double>(ki_v[r]);
  }
  ell_ii = fir_math::warp_sum<double>(ell_ii);

  // Pass 1: max logit `m_i`
  double max_loc = (lane == 0) ? ell_ii : -INFINITY;
  for (int s = lane; s < deg; s += 32) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    double dot = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
    }
    const double ell = dot + static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
    if (ell > max_loc) max_loc = ell;
  }
  const double m_i = fir_math::warp_max<double>(max_loc);

  // Pass 2: denominator `Z_i`, `s_kbar`, `s_oi`
  const double w_ii = exp(ell_ii - m_i);
  double z_loc = (lane == 0) ? w_ii : 0.0;
  for (int s = lane; s < deg; s += 32) {
    const std::size_t p = p0 + static_cast<std::size_t>(s);
    const std::size_t j = static_cast<std::size_t>(ee_col_idx[p]);
    const std::size_t u = ee_edge_to_upair[p];
    const T* kj_v = K_5p.val_ptr(b) + j * d_qk_all + h * d_qk;
    double dot = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
    }
    const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
    const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
    z_loc += cv * exp((dot + bv) - m_i);
  }
  const double inv_Z = 1.0 / fir_math::warp_sum<double>(z_loc);
  const double a_ii = w_ii * inv_Z;

  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    s_kbar[r] = a_ii * static_cast<double>(ki_v[r]);
  }
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    s_oi[c] = a_ii * static_cast<double>(vi_v[c]);
  }
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double a_t = 0.0;
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_t = ee_col_idx[p];
      const std::size_t u = ee_edge_to_upair[p];
      const T* kj_v = K_5p.val_ptr(b) + static_cast<std::size_t>(j_t) * d_qk_all + h * d_qk;
      double dot = 0.0;
      for (std::size_t r = 0; r < d_qk; ++r) {
        dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
      }
      const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
      const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
      a_t = (cv * exp((dot + bv) - m_i)) * inv_Z;
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double ac = __shfl_sync(fir_math::kFullMask, a_t, t);
      const T* kj_v = K_5p.val_ptr(b) + static_cast<std::size_t>(jc) * d_qk_all + h * d_qk;
      const T* vj_v = V_5p.val_ptr(b) + static_cast<std::size_t>(jc) * d_a + h * d_v;
      for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
        s_kbar[r] += ac * static_cast<double>(kj_v[r]);
      }
      for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
        s_oi[c] += ac * static_cast<double>(vj_v[c]);
      }
    }
  }
  __syncwarp();

  // Pass 3: Local covariances `s_Mcov [d_qk, d_v]` and `s_Gcov [d_qk, d_qk]`!
  const std::size_t kv_sz = d_qk * d_v;
  for (std::size_t idx = static_cast<std::size_t>(lane); idx < kv_sz; idx += 32) {
    const std::size_t r = idx / d_v;
    const std::size_t c = idx % d_v;
    s_Mcov[idx] = a_ii * (static_cast<double>(ki_v[r]) - s_kbar[r]) *
                  (static_cast<double>(vi_v[c]) - s_oi[c]);
  }
  for (int s0 = 0; s0 < deg; s0 += 32) {
    const int s = s0 + lane;
    int j_t = -1;
    double a_t = 0.0;
    if (s < deg) {
      const std::size_t p = p0 + static_cast<std::size_t>(s);
      j_t = ee_col_idx[p];
      const std::size_t u = ee_edge_to_upair[p];
      const T* kj_v = K_5p.val_ptr(b) + static_cast<std::size_t>(j_t) * d_qk_all + h * d_qk;
      double dot = 0.0;
      for (std::size_t r = 0; r < d_qk; ++r) {
        dot += static_cast<double>(qi_v[r]) * static_cast<double>(kj_v[r]);
      }
      const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
      const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
      a_t = (cv * exp((dot + bv) - m_i)) * inv_Z;
    }
    const int n_chunk = (deg - s0 < 32) ? (deg - s0) : 32;
    for (int t = 0; t < n_chunk; ++t) {
      const int jc = __shfl_sync(fir_math::kFullMask, j_t, t);
      const double ac = __shfl_sync(fir_math::kFullMask, a_t, t);
      const T* kj_v = K_5p.val_ptr(b) + static_cast<std::size_t>(jc) * d_qk_all + h * d_qk;
      const T* vj_v = V_5p.val_ptr(b) + static_cast<std::size_t>(jc) * d_a + h * d_v;
      for (std::size_t idx = static_cast<std::size_t>(lane); idx < kv_sz; idx += 32) {
        const std::size_t r = idx / d_v;
        const std::size_t c = idx % d_v;
        s_Mcov[idx] += ac * (static_cast<double>(kj_v[r]) - s_kbar[r]) *
                       (static_cast<double>(vj_v[c]) - s_oi[c]);
      }
    }
  }

  const std::size_t qq_sz = d_qk * d_qk;
  for (int u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot =
        (u_idx == 0) ? bi : (bn + p0 + static_cast<std::size_t>(u_idx - 1));
    const T* d0 = Q_jac + (slot * 3 + 0) * d_qk_all + h * d_qk;
    const T* d1 = Q_jac + (slot * 3 + 1) * d_qk_all + h * d_qk;
    const T* d2 = Q_jac + (slot * 3 + 2) * d_qk_all + h * d_qk;
    for (std::size_t idx = static_cast<std::size_t>(lane); idx < qq_sz; idx += 32) {
      const std::size_t r1 = idx / d_qk;
      const std::size_t r2 = idx % d_qk;
      s_Gcov[idx] += static_cast<double>(d0[r1]) * static_cast<double>(d0[r2]) +
                     static_cast<double>(d1[r1]) * static_cast<double>(d1[r2]) +
                     static_cast<double>(d2[r1]) * static_cast<double>(d2[r2]);
    }
  }
  __syncwarp();

  // Pass 4a: Self-edge (`j = i`) contributions to `L_Z`, `s_LN`, `s_doself`, `rho_self`
  double bkv_i0 = 0.0, bkv_i1 = 0.0, bkv_i2 = 0.0;
  double dqk_i0 = 0.0, dqk_i1 = 0.0, dqk_i2 = 0.0;
  double lap_l_ii = 0.0, kGk_ii = 0.0;
  double dqi_kb0 = 0.0, dqi_kb1 = 0.0, dqi_kb2 = 0.0;
  for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
    const double qv = static_cast<double>(qi_v[r]);
    const double q0 = static_cast<double>(qi_g0[r]);
    const double q1 = static_cast<double>(qi_g1[r]);
    const double q2 = static_cast<double>(qi_g2[r]);
    const double ql = static_cast<double>(qi_l[r]);
    const double kv = static_cast<double>(ki_v[r]);
    const double k0 = static_cast<double>(ki_g0[r]);
    const double k1 = static_cast<double>(ki_g1[r]);
    const double k2 = static_cast<double>(ki_g2[r]);
    const double kl = static_cast<double>(ki_l[r]);
    const double kb = s_kbar[r];
    bkv_i0 += qv * k0;
    bkv_i1 += qv * k1;
    bkv_i2 += qv * k2;
    dqk_i0 += q0 * kv;
    dqk_i1 += q1 * kv;
    dqk_i2 += q2 * kv;
    dqi_kb0 += q0 * kb;
    dqi_kb1 += q1 * kb;
    dqi_kb2 += q2 * kb;
    lap_l_ii += ql * kv + qv * kl + 2.0 * (q0 * k0 + q1 * k1 + q2 * k2);
    double gk = 0.0;
    for (std::size_t r2 = 0; r2 < d_qk; ++r2) {
      gk += s_Gcov[r * d_qk + r2] * static_cast<double>(ki_v[r2]);
    }
    kGk_ii += kv * gk;
  }
  bkv_i0 = fir_math::warp_sum<double>(bkv_i0);
  bkv_i1 = fir_math::warp_sum<double>(bkv_i1);
  bkv_i2 = fir_math::warp_sum<double>(bkv_i2);
  dqk_i0 = fir_math::warp_sum<double>(dqk_i0);
  dqk_i1 = fir_math::warp_sum<double>(dqk_i1);
  dqk_i2 = fir_math::warp_sum<double>(dqk_i2);
  dqi_kb0 = fir_math::warp_sum<double>(dqi_kb0);
  dqi_kb1 = fir_math::warp_sum<double>(dqi_kb1);
  dqi_kb2 = fir_math::warp_sum<double>(dqi_kb2);
  lap_l_ii = fir_math::warp_sum<double>(lap_l_ii);
  kGk_ii = fir_math::warp_sum<double>(kGk_ii);

  const double rho_self0 = a_ii * bkv_i0;
  const double rho_self1 = a_ii * bkv_i1;
  const double rho_self2 = a_ii * bkv_i2;
  const double dl_ii0 = dqk_i0 + bkv_i0;
  const double dl_ii1 = dqk_i1 + bkv_i1;
  const double dl_ii2 = dqk_i2 + bkv_i2;
  const double gl2_ii = kGk_ii + bkv_i0 * bkv_i0 + 2.0 * dqk_i0 * bkv_i0 +
                        bkv_i1 * bkv_i1 + 2.0 * dqk_i1 * bkv_i1 +
                        bkv_i2 * bkv_i2 + 2.0 * dqk_i2 * bkv_i2;
  const double lw_ii_div_z = a_ii * (lap_l_ii + gl2_ii);
  const double dw_ii_div_z0 = a_ii * dl_ii0;
  const double dw_ii_div_z1 = a_ii * dl_ii1;
  const double dw_ii_div_z2 = a_ii * dl_ii2;

  double L_Z = lw_ii_div_z;
  double rho_sum0 = rho_self0;
  double rho_sum1 = rho_self1;
  double rho_sum2 = rho_self2;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    const double vc = static_cast<double>(vi_v[c]);
    const double dvc = vc - s_oi[c];
    const double dv0 = static_cast<double>(vi_g0[c]);
    const double dv1 = static_cast<double>(vi_g1[c]);
    const double dv2 = static_cast<double>(vi_g2[c]);
    const double lv = static_cast<double>(vi_l[c]);
    s_LN[c] = lw_ii_div_z * vc +
              2.0 * (dw_ii_div_z0 * dv0 + dw_ii_div_z1 * dv1 + dw_ii_div_z2 * dv2) + a_ii * lv;
    s_doself[0 * d_v + c] = rho_self0 * dvc + a_ii * dv0;
    s_doself[1 * d_v + c] = rho_self1 * dvc + a_ii * dv1;
    s_doself[2 * d_v + c] = rho_self2 * dvc + a_ii * dv2;
  }

  // Pass 4b: Active neighbor edges `p in [p0, p1)` (exact factored `O(deg * (d_qk^2 + d_qk * d_v))`!)
  for (std::size_t p = p0; p < p1; ++p) {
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

    double dot_qk = 0.0, dq_kb0 = 0.0, dq_kb1 = 0.0, dq_kb2 = 0.0;
    double bkv0 = 0.0, bkv1 = 0.0, bkv2 = 0.0;
    double dqp_kj0 = 0.0, dqp_kj1 = 0.0, dqp_kj2 = 0.0;
    double dqi_kj0 = 0.0, dqi_kj1 = 0.0, dqi_kj2 = 0.0;
    double lap_l = 0.0, kGk = 0.0;

    for (std::size_t r = static_cast<std::size_t>(lane); r < d_qk; r += 32) {
      const double qv = static_cast<double>(qi_v[r]);
      const double ql = static_cast<double>(qi_l[r]);
      const double kv = static_cast<double>(kj_v[r]);
      const double k0 = static_cast<double>(kj_g0[r]);
      const double k1 = static_cast<double>(kj_g1[r]);
      const double k2 = static_cast<double>(kj_g2[r]);
      const double kl = static_cast<double>(kj_l[r]);
      const double p0r = static_cast<double>(dqp0[r]);
      const double p1r = static_cast<double>(dqp1[r]);
      const double p2r = static_cast<double>(dqp2[r]);
      const double kb = s_kbar[r];

      dot_qk += qv * kv;
      dq_kb0 += p0r * kb;
      dq_kb1 += p1r * kb;
      dq_kb2 += p2r * kb;
      bkv0 += qv * k0;
      bkv1 += qv * k1;
      bkv2 += qv * k2;
      dqp_kj0 += p0r * kv;
      dqp_kj1 += p1r * kv;
      dqp_kj2 += p2r * kv;
      dqi_kj0 += static_cast<double>(qi_g0[r]) * kv;
      dqi_kj1 += static_cast<double>(qi_g1[r]) * kv;
      dqi_kj2 += static_cast<double>(qi_g2[r]) * kv;
      lap_l += ql * kv + qv * kl + 2.0 * (p0r * k0 + p1r * k1 + p2r * k2);

      double gk = 0.0;
      for (std::size_t r2 = 0; r2 < d_qk; ++r2) {
        gk += s_Gcov[r * d_qk + r2] * static_cast<double>(kj_v[r2]);
      }
      kGk += kv * gk;
    }

    dot_qk = fir_math::warp_sum<double>(dot_qk);
    dq_kb0 = fir_math::warp_sum<double>(dq_kb0);
    dq_kb1 = fir_math::warp_sum<double>(dq_kb1);
    dq_kb2 = fir_math::warp_sum<double>(dq_kb2);
    bkv0 = fir_math::warp_sum<double>(bkv0);
    bkv1 = fir_math::warp_sum<double>(bkv1);
    bkv2 = fir_math::warp_sum<double>(bkv2);
    dqp_kj0 = fir_math::warp_sum<double>(dqp_kj0);
    dqp_kj1 = fir_math::warp_sum<double>(dqp_kj1);
    dqp_kj2 = fir_math::warp_sum<double>(dqp_kj2);
    dqi_kj0 = fir_math::warp_sum<double>(dqi_kj0);
    dqi_kj1 = fir_math::warp_sum<double>(dqi_kj1);
    dqi_kj2 = fir_math::warp_sum<double>(dqi_kj2);
    lap_l = fir_math::warp_sum<double>(lap_l);
    kGk = fir_math::warp_sum<double>(kGk);

    const double bv = static_cast<double>(b_8p_u[(u * 8 + 0) * B_stride + B_col0 + h]);
    const double bgi0 = static_cast<double>(b_8p_u[(u * 8 + off_i + 0) * B_stride + B_col0 + h]);
    const double bgi1 = static_cast<double>(b_8p_u[(u * 8 + off_i + 1) * B_stride + B_col0 + h]);
    const double bgi2 = static_cast<double>(b_8p_u[(u * 8 + off_i + 2) * B_stride + B_col0 + h]);
    const double bgj0 = static_cast<double>(b_8p_u[(u * 8 + off_j + 0) * B_stride + B_col0 + h]);
    const double bgj1 = static_cast<double>(b_8p_u[(u * 8 + off_j + 1) * B_stride + B_col0 + h]);
    const double bgj2 = static_cast<double>(b_8p_u[(u * 8 + off_j + 2) * B_stride + B_col0 + h]);
    const double blap = static_cast<double>(b_8p_u[(u * 8 + 7) * B_stride + B_col0 + h]);

    bkv0 += bgj0;
    bkv1 += bgj1;
    bkv2 += bgj2;
    lap_l += blap;

    const double cv = static_cast<double>(c_8p_u[u * 8 + 0]);
    const double cgi0 = static_cast<double>(c_8p_u[u * 8 + off_i + 0]);
    const double cgi1 = static_cast<double>(c_8p_u[u * 8 + off_i + 1]);
    const double cgi2 = static_cast<double>(c_8p_u[u * 8 + off_i + 2]);
    const double cgj0 = static_cast<double>(c_8p_u[u * 8 + off_j + 0]);
    const double cgj1 = static_cast<double>(c_8p_u[u * 8 + off_j + 1]);
    const double cgj2 = static_cast<double>(c_8p_u[u * 8 + off_j + 2]);
    const double clap = static_cast<double>(c_8p_u[u * 8 + 7]);

    const double e_ij = exp((dot_qk + bv) - m_i);
    const double edivz = e_ij * inv_Z;
    const double a_ij = cv * edivz;

    const double rloc0 = cgj0 * edivz + a_ij * bkv0;
    const double rloc1 = cgj1 * edivz + a_ij * bkv1;
    const double rloc2 = cgj2 * edivz + a_ij * bkv2;
    const double gZe0 = dq_kb0 + rloc0;
    const double gZe1 = dq_kb1 + rloc1;
    const double gZe2 = dq_kb2 + rloc2;

    const double rho_i0 = cgi0 * edivz + a_ij * bgi0;
    const double rho_i1 = cgi1 * edivz + a_ij * bgi1;
    const double rho_i2 = cgi2 * edivz + a_ij * bgi2;
    rho_sum0 += rho_i0;
    rho_sum1 += rho_i1;
    rho_sum2 += rho_i2;

    const double dli0 = dqi_kj0 + bgi0;
    const double dli1 = dqi_kj1 + bgi1;
    const double dli2 = dqi_kj2 + bgi2;
    const double dlj0 = dqp_kj0 + bkv0;
    const double dlj1 = dqp_kj1 + bkv1;
    const double dlj2 = dqp_kj2 + bkv2;

    const double gl2 =
        kGk + bkv0 * bkv0 + 2.0 * dqp_kj0 * bkv0 + bgi0 * bgi0 + 2.0 * dqi_kj0 * bgi0 +
        bkv1 * bkv1 + 2.0 * dqp_kj1 * bkv1 + bgi1 * bgi1 + 2.0 * dqi_kj1 * bgi1 +
        bkv2 * bkv2 + 2.0 * dqp_kj2 * bkv2 + bgi2 * bgi2 + 2.0 * dqi_kj2 * bgi2;

    const double cross_cl =
        cgi0 * dli0 + cgi1 * dli1 + cgi2 * dli2 + cgj0 * dlj0 + cgj1 * dlj1 + cgj2 * dlj2;
    const double lw_div_z = clap * edivz + 2.0 * edivz * cross_cl + a_ij * (lap_l + gl2);
    const double dwj_div_z0 = cgj0 * edivz + a_ij * dlj0;
    const double dwj_div_z1 = cgj1 * edivz + a_ij * dlj1;
    const double dwj_div_z2 = cgj2 * edivz + a_ij * dlj2;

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
      double m0 = 0.0, m1 = 0.0, m2 = 0.0;
      for (std::size_t r = 0; r < d_qk; ++r) {
        const double mrc = s_Mcov[r * d_v + c];
        m0 += static_cast<double>(dqp0[r]) * mrc;
        m1 += static_cast<double>(dqp1[r]) * mrc;
        m2 += static_cast<double>(dqp2[r]) * mrc;
      }
      const double vc = static_cast<double>(vj_v[c]);
      const double dvc = vc - s_oi[c];
      const double dv0 = static_cast<double>(vj_g0[c]);
      const double dv1 = static_cast<double>(vj_g1[c]);
      const double dv2 = static_cast<double>(vj_g2[c]);
      const double lv = static_cast<double>(vj_l[c]);

      const double doe0 = m0 + rloc0 * dvc + a_ij * dv0;
      const double doe1 = m1 + rloc1 * dvc + a_ij * dv1;
      const double doe2 = m2 + rloc2 * dvc + a_ij * dv2;

      ae_0[c] = static_cast<T>(static_cast<double>(ae_0[c]) + doe0);
      ae_1[c] = static_cast<T>(static_cast<double>(ae_1[c]) + doe1);
      ae_2[c] = static_cast<T>(static_cast<double>(ae_2[c]) + doe2);

      s_doself[0 * d_v + c] += rho_i0 * dvc;
      s_doself[1 * d_v + c] += rho_i1 * dvc;
      s_doself[2 * d_v + c] += rho_i2 * dvc;

      s_LN[c] += lw_div_z * vc +
                 2.0 * (dwj_div_z0 * dv0 + dwj_div_z1 * dv1 + dwj_div_z2 * dv2) + a_ij * lv -
                 2.0 * (gZe0 * doe0 + gZe1 * doe1 + gZe2 * doe2);
    }
  }

  // Pass 5: Finalize self-slot & Laplacian, accumulating `(o_i, do_i, lap_o_i)` into `a_sparse`!
  const double gZ_self0 = dqi_kb0 + rho_sum0;
  const double gZ_self1 = dqi_kb1 + rho_sum1;
  const double gZ_self2 = dqi_kb2 + rho_sum2;

  T* av_dst = a_val_inout + bi * d_a + h * d_v;
  T* al_dst = a_lap_inout + bi * d_a + h * d_v;
  T* as_0 = a_jac_inout + (bi * 3 + 0) * d_a + h * d_v;
  T* as_1 = a_jac_inout + (bi * 3 + 1) * d_a + h * d_v;
  T* as_2 = a_jac_inout + (bi * 3 + 2) * d_a + h * d_v;

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_v; c += 32) {
    double m0 = 0.0, m1 = 0.0, m2 = 0.0;
    for (std::size_t r = 0; r < d_qk; ++r) {
      const double mrc = s_Mcov[r * d_v + c];
      m0 += static_cast<double>(qi_g0[r]) * mrc;
      m1 += static_cast<double>(qi_g1[r]) * mrc;
      m2 += static_cast<double>(qi_g2[r]) * mrc;
    }
    const double dos0 = m0 + s_doself[0 * d_v + c];
    const double dos1 = m1 + s_doself[1 * d_v + c];
    const double dos2 = m2 + s_doself[2 * d_v + c];
    const double lap_o = s_LN[c] - L_Z * s_oi[c] -
                         2.0 * (gZ_self0 * dos0 + gZ_self1 * dos1 + gZ_self2 * dos2);

    av_dst[c] = static_cast<T>(static_cast<double>(av_dst[c]) + s_oi[c]);
    as_0[c] = static_cast<T>(static_cast<double>(as_0[c]) + dos0);
    as_1[c] = static_cast<T>(static_cast<double>(as_1[c]) + dos1);
    as_2[c] = static_cast<T>(static_cast<double>(as_2[c]) + dos2);
    al_dst[c] = static_cast<T>(static_cast<double>(al_dst[c]) + lap_o);
  }
}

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
                                          const FirSparseJetView<T>& a_sparse_inout) {
  const std::size_t warps = g.B_c * g.ne * H;
  if (warps == 0) return;

  const std::size_t per_warp_dbl = d_qk + 5 * d_v + d_qk * d_v + d_qk * d_qk;
  const std::size_t per_warp_bytes = per_warp_dbl * sizeof(double);
  const std::size_t smem_lim = ctx.props().shared_mem_per_block;

  if (4 * per_warp_bytes <= smem_lim) {
    const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
    fir_dense_attn_jet_csr_kernel<T><<<grid, 128, 4 * per_warp_bytes, ctx.stream()>>>(
        g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, per_warp_dbl, g.ee_row_ptr, g.ee_col_idx,
        g.ee_edge_to_upair, Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u,
        nullptr, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac);
  } else if (per_warp_bytes <= smem_lim) {
    fir_dense_attn_jet_csr_kernel<T>
        <<<static_cast<unsigned int>(warps), 32, per_warp_bytes, ctx.stream()>>>(
            g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, per_warp_dbl, g.ee_row_ptr, g.ee_col_idx,
            g.ee_edge_to_upair, Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u,
            b_8p_u, nullptr, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac);
  } else {
    DeviceArenaScope scope(arena);
    double* gmem_ws = arena.alloc<double>(warps * per_warp_dbl);
    const unsigned int grid = static_cast<unsigned int>((warps + 3) / 4);
    fir_dense_attn_jet_csr_kernel<T><<<grid, 128, 0, ctx.stream()>>>(
        g.B_c, g.ne, H, d_qk, d_v, B_stride, B_col0, per_warp_dbl, g.ee_row_ptr, g.ee_col_idx,
        g.ee_edge_to_upair, Q_sparse.val, Q_sparse.lap, Q_sparse.jac, K_5p, V_5p, c_8p_u, b_8p_u,
        gmem_ws, a_sparse_inout.val, a_sparse_inout.lap, a_sparse_inout.jac);
  }
}

}  // namespace ferminet::cuda::fir_attn
