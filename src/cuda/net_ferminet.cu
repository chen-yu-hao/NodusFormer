#include "ferminet/cuda/net.hpp"
#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

template <typename T>
__global__ void zero_matrix_view_kernel(DeviceMatrixView<T> mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = mat.rows();
  const std::size_t cols = mat.cols();
  if (idx >= rows * cols) return;
  mat(idx / cols, idx % cols) = T(0);
}

template <typename T>
__global__ void col_sum_matrix_view_kernel(ConstDeviceMatrixView<T> mat,
                                           T* dst,
                                           bool accum) {
  const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= mat.cols()) return;
  double sum = 0.0;
  for (std::size_t r = 0; r < mat.rows(); ++r) {
    sum += static_cast<double>(mat(r, c));
  }
  dst[c] = accum ? static_cast<T>(static_cast<double>(dst[c]) + sum) : static_cast<T>(sum);
}

template <typename T>
__global__ void tanh_bias_res_primal_kernel(const T* lin_out,
                                            const T* bias,
                                            const T* prev,
                                            bool same_dim,
                                            T* tanh_cache_out,
                                            T* out,
                                            std::size_t rows,
                                            std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  const std::size_t c = idx % cols;
  const double pre = static_cast<double>(lin_out[idx]) +
                     ((bias != nullptr) ? static_cast<double>(bias[c]) : 0.0);
  const double t = tanh(pre);
  if (tanh_cache_out != nullptr) tanh_cache_out[idx] = static_cast<T>(t);
  out[idx] = same_dim ? static_cast<T>((static_cast<double>(prev[idx]) + t) * kInvSqrt2)
                      : static_cast<T>(t);
}

template <typename T>
__global__ void add_row_bias_fn_kernel(T* mat, std::size_t rows, std::size_t cols, const T* bias) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < rows * cols) mat[idx] += bias[idx % cols];
}

template <typename T>
__global__ void scale_vec_kernel(T alpha, const T* src, T* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = alpha * src[i];
}

/// Split `[outer, ne * ne, stride]` -> `par [outer, na^2 + nb^2, stride]` & `anti [outer, 2*na*nb, stride]`.
template <typename T>
__global__ void split_spin_pairs_kernel(std::size_t outer,
                                        std::size_t na,
                                        std::size_t nb,
                                        std::size_t stride,
                                        const T* arr_in,
                                        T* par_out,
                                        T* anti_out) {
  const std::size_t ne = na + nb;
  const std::size_t npairs = ne * ne;
  const std::size_t n_par = na * na + nb * nb;
  const std::size_t n_anti = 2 * na * nb;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = outer * npairs * stride;
  if (idx >= total) return;

  const std::size_t c = idx % stride;
  std::size_t rem = idx / stride;
  const std::size_t p = rem % npairs;
  const std::size_t o = rem / npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;

  if (i < na && j < na) {
    par_out[(o * n_par + (i * na + j)) * stride + c] = arr_in[idx];
  } else if (i >= na && j >= na) {
    par_out[(o * n_par + (na * na + (i - na) * nb + (j - na))) * stride + c] = arr_in[idx];
  } else if (i < na && j >= na) {
    anti_out[(o * n_anti + (i * nb + (j - na))) * stride + c] = arr_in[idx];
  } else {
    anti_out[(o * n_anti + (na * nb + (i - na) * na + j)) * stride + c] = arr_in[idx];
  }
}

/// Combine `par [outer, na^2 + nb^2, stride]` & `anti [outer, 2*na*nb, stride]` -> `[outer, ne*ne, stride]`.
template <typename T>
__global__ void combine_spin_pairs_kernel(std::size_t outer,
                                          std::size_t na,
                                          std::size_t nb,
                                          std::size_t stride,
                                          const T* par_in,
                                          const T* anti_in,
                                          T* arr_out) {
  const std::size_t ne = na + nb;
  const std::size_t npairs = ne * ne;
  const std::size_t n_par = na * na + nb * nb;
  const std::size_t n_anti = 2 * na * nb;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = outer * npairs * stride;
  if (idx >= total) return;

  const std::size_t c = idx % stride;
  std::size_t rem = idx / stride;
  const std::size_t p = rem % npairs;
  const std::size_t o = rem / npairs;
  const std::size_t i = p / ne;
  const std::size_t j = p % ne;

  if (i < na && j < na) {
    arr_out[idx] = par_in[(o * n_par + (i * na + j)) * stride + c];
  } else if (i >= na && j >= na) {
    arr_out[idx] = par_in[(o * n_par + (na * na + (i - na) * nb + (j - na))) * stride + c];
  } else if (i < na && j >= na) {
    arr_out[idx] = anti_in[(o * n_anti + (i * nb + (j - na))) * stride + c];
  } else {
    arr_out[idx] = anti_in[(o * n_anti + (na * nb + (i - na) * na + j)) * stride + c];
  }
}

// -----------------------------------------------------------------------------
// Symmetric Feature Assembly (Primal, 5-Plane Jet, Full Jet, and VJP)
// -----------------------------------------------------------------------------

template <typename T>
__global__ void construct_symmetric_features_primal_kernel(std::size_t B_c,
                                                           std::size_t ne,
                                                           std::size_t nch,
                                                           std::size_t r0_0,
                                                           std::size_t nc_0,
                                                           std::size_t r0_1,
                                                           std::size_t nc_1,
                                                           std::size_t d1,
                                                           std::size_t d2,
                                                           std::size_t daux,
                                                           const T* h1,
                                                           const T* h2_emb,
                                                           const T* h_aux,
                                                           T* f_out) {
  const std::size_t d_sym = (1 + nch) * d1 + nch * d2 + daux;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ne * d_sym;
  if (idx >= total) return;

  const std::size_t col = idx % d_sym;
  const std::size_t bi = idx / d_sym;
  const std::size_t i = bi % ne;
  const std::size_t b = bi / ne;

  if (col < d1) {
    f_out[idx] = h1[bi * d1 + col];
    return;
  }
  if (col < (1 + nch) * d1) {
    const std::size_t s = (col - d1) / d1;
    const std::size_t m = (col - d1) % d1;
    const std::size_t r0 = (s == 0) ? r0_0 : r0_1;
    const std::size_t nc = (s == 0) ? nc_0 : nc_1;
    double acc = 0.0;
    for (std::size_t k = r0; k < r0 + nc; ++k) {
      acc += static_cast<double>(h1[(b * ne + k) * d1 + m]);
    }
    f_out[idx] = static_cast<T>(acc / static_cast<double>(nc));
    return;
  }
  const std::size_t g2_end = (1 + nch) * d1 + nch * d2;
  if (col < g2_end) {
    const std::size_t off = col - (1 + nch) * d1;
    const std::size_t s = off / d2;
    const std::size_t m = off % d2;
    const std::size_t r0 = (s == 0) ? r0_0 : r0_1;
    const std::size_t nc = (s == 0) ? nc_0 : nc_1;
    double acc = 0.0;
    for (std::size_t r_src = r0; r_src < r0 + nc; ++r_src) {
      acc += static_cast<double>(h2_emb[((b * ne + r_src) * ne + i) * d2 + m]);
    }
    f_out[idx] = static_cast<T>(acc / static_cast<double>(nc));
    return;
  }
  const std::size_t m = col - g2_end;
  f_out[idx] = h_aux[bi * daux + m];
}

/// Assemble `h1` and `g1` columns `[0 .. (1 + nch) * d1)` (and optional `h_aux` at tail) of `f_sym_jet`.
template <typename T>
__global__ void assemble_h1_g1_aux_jet_kernel(std::size_t nch,
                                              std::size_t r0_0,
                                              std::size_t nc_0,
                                              std::size_t r0_1,
                                              std::size_t nc_1,
                                              std::size_t d1,
                                              std::size_t d2,
                                              std::size_t daux,
                                              ConstDeviceJetView<T> h1_jet,
                                              ConstDeviceJetView<T> aux_jet,
                                              DeviceJetView<T> f_sym_jet) {
  const std::size_t B_c = f_sym_jet.batch_size();
  const std::size_t planes = f_sym_jet.num_planes();
  const std::size_t ne = f_sym_jet.num_tokens();
  const std::size_t d_sym = f_sym_jet.channels();
  const std::size_t active_cols = (1 + nch) * d1 + daux;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * planes * ne * active_cols;
  if (idx >= total) return;

  const std::size_t ac = idx % active_cols;
  std::size_t rem = idx / active_cols;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t p = rem % planes;
  const std::size_t b = rem / planes;

  const std::size_t dst_row = ((b * planes + p) * ne + i) * d_sym;
  if (ac < d1) {
    f_sym_jet.data()[dst_row + ac] = h1_jet.data()[((b * planes + p) * ne + i) * d1 + ac];
  } else if (ac < (1 + nch) * d1) {
    const std::size_t s = (ac - d1) / d1;
    const std::size_t m = (ac - d1) % d1;
    const std::size_t r0 = (s == 0) ? r0_0 : r0_1;
    const std::size_t nc = (s == 0) ? nc_0 : nc_1;
    double acc = 0.0;
    for (std::size_t k = r0; k < r0 + nc; ++k) {
      acc += static_cast<double>(h1_jet.data()[((b * planes + p) * ne + k) * d1 + m]);
    }
    f_sym_jet.data()[dst_row + ac] = static_cast<T>(acc / static_cast<double>(nc));
  } else {
    const std::size_t m = ac - (1 + nch) * d1;
    const std::size_t dst_col = (1 + nch) * d1 + nch * d2 + m;
    f_sym_jet.data()[dst_row + dst_col] = aux_jet.data()[((b * planes + p) * ne + i) * daux + m];
  }
}

/// Fused 5-plane relative `h2_rel` (`[B_c * ne * ne, 5, 1, d2]`) reduction & scatter directly into
/// spin-channel `s`'s `g2` column slice `[col_off .. col_off + d2)` of `f_sym_jet` (`[B_c, 3*ne+2, ne, d_sym]`)!
/// 1 thread per `(b, t_dst, c)` — zero atomics, 100% deterministic FP64 register accumulation!
template <typename T>
__global__ void reduce_and_scatter_rel_h2_to_fsym_jet_kernel(std::size_t B_c,
                                                             std::size_t ne,
                                                             std::size_t row_begin,
                                                             std::size_t row_end,
                                                             std::size_t col_off,
                                                             std::size_t d2,
                                                             ConstDeviceJetView<T> h2_rel_5p,
                                                             const detail::GpuPairMetricMap* maps,
                                                             bool has_custom_metric,
                                                             DeviceJetView<T> f_sym_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ne * d2;
  if (idx >= total) return;

  const std::size_t c = idx % d2;
  const std::size_t bt = idx / d2;
  const std::size_t t_dst = bt % ne;
  const std::size_t b = bt / ne;
  const std::size_t d_sym = f_sym_jet.channels();
  const std::size_t tc_off = t_dst * d_sym + col_off + c;

  const double inv_n = 1.0 / static_cast<double>(row_end - row_begin);
  double val_acc = 0.0;
  double gj0 = 0.0, gj1 = 0.0, gj2 = 0.0;
  double lap_acc = 0.0;

  if (!has_custom_metric) {
    const double lap_scale = 2.0 * inv_n;
    for (std::size_t r_src = row_begin; r_src < row_end; ++r_src) {
      const std::size_t m = (b * ne + r_src) * ne + t_dst;
      val_acc += inv_n * static_cast<double>(h2_rel_5p.val_ptr(m)[c]);
      if (r_src == t_dst) continue;

      const double d0 = inv_n * static_cast<double>(h2_rel_5p.grad_ptr(m, 0)[c]);
      const double d1 = inv_n * static_cast<double>(h2_rel_5p.grad_ptr(m, 1)[c]);
      const double d2v = inv_n * static_cast<double>(h2_rel_5p.grad_ptr(m, 2)[c]);
      gj0 += d0;
      gj1 += d1;
      gj2 += d2v;
      f_sym_jet.grad_ptr(b, 3 * r_src + 0)[tc_off] = static_cast<T>(-d0);
      f_sym_jet.grad_ptr(b, 3 * r_src + 1)[tc_off] = static_cast<T>(-d1);
      f_sym_jet.grad_ptr(b, 3 * r_src + 2)[tc_off] = static_cast<T>(-d2v);
      lap_acc += lap_scale * static_cast<double>(h2_rel_5p.lap_ptr(m)[c]);
    }
  } else {
    for (std::size_t r_src = row_begin; r_src < row_end; ++r_src) {
      const std::size_t m = (b * ne + r_src) * ne + t_dst;
      val_acc += inv_n * static_cast<double>(h2_rel_5p.val_ptr(m)[c]);
      if (r_src == t_dst) continue;
      const detail::GpuPairMetricMap& pm = maps[m];
      if (pm.fallback_zero) continue;

      const double gz0 = static_cast<double>(h2_rel_5p.grad_ptr(m, 0)[c]);
      const double gz1 = static_cast<double>(h2_rel_5p.grad_ptr(m, 1)[c]);
      const double gz2 = static_cast<double>(h2_rel_5p.grad_ptr(m, 2)[c]);
      const double gd0 =
          inv_n * (pm.C_inv_T[0] * gz0 + pm.C_inv_T[1] * gz1 + pm.C_inv_T[2] * gz2);
      const double gd1 = inv_n * (pm.C_inv_T[4] * gz1 + pm.C_inv_T[5] * gz2);
      const double gd2 = inv_n * (pm.C_inv_T[8] * gz2);

      gj0 += pm.Lj_T[0] * gd0 + pm.Lj_T[1] * gd1 + pm.Lj_T[2] * gd2;
      gj1 += pm.Lj_T[3] * gd0 + pm.Lj_T[4] * gd1 + pm.Lj_T[5] * gd2;
      gj2 += pm.Lj_T[6] * gd0 + pm.Lj_T[7] * gd1 + pm.Lj_T[8] * gd2;

#pragma unroll
      for (int a = 0; a < 3; ++a) {
        f_sym_jet.grad_ptr(b, 3 * r_src + a)[tc_off] = static_cast<T>(
            -(pm.Li_T[3 * a + 0] * gd0 + pm.Li_T[3 * a + 1] * gd1 + pm.Li_T[3 * a + 2] * gd2));
      }
      lap_acc += inv_n * static_cast<double>(h2_rel_5p.lap_ptr(m)[c]);
    }
  }

  f_sym_jet.val_ptr(b)[tc_off] = static_cast<T>(val_acc);
  f_sym_jet.grad_ptr(b, 3 * t_dst + 0)[tc_off] = static_cast<T>(gj0);
  f_sym_jet.grad_ptr(b, 3 * t_dst + 1)[tc_off] = static_cast<T>(gj1);
  f_sym_jet.grad_ptr(b, 3 * t_dst + 2)[tc_off] = static_cast<T>(gj2);
  f_sym_jet.lap_ptr(b)[tc_off] = static_cast<T>(lap_acc);
}

/// Reduce full `(D + 2)`-plane `e2_jet` (`[B_c, planes, ne * ne, d2]`) into `f_sym_jet` (SchNet e-e path).
template <typename T>
__global__ void reduce_full_h2_to_fsym_jet_kernel(std::size_t row_begin,
                                                  std::size_t row_end,
                                                  std::size_t col_off,
                                                  ConstDeviceJetView<T> e2_jet,
                                                  DeviceJetView<T> f_sym_jet) {
  const std::size_t B_c = f_sym_jet.batch_size();
  const std::size_t planes = f_sym_jet.num_planes();
  const std::size_t ne = f_sym_jet.num_tokens();
  const std::size_t d_sym = f_sym_jet.channels();
  const std::size_t d2 = e2_jet.channels();
  const std::size_t npairs = ne * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * planes * ne * d2;
  if (idx >= total) return;

  const std::size_t c = idx % d2;
  std::size_t rem = idx / d2;
  const std::size_t t_dst = rem % ne;
  rem /= ne;
  const std::size_t p = rem % planes;
  const std::size_t b = rem / planes;

  double acc = 0.0;
  for (std::size_t r_src = row_begin; r_src < row_end; ++r_src) {
    acc += static_cast<double>(e2_jet.data()[((b * planes + p) * npairs + (r_src * ne + t_dst)) * d2 + c]);
  }
  f_sym_jet.data()[((b * planes + p) * ne + t_dst) * d_sym + col_off + c] =
      static_cast<T>(acc / static_cast<double>(row_end - row_begin));
}

template <typename T>
__global__ void sym_features_vjp_dh1_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t nch,
                                            std::size_t r0_0,
                                            std::size_t nc_0,
                                            std::size_t r0_1,
                                            std::size_t nc_1,
                                            std::size_t d1,
                                            std::size_t d_sym,
                                            const T* df,
                                            T* dh1_acc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ne * d1;
  if (idx >= total) return;

  const std::size_t m = idx % d1;
  const std::size_t bj = idx / d1;
  const std::size_t j = bj % ne;
  const std::size_t b = bj / ne;

  double acc = static_cast<double>(df[(b * ne + j) * d_sym + m]);
  for (std::size_t s = 0; s < nch; ++s) {
    const std::size_t r0 = (s == 0) ? r0_0 : r0_1;
    const std::size_t nc = (s == 0) ? nc_0 : nc_1;
    if (j >= r0 && j < r0 + nc) {
      double sum_dg1 = 0.0;
      const std::size_t col_g1 = (1 + s) * d1 + m;
      for (std::size_t i = 0; i < ne; ++i) {
        sum_dg1 += static_cast<double>(df[(b * ne + i) * d_sym + col_g1]);
      }
      acc += sum_dg1 / static_cast<double>(nc);
    }
  }
  dh1_acc[idx] = static_cast<T>(static_cast<double>(dh1_acc[idx]) + acc);
}

template <typename T>
__global__ void sym_features_vjp_dh2_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t nch,
                                            std::size_t r0_0,
                                            std::size_t nc_0,
                                            std::size_t r0_1,
                                            std::size_t nc_1,
                                            std::size_t d1,
                                            std::size_t d2,
                                            std::size_t d_sym,
                                            const T* df,
                                            T* dh2_emb_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  const std::size_t total = B_c * npairs * d2;
  if (idx >= total) return;

  const std::size_t m = idx % d2;
  std::size_t rem = idx / d2;
  const std::size_t p = rem % npairs;
  const std::size_t b = rem / npairs;
  const std::size_t r_src = p / ne;
  const std::size_t t_dst = p % ne;

  double acc = 0.0;
  for (std::size_t s = 0; s < nch; ++s) {
    const std::size_t r0 = (s == 0) ? r0_0 : r0_1;
    const std::size_t nc = (s == 0) ? nc_0 : nc_1;
    if (r_src >= r0 && r_src < r0 + nc) {
      const std::size_t col_g2 = (1 + nch) * d1 + s * d2 + m;
      acc += static_cast<double>(df[(b * ne + t_dst) * d_sym + col_g2]) / static_cast<double>(nc);
    }
  }
  dh2_emb_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void extract_dh_aux_kernel(std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t col0,
                                      std::size_t daux,
                                      std::size_t d_sym,
                                      const T* df,
                                      T* dh_aux_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * daux) return;
  const std::size_t m = idx % daux;
  const std::size_t bi = idx / daux;
  dh_aux_out[idx] = df[bi * d_sym + col0 + m];
}

// -----------------------------------------------------------------------------
// SchNet e-e and e-nuclear Helper Kernels
// -----------------------------------------------------------------------------

template <typename T>
__global__ void schnet_ee_mul_primal_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t demb,
                                            const T* e1,
                                            const T* e2_in,
                                            T* h2_emb_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  if (idx >= B_c * npairs * demb) return;
  const std::size_t m = idx % demb;
  std::size_t rem = idx / demb;
  const std::size_t p = rem % npairs;
  const std::size_t b = rem / npairs;
  const std::size_t i_col = p % ne;
  h2_emb_out[idx] = e2_in[idx] * e1[(b * ne + i_col) * demb + m];
}

template <typename T>
__global__ void tile_e1_jet_to_pairs_kernel(ConstDeviceJetView<T> e1, DeviceJetView<T> e1_tile) {
  const std::size_t B_c = e1_tile.batch_size();
  const std::size_t planes = e1_tile.num_planes();
  const std::size_t npairs = e1_tile.num_tokens();
  const std::size_t ne = e1.num_tokens();
  const std::size_t demb = e1.channels();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * planes * npairs * demb) return;
  const std::size_t m = idx % demb;
  std::size_t rem = idx / demb;
  const std::size_t p = rem % npairs;
  rem /= npairs;
  const std::size_t pl = rem % planes;
  const std::size_t b = rem / planes;
  const std::size_t i_col = p % ne;
  e1_tile.data()[idx] = e1.data()[((b * planes + pl) * ne + i_col) * demb + m];
}

template <typename T>
__global__ void schnet_ee_mul_vjp_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t demb,
                                         const T* e1,
                                         const T* e2,
                                         const T* dh2_emb,
                                         T* de1_out,
                                         T* de2_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t npairs = ne * ne;
  if (idx >= B_c * npairs * demb) return;
  const std::size_t m = idx % demb;
  std::size_t rem = idx / demb;
  const std::size_t p = rem % npairs;
  const std::size_t b = rem / npairs;
  const std::size_t i_col = p % ne;
  de2_out[idx] = dh2_emb[idx] * e1[(b * ne + i_col) * demb + m];
}

template <typename T>
__global__ void schnet_ee_reduce_de1_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t demb,
                                            const T* e2,
                                            const T* dh2_emb,
                                            T* de1_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * demb) return;
  const std::size_t m = idx % demb;
  const std::size_t bi = idx / demb;
  const std::size_t i_col = bi % ne;
  const std::size_t b = bi / ne;
  double acc = 0.0;
  for (std::size_t j_row = 0; j_row < ne; ++j_row) {
    const std::size_t e2_idx = ((b * ne + j_row) * ne + i_col) * demb + m;
    acc += static_cast<double>(dh2_emb[e2_idx]) * static_cast<double>(e2[e2_idx]);
  }
  de1_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void schnet_enuc_primal_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t na_atoms,
                                          std::size_t demb,
                                          const T* ei_p,
                                          const T* ion_p,
                                          T* aux_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * demb) return;
  const std::size_t m = idx % demb;
  const std::size_t bi = idx / demb;
  double acc = 0.0;
  for (std::size_t I = 0; I < na_atoms; ++I) {
    acc += static_cast<double>(ei_p[(bi * na_atoms + I) * demb + m]) *
           static_cast<double>(ion_p[I * demb + m]);
  }
  aux_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void schnet_enuc_jet_kernel(std::size_t na_atoms,
                                       ConstDeviceJetView<T> ei_p_jet,
                                       const T* ion_p,
                                       DeviceJetView<T> aux_jet) {
  const std::size_t B_c = aux_jet.batch_size();
  const std::size_t planes = aux_jet.num_planes();
  const std::size_t ne = aux_jet.num_tokens();
  const std::size_t demb = aux_jet.channels();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * planes * ne * demb) return;
  const std::size_t m = idx % demb;
  std::size_t rem = idx / demb;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t pl = rem % planes;
  const std::size_t b = rem / planes;
  double acc = 0.0;
  for (std::size_t I = 0; I < na_atoms; ++I) {
    acc += static_cast<double>(ei_p_jet.data()[((b * planes + pl) * (ne * na_atoms) + (i * na_atoms + I)) * demb + m]) *
           static_cast<double>(ion_p[I * demb + m]);
  }
  aux_jet.data()[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void schnet_enuc_vjp_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t na_atoms,
                                       std::size_t demb,
                                       const T* ei_p,
                                       const T* ion_p,
                                       const T* dh_aux,
                                       T* dei_p_out,
                                       T* dion_p_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * na_atoms * demb) return;
  const std::size_t m = idx % demb;
  std::size_t rem = idx / demb;
  const std::size_t I = rem % na_atoms;
  const std::size_t b = rem / na_atoms;
  const double ion_im = static_cast<double>(ion_p[I * demb + m]);
  double acc_ion = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const std::size_t bi = b * ne + i;
    const double dh = static_cast<double>(dh_aux[bi * demb + m]);
    const std::size_t e_idx = (bi * na_atoms + I) * demb + m;
    dei_p_out[e_idx] = static_cast<T>(dh * ion_im);
    acc_ion += dh * static_cast<double>(ei_p[e_idx]);
  }
  dion_p_b_out[idx] = static_cast<T>(acc_ion);
}

template <typename T>
__global__ void tile_rows_across_walkers_kernel(std::size_t B_c,
                                                std::size_t elems_per_walker,
                                                const T* src,
                                                T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * elems_per_walker) return;
  dst[idx] = src[idx % elems_per_walker];
}

}  // namespace

// =============================================================================
// GpuFermiNet<T> Construction & Parameter Synchronization
// =============================================================================

template <typename T>
GpuFermiNet<T>::GpuFermiNet(CudaContext& ctx,
                            SystemSpec sys,
                            net::FermiNetConfig cfg,
                            std::uint64_t init_seed)
    : GpuFermiNet(ctx, net::FermiNetWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
GpuFermiNet<T>::GpuFermiNet(CudaContext& ctx, const net::FermiNetWavefunction& cpu_wf)
    : sys_(cpu_wf.system()), cfg_(cpu_wf.config()) {
  ctx.bind_device();
  if (cfg_.complex_output) {
    throw std::invalid_argument("GpuFermiNet: complex_output is not supported on GPU");
  }

  feat_spec_ = net::FeatureLayerSpec::from_system(sys_, cfg_.feature_layer);
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t num_convs = cfg_.use_last_layer ? (num_layers + 1) : num_layers;
  const bool all_ei = (cfg_.nuclear_embedding_dim > 0) &&
                      !cfg_.electron_nuclear_aux_dims.empty() &&
                      !cfg_.schnet_electron_nuclear_convolutions.empty();
  const std::size_t nch = sys_.num_active_spin_channels();
  auto nfeatures = [&](std::size_t out1, std::size_t out2, std::size_t aux) {
    return (nch + 1) * out1 + nch * out2 + aux;
  };

  std::size_t dims_one_in = feat_spec_.d1_in;
  std::size_t dims_two_in = feat_spec_.d2_in;
  std::size_t dims_ei_in = (sys_.num_atoms() > 0) ? (feat_spec_.d1_in / sys_.num_atoms()) : 0;

  stream_layers_.resize(num_convs);
  for (std::size_t l = 0; l < num_layers; ++l) {
    auto& sl = stream_layers_[l];
    sl.has_single = true;
    sl.has_double = (l + 1 < num_layers) || cfg_.use_last_layer;
    sl.has_electron_ion = all_ei && sl.has_double;
    sl.d1_in = dims_one_in;
    sl.d2_in = dims_two_in;
    sl.dei_in = dims_ei_in;
    if (!cfg_.schnet_electron_electron_convolutions.empty()) {
      sl.schnet_ee.enabled = true;
      sl.schnet_ee.d1_in = dims_one_in;
      sl.schnet_ee.d2_in = dims_two_in;
      sl.schnet_ee.emb_dim = cfg_.schnet_electron_electron_convolutions[l];
      sl.d2_emb = sl.schnet_ee.emb_dim;
    } else {
      sl.d2_emb = dims_two_in;
    }
    if (all_ei) {
      sl.schnet_nuc.enabled = true;
      sl.schnet_nuc.ei_dim = dims_ei_in;
      sl.schnet_nuc.nuc_dim = cfg_.nuclear_embedding_dim;
      sl.schnet_nuc.emb_dim = cfg_.schnet_electron_nuclear_convolutions[l];
      sl.daux = sl.schnet_nuc.emb_dim;
    }
    sl.d1_sym_in = nfeatures(dims_one_in, sl.d2_emb, sl.daux);
    sl.d1_out = cfg_.hidden_dims[l].first;
    sl.d2_out = cfg_.hidden_dims[l].second;
    if (sl.has_electron_ion) {
      sl.dei_out = cfg_.electron_nuclear_aux_dims[l];
      dims_ei_in = sl.dei_out;
    }
    dims_one_in = sl.d1_out;
    dims_two_in = sl.d2_out;
  }

  std::size_t d_orb_in = dims_one_in;
  if (cfg_.use_last_layer) {
    auto& sl = stream_layers_[num_layers];
    sl.d1_in = dims_one_in;
    sl.d2_in = dims_two_in;
    sl.dei_in = dims_ei_in;
    if (!cfg_.schnet_electron_electron_convolutions.empty()) {
      sl.schnet_ee.enabled = true;
      sl.schnet_ee.d1_in = dims_one_in;
      sl.schnet_ee.d2_in = dims_two_in;
      sl.schnet_ee.emb_dim = cfg_.schnet_electron_electron_convolutions.back();
      sl.d2_emb = sl.schnet_ee.emb_dim;
    } else {
      sl.d2_emb = dims_two_in;
    }
    if (all_ei) {
      sl.schnet_nuc.enabled = true;
      sl.schnet_nuc.ei_dim = dims_ei_in;
      sl.schnet_nuc.nuc_dim = cfg_.nuclear_embedding_dim;
      sl.schnet_nuc.emb_dim = cfg_.schnet_electron_nuclear_convolutions.back();
      sl.daux = sl.schnet_nuc.emb_dim;
    }
    d_orb_in = nfeatures(dims_one_in, sl.d2_emb, sl.daux);
  }

  orb_spec_ = net::make_orbital_det_spec(sys_, d_orb_in, cfg_.determinants, cfg_.states,
                                         cfg_.full_det, cfg_.bias_orbitals, false);
  std::vector<std::size_t> spin_orb_dims;
  for (const auto& hm : orb_spec_.heads) spin_orb_dims.push_back(hm.m_orb);

  std::vector<double> dummy_theta;
  std::size_t cur_offset = 0;
  env_spec_ = net::EnvelopeSpec::build(sys_, cfg_.envelope, d_orb_in, orb_spec_.active_spin_counts,
                                       spin_orb_dims, cur_offset, blocks_, dummy_theta);
  jas_spec_ = net::JastrowSpec::build(sys_, cfg_.jastrow, cur_offset, blocks_, dummy_theta);

  auto alloc_meta = [&](const std::string& name, std::size_t in_d, std::size_t out_d, bool bias,
                        std::size_t rep, net::FermiNetWavefunction::LinearLayerRef& ref) {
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
    b.repeat_count = rep;
    b.has_bias = bias;
    b.bias_offset = ref.off_b;
    b.weight_decay = true;
    b.kfac_type = ParamBlockType::RepeatedDenseKronecker;
    b.shape = {in_d, out_d};
    blocks_.push_back(std::move(b));
  };

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();

  if (all_ei) {
    has_nuclear_emb_ = true;
    alloc_meta("layers/nuclear", 1, cfg_.nuclear_embedding_dim, true, sys_.num_atoms(),
               nuclear_layer_);
  }

  for (std::size_t l = 0; l < num_convs; ++l) {
    auto& sl = stream_layers_[l];
    const std::string pfx = "layers/streams/" + std::to_string(l) + "/";
    if (sl.has_double) {
      if (!cfg_.separate_spin_channels) {
        sl.doubles.resize(1);
        alloc_meta(pfx + "double", sl.d2_in, sl.d2_out, true, ne * ne, sl.doubles[0]);
      } else {
        sl.doubles.resize(2);
        alloc_meta(pfx + "double/0", sl.d2_in, sl.d2_out, true, na * na + nb * nb, sl.doubles[0]);
        alloc_meta(pfx + "double/1", sl.d2_in, sl.d2_out, true, 2 * na * nb, sl.doubles[1]);
      }
    }
    if (sl.has_electron_ion) {
      alloc_meta(pfx + "electron_ion", sl.dei_in, sl.dei_out, true, ne * sys_.num_atoms(),
                 sl.electron_ion);
    }
    if (sl.schnet_ee.enabled) {
      if (!cfg_.separate_spin_channels) {
        sl.schnet_ee.double_proj.resize(1);
        alloc_meta(pfx + "schnet/double/0", sl.schnet_ee.d2_in, sl.schnet_ee.emb_dim, false,
                   ne * ne, sl.schnet_ee.double_proj[0]);
      } else {
        sl.schnet_ee.double_proj.resize(2);
        alloc_meta(pfx + "schnet/double/0", sl.schnet_ee.d2_in, sl.schnet_ee.emb_dim, false,
                   na * na + nb * nb, sl.schnet_ee.double_proj[0]);
        alloc_meta(pfx + "schnet/double/1", sl.schnet_ee.d2_in, sl.schnet_ee.emb_dim, false,
                   2 * na * nb, sl.schnet_ee.double_proj[1]);
      }
      alloc_meta(pfx + "schnet/single", sl.schnet_ee.d1_in, sl.schnet_ee.emb_dim, false, ne,
                 sl.schnet_ee.single_proj);
    }
    if (sl.schnet_nuc.enabled) {
      alloc_meta(pfx + "schnet_nuclear/electron_ion_embedding", sl.schnet_nuc.ei_dim,
                 sl.schnet_nuc.emb_dim, false, ne * sys_.num_atoms(), sl.schnet_nuc.ei_proj);
      alloc_meta(pfx + "schnet_nuclear/ion_embedding", sl.schnet_nuc.nuc_dim,
                 sl.schnet_nuc.emb_dim, false, sys_.num_atoms(), sl.schnet_nuc.ion_proj);
    }
    if (sl.has_single) {
      alloc_meta(pfx + "single", sl.d1_sym_in, sl.d1_out, true, ne, sl.single);
    }
  }

  dummy_theta.resize(cur_offset, 0.0);
  core::PCG64 dummy_rng(0ULL);
  orb_spec_.append_orbital_params(cur_offset, blocks_, dummy_theta, dummy_rng);

  num_params_ = cur_offset;
  if (num_params_ != cpu_wf.num_params() || blocks_.size() != cpu_wf.param_blocks().size()) {
    throw std::logic_error("GpuFermiNet: parameter block layout mismatch against CPU FermiNetWavefunction");
  }
  blocks_ = cpu_wf.param_blocks();

  d_params_.resize(num_params_);
  upload_params(ctx, cpu_wf.params_data());

  if (sys_.num_atoms() > 0) {
    const auto atoms_t = sys_.atom_coords_tensor();
    d_atoms_.resize(atoms_t.size());
    detail::upload_fp64_array<T>(ctx, atoms_t.data(), d_atoms_.data(), atoms_t.size());

    const auto chg = sys_.atom_charges();
    d_charges_.resize(chg.size());
    detail::upload_fp64_array<T>(ctx, chg.data(), d_charges_.data(), chg.size());
  }
  if (!env_spec_.kpoints.empty()) {
    d_kpoints_.resize(env_spec_.kpoints.size());
    detail::upload_fp64_array<T>(ctx, env_spec_.kpoints.data(), d_kpoints_.data(),
                                 env_spec_.kpoints.size());
  }
  if (!feat_spec_.z_scale.empty()) {
    d_z_scales_.upload(feat_spec_.z_scale.data(), feat_spec_.z_scale.size(), ctx.stream());
    ctx.synchronize();
  }
}

template <typename T>
void GpuFermiNet<T>::upload_params(CudaContext& ctx, const double* h_params) {
  ctx.bind_device();
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
}

template <typename T>
void GpuFermiNet<T>::download_params(CudaContext& ctx, double* h_params) const {
  ctx.bind_device();
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, num_params_);
}

// =============================================================================
// 1. Batched Primal Log-Wavefunction (`eval_log_psi_batch`)
// =============================================================================

template <typename T>
void GpuFermiNet<T>::eval_log_psi_chunk(CudaContext& ctx,
                                        std::size_t B_c,
                                        const T* d_R_c,
                                        T* d_sign_c,
                                        T* d_log_abs_c) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t npairs = ne * ne;
  const std::size_t n_par = na_spin * na_spin + nb_spin * nb_spin;
  const std::size_t n_anti = 2 * na_spin * nb_spin;
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t r0_0 = orb_spec_.active_spin_offsets[0];
  const std::size_t nc_0 = orb_spec_.active_spin_counts[0];
  const std::size_t r0_1 = (nch > 1) ? orb_spec_.active_spin_offsets[1] : 0;
  const std::size_t nc_1 = (nch > 1) ? orb_spec_.active_spin_counts[1] : 0;
  const T* P = d_params_.data();

  T* d_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms * 3) : nullptr;
  T* d_r_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms) : nullptr;
  T* d_ee = ctx.arena().alloc<T>(B_c * npairs * 3);
  T* d_r_ee = ctx.arena().alloc<T>(B_c * npairs);
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na_atoms, d_R_c, d_atoms_.data(), d_ae,
                                         d_r_ae, d_ee, d_r_ee);

  DeviceMatrixView<T> h1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, feat_spec_.d1_in);
  DeviceMatrixView<T> h2_full =
      make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, feat_spec_.d2_in);
  detail::cuda_eval_input_features_primal_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()), d_ae, d_r_ae,
      d_ee, d_r_ee, h1.data(), h2_full.data());

  DeviceMatrixView<T> h2_par{}, h2_anti{};
  if (cfg_.separate_spin_channels) {
    h2_par = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, feat_spec_.d2_in);
    h2_anti = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, feat_spec_.d2_in);
    const std::size_t tot = B_c * npairs * feat_spec_.d2_in;
    split_spin_pairs_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, na_spin, nb_spin, feat_spec_.d2_in, h2_full.data(), h2_par.data(), h2_anti.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceMatrixView<T> nuc_emb{}, h_ei{};
  if (has_nuclear_emb_) {
    nuc_emb = make_device_arena_matrix<T>(ctx.arena(), na_atoms, cfg_.nuclear_embedding_dim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_charges_.data(), na_atoms, 1),
                  ConstDeviceMatrixView<T>(P + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim),
                  nuc_emb);
    add_row_bias_fn_kernel<T>
        <<<static_cast<unsigned int>((nuc_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            nuc_emb.data(), na_atoms, cfg_.nuclear_embedding_dim, P + nuclear_layer_.off_b);
    FERMINET_CUDA_LAUNCH_CHECK();
    const std::size_t dei0 = feat_spec_.d1_in / na_atoms;
    h_ei = DeviceMatrixView<T>(h1.data(), B_c * ne * na_atoms, dei0);
  }

  auto build_sym = [&](const net::FermiNetWavefunction::StreamLayerRef& sl,
                       DeviceMatrixView<T> f_sym_out) {
    const T* h2_emb_ptr = nullptr;
    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      DeviceMatrixView<T> e1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      blas::gemm<T>(ctx, h1,
                    ConstDeviceMatrixView<T>(P + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb),
                    e1);
      DeviceMatrixView<T> e2 = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      if (!cfg_.separate_spin_channels) {
        blas::gemm<T>(ctx, h2_full,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                      e2);
      } else {
        DeviceMatrixView<T> e2p = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, demb);
        DeviceMatrixView<T> e2a = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, demb);
        blas::gemm<T>(ctx, h2_par,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                      e2p);
        blas::gemm<T>(ctx, h2_anti,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb),
                      e2a);
        combine_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((e2.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, na_spin, nb_spin, demb, e2p.data(), e2a.data(), e2.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      schnet_ee_mul_primal_kernel<T>
          <<<static_cast<unsigned int>((e2.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, e1.data(), e2.data(), e2.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h2_emb_ptr = e2.data();
    } else if (cfg_.separate_spin_channels) {
      DeviceMatrixView<T> comb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_in);
      combine_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((comb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_spin, nb_spin, sl.d2_in, h2_par.data(), h2_anti.data(), comb.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h2_emb_ptr = comb.data();
    } else {
      h2_emb_ptr = h2_full.data();
    }

    const T* aux_ptr = nullptr;
    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      DeviceMatrixView<T> ei_p = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, demb);
      DeviceMatrixView<T> ion_p = make_device_arena_matrix<T>(ctx.arena(), na_atoms, demb);
      DeviceMatrixView<T> aux = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      blas::gemm<T>(ctx, h_ei, ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb),
                    ei_p);
      blas::gemm<T>(ctx, nuc_emb,
                    ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb),
                    ion_p);
      schnet_enuc_primal_kernel<T>
          <<<static_cast<unsigned int>((aux.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na_atoms, demb, ei_p.data(), ion_p.data(), aux.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      aux_ptr = aux.data();
    }

    construct_symmetric_features_primal_kernel<T>
        <<<static_cast<unsigned int>((f_sym_out.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, sl.d2_emb, sl.daux, h1.data(),
            h2_emb_ptr, aux_ptr, f_sym_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  auto apply_tanh_res = [&](ConstDeviceMatrixView<T> prev,
                            const net::FermiNetWavefunction::LinearLayerRef& lr) {
    DeviceMatrixView<T> nxt = make_device_arena_matrix<T>(ctx.arena(), prev.rows(), lr.out_dim);
    blas::gemm<T>(ctx, prev, ConstDeviceMatrixView<T>(P + lr.off_w, lr.in_dim, lr.out_dim), nxt);
    tanh_bias_res_primal_kernel<T>
        <<<static_cast<unsigned int>((nxt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            nxt.data(), P + lr.off_b, prev.data(), prev.cols() == lr.out_dim, nullptr, nxt.data(),
            prev.rows(), lr.out_dim);
    FERMINET_CUDA_LAUNCH_CHECK();
    return nxt;
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const auto& sl = stream_layers_[l];
    DeviceMatrixView<T> f_sym = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_sym_in);
    build_sym(sl, f_sym);

    DeviceMatrixView<T> h1_next = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    blas::gemm<T>(ctx, f_sym, ConstDeviceMatrixView<T>(P + sl.single.off_w, sl.d1_sym_in, sl.d1_out),
                  h1_next);
    tanh_bias_res_primal_kernel<T>
        <<<static_cast<unsigned int>((h1_next.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            h1_next.data(), P + sl.single.off_b, h1.data(), sl.d1_in == sl.d1_out, nullptr,
            h1_next.data(), B_c * ne, sl.d1_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    h1 = h1_next;

    if (sl.has_double) {
      if (!cfg_.separate_spin_channels) {
        h2_full = apply_tanh_res(h2_full, sl.doubles[0]);
      } else {
        h2_par = apply_tanh_res(h2_par, sl.doubles[0]);
        h2_anti = apply_tanh_res(h2_anti, sl.doubles[1]);
      }
    }
    if (sl.has_electron_ion) {
      DeviceMatrixView<T> hei_nxt =
          make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, sl.dei_out);
      blas::gemm<T>(ctx, h_ei,
                    ConstDeviceMatrixView<T>(P + sl.electron_ion.off_w, sl.dei_in, sl.dei_out),
                    hei_nxt);
      add_row_bias_fn_kernel<T>
          <<<static_cast<unsigned int>((hei_nxt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              hei_nxt.data(), B_c * ne * na_atoms, sl.dei_out, P + sl.electron_ion.off_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ei = hei_nxt;
    }
  }

  ConstDeviceMatrixView<T> h_to_orb = h1;
  if (cfg_.use_last_layer) {
    DeviceMatrixView<T> f_last =
        make_device_arena_matrix<T>(ctx.arena(), B_c * ne, orb_spec_.d_orb_in);
    build_sym(stream_layers_[num_layers], f_last);
    h_to_orb = f_last;
  }

  const std::size_t s_idx = this->active_state();
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  detail::cuda_eval_orbitals_and_slater_primal_batch<T>(
      ctx, B_c, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(), s_scale, h_to_orb, d_ae,
      d_r_ae, d_ee, d_r_ee, d_sign_c, d_log_abs_c, s_idx);
}

template <typename T>
void GpuFermiNet<T>::eval_log_psi_batch(CudaContext& ctx,
                                        std::size_t B,
                                        const T* d_R,
                                        T* d_sign,
                                        T* d_log_abs) const {
  ctx.bind_device();
  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t chunk = this->log_psi_chunk_size_;
  this->walker_chunks(ctx, B, chunk, this->Forward, 0,
                      [&](std::size_t b0, std::size_t B_c) {
    eval_log_psi_chunk(ctx, B_c, d_R + b0 * D,
                       (d_sign != nullptr) ? (d_sign + b0) : nullptr,
                       (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr);
  });
}

// =============================================================================
// 2. Batched Forward-Laplacian Jet (`eval_jet_batch`, 5-Plane Relative 2e Stream!)
// =============================================================================

template <typename T>
void GpuFermiNet<T>::eval_jet_chunk(CudaContext& ctx,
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
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t D = 3 * ne;
  const std::size_t planes = D + 2;
  const std::size_t npairs = ne * ne;
  const std::size_t n_par = na_spin * na_spin + nb_spin * nb_spin;
  const std::size_t n_anti = 2 * na_spin * nb_spin;
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t r0_0 = orb_spec_.active_spin_offsets[0];
  const std::size_t nc_0 = orb_spec_.active_spin_counts[0];
  const std::size_t r0_1 = (nch > 1) ? orb_spec_.active_spin_offsets[1] : 0;
  const std::size_t nc_1 = (nch > 1) ? orb_spec_.active_spin_counts[1] : 0;
  const T* P = d_params_.data();

  const auto fp = detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data());
  DeviceJetView<T> h1_jet =
      make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, feat_spec_.d1_in);
  DeviceJetView<T> ae_loc_5p =
      (na_atoms > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na_atoms, 3)
                     : DeviceJetView<T>{};
  DeviceJetView<T> rae_loc_5p =
      (na_atoms > 0) ? make_device_arena_jet<T>(ctx.arena(), B_c * ne, 3, na_atoms, 1)
                     : DeviceJetView<T>{};
  detail::cuda_build_one_electron_feature_jet_batch<T>(
      ctx, B_c, fp, d_R_c, d_atoms_.data(), d_metric_c, h1_jet, ae_loc_5p, rae_loc_5p);

  const bool use_rel_5p = cfg_.schnet_electron_electron_convolutions.empty();
  detail::GpuPairMetricMap* d_pair_maps = nullptr;
  DeviceJetView<T> h2_jet;

  if (use_rel_5p) {
    h2_jet = make_device_arena_jet<T>(ctx.arena(), B_c * npairs, 3, 1, feat_spec_.d2_in);
    if (d_metric_c != nullptr) {
      d_pair_maps = ctx.arena().alloc<detail::GpuPairMetricMap>(B_c * npairs);
    }
    detail::cuda_build_two_electron_rel_feature_jet_batch<T>(ctx, B_c, fp, d_R_c, d_metric_c,
                                                             h2_jet, d_pair_maps);
  } else {
    h2_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, npairs, feat_spec_.d2_in);
    detail::cuda_build_two_electron_full_feature_jet_batch<T>(ctx, B_c, fp, d_R_c, d_metric_c,
                                                              h2_jet);
  }

  DeviceJetView<T> h2_par_jet{}, h2_anti_jet{};
  if (cfg_.separate_spin_channels) {
    if (use_rel_5p) {
      h2_par_jet = make_device_arena_jet<T>(ctx.arena(), B_c * n_par, 3, 1, feat_spec_.d2_in);
      h2_anti_jet = make_device_arena_jet<T>(ctx.arena(), B_c * n_anti, 3, 1, feat_spec_.d2_in);
      const std::size_t stride = 5 * feat_spec_.d2_in;
      split_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((B_c * npairs * stride + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, na_spin, nb_spin, stride, h2_jet.data(), h2_par_jet.data(),
                             h2_anti_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      h2_par_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, n_par, feat_spec_.d2_in);
      h2_anti_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, n_anti, feat_spec_.d2_in);
      split_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((h2_jet.total_size() + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c * planes, na_spin, nb_spin, feat_spec_.d2_in, h2_jet.data(),
                             h2_par_jet.data(), h2_anti_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  DeviceMatrixView<T> nuc_emb{};
  DeviceJetView<T> hei_jet{};
  if (has_nuclear_emb_) {
    nuc_emb = make_device_arena_matrix<T>(ctx.arena(), na_atoms, cfg_.nuclear_embedding_dim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_charges_.data(), na_atoms, 1),
                  ConstDeviceMatrixView<T>(P + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim),
                  nuc_emb);
    add_row_bias_fn_kernel<T>
        <<<static_cast<unsigned int>((nuc_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            nuc_emb.data(), na_atoms, cfg_.nuclear_embedding_dim, P + nuclear_layer_.off_b);
    FERMINET_CUDA_LAUNCH_CHECK();
    hei_jet = h1_jet.reshape_tokens(ne * na_atoms, feat_spec_.d1_in / na_atoms);
  }

  auto build_sym_jet = [&](const net::FermiNetWavefunction::StreamLayerRef& sl,
                           DeviceJetView<T> f_sym_out) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(f_sym_out.data(), 0, f_sym_out.total_size() * sizeof(T), ctx.stream()));

    DeviceJetView<T> aux_jet{};
    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      DeviceJetView<T> ei_p = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne * na_atoms, demb);
      cuda_linear_jet<T>(ctx, hei_jet,
                         ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb),
                         nullptr, ei_p);
      DeviceMatrixView<T> ion_p = make_device_arena_matrix<T>(ctx.arena(), na_atoms, demb);
      blas::gemm<T>(ctx, nuc_emb,
                    ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb),
                    ion_p);
      aux_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, demb);
      schnet_enuc_jet_kernel<T>
          <<<static_cast<unsigned int>((aux_jet.total_size() + 255) / 256), 256, 0,
             ctx.stream()>>>(na_atoms, ei_p, ion_p.data(), aux_jet);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const std::size_t active_cols = (1 + nch) * sl.d1_in + sl.daux;
    if (active_cols > 0) {
      const std::size_t tot_h1 = B_c * planes * ne * active_cols;
      assemble_h1_g1_aux_jet_kernel<T>
          <<<static_cast<unsigned int>((tot_h1 + 255) / 256), 256, 0, ctx.stream()>>>(
              nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, sl.d2_emb, sl.daux, h1_jet, aux_jet,
              f_sym_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (use_rel_5p) {
      DeviceJetView<T> h2_comb_5p = h2_jet;
      if (cfg_.separate_spin_channels) {
        h2_comb_5p = make_device_arena_jet<T>(ctx.arena(), B_c * npairs, 3, 1, sl.d2_in);
        const std::size_t stride = 5 * sl.d2_in;
        combine_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((B_c * npairs * stride + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, na_spin, nb_spin, stride, h2_par_jet.data(),
                               h2_anti_jet.data(), h2_comb_5p.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      for (std::size_t s = 0; s < nch; ++s) {
        const std::size_t r0 = orb_spec_.active_spin_offsets[s];
        const std::size_t nc = orb_spec_.active_spin_counts[s];
        const std::size_t col_off = (1 + nch) * sl.d1_in + s * sl.d2_in;
        const std::size_t tot_g2 = B_c * ne * sl.d2_in;
        reduce_and_scatter_rel_h2_to_fsym_jet_kernel<T>
            <<<static_cast<unsigned int>((tot_g2 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, r0, r0 + nc, col_off, sl.d2_in, h2_comb_5p, d_pair_maps,
                d_metric_c != nullptr, f_sym_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      DeviceJetView<T> e1 = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, demb);
      cuda_linear_jet<T>(ctx, h1_jet,
                         ConstDeviceMatrixView<T>(P + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb),
                         nullptr, e1);
      DeviceJetView<T> e2 = make_device_arena_jet<T>(ctx.arena(), B_c, D, npairs, demb);
      if (!cfg_.separate_spin_channels) {
        cuda_linear_jet<T>(ctx, h2_jet,
                           ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                           nullptr, e2);
      } else {
        DeviceJetView<T> e2p = make_device_arena_jet<T>(ctx.arena(), B_c, D, n_par, demb);
        DeviceJetView<T> e2a = make_device_arena_jet<T>(ctx.arena(), B_c, D, n_anti, demb);
        cuda_linear_jet<T>(ctx, h2_par_jet,
                           ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                           nullptr, e2p);
        cuda_linear_jet<T>(ctx, h2_anti_jet,
                           ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb),
                           nullptr, e2a);
        combine_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((e2.total_size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c * planes, na_spin, nb_spin, demb, e2p.data(), e2a.data(), e2.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      DeviceJetView<T> e1_tile = make_device_arena_jet<T>(ctx.arena(), B_c, D, npairs, demb);
      tile_e1_jet_to_pairs_kernel<T>
          <<<static_cast<unsigned int>((e1_tile.total_size() + 255) / 256), 256, 0, ctx.stream()>>>(
              e1, e1_tile);
      FERMINET_CUDA_LAUNCH_CHECK();
      cuda_mul_jet<T>(ctx, e1_tile, e2, e2);
      for (std::size_t s = 0; s < nch; ++s) {
        const std::size_t r0 = orb_spec_.active_spin_offsets[s];
        const std::size_t nc = orb_spec_.active_spin_counts[s];
        const std::size_t col_off = (1 + nch) * sl.d1_in + s * demb;
        const std::size_t tot_g2 = B_c * planes * ne * demb;
        reduce_full_h2_to_fsym_jet_kernel<T>
            <<<static_cast<unsigned int>((tot_g2 + 255) / 256), 256, 0, ctx.stream()>>>(
                r0, r0 + nc, col_off, e2, f_sym_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  };

  auto apply_double_jet = [&](ConstDeviceJetView<T> prev,
                              const net::FermiNetWavefunction::LinearLayerRef& lr) {
    DeviceJetView<T> nxt = make_device_arena_jet<T>(
        ctx.arena(), prev.batch_size(), prev.coord_dim(), prev.num_tokens(), lr.out_dim);
    cuda_linear_jet<T>(ctx, prev, ConstDeviceMatrixView<T>(P + lr.off_w, lr.in_dim, lr.out_dim),
                       P + lr.off_b, nxt);
    cuda_tanh_jet<T>(ctx, nxt, nxt);
    if (prev.channels() == lr.out_dim) {
      cuda_axpy_jet<T>(ctx, T(1), prev, nxt);
      cuda_scale_jet<T>(ctx, static_cast<T>(kInvSqrt2), nxt);
    }
    return nxt;
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const auto& sl = stream_layers_[l];
    DeviceJetView<T> f_sym = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, sl.d1_sym_in);
    build_sym_jet(sl, f_sym);

    DeviceJetView<T> h1_next = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, sl.d1_out);
    cuda_linear_jet<T>(ctx, f_sym,
                       ConstDeviceMatrixView<T>(P + sl.single.off_w, sl.d1_sym_in, sl.d1_out),
                       P + sl.single.off_b, h1_next);
    cuda_tanh_jet<T>(ctx, h1_next, h1_next);
    if (sl.d1_in == sl.d1_out) {
      cuda_axpy_jet<T>(ctx, T(1), h1_jet, h1_next);
      cuda_scale_jet<T>(ctx, static_cast<T>(kInvSqrt2), h1_next);
    }
    h1_jet = h1_next;

    if (sl.has_double) {
      if (!cfg_.separate_spin_channels) {
        h2_jet = apply_double_jet(h2_jet, sl.doubles[0]);
      } else {
        h2_par_jet = apply_double_jet(h2_par_jet, sl.doubles[0]);
        h2_anti_jet = apply_double_jet(h2_anti_jet, sl.doubles[1]);
      }
    }
    if (sl.has_electron_ion) {
      DeviceJetView<T> hei_nxt =
          make_device_arena_jet<T>(ctx.arena(), B_c, D, ne * na_atoms, sl.dei_out);
      cuda_linear_jet<T>(ctx, hei_jet,
                         ConstDeviceMatrixView<T>(P + sl.electron_ion.off_w, sl.dei_in, sl.dei_out),
                         P + sl.electron_ion.off_b, hei_nxt);
      hei_jet = hei_nxt;
    }
  }

  DeviceJetView<T> h_to_orb_jet = h1_jet;
  if (cfg_.use_last_layer) {
    h_to_orb_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, ne, orb_spec_.d_orb_in);
    build_sym_jet(stream_layers_[num_layers], h_to_orb_jet);
  }

  const std::size_t s_idx = this->active_state();
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  detail::cuda_eval_orbitals_and_slater_jet_batch<T>(
      ctx, B_c, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(), s_scale, h_to_orb_jet,
      ae_loc_5p, rae_loc_5p, d_R_c, d_metric_c, d_sign_c, d_log_abs_c, d_grad_c, d_lap_c, s_idx);
}

template <typename T>
void GpuFermiNet<T>::eval_jet_batch(CudaContext& ctx,
                                    std::size_t B,
                                    const T* d_R,
                                    T* d_sign,
                                    T* d_log_abs,
                                    T* d_grad_r,
                                    T* d_lap_r,
                                    const T* d_metric_chol_LT) const {
  ctx.bind_device();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t chunk = this->jet_chunk_size_;
  this->walker_chunks(ctx, B, chunk, this->Jet, d_metric_chol_LT != nullptr,
                      [&](std::size_t b0, std::size_t B_c) {
    eval_jet_chunk(ctx, B_c, d_R + b0 * D,
                   (d_sign != nullptr) ? (d_sign + b0) : nullptr,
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
void GpuFermiNet<T>::eval_param_grad_chunk(CudaContext& ctx,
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
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t npairs = ne * ne;
  const std::size_t n_par = na_spin * na_spin + nb_spin * nb_spin;
  const std::size_t n_anti = 2 * na_spin * nb_spin;
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t r0_0 = orb_spec_.active_spin_offsets[0];
  const std::size_t nc_0 = orb_spec_.active_spin_counts[0];
  const std::size_t r0_1 = (nch > 1) ? orb_spec_.active_spin_offsets[1] : 0;
  const std::size_t nc_1 = (nch > 1) ? orb_spec_.active_spin_counts[1] : 0;
  const T* P = d_params_.data();

  const bool use_unit_seed_O = !d_spring_O_c.empty() || (kfac_stats != nullptr);
  DeviceMatrixView<T> O_c = d_spring_O_c;
  if (use_unit_seed_O && O_c.empty()) {
    O_c = make_device_arena_matrix<T>(ctx.arena(), B_c, num_params_);
  }
  if (!O_c.empty()) {
    if (O_c.is_contiguous()) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(O_c.data(), 0, O_c.size() * sizeof(T), ctx.stream()));
    } else {
      zero_matrix_view_kernel<T>
          <<<static_cast<unsigned int>((O_c.size() + 255) / 256), 256, 0, ctx.stream()>>>(O_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  T* inner_dp = use_unit_seed_O ? nullptr : d_grad_params_acc;
  const T* inner_upstream = use_unit_seed_O ? nullptr : d_weights_c;

  // Forward pass with cached activations:
  struct LayerCache {
    DeviceMatrixView<T> h1_in;
    DeviceMatrixView<T> h2_full_in;
    DeviceMatrixView<T> h2_par_in;
    DeviceMatrixView<T> h2_anti_in;
    DeviceMatrixView<T> h_ei_in;
    DeviceMatrixView<T> e1_schnet;
    DeviceMatrixView<T> e2_schnet;
    DeviceMatrixView<T> ei_p_schnet;
    DeviceMatrixView<T> ion_p_schnet;
    DeviceMatrixView<T> f_sym;
    DeviceMatrixView<T> h1_tanh;
    DeviceMatrixView<T> h2_full_tanh;
    DeviceMatrixView<T> h2_par_tanh;
    DeviceMatrixView<T> h2_anti_tanh;
  };
  std::vector<LayerCache> caches(stream_layers_.size());

  T* d_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms * 3) : nullptr;
  T* d_r_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms) : nullptr;
  T* d_ee = ctx.arena().alloc<T>(B_c * npairs * 3);
  T* d_r_ee = ctx.arena().alloc<T>(B_c * npairs);
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na_atoms, d_R_c, d_atoms_.data(), d_ae,
                                         d_r_ae, d_ee, d_r_ee);

  DeviceMatrixView<T> h1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, feat_spec_.d1_in);
  DeviceMatrixView<T> h2_full =
      make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, feat_spec_.d2_in);
  detail::cuda_eval_input_features_primal_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()), d_ae, d_r_ae,
      d_ee, d_r_ee, h1.data(), h2_full.data());

  DeviceMatrixView<T> h2_par{}, h2_anti{};
  if (cfg_.separate_spin_channels) {
    h2_par = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, feat_spec_.d2_in);
    h2_anti = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, feat_spec_.d2_in);
    split_spin_pairs_kernel<T>
        <<<static_cast<unsigned int>((h2_full.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, na_spin, nb_spin, feat_spec_.d2_in, h2_full.data(), h2_par.data(), h2_anti.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceMatrixView<T> nuc_emb{}, h_ei{};
  if (has_nuclear_emb_) {
    nuc_emb = make_device_arena_matrix<T>(ctx.arena(), na_atoms, cfg_.nuclear_embedding_dim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_charges_.data(), na_atoms, 1),
                  ConstDeviceMatrixView<T>(P + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim),
                  nuc_emb);
    add_row_bias_fn_kernel<T>
        <<<static_cast<unsigned int>((nuc_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            nuc_emb.data(), na_atoms, cfg_.nuclear_embedding_dim, P + nuclear_layer_.off_b);
    FERMINET_CUDA_LAUNCH_CHECK();
    h_ei = DeviceMatrixView<T>(h1.data(), B_c * ne * na_atoms, feat_spec_.d1_in / na_atoms);
  }

  auto forward_convs = [&](std::size_t l, LayerCache& lc, DeviceMatrixView<T> f_sym_out) {
    const auto& sl = stream_layers_[l];
    lc.h1_in = h1;
    lc.h2_full_in = h2_full;
    lc.h2_par_in = h2_par;
    lc.h2_anti_in = h2_anti;
    lc.h_ei_in = h_ei;

    const T* h2_emb_ptr = nullptr;
    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      lc.e1_schnet = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      blas::gemm<T>(ctx, h1,
                    ConstDeviceMatrixView<T>(P + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb),
                    lc.e1_schnet);
      lc.e2_schnet = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      if (!cfg_.separate_spin_channels) {
        blas::gemm<T>(ctx, h2_full,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                      lc.e2_schnet);
      } else {
        DeviceMatrixView<T> e2p = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, demb);
        DeviceMatrixView<T> e2a = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, demb);
        blas::gemm<T>(ctx, h2_par,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                      e2p);
        blas::gemm<T>(ctx, h2_anti,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb),
                      e2a);
        combine_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((lc.e2_schnet.size() + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, na_spin, nb_spin, demb, e2p.data(), e2a.data(),
                               lc.e2_schnet.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      DeviceMatrixView<T> h2_emb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      schnet_ee_mul_primal_kernel<T>
          <<<static_cast<unsigned int>((h2_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, lc.e1_schnet.data(), lc.e2_schnet.data(), h2_emb.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h2_emb_ptr = h2_emb.data();
    } else if (cfg_.separate_spin_channels) {
      DeviceMatrixView<T> comb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_in);
      combine_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((comb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_spin, nb_spin, sl.d2_in, h2_par.data(), h2_anti.data(), comb.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h2_emb_ptr = comb.data();
    } else {
      h2_emb_ptr = h2_full.data();
    }

    const T* aux_ptr = nullptr;
    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      lc.ei_p_schnet = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, demb);
      lc.ion_p_schnet = make_device_arena_matrix<T>(ctx.arena(), na_atoms, demb);
      DeviceMatrixView<T> aux = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      blas::gemm<T>(ctx, h_ei, ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb),
                    lc.ei_p_schnet);
      blas::gemm<T>(ctx, nuc_emb,
                    ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb),
                    lc.ion_p_schnet);
      schnet_enuc_primal_kernel<T>
          <<<static_cast<unsigned int>((aux.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na_atoms, demb, lc.ei_p_schnet.data(), lc.ion_p_schnet.data(), aux.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      aux_ptr = aux.data();
    }

    construct_symmetric_features_primal_kernel<T>
        <<<static_cast<unsigned int>((f_sym_out.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, sl.d2_emb, sl.daux, h1.data(),
            h2_emb_ptr, aux_ptr, f_sym_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const auto& sl = stream_layers_[l];
    auto& lc = caches[l];
    lc.f_sym = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_sym_in);
    forward_convs(l, lc, lc.f_sym);

    lc.h1_tanh = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    DeviceMatrixView<T> h1_next = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    blas::gemm<T>(ctx, lc.f_sym,
                  ConstDeviceMatrixView<T>(P + sl.single.off_w, sl.d1_sym_in, sl.d1_out), h1_next);
    tanh_bias_res_primal_kernel<T>
        <<<static_cast<unsigned int>((h1_next.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            h1_next.data(), P + sl.single.off_b, h1.data(), sl.d1_in == sl.d1_out,
            lc.h1_tanh.data(), h1_next.data(), B_c * ne, sl.d1_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    h1 = h1_next;

    if (sl.has_double) {
      auto fwd_d = [&](ConstDeviceMatrixView<T> prev,
                       const net::FermiNetWavefunction::LinearLayerRef& lr,
                       DeviceMatrixView<T>& tanh_cache) {
        tanh_cache = make_device_arena_matrix<T>(ctx.arena(), prev.rows(), lr.out_dim);
        DeviceMatrixView<T> nxt = make_device_arena_matrix<T>(ctx.arena(), prev.rows(), lr.out_dim);
        blas::gemm<T>(ctx, prev, ConstDeviceMatrixView<T>(P + lr.off_w, lr.in_dim, lr.out_dim), nxt);
        tanh_bias_res_primal_kernel<T>
            <<<static_cast<unsigned int>((nxt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                nxt.data(), P + lr.off_b, prev.data(), prev.cols() == lr.out_dim, tanh_cache.data(),
                nxt.data(), prev.rows(), lr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
        return nxt;
      };
      if (!cfg_.separate_spin_channels) {
        h2_full = fwd_d(h2_full, sl.doubles[0], lc.h2_full_tanh);
      } else {
        h2_par = fwd_d(h2_par, sl.doubles[0], lc.h2_par_tanh);
        h2_anti = fwd_d(h2_anti, sl.doubles[1], lc.h2_anti_tanh);
      }
    }

    if (sl.has_electron_ion) {
      DeviceMatrixView<T> hei_nxt =
          make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, sl.dei_out);
      blas::gemm<T>(ctx, h_ei,
                    ConstDeviceMatrixView<T>(P + sl.electron_ion.off_w, sl.dei_in, sl.dei_out),
                    hei_nxt);
      add_row_bias_fn_kernel<T>
          <<<static_cast<unsigned int>((hei_nxt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              hei_nxt.data(), B_c * ne * na_atoms, sl.dei_out, P + sl.electron_ion.off_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ei = hei_nxt;
    }
  }

  ConstDeviceMatrixView<T> h_to_orb = h1;
  if (cfg_.use_last_layer) {
    DeviceMatrixView<T> f_last =
        make_device_arena_matrix<T>(ctx.arena(), B_c * ne, orb_spec_.d_orb_in);
    forward_convs(num_layers, caches[num_layers], f_last);
    h_to_orb = f_last;
  }

  // Head VJP (`orbital`, `envelope`, `jastrow`, `Warp-Slater`):
  DeviceMatrixView<T> dh_orb =
      make_device_arena_matrix<T>(ctx.arena(), B_c * ne, orb_spec_.d_orb_in);
  const std::size_t s_idx = this->active_state();
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  detail::cuda_eval_orbitals_and_slater_vjp_batch<T>(
      ctx, B_c, B_total, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(), s_scale, h_to_orb,
      d_ae, d_r_ae, d_ee, d_r_ee, inner_upstream, dh_orb, inner_dp, O_c, kfac_stats, d_sign_c,
      d_log_abs_c, s_idx);

  // Backprop through FermiNet streams:
  auto run_linear_bwd = [&](const net::FermiNetWavefunction::LinearLayerRef& lr,
                            std::size_t n_tok,
                            ConstDeviceMatrixView<T> X,
                            ConstDeviceMatrixView<T> dY,
                            DeviceMatrixView<T> dX,
                            bool accum_dx) {
    DeviceMatrixView<T> dW =
        (inner_dp != nullptr) ? DeviceMatrixView<T>(inner_dp + lr.off_w, lr.in_dim, lr.out_dim)
                              : DeviceMatrixView<T>{};
    T* db = (lr.has_bias && inner_dp != nullptr) ? (inner_dp + lr.off_b) : nullptr;
    detail::linear_vjp_chunked<T>(
        ctx, B_c, B_total, n_tok, X, ConstDeviceMatrixView<T>(P + lr.off_w, lr.in_dim, lr.out_dim),
        dY, dX, dW, db, true, accum_dx, kfac_stats, lr.blk_idx, lr.has_bias, O_c, lr.off_w,
        lr.off_b);
  };

  const std::size_t d1_final = cfg_.hidden_dims.back().first;
  const std::size_t d2_final =
      cfg_.use_last_layer ? cfg_.hidden_dims.back().second
                          : ((num_layers >= 2) ? cfg_.hidden_dims[num_layers - 2].second
                                               : feat_spec_.d2_in);
  const std::size_t dei_final =
      has_nuclear_emb_ ? stream_layers_[cfg_.use_last_layer ? num_layers : (num_layers - 1)].dei_in
                       : 0;

  DeviceMatrixView<T> dh1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d1_final);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dh1.data(), 0, dh1.size() * sizeof(T), ctx.stream()));

  DeviceMatrixView<T> dh2_full{}, dh2_par{}, dh2_anti{};
  if (!cfg_.separate_spin_channels) {
    dh2_full = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, d2_final);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh2_full.data(), 0, dh2_full.size() * sizeof(T), ctx.stream()));
  } else {
    dh2_par = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, d2_final);
    dh2_anti = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, d2_final);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh2_par.data(), 0, dh2_par.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh2_anti.data(), 0, dh2_anti.size() * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dhei{}, dnuc_b{};
  if (has_nuclear_emb_) {
    dhei = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, dei_final);
    dnuc_b = make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, cfg_.nuclear_embedding_dim);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dhei.data(), 0, dhei.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dnuc_b.data(), 0, dnuc_b.size() * sizeof(T), ctx.stream()));
  }

  auto backward_convs = [&](std::size_t l,
                            ConstDeviceMatrixView<T> df,
                            DeviceMatrixView<T>& dh1_acc,
                            DeviceMatrixView<T>& dh2_acc,
                            DeviceMatrixView<T>& dh2p_acc,
                            DeviceMatrixView<T>& dh2a_acc,
                            DeviceMatrixView<T>& dhei_acc) {
    const auto& sl = stream_layers_[l];
    const auto& lc = caches[l];
    const std::size_t d_sym = df.cols();

    sym_features_vjp_dh1_kernel<T>
        <<<static_cast<unsigned int>((dh1_acc.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, d_sym, df.data(), dh1_acc.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    DeviceMatrixView<T> dh2_emb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_emb);
    sym_features_vjp_dh2_kernel<T>
        <<<static_cast<unsigned int>((dh2_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, sl.d2_emb, d_sym, df.data(),
            dh2_emb.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      DeviceMatrixView<T> dh_aux = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      extract_dh_aux_kernel<T>
          <<<static_cast<unsigned int>((dh_aux.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, (1 + nch) * sl.d1_in + nch * sl.d2_emb, demb, d_sym, df.data(),
              dh_aux.data());
      FERMINET_CUDA_LAUNCH_CHECK();

      DeviceMatrixView<T> dei_p =
          make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, demb);
      DeviceMatrixView<T> dion_p_b = make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, demb);
      schnet_enuc_vjp_kernel<T>
          <<<static_cast<unsigned int>((dion_p_b.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na_atoms, demb, lc.ei_p_schnet.data(), lc.ion_p_schnet.data(), dh_aux.data(),
              dei_p.data(), dion_p_b.data());
      FERMINET_CUDA_LAUNCH_CHECK();

      run_linear_bwd(sl.schnet_nuc.ei_proj, ne * na_atoms, lc.h_ei_in, dei_p, dhei_acc, true);

      DeviceMatrixView<T> nuc_tiled =
          make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, sl.schnet_nuc.nuc_dim);
      tile_rows_across_walkers_kernel<T>
          <<<static_cast<unsigned int>((nuc_tiled.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_atoms * sl.schnet_nuc.nuc_dim, nuc_emb.data(), nuc_tiled.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      run_linear_bwd(sl.schnet_nuc.ion_proj, na_atoms, nuc_tiled, dion_p_b, dnuc_b, true);
    }

    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      DeviceMatrixView<T> de1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      DeviceMatrixView<T> de2 = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      schnet_ee_mul_vjp_kernel<T>
          <<<static_cast<unsigned int>((de2.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, lc.e1_schnet.data(), lc.e2_schnet.data(), dh2_emb.data(), de1.data(),
              de2.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      schnet_ee_reduce_de1_kernel<T>
          <<<static_cast<unsigned int>((de1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, lc.e2_schnet.data(), dh2_emb.data(), de1.data());
FERMINET_CUDA_LAUNCH_CHECK();
      run_linear_bwd(sl.schnet_ee.single_proj, ne, lc.h1_in, de1, dh1_acc, true);

      if (!cfg_.separate_spin_channels) {
        run_linear_bwd(sl.schnet_ee.double_proj[0], npairs, lc.h2_full_in, de2, dh2_acc, true);
      } else {
        DeviceMatrixView<T> de2p = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, demb);
        DeviceMatrixView<T> de2a = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, demb);
        split_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((de2.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, na_spin, nb_spin, demb, de2.data(), de2p.data(), de2a.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        run_linear_bwd(sl.schnet_ee.double_proj[0], n_par, lc.h2_par_in, de2p, dh2p_acc, true);
        run_linear_bwd(sl.schnet_ee.double_proj[1], n_anti, lc.h2_anti_in, de2a, dh2a_acc, true);
      }
    } else if (!cfg_.separate_spin_channels) {
      blas::axpy<T>(ctx, dh2_emb.size(), T(1), dh2_emb.data(), dh2_acc.data());
    } else {
      DeviceMatrixView<T> dp_tmp = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, sl.d2_in);
      DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, sl.d2_in);
      split_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((dh2_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_spin, nb_spin, sl.d2_in, dh2_emb.data(), dp_tmp.data(), da_tmp.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::axpy<T>(ctx, dp_tmp.size(), T(1), dp_tmp.data(), dh2p_acc.data());
      blas::axpy<T>(ctx, da_tmp.size(), T(1), da_tmp.data(), dh2a_acc.data());
    }
  };

  if (cfg_.use_last_layer) {
    backward_convs(num_layers, dh_orb, dh1, dh2_full, dh2_par, dh2_anti, dhei);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dh1.data(), dh_orb.data(), dh1.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  for (std::size_t ll = num_layers; ll > 0; --ll) {
    const std::size_t l = ll - 1;
    const auto& sl = stream_layers_[l];
    const auto& lc = caches[l];

    DeviceMatrixView<T> dhei_prev{};
    if (has_nuclear_emb_) {
      dhei_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, sl.dei_in);
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dhei_prev.data(), 0, dhei_prev.size() * sizeof(T), ctx.stream()));
      if (sl.has_electron_ion) {
        run_linear_bwd(sl.electron_ion, ne * na_atoms, lc.h_ei_in, dhei, dhei_prev, false);
      }
    }

    DeviceMatrixView<T> dh2_prev{}, dh2p_prev{}, dh2a_prev{};
    if (!cfg_.separate_spin_channels) {
      dh2_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_in);
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dh2_prev.data(), 0, dh2_prev.size() * sizeof(T), ctx.stream()));
      if (sl.has_double) {
        const auto& lr = sl.doubles[0];
        const bool same2 = (sl.d2_in == sl.d2_out);
        DeviceMatrixView<T> dt = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_out);
        if (same2) {
          scale_vec_kernel<T>
              <<<static_cast<unsigned int>((dt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  static_cast<T>(kInvSqrt2), dh2_full.data(), dt.data(), dt.size());
          FERMINET_CUDA_LAUNCH_CHECK();
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(dh2_prev.data(), dt.data(), dt.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(dt.data(), dh2_full.data(), dt.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        DeviceMatrixView<T> dpre = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_out);
        cuda_tanh_vjp_from_output<T>(ctx, lc.h2_full_tanh.data(), dt.data(), dpre.data(),
                                     dpre.size(), false);
        run_linear_bwd(lr, npairs, lc.h2_full_in, dpre, dh2_prev, same2);
      }
    } else {
      dh2p_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, sl.d2_in);
      dh2a_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, sl.d2_in);
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dh2p_prev.data(), 0, dh2p_prev.size() * sizeof(T), ctx.stream()));
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dh2a_prev.data(), 0, dh2a_prev.size() * sizeof(T), ctx.stream()));
      if (sl.has_double) {
        auto bwd_spin_d = [&](const net::FermiNetWavefunction::LinearLayerRef& lr,
                              std::size_t n_tok,
                              ConstDeviceMatrixView<T> xin,
                              ConstDeviceMatrixView<T> tanh_c,
                              ConstDeviceMatrixView<T> dout,
                              DeviceMatrixView<T> dprev) {
          const bool same = (sl.d2_in == sl.d2_out);
          DeviceMatrixView<T> dt = make_device_arena_matrix<T>(ctx.arena(), B_c * n_tok, sl.d2_out);
          if (same) {
            scale_vec_kernel<T>
                <<<static_cast<unsigned int>((dt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    static_cast<T>(kInvSqrt2), dout.data(), dt.data(), dt.size());
            FERMINET_CUDA_LAUNCH_CHECK();
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(dprev.data(), dt.data(), dt.size() * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          } else {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(dt.data(), dout.data(), dt.size() * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
          DeviceMatrixView<T> dpre =
              make_device_arena_matrix<T>(ctx.arena(), B_c * n_tok, sl.d2_out);
          cuda_tanh_vjp_from_output<T>(ctx, tanh_c.data(), dt.data(), dpre.data(), dpre.size(),
                                       false);
          run_linear_bwd(lr, n_tok, xin, dpre, dprev, same);
        };
        bwd_spin_d(sl.doubles[0], n_par, lc.h2_par_in, lc.h2_par_tanh, dh2_par, dh2p_prev);
        bwd_spin_d(sl.doubles[1], n_anti, lc.h2_anti_in, lc.h2_anti_tanh, dh2_anti, dh2a_prev);
      }
    }

    // Backprop `single`:
    DeviceMatrixView<T> dh1_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_in);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh1_prev.data(), 0, dh1_prev.size() * sizeof(T), ctx.stream()));
    const bool same1 = (sl.d1_in == sl.d1_out);
    DeviceMatrixView<T> dt1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    if (same1) {
      scale_vec_kernel<T>
          <<<static_cast<unsigned int>((dt1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              static_cast<T>(kInvSqrt2), dh1.data(), dt1.data(), dt1.size());
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dh1_prev.data(), dt1.data(), dt1.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dt1.data(), dh1.data(), dt1.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    DeviceMatrixView<T> dpre1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    cuda_tanh_vjp_from_output<T>(ctx, lc.h1_tanh.data(), dt1.data(), dpre1.data(), dpre1.size(),
                                 false);
    DeviceMatrixView<T> df_sym = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_sym_in);
    run_linear_bwd(sl.single, ne, lc.f_sym, dpre1, df_sym, false);

    backward_convs(l, df_sym, dh1_prev, dh2_prev, dh2p_prev, dh2a_prev, dhei_prev);

    dh1 = dh1_prev;
    dh2_full = dh2_prev;
    dh2_par = dh2p_prev;
    dh2_anti = dh2a_prev;
    dhei = dhei_prev;
  }

  if (has_nuclear_emb_) {
    DeviceMatrixView<T> chg_tiled = make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, 1);
    tile_rows_across_walkers_kernel<T>
        <<<static_cast<unsigned int>((B_c * na_atoms + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, na_atoms, d_charges_.data(), chg_tiled.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    run_linear_bwd(nuclear_layer_, na_atoms, chg_tiled, dnuc_b, {}, false);
  }

  if (use_unit_seed_O) {
    if (kfac_stats != nullptr) {
      detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, O_c, *kfac_stats);
    }
    if (d_grad_params_acc != nullptr) {
      if (d_weights_c != nullptr) {
        blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), O_c.data(), O_c.ld(),
                      d_weights_c, first_chunk ? T(0) : T(1), d_grad_params_acc);
      } else {
        col_sum_matrix_view_kernel<T>
            <<<static_cast<unsigned int>((num_params_ + 255) / 256), 256, 0, ctx.stream()>>>(
                O_c, d_grad_params_acc, !first_chunk);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

template <typename T>
void GpuFermiNet<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                std::size_t B,
                                                const T* d_R,
                                                const T* d_walker_weights,
                                                T* d_grad_params_out,
                                                DeviceMatrixView<T> d_spring_O_out,
                                                DeviceKfacStats<T>* kfac_stats,
                                                T* d_sign_out,
                                                T* d_log_abs_out) const {
  ctx.bind_device();
  if (kfac_stats != nullptr) {
    if (kfac_stats->num_blocks() != blocks_.size()) {
      kfac_stats->init(blocks_);
    }
    kfac_stats->zero_async(ctx);
  }
  if (B == 0) {
    if (d_grad_params_out != nullptr && num_params_ > 0) {
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
    }
    return;
  }

  const bool use_unit_seed_O = !d_spring_O_out.empty() || (kfac_stats != nullptr);
  if (!use_unit_seed_O && d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }

  std::size_t chunk = this->vjp_chunk_size_;
  if (kfac_stats != nullptr && d_spring_O_out.empty() && num_params_ > 0) {
    const std::size_t max_o_rows =
        std::max<std::size_t>(16, (256ULL * 1024ULL * 1024ULL) / (num_params_ * sizeof(T)));
    chunk = std::min(chunk, max_o_rows);
  }

  const std::size_t D = 3 * sys_.num_electrons();
  this->walker_chunks(ctx, B, chunk, this->Vjp, this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out),
                      [&](std::size_t b0, std::size_t B_c) {
    DeviceMatrixView<T> O_sub =
        !d_spring_O_out.empty() ? d_spring_O_out.submatrix(b0, 0, B_c, num_params_)
                                : DeviceMatrixView<T>{};
    eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D,
                          (d_walker_weights != nullptr) ? (d_walker_weights + b0) : nullptr,
                          d_grad_params_out, b0 == 0, O_sub, kfac_stats,
                          (d_sign_out != nullptr) ? (d_sign_out + b0) : nullptr,
                          (d_log_abs_out != nullptr) ? (d_log_abs_out + b0) : nullptr);
  });
}

template <typename T>
double GpuFermiNet<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                    std::size_t B_c,
                                                    std::size_t B_total,
                                                    const T* d_R_c,
                                                    const T* d_target_alpha_c,
                                                    const T* d_target_beta_c,
                                                    T* d_grad_params_acc) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na_atoms = sys_.num_atoms();
  const std::size_t na_spin = sys_.n_alpha();
  const std::size_t nb_spin = sys_.n_beta();
  const std::size_t npairs = ne * ne;
  const std::size_t n_par = na_spin * na_spin + nb_spin * nb_spin;
  const std::size_t n_anti = 2 * na_spin * nb_spin;
  const std::size_t num_layers = cfg_.hidden_dims.size();
  const std::size_t nch = orb_spec_.active_spin_counts.size();
  const std::size_t r0_0 = orb_spec_.active_spin_offsets[0];
  const std::size_t nc_0 = orb_spec_.active_spin_counts[0];
  const std::size_t r0_1 = (nch > 1) ? orb_spec_.active_spin_offsets[1] : 0;
  const std::size_t nc_1 = (nch > 1) ? orb_spec_.active_spin_counts[1] : 0;
  const T* P = d_params_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);

  struct LayerCache {
    DeviceMatrixView<T> h1_in, h2_full_in, h2_par_in, h2_anti_in, h_ei_in;
    DeviceMatrixView<T> e1_schnet, e2_schnet, ei_p_schnet, ion_p_schnet;
    DeviceMatrixView<T> f_sym, h1_tanh, h2_full_tanh, h2_par_tanh, h2_anti_tanh;
  };
  std::vector<LayerCache> caches(stream_layers_.size());

  T* d_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms * 3) : nullptr;
  T* d_r_ae = (na_atoms > 0) ? ctx.arena().alloc<T>(B_c * ne * na_atoms) : nullptr;
  T* d_ee = ctx.arena().alloc<T>(B_c * npairs * 3);
  T* d_r_ee = ctx.arena().alloc<T>(B_c * npairs);
  detail::cuda_build_raw_coords_batch<T>(ctx, B_c, ne, na_atoms, d_R_c, d_atoms_.data(), d_ae,
                                         d_r_ae, d_ee, d_r_ee);

  DeviceMatrixView<T> h1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, feat_spec_.d1_in);
  DeviceMatrixView<T> h2_full =
      make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, feat_spec_.d2_in);
  detail::cuda_eval_input_features_primal_batch<T>(
      ctx, B_c, detail::GpuFeatureParams::from_spec(feat_spec_, d_z_scales_.data()), d_ae, d_r_ae,
      d_ee, d_r_ee, h1.data(), h2_full.data());

  DeviceMatrixView<T> h2_par{}, h2_anti{};
  if (cfg_.separate_spin_channels) {
    h2_par = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, feat_spec_.d2_in);
    h2_anti = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, feat_spec_.d2_in);
    split_spin_pairs_kernel<T>
        <<<static_cast<unsigned int>((h2_full.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, na_spin, nb_spin, feat_spec_.d2_in, h2_full.data(), h2_par.data(), h2_anti.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceMatrixView<T> nuc_emb{}, h_ei{};
  if (has_nuclear_emb_) {
    nuc_emb = make_device_arena_matrix<T>(ctx.arena(), na_atoms, cfg_.nuclear_embedding_dim);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_charges_.data(), na_atoms, 1),
                  ConstDeviceMatrixView<T>(P + nuclear_layer_.off_w, 1, cfg_.nuclear_embedding_dim),
                  nuc_emb);
    add_row_bias_fn_kernel<T>
        <<<static_cast<unsigned int>((nuc_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            nuc_emb.data(), na_atoms, cfg_.nuclear_embedding_dim, P + nuclear_layer_.off_b);
    FERMINET_CUDA_LAUNCH_CHECK();
    h_ei = DeviceMatrixView<T>(h1.data(), B_c * ne * na_atoms, feat_spec_.d1_in / na_atoms);
  }

  auto forward_convs = [&](std::size_t l, LayerCache& lc, DeviceMatrixView<T> f_sym_out) {
    const auto& sl = stream_layers_[l];
    lc.h1_in = h1;
    lc.h2_full_in = h2_full;
    lc.h2_par_in = h2_par;
    lc.h2_anti_in = h2_anti;
    lc.h_ei_in = h_ei;

    const T* h2_emb_ptr = nullptr;
    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      lc.e1_schnet = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      blas::gemm<T>(ctx, h1,
                    ConstDeviceMatrixView<T>(P + sl.schnet_ee.single_proj.off_w, sl.d1_in, demb),
                    lc.e1_schnet);
      lc.e2_schnet = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      if (!cfg_.separate_spin_channels) {
        blas::gemm<T>(ctx, h2_full,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                      lc.e2_schnet);
      } else {
        DeviceMatrixView<T> e2p = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, demb);
        DeviceMatrixView<T> e2a = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, demb);
        blas::gemm<T>(ctx, h2_par,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[0].off_w, sl.d2_in, demb),
                      e2p);
        blas::gemm<T>(ctx, h2_anti,
                      ConstDeviceMatrixView<T>(P + sl.schnet_ee.double_proj[1].off_w, sl.d2_in, demb),
                      e2a);
        combine_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((lc.e2_schnet.size() + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, na_spin, nb_spin, demb, e2p.data(), e2a.data(),
                               lc.e2_schnet.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      DeviceMatrixView<T> h2_emb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      schnet_ee_mul_primal_kernel<T>
          <<<static_cast<unsigned int>((h2_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, lc.e1_schnet.data(), lc.e2_schnet.data(), h2_emb.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h2_emb_ptr = h2_emb.data();
    } else if (cfg_.separate_spin_channels) {
      DeviceMatrixView<T> comb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_in);
      combine_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((comb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_spin, nb_spin, sl.d2_in, h2_par.data(), h2_anti.data(), comb.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h2_emb_ptr = comb.data();
    } else {
      h2_emb_ptr = h2_full.data();
    }

    const T* aux_ptr = nullptr;
    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      lc.ei_p_schnet = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, demb);
      lc.ion_p_schnet = make_device_arena_matrix<T>(ctx.arena(), na_atoms, demb);
      DeviceMatrixView<T> aux = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      blas::gemm<T>(ctx, h_ei, ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ei_proj.off_w, sl.dei_in, demb),
                    lc.ei_p_schnet);
      blas::gemm<T>(ctx, nuc_emb,
                    ConstDeviceMatrixView<T>(P + sl.schnet_nuc.ion_proj.off_w, sl.schnet_nuc.nuc_dim, demb),
                    lc.ion_p_schnet);
      schnet_enuc_primal_kernel<T>
          <<<static_cast<unsigned int>((aux.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na_atoms, demb, lc.ei_p_schnet.data(), lc.ion_p_schnet.data(), aux.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      aux_ptr = aux.data();
    }

    construct_symmetric_features_primal_kernel<T>
        <<<static_cast<unsigned int>((f_sym_out.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, sl.d2_emb, sl.daux, h1.data(),
            h2_emb_ptr, aux_ptr, f_sym_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  for (std::size_t l = 0; l < num_layers; ++l) {
    const auto& sl = stream_layers_[l];
    auto& lc = caches[l];
    lc.f_sym = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_sym_in);
    forward_convs(l, lc, lc.f_sym);

    lc.h1_tanh = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    DeviceMatrixView<T> h1_next = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    blas::gemm<T>(ctx, lc.f_sym,
                  ConstDeviceMatrixView<T>(P + sl.single.off_w, sl.d1_sym_in, sl.d1_out), h1_next);
    tanh_bias_res_primal_kernel<T>
        <<<static_cast<unsigned int>((h1_next.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            h1_next.data(), P + sl.single.off_b, h1.data(), sl.d1_in == sl.d1_out,
            lc.h1_tanh.data(), h1_next.data(), B_c * ne, sl.d1_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    h1 = h1_next;

    if (sl.has_double) {
      auto fwd_d = [&](ConstDeviceMatrixView<T> prev,
                       const net::FermiNetWavefunction::LinearLayerRef& lr,
                       DeviceMatrixView<T>& tanh_cache) {
        tanh_cache = make_device_arena_matrix<T>(ctx.arena(), prev.rows(), lr.out_dim);
        DeviceMatrixView<T> nxt = make_device_arena_matrix<T>(ctx.arena(), prev.rows(), lr.out_dim);
        blas::gemm<T>(ctx, prev, ConstDeviceMatrixView<T>(P + lr.off_w, lr.in_dim, lr.out_dim), nxt);
        tanh_bias_res_primal_kernel<T>
            <<<static_cast<unsigned int>((nxt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                nxt.data(), P + lr.off_b, prev.data(), prev.cols() == lr.out_dim, tanh_cache.data(),
                nxt.data(), prev.rows(), lr.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
        return nxt;
      };
      if (!cfg_.separate_spin_channels) {
        h2_full = fwd_d(h2_full, sl.doubles[0], lc.h2_full_tanh);
      } else {
        h2_par = fwd_d(h2_par, sl.doubles[0], lc.h2_par_tanh);
        h2_anti = fwd_d(h2_anti, sl.doubles[1], lc.h2_anti_tanh);
      }
    }

    if (sl.has_electron_ion) {
      DeviceMatrixView<T> hei_nxt =
          make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, sl.dei_out);
      blas::gemm<T>(ctx, h_ei,
                    ConstDeviceMatrixView<T>(P + sl.electron_ion.off_w, sl.dei_in, sl.dei_out),
                    hei_nxt);
      add_row_bias_fn_kernel<T>
          <<<static_cast<unsigned int>((hei_nxt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              hei_nxt.data(), B_c * ne * na_atoms, sl.dei_out, P + sl.electron_ion.off_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ei = hei_nxt;
    }
  }

  ConstDeviceMatrixView<T> h_to_orb = h1;
  if (cfg_.use_last_layer) {
    DeviceMatrixView<T> f_last =
        make_device_arena_matrix<T>(ctx.arena(), B_c * ne, orb_spec_.d_orb_in);
    forward_convs(num_layers, caches[num_layers], f_last);
    h_to_orb = f_last;
  }

  DeviceMatrixView<T> dh_orb =
      need_grad ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, orb_spec_.d_orb_in)
                : DeviceMatrixView<T>{};
  const double chunk_loss = detail::cuda_eval_orbitals_mse_vjp_batch<T>(
      ctx, B_c, B_total, orb_spec_, env_spec_, jas_spec_, P, d_kpoints_.data(), h_to_orb, d_ae,
      d_r_ae, d_ee, d_r_ee, d_target_alpha_c, d_target_beta_c, dh_orb, d_grad_params_acc);

  if (!need_grad) return chunk_loss;

  auto run_linear_bwd = [&](const net::FermiNetWavefunction::LinearLayerRef& lr,
                            std::size_t n_tok,
                            ConstDeviceMatrixView<T> X,
                            ConstDeviceMatrixView<T> dY,
                            DeviceMatrixView<T> dX,
                            bool accum_dx) {
    DeviceMatrixView<T> dW(d_grad_params_acc + lr.off_w, lr.in_dim, lr.out_dim);
    T* db = lr.has_bias ? (d_grad_params_acc + lr.off_b) : nullptr;
    cuda_linear_vjp_batched<T>(ctx, X, B_c, n_tok,
                               ConstDeviceMatrixView<T>(P + lr.off_w, lr.in_dim, lr.out_dim), dY,
                               dX, dW, db, true, accum_dx);
  };

  const std::size_t d1_final = cfg_.hidden_dims.back().first;
  const std::size_t d2_final =
      cfg_.use_last_layer ? cfg_.hidden_dims.back().second
                          : ((num_layers >= 2) ? cfg_.hidden_dims[num_layers - 2].second
                                               : feat_spec_.d2_in);
  const std::size_t dei_final =
      has_nuclear_emb_ ? stream_layers_[cfg_.use_last_layer ? num_layers : (num_layers - 1)].dei_in
                       : 0;

  DeviceMatrixView<T> dh1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d1_final);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dh1.data(), 0, dh1.size() * sizeof(T), ctx.stream()));

  DeviceMatrixView<T> dh2_full{}, dh2_par{}, dh2_anti{};
  if (!cfg_.separate_spin_channels) {
    dh2_full = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, d2_final);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh2_full.data(), 0, dh2_full.size() * sizeof(T), ctx.stream()));
  } else {
    dh2_par = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, d2_final);
    dh2_anti = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, d2_final);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh2_par.data(), 0, dh2_par.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh2_anti.data(), 0, dh2_anti.size() * sizeof(T), ctx.stream()));
  }

  DeviceMatrixView<T> dhei{}, dnuc_b{};
  if (has_nuclear_emb_) {
    dhei = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, dei_final);
    dnuc_b = make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, cfg_.nuclear_embedding_dim);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dhei.data(), 0, dhei.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dnuc_b.data(), 0, dnuc_b.size() * sizeof(T), ctx.stream()));
  }

  auto backward_convs = [&](std::size_t l,
                            ConstDeviceMatrixView<T> df,
                            DeviceMatrixView<T>& dh1_acc,
                            DeviceMatrixView<T>& dh2_acc,
                            DeviceMatrixView<T>& dh2p_acc,
                            DeviceMatrixView<T>& dh2a_acc,
                            DeviceMatrixView<T>& dhei_acc) {
    const auto& sl = stream_layers_[l];
    const auto& lc = caches[l];
    const std::size_t d_sym = df.cols();

    sym_features_vjp_dh1_kernel<T>
        <<<static_cast<unsigned int>((dh1_acc.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, d_sym, df.data(), dh1_acc.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    DeviceMatrixView<T> dh2_emb = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_emb);
    sym_features_vjp_dh2_kernel<T>
        <<<static_cast<unsigned int>((dh2_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, nch, r0_0, nc_0, r0_1, nc_1, sl.d1_in, sl.d2_emb, d_sym, df.data(),
            dh2_emb.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    if (sl.schnet_nuc.enabled) {
      const std::size_t demb = sl.schnet_nuc.emb_dim;
      DeviceMatrixView<T> dh_aux = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      extract_dh_aux_kernel<T>
          <<<static_cast<unsigned int>((dh_aux.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, (1 + nch) * sl.d1_in + nch * sl.d2_emb, demb, d_sym, df.data(),
              dh_aux.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      DeviceMatrixView<T> dei_p =
          make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, demb);
      DeviceMatrixView<T> dion_p_b = make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, demb);
      schnet_enuc_vjp_kernel<T>
          <<<static_cast<unsigned int>((dion_p_b.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na_atoms, demb, lc.ei_p_schnet.data(), lc.ion_p_schnet.data(), dh_aux.data(),
              dei_p.data(), dion_p_b.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      run_linear_bwd(sl.schnet_nuc.ei_proj, ne * na_atoms, lc.h_ei_in, dei_p, dhei_acc, true);
      DeviceMatrixView<T> nuc_tiled =
          make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, sl.schnet_nuc.nuc_dim);
      tile_rows_across_walkers_kernel<T>
          <<<static_cast<unsigned int>((nuc_tiled.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_atoms * sl.schnet_nuc.nuc_dim, nuc_emb.data(), nuc_tiled.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      run_linear_bwd(sl.schnet_nuc.ion_proj, na_atoms, nuc_tiled, dion_p_b, dnuc_b, true);
    }

    if (sl.schnet_ee.enabled) {
      const std::size_t demb = sl.schnet_ee.emb_dim;
      DeviceMatrixView<T> de1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, demb);
      DeviceMatrixView<T> de2 = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, demb);
      schnet_ee_mul_vjp_kernel<T>
          <<<static_cast<unsigned int>((de2.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, lc.e1_schnet.data(), lc.e2_schnet.data(), dh2_emb.data(), de1.data(),
              de2.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      schnet_ee_reduce_de1_kernel<T>
          <<<static_cast<unsigned int>((de1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, demb, lc.e2_schnet.data(), dh2_emb.data(), de1.data());
FERMINET_CUDA_LAUNCH_CHECK();
      run_linear_bwd(sl.schnet_ee.single_proj, ne, lc.h1_in, de1, dh1_acc, true);
      if (!cfg_.separate_spin_channels) {
        run_linear_bwd(sl.schnet_ee.double_proj[0], npairs, lc.h2_full_in, de2, dh2_acc, true);
      } else {
        DeviceMatrixView<T> de2p = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, demb);
        DeviceMatrixView<T> de2a = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, demb);
        split_spin_pairs_kernel<T>
            <<<static_cast<unsigned int>((de2.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, na_spin, nb_spin, demb, de2.data(), de2p.data(), de2a.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        run_linear_bwd(sl.schnet_ee.double_proj[0], n_par, lc.h2_par_in, de2p, dh2p_acc, true);
        run_linear_bwd(sl.schnet_ee.double_proj[1], n_anti, lc.h2_anti_in, de2a, dh2a_acc, true);
      }
    } else if (!cfg_.separate_spin_channels) {
      blas::axpy<T>(ctx, dh2_emb.size(), T(1), dh2_emb.data(), dh2_acc.data());
    } else {
      DeviceMatrixView<T> dp_tmp = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, sl.d2_in);
      DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, sl.d2_in);
      split_spin_pairs_kernel<T>
          <<<static_cast<unsigned int>((dh2_emb.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na_spin, nb_spin, sl.d2_in, dh2_emb.data(), dp_tmp.data(), da_tmp.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::axpy<T>(ctx, dp_tmp.size(), T(1), dp_tmp.data(), dh2p_acc.data());
      blas::axpy<T>(ctx, da_tmp.size(), T(1), da_tmp.data(), dh2a_acc.data());
    }
  };

  if (cfg_.use_last_layer) {
    backward_convs(num_layers, dh_orb, dh1, dh2_full, dh2_par, dh2_anti, dhei);
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dh1.data(), dh_orb.data(), dh1.size() * sizeof(T),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }

  for (std::size_t ll = num_layers; ll > 0; --ll) {
    const std::size_t l = ll - 1;
    const auto& sl = stream_layers_[l];
    const auto& lc = caches[l];

    DeviceMatrixView<T> dhei_prev{};
    if (has_nuclear_emb_) {
      dhei_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * ne * na_atoms, sl.dei_in);
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dhei_prev.data(), 0, dhei_prev.size() * sizeof(T), ctx.stream()));
      if (sl.has_electron_ion) {
        run_linear_bwd(sl.electron_ion, ne * na_atoms, lc.h_ei_in, dhei, dhei_prev, false);
      }
    }

    DeviceMatrixView<T> dh2_prev{}, dh2p_prev{}, dh2a_prev{};
    if (!cfg_.separate_spin_channels) {
      dh2_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_in);
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dh2_prev.data(), 0, dh2_prev.size() * sizeof(T), ctx.stream()));
      if (sl.has_double) {
        const auto& lr = sl.doubles[0];
        const bool same2 = (sl.d2_in == sl.d2_out);
        DeviceMatrixView<T> dt = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_out);
        if (same2) {
          scale_vec_kernel<T>
              <<<static_cast<unsigned int>((dt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  static_cast<T>(kInvSqrt2), dh2_full.data(), dt.data(), dt.size());
          FERMINET_CUDA_LAUNCH_CHECK();
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(dh2_prev.data(), dt.data(), dt.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(dt.data(), dh2_full.data(), dt.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        DeviceMatrixView<T> dpre = make_device_arena_matrix<T>(ctx.arena(), B_c * npairs, sl.d2_out);
        cuda_tanh_vjp_from_output<T>(ctx, lc.h2_full_tanh.data(), dt.data(), dpre.data(),
                                     dpre.size(), false);
        run_linear_bwd(lr, npairs, lc.h2_full_in, dpre, dh2_prev, same2);
      }
    } else {
      dh2p_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * n_par, sl.d2_in);
      dh2a_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * n_anti, sl.d2_in);
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dh2p_prev.data(), 0, dh2p_prev.size() * sizeof(T), ctx.stream()));
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dh2a_prev.data(), 0, dh2a_prev.size() * sizeof(T), ctx.stream()));
      if (sl.has_double) {
        auto bwd_spin_d = [&](const net::FermiNetWavefunction::LinearLayerRef& lr,
                              std::size_t n_tok,
                              ConstDeviceMatrixView<T> xin,
                              ConstDeviceMatrixView<T> tanh_c,
                              ConstDeviceMatrixView<T> dout,
                              DeviceMatrixView<T> dprev) {
          const bool same = (sl.d2_in == sl.d2_out);
          DeviceMatrixView<T> dt = make_device_arena_matrix<T>(ctx.arena(), B_c * n_tok, sl.d2_out);
          if (same) {
            scale_vec_kernel<T>
                <<<static_cast<unsigned int>((dt.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    static_cast<T>(kInvSqrt2), dout.data(), dt.data(), dt.size());
            FERMINET_CUDA_LAUNCH_CHECK();
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(dprev.data(), dt.data(), dt.size() * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          } else {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(dt.data(), dout.data(), dt.size() * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          }
          DeviceMatrixView<T> dpre =
              make_device_arena_matrix<T>(ctx.arena(), B_c * n_tok, sl.d2_out);
          cuda_tanh_vjp_from_output<T>(ctx, tanh_c.data(), dt.data(), dpre.data(), dpre.size(),
                                       false);
          run_linear_bwd(lr, n_tok, xin, dpre, dprev, same);
        };
        bwd_spin_d(sl.doubles[0], n_par, lc.h2_par_in, lc.h2_par_tanh, dh2_par, dh2p_prev);
        bwd_spin_d(sl.doubles[1], n_anti, lc.h2_anti_in, lc.h2_anti_tanh, dh2_anti, dh2a_prev);
      }
    }

    DeviceMatrixView<T> dh1_prev = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_in);
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh1_prev.data(), 0, dh1_prev.size() * sizeof(T), ctx.stream()));
    const bool same1 = (sl.d1_in == sl.d1_out);
    DeviceMatrixView<T> dt1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    if (same1) {
      scale_vec_kernel<T>
          <<<static_cast<unsigned int>((dt1.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              static_cast<T>(kInvSqrt2), dh1.data(), dt1.data(), dt1.size());
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dh1_prev.data(), dt1.data(), dt1.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dt1.data(), dh1.data(), dt1.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    DeviceMatrixView<T> dpre1 = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_out);
    cuda_tanh_vjp_from_output<T>(ctx, lc.h1_tanh.data(), dt1.data(), dpre1.data(), dpre1.size(),
                                 false);
    DeviceMatrixView<T> df_sym = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, sl.d1_sym_in);
    run_linear_bwd(sl.single, ne, lc.f_sym, dpre1, df_sym, false);

    backward_convs(l, df_sym, dh1_prev, dh2_prev, dh2p_prev, dh2a_prev, dhei_prev);

    dh1 = dh1_prev;
    dh2_full = dh2_prev;
    dh2_par = dh2p_prev;
    dh2_anti = dh2a_prev;
    dhei = dhei_prev;
  }

  if (has_nuclear_emb_) {
    DeviceMatrixView<T> chg_tiled = make_device_arena_matrix<T>(ctx.arena(), B_c * na_atoms, 1);
    tile_rows_across_walkers_kernel<T>
        <<<static_cast<unsigned int>((B_c * na_atoms + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, na_atoms, d_charges_.data(), chg_tiled.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    run_linear_bwd(nuclear_layer_, na_atoms, chg_tiled, dnuc_b, {}, false);
  }

  return chunk_loss;
}

template <typename T>
double GpuFermiNet<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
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

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t K_state = orb_spec_.num_states;
  const std::size_t na = sys_.n_alpha();
  const std::size_t nb = sys_.n_beta();
  const std::size_t chunk = this->vjp_chunk_size_;

  double total_loss = 0.0;
  this->walker_chunks(ctx, B, chunk, this->Pretrain, d_grad_params_out != nullptr,
                      [&](std::size_t b0, std::size_t B_c) {
    const T* ta_c =
        (d_target_alpha != nullptr && na > 0) ? (d_target_alpha + b0 * K_state * na * na) : nullptr;
    const T* tb_c =
        (d_target_beta != nullptr && nb > 0) ? (d_target_beta + b0 * K_state * nb * nb) : nullptr;
    total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c, tb_c,
                                               d_grad_params_out);
  });
  return total_loss;
}

template class GpuFermiNet<float>;
template class GpuFermiNet<double>;

}  // namespace ferminet::cuda
