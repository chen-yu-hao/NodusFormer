#include "src/cuda/cuda_math_primitives.cuh"
#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ferminet::cuda::detail {

namespace {

constexpr std::size_t kStoPolyOrder = net::kStoMaxPolyOrder;  // 5

template <typename T>
__device__ __forceinline__ T warp_sum_t_env(T val) {
  return primitives::warp_sum(val);
}

template <typename T>
__global__ void accum_env_coord_vjp_warp_kernel(std::size_t B_c,
                                                std::size_t ne_tot,
                                                std::size_t row_off,
                                                std::size_t n_el,
                                                std::size_t D_out,
                                                ConstDeviceJetView<T> env_5p,
                                                const T* dEnv,
                                                T* grad_r_acc) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= B_c * n_el) return;

  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const T* eg0 = env_5p.grad_ptr(row, 0);
  const T* eg1 = env_5p.grad_ptr(row, 1);
  const T* eg2 = env_5p.grad_ptr(row, 2);
  const T* de = dEnv + row * D_out;

  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t m = lane; m < D_out; m += 32) {
    const T d = de[m];
    g0 += d * eg0[m];
    g1 += d * eg1[m];
    g2 += d * eg2[m];
  }
  const T s0 = warp_sum_t_env<T>(g0);
  const T s1 = warp_sum_t_env<T>(g1);
  const T s2 = warp_sum_t_env<T>(g2);
  if (lane == 0) {
    T* dst = grad_r_acc + (b * ne_tot + row_off + i_loc) * 3;
    dst[0] += s0;
    dst[1] += s1;
    dst[2] += s2;
  }
}

template <typename T>
__global__ void fill_const_kernel(T* dst, std::size_t n, T val) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = val;
}

template <typename T>
__global__ void add_row_bias_kernel(T* mat, std::size_t rows, std::size_t cols, const T* bias) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols) return;
  mat[idx] += bias[idx % cols];
}

template <typename T>
__global__ void elemwise_mul_inplace_kernel(T* a, const T* b, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) a[i] *= b[i];
}

template <typename T>
__global__ void reduce_rows_sum_accum_kernel(const T* mat,
                                             std::size_t rows,
                                             std::size_t cols,
                                             std::size_t ld,
                                             T* dst_acc) {
  const std::size_t c = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  double acc = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    acc += static_cast<double>(mat[r * ld + c]);
  }
  dst_acc[c] = static_cast<T>(static_cast<double>(dst_acc[c]) + acc);
}

template <typename T>
__global__ void copy_submat_to_spring_O_kernel(const T* src,
                                               std::size_t B_c,
                                               std::size_t cols,
                                               DeviceMatrixView<T> spring_dO,
                                               std::size_t col_off) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * cols) return;
  const std::size_t b = idx / cols;
  const std::size_t c = idx % cols;
  spring_dO(b, col_off + c) = src[idx];
}

template <typename T>
__global__ void square_params_kernel(const T* src, T* dst_sq, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const double v = static_cast<double>(src[i]);
    dst_sq[i] = static_cast<T>(v * v);
  }
}

// =============================================================================
// 1. Envelope Primal Kernels
// =============================================================================

template <typename T>
__global__ void env_isotropic_primal_kernel(std::size_t B_c,
                                            std::size_t ne_tot,
                                            std::size_t row_off,
                                            std::size_t n_el,
                                            std::size_t na,
                                            std::size_t D_out,
                                            const T* pi,
                                            const T* sigma,
                                            const T* r_ae_all,
                                            T* env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
  const T* r_ae = r_ae_all + bi_glob * na;

  T acc = T(0);
  for (std::size_t I = 0; I < na; ++I) {
    const T r = r_ae[I];
    const std::size_t pm = I * D_out + m;
    if constexpr (std::is_same_v<T, float>) {
      acc = fmaf(pi[pm], expf(-sigma[pm] * r), acc);
    } else {
      acc = fma(pi[pm], exp(-sigma[pm] * r), acc);
    }
  }
  env_out[idx] = acc;
}

template <typename T>
__global__ void env_diagonal_primal_kernel(std::size_t B_c,
                                           std::size_t ne_tot,
                                           std::size_t row_off,
                                           std::size_t n_el,
                                           std::size_t na,
                                           std::size_t D_out,
                                           const T* pi,
                                           const T* sigma,
                                           const T* ae_all,
                                           T* env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
  const T* ae_e = ae_all + bi_glob * na * 3;

  double acc = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double ux = static_cast<double>(ae_e[I * 3 + 0]);
    const double uy = static_cast<double>(ae_e[I * 3 + 1]);
    const double uz = static_cast<double>(ae_e[I * 3 + 2]);
    const double vx = ux * static_cast<double>(sigma[(I * 3 + 0) * D_out + m]);
    const double vy = uy * static_cast<double>(sigma[(I * 3 + 1) * D_out + m]);
    const double vz = uz * static_cast<double>(sigma[(I * 3 + 2) * D_out + m]);
    const double r = sqrt(vx * vx + vy * vy + vz * vz);
    acc += static_cast<double>(pi[I * D_out + m]) * exp(-r);
  }
  env_out[idx] = static_cast<T>(acc);
}

template <typename T, int kMode>  // 0 = Full, 1 = Sto, 2 = StoPoly
__global__ void env_aniso_primal_kernel(std::size_t B_c,
                                        std::size_t ne_tot,
                                        std::size_t row_off,
                                        std::size_t n_el,
                                        std::size_t na,
                                        std::size_t D_out,
                                        const T* pi,
                                        const T* sigma,
                                        const T* n_param,
                                        const T* ae_all,
                                        T* env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
  const T* ae_e = ae_all + bi_glob * na * 3;

  double acc = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double ux = static_cast<double>(ae_e[I * 3 + 0]);
    const double uy = static_cast<double>(ae_e[I * 3 + 1]);
    const double uz = static_cast<double>(ae_e[I * 3 + 2]);

    double u[3];
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      const double s0 = static_cast<double>(sigma[((0 * 3 + beta) * na + I) * D_out + m]);
      const double s1 = static_cast<double>(sigma[((1 * 3 + beta) * na + I) * D_out + m]);
      const double s2 = static_cast<double>(sigma[((2 * 3 + beta) * na + I) * D_out + m]);
      u[beta] = ux * s0 + uy * s1 + uz * s2;
    }
    const double r = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);

    if constexpr (kMode == 0) {
      acc += static_cast<double>(pi[I * D_out + m]) * exp(-r);
    } else if constexpr (kMode == 1) {
      const double p_val = static_cast<double>(pi[I * D_out + m]);
      if (p_val != 0.0) {
        const double r_safe = fmax(r, 1e-30);
        const double nu = exp(static_cast<double>(n_param[I * D_out + m]));
        acc += p_val * exp(-r_safe + nu * log(r_safe));
      }
    } else {
      const T* c = pi + (I * D_out + m) * kStoPolyOrder;
      const double c0 = static_cast<double>(c[0]);
      const double c1 = static_cast<double>(c[1]);
      const double c2 = static_cast<double>(c[2]);
      const double c3 = static_cast<double>(c[3]);
      const double c4 = static_cast<double>(c[4]);
      const double P = (((c4 * r + c3) * r + c2) * r + c1) * r + c0;
      acc += exp(-r) * P;
    }
  }
  env_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void env_multiwave_waves_primal_kernel(std::size_t B_c,
                                                  std::size_t ne_tot,
                                                  std::size_t row_off,
                                                  std::size_t n_el,
                                                  std::size_t na,
                                                  std::size_t nk,
                                                  const T* kpoints,
                                                  const T* ae_all,
                                                  T* waves_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * nk) return;

  const std::size_t q = idx % nk;
  const std::size_t row = idx / nk;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
  const T* ae_e = ae_all + bi_glob * na * 3;

  const double kx = static_cast<double>(kpoints[q * 3 + 0]);
  const double ky = static_cast<double>(kpoints[q * 3 + 1]);
  const double kz = static_cast<double>(kpoints[q * 3 + 2]);

  double sum_c = 0.0;
  double sum_s = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double ph = kx * static_cast<double>(ae_e[I * 3 + 0]) +
                      ky * static_cast<double>(ae_e[I * 3 + 1]) +
                      kz * static_cast<double>(ae_e[I * 3 + 2]);
    double sn = 0.0, cs = 0.0;
    sincos(ph, &sn, &cs);
    sum_c += cs;
    sum_s += sn;
  }
  waves_out[row * (2 * nk) + q] = static_cast<T>(sum_c);
  waves_out[row * (2 * nk) + nk + q] = static_cast<T>(sum_s);
}

// =============================================================================
// 2. Sparse 5-Plane Envelope Jet Kernels
// =============================================================================

template <typename T>
__global__ void env_isotropic_5p_jet_kernel(std::size_t B_c,
                                            std::size_t ne_tot,
                                            std::size_t row_off,
                                            std::size_t n_el,
                                            std::size_t na,
                                            std::size_t D_out,
                                            const T* pi,
                                            const T* sigma,
                                            ConstDeviceJetView<T> rae_loc_5p,
                                            DeviceJetView<T> env_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;

  double v = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0, lp = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double r = static_cast<double>(rae_loc_5p.val_ptr(bi_glob)[I]);
    const double rg0 = static_cast<double>(rae_loc_5p.grad_ptr(bi_glob, 0)[I]);
    const double rg1 = static_cast<double>(rae_loc_5p.grad_ptr(bi_glob, 1)[I]);
    const double rg2 = static_cast<double>(rae_loc_5p.grad_ptr(bi_glob, 2)[I]);
    const double rlp = static_cast<double>(rae_loc_5p.lap_ptr(bi_glob)[I]);

    const std::size_t pm = I * D_out + m;
    const double s = static_cast<double>(sigma[pm]);
    const double e = static_cast<double>(pi[pm]) * exp(-s * r);
    const double df = -s * e;
    const double d2f = s * s * e;
    const double rg_n2 = rg0 * rg0 + rg1 * rg1 + rg2 * rg2;

    v += e;
    g0 += df * rg0;
    g1 += df * rg1;
    g2 += df * rg2;
    lp += df * rlp + d2f * rg_n2;
  }

  env_5p_out.val_ptr(row)[m] = static_cast<T>(v);
  env_5p_out.grad_ptr(row, 0)[m] = static_cast<T>(g0);
  env_5p_out.grad_ptr(row, 1)[m] = static_cast<T>(g1);
  env_5p_out.grad_ptr(row, 2)[m] = static_cast<T>(g2);
  env_5p_out.lap_ptr(row)[m] = static_cast<T>(lp);
}

__device__ __forceinline__ void scaled_norm_5p_dev(const double u_val[3],
                                                   const double u_grad[3][3],
                                                   const double u_lap[3],
                                                   double& r_val,
                                                   double r_grad[3],
                                                   double& r_lap) {
  const double r2 = u_val[0] * u_val[0] + u_val[1] * u_val[1] + u_val[2] * u_val[2];
  const double r = sqrt(r2);
  r_val = r;
  if (r <= 1e-30) {
    r_grad[0] = 0.0;
    r_grad[1] = 0.0;
    r_grad[2] = 0.0;
    r_lap = 0.0;
    return;
  }
  const double inv_r = 1.0 / r;
  double gu_frob2 = 0.0;
  double gr_n2 = 0.0;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const double g0 = u_grad[d][0], g1 = u_grad[d][1], g2 = u_grad[d][2];
    gu_frob2 += g0 * g0 + g1 * g1 + g2 * g2;
    const double grd = (u_val[0] * g0 + u_val[1] * g1 + u_val[2] * g2) * inv_r;
    r_grad[d] = grd;
    gr_n2 += grd * grd;
  }
  const double u_dot_l = u_val[0] * u_lap[0] + u_val[1] * u_lap[1] + u_val[2] * u_lap[2];
  r_lap = (gu_frob2 + u_dot_l - gr_n2) * inv_r;
}

template <typename T>
__global__ void env_diagonal_5p_jet_kernel(std::size_t B_c,
                                           std::size_t ne_tot,
                                           std::size_t row_off,
                                           std::size_t n_el,
                                           std::size_t na,
                                           std::size_t D_out,
                                           const T* pi,
                                           const T* sigma,
                                           ConstDeviceJetView<T> ae_loc_5p,
                                           DeviceJetView<T> env_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;

  double v = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0, lp = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    double u_val[3], u_grad[3][3], u_lap[3];
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      const double sm = static_cast<double>(sigma[(I * 3 + a) * D_out + m]);
      u_val[a] = static_cast<double>(ae_loc_5p.val_ptr(bi_glob)[I * 3 + a]) * sm;
      u_grad[0][a] = static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, 0)[I * 3 + a]) * sm;
      u_grad[1][a] = static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, 1)[I * 3 + a]) * sm;
      u_grad[2][a] = static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, 2)[I * 3 + a]) * sm;
      u_lap[a] = static_cast<double>(ae_loc_5p.lap_ptr(bi_glob)[I * 3 + a]) * sm;
    }
    double r = 0.0, rg[3]{}, rlp = 0.0;
    scaled_norm_5p_dev(u_val, u_grad, u_lap, r, rg, rlp);
    const double e = static_cast<double>(pi[I * D_out + m]) * exp(-r);
    const double rg_n2 = rg[0] * rg[0] + rg[1] * rg[1] + rg[2] * rg[2];
    v += e;
    g0 += -e * rg[0];
    g1 += -e * rg[1];
    g2 += -e * rg[2];
    lp += -e * rlp + e * rg_n2;
  }

  env_5p_out.val_ptr(row)[m] = static_cast<T>(v);
  env_5p_out.grad_ptr(row, 0)[m] = static_cast<T>(g0);
  env_5p_out.grad_ptr(row, 1)[m] = static_cast<T>(g1);
  env_5p_out.grad_ptr(row, 2)[m] = static_cast<T>(g2);
  env_5p_out.lap_ptr(row)[m] = static_cast<T>(lp);
}

template <typename T, int kMode>  // 0 = Full, 1 = Sto, 2 = StoPoly
__global__ void env_aniso_5p_jet_kernel(std::size_t B_c,
                                        std::size_t ne_tot,
                                        std::size_t row_off,
                                        std::size_t n_el,
                                        std::size_t na,
                                        std::size_t D_out,
                                        const T* pi,
                                        const T* sigma,
                                        const T* n_param,
                                        ConstDeviceJetView<T> ae_loc_5p,
                                        DeviceJetView<T> env_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;

  double v = 0.0, g0 = 0.0, g1 = 0.0, g2 = 0.0, lp = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    double aev[3], aeg[3][3], ael[3];
#pragma unroll
    for (int alpha = 0; alpha < 3; ++alpha) {
      aev[alpha] = static_cast<double>(ae_loc_5p.val_ptr(bi_glob)[I * 3 + alpha]);
      aeg[0][alpha] = static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, 0)[I * 3 + alpha]);
      aeg[1][alpha] = static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, 1)[I * 3 + alpha]);
      aeg[2][alpha] = static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, 2)[I * 3 + alpha]);
      ael[alpha] = static_cast<double>(ae_loc_5p.lap_ptr(bi_glob)[I * 3 + alpha]);
    }

    double u_val[3]{0.0, 0.0, 0.0};
    double u_grad[3][3]{};
    double u_lap[3]{0.0, 0.0, 0.0};
#pragma unroll
    for (int alpha = 0; alpha < 3; ++alpha) {
#pragma unroll
      for (int beta = 0; beta < 3; ++beta) {
        const double s = static_cast<double>(sigma[((alpha * 3 + beta) * na + I) * D_out + m]);
        u_val[beta] += aev[alpha] * s;
        u_grad[0][beta] += aeg[0][alpha] * s;
        u_grad[1][beta] += aeg[1][alpha] * s;
        u_grad[2][beta] += aeg[2][alpha] * s;
        u_lap[beta] += ael[alpha] * s;
      }
    }

    double r = 0.0, rg[3]{}, rlp = 0.0;
    scaled_norm_5p_dev(u_val, u_grad, u_lap, r, rg, rlp);
    const double rg_n2 = rg[0] * rg[0] + rg[1] * rg[1] + rg[2] * rg[2];

    double f = 0.0, df = 0.0, d2f = 0.0;
    if constexpr (kMode == 0) {
      const double e = static_cast<double>(pi[I * D_out + m]) * exp(-r);
      f = e;
      df = -e;
      d2f = e;
    } else if constexpr (kMode == 1) {
      const double p_val = static_cast<double>(pi[I * D_out + m]);
      if (p_val == 0.0) continue;
      const double r_safe = fmax(r, 1e-30);
      const double nu = exp(static_cast<double>(n_param[I * D_out + m]));
      const double e = p_val * exp(-r_safe + nu * log(r_safe));
      const double inv_r = 1.0 / r_safe;
      const double g1_s = -1.0 + nu * inv_r;
      f = e;
      df = e * g1_s;
      d2f = e * (g1_s * g1_s - nu * inv_r * inv_r);
    } else {
      const T* c = pi + (I * D_out + m) * kStoPolyOrder;
      const double c0 = static_cast<double>(c[0]);
      const double c1 = static_cast<double>(c[1]);
      const double c2 = static_cast<double>(c[2]);
      const double c3 = static_cast<double>(c[3]);
      const double c4 = static_cast<double>(c[4]);
      const double P = (((c4 * r + c3) * r + c2) * r + c1) * r + c0;
      const double dP = ((4.0 * c4 * r + 3.0 * c3) * r + 2.0 * c2) * r + c1;
      const double d2P = (12.0 * c4 * r + 6.0 * c3) * r + 2.0 * c2;
      const double ex = exp(-r);
      f = ex * P;
      df = ex * (dP - P);
      d2f = ex * (d2P - 2.0 * dP + P);
    }

    v += f;
    g0 += df * rg[0];
    g1 += df * rg[1];
    g2 += df * rg[2];
    lp += df * rlp + d2f * rg_n2;
  }

  env_5p_out.val_ptr(row)[m] = static_cast<T>(v);
  env_5p_out.grad_ptr(row, 0)[m] = static_cast<T>(g0);
  env_5p_out.grad_ptr(row, 1)[m] = static_cast<T>(g1);
  env_5p_out.grad_ptr(row, 2)[m] = static_cast<T>(g2);
  env_5p_out.lap_ptr(row)[m] = static_cast<T>(lp);
}

template <typename T>
__global__ void env_multiwave_5p_waves_jet_kernel(std::size_t B_c,
                                                  std::size_t ne_tot,
                                                  std::size_t row_off,
                                                  std::size_t n_el,
                                                  std::size_t na,
                                                  std::size_t nk,
                                                  const T* kpoints,
                                                  ConstDeviceJetView<T> ae_loc_5p,
                                                  DeviceJetView<T> waves_5p_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * nk) return;

  const std::size_t q = idx % nk;
  const std::size_t row = idx / nk;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;

  const double kx = static_cast<double>(kpoints[q * 3 + 0]);
  const double ky = static_cast<double>(kpoints[q * 3 + 1]);
  const double kz = static_cast<double>(kpoints[q * 3 + 2]);

  double cv = 0.0, cg0 = 0.0, cg1 = 0.0, cg2 = 0.0, clp = 0.0;
  double sv = 0.0, sg0 = 0.0, sg1 = 0.0, sg2 = 0.0, slp = 0.0;

  for (std::size_t I = 0; I < na; ++I) {
    const double ux = static_cast<double>(ae_loc_5p.val_ptr(bi_glob)[I * 3 + 0]);
    const double uy = static_cast<double>(ae_loc_5p.val_ptr(bi_glob)[I * 3 + 1]);
    const double uz = static_cast<double>(ae_loc_5p.val_ptr(bi_glob)[I * 3 + 2]);
    const double ph = kx * ux + ky * uy + kz * uz;

    double ph_g[3];
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      ph_g[d] = kx * static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, d)[I * 3 + 0]) +
                ky * static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, d)[I * 3 + 1]) +
                kz * static_cast<double>(ae_loc_5p.grad_ptr(bi_glob, d)[I * 3 + 2]);
    }
    const double ph_lap = kx * static_cast<double>(ae_loc_5p.lap_ptr(bi_glob)[I * 3 + 0]) +
                          ky * static_cast<double>(ae_loc_5p.lap_ptr(bi_glob)[I * 3 + 1]) +
                          kz * static_cast<double>(ae_loc_5p.lap_ptr(bi_glob)[I * 3 + 2]);
    const double g2 = ph_g[0] * ph_g[0] + ph_g[1] * ph_g[1] + ph_g[2] * ph_g[2];
    double sn = 0.0, cs = 0.0;
    sincos(ph, &sn, &cs);

    cv += cs;
    cg0 += -sn * ph_g[0];
    cg1 += -sn * ph_g[1];
    cg2 += -sn * ph_g[2];
    clp += -sn * ph_lap - cs * g2;

    sv += sn;
    sg0 += cs * ph_g[0];
    sg1 += cs * ph_g[1];
    sg2 += cs * ph_g[2];
    slp += cs * ph_lap - sn * g2;
  }

  waves_5p_out.val_ptr(row)[q] = static_cast<T>(cv);
  waves_5p_out.grad_ptr(row, 0)[q] = static_cast<T>(cg0);
  waves_5p_out.grad_ptr(row, 1)[q] = static_cast<T>(cg1);
  waves_5p_out.grad_ptr(row, 2)[q] = static_cast<T>(cg2);
  waves_5p_out.lap_ptr(row)[q] = static_cast<T>(clp);

  waves_5p_out.val_ptr(row)[nk + q] = static_cast<T>(sv);
  waves_5p_out.grad_ptr(row, 0)[nk + q] = static_cast<T>(sg0);
  waves_5p_out.grad_ptr(row, 1)[nk + q] = static_cast<T>(sg1);
  waves_5p_out.grad_ptr(row, 2)[nk + q] = static_cast<T>(sg2);
  waves_5p_out.lap_ptr(row)[nk + q] = static_cast<T>(slp);
}

/// Step 1 of sparse 5-plane envelope fusion: update `val`, `lap`, and `grad[d_self + 0..2]`.
template <typename T>
__global__ void fuse_env_5p_self_kernel(std::size_t B_c,
                                        std::size_t row_off,
                                        std::size_t n_el,
                                        std::size_t D_out,
                                        ConstDeviceJetView<T> env_5p,
                                        DeviceJetView<T> target_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * n_el * D_out;
  if (idx >= total) return;

  const std::size_t m = idx % D_out;
  const std::size_t row = idx / D_out;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t d_self = 3 * (row_off + i_loc);
  const std::size_t off = i_loc * D_out + m;

  const double em = static_cast<double>(env_5p.val_ptr(row)[m]);
  const double eg0 = static_cast<double>(env_5p.grad_ptr(row, 0)[m]);
  const double eg1 = static_cast<double>(env_5p.grad_ptr(row, 1)[m]);
  const double eg2 = static_cast<double>(env_5p.grad_ptr(row, 2)[m]);
  const double elp = static_cast<double>(env_5p.lap_ptr(row)[m]);

  T* p_val = target_jet.val_ptr(b);
  T* p_lap = target_jet.lap_ptr(b);
  T* p_g0 = target_jet.grad_ptr(b, d_self + 0);
  T* p_g1 = target_jet.grad_ptr(b, d_self + 1);
  T* p_g2 = target_jet.grad_ptr(b, d_self + 2);

  const double pv = static_cast<double>(p_val[off]);
  const double pg0 = static_cast<double>(p_g0[off]);
  const double pg1 = static_cast<double>(p_g1[off]);
  const double pg2 = static_cast<double>(p_g2[off]);
  const double plp = static_cast<double>(p_lap[off]);

  p_lap[off] = static_cast<T>(plp * em + pv * elp + 2.0 * (pg0 * eg0 + pg1 * eg1 + pg2 * eg2));
  p_g0[off] = static_cast<T>(pg0 * em + pv * eg0);
  p_g1[off] = static_cast<T>(pg1 * em + pv * eg1);
  p_g2[off] = static_cast<T>(pg2 * em + pv * eg2);
  p_val[off] = static_cast<T>(pv * em);
}

/// Step 2 of sparse 5-plane envelope fusion: pure scalar multiply on all other `d != d_self..d_self+2`.
/// Each thread loads `em` ONCE into a register and multiplies a 16-plane slice along `d`.
template <typename T>
__global__ void fuse_env_5p_other_grads_kernel(std::size_t B_c,
                                               std::size_t row_off,
                                               std::size_t n_el,
                                               std::size_t D_coord,
                                               std::size_t D_out,
                                               ConstDeviceJetView<T> env_5p,
                                               DeviceJetView<T> target_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride_el = n_el * D_out;
  if (idx >= B_c * stride_el) return;

  const std::size_t d0 = static_cast<std::size_t>(blockIdx.y) * 16;
  const std::size_t d1 = (d0 + 16 < D_coord) ? (d0 + 16) : D_coord;

  const std::size_t m = idx % D_out;
  const std::size_t bi = idx / D_out;
  const std::size_t b = bi / n_el;
  const std::size_t i_loc = bi % n_el;

  const std::size_t d_self = 3 * (row_off + i_loc);
  const T em = env_5p.val_ptr(bi)[m];
  const std::size_t elem_off = i_loc * D_out + m;
  for (std::size_t d = d0; d < d1; ++d) {
    if (d >= d_self && d < d_self + 3) continue;
    target_jet.grad_ptr(b, d)[elem_off] *= em;
  }
}

// =============================================================================
// 3. Envelope Batched VJP Kernels (Per-Walker Deterministic Reduction + KFAC)
// =============================================================================

template <typename T>
__global__ void env_isotropic_vjp_per_walker_kernel(std::size_t B_c,
                                                    std::size_t ne_tot,
                                                    std::size_t row_off,
                                                    std::size_t n_el,
                                                    std::size_t na,
                                                    std::size_t D_out,
                                                    const T* pi,
                                                    const T* sigma,
                                                    const T* r_ae_all,
                                                    const T* dEnv,
                                                    T* dpi_b_out,
                                                    T* dsig_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz = na * D_out;
  if (idx >= B_c * sz) return;

  const std::size_t b = idx / sz;
  const std::size_t pm = idx % sz;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;

  const T pi_v = pi[pm];
  const T sig_v = sigma[pm];

  T g_pi = T(0);
  T g_sig = T(0);
  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
    const T r = r_ae_all[bi_glob * na + I];
    const T de = dEnv[(b * n_el + i_loc) * D_out + m];
    if constexpr (std::is_same_v<T, float>) {
      const float ex = expf(-sig_v * r);
      const float dex = de * ex;
      g_pi += dex;
      g_sig = fmaf(-dex * pi_v, r, g_sig);
    } else {
      const double ex = exp(-sig_v * r);
      const double dex = de * ex;
      g_pi += dex;
      g_sig = fma(-dex * pi_v, r, g_sig);
    }
  }
  dpi_b_out[idx] = g_pi;
  dsig_b_out[idx] = g_sig;
}

template <typename T>
__global__ void env_diagonal_vjp_per_walker_kernel(std::size_t B_c,
                                                   std::size_t ne_tot,
                                                   std::size_t row_off,
                                                   std::size_t n_el,
                                                   std::size_t na,
                                                   std::size_t D_out,
                                                   const T* pi,
                                                   const T* sigma,
                                                   const T* ae_all,
                                                   const T* dEnv,
                                                   T* dpi_b_out,
                                                   T* dsig_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz_pi = na * D_out;
  const std::size_t sz_sig = na * 3 * D_out;
  if (idx >= B_c * sz_pi) return;

  const std::size_t b = idx / sz_pi;
  const std::size_t pm = idx % sz_pi;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;

  const T pi_v = pi[pm];
  const T s0 = sigma[(I * 3 + 0) * D_out + m];
  const T s1 = sigma[(I * 3 + 1) * D_out + m];
  const T s2 = sigma[(I * 3 + 2) * D_out + m];

  T g_pi = T(0);
  T gs0 = T(0), gs1 = T(0), gs2 = T(0);
  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
    const T* ae_e = ae_all + (bi_glob * na + I) * 3;
    const T ux = ae_e[0], uy = ae_e[1], uz = ae_e[2];
    const T vx = ux * s0, vy = uy * s1, vz = uz * s2;
    const T de = dEnv[(b * n_el + i_loc) * D_out + m];
    if constexpr (std::is_same_v<T, float>) {
      const float r = sqrtf(vx * vx + vy * vy + vz * vz);
      const float ex = expf(-r);
      const float inv_r = (r > 1e-20f) ? (1.0f / r) : 0.0f;
      g_pi = fmaf(de, ex, g_pi);
      const float scale_e = -de * pi_v * ex;
      gs0 = fmaf(scale_e * (vx * inv_r), ux, gs0);
      gs1 = fmaf(scale_e * (vy * inv_r), uy, gs1);
      gs2 = fmaf(scale_e * (vz * inv_r), uz, gs2);
    } else {
      const double r = sqrt(vx * vx + vy * vy + vz * vz);
      const double ex = exp(-r);
      const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
      g_pi = fma(de, ex, g_pi);
      const double scale_e = -de * pi_v * ex;
      gs0 = fma(scale_e * (vx * inv_r), ux, gs0);
      gs1 = fma(scale_e * (vy * inv_r), uy, gs1);
      gs2 = fma(scale_e * (vz * inv_r), uz, gs2);
    }
  }

  dpi_b_out[idx] = g_pi;
  dsig_b_out[b * sz_sig + (I * 3 + 0) * D_out + m] = gs0;
  dsig_b_out[b * sz_sig + (I * 3 + 1) * D_out + m] = gs1;
  dsig_b_out[b * sz_sig + (I * 3 + 2) * D_out + m] = gs2;
}

template <typename T, int kMode>  // 0 = Full, 1 = Sto, 2 = StoPoly
__global__ void env_aniso_vjp_per_walker_kernel(std::size_t B_c,
                                                std::size_t ne_tot,
                                                std::size_t row_off,
                                                std::size_t n_el,
                                                std::size_t na,
                                                std::size_t D_out,
                                                const T* pi,
                                                const T* sigma,
                                                const T* n_param,
                                                const T* ae_all,
                                                const T* dEnv,
                                                T* dn_b_out,
                                                T* dpi_b_out,
                                                T* dsig_b_out,
                                                T* dU_all_atoms_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz_im = na * D_out;
  if (idx >= B_c * sz_im) return;

  const std::size_t b = idx / sz_im;
  const std::size_t im = idx % sz_im;
  const std::size_t I = im / D_out;
  const std::size_t m = im % D_out;

  double s_mat[3][3];
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      s_mat[alpha][beta] = static_cast<double>(sigma[((alpha * 3 + beta) * na + I) * D_out + m]);
    }
  }

  double g_n = 0.0;
  double g_pi[kStoPolyOrder]{0.0, 0.0, 0.0, 0.0, 0.0};
  double g_sig[3][3]{};

  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
    const T* ae_e = ae_all + (bi_glob * na + I) * 3;
    const double u_vec[3] = {static_cast<double>(ae_e[0]), static_cast<double>(ae_e[1]),
                             static_cast<double>(ae_e[2])};

    double um[3];
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      um[beta] = u_vec[0] * s_mat[0][beta] + u_vec[1] * s_mat[1][beta] + u_vec[2] * s_mat[2][beta];
    }
    const double r = sqrt(um[0] * um[0] + um[1] * um[1] + um[2] * um[2]);
    const double inv_r = (r > 1e-30) ? (1.0 / r) : 0.0;
    const double de = static_cast<double>(dEnv[(b * n_el + i_loc) * D_out + m]);

    double df_dr = 0.0;
    if constexpr (kMode == 0) {
      const double ex = exp(-r);
      g_pi[0] += de * ex;
      df_dr = -static_cast<double>(pi[im]) * ex;
    } else if constexpr (kMode == 1) {
      const double r_safe = fmax(r, 1e-30);
      const double nu = exp(static_cast<double>(n_param[im]));
      const double lnr = log(r_safe);
      const double ex = exp(-r_safe + nu * lnr);
      const double pi_v = static_cast<double>(pi[im]);
      g_pi[0] += de * ex;
      g_n += de * pi_v * ex * nu * lnr;
      df_dr = pi_v * ex * (-1.0 + nu / r_safe);
    } else {
      const T* c = pi + im * kStoPolyOrder;
      const double c0 = static_cast<double>(c[0]);
      const double c1 = static_cast<double>(c[1]);
      const double c2 = static_cast<double>(c[2]);
      const double c3 = static_cast<double>(c[3]);
      const double c4 = static_cast<double>(c[4]);
      const double ex = exp(-r);
      double rp = 1.0;
#pragma unroll
      for (std::size_t p = 0; p < kStoPolyOrder; ++p) {
        g_pi[p] += de * ex * rp;
        rp *= r;
      }
      const double P = (((c4 * r + c3) * r + c2) * r + c1) * r + c0;
      const double dP = ((4.0 * c4 * r + 3.0 * c3) * r + 2.0 * c2) * r + c1;
      df_dr = ex * (dP - P);
    }

    const double scale = de * df_dr * inv_r;
    const std::size_t row_bt = b * n_el + i_loc;
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      const double du = scale * um[beta];
      if (dU_all_atoms_out != nullptr) {
        // Layout: `[na, B_c * n_el, 3 * D_out]`
        dU_all_atoms_out[(I * (B_c * n_el) + row_bt) * (3 * D_out) +
                         static_cast<std::size_t>(beta) * D_out + m] = static_cast<T>(du);
      }
#pragma unroll
      for (int alpha = 0; alpha < 3; ++alpha) {
        g_sig[alpha][beta] += u_vec[alpha] * du;
      }
    }
  }

  if constexpr (kMode == 1) {
    dn_b_out[idx] = static_cast<T>(g_n);
  }
  if constexpr (kMode == 2) {
    const std::size_t base_pi = (b * sz_im + im) * kStoPolyOrder;
#pragma unroll
    for (std::size_t p = 0; p < kStoPolyOrder; ++p) {
      dpi_b_out[base_pi + p] = static_cast<T>(g_pi[p]);
    }
  } else {
    dpi_b_out[idx] = static_cast<T>(g_pi[0]);
  }

  const std::size_t sz_sig = 3 * 3 * sz_im;
#pragma unroll
  for (int alpha = 0; alpha < 3; ++alpha) {
#pragma unroll
    for (int beta = 0; beta < 3; ++beta) {
      const std::size_t isig = ((alpha * 3 + beta) * na + I) * D_out + m;
      dsig_b_out[b * sz_sig + isig] = static_cast<T>(g_sig[alpha][beta]);
    }
  }
}

template <typename T>
__global__ void gather_ae_atom_kernel(std::size_t B_c,
                                      std::size_t ne_tot,
                                      std::size_t row_off,
                                      std::size_t n_el,
                                      std::size_t na,
                                      std::size_t atom_I,
                                      const T* ae_all,
                                      T* ae_atom_out) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= B_c * n_el) return;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  const std::size_t bi_glob = b * ne_tot + row_off + i_loc;
  const T* src = ae_all + (bi_glob * na + atom_I) * 3;
  ae_atom_out[row * 3 + 0] = src[0];
  ae_atom_out[row * 3 + 1] = src[1];
  ae_atom_out[row * 3 + 2] = src[2];
}

template <typename T>
__global__ void env_multiwave_vjp_per_walker_kernel(std::size_t B_c,
                                                    std::size_t n_el,
                                                    std::size_t nk2,
                                                    std::size_t D_out,
                                                    const T* sigma,
                                                    const T* waves,
                                                    const T* dEnv,
                                                    T* dsig_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t sz = nk2 * D_out;
  if (idx >= B_c * sz) return;

  const std::size_t b = idx / sz;
  const std::size_t qm = idx % sz;
  const std::size_t q = qm / D_out;
  const std::size_t m = qm % D_out;
  const double sig_v = static_cast<double>(sigma[qm]);

  double acc = 0.0;
  for (std::size_t i_loc = 0; i_loc < n_el; ++i_loc) {
    const std::size_t row = b * n_el + i_loc;
    acc += 2.0 * static_cast<double>(waves[row * nk2 + q]) * sig_v *
           static_cast<double>(dEnv[row * D_out + m]);
  }
  dsig_b_out[idx] = static_cast<T>(acc);
}

// =============================================================================
// 4. Orbital Spin-Slice, Reshape/Transpose & Orbital-MSE Kernels
// =============================================================================

template <typename T>
__global__ void gather_spin_rows_kernel(std::size_t B_c,
                                        std::size_t ne_tot,
                                        std::size_t row_off,
                                        std::size_t n_el,
                                        std::size_t C,
                                        const T* src_all,
                                        T* dst_ch) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * n_el * C;
  if (idx >= total) return;
  const std::size_t c = idx % C;
  const std::size_t row = idx / C;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  dst_ch[idx] = src_all[(b * ne_tot + row_off + i_loc) * C + c];
}

template <typename T>
__global__ void scatter_add_spin_rows_kernel(std::size_t B_c,
                                             std::size_t ne_tot,
                                             std::size_t row_off,
                                             std::size_t n_el,
                                             std::size_t C,
                                             const T* src_ch,
                                             T* dst_all) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * n_el * C;
  if (idx >= total) return;
  const std::size_t c = idx % C;
  const std::size_t row = idx / C;
  const std::size_t b = row / n_el;
  const std::size_t i_loc = row % n_el;
  dst_all[(b * ne_tot + row_off + i_loc) * C + c] += src_ch[idx];
}

template <typename T>
__global__ void gather_spin_jet_kernel(std::size_t row_off,
                                       std::size_t n_el,
                                       ConstDeviceJetView<T> src_jet,
                                       DeviceJetView<T> dst_jet) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B_c = dst_jet.batch_size();
  const std::size_t planes = dst_jet.num_planes();
  const std::size_t C = dst_jet.channels();
  const std::size_t ne_tot = src_jet.num_tokens();
  const std::size_t total = B_c * planes * n_el * C;
  if (idx >= total) return;

  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t i_loc = rem % n_el;
  rem /= n_el;
  const std::size_t p = rem % planes;
  const std::size_t b = rem / planes;

  dst_jet.data()[idx] = src_jet.data()[((b * planes + p) * ne_tot + (row_off + i_loc)) * C + c];
}

/// Pack `phi_c` (`[B_c, planes, n_elec_ch, k_tot * n_col]`) for state `s_idx` into `A_jet`
/// (`[B_c, planes, K_det, N_mat * N_mat]`, `N_mat = nelec` for `full_det` else `n_elec_ch`).
template <typename T>
__global__ void pack_phi_jet_to_det_kernel(std::size_t B_c,
                                           std::size_t planes_copy,
                                           std::size_t dst_planes,
                                           std::size_t n_el,
                                           std::size_t row_off_in_mat,
                                           std::size_t k_tot,
                                           std::size_t s_idx,
                                           std::size_t K_det,
                                           std::size_t N_mat,
                                           const T* phi_c,
                                           std::size_t phi_planes,
                                           T* A_jet_data) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * planes_copy * n_el * K_det * N_mat;
  if (idx >= total) return;

  const std::size_t j = idx % N_mat;
  std::size_t rem = idx / N_mat;
  const std::size_t k = rem % K_det;
  rem /= K_det;
  const std::size_t i_loc = rem % n_el;
  rem /= n_el;
  const std::size_t p = rem % planes_copy;
  const std::size_t b = rem / planes_copy;

  const std::size_t src_cols = k_tot * N_mat;
  const std::size_t src_idx =
      ((b * phi_planes + p) * n_el + i_loc) * src_cols + (s_idx * K_det + k) * N_mat + j;
  const std::size_t r_mat = row_off_in_mat + i_loc;
  const std::size_t dst_idx =
      ((b * dst_planes + p) * K_det + k) * (N_mat * N_mat) + r_mat * N_mat + j;
  A_jet_data[dst_idx] = phi_c[src_idx];
}

// Pack a consecutive tile of (walker, determinant) matrices directly into
// the layout used by the FP64 Slater factorization.
template <typename T>
__global__ void pack_slater_matrix_tile(ConstDeviceJetView<T> phi, DeviceJetView<T> tile,
                                        std::size_t first, std::size_t determinants,
                                        std::size_t state, std::size_t row_offset, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = phi.num_tokens(), planes = tile.num_planes();
  if (idx >= tile.batch_size() * planes * rows * n) return;
  const std::size_t col = idx % n, row = idx / n % rows;
  const std::size_t plane = idx / (n * rows) % planes, m = idx / (n * rows * planes);
  const std::size_t bk = first + m;
  const T* src = phi.walker_ptr(bk / determinants) + plane * phi.flat_dim() + row * phi.channels();
  tile.walker_ptr(m)[plane * n * n + (row_offset + row) * n + col] =
      src[(state * determinants + bk % determinants) * n + col];
}

/// Unpack `d_A_bar` (`[B_c, K_det, N_mat, N_mat]`) for state `s_idx` into `dPhi_post_c`
/// (`[B_c, n_el, k_tot * N_mat]`), optionally multiplying by `d_walker_scale[b]`.
template <typename T>
__global__ void unpack_det_bar_to_dphi_kernel(std::size_t B_c,
                                              std::size_t n_el,
                                              std::size_t row_off_in_mat,
                                              std::size_t k_tot,
                                              std::size_t s_idx,
                                              std::size_t K_det,
                                              std::size_t N_mat,
                                              const T* A_bar,
                                              const T* walker_scale,
                                              T* dPhi_post_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * n_el * K_det * N_mat;
  if (idx >= total) return;

  const std::size_t j = idx % N_mat;
  std::size_t rem = idx / N_mat;
  const std::size_t k = rem % K_det;
  rem /= K_det;
  const std::size_t i_loc = rem % n_el;
  const std::size_t b = rem / n_el;

  const std::size_t r_mat = row_off_in_mat + i_loc;
  const std::size_t src_idx = ((b * K_det + k) * N_mat + r_mat) * N_mat + j;
  const std::size_t dst_cols = k_tot * N_mat;
  const std::size_t dst_idx = (b * n_el + i_loc) * dst_cols + (s_idx * K_det + k) * N_mat + j;
  const T sc = (walker_scale != nullptr) ? walker_scale[b] : T(1);
  dPhi_post_c[dst_idx] = A_bar[src_idx] * sc;
}

template <typename T>
__global__ void add_vec_inplace_kernel(const T* src, T* dst, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

/// Compute `j_scale[b] = exp(j_val[b] / ne)` across `B_c` walkers.
template <typename T>
__global__ void compute_jscale_kernel(std::size_t B_c,
                                      std::size_t ne,
                                      const T* j_val,
                                      T* j_scale_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;
  j_scale_out[b] =
      static_cast<T>(exp(static_cast<double>(j_val[b]) / static_cast<double>(ne)));
}

/// Batched MSE loss & orbital cotangent for `full_det = true`:
/// 1 thread per walker `b`: loops `(s, k, i, j)` in FP64 registers (`K_tot * N_e^2 <= 16 * 1024`),
/// writing `cot_full(b, s, k, i, j) = 2 * (O - T_scf) * inv_denom`, `loss_b[b]`, and `dL_dJ_b[b]`.
template <typename T>
__global__ void mse_full_det_loss_cot_kernel(std::size_t B_c,
                                             std::size_t K_state,
                                             std::size_t K_det,
                                             std::size_t ne,
                                             std::size_t na,
                                             std::size_t nb,
                                             double inv_denom,
                                             const T* unscaled_full,
                                             const T* j_scale,
                                             const T* target_alpha,
                                             const T* target_beta,
                                             T* cot_full_out,
                                             double* loss_b_out,
                                             T* dL_dJ_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;

  const double js = (j_scale != nullptr) ? static_cast<double>(j_scale[b]) : 1.0;
  const std::size_t k_tot = K_state * K_det;
  const std::size_t nn = ne * ne;

  double l_acc = 0.0;
  double dot_cot_o = 0.0;

  for (std::size_t s = 0; s < K_state; ++s) {
    const T* ta = (na > 0 && target_alpha != nullptr)
                      ? (target_alpha + (b * K_state + s) * na * na)
                      : nullptr;
    const T* tb = (nb > 0 && target_beta != nullptr)
                      ? (target_beta + (b * K_state + s) * nb * nb)
                      : nullptr;
    for (std::size_t k = 0; k < K_det; ++k) {
      const std::size_t sk = s * K_det + k;
      const std::size_t base = (b * k_tot + sk) * nn;
      for (std::size_t i = 0; i < ne; ++i) {
        for (std::size_t j = 0; j < ne; ++j) {
          double t_val = 0.0;
          if (i < na && j < na && ta != nullptr) {
            t_val = static_cast<double>(ta[i * na + j]);
          } else if (i >= na && j >= na && tb != nullptr) {
            t_val = static_cast<double>(tb[(i - na) * nb + (j - na)]);
          }
          const double o_val = static_cast<double>(unscaled_full[base + i * ne + j]) * js;
          const double diff = o_val - t_val;
          const double cot = 2.0 * diff * inv_denom;
          l_acc += diff * diff * inv_denom;
          dot_cot_o += cot * o_val;
          if (cot_full_out != nullptr) {
            cot_full_out[base + i * ne + j] = static_cast<T>(cot);
          }
        }
      }
    }
  }
  loss_b_out[b] = l_acc;
  if (dL_dJ_b_out != nullptr) {
    dL_dJ_b_out[b] = static_cast<T>(dot_cot_o / static_cast<double>(ne));
  }
}

/// Batched MSE loss & orbital cotangent for one spin block (`full_det = false`).
template <typename T>
__global__ void mse_spin_block_loss_cot_kernel(std::size_t B_c,
                                               std::size_t K_state,
                                               std::size_t K_det,
                                               std::size_t nc,
                                               std::size_t ne_tot,
                                               double inv_denom_c,
                                               const T* unscaled_c,
                                               const T* j_scale,
                                               const T* target_c,
                                               T* cot_c_out,
                                               double* loss_b_accum,
                                               T* dL_dJ_b_accum) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c) return;

  const double js = (j_scale != nullptr) ? static_cast<double>(j_scale[b]) : 1.0;
  const std::size_t k_tot = K_state * K_det;
  const std::size_t nnc = nc * nc;

  double l_acc = 0.0;
  double dot_cot_o = 0.0;

  for (std::size_t s = 0; s < K_state; ++s) {
    const T* tc = (target_c != nullptr) ? (target_c + (b * K_state + s) * nnc) : nullptr;
    for (std::size_t k = 0; k < K_det; ++k) {
      const std::size_t sk = s * K_det + k;
      const std::size_t base = (b * k_tot + sk) * nnc;
      for (std::size_t idx = 0; idx < nnc; ++idx) {
        const double t_val = (tc != nullptr) ? static_cast<double>(tc[idx]) : 0.0;
        const double o_val = static_cast<double>(unscaled_c[base + idx]) * js;
        const double diff = o_val - t_val;
        const double cot = 2.0 * diff * inv_denom_c;
        l_acc += diff * diff * inv_denom_c;
        dot_cot_o += cot * o_val;
        if (cot_c_out != nullptr) {
          cot_c_out[base + idx] = static_cast<T>(cot);
        }
      }
    }
  }
  loss_b_accum[b] += l_acc;
  if (dL_dJ_b_accum != nullptr) {
    dL_dJ_b_accum[b] = static_cast<T>(static_cast<double>(dL_dJ_b_accum[b]) +
                                      dot_cot_o / static_cast<double>(ne_tot));
  }
}

}  // namespace

// =============================================================================
// Envelope Launchers
// =============================================================================

template <typename T>
void cuda_eval_envelope_channel_primal_batch(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t nelec_tot,
                                             std::size_t row_offset,
                                             const net::EnvelopeSpec& spec,
                                             std::size_t ch_idx,
                                             const T* d_params,
                                             const T* d_kpoints,
                                             const T* d_ae_all,
                                             const T* d_r_ae_all,
                                             DeviceMatrixView<T> env_out) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t tot = B_c * n_el * D_out;
  if (tot == 0) return;

  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kNull:
      fill_const_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              env_out.data(), tot, T(1));
    FERMINET_CUDA_LAUNCH_CHECK();
      return;

    case net::EnvelopeKind::kIsotropic:
      env_isotropic_primal_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_r_ae_all, env_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
      return;

    case net::EnvelopeKind::kBottleneck: {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t nenv = spec.cfg.bottleneck_nenv;
      const std::size_t rows = B_c * n_el;
      DeviceMatrixView<T> bn = make_device_arena_matrix<T>(ctx.arena(), rows, nenv);
      env_isotropic_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * nenv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nenv, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_r_ae_all, bn.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, bn, ConstDeviceMatrixView<T>(d_params + cm.off_w, nenv, D_out), env_out);
      return;
    }

    case net::EnvelopeKind::kDiagonal:
      env_diagonal_primal_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_ae_all, env_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
      return;

    case net::EnvelopeKind::kFull:
      env_aniso_primal_kernel<T, 0>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, nullptr, d_ae_all, env_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
      return;

    case net::EnvelopeKind::kSto:
      env_aniso_primal_kernel<T, 1>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_params + cm.off_n, d_ae_all, env_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
      return;

    case net::EnvelopeKind::kStoPoly:
      env_aniso_primal_kernel<T, 2>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, nullptr, d_ae_all, env_out.data());
    FERMINET_CUDA_LAUNCH_CHECK();
      return;

    case net::EnvelopeKind::kPbcMultiwave: {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t nk = spec.kpoints.dim(0);
      const std::size_t rows = B_c * n_el;
      DeviceMatrixView<T> waves = make_device_arena_matrix<T>(ctx.arena(), rows, 2 * nk);
      DeviceMatrixView<T> sig_sq = make_device_arena_matrix<T>(ctx.arena(), 2 * nk, D_out);
      env_multiwave_waves_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * nk + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nk, d_kpoints, d_ae_all, waves.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      square_params_kernel<T>
          <<<static_cast<unsigned int>((2 * nk * D_out + 255) / 256), 256, 0, ctx.stream()>>>(
              d_params + cm.off_sigma, sig_sq.data(), 2 * nk * D_out);
FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, waves, sig_sq, env_out);
      return;
    }
  }
}

template <typename T>
void cuda_fuse_envelope_jet_sparse_batch(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t nelec_tot,
                                         std::size_t row_offset,
                                         const net::EnvelopeSpec& spec,
                                         std::size_t ch_idx,
                                         const T* d_params,
                                         const T* d_kpoints,
                                         ConstDeviceJetView<T> ae_loc_5p_all,
                                         ConstDeviceJetView<T> rae_loc_5p_all,
                                         DeviceJetView<T> target_jet) {
  if (spec.cfg.kind == net::EnvelopeKind::kNull || B_c == 0 || target_jet.empty()) return;

  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;

  DeviceArenaScope scope(ctx.arena());
  DeviceJetView<T> env_5p = make_device_arena_jet<T>(ctx.arena(), rows, 3, 1, D_out);

  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kNull:
      return;
    case net::EnvelopeKind::kIsotropic:
      env_isotropic_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, rae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kBottleneck: {
      const std::size_t nenv = spec.cfg.bottleneck_nenv;
      DeviceJetView<T> bn_5p = make_device_arena_jet<T>(ctx.arena(), rows, 3, 1, nenv);
      env_isotropic_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((rows * nenv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nenv, d_params + cm.off_pi,
              d_params + cm.off_sigma, rae_loc_5p_all, bn_5p);
      FERMINET_CUDA_LAUNCH_CHECK();
      cuda_linear_jet<T>(ctx, bn_5p, ConstDeviceMatrixView<T>(d_params + cm.off_w, nenv, D_out),
                         nullptr, env_5p);
      break;
    }
    case net::EnvelopeKind::kDiagonal:
      env_diagonal_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kFull:
      env_aniso_5p_jet_kernel<T, 0>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, nullptr, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kSto:
      env_aniso_5p_jet_kernel<T, 1>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_params + cm.off_n, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kStoPoly:
      env_aniso_5p_jet_kernel<T, 2>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, nullptr, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kPbcMultiwave: {
      const std::size_t nk = spec.kpoints.dim(0);
      DeviceJetView<T> waves_5p = make_device_arena_jet<T>(ctx.arena(), rows, 3, 1, 2 * nk);
      DeviceMatrixView<T> sig_sq = make_device_arena_matrix<T>(ctx.arena(), 2 * nk, D_out);
      env_multiwave_5p_waves_jet_kernel<T>
          <<<static_cast<unsigned int>((rows * nk + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nk, d_kpoints, ae_loc_5p_all, waves_5p);
      FERMINET_CUDA_LAUNCH_CHECK();
      square_params_kernel<T>
          <<<static_cast<unsigned int>((2 * nk * D_out + 255) / 256), 256, 0, ctx.stream()>>>(
              d_params + cm.off_sigma, sig_sq.data(), 2 * nk * D_out);
FERMINET_CUDA_LAUNCH_CHECK();
      cuda_linear_jet<T>(ctx, waves_5p, sig_sq, nullptr, env_5p);
      break;
    }
  }

  fuse_env_5p_self_kernel<T>
      <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, row_offset, n_el, D_out, env_5p, target_jet);
  FERMINET_CUDA_LAUNCH_CHECK();

  const std::size_t D_coord = target_jet.coord_dim();
  if (D_coord > 0) {
    const dim3 grid_other(static_cast<unsigned int>((tot + 255) / 256),
                          static_cast<unsigned int>((D_coord + 15) / 16));
    fuse_env_5p_other_grads_kernel<T><<<grid_other, 256, 0, ctx.stream()>>>(
        B_c, row_offset, n_el, D_coord, D_out, env_5p, target_jet);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void cuda_accum_envelope_coord_vjp_batch(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t nelec_tot,
                                         std::size_t row_offset,
                                         const net::EnvelopeSpec& spec,
                                         std::size_t ch_idx,
                                         const T* d_params,
                                         const T* d_kpoints,
                                         ConstDeviceJetView<T> ae_loc_5p_all,
                                         ConstDeviceJetView<T> rae_loc_5p_all,
                                         ConstDeviceMatrixView<T> dEnv,
                                         T* d_grad_r_acc) {
  if (spec.cfg.kind == net::EnvelopeKind::kNull || B_c == 0 || d_grad_r_acc == nullptr ||
      dEnv.empty()) {
    return;
  }

  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;
  if (tot == 0) return;

  DeviceArenaScope scope(ctx.arena());
  DeviceJetView<T> env_5p = make_device_arena_jet<T>(ctx.arena(), rows, 3, 1, D_out);

  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kNull:
      return;
    case net::EnvelopeKind::kIsotropic:
      env_isotropic_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, rae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kBottleneck: {
      const std::size_t nenv = spec.cfg.bottleneck_nenv;
      DeviceJetView<T> bn_5p = make_device_arena_jet<T>(ctx.arena(), rows, 3, 1, nenv);
      env_isotropic_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((rows * nenv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nenv, d_params + cm.off_pi,
              d_params + cm.off_sigma, rae_loc_5p_all, bn_5p);
      FERMINET_CUDA_LAUNCH_CHECK();
      cuda_linear_jet<T>(ctx, bn_5p, ConstDeviceMatrixView<T>(d_params + cm.off_w, nenv, D_out),
                         nullptr, env_5p);
      break;
    }
    case net::EnvelopeKind::kDiagonal:
      env_diagonal_5p_jet_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kFull:
      env_aniso_5p_jet_kernel<T, 0>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, nullptr, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kSto:
      env_aniso_5p_jet_kernel<T, 1>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_params + cm.off_n, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kStoPoly:
      env_aniso_5p_jet_kernel<T, 2>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, nullptr, ae_loc_5p_all, env_5p);
    FERMINET_CUDA_LAUNCH_CHECK();
      break;
    case net::EnvelopeKind::kPbcMultiwave: {
      const std::size_t nk = spec.kpoints.dim(0);
      DeviceJetView<T> waves_5p = make_device_arena_jet<T>(ctx.arena(), rows, 3, 1, 2 * nk);
      DeviceMatrixView<T> sig_sq = make_device_arena_matrix<T>(ctx.arena(), 2 * nk, D_out);
      env_multiwave_5p_waves_jet_kernel<T>
          <<<static_cast<unsigned int>((rows * nk + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nk, d_kpoints, ae_loc_5p_all, waves_5p);
      FERMINET_CUDA_LAUNCH_CHECK();
      square_params_kernel<T>
          <<<static_cast<unsigned int>((2 * nk * D_out + 255) / 256), 256, 0, ctx.stream()>>>(
              d_params + cm.off_sigma, sig_sq.data(), 2 * nk * D_out);
FERMINET_CUDA_LAUNCH_CHECK();
      cuda_linear_jet<T>(ctx, waves_5p, sig_sq, nullptr, env_5p);
      break;
    }
  }

  const unsigned int w_blocks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  accum_env_coord_vjp_warp_kernel<T><<<w_blocks, 128, 0, ctx.stream()>>>(
      B_c, nelec_tot, row_offset, n_el, D_out, env_5p, dEnv.data(), d_grad_r_acc);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void cuda_eval_envelope_channel_vjp_batch(CudaContext& ctx,
                                          std::size_t B_c,
                                          std::size_t B_total,
                                          std::size_t nelec_tot,
                                          std::size_t row_offset,
                                          const net::EnvelopeSpec& spec,
                                          std::size_t ch_idx,
                                          const T* d_params,
                                          const T* d_kpoints,
                                          const T* d_ae_all,
                                          const T* d_r_ae_all,
                                          ConstDeviceMatrixView<T> X_pre_env,
                                          ConstDeviceMatrixView<T> dY,
                                          DeviceMatrixView<T> dX_out,
                                          T* d_grad_params_acc,
                                          DeviceMatrixView<T> spring_dO,
                                          DeviceKfacStats<T>* kfac_stats,
                                          const T* d_walker_weights) {
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;
  if (tot == 0) return;

  if (spec.cfg.kind == net::EnvelopeKind::kNull) {
    if (!dX_out.empty() && dX_out.data() != dY.data()) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(dX_out.data(), dY.data(), tot * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return;
  }

  DeviceArenaScope scope(ctx.arena());
  DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
  cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, nelec_tot, row_offset, spec, ch_idx,
                                             d_params, d_kpoints, d_ae_all, d_r_ae_all, env_mat);

  DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
  cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_mat.data(), dY.data(),
                  dX_out.empty() ? nullptr : dX_out.data(), dEnv.data(), tot, false);

  auto commit_block = [&](const T* d_per_w, std::size_t off, std::size_t sz, std::size_t blk_idx) {
    commit_per_walker_param_block<T>(ctx, B_c, B_total, d_per_w, off, sz, d_walker_weights,
                                     d_grad_params_acc, spring_dO, kfac_stats, blk_idx);
  };

  switch (spec.cfg.kind) {
    case net::EnvelopeKind::kNull:
      return;

    case net::EnvelopeKind::kIsotropic: {
      const std::size_t sz = na * D_out;
      T* dpi_b = ctx.arena().alloc<T>(B_c * sz);
      T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
      env_isotropic_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_r_ae_all, dEnv.data(), dpi_b, dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
      return;
    }

    case net::EnvelopeKind::kBottleneck: {
      const std::size_t nenv = spec.cfg.bottleneck_nenv;
      DeviceMatrixView<T> bn_mat = make_device_arena_matrix<T>(ctx.arena(), rows, nenv);
      env_isotropic_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * nenv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nenv, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_r_ae_all, bn_mat.data());
      FERMINET_CUDA_LAUNCH_CHECK();

      DeviceMatrixView<T> dBn = make_device_arena_matrix<T>(ctx.arena(), rows, nenv);
      DeviceMatrixView<T> dW =
          (d_grad_params_acc != nullptr)
              ? DeviceMatrixView<T>(d_grad_params_acc + cm.off_w, nenv, D_out)
              : DeviceMatrixView<T>{};
      linear_vjp_chunked<T>(ctx, B_c, B_total, n_el, bn_mat,
                            ConstDeviceMatrixView<T>(d_params + cm.off_w, nenv, D_out), dEnv, dBn,
                            dW, nullptr, true, false, kfac_stats, cm.blk_w, false, spring_dO,
                            cm.off_w, 0, d_walker_weights);

      const std::size_t sz = na * nenv;
      T* dpi_b = ctx.arena().alloc<T>(B_c * sz);
      T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
      env_isotropic_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nenv, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_r_ae_all, dBn.data(), dpi_b, dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
      return;
    }

    case net::EnvelopeKind::kDiagonal: {
      const std::size_t sz_pi = na * D_out;
      const std::size_t sz_sig = na * 3 * D_out;
      T* dpi_b = ctx.arena().alloc<T>(B_c * sz_pi);
      T* dsig_b = ctx.arena().alloc<T>(B_c * sz_sig);
      env_diagonal_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz_pi + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
              d_params + cm.off_sigma, d_ae_all, dEnv.data(), dpi_b, dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dpi_b, cm.off_pi, sz_pi, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz_sig, cm.blk_sigma);
      return;
    }

    case net::EnvelopeKind::kFull:
    case net::EnvelopeKind::kSto:
    case net::EnvelopeKind::kStoPoly: {
      const std::size_t sz_im = na * D_out;
      const std::size_t sz_pi =
          (spec.cfg.kind == net::EnvelopeKind::kStoPoly) ? (sz_im * kStoPolyOrder) : sz_im;
      const std::size_t sz_sig = 3 * 3 * sz_im;
      const std::size_t sz_n = (spec.cfg.kind == net::EnvelopeKind::kSto) ? sz_im : 0;

      T* dn_b = (sz_n > 0) ? ctx.arena().alloc<T>(B_c * sz_n) : nullptr;
      T* dpi_b = ctx.arena().alloc<T>(B_c * sz_pi);
      T* dsig_b = ctx.arena().alloc<T>(B_c * sz_sig);
      const bool need_qmc_kfac = (kfac_stats != nullptr && cm.blk_sigma < kfac_stats->num_blocks() &&
                                  !(*kfac_stats)[cm.blk_sigma].kron.empty());
      T* dU_atoms = need_qmc_kfac ? ctx.arena().alloc<T>(na * rows * 3 * D_out) : nullptr;
      if (dU_atoms != nullptr) {
        FERMINET_CUDA_CHECK(
            cudaMemsetAsync(dU_atoms, 0, na * rows * 3 * D_out * sizeof(T), ctx.stream()));
      }

      const unsigned int blocks = static_cast<unsigned int>((B_c * sz_im + 255) / 256);
      if (spec.cfg.kind == net::EnvelopeKind::kFull) {
        env_aniso_vjp_per_walker_kernel<T, 0><<<blocks, 256, 0, ctx.stream()>>>(
            B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
            d_params + cm.off_sigma, nullptr, d_ae_all, dEnv.data(), nullptr, dpi_b, dsig_b,
            dU_atoms);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (spec.cfg.kind == net::EnvelopeKind::kSto) {
        env_aniso_vjp_per_walker_kernel<T, 1><<<blocks, 256, 0, ctx.stream()>>>(
            B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
            d_params + cm.off_sigma, d_params + cm.off_n, d_ae_all, dEnv.data(), dn_b, dpi_b,
            dsig_b, dU_atoms);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        env_aniso_vjp_per_walker_kernel<T, 2><<<blocks, 256, 0, ctx.stream()>>>(
            B_c, nelec_tot, row_offset, n_el, na, D_out, d_params + cm.off_pi,
            d_params + cm.off_sigma, nullptr, d_ae_all, dEnv.data(), nullptr, dpi_b, dsig_b,
            dU_atoms);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      if (sz_n > 0) commit_block(dn_b, cm.off_n, sz_n, cm.blk_n);
      commit_block(dpi_b, cm.off_pi, sz_pi, cm.blk_pi);
      commit_block(dsig_b, cm.off_sigma, sz_sig, cm.blk_sigma);

      if (need_qmc_kfac) {
        auto& st_sig = (*kfac_stats)[cm.blk_sigma];
        DeviceMatrixView<T> ae_atom = make_device_arena_matrix<T>(ctx.arena(), rows, 3);
        const T alpha_a = static_cast<T>(1.0 / static_cast<double>(B_total * n_el));
        const T alpha_g = static_cast<T>(2.0 / static_cast<double>(B_total * n_el));
        for (std::size_t I = 0; I < na && I < st_sig.kron.size(); ++I) {
          gather_ae_atom_kernel<T>
              <<<static_cast<unsigned int>((rows + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, nelec_tot, row_offset, n_el, na, I, d_ae_all, ae_atom.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          ConstDeviceMatrixView<T> dU_I(dU_atoms + I * rows * 3 * D_out, rows, 3 * D_out);
          blas::gemm<T>(ctx, ae_atom, ae_atom, st_sig.kron[I].A_view(), alpha_a, T(1),
                        blas::Transpose::kTrans, blas::Transpose::kNoTrans);
          blas::gemm<T>(ctx, dU_I, dU_I, st_sig.kron[I].G_view(), alpha_g, T(1),
                        blas::Transpose::kTrans, blas::Transpose::kNoTrans);
        }
      }
      return;
    }

    case net::EnvelopeKind::kPbcMultiwave: {
      const std::size_t nk = spec.kpoints.dim(0);
      const std::size_t nk2 = 2 * nk;
      const std::size_t sz = nk2 * D_out;
      DeviceMatrixView<T> waves = make_device_arena_matrix<T>(ctx.arena(), rows, nk2);
      env_multiwave_waves_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * nk + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, nelec_tot, row_offset, n_el, na, nk, d_kpoints, d_ae_all, waves.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
      env_multiwave_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, n_el, nk2, D_out, d_params + cm.off_sigma, waves.data(), dEnv.data(), dsig_b);
      FERMINET_CUDA_LAUNCH_CHECK();
      commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
      return;
    }
  }
}

// =============================================================================
// Shared GPU Orbital + Warp-Slater + Orbital-MSE Pipelines
// =============================================================================

template <typename T>
void cuda_eval_orbitals_and_slater_primal_batch(CudaContext& ctx,
                                                std::size_t B_c,
                                                const net::OrbitalDetSpec& orb_spec,
                                                const net::EnvelopeSpec& env_spec,
                                                const net::JastrowSpec& jas_spec,
                                                const T* d_params,
                                                const T* d_kpoints,
                                                double state0_scale,
                                                ConstDeviceMatrixView<T> h_to_orb_bt,
                                                const T* d_ae,
                                                const T* d_r_ae,
                                                const T* d_ee,
                                                const T* d_r_ee,
                                                T* d_sign_out,
                                                T* d_log_abs_out,
                                                std::size_t state_idx) {
  if (B_c == 0) return;
  DeviceArenaScope scope(ctx.arena());

  const std::size_t ne = orb_spec.nelec;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t K_det = orb_spec.determinants;

  ConstDeviceMatrixView<T> h_in = h_to_orb_bt;
  if (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital) {
    DeviceMatrixView<T> h_scaled = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
    DeviceMatrixView<T> env_pre = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_scaled.data(), h_to_orb_bt.data(),
                                        B_c * ne * d_in * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, 0, env_spec, 0, d_params, d_kpoints,
                                               d_ae, d_r_ae, env_pre);
    elemwise_mul_inplace_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_in + 255) / 256), 256, 0, ctx.stream()>>>(
            h_scaled.data(), env_pre.data(), B_c * ne * d_in);
    FERMINET_CUDA_LAUNCH_CHECK();
    h_in = h_scaled;
  }

  std::vector<DeviceMatrixView<T>> phi_ch(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const auto& hm = orb_spec.heads[c];
    ConstDeviceMatrixView<T> h_ch;
    if (nch == 1) {
      h_ch = h_in;
    } else {
      DeviceMatrixView<T> buf = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, d_in);
      gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((buf.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, hm.row_offset, hm.n_elec_ch, d_in, h_in.data(), buf.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ch = buf;
    }

    phi_ch[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
    {
      ScopedHighPrecisionMatmul hp_mm(ctx);
      blas::gemm<T>(ctx, h_ch, ConstDeviceMatrixView<T>(d_params + hm.off_w, hm.in_dim, hm.out_dim),
                    phi_ch[c]);
    }
    if (hm.has_bias) {
      add_row_bias_kernel<T>
          <<<static_cast<unsigned int>((phi_ch[c].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              phi_ch[c].data(), B_c * hm.n_elec_ch, hm.out_dim, d_params + hm.off_b);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (env_spec.stage == net::EnvelopeApplyStage::kPreDeterminant &&
        env_spec.cfg.kind != net::EnvelopeKind::kNull) {
      DeviceMatrixView<T> env_c =
          make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.m_orb);
      cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, hm.row_offset, env_spec, c, d_params,
                                                 d_kpoints, d_ae, d_r_ae, env_c);
      elemwise_mul_inplace_kernel<T>
          <<<static_cast<unsigned int>((phi_ch[c].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              phi_ch[c].data(), env_c.data(), phi_ch[c].size());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  T* d_sign_dst = (d_sign_out != nullptr) ? d_sign_out : ctx.arena().alloc<T>(B_c);
  T* d_log_dst = (d_log_abs_out != nullptr) ? d_log_abs_out : ctx.arena().alloc<T>(B_c);

  const std::size_t s_use = (state_idx < orb_spec.num_states) ? state_idx : 0;
  if (orb_spec.full_det) {
    DeviceJetView<T> A_jet = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, ne * ne);
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      const std::size_t tot = B_c * hm.n_elec_ch * K_det * ne;
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, 1, 2, hm.n_elec_ch, hm.row_offset, orb_spec.k_tot, s_use, K_det, ne,
              phi_ch[c].data(), 1, A_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    cuda_slater_slogdet_jet_vjp<T>(ctx, A_jet, ne, nullptr, nullptr, d_sign_dst, d_log_dst,
                                   nullptr, nullptr, nullptr);
  } else {
    if (nch == 1) {
      const std::size_t nc = orb_spec.heads[0].n_elec_ch;
      DeviceJetView<T> A_jet = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, nc * nc);
      const std::size_t tot = B_c * nc * K_det * nc;
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, 1, 2, nc, 0, orb_spec.k_tot, s_use, K_det, nc, phi_ch[0].data(), 1, A_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      cuda_slater_slogdet_jet_vjp<T>(ctx, A_jet, nc, nullptr, nullptr, d_sign_dst, d_log_dst,
                                     nullptr, nullptr, nullptr);
    } else {
      const std::size_t na = orb_spec.heads[0].n_elec_ch;
      const std::size_t nb = orb_spec.heads[1].n_elec_ch;
      DeviceJetView<T> Aa = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, na * na);
      DeviceJetView<T> Ab = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, nb * nb);
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * na * K_det * na + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, 1, 2, na, 0, orb_spec.k_tot, s_use, K_det, na, phi_ch[0].data(), 1,
                             Aa.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * nb * K_det * nb + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, 1, 2, nb, 0, orb_spec.k_tot, s_use, K_det, nb, phi_ch[1].data(), 1,
                             Ab.data());
FERMINET_CUDA_LAUNCH_CHECK();
      cuda_slater_spin_block_slogdet_jet_vjp<T>(ctx, Aa, na, Ab, nb, nullptr, nullptr, d_sign_dst,
                                                d_log_dst, nullptr, nullptr, nullptr, nullptr);
    }
  }

  if ((jas_spec.kind == net::JastrowKind::kSimpleEE ||
       jas_spec.kind == net::JastrowKind::kSpatialEE) &&
      jas_spec.nelec >= 2 && d_log_abs_out != nullptr) {
    T* d_j_val = ctx.arena().alloc<T>(B_c);
    cuda_eval_jastrow_primal_batch<T>(ctx, B_c, GpuJastrowParams::from_spec(jas_spec), d_params,
                                      d_ee, d_r_ee, d_j_val);
    add_vec_inplace_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            d_j_val, d_log_abs_out, B_c);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (state0_scale != 0.0 && d_log_abs_out != nullptr) {
    add_constant_scalar_batch<T>(ctx, static_cast<T>(state0_scale), d_log_abs_out, B_c);
  }
}

template <typename T>
void cuda_eval_orbitals_and_slater_jet_batch(CudaContext& ctx,
                                             std::size_t B_c,
                                             const net::OrbitalDetSpec& orb_spec,
                                             const net::EnvelopeSpec& env_spec,
                                             const net::JastrowSpec& jas_spec,
                                             const T* d_params,
                                             const T* d_kpoints,
                                             double state0_scale,
                                             DeviceJetView<T> h_to_orb_jet,
                                             ConstDeviceJetView<T> ae_loc_5p,
                                             ConstDeviceJetView<T> rae_loc_5p,
                                             const T* d_R_b_x_3ne,
                                             const T* d_metric_chol_LT,
                                             T* d_sign_out,
                                             T* d_log_abs_out,
                                             T* d_grad_r_out,
                                             T* d_lap_r_out,
                                             std::size_t state_idx, bool plane_gemm) {
  if (B_c == 0) return;
  DeviceArenaScope scope(ctx.arena());

  const std::size_t ne = orb_spec.nelec;
  const std::size_t D = 3 * ne;
  const std::size_t planes = D + 2;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t K_det = orb_spec.determinants;

  if (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital) {
    cuda_fuse_envelope_jet_sparse_batch<T>(ctx, B_c, ne, 0, env_spec, 0, d_params, d_kpoints,
                                           ae_loc_5p, rae_loc_5p, h_to_orb_jet);
  }

  std::vector<DeviceJetView<T>> phi_jets(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const auto& hm = orb_spec.heads[c];
    ConstDeviceJetView<T> h_ch_jet;
    if (nch == 1) {
      h_ch_jet = h_to_orb_jet;
    } else {
      DeviceJetView<T> sub = make_device_arena_jet<T>(ctx.arena(), B_c, D, hm.n_elec_ch, d_in);
      gather_spin_jet_kernel<T>
          <<<static_cast<unsigned int>((sub.total_size() + 255) / 256), 256, 0, ctx.stream()>>>(
              hm.row_offset, hm.n_elec_ch, h_to_orb_jet, sub);
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ch_jet = sub;
    }

    phi_jets[c] = make_device_arena_jet<T>(ctx.arena(), B_c, D, hm.n_elec_ch, hm.out_dim);
    {
      ScopedHighPrecisionMatmul hp_mm(ctx);
      const ConstDeviceMatrixView<T> weights(d_params + hm.off_w, hm.in_dim, hm.out_dim);
    const T* bias = hm.has_bias ? d_params + hm.off_b : nullptr;
    if (plane_gemm) {
      lapnet_linear_jet<T>(ctx, h_ch_jet, weights, bias, phi_jets[c]);
    } else {
      cuda_linear_jet<T>(ctx, h_ch_jet, weights, bias, phi_jets[c]);
    }
    }

    if (env_spec.stage == net::EnvelopeApplyStage::kPreDeterminant &&
        env_spec.cfg.kind != net::EnvelopeKind::kNull) {
      cuda_fuse_envelope_jet_sparse_batch<T>(ctx, B_c, ne, hm.row_offset, env_spec, c, d_params,
                                             d_kpoints, ae_loc_5p, rae_loc_5p, phi_jets[c]);
    }
  }

  T* d_sign_dst = (d_sign_out != nullptr) ? d_sign_out : ctx.arena().alloc<T>(B_c);
  T* d_log_dst = (d_log_abs_out != nullptr) ? d_log_abs_out : ctx.arena().alloc<T>(B_c);

  const std::size_t s_use = (state_idx < orb_spec.num_states) ? state_idx : 0;
  // The full path holds the orbital derivatives and two Slater layouts. Tile
  // determinants if one walker alone needs over half the GPU for these copies.
  constexpr std::size_t tile_bytes = 256ULL << 20;
  const std::size_t matrix_bytes = planes * ne * ne * sizeof(T);
  if (orb_spec.full_det && K_det > 1 && K_det * matrix_bytes > ctx.props().total_vram_bytes / 6) {
    const auto matrices = B_c * K_det;
    const auto capacity = std::max<std::size_t>(1, tile_bytes / matrix_bytes);
    auto* tile = ctx.arena().alloc<T>(capacity * planes * ne * ne);
    auto* signs = ctx.arena().alloc<double>(matrices);
    auto* logs = ctx.arena().alloc<double>(matrices);
    auto* grads = d_grad_r_out || d_lap_r_out ? ctx.arena().alloc<double>(matrices * D) : nullptr;
    auto* laps = d_lap_r_out ? ctx.arena().alloc<double>(matrices) : nullptr;
    for (std::size_t first = 0; first < matrices; first += capacity) {
      const auto count = std::min(capacity, matrices - first);
      DeviceJetView<T> packed(tile, count, D, 1, ne * ne);
      for (std::size_t c = 0; c < nch; ++c) {
        const auto& hm = orb_spec.heads[c];
        const auto elements = count * planes * hm.n_elec_ch * ne;
        pack_slater_matrix_tile<T><<<static_cast<unsigned int>((elements + 255) / 256), 256, 0, ctx.stream()>>>(
            phi_jets[c], packed, first, K_det, s_use, hm.row_offset, ne);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      cuda_slater_per_matrix_fp64<T>(ctx, packed, ne, signs + first, logs + first,
                                     grads ? grads + first * D : nullptr, laps ? laps + first : nullptr, nullptr);
    }
    cuda_combine_slater_matrices<T>(ctx, B_c, K_det, D, signs, logs, grads, laps, d_sign_dst,
                                    d_log_dst, d_grad_r_out, d_lap_r_out);
  } else if (orb_spec.full_det) {
    DeviceJetView<T> A_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, K_det, ne * ne);
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      const std::size_t tot = B_c * planes * hm.n_elec_ch * K_det * ne;
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, planes, planes, hm.n_elec_ch, hm.row_offset, orb_spec.k_tot, s_use, K_det, ne,
              phi_jets[c].data(), planes, A_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    cuda_slater_slogdet_jet_vjp<T>(ctx, A_jet, ne, nullptr, nullptr, d_sign_dst, d_log_dst,
                                   d_grad_r_out, d_lap_r_out, nullptr);
  } else {
    if (nch == 1) {
      const std::size_t nc = orb_spec.heads[0].n_elec_ch;
      DeviceJetView<T> A_jet = make_device_arena_jet<T>(ctx.arena(), B_c, D, K_det, nc * nc);
      const std::size_t tot = B_c * planes * nc * K_det * nc;
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, planes, planes, nc, 0, orb_spec.k_tot, s_use, K_det, nc, phi_jets[0].data(), planes,
              A_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      cuda_slater_slogdet_jet_vjp<T>(ctx, A_jet, nc, nullptr, nullptr, d_sign_dst, d_log_dst,
                                     d_grad_r_out, d_lap_r_out, nullptr);
    } else {
      const std::size_t na = orb_spec.heads[0].n_elec_ch;
      const std::size_t nb = orb_spec.heads[1].n_elec_ch;
      DeviceJetView<T> Aa = make_device_arena_jet<T>(ctx.arena(), B_c, D, K_det, na * na);
      DeviceJetView<T> Ab = make_device_arena_jet<T>(ctx.arena(), B_c, D, K_det, nb * nb);
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * planes * na * K_det * na + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, planes, planes, na, 0, orb_spec.k_tot, s_use, K_det, na,
                             phi_jets[0].data(), planes, Aa.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * planes * nb * K_det * nb + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, planes, planes, nb, 0, orb_spec.k_tot, s_use, K_det, nb,
                             phi_jets[1].data(), planes, Ab.data());
FERMINET_CUDA_LAUNCH_CHECK();
      cuda_slater_spin_block_slogdet_jet_vjp<T>(ctx, Aa, na, Ab, nb, nullptr, nullptr, d_sign_dst,
                                                d_log_dst, d_grad_r_out, d_lap_r_out, nullptr,
                                                nullptr);
    }
  }

  cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, GpuJastrowParams::from_spec(jas_spec), d_params,
                                       d_R_b_x_3ne, d_metric_chol_LT, d_log_abs_out, d_grad_r_out,
                                       d_lap_r_out);
  if (state0_scale != 0.0 && d_log_abs_out != nullptr) {
    add_constant_scalar_batch<T>(ctx, static_cast<T>(state0_scale), d_log_abs_out, B_c);
  }
}

template <typename T>
void cuda_eval_orbitals_and_slater_vjp_batch(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t B_total,
                                             const net::OrbitalDetSpec& orb_spec,
                                             const net::EnvelopeSpec& env_spec,
                                             const net::JastrowSpec& jas_spec,
                                             const T* d_params,
                                             const T* d_kpoints,
                                             double state0_scale,
                                             ConstDeviceMatrixView<T> h_to_orb_bt,
                                             const T* d_ae,
                                             const T* d_r_ae,
                                             const T* d_ee,
                                             const T* d_r_ee,
                                             const T* d_upstream_dlog,
                                             DeviceMatrixView<T> dh_to_orb_out,
                                             T* d_grad_params_acc,
                                             DeviceMatrixView<T> spring_dO,
                                             DeviceKfacStats<T>* kfac_stats,
                                             T* d_sign_out,
                                             T* d_log_abs_out,
                                             std::size_t state_idx,
                                             const T* d_walker_weights) {
  if (B_c == 0) return;
  DeviceArenaScope scope(ctx.arena());

  const std::size_t ne = orb_spec.nelec;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t K_det = orb_spec.determinants;

  ConstDeviceMatrixView<T> h_post_pre = h_to_orb_bt;
  if (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital) {
    DeviceMatrixView<T> h_scaled = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
    DeviceMatrixView<T> env_pre = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_scaled.data(), h_to_orb_bt.data(),
                                        B_c * ne * d_in * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, 0, env_spec, 0, d_params, d_kpoints,
                                               d_ae, d_r_ae, env_pre);
    elemwise_mul_inplace_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_in + 255) / 256), 256, 0, ctx.stream()>>>(
            h_scaled.data(), env_pre.data(), B_c * ne * d_in);
    FERMINET_CUDA_LAUNCH_CHECK();
    h_post_pre = h_scaled;
  }

  std::vector<ConstDeviceMatrixView<T>> h_ch_in(nch);
  std::vector<DeviceMatrixView<T>> phi_pre_env(nch);
  std::vector<DeviceMatrixView<T>> phi_post_env(nch);

  for (std::size_t c = 0; c < nch; ++c) {
    const auto& hm = orb_spec.heads[c];
    if (nch == 1) {
      h_ch_in[c] = h_post_pre;
    } else {
      DeviceMatrixView<T> buf = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, d_in);
      gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((buf.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, hm.row_offset, hm.n_elec_ch, d_in, h_post_pre.data(), buf.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ch_in[c] = buf;
    }

    phi_pre_env[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
    {
      ScopedHighPrecisionMatmul hp_mm(ctx);
      blas::gemm<T>(ctx, h_ch_in[c],
                    ConstDeviceMatrixView<T>(d_params + hm.off_w, hm.in_dim, hm.out_dim),
                    phi_pre_env[c]);
    }
    if (hm.has_bias) {
      add_row_bias_kernel<T>
          <<<static_cast<unsigned int>((phi_pre_env[c].size() + 255) / 256), 256, 0,
             ctx.stream()>>>(phi_pre_env[c].data(), B_c * hm.n_elec_ch, hm.out_dim,
                             d_params + hm.off_b);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (env_spec.stage == net::EnvelopeApplyStage::kPreDeterminant &&
        env_spec.cfg.kind != net::EnvelopeKind::kNull) {
      phi_post_env[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(phi_post_env[c].data(), phi_pre_env[c].data(),
                                          phi_pre_env[c].size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      DeviceMatrixView<T> env_c =
          make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.m_orb);
      cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, hm.row_offset, env_spec, c, d_params,
                                                 d_kpoints, d_ae, d_r_ae, env_c);
      elemwise_mul_inplace_kernel<T>
          <<<static_cast<unsigned int>((phi_post_env[c].size() + 255) / 256), 256, 0,
             ctx.stream()>>>(phi_post_env[c].data(), env_c.data(), phi_post_env[c].size());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      phi_post_env[c] = phi_pre_env[c];
    }
  }

  T* d_sign_dst = (d_sign_out != nullptr) ? d_sign_out : ctx.arena().alloc<T>(B_c);
  T* d_log_dst = (d_log_abs_out != nullptr) ? d_log_abs_out : ctx.arena().alloc<T>(B_c);

  std::vector<DeviceMatrixView<T>> dPhi_post(nch);
  for (std::size_t c = 0; c < nch; ++c) {
    const auto& hm = orb_spec.heads[c];
    dPhi_post[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
    if (orb_spec.num_states > 1) {
      FERMINET_CUDA_CHECK(
          cudaMemsetAsync(dPhi_post[c].data(), 0, dPhi_post[c].size() * sizeof(T), ctx.stream()));
    }
  }

  const std::size_t s_use = (state_idx < orb_spec.num_states) ? state_idx : 0;
  if (orb_spec.full_det) {
    DeviceJetView<T> A_jet = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, ne * ne);
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      const std::size_t tot = B_c * hm.n_elec_ch * K_det * ne;
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, 1, 2, hm.n_elec_ch, hm.row_offset, orb_spec.k_tot, s_use, K_det, ne,
              phi_post_env[c].data(), 1, A_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    T* d_A_bar = ctx.arena().alloc<T>(B_c * K_det * ne * ne);
    cuda_slater_slogdet_jet_vjp<T>(ctx, A_jet, ne, nullptr, d_upstream_dlog, d_sign_dst, d_log_dst,
                                   nullptr, nullptr, d_A_bar);
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      const std::size_t tot = B_c * hm.n_elec_ch * K_det * ne;
      unpack_det_bar_to_dphi_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, hm.n_elec_ch, hm.row_offset, orb_spec.k_tot, s_use, K_det, ne, d_A_bar, nullptr,
              dPhi_post[c].data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else {
    if (nch == 1) {
      const std::size_t nc = orb_spec.heads[0].n_elec_ch;
      DeviceJetView<T> A_jet = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, nc * nc);
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * nc * K_det * nc + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, 1, 2, nc, 0, orb_spec.k_tot, s_use, K_det, nc,
                             phi_post_env[0].data(), 1, A_jet.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      T* d_A_bar = ctx.arena().alloc<T>(B_c * K_det * nc * nc);
      cuda_slater_slogdet_jet_vjp<T>(ctx, A_jet, nc, nullptr, d_upstream_dlog, d_sign_dst,
                                     d_log_dst, nullptr, nullptr, d_A_bar);
      unpack_det_bar_to_dphi_kernel<T>
          <<<static_cast<unsigned int>((B_c * nc * K_det * nc + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, nc, 0, orb_spec.k_tot, s_use, K_det, nc, d_A_bar, nullptr,
                             dPhi_post[0].data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      const std::size_t na = orb_spec.heads[0].n_elec_ch;
      const std::size_t nb = orb_spec.heads[1].n_elec_ch;
      DeviceJetView<T> Aa = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, na * na);
      DeviceJetView<T> Ab = make_device_arena_jet<T>(ctx.arena(), B_c, 0, K_det, nb * nb);
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * na * K_det * na + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, 1, 2, na, 0, orb_spec.k_tot, s_use, K_det, na,
                             phi_post_env[0].data(), 1, Aa.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * nb * K_det * nb + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, 1, 2, nb, 0, orb_spec.k_tot, s_use, K_det, nb,
                             phi_post_env[1].data(), 1, Ab.data());
FERMINET_CUDA_LAUNCH_CHECK();
      T* d_Aa_bar = ctx.arena().alloc<T>(B_c * K_det * na * na);
      T* d_Ab_bar = ctx.arena().alloc<T>(B_c * K_det * nb * nb);
      cuda_slater_spin_block_slogdet_jet_vjp<T>(ctx, Aa, na, Ab, nb, nullptr, d_upstream_dlog,
                                                d_sign_dst, d_log_dst, nullptr, nullptr, d_Aa_bar,
                                                d_Ab_bar);
      unpack_det_bar_to_dphi_kernel<T>
          <<<static_cast<unsigned int>((B_c * na * K_det * na + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, na, 0, orb_spec.k_tot, s_use, K_det, na, d_Aa_bar, nullptr,
                             dPhi_post[0].data());
      FERMINET_CUDA_LAUNCH_CHECK();
      unpack_det_bar_to_dphi_kernel<T>
          <<<static_cast<unsigned int>((B_c * nb * K_det * nb + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, nb, 0, orb_spec.k_tot, s_use, K_det, nb, d_Ab_bar, nullptr,
                             dPhi_post[1].data());
FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // Jastrow primal (if `d_log_abs_out != nullptr`) & VJP:
  if ((jas_spec.kind == net::JastrowKind::kSimpleEE ||
       jas_spec.kind == net::JastrowKind::kSpatialEE) &&
      jas_spec.nelec >= 2) {
    const auto jp = GpuJastrowParams::from_spec(jas_spec);
    if (d_log_abs_out != nullptr) {
      T* d_j_val = ctx.arena().alloc<T>(B_c);
      cuda_eval_jastrow_primal_batch<T>(ctx, B_c, jp, d_params, d_ee, d_r_ee, d_j_val);
      add_vec_inplace_kernel<T>
          <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
              d_j_val, d_log_abs_out, B_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    const T* jas_weights = (d_walker_weights != nullptr) ? d_walker_weights : d_upstream_dlog;
    cuda_eval_jastrow_vjp_batch<T>(ctx, B_c, jp, d_params, d_ee, d_r_ee, jas_weights,
                                   d_grad_params_acc, spring_dO, B_total, kfac_stats);
  }
  if (state0_scale != 0.0 && d_log_abs_out != nullptr) {
    add_constant_scalar_batch<T>(ctx, static_cast<T>(state0_scale), d_log_abs_out, B_c);
  }

  // Backprop through `PRE_DETERMINANT` envelopes + `orbital/{c}` linear heads -> `dh_post_pre`:
  DeviceMatrixView<T> dh_post_pre =
      (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital)
          ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in)
          : dh_to_orb_out;
  FERMINET_CUDA_CHECK(
      cudaMemsetAsync(dh_post_pre.data(), 0, dh_post_pre.size() * sizeof(T), ctx.stream()));

  for (std::size_t c = 0; c < nch; ++c) {
    const auto& hm = orb_spec.heads[c];
    DeviceMatrixView<T> dPhi_pre = dPhi_post[c];
    if (env_spec.stage == net::EnvelopeApplyStage::kPreDeterminant &&
        env_spec.cfg.kind != net::EnvelopeKind::kNull) {
      dPhi_pre = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
      cuda_eval_envelope_channel_vjp_batch<T>(
          ctx, B_c, B_total, ne, hm.row_offset, env_spec, c, d_params, d_kpoints, d_ae, d_r_ae,
          phi_pre_env[c], dPhi_post[c], dPhi_pre, d_grad_params_acc, spring_dO, kfac_stats,
          d_walker_weights);
    }

    DeviceMatrixView<T> dh_ch =
        (nch == 1) ? dh_post_pre
                   : make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, d_in);
    DeviceMatrixView<T> dW =
        (d_grad_params_acc != nullptr)
            ? DeviceMatrixView<T>(d_grad_params_acc + hm.off_w, hm.in_dim, hm.out_dim)
            : DeviceMatrixView<T>{};
    T* db = (hm.has_bias && d_grad_params_acc != nullptr) ? (d_grad_params_acc + hm.off_b)
                                                          : nullptr;
    linear_vjp_chunked<T>(ctx, B_c, B_total, hm.n_elec_ch, h_ch_in[c],
                          ConstDeviceMatrixView<T>(d_params + hm.off_w, hm.in_dim, hm.out_dim),
                          dPhi_pre, dh_ch, dW, db, true, false, kfac_stats, hm.blk_idx, hm.has_bias,
                          spring_dO, hm.off_w, hm.off_b, d_walker_weights);
    if (nch > 1) {
      scatter_add_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((dh_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, hm.row_offset, hm.n_elec_ch, d_in, dh_ch.data(), dh_post_pre.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  if (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital) {
    cuda_eval_envelope_channel_vjp_batch<T>(
        ctx, B_c, B_total, ne, 0, env_spec, 0, d_params, d_kpoints, d_ae, d_r_ae, h_to_orb_bt,
        dh_post_pre, dh_to_orb_out, d_grad_params_acc, spring_dO, kfac_stats, d_walker_weights);
  }
}

template <typename T>
double cuda_eval_orbitals_mse_vjp_batch(CudaContext& ctx,
                                        std::size_t B_c,
                                        std::size_t B_total,
                                        const net::OrbitalDetSpec& orb_spec,
                                        const net::EnvelopeSpec& env_spec,
                                        const net::JastrowSpec& jas_spec,
                                        const T* d_params,
                                        const T* d_kpoints,
                                        ConstDeviceMatrixView<T> h_to_orb_bt,
                                        const T* d_ae,
                                        const T* d_r_ae,
                                        const T* d_ee,
                                        const T* d_r_ee,
                                        const T* d_target_alpha_c,
                                        const T* d_target_beta_c,
                                        DeviceMatrixView<T> dh_to_orb_out,
                                        T* d_grad_params_acc) {
  if (B_c == 0 || B_total == 0) return 0.0;
  DeviceArenaScope scope(ctx.arena());

  const std::size_t ne = orb_spec.nelec;
  const std::size_t na = orb_spec.n_alpha;
  const std::size_t nb = orb_spec.n_beta;
  const std::size_t d_in = orb_spec.d_orb_in;
  const std::size_t nch = orb_spec.heads.size();
  const std::size_t K_state = orb_spec.num_states;
  const std::size_t K_det = orb_spec.determinants;
  const std::size_t k_tot = orb_spec.k_tot;
  const bool need_grad = !dh_to_orb_out.empty() || (d_grad_params_acc != nullptr);

  ConstDeviceMatrixView<T> h_post_pre = h_to_orb_bt;
  if (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital) {
    DeviceMatrixView<T> h_scaled = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
    DeviceMatrixView<T> env_pre = make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_scaled.data(), h_to_orb_bt.data(),
                                        B_c * ne * d_in * sizeof(T), cudaMemcpyDeviceToDevice,
                                        ctx.stream()));
    cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, 0, env_spec, 0, d_params, d_kpoints,
                                               d_ae, d_r_ae, env_pre);
    elemwise_mul_inplace_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_in + 255) / 256), 256, 0, ctx.stream()>>>(
            h_scaled.data(), env_pre.data(), B_c * ne * d_in);
    FERMINET_CUDA_LAUNCH_CHECK();
    h_post_pre = h_scaled;
  }

  std::vector<ConstDeviceMatrixView<T>> h_ch_in(nch);
  std::vector<DeviceMatrixView<T>> phi_pre_env(nch);
  std::vector<DeviceMatrixView<T>> phi_post_env(nch);

  for (std::size_t c = 0; c < nch; ++c) {
    const auto& hm = orb_spec.heads[c];
    if (nch == 1) {
      h_ch_in[c] = h_post_pre;
    } else {
      DeviceMatrixView<T> buf = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, d_in);
      gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((buf.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, hm.row_offset, hm.n_elec_ch, d_in, h_post_pre.data(), buf.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      h_ch_in[c] = buf;
    }

    phi_pre_env[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
    {
      ScopedHighPrecisionMatmul hp_mm(ctx);
      blas::gemm<T>(ctx, h_ch_in[c],
                    ConstDeviceMatrixView<T>(d_params + hm.off_w, hm.in_dim, hm.out_dim),
                    phi_pre_env[c]);
    }
    if (hm.has_bias) {
      add_row_bias_kernel<T>
          <<<static_cast<unsigned int>((phi_pre_env[c].size() + 255) / 256), 256, 0,
             ctx.stream()>>>(phi_pre_env[c].data(), B_c * hm.n_elec_ch, hm.out_dim,
                             d_params + hm.off_b);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    if (env_spec.stage == net::EnvelopeApplyStage::kPreDeterminant &&
        env_spec.cfg.kind != net::EnvelopeKind::kNull) {
      phi_post_env[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(phi_post_env[c].data(), phi_pre_env[c].data(),
                                          phi_pre_env[c].size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      DeviceMatrixView<T> env_c =
          make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.m_orb);
      cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, hm.row_offset, env_spec, c, d_params,
                                                 d_kpoints, d_ae, d_r_ae, env_c);
      elemwise_mul_inplace_kernel<T>
          <<<static_cast<unsigned int>((phi_post_env[c].size() + 255) / 256), 256, 0,
             ctx.stream()>>>(phi_post_env[c].data(), env_c.data(), phi_post_env[c].size());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      phi_post_env[c] = phi_pre_env[c];
    }
  }

  T* d_j_scale = nullptr;
  const bool has_jas = ((jas_spec.kind == net::JastrowKind::kSimpleEE ||
                         jas_spec.kind == net::JastrowKind::kSpatialEE) &&
                        jas_spec.nelec >= 2);
  if (has_jas) {
    T* d_j_val = ctx.arena().alloc<T>(B_c);
    d_j_scale = ctx.arena().alloc<T>(B_c);
    cuda_eval_jastrow_primal_batch<T>(ctx, B_c, GpuJastrowParams::from_spec(jas_spec), d_params,
                                      d_ee, d_r_ee, d_j_val);
    compute_jscale_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_j_val, d_j_scale);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  double* d_loss_b = ctx.arena().alloc<double>(B_c);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_loss_b, 0, B_c * sizeof(double), ctx.stream()));
  T* d_dL_dJ = (need_grad && has_jas) ? ctx.arena().alloc<T>(B_c) : nullptr;
  if (d_dL_dJ != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_dL_dJ, 0, B_c * sizeof(T), ctx.stream()));
  }

  std::vector<DeviceMatrixView<T>> dPhi_post(nch);
  if (need_grad) {
    for (std::size_t c = 0; c < nch; ++c) {
      dPhi_post[c] = make_device_arena_matrix<T>(ctx.arena(), B_c * orb_spec.heads[c].n_elec_ch,
                                                 orb_spec.heads[c].out_dim);
    }
  }

  if (orb_spec.full_det) {
    T* d_unscaled = ctx.arena().alloc<T>(B_c * k_tot * ne * ne);
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      const std::size_t tot = B_c * hm.n_elec_ch * k_tot * ne;
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, 1, 1, hm.n_elec_ch, hm.row_offset, k_tot, 0, k_tot, ne, phi_post_env[c].data(),
              1, d_unscaled);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    T* d_cot_full = need_grad ? ctx.arena().alloc<T>(B_c * k_tot * ne * ne) : nullptr;
    const double inv_denom = 1.0 / static_cast<double>(B_total * K_state * K_det * ne * ne);
    mse_full_det_loss_cot_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_state, K_det, ne, na, nb, inv_denom, d_unscaled, d_j_scale, d_target_alpha_c,
            d_target_beta_c, d_cot_full, d_loss_b, d_dL_dJ);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (need_grad) {
      for (std::size_t c = 0; c < nch; ++c) {
        const auto& hm = orb_spec.heads[c];
        const std::size_t tot = B_c * hm.n_elec_ch * k_tot * ne;
        unpack_det_bar_to_dphi_kernel<T>
            <<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, hm.n_elec_ch, hm.row_offset, k_tot, 0, k_tot, ne, d_cot_full, d_j_scale,
                dPhi_post[c].data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  } else {
    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      const std::size_t nc = hm.n_elec_ch;
      T* d_unscaled_c = ctx.arena().alloc<T>(B_c * k_tot * nc * nc);
      pack_phi_jet_to_det_kernel<T>
          <<<static_cast<unsigned int>((B_c * nc * k_tot * nc + 255) / 256), 256, 0,
             ctx.stream()>>>(B_c, 1, 1, nc, 0, k_tot, 0, k_tot, nc, phi_post_env[c].data(), 1,
                             d_unscaled_c);
      FERMINET_CUDA_LAUNCH_CHECK();
      T* d_cot_c = need_grad ? ctx.arena().alloc<T>(B_c * k_tot * nc * nc) : nullptr;
      const T* d_targ_c = (hm.row_offset == 0 && na > 0) ? d_target_alpha_c : d_target_beta_c;
      const double inv_denom_c = 1.0 / static_cast<double>(B_total * K_state * K_det * nc * nc);
      mse_spin_block_loss_cot_kernel<T>
          <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, K_state, K_det, nc, ne, inv_denom_c, d_unscaled_c, d_j_scale, d_targ_c, d_cot_c,
              d_loss_b, d_dL_dJ);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (need_grad) {
        unpack_det_bar_to_dphi_kernel<T>
            <<<static_cast<unsigned int>((B_c * nc * k_tot * nc + 255) / 256), 256, 0,
               ctx.stream()>>>(B_c, nc, 0, k_tot, 0, k_tot, nc, d_cot_c, d_j_scale,
                               dPhi_post[c].data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  if (need_grad) {
    if (has_jas) {
      cuda_eval_jastrow_vjp_batch<T>(ctx, B_c, GpuJastrowParams::from_spec(jas_spec), d_params,
                                     d_ee, d_r_ee, d_dL_dJ, d_grad_params_acc, {});
    }

    DeviceMatrixView<T> dh_post_pre =
        (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital)
            ? make_device_arena_matrix<T>(ctx.arena(), B_c * ne, d_in)
            : dh_to_orb_out;
    FERMINET_CUDA_CHECK(
        cudaMemsetAsync(dh_post_pre.data(), 0, dh_post_pre.size() * sizeof(T), ctx.stream()));

    for (std::size_t c = 0; c < nch; ++c) {
      const auto& hm = orb_spec.heads[c];
      DeviceMatrixView<T> dPhi_pre = dPhi_post[c];
      if (env_spec.stage == net::EnvelopeApplyStage::kPreDeterminant &&
          env_spec.cfg.kind != net::EnvelopeKind::kNull) {
        dPhi_pre = make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, hm.out_dim);
        cuda_eval_envelope_channel_vjp_batch<T>(ctx, B_c, B_total, ne, hm.row_offset, env_spec, c,
                                                d_params, d_kpoints, d_ae, d_r_ae, phi_pre_env[c],
                                                dPhi_post[c], dPhi_pre, d_grad_params_acc, {},
                                                nullptr);
      }
      DeviceMatrixView<T> dh_ch =
          (nch == 1) ? dh_post_pre
                     : make_device_arena_matrix<T>(ctx.arena(), B_c * hm.n_elec_ch, d_in);
      DeviceMatrixView<T> dW =
          (d_grad_params_acc != nullptr)
              ? DeviceMatrixView<T>(d_grad_params_acc + hm.off_w, hm.in_dim, hm.out_dim)
              : DeviceMatrixView<T>{};
      T* db = (hm.has_bias && d_grad_params_acc != nullptr) ? (d_grad_params_acc + hm.off_b)
                                                            : nullptr;
      cuda_linear_vjp_batched<T>(ctx, h_ch_in[c], B_c, hm.n_elec_ch,
                                 ConstDeviceMatrixView<T>(d_params + hm.off_w, hm.in_dim,
                                                          hm.out_dim),
                                 dPhi_pre, dh_ch, dW, db, true, false);
      if (nch > 1) {
        scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dh_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, hm.row_offset, hm.n_elec_ch, d_in, dh_ch.data(), dh_post_pre.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    if (env_spec.stage == net::EnvelopeApplyStage::kPreOrbital) {
      cuda_eval_envelope_channel_vjp_batch<T>(ctx, B_c, B_total, ne, 0, env_spec, 0, d_params,
                                              d_kpoints, d_ae, d_r_ae, h_to_orb_bt, dh_post_pre,
                                              dh_to_orb_out, d_grad_params_acc, {}, nullptr);
    }
  }

  std::vector<double> h_loss_b(B_c, 0.0);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_loss_b.data(), d_loss_b, B_c * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double chunk_loss = 0.0;
  for (double v : h_loss_b) chunk_loss += v;
  return chunk_loss;
}

#define FERMINET_INSTANTIATE_NET_ENV_ORB(T)                                                        \
  template void cuda_eval_envelope_channel_primal_batch<T>(                                        \
      CudaContext&, std::size_t, std::size_t, std::size_t, const net::EnvelopeSpec&, std::size_t,  \
      const T*, const T*, const T*, const T*, DeviceMatrixView<T>);                                \
  template void cuda_fuse_envelope_jet_sparse_batch<T>(                                            \
      CudaContext&, std::size_t, std::size_t, std::size_t, const net::EnvelopeSpec&, std::size_t,  \
      const T*, const T*, ConstDeviceJetView<T>, ConstDeviceJetView<T>, DeviceJetView<T>);         \
  template void cuda_accum_envelope_coord_vjp_batch<T>(                                            \
      CudaContext&, std::size_t, std::size_t, std::size_t, const net::EnvelopeSpec&, std::size_t,  \
      const T*, const T*, ConstDeviceJetView<T>, ConstDeviceJetView<T>, ConstDeviceMatrixView<T>,  \
      T*);                                                                                         \
  template void cuda_eval_envelope_channel_vjp_batch<T>(                                           \
      CudaContext&, std::size_t, std::size_t, std::size_t, std::size_t, const net::EnvelopeSpec&,  \
      std::size_t, const T*, const T*, const T*, const T*, ConstDeviceMatrixView<T>,               \
      ConstDeviceMatrixView<T>, DeviceMatrixView<T>, T*, DeviceMatrixView<T>,                      \
      DeviceKfacStats<T>*, const T*);                                                              \
  template void cuda_eval_orbitals_and_slater_primal_batch<T>(                                     \
      CudaContext&, std::size_t, const net::OrbitalDetSpec&, const net::EnvelopeSpec&,             \
      const net::JastrowSpec&, const T*, const T*, double, ConstDeviceMatrixView<T>, const T*,     \
      const T*, const T*, const T*, T*, T*, std::size_t);                                          \
  template void cuda_eval_orbitals_and_slater_jet_batch<T>(                                        \
      CudaContext&, std::size_t, const net::OrbitalDetSpec&, const net::EnvelopeSpec&,             \
      const net::JastrowSpec&, const T*, const T*, double, DeviceJetView<T>,                       \
      ConstDeviceJetView<T>, ConstDeviceJetView<T>, const T*, const T*, T*, T*, T*, T*,            \
      std::size_t, bool);                                                                                \
  template void cuda_eval_orbitals_and_slater_vjp_batch<T>(                                        \
      CudaContext&, std::size_t, std::size_t, const net::OrbitalDetSpec&,                          \
      const net::EnvelopeSpec&, const net::JastrowSpec&, const T*, const T*, double,               \
      ConstDeviceMatrixView<T>, const T*, const T*, const T*, const T*, const T*,                  \
      DeviceMatrixView<T>, T*, DeviceMatrixView<T>, DeviceKfacStats<T>*, T*, T*, std::size_t,      \
      const T*);                                                                                   \
  template double cuda_eval_orbitals_mse_vjp_batch<T>(                                             \
      CudaContext&, std::size_t, std::size_t, const net::OrbitalDetSpec&,                          \
      const net::EnvelopeSpec&, const net::JastrowSpec&, const T*, const T*,                       \
      ConstDeviceMatrixView<T>, const T*, const T*, const T*, const T*, const T*, const T*,        \
      DeviceMatrixView<T>, T*);

FERMINET_INSTANTIATE_NET_ENV_ORB(float)
FERMINET_INSTANTIATE_NET_ENV_ORB(double)

#undef FERMINET_INSTANTIATE_NET_ENV_ORB

}  // namespace ferminet::cuda::detail
