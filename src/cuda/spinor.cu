#include "ferminet/cuda/spinor.hpp"
#include "src/cuda/cuda_math_primitives.cuh"
#include "src/cuda/net_common.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

namespace {

constexpr double kNormEps = 1.0e-5;
constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

__device__ __forceinline__ double warp_sum_sp(double v) {
  return primitives::warp_sum(v);
}

__device__ __forceinline__ double warp_max_sp(double v) {
  return primitives::warp_max(v);
}

template <typename SrcT, typename DstT>
__global__ void cast_arr_sp_kernel(const SrcT* src, DstT* dst, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = static_cast<DstT>(src[idx]);
}

template <typename T>
__global__ void broadcast_spins_kernel(const double* canon_spins, std::size_t B, std::size_t ne, double* spins_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < B * ne) {
    spins_out[idx] = canon_spins[idx % ne];
  }
}

// =============================================================================
// 1. Nuclear Singularity Kernels (`(r / (r + rho))^s`, Euclidean & `metric_chol_LT`)
// =============================================================================

template <typename T, typename SingAtomT>
__global__ void eval_nuc_singularity_wrapper_accum_kernel(std::size_t B,
                                                          std::size_t ne,
                                                          std::size_t na,
                                                          const T* R,
                                                          const SingAtomT* atoms,
                                                          const T* metric_chol_LT,
                                                          T* log_abs_inout,
                                                          T* grad_r_inout,
                                                          T* lap_r_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B || na == 0)
    return;

  const std::size_t D = 3 * ne;
  double val_tot = 0.0;
  double lap_tot = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    const T* ri = R + (b * ne + i) * 3;
    const double rx = static_cast<double>(ri[0]);
    const double ry = static_cast<double>(ri[1]);
    const double rz = static_cast<double>(ri[2]);

    const T* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + (b * ne + i) * 9) : nullptr;
    double M_i[9]{};
    double tr_M = 3.0;
    if (Li != nullptr && (grad_r_inout != nullptr || lap_r_inout != nullptr)) {
      tr_M = 0.0;
      for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 3; ++q) {
          M_i[3 * p + q] = static_cast<double>(Li[3 * p + 0]) * static_cast<double>(Li[3 * q + 0]) +
                           static_cast<double>(Li[3 * p + 1]) * static_cast<double>(Li[3 * q + 1]) +
                           static_cast<double>(Li[3 * p + 2]) * static_cast<double>(Li[3 * q + 2]);
        }
        tr_M += M_i[3 * p + p];
      }
    }

    double gi_euc[3]{0.0, 0.0, 0.0};
    for (std::size_t a = 0; a < na; ++a) {
      const double s = atoms[a].s;
      if (s == 0.0)
        continue;
      const double rho = atoms[a].rho;
      const double dx = rx - atoms[a].x;
      const double dy = ry - atoms[a].y;
      const double dz = rz - atoms[a].z;
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = sqrt(r2);
      const double r_safe = fmax(r, 1.0e-300);
      const double inv_rp = 1.0 / (r + rho);
      val_tot += s * (log(r_safe) - log(r + rho));

      if ((grad_r_inout != nullptr || lap_r_inout != nullptr) && r > 1.0e-300) {
        const double inv_r2 = 1.0 / r2;
        const double c_grad = s * rho * inv_r2 * inv_rp;
        gi_euc[0] += c_grad * dx;
        gi_euc[1] += c_grad * dy;
        gi_euc[2] += c_grad * dz;

        if (Li == nullptr) {
          lap_tot += s * rho * (rho * inv_r2) * inv_rp * inv_rp;
        } else {
          const double dv[3] = {dx, dy, dz};
          double d_M_d = 0.0;
          for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q)
              d_M_d += dv[p] * M_i[3 * p + q] * dv[q];
          }
          const double rhat_M_rhat = d_M_d * inv_r2;
          const double f_p_over_r = s * rho * inv_r2 * inv_rp;
          const double f_pp = -s * rho * (2.0 * r + rho) * inv_r2 * inv_rp * inv_rp;
          lap_tot += f_p_over_r * tr_M + (f_pp - f_p_over_r) * rhat_M_rhat;
        }
      }
    }

    if (grad_r_inout != nullptr) {
      T* gr = grad_r_inout + b * D + 3 * i;
      if (Li == nullptr) {
        gr[0] = static_cast<T>(static_cast<double>(gr[0]) + gi_euc[0]);
        gr[1] = static_cast<T>(static_cast<double>(gr[1]) + gi_euc[1]);
        gr[2] = static_cast<T>(static_cast<double>(gr[2]) + gi_euc[2]);
      } else {
        for (int c = 0; c < 3; ++c) {
          const double g_loc = static_cast<double>(Li[0 * 3 + c]) * gi_euc[0] +
                               static_cast<double>(Li[1 * 3 + c]) * gi_euc[1] +
                               static_cast<double>(Li[2 * 3 + c]) * gi_euc[2];
          gr[c] = static_cast<T>(static_cast<double>(gr[c]) + g_loc);
        }
      }
    }
  }

  if (log_abs_inout != nullptr) {
    log_abs_inout[b] = static_cast<T>(static_cast<double>(log_abs_inout[b]) + val_tot);
  }
  if (lap_r_inout != nullptr) {
    lap_r_inout[b] = static_cast<T>(static_cast<double>(lap_r_inout[b]) + lap_tot);
  }
}

template <typename T>
__global__ void eval_spinor_singularity_fp64_kernel(std::size_t B,
                                                    std::size_t ne,
                                                    std::size_t na,
                                                    bool enabled,
                                                    const T* R,
                                                    const double* atoms_f64,
                                                    const net::SpinorWavefunction::SingAtom* sing_atoms,
                                                    const T* metric_chol_LT,
                                                    double* s_val_out,
                                                    double* grad_s_out,
                                                    double* lap_s_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const std::size_t D = 3 * ne;

  if (!enabled || na == 0) {
    if (s_val_out != nullptr)
      s_val_out[b] = 0.0;
    if (lap_s_out != nullptr)
      lap_s_out[b] = 0.0;
    if (grad_s_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d)
        grad_s_out[b * D + d] = 0.0;
    }
    return;
  }

  double val_tot = 0.0;
  double lap_tot = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    const T* ri = R + (b * ne + i) * 3;
    const double rx = static_cast<double>(ri[0]);
    const double ry = static_cast<double>(ri[1]);
    const double rz = static_cast<double>(ri[2]);

    const T* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + (b * ne + i) * 9) : nullptr;
    double M_i[9]{};
    double tr_M = 3.0;
    if (Li != nullptr && (grad_s_out != nullptr || lap_s_out != nullptr)) {
      tr_M = 0.0;
      for (int p = 0; p < 3; ++p) {
        for (int q = 0; q < 3; ++q) {
          M_i[3 * p + q] = static_cast<double>(Li[3 * p + 0]) * static_cast<double>(Li[3 * q + 0]) +
                           static_cast<double>(Li[3 * p + 1]) * static_cast<double>(Li[3 * q + 1]) +
                           static_cast<double>(Li[3 * p + 2]) * static_cast<double>(Li[3 * q + 2]);
        }
        tr_M += M_i[3 * p + p];
      }
    }

    double gi_euc[3]{0.0, 0.0, 0.0};
    for (std::size_t a = 0; a < na; ++a) {
      const double s = sing_atoms[a].s;
      if (s == 0.0)
        continue;
      const double rho = sing_atoms[a].rho;
      const double dx = rx - atoms_f64[3 * a + 0];
      const double dy = ry - atoms_f64[3 * a + 1];
      const double dz = rz - atoms_f64[3 * a + 2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = sqrt(r2);
      const double r_safe = fmax(r, 1.0e-300);
      const double inv_rp = 1.0 / (r + rho);
      val_tot += s * (log(r_safe) - log(r + rho));

      if ((grad_s_out != nullptr || lap_s_out != nullptr) && r > 1.0e-300) {
        const double inv_r2 = 1.0 / r2;
        const double c_grad = s * rho * inv_r2 * inv_rp;
        gi_euc[0] += c_grad * dx;
        gi_euc[1] += c_grad * dy;
        gi_euc[2] += c_grad * dz;

        if (Li == nullptr) {
          lap_tot += s * rho * (rho * inv_r2) * inv_rp * inv_rp;
        } else {
          const double dv[3] = {dx, dy, dz};
          double d_M_d = 0.0;
          for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q)
              d_M_d += dv[p] * M_i[3 * p + q] * dv[q];
          }
          const double rhat_M_rhat = d_M_d * inv_r2;
          const double f_p_over_r = s * rho * inv_r2 * inv_rp;
          const double f_pp = -s * rho * (2.0 * r + rho) * inv_r2 * inv_rp * inv_rp;
          lap_tot += f_p_over_r * tr_M + (f_pp - f_p_over_r) * rhat_M_rhat;
        }
      }
    }

    if (grad_s_out != nullptr) {
      double* gs = grad_s_out + b * D + 3 * i;
      if (Li == nullptr) {
        gs[0] = gi_euc[0];
        gs[1] = gi_euc[1];
        gs[2] = gi_euc[2];
      } else {
        for (int c = 0; c < 3; ++c) {
          gs[c] = static_cast<double>(Li[0 * 3 + c]) * gi_euc[0] + static_cast<double>(Li[1 * 3 + c]) * gi_euc[1] +
                  static_cast<double>(Li[2 * 3 + c]) * gi_euc[2];
        }
      }
    }
  }

  if (s_val_out != nullptr)
    s_val_out[b] = val_tot;
  if (lap_s_out != nullptr)
    lap_s_out[b] = lap_tot;
}

// =============================================================================
// 2. Spinor Dynamical-Spin Jastrow & Spin-Flip Delta Kernels (FP64)
// =============================================================================

template <typename T>
__global__ void eval_spinor_jastrow_fp64_kernel(std::size_t B,
                                                std::size_t ne,
                                                int jas_kind,  // 0=none, 1=simple_ee, 2=spatial_ee
                                                double spatial_cusp,
                                                std::size_t off_anti,
                                                std::size_t off_par,
                                                std::size_t off_iso,
                                                const T* params,
                                                const T* R,
                                                const double* spins,
                                                const T* metric_chol_LT,
                                                double* j_val_out,
                                                double* grad_j_out,
                                                double* lap_j_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;
  const std::size_t D = 3 * ne;

  if (grad_j_out != nullptr) {
    for (std::size_t d = 0; d < D; ++d)
      grad_j_out[b * D + d] = 0.0;
  }
  if (jas_kind == 0 || ne <= 1) {
    if (j_val_out != nullptr)
      j_val_out[b] = 0.0;
    if (lap_j_out != nullptr)
      lap_j_out[b] = 0.0;
    return;
  }

  const bool is_spatial = (jas_kind == 2);
  const double a_iso = is_spatial ? fabs(static_cast<double>(params[off_iso])) : 0.0;
  const double a_par = is_spatial ? a_iso : fabs(static_cast<double>(params[off_par]));
  const double a_anti = is_spatial ? a_iso : fabs(static_cast<double>(params[off_anti]));
  const double c_par_a2 = (is_spatial ? spatial_cusp : 0.25) * a_par * a_par;
  const double c_anti_a2 = (is_spatial ? spatial_cusp : 0.50) * a_anti * a_anti;

  double j_val = 0.0;
  double j_lap = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    const T* ri = R + (b * ne + i) * 3;
    const double si = (!is_spatial && spins != nullptr) ? spins[b * ne + i] : 1.0;
    for (std::size_t j = i + 1; j < ne; ++j) {
      const T* rj = R + (b * ne + j) * 3;
      const double dx = static_cast<double>(ri[0]) - static_cast<double>(rj[0]);
      const double dy = static_cast<double>(ri[1]) - static_cast<double>(rj[1]);
      const double dz = static_cast<double>(ri[2]) - static_cast<double>(rj[2]);
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r = sqrt(r2);

      double w_par = 1.0, w_anti = 0.0;
      if (!is_spatial) {
        const double sj = (spins != nullptr) ? spins[b * ne + j] : 1.0;
        const double sp = si * sj;
        w_par = 0.5 * (1.0 + sp);
        w_anti = 0.5 * (1.0 - sp);
      }

      const double inv_par = 1.0 / (a_par + r);
      const double inv_anti = 1.0 / (a_anti + r);
      j_val += -w_par * c_par_a2 * inv_par - w_anti * c_anti_a2 * inv_anti;

      if ((grad_j_out != nullptr || lap_j_out != nullptr) && r > 1.0e-30) {
        const double u1 = w_par * c_par_a2 * inv_par * inv_par + w_anti * c_anti_a2 * inv_anti * inv_anti;
        const double u2 = -2.0 * (w_par * c_par_a2 * inv_par * inv_par * inv_par +
                                  w_anti * c_anti_a2 * inv_anti * inv_anti * inv_anti);
        const double inv_r = 1.0 / r;
        const double rx = dx * inv_r;
        const double ry = dy * inv_r;
        const double rz = dz * inv_r;
        const double g_euc[3] = {u1 * rx, u1 * ry, u1 * rz};

        if (metric_chol_LT == nullptr) {
          if (grad_j_out != nullptr) {
            double* gj = grad_j_out + b * D;
            for (int c = 0; c < 3; ++c) {
              gj[3 * i + c] += g_euc[c];
              gj[3 * j + c] -= g_euc[c];
            }
          }
          j_lap += 2.0 * (u2 + 2.0 * u1 * inv_r);
        } else {
          const T* Li = metric_chol_LT + (b * ne + i) * 9;
          const T* Lj = metric_chol_LT + (b * ne + j) * 9;
          if (grad_j_out != nullptr) {
            double* gj = grad_j_out + b * D;
            for (int c = 0; c < 3; ++c) {
              gj[3 * i + c] += static_cast<double>(Li[0 * 3 + c]) * g_euc[0] +
                               static_cast<double>(Li[1 * 3 + c]) * g_euc[1] +
                               static_cast<double>(Li[2 * 3 + c]) * g_euc[2];
              gj[3 * j + c] -= static_cast<double>(Lj[0 * 3 + c]) * g_euc[0] +
                               static_cast<double>(Lj[1 * 3 + c]) * g_euc[1] +
                               static_cast<double>(Lj[2 * 3 + c]) * g_euc[2];
            }
          }
          const double rr[3] = {rx, ry, rz};
          double tr_m = 0.0;
          double rhat_m_rhat = 0.0;
          for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
              double mpq = 0.0;
              for (int k = 0; k < 3; ++k) {
                mpq += static_cast<double>(Li[3 * p + k]) * static_cast<double>(Li[3 * q + k]) +
                       static_cast<double>(Lj[3 * p + k]) * static_cast<double>(Lj[3 * q + k]);
              }
              if (p == q)
                tr_m += mpq;
              rhat_m_rhat += rr[p] * mpq * rr[q];
            }
          }
          j_lap += u2 * rhat_m_rhat + (u1 * inv_r) * (tr_m - rhat_m_rhat);
        }
      }
    }
  }

  if (j_val_out != nullptr)
    j_val_out[b] = j_val;
  if (lap_j_out != nullptr)
    lap_j_out[b] = j_lap;
}

template <typename T>
__global__ void eval_spin_flip_jastrow_deltas_fp64_kernel(std::size_t B,
                                                          std::size_t ne,
                                                          bool active,
                                                          std::size_t off_anti,
                                                          std::size_t off_par,
                                                          const T* params,
                                                          const T* R,
                                                          const double* spins,
                                                          double* delta_j_out,
                                                          double* grad_delta_j_out) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B * ne)
    return;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t D = 3 * ne;

  if (grad_delta_j_out != nullptr) {
    double* g_row = grad_delta_j_out + bi * D;
    for (std::size_t d = 0; d < D; ++d)
      g_row[d] = 0.0;
  }
  if (!active || ne <= 1) {
    if (delta_j_out != nullptr)
      delta_j_out[bi] = 0.0;
    return;
  }

  const double a_par = fabs(static_cast<double>(params[off_par]));
  const double a_anti = fabs(static_cast<double>(params[off_anti]));
  const double c_par_a2 = 0.25 * a_par * a_par;
  const double c_anti_a2 = 0.50 * a_anti * a_anti;

  const T* ri = R + (b * ne + i) * 3;
  const double si = spins[b * ne + i];
  double dj_i = 0.0;

  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i)
      continue;
    const T* rj = R + (b * ne + j) * 3;
    const double dx = static_cast<double>(ri[0]) - static_cast<double>(rj[0]);
    const double dy = static_cast<double>(ri[1]) - static_cast<double>(rj[1]);
    const double dz = static_cast<double>(ri[2]) - static_cast<double>(rj[2]);
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    const double inv_par = 1.0 / (a_par + r);
    const double inv_anti = 1.0 / (a_anti + r);
    const double u_diff = (-c_par_a2 * inv_par) - (-c_anti_a2 * inv_anti);
    const double coeff = -si * spins[b * ne + j];
    dj_i += coeff * u_diff;

    if (grad_delta_j_out != nullptr && r > 1.0e-30) {
      const double du_diff = c_par_a2 * inv_par * inv_par - c_anti_a2 * inv_anti * inv_anti;
      const double g_scale = (coeff * du_diff) / r;
      const double gx = g_scale * dx;
      const double gy = g_scale * dy;
      const double gz = g_scale * dz;
      double* g_row = grad_delta_j_out + bi * D;
      g_row[3 * i + 0] += gx;
      g_row[3 * i + 1] += gy;
      g_row[3 * i + 2] += gz;
      g_row[3 * j + 0] -= gx;
      g_row[3 * j + 1] -= gy;
      g_row[3 * j + 2] -= gz;
    }
  }
  if (delta_j_out != nullptr)
    delta_j_out[bi] = dj_i;
}

template <typename T>
__global__ void spinor_jastrow_unit_vjp_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               int jas_kind,
                                               double spatial_cusp,
                                               std::size_t off_anti,
                                               std::size_t off_par,
                                               std::size_t off_iso,
                                               const T* params,
                                               const T* R,
                                               const double* spins,
                                               DeviceMatrixView<T> O_re_c) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c || jas_kind == 0 || ne <= 1 || O_re_c.empty())
    return;

  if (jas_kind == 2) {
    const double raw_iso = static_cast<double>(params[off_iso]);
    const double sgn = (raw_iso >= 0.0) ? 1.0 : -1.0;
    const double a = fabs(raw_iso);
    double dj = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const T* ri = R + (b * ne + i) * 3;
      for (std::size_t j = i + 1; j < ne; ++j) {
        const T* rj = R + (b * ne + j) * 3;
        const double dx = static_cast<double>(ri[0]) - static_cast<double>(rj[0]);
        const double dy = static_cast<double>(ri[1]) - static_cast<double>(rj[1]);
        const double dz = static_cast<double>(ri[2]) - static_cast<double>(rj[2]);
        const double r = sqrt(dx * dx + dy * dy + dz * dz);
        const double sm = a + r;
        dj += (-spatial_cusp * a * (a + 2.0 * r) / (sm * sm)) * sgn;
      }
    }
    O_re_c(b, off_iso) = static_cast<T>(dj);
    return;
  }

  const double raw_par = static_cast<double>(params[off_par]);
  const double raw_anti = static_cast<double>(params[off_anti]);
  const double sgn_par = (raw_par >= 0.0) ? 1.0 : -1.0;
  const double sgn_anti = (raw_anti >= 0.0) ? 1.0 : -1.0;
  const double a_par = fabs(raw_par);
  const double a_anti = fabs(raw_anti);
  double dj_par = 0.0;
  double dj_anti = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    const T* ri = R + (b * ne + i) * 3;
    const double si = spins[b * ne + i];
    for (std::size_t j = i + 1; j < ne; ++j) {
      const T* rj = R + (b * ne + j) * 3;
      const double dx = static_cast<double>(ri[0]) - static_cast<double>(rj[0]);
      const double dy = static_cast<double>(ri[1]) - static_cast<double>(rj[1]);
      const double dz = static_cast<double>(ri[2]) - static_cast<double>(rj[2]);
      const double r = sqrt(dx * dx + dy * dy + dz * dz);
      const double sp = si * spins[b * ne + j];
      const double w_par = 0.5 * (1.0 + sp);
      const double w_anti = 0.5 * (1.0 - sp);
      const double sp_s = a_par + r;
      const double sa_s = a_anti + r;
      dj_par += w_par * (-0.25 * a_par * (a_par + 2.0 * r) / (sp_s * sp_s)) * sgn_par;
      dj_anti += w_anti * (-0.50 * a_anti * (a_anti + 2.0 * r) / (sa_s * sa_s)) * sgn_anti;
    }
  }
  O_re_c(b, off_anti) = static_cast<T>(dj_anti);
  O_re_c(b, off_par) = static_cast<T>(dj_par);
}

// =============================================================================
// 3. Group Coordinate Expansion (`[B_c, G, ne, 3]`) & `SU(2)` Component Transform
// =============================================================================

template <typename T, typename GroupElemT>
__global__ void expand_group_coords_and_metric_kernel(std::size_t B_c,
                                                      std::size_t G,
                                                      std::size_t ne,
                                                      double cx,
                                                      double cy,
                                                      double cz,
                                                      const GroupElemT* elems,
                                                      const T* R_in,
                                                      const double* spins_in,
                                                      const T* L_in,
                                                      T* R_eff_out,
                                                      double* spins_eff_out,
                                                      T* L_eff_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * G * ne;
  if (idx >= total)
    return;

  const std::size_t i = idx % ne;
  const std::size_t bg = idx / ne;
  const std::size_t g = bg % G;
  const std::size_t b = bg / G;

  const GroupElemT& ge = elems[g];
  const T* ri = R_in + (b * ne + i) * 3;
  const double dx = static_cast<double>(ri[0]) - cx;
  const double dy = static_cast<double>(ri[1]) - cy;
  const double dz = static_cast<double>(ri[2]) - cz;

  T* r_dst = R_eff_out + idx * 3;
  r_dst[0] = static_cast<T>(ge.R_T[0] * dx + ge.R_T[1] * dy + ge.R_T[2] * dz + cx);
  r_dst[1] = static_cast<T>(ge.R_T[3] * dx + ge.R_T[4] * dy + ge.R_T[5] * dz + cy);
  r_dst[2] = static_cast<T>(ge.R_T[6] * dx + ge.R_T[7] * dy + ge.R_T[8] * dz + cz);

  if (spins_eff_out != nullptr && spins_in != nullptr) {
    spins_eff_out[idx] = spins_in[b * ne + i];
  }

  if (L_eff_out != nullptr) {
    T* l_dst = L_eff_out + idx * 9;
    if (L_in == nullptr) {
      for (int q = 0; q < 9; ++q)
        l_dst[q] = static_cast<T>(ge.R_T[q]);
    } else {
      const T* li = L_in + (b * ne + i) * 9;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          l_dst[3 * r + c] = static_cast<T>(ge.R_T[3 * r + 0] * static_cast<double>(li[0 * 3 + c]) +
                                            ge.R_T[3 * r + 1] * static_cast<double>(li[1 * 3 + c]) +
                                            ge.R_T[3 * r + 2] * static_cast<double>(li[2 * 3 + c]));
        }
      }
    }
  }
}

template <typename GroupElemT>
__global__ void apply_group_su2_primal_kernel(std::size_t B_c,
                                              std::size_t G,
                                              std::size_t kb_plane,
                                              const GroupElemT* elems,
                                              const double* comp_eff_in,
                                              double* comp_b_4_keff_out) {
  const std::size_t total = B_c * G * kb_plane;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t p = idx % kb_plane;
  const std::size_t bg = idx / kb_plane;
  const std::size_t g = bg % G;
  const std::size_t b = bg / G;

  const GroupElemT& ge = elems[g];
  const double* src = comp_eff_in + bg * 4 * kb_plane;
  const double ur = src[0 * kb_plane + p];
  const double ui = src[1 * kb_plane + p];
  const double dr = src[2 * kb_plane + p];
  const double di = src[3 * kb_plane + p];

  const double nu_r = ge.u00_re * ur - ge.u00_im * ui + ge.u01_re * dr - ge.u01_im * di;
  const double nu_i = ge.u00_re * ui + ge.u00_im * ur + ge.u01_re * di + ge.u01_im * dr;
  const double nd_r = ge.u10_re * ur - ge.u10_im * ui + ge.u11_re * dr - ge.u11_im * di;
  const double nd_i = ge.u10_re * ui + ge.u10_im * ur + ge.u11_re * di + ge.u11_im * dr;

  const std::size_t keff_plane = G * kb_plane;
  double* dst = comp_b_4_keff_out + b * 4 * keff_plane;
  const std::size_t off = g * kb_plane + p;
  dst[0 * keff_plane + off] = nu_r;
  dst[1 * keff_plane + off] = nu_i;
  dst[2 * keff_plane + off] = nd_r;
  dst[3 * keff_plane + off] = nd_i;
}

template <typename GroupElemT>
__global__ void apply_group_su2_jac_kernel(std::size_t B_c,
                                           std::size_t D,
                                           std::size_t G,
                                           std::size_t kb_plane,
                                           const GroupElemT* elems,
                                           const double* jac_eff_in,
                                           double* jac_b_d_4_keff_out) {
  const std::size_t total = B_c * D * G * kb_plane;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t p = idx % kb_plane;
  std::size_t rem = idx / kb_plane;
  const std::size_t g = rem % G;
  rem /= G;
  const std::size_t d = rem % D;
  const std::size_t b = rem / D;
  const std::size_t bg = b * G + g;

  const GroupElemT& ge = elems[g];
  const double* src = jac_eff_in + (bg * D + d) * 4 * kb_plane;
  const double ur = src[0 * kb_plane + p];
  const double ui = src[1 * kb_plane + p];
  const double dr = src[2 * kb_plane + p];
  const double di = src[3 * kb_plane + p];

  const double nu_r = ge.u00_re * ur - ge.u00_im * ui + ge.u01_re * dr - ge.u01_im * di;
  const double nu_i = ge.u00_re * ui + ge.u00_im * ur + ge.u01_re * di + ge.u01_im * dr;
  const double nd_r = ge.u10_re * ur - ge.u10_im * ui + ge.u11_re * dr - ge.u11_im * di;
  const double nd_i = ge.u10_re * ui + ge.u10_im * ur + ge.u11_re * di + ge.u11_im * dr;

  const std::size_t keff_plane = G * kb_plane;
  double* dst = jac_b_d_4_keff_out + (b * D + d) * 4 * keff_plane;
  const std::size_t off = g * kb_plane + p;
  dst[0 * keff_plane + off] = nu_r;
  dst[1 * keff_plane + off] = nu_i;
  dst[2 * keff_plane + off] = nd_r;
  dst[3 * keff_plane + off] = nd_i;
}

template <typename GroupElemT>
__global__ void pull_group_su2_cot_kernel(std::size_t B_c,
                                          std::size_t G,
                                          std::size_t kb_plane,
                                          const GroupElemT* elems,
                                          const double* cot_b_4_keff_in,
                                          double* cot_eff_4_kb_out) {
  const std::size_t total = B_c * G * kb_plane;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t p = idx % kb_plane;
  const std::size_t bg = idx / kb_plane;
  const std::size_t g = bg % G;
  const std::size_t b = bg / G;

  const GroupElemT& ge = elems[g];
  const std::size_t keff_plane = G * kb_plane;
  const double* src = cot_b_4_keff_in + b * 4 * keff_plane;
  const std::size_t off = g * kb_plane + p;
  const double gu_r = src[0 * keff_plane + off];
  const double gu_i = src[1 * keff_plane + off];
  const double gd_r = src[2 * keff_plane + off];
  const double gd_i = src[3 * keff_plane + off];

  // `U^H * [gu; gd]`: `conj(u00)*gu + conj(u10)*gd`, `conj(u01)*gu + conj(u11)*gd`
  const double iu_r = ge.u00_re * gu_r + ge.u00_im * gu_i + ge.u10_re * gd_r + ge.u10_im * gd_i;
  const double iu_i = ge.u00_re * gu_i - ge.u00_im * gu_r + ge.u10_re * gd_i - ge.u10_im * gd_r;
  const double id_r = ge.u01_re * gu_r + ge.u01_im * gu_i + ge.u11_re * gd_r + ge.u11_im * gd_i;
  const double id_i = ge.u01_re * gu_i - ge.u01_im * gu_r + ge.u11_re * gd_i - ge.u11_im * gd_r;

  double* dst = cot_eff_4_kb_out + bg * 4 * kb_plane;
  dst[0 * kb_plane + p] = iu_r;
  dst[1 * kb_plane + p] = iu_i;
  dst[2 * kb_plane + p] = id_r;
  dst[3 * kb_plane + p] = id_i;
}

template <typename T>
__global__ void invert_parity_coords_and_metric_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       double two_cx,
                                                       double two_cy,
                                                       double two_cz,
                                                       const T* R_in,
                                                       const T* L_in,
                                                       T* R_inv_out,
                                                       T* L_inv_out) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;

  const T* ri = R_in + bi * 3;
  T* ro = R_inv_out + bi * 3;
  ro[0] = static_cast<T>(two_cx - static_cast<double>(ri[0]));
  ro[1] = static_cast<T>(two_cy - static_cast<double>(ri[1]));
  ro[2] = static_cast<T>(two_cz - static_cast<double>(ri[2]));

  if (L_inv_out != nullptr) {
    T* lo = L_inv_out + bi * 9;
    if (L_in == nullptr) {
      for (int q = 0; q < 9; ++q)
        lo[q] = T(0);
      lo[0] = T(-1);
      lo[4] = T(-1);
      lo[8] = T(-1);
    } else {
      const T* li = L_in + bi * 9;
      for (int q = 0; q < 9; ++q)
        lo[q] = -li[q];
    }
  }
}

// =============================================================================
// 4. Thomson Sub-Core Cusp, Backbone Helpers, Envelopes & `(sigma . rhat_A)`
// =============================================================================

template <typename T>
__global__ void prepare_thomson_primal_kernel(std::size_t B_eff,
                                              std::size_t ne,
                                              std::size_t na,
                                              bool use_thomson,
                                              const net::SpinorWavefunction::ThomsonAtom* ta_arr,
                                              T* r_ae_inout,
                                              double* r_exact_out,
                                              double* c_s_tot_out,
                                              double* c_p_atoms_out) {
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_eff * ne)
    return;

  if (na == 0) {
    if (c_s_tot_out != nullptr)
      c_s_tot_out[bi] = 1.0;
    return;
  }

  for (std::size_t a = 0; a < na; ++a) {
    r_exact_out[bi * na + a] = static_cast<double>(r_ae_inout[bi * na + a]);
  }
  if (!use_thomson) {
    if (c_s_tot_out != nullptr)
      c_s_tot_out[bi] = 1.0;
    if (c_p_atoms_out != nullptr) {
      for (std::size_t a = 0; a < na; ++a)
        c_p_atoms_out[bi * na + a] = 1.0;
    }
    return;
  }

  double log_tot = 0.0;
  for (std::size_t a = 0; a < na; ++a) {
    const auto& ta = ta_arr[a];
    const double r = r_exact_out[bi * na + a];
    const double S = sqrt(r * r + ta.eps_cusp * ta.eps_cusp);
    const double r_sm = (r * r) / (S + ta.eps_cusp);
    r_ae_inout[bi * na + a] = static_cast<T>(r_sm);
    const double r_cusp = (ta.eps_cusp * (r + r_sm)) / (S + r);
    const double lca = ta.t1_s * r_cusp;
    c_p_atoms_out[bi * na + a] = lca;  // stash `log_cs_atom[a]` temporarily
    log_tot += lca;
  }
  c_s_tot_out[bi] = exp(log_tot);
  for (std::size_t a = 0; a < na; ++a) {
    const auto& ta = ta_arr[a];
    const double r = r_exact_out[bi * na + a];
    const double lca = c_p_atoms_out[bi * na + a];
    const double num_p = 1.0 + ta.b1_p * r + ta.b2_p * r * r;
    const double den_p = (1.0 + ta.d1_p * r) * sqrt(1.0 + (r / ta.r_sat_p) * (r / ta.r_sat_p));
    c_p_atoms_out[bi * na + a] = ta.scale_p * (num_p / den_p) * exp(log_tot - lca);
  }
}

template <typename T>
__global__ void append_per_walker_spins_1e_primal_kernel(std::size_t B_eff,
                                                         std::size_t ne,
                                                         std::size_t d1_in,
                                                         bool use_spin,
                                                         const T* ae_feat,
                                                         const double* spins_eff,
                                                         T* out) {
  const std::size_t d_out = d1_in + 1;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * ne * d_out)
    return;
  const std::size_t c = idx % d_out;
  const std::size_t bi = idx / d_out;
  if (c < d1_in) {
    out[idx] = ae_feat[bi * d1_in + c];
  } else {
    out[idx] = (use_spin && spins_eff != nullptr) ? static_cast<T>(spins_eff[bi]) : T(0);
  }
}

template <typename T>
__global__ void append_per_walker_spins_2e_primal_kernel(std::size_t B_eff,
                                                         std::size_t ne,
                                                         std::size_t d2_in,
                                                         bool use_spin,
                                                         const T* ee_feat,
                                                         const double* spins_eff,
                                                         T* out) {
  const std::size_t d_out = d2_in + 1;
  const std::size_t npairs = ne * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * npairs * d_out)
    return;
  const std::size_t c = idx % d_out;
  const std::size_t bp = idx / d_out;
  if (c < d2_in) {
    out[idx] = ee_feat[bp * d2_in + c];
  } else {
    const std::size_t p = bp % npairs;
    const std::size_t bg = bp / npairs;
    const std::size_t i = p / ne;
    const std::size_t j = p % ne;
    if (i == j || !use_spin || spins_eff == nullptr) {
      out[idx] = T(0);
    } else {
      out[idx] = static_cast<T>(spins_eff[bg * ne + i] * spins_eff[bg * ne + j]);
    }
  }
}

template <typename T>
__global__ void build_spinor_sym_primal_kernel(std::size_t B_eff,
                                               std::size_t ne,
                                               std::size_t d1,
                                               std::size_t d2,
                                               bool use_spin,
                                               const T* h1,
                                               const T* h2,
                                               const double* spins_eff,
                                               T* sym_out) {
  const std::size_t d_sym = 3 * d1 + 2 * d2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * ne * d_sym)
    return;

  const std::size_t col = idx % d_sym;
  const std::size_t bi = idx / d_sym;
  const std::size_t i = bi % ne;
  const std::size_t bg = bi / ne;
  const double inv_ne = 1.0 / static_cast<double>(ne);

  if (col < d1) {
    sym_out[idx] = h1[bi * d1 + col];
    return;
  }
  if (col < 3 * d1) {
    const bool is_dn = (col >= 2 * d1);
    const std::size_t m = (col - d1) % d1;
    double acc = 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      const double sj = (use_spin && spins_eff != nullptr) ? spins_eff[bg * ne + j] : 0.0;
      const double w = 0.5 * (is_dn ? (1.0 - sj) : (1.0 + sj)) * inv_ne;
      acc += w * static_cast<double>(h1[(bg * ne + j) * d1 + m]);
    }
    sym_out[idx] = static_cast<T>(acc);
    return;
  }
  const std::size_t off2 = col - 3 * d1;
  const bool is_dn = (off2 >= d2);
  const std::size_t m = off2 % d2;
  double acc = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const double sj = (use_spin && spins_eff != nullptr) ? spins_eff[bg * ne + j] : 0.0;
    const double w = 0.5 * (is_dn ? (1.0 - sj) : (1.0 + sj)) * inv_ne;
    acc += w * static_cast<double>(h2[((bg * ne + j) * ne + i) * d2 + m]);
  }
  sym_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void build_spinor_sym_jet_kernel(ConstDeviceJetView<T> h1_jet,
                                            ConstDeviceJetView<T> h2_jet,
                                            bool use_spin,
                                            const double* spins_eff,
                                            DeviceJetView<T> sym_jet) {
  const std::size_t B_eff = sym_jet.batch_size();
  const std::size_t planes = sym_jet.num_planes();
  const std::size_t ne = sym_jet.num_tokens();
  const std::size_t d1 = h1_jet.channels();
  const std::size_t d2 = h2_jet.channels();
  const std::size_t d_sym = sym_jet.channels();
  const std::size_t total = B_eff * planes * ne * d_sym;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t col = idx % d_sym;
  std::size_t rem = idx / d_sym;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t p = rem % planes;
  const std::size_t bg = rem / planes;
  const double inv_ne = 1.0 / static_cast<double>(ne);

  if (col < d1) {
    sym_jet.data()[idx] = h1_jet.data()[((bg * planes + p) * ne + i) * d1 + col];
    return;
  }
  if (col < 3 * d1) {
    const bool is_dn = (col >= 2 * d1);
    const std::size_t m = (col - d1) % d1;
    double acc = 0.0;
    for (std::size_t j = 0; j < ne; ++j) {
      const double sj = (use_spin && spins_eff != nullptr) ? spins_eff[bg * ne + j] : 0.0;
      const double w = 0.5 * (is_dn ? (1.0 - sj) : (1.0 + sj)) * inv_ne;
      acc += w * static_cast<double>(h1_jet.data()[((bg * planes + p) * ne + j) * d1 + m]);
    }
    sym_jet.data()[idx] = static_cast<T>(acc);
    return;
  }
  const std::size_t off2 = col - 3 * d1;
  const bool is_dn = (off2 >= d2);
  const std::size_t m = off2 % d2;
  double acc = 0.0;
  for (std::size_t j = 0; j < ne; ++j) {
    const double sj = (use_spin && spins_eff != nullptr) ? spins_eff[bg * ne + j] : 0.0;
    const double w = 0.5 * (is_dn ? (1.0 - sj) : (1.0 + sj)) * inv_ne;
    acc += w * static_cast<double>(h2_jet.data()[((bg * planes + p) * ne * ne + (j * ne + i)) * d2 + m]);
  }
  sym_jet.data()[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void spinor_sym_vjp_h1_kernel(std::size_t B_eff,
                                         std::size_t ne,
                                         std::size_t d1,
                                         std::size_t d2,
                                         bool use_spin,
                                         const T* dsym,
                                         const double* spins_eff,
                                         const T* dh1_skip,
                                         bool has_skip,
                                         T* dh1_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * ne * d1)
    return;
  const std::size_t m = idx % d1;
  const std::size_t bj = idx / d1;
  const std::size_t bg = bj / ne;
  const std::size_t d_sym = 3 * d1 + 2 * d2;
  const double inv_ne = 1.0 / static_cast<double>(ne);
  const double sj = (use_spin && spins_eff != nullptr) ? spins_eff[bj] : 0.0;
  const double w_up = 0.5 * (1.0 + sj) * inv_ne;
  const double w_dn = 0.5 * (1.0 - sj) * inv_ne;

  double acc = static_cast<double>(dsym[bj * d_sym + m]);
  for (std::size_t i = 0; i < ne; ++i) {
    const T* row_i = dsym + (bg * ne + i) * d_sym;
    acc += w_up * static_cast<double>(row_i[d1 + m]) + w_dn * static_cast<double>(row_i[2 * d1 + m]);
  }
  if (has_skip && dh1_skip != nullptr) {
    acc += kInvSqrt2 * static_cast<double>(dh1_skip[idx]);
  }
  dh1_out[idx] = static_cast<T>(acc);
}

template <typename T>
__global__ void spinor_sym_vjp_h2_kernel(std::size_t B_eff,
                                         std::size_t ne,
                                         std::size_t d1,
                                         std::size_t d2,
                                         bool use_spin,
                                         const T* dsym,
                                         const double* spins_eff,
                                         T* dh2_out) {
  const std::size_t npairs = ne * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * npairs * d2)
    return;
  const std::size_t m = idx % d2;
  const std::size_t bp = idx / d2;
  const std::size_t p = bp % npairs;
  const std::size_t bg = bp / npairs;
  const std::size_t j = p / ne;
  const std::size_t i = p % ne;
  const std::size_t d_sym = 3 * d1 + 2 * d2;
  const double inv_ne = 1.0 / static_cast<double>(ne);
  const double sj = (use_spin && spins_eff != nullptr) ? spins_eff[bg * ne + j] : 0.0;
  const double w_up = 0.5 * (1.0 + sj) * inv_ne;
  const double w_dn = 0.5 * (1.0 - sj) * inv_ne;

  const T* row_i = dsym + (bg * ne + i) * d_sym;
  dh2_out[idx] = static_cast<T>(w_up * static_cast<double>(row_i[3 * d1 + m]) +
                                w_dn * static_cast<double>(row_i[3 * d1 + d2 + m]));
}

template <typename T>
__global__ void tanh_bias_res_sp_kernel(const T* lin_in,
                                        const T* bias,
                                        const T* prev,
                                        bool same_dim,
                                        T* tanh_cache_out,
                                        T* out,
                                        std::size_t rows,
                                        std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const double pre =
      static_cast<double>(lin_in[idx]) + ((bias != nullptr) ? static_cast<double>(bias[idx % cols]) : 0.0);
  const double t = tanh(pre);
  if (tanh_cache_out != nullptr)
    tanh_cache_out[idx] = static_cast<T>(t);
  out[idx] = same_dim ? static_cast<T>((static_cast<double>(prev[idx]) + t) * kInvSqrt2) : static_cast<T>(t);
}

template <typename T>
__global__ void tanh_res_vjp_sp_kernel(const T* tanh_y, const T* dy, double scale, T* dpre_out, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const double y = static_cast<double>(tanh_y[idx]);
  dpre_out[idx] = static_cast<T>(scale * static_cast<double>(dy[idx]) * (1.0 - y * y));
}

template <typename T>
__global__ void axpy_vec_sp_kernel(double alpha, const T* x, T* y, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = static_cast<T>(static_cast<double>(y[idx]) + alpha * static_cast<double>(x[idx]));
  }
}

template <typename T>
__global__ void add_vec_sp_kernel(const T* a, const T* b, T* out, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    out[idx] = a[idx] + b[idx];
}

template <typename T>
__global__ void add_bias_or_tanh_sp_kernel(const T* lin_in,
                                           const T* bias,
                                           bool omit_tanh,
                                           T* out,
                                           std::size_t rows,
                                           std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const double v = static_cast<double>(lin_in[idx]) + ((bias != nullptr) ? static_cast<double>(bias[idx % cols]) : 0.0);
  out[idx] = static_cast<T>(omit_tanh ? v : tanh(v));
}

template <typename T>
__global__ void layernorm_primal_sp_warp_kernel(const T* X_in,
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
  const double mean = warp_sum_sp(sum_x) * inv_c;

  double sum_u2 = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double u = static_cast<double>(x_r[c]) - mean;
    sum_u2 = fma(u, u, sum_u2);
  }
  const double inv_std = rsqrt(warp_sum_sp(sum_u2) * inv_c + kNormEps);

  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(x_r[c]) - mean) * inv_std;
    y_r[c] = static_cast<T>(static_cast<double>(scale[c]) * xh + static_cast<double>(offset[c]));
  }
}

template <typename T>
__global__ void rmsnorm_primal_sp_warp_kernel(const T* X_in,
                                              const T* scale,
                                              T* Y_out,
                                              std::size_t rows,
                                              std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  primitives::rmsnorm_forward_row(X_in + row * C, scale, C, kNormEps, Y_out + row * C, lane);
}

template <typename T>
__global__ void split_heads_sp_kernel(const T* src,
                                      T* dst,
                                      std::size_t B_eff,
                                      std::size_t ne,
                                      std::size_t H,
                                      std::size_t dh) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * H * ne * dh)
    return;
  const std::size_t c = idx % dh;
  std::size_t rem = idx / dh;
  const std::size_t t = rem % ne;
  rem /= ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;
  dst[idx] = src[((b * ne + t) * H + h) * dh + c];
}

template <typename T>
__global__ void merge_heads_sp_kernel(const T* src,
                                      T* dst,
                                      std::size_t B_eff,
                                      std::size_t ne,
                                      std::size_t H,
                                      std::size_t dh) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_eff * ne * H * dh)
    return;
  const std::size_t c = idx % dh;
  std::size_t rem = idx / dh;
  const std::size_t h = rem % H;
  rem /= H;
  const std::size_t t = rem % ne;
  const std::size_t b = rem / ne;
  dst[idx] = src[((b * H + h) * ne + t) * dh + c];
}

template <typename T>
__global__ void softmax_primal_sp_warp_kernel(const T* S, T* P_out, std::size_t rows, std::size_t K) {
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
  const double max_s = warp_max_sp(local_max);

  double local_sum = 0.0;
  for (std::size_t k = lane; k < K; k += 32) {
    local_sum += exp(static_cast<double>(s_row[k]) - max_s);
  }
  const double inv_sum = 1.0 / warp_sum_sp(local_sum);
  for (std::size_t k = lane; k < K; k += 32) {
    p_row[k] = static_cast<T>(exp(static_cast<double>(s_row[k]) - max_s) * inv_sum);
  }
}

template <typename T>
__global__ void softmax_vjp_sp_warp_kernel(const T* P, const T* dP, T* dS_out, std::size_t rows, std::size_t K) {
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
  const double dot_val = warp_sum_sp(local_dot);
  for (std::size_t k = lane; k < K; k += 32) {
    ds_row[k] = static_cast<T>(static_cast<double>(p_row[k]) * (static_cast<double>(dp_row[k]) - dot_val));
  }
}

template <typename T>
void eval_self_attn_primal_sp(CudaContext& ctx,
                              std::size_t B_eff,
                              std::size_t ne,
                              std::size_t H,
                              std::size_t dh,
                              ConstDeviceMatrixView<T> X,
                              const net::SpinorWavefunction::AttentionMeta& am,
                              const T* params,
                              DeviceMatrixView<T> out) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t d_attn = H * dh;
  const std::size_t tot = B_eff * ne * d_attn;
  const unsigned int blk = static_cast<unsigned int>((tot + 255) / 256);

  DeviceMatrixView<T> Q = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  DeviceMatrixView<T> K = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  DeviceMatrixView<T> V = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  blas::gemm<T>(ctx, X, ConstDeviceMatrixView<T>(params + am.q_w.off_w, d_attn, d_attn), Q);
  blas::gemm<T>(ctx, X, ConstDeviceMatrixView<T>(params + am.k_w.off_w, d_attn, d_attn), K);
  blas::gemm<T>(ctx, X, ConstDeviceMatrixView<T>(params + am.v_w.off_w, d_attn, d_attn), V);

  T* Qh = ctx.arena().alloc<T>(tot);
  T* Kh = ctx.arena().alloc<T>(tot);
  T* Vh = ctx.arena().alloc<T>(tot);
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(Q.data(), Qh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(K.data(), Kh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(V.data(), Vh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();

  const std::size_t bh = B_eff * H;
  const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(dh)));
  T* Sh = ctx.arena().alloc<T>(bh * ne * ne);
  T* Ph = ctx.arena().alloc<T>(bh * ne * ne);
  T* Ah = ctx.arena().alloc<T>(tot);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, dh, scale, Qh, dh,
                                static_cast<long long>(ne * dh), Kh, dh, static_cast<long long>(ne * dh), T(0), Sh, ne,
                                static_cast<long long>(ne * ne), bh);

  const std::size_t s_rows = bh * ne;
  softmax_primal_sp_warp_kernel<T>
      <<<static_cast<unsigned int>((s_rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(Sh, Ph, s_rows, ne);
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, dh, ne, T(1), Ph, ne,
                                static_cast<long long>(ne * ne), Vh, dh, static_cast<long long>(ne * dh), T(0), Ah, dh,
                                static_cast<long long>(ne * dh), bh);

  DeviceMatrixView<T> cat = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  merge_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(Ah, cat.data(), B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  blas::gemm<T>(ctx, cat, ConstDeviceMatrixView<T>(params + am.attn_output.off_w, d_attn, d_attn), out);
}

// Primal envelope + `(sigma . rhat_A)` + Thomson assembly -> `[B_eff, 4, Kb, ne, ne]` in FP64:
template <typename T>
__global__ void assemble_spinor_channels_primal_kernel(std::size_t B_eff,
                                                       std::size_t ne,
                                                       std::size_t na,
                                                       std::size_t so_atoms,
                                                       std::size_t Kb,
                                                       std::size_t n_orb,
                                                       bool norm_env,
                                                       std::size_t off_pi,
                                                       std::size_t off_sigma,
                                                       const T* params,
                                                       const T* raw_orb,
                                                       const T* ae,
                                                       const T* r_ae_sm,
                                                       const double* r_exact,
                                                       const double* c_s_tot,
                                                       const double* c_p_atoms,
                                                       double* comp_eff_out) {
  const std::size_t M_det = Kb * ne;
  const std::size_t total = B_eff * ne * M_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t m = idx % M_det;
  const std::size_t bi = idx / M_det;
  const std::size_t i = bi % ne;
  const std::size_t bg = bi / ne;
  const std::size_t k = m / ne;
  const std::size_t j = m % ne;

  const double inv_sqrt_na = (na > 0) ? (1.0 / sqrt(static_cast<double>(na))) : 1.0;
  auto eval_env = [&](std::size_t orb_col) -> double {
    if (na == 0)
      return 1.0;
    double acc = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      const double r_in = static_cast<double>(r_ae_sm[bi * na + a]);
      const double pi_v = static_cast<double>(params[off_pi + a * n_orb + orb_col]);
      const double sg_v = static_cast<double>(params[off_sigma + a * n_orb + orb_col]);
      const double sc = norm_env ? (pow(fmax(sg_v, 0.5), 1.5) * inv_sqrt_na) : 1.0;
      acc += exp(-r_in * sg_v) * sc * pi_v;
    }
    return acc;
  };

  const T* ro = raw_orb + bi * (2 * n_orb);
  const double cs = (c_s_tot != nullptr) ? c_s_tot[bi] : 1.0;
  const std::size_t ch0 = 0 * M_det + m;
  const std::size_t ch1 = 1 * M_det + m;
  const double ev0 = eval_env(ch0);
  const double ev1 = eval_env(ch1);

  double ur = cs * static_cast<double>(ro[2 * ch0 + 0]) * ev0;
  double ui = cs * static_cast<double>(ro[2 * ch0 + 1]) * ev0;
  double dr = cs * static_cast<double>(ro[2 * ch1 + 0]) * ev1;
  double di = cs * static_cast<double>(ro[2 * ch1 + 1]) * ev1;

  for (std::size_t a = 0; a < so_atoms; ++a) {
    const double inv_r = 1.0 / fmax(r_exact[bi * na + a], 1.0e-30);
    const T* aev = ae + (bi * na + a) * 3;
    const double rx = static_cast<double>(aev[0]) * inv_r;
    const double ry = static_cast<double>(aev[1]) * inv_r;
    const double rz = static_cast<double>(aev[2]) * inv_r;
    const double cp = (c_p_atoms != nullptr) ? c_p_atoms[bi * na + a] : 1.0;

    const std::size_t chu = (2 + 2 * a) * M_det + m;
    const std::size_t chd = (3 + 2 * a) * M_det + m;
    const double evu = eval_env(chu);
    const double evd = eval_env(chd);

    const double bur = cp * static_cast<double>(ro[2 * chu + 0]) * evu;
    const double bui = cp * static_cast<double>(ro[2 * chu + 1]) * evu;
    const double bdr = cp * static_cast<double>(ro[2 * chd + 0]) * evd;
    const double bdi = cp * static_cast<double>(ro[2 * chd + 1]) * evd;

    ur += rz * bur + rx * bdr + ry * bdi;
    ui += rz * bui + rx * bdi - ry * bdr;
    dr += rx * bur - ry * bui - rz * bdr;
    di += rx * bui + ry * bur - rz * bdi;
  }

  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t dst_off = (k * ne + i) * ne + j;
  double* dst = comp_eff_out + bg * 4 * kb_plane;
  dst[0 * kb_plane + dst_off] = ur;
  dst[1 * kb_plane + dst_off] = ui;
  dst[2 * kb_plane + dst_off] = dr;
  dst[3 * kb_plane + dst_off] = di;
}

// =============================================================================
// 5. Spinor 5-Plane Local Feature/Thomson/Envelope Jet & Channel Jet Assembly
// =============================================================================

__device__ __forceinline__ void rescale_derivs_sp_dev(double r, double& s, double& ds, double& d2s) {
  if (r < 1.0e-4) {
    const double r2 = r * r;
    const double r3 = r2 * r;
    const double r4 = r2 * r2;
    const double r5 = r4 * r;
    const double r6 = r3 * r3;
    s = 1.0 - 0.5 * r + (1.0 / 3.0) * r2 - 0.25 * r3 + 0.2 * r4 - (1.0 / 6.0) * r5 + (1.0 / 7.0) * r6;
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

template <typename T>
__global__ void build_spinor_1e_and_thomson_jet_kernel(std::size_t B_eff,
                                                       detail::GpuFeatureParams fp,
                                                       std::size_t so_atoms,
                                                       bool use_thomson,
                                                       bool use_spin_in_bb,
                                                       const T* R,
                                                       const double* spins_eff,
                                                       const double* atoms_f64,
                                                       const net::SpinorWavefunction::ThomsonAtom* ta_arr,
                                                       const T* metric_chol_LT,
                                                       DeviceJetView<T> h1_jet_out,
                                                       double* rae_in_5p_out,   // [B_eff * ne * na * 5]
                                                       double* cs_5p_out,       // [B_eff * ne * 5]
                                                       double* w_so_5p_out,     // [B_eff * ne * so_atoms * 3 * 5]
                                                       double* lca_scratch_5p)  // [B_eff * ne * max(na, 1) * 5]
{
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_eff * ne)
    return;

  const std::size_t i = bi % ne;
  const std::size_t bg = bi / ne;
  const T* ri = R + bi * 3;
  const T* Li = (metric_chol_LT != nullptr) ? (metric_chol_LT + bi * 9) : nullptr;

  double* cs_5p = cs_5p_out + bi * 5;
  cs_5p[0] = 1.0;
  cs_5p[1] = cs_5p[2] = cs_5p[3] = cs_5p[4] = 0.0;

  double log_cs_tot[5]{0.0, 0.0, 0.0, 0.0, 0.0};
  double* lca_base = (lca_scratch_5p != nullptr) ? (lca_scratch_5p + bi * na * 5) : nullptr;
  const std::size_t atom_feat_dim = fp.zora_features ? 8 : 4;
  const std::size_t h1_cols = h1_jet_out.channels();

  for (std::size_t a = 0; a < na; ++a) {
    const double ux = static_cast<double>(ri[0]) - atoms_f64[3 * a + 0];
    const double uy = static_cast<double>(ri[1]) - atoms_f64[3 * a + 1];
    const double uz = static_cast<double>(ri[2]) - atoms_f64[3 * a + 2];
    const double u_val[3] = {ux, uy, uz};
    const double r2 = ux * ux + uy * uy + uz * uz;
    const double r = sqrt(r2);

    double u_grad[3][3];
    double g_norm2[3];
    double u_dot_g[3];
    for (int d = 0; d < 3; ++d) {
      if (Li == nullptr) {
        u_grad[d][0] = (d == 0) ? 1.0 : 0.0;
        u_grad[d][1] = (d == 1) ? 1.0 : 0.0;
        u_grad[d][2] = (d == 2) ? 1.0 : 0.0;
      } else {
        u_grad[d][0] = static_cast<double>(Li[0 * 3 + d]);
        u_grad[d][1] = static_cast<double>(Li[1 * 3 + d]);
        u_grad[d][2] = static_cast<double>(Li[2 * 3 + d]);
      }
      g_norm2[d] = u_grad[d][0] * u_grad[d][0] + u_grad[d][1] * u_grad[d][1] + u_grad[d][2] * u_grad[d][2];
      u_dot_g[d] = ux * u_grad[d][0] + uy * u_grad[d][1] + uz * u_grad[d][2];
    }

    double r_in_val = 0.0;
    double r_in_grad[3]{0.0, 0.0, 0.0};
    double r_in_lap = 0.0;

    if (!use_thomson) {
      r_in_val = r;
      if (r > 1.0e-30) {
        const double inv_r = 1.0 / r;
        double lap_acc = 0.0;
        for (int d = 0; d < 3; ++d) {
          r_in_grad[d] = u_dot_g[d] * inv_r;
          lap_acc += g_norm2[d] - r_in_grad[d] * r_in_grad[d];
        }
        r_in_lap = lap_acc * inv_r;
      }
    } else {
      const auto& ta = ta_arr[a];
      const double eps = ta.eps_cusp;
      const double S = sqrt(r2 + eps * eps);
      const double inv_S = 1.0 / S;
      const double inv_S3 = inv_S * inv_S * inv_S;
      r_in_val = r2 / (S + eps);
      for (int d = 0; d < 3; ++d) {
        r_in_grad[d] = u_dot_g[d] * inv_S;
        r_in_lap += g_norm2[d] * inv_S - (u_dot_g[d] * u_dot_g[d]) * inv_S3;
      }

      const double r_cusp = (eps * (r + r_in_val)) / (S + r);
      double* lca = lca_base + a * 5;
      lca[0] = ta.t1_s * r_cusp;
      lca[1] = lca[2] = lca[3] = lca[4] = 0.0;
      if (r > 1.0e-30) {
        const double inv_r = 1.0 / r;
        const double fpr = ta.t1_s * (eps * eps) / (S * (S + r));
        const double fppr = -ta.t1_s * (eps * eps) * inv_S3;
        double lap_lca = 0.0;
        for (int d = 0; d < 3; ++d) {
          const double rhat_gd = u_dot_g[d] * inv_r;
          lca[1 + d] = fpr * rhat_gd;
          lap_lca += fppr * (rhat_gd * rhat_gd) + (fpr * inv_r) * (g_norm2[d] - rhat_gd * rhat_gd);
        }
        lca[4] = lap_lca;
      }
      for (int p = 0; p < 5; ++p)
        log_cs_tot[p] += lca[p];
    }

    double* rae_dst = rae_in_5p_out + (bi * na + a) * 5;
    rae_dst[0] = r_in_val;
    rae_dst[1] = r_in_grad[0];
    rae_dst[2] = r_in_grad[1];
    rae_dst[3] = r_in_grad[2];
    rae_dst[4] = r_in_lap;

    // Build 1e features `feat[5][8]` from `(u_val, u_grad)` and `(r_in_val, r_in_grad, r_in_lap)`:
    double feat[5][8]{};
    const double gr_norm2 = r_in_grad[0] * r_in_grad[0] + r_in_grad[1] * r_in_grad[1] + r_in_grad[2] * r_in_grad[2];
    if (!fp.rescale_inputs) {
      feat[0][0] = r_in_val;
      feat[0][1] = u_val[0];
      feat[0][2] = u_val[1];
      feat[0][3] = u_val[2];
      for (int d = 0; d < 3; ++d) {
        feat[1 + d][0] = r_in_grad[d];
        feat[1 + d][1] = u_grad[d][0];
        feat[1 + d][2] = u_grad[d][1];
        feat[1 + d][3] = u_grad[d][2];
      }
      feat[4][0] = r_in_lap;
    } else {
      const double inv_1pr = 1.0 / (1.0 + r_in_val);
      const double inv_1pr2 = inv_1pr * inv_1pr;
      double s = 0.0, ds = 0.0, d2s = 0.0;
      rescale_derivs_sp_dev(r_in_val, s, ds, d2s);
      feat[0][0] = log1p(r_in_val);
      feat[1][0] = inv_1pr * r_in_grad[0];
      feat[2][0] = inv_1pr * r_in_grad[1];
      feat[3][0] = inv_1pr * r_in_grad[2];
      feat[4][0] = inv_1pr * r_in_lap - inv_1pr2 * gr_norm2;
      const double gs0 = ds * r_in_grad[0];
      const double gs1 = ds * r_in_grad[1];
      const double gs2 = ds * r_in_grad[2];
      const double lap_s = ds * r_in_lap + d2s * gr_norm2;
      for (int c = 0; c < 3; ++c) {
        feat[0][1 + c] = u_val[c] * s;
        feat[1][1 + c] = u_grad[0][c] * s + u_val[c] * gs0;
        feat[2][1 + c] = u_grad[1][c] * s + u_val[c] * gs1;
        feat[3][1 + c] = u_grad[2][c] * s + u_val[c] * gs2;
        feat[4][1 + c] = u_val[c] * lap_s + 2.0 * (u_grad[0][c] * gs0 + u_grad[1][c] * gs1 + u_grad[2][c] * gs2);
      }
    }

    if (fp.zora_features) {
      const double z =
          (a < static_cast<std::size_t>(fp.z_scale_len) && fp.d_z_scale != nullptr) ? fp.d_z_scale[a] : 1.0;
      const double u_lap_zero[3] = {0.0, 0.0, 0.0};
      double z5[5][4];
      primitives::eval_zora_1e_5p(z, u_val, u_grad, u_lap_zero, r_in_val, r_in_grad, r_in_lap, z5);
      for (int p = 0; p < 5; ++p) {
        for (int c = 0; c < 4; ++c)
          feat[p][4 + c] = z5[p][c];
      }
    }

    const std::size_t row_col = i * h1_cols + a * atom_feat_dim;
    for (std::size_t c = 0; c < atom_feat_dim; ++c) {
      h1_jet_out.val_ptr(bg)[row_col + c] = static_cast<T>(feat[0][c]);
      h1_jet_out.grad_ptr(bg, 3 * i + 0)[row_col + c] = static_cast<T>(feat[1][c]);
      h1_jet_out.grad_ptr(bg, 3 * i + 1)[row_col + c] = static_cast<T>(feat[2][c]);
      h1_jet_out.grad_ptr(bg, 3 * i + 2)[row_col + c] = static_cast<T>(feat[3][c]);
      h1_jet_out.lap_ptr(bg)[row_col + c] = static_cast<T>(feat[4][c]);
    }
  }

  if (h1_cols > static_cast<std::size_t>(fp.d1_in)) {
    const double si = (use_spin_in_bb && spins_eff != nullptr) ? spins_eff[bi] : 0.0;
    h1_jet_out.val_ptr(bg)[i * h1_cols + static_cast<std::size_t>(fp.d1_in)] = static_cast<T>(si);
  }

  if (use_thomson && na > 0) {
    const double ev = exp(log_cs_tot[0]);
    const double g0 = log_cs_tot[1], g1 = log_cs_tot[2], g2 = log_cs_tot[3];
    cs_5p[0] = ev;
    cs_5p[1] = ev * g0;
    cs_5p[2] = ev * g1;
    cs_5p[3] = ev * g2;
    cs_5p[4] = ev * (log_cs_tot[4] + g0 * g0 + g1 * g1 + g2 * g2);
  }

  for (std::size_t a = 0; a < so_atoms; ++a) {
    double* w_dst = w_so_5p_out + (bi * so_atoms + a) * 15;
    const double ux = static_cast<double>(ri[0]) - atoms_f64[3 * a + 0];
    const double uy = static_cast<double>(ri[1]) - atoms_f64[3 * a + 1];
    const double uz = static_cast<double>(ri[2]) - atoms_f64[3 * a + 2];
    const double r2 = ux * ux + uy * uy + uz * uz;
    const double r = sqrt(r2);
    const double inv_r = 1.0 / fmax(r, 1.0e-30);
    const double rh[3] = {ux * inv_r, uy * inv_r, uz * inv_r};

    double u_grad[3][3];
    for (int d = 0; d < 3; ++d) {
      if (Li == nullptr) {
        u_grad[d][0] = (d == 0) ? 1.0 : 0.0;
        u_grad[d][1] = (d == 1) ? 1.0 : 0.0;
        u_grad[d][2] = (d == 2) ? 1.0 : 0.0;
      } else {
        u_grad[d][0] = static_cast<double>(Li[0 * 3 + d]);
        u_grad[d][1] = static_cast<double>(Li[1 * 3 + d]);
        u_grad[d][2] = static_cast<double>(Li[2 * 3 + d]);
      }
    }

    double rh_5p[3][5]{};
    for (int c = 0; c < 3; ++c)
      rh_5p[c][0] = rh[c];
    if (r > 1.0e-30) {
      const double inv_r2 = inv_r * inv_r;
      for (int d = 0; d < 3; ++d) {
        const double gx = u_grad[d][0], gy = u_grad[d][1], gz = u_grad[d][2];
        const double gn2 = gx * gx + gy * gy + gz * gz;
        const double dot = rh[0] * gx + rh[1] * gy + rh[2] * gz;
        const double ga[3] = {gx, gy, gz};
        for (int c = 0; c < 3; ++c) {
          rh_5p[c][1 + d] = (ga[c] - rh[c] * dot) * inv_r;
          rh_5p[c][4] += (-2.0 * ga[c] * dot - rh[c] * gn2 + 3.0 * rh[c] * dot * dot) * inv_r2;
        }
      }
    }

    if (!use_thomson) {
      for (int c = 0; c < 3; ++c) {
        for (int p = 0; p < 5; ++p)
          w_dst[c * 5 + p] = rh_5p[c][p];
      }
    } else {
      const auto& ta = ta_arr[a];
      const double Nv = 1.0 + ta.b1_p * r + ta.b2_p * r2;
      const double Np = ta.b1_p + 2.0 * ta.b2_p * r;
      const double Npp = 2.0 * ta.b2_p;
      const double Uv = 1.0 / (1.0 + ta.d1_p * r);
      const double Up = -ta.d1_p * Uv * Uv;
      const double Upp = 2.0 * ta.d1_p * ta.d1_p * Uv * Uv * Uv;
      const double inv_rsat2 = 1.0 / (ta.r_sat_p * ta.r_sat_p);
      const double Qv = 1.0 + r2 * inv_rsat2;
      const double Vv = rsqrt(Qv);
      const double V3 = Vv * Vv * Vv;
      const double Vp = -(r * inv_rsat2) * V3;
      const double Vpp = -inv_rsat2 * V3 + 3.0 * (r2 * inv_rsat2 * inv_rsat2) * V3 * Vv * Vv;

      const double Fv = ta.scale_p * Nv * Uv * Vv;
      const double Fp = ta.scale_p * (Np * Uv * Vv + Nv * Up * Vv + Nv * Uv * Vp);
      const double Fpp = ta.scale_p * (Npp * Uv * Vv + Nv * Upp * Vv + Nv * Uv * Vpp +
                                       2.0 * (Np * Up * Vv + Np * Uv * Vp + Nv * Up * Vp));

      double fp_5p[5]{Fv, 0.0, 0.0, 0.0, 0.0};
      if (r > 1.0e-30) {
        for (int d = 0; d < 3; ++d) {
          const double gx = u_grad[d][0], gy = u_grad[d][1], gz = u_grad[d][2];
          const double gn2 = gx * gx + gy * gy + gz * gz;
          const double dot = rh[0] * gx + rh[1] * gy + rh[2] * gz;
          fp_5p[1 + d] = Fp * dot;
          fp_5p[4] += Fpp * dot * dot + (Fp * inv_r) * (gn2 - dot * dot);
        }
      }

      const double* lca = lca_base + a * 5;
      const double lo0 = log_cs_tot[0] - lca[0];
      const double lo1 = log_cs_tot[1] - lca[1];
      const double lo2 = log_cs_tot[2] - lca[2];
      const double lo3 = log_cs_tot[3] - lca[3];
      const double lo4 = log_cs_tot[4] - lca[4];
      const double eo = exp(lo0);
      const double oc_5p[5] = {eo, eo * lo1, eo * lo2, eo * lo3, eo * (lo4 + lo1 * lo1 + lo2 * lo2 + lo3 * lo3)};

      double cp_5p[5];
      cp_5p[0] = fp_5p[0] * oc_5p[0];
      cp_5p[1] = fp_5p[1] * oc_5p[0] + fp_5p[0] * oc_5p[1];
      cp_5p[2] = fp_5p[2] * oc_5p[0] + fp_5p[0] * oc_5p[2];
      cp_5p[3] = fp_5p[3] * oc_5p[0] + fp_5p[0] * oc_5p[3];
      cp_5p[4] = fp_5p[4] * oc_5p[0] + fp_5p[0] * oc_5p[4] +
                 2.0 * (fp_5p[1] * oc_5p[1] + fp_5p[2] * oc_5p[2] + fp_5p[3] * oc_5p[3]);

      for (int c = 0; c < 3; ++c) {
        double* dst = w_dst + c * 5;
        dst[0] = cp_5p[0] * rh_5p[c][0];
        dst[1] = cp_5p[1] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][1];
        dst[2] = cp_5p[2] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][2];
        dst[3] = cp_5p[3] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][3];
        dst[4] = cp_5p[4] * rh_5p[c][0] + cp_5p[0] * rh_5p[c][4] +
                 2.0 * (cp_5p[1] * rh_5p[c][1] + cp_5p[2] * rh_5p[c][2] + cp_5p[3] * rh_5p[c][3]);
      }
    }
  }
}

template <typename T>
__global__ void append_per_walker_spins_2e_jet_kernel(ConstDeviceJetView<T> ee_jet,
                                                      bool use_spin,
                                                      const double* spins_eff,
                                                      std::size_t ne,
                                                      DeviceJetView<T> h2_jet_out) {
  const std::size_t B_eff = h2_jet_out.batch_size();
  const std::size_t planes = h2_jet_out.num_planes();
  const std::size_t npairs = h2_jet_out.num_tokens();
  const std::size_t d_out = h2_jet_out.channels();
  const std::size_t d_in = d_out - 1;
  const std::size_t total = B_eff * planes * npairs * d_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t c = idx % d_out;
  std::size_t rem = idx / d_out;
  const std::size_t p = rem % npairs;
  rem /= npairs;
  const std::size_t pl = rem % planes;
  const std::size_t bg = rem / planes;

  if (c < d_in) {
    h2_jet_out.data()[idx] = ee_jet.data()[((bg * planes + pl) * npairs + p) * d_in + c];
  } else if (pl == 0 && use_spin && spins_eff != nullptr) {
    const std::size_t i = p / ne;
    const std::size_t j = p % ne;
    h2_jet_out.data()[idx] = (i == j) ? T(0) : static_cast<T>(spins_eff[bg * ne + i] * spins_eff[bg * ne + j]);
  } else {
    h2_jet_out.data()[idx] = T(0);
  }
}

template <typename T>
__global__ void assemble_spinor_channels_jet_kernel(std::size_t B_eff,
                                                    std::size_t ne,
                                                    std::size_t na,
                                                    std::size_t so_atoms,
                                                    std::size_t Kb,
                                                    std::size_t n_orb,
                                                    bool norm_env,
                                                    std::size_t off_pi,
                                                    std::size_t off_sigma,
                                                    const T* params,
                                                    ConstDeviceJetView<T> raw_orb_jet,
                                                    const double* rae_in_5p,
                                                    const double* cs_5p_all,
                                                    const double* w_so_5p_all,
                                                    double* comp_eff_out,
                                                    double* jac_eff_out,
                                                    double* lap_eff_out) {
  const std::size_t M_det = Kb * ne;
  const std::size_t D = 3 * ne;
  const std::size_t total = B_eff * ne * M_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t m = idx % M_det;
  const std::size_t bi = idx / M_det;
  const std::size_t i = bi % ne;
  const std::size_t bg = bi / ne;
  const std::size_t k = m / ne;
  const std::size_t j = m % ne;

  const double inv_sqrt_na = (na > 0) ? (1.0 / sqrt(static_cast<double>(na))) : 1.0;

  auto eval_env_5p = [&](std::size_t orb_col, double env_5p[5]) {
    if (na == 0) {
      env_5p[0] = 1.0;
      env_5p[1] = env_5p[2] = env_5p[3] = env_5p[4] = 0.0;
      return;
    }
    env_5p[0] = env_5p[1] = env_5p[2] = env_5p[3] = env_5p[4] = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      const double* r5 = rae_in_5p + (bi * na + a) * 5;
      const double r = r5[0], gr0 = r5[1], gr1 = r5[2], gr2 = r5[3], lap_r = r5[4];
      const double gr2_n = gr0 * gr0 + gr1 * gr1 + gr2 * gr2;
      const double pi_v = static_cast<double>(params[off_pi + a * n_orb + orb_col]);
      const double sg_v = static_cast<double>(params[off_sigma + a * n_orb + orb_col]);
      const double pi_eff = norm_env ? (pi_v * pow(fmax(sg_v, 0.5), 1.5) * inv_sqrt_na) : pi_v;
      const double ex = exp(-r * sg_v) * pi_eff;
      const double d1 = -sg_v * ex;
      const double d2 = sg_v * sg_v * ex;
      env_5p[0] += ex;
      env_5p[1] += d1 * gr0;
      env_5p[2] += d1 * gr1;
      env_5p[3] += d1 * gr2;
      env_5p[4] += d1 * lap_r + d2 * gr2_n;
    }
  };

  auto mul_5p = [](const double a[5], const double b[5], double out[5]) {
    out[0] = a[0] * b[0];
    out[1] = a[1] * b[0] + a[0] * b[1];
    out[2] = a[2] * b[0] + a[0] * b[2];
    out[3] = a[3] * b[0] + a[0] * b[3];
    out[4] = a[4] * b[0] + a[0] * b[4] + 2.0 * (a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
  };

  const std::size_t row_off = i * (2 * n_orb);
  const T* rv = raw_orb_jet.val_ptr(bg) + row_off;
  const T* rg_loc0 = raw_orb_jet.grad_ptr(bg, 3 * i + 0) + row_off;
  const T* rg_loc1 = raw_orb_jet.grad_ptr(bg, 3 * i + 1) + row_off;
  const T* rg_loc2 = raw_orb_jet.grad_ptr(bg, 3 * i + 2) + row_off;
  const T* rlap = raw_orb_jet.lap_ptr(bg) + row_off;

  double val4[4]{0.0, 0.0, 0.0, 0.0};
  double lap4[4]{0.0, 0.0, 0.0, 0.0};

  auto accum_prod_val_lap = [&](int comp_idx, std::size_t raw_col, const double f5[5]) {
    const double v = static_cast<double>(rv[raw_col]);
    const double g0 = static_cast<double>(rg_loc0[raw_col]);
    const double g1 = static_cast<double>(rg_loc1[raw_col]);
    const double g2 = static_cast<double>(rg_loc2[raw_col]);
    const double lp = static_cast<double>(rlap[raw_col]);
    val4[comp_idx] += f5[0] * v;
    lap4[comp_idx] += f5[0] * lp + f5[4] * v + 2.0 * (f5[1] * g0 + f5[2] * g1 + f5[3] * g2);
  };

  const double* cs_5p = cs_5p_all + bi * 5;
  const std::size_t ch0 = 0 * M_det + m;
  const std::size_t ch1 = 1 * M_det + m;
  double ev0_5p[5], ev1_5p[5], f0_5p[5], f1_5p[5];
  eval_env_5p(ch0, ev0_5p);
  eval_env_5p(ch1, ev1_5p);
  mul_5p(cs_5p, ev0_5p, f0_5p);
  mul_5p(cs_5p, ev1_5p, f1_5p);

  accum_prod_val_lap(0, 2 * ch0 + 0, f0_5p);
  accum_prod_val_lap(1, 2 * ch0 + 1, f0_5p);
  accum_prod_val_lap(2, 2 * ch1 + 0, f1_5p);
  accum_prod_val_lap(3, 2 * ch1 + 1, f1_5p);

  for (std::size_t a = 0; a < so_atoms; ++a) {
    const double* w_a = w_so_5p_all + (bi * so_atoms + a) * 15;
    const double* wx = w_a + 0;
    const double* wy = w_a + 5;
    const double* wz = w_a + 10;
    const std::size_t chu = (2 + 2 * a) * M_det + m;
    const std::size_t chd = (3 + 2 * a) * M_det + m;
    double evu_5p[5], evd_5p[5];
    eval_env_5p(chu, evu_5p);
    eval_env_5p(chd, evd_5p);

    double wz_eu[5], wx_eu[5], wy_eu[5], nwy_eu[5];
    double wx_ed[5], wy_ed[5], nwy_ed[5], nwz_ed[5];
    mul_5p(wz, evu_5p, wz_eu);
    mul_5p(wx, evu_5p, wx_eu);
    mul_5p(wy, evu_5p, wy_eu);
    mul_5p(wx, evd_5p, wx_ed);
    mul_5p(wy, evd_5p, wy_ed);
    mul_5p(wz, evd_5p, nwz_ed);
    for (int p = 0; p < 5; ++p) {
      nwy_eu[p] = -wy_eu[p];
      nwy_ed[p] = -wy_ed[p];
      nwz_ed[p] = -nwz_ed[p];
    }

    accum_prod_val_lap(0, 2 * chu + 0, wz_eu);
    accum_prod_val_lap(0, 2 * chd + 0, wx_ed);
    accum_prod_val_lap(0, 2 * chd + 1, wy_ed);

    accum_prod_val_lap(1, 2 * chu + 1, wz_eu);
    accum_prod_val_lap(1, 2 * chd + 1, wx_ed);
    accum_prod_val_lap(1, 2 * chd + 0, nwy_ed);

    accum_prod_val_lap(2, 2 * chu + 0, wx_eu);
    accum_prod_val_lap(2, 2 * chu + 1, nwy_eu);
    accum_prod_val_lap(2, 2 * chd + 0, nwz_ed);

    accum_prod_val_lap(3, 2 * chu + 1, wx_eu);
    accum_prod_val_lap(3, 2 * chu + 0, wy_eu);
    accum_prod_val_lap(3, 2 * chd + 1, nwz_ed);
  }

  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t dst_off = (k * ne + i) * ne + j;
  double* comp_dst = comp_eff_out + bg * 4 * kb_plane;
  for (int c = 0; c < 4; ++c)
    comp_dst[c * kb_plane + dst_off] = val4[c];
  if (lap_eff_out != nullptr) {
    double* lap_dst = lap_eff_out + bg * 4 * kb_plane;
    for (int c = 0; c < 4; ++c)
      lap_dst[c * kb_plane + dst_off] = lap4[c];
  }

  if (jac_eff_out != nullptr) {
    for (std::size_t d = 0; d < D; ++d) {
      const T* rg_d = raw_orb_jet.grad_ptr(bg, d) + row_off;
      const bool is_local = (d == 3 * i + 0 || d == 3 * i + 1 || d == 3 * i + 2);
      const int loc_b = is_local ? static_cast<int>(d - 3 * i) : -1;
      double g4[4]{0.0, 0.0, 0.0, 0.0};

      auto accum_grad = [&](int comp_idx, std::size_t raw_col, const double f5[5]) {
        double term = f5[0] * static_cast<double>(rg_d[raw_col]);
        if (is_local)
          term += f5[1 + loc_b] * static_cast<double>(rv[raw_col]);
        g4[comp_idx] += term;
      };

      accum_grad(0, 2 * ch0 + 0, f0_5p);
      accum_grad(1, 2 * ch0 + 1, f0_5p);
      accum_grad(2, 2 * ch1 + 0, f1_5p);
      accum_grad(3, 2 * ch1 + 1, f1_5p);

      for (std::size_t a = 0; a < so_atoms; ++a) {
        const double* w_a = w_so_5p_all + (bi * so_atoms + a) * 15;
        const double* wx = w_a + 0;
        const double* wy = w_a + 5;
        const double* wz = w_a + 10;
        const std::size_t chu = (2 + 2 * a) * M_det + m;
        const std::size_t chd = (3 + 2 * a) * M_det + m;
        double evu_5p[5], evd_5p[5];
        eval_env_5p(chu, evu_5p);
        eval_env_5p(chd, evd_5p);

        double wz_eu[5], wx_eu[5], wy_eu[5], nwy_eu[5];
        double wx_ed[5], wy_ed[5], nwy_ed[5], nwz_ed[5];
        mul_5p(wz, evu_5p, wz_eu);
        mul_5p(wx, evu_5p, wx_eu);
        mul_5p(wy, evu_5p, wy_eu);
        mul_5p(wx, evd_5p, wx_ed);
        mul_5p(wy, evd_5p, wy_ed);
        mul_5p(wz, evd_5p, nwz_ed);
        for (int p = 0; p < 5; ++p) {
          nwy_eu[p] = -wy_eu[p];
          nwy_ed[p] = -wy_ed[p];
          nwz_ed[p] = -nwz_ed[p];
        }

        accum_grad(0, 2 * chu + 0, wz_eu);
        accum_grad(0, 2 * chd + 0, wx_ed);
        accum_grad(0, 2 * chd + 1, wy_ed);

        accum_grad(1, 2 * chu + 1, wz_eu);
        accum_grad(1, 2 * chd + 1, wx_ed);
        accum_grad(1, 2 * chd + 0, nwy_ed);

        accum_grad(2, 2 * chu + 0, wx_eu);
        accum_grad(2, 2 * chu + 1, nwy_eu);
        accum_grad(2, 2 * chd + 0, nwz_ed);

        accum_grad(3, 2 * chu + 1, wx_eu);
        accum_grad(3, 2 * chu + 0, wy_eu);
        accum_grad(3, 2 * chd + 1, nwz_ed);
      }

      double* j_dst = jac_eff_out + (bg * D + d) * 4 * kb_plane;
      for (int c = 0; c < 4; ++c)
        j_dst[c * kb_plane + dst_off] = g4[c];
    }
  }
}

// =============================================================================
// 6. Complex Slater `slogdet` + Gauss-Jordan Inverse + Forward-Laplacian + VJP
// =============================================================================

__global__ void assemble_complex_slater_mats_fp64_kernel(std::size_t B_c,
                                                         std::size_t Keff,
                                                         std::size_t ne,
                                                         bool continuous_spin,
                                                         const double* comp_b_4_keff,
                                                         const double* spins_b_ne,
                                                         double* A_re_out,
                                                         double* A_im_out) {
  const std::size_t keff_plane = Keff * ne * ne;
  const std::size_t total = B_c * keff_plane;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t p = idx % keff_plane;
  const std::size_t b = idx / keff_plane;
  const std::size_t i = (p / ne) % ne;

  const double* src = comp_b_4_keff + b * 4 * keff_plane;
  const double ur = src[0 * keff_plane + p];
  const double ui = src[1 * keff_plane + p];
  const double dr = src[2 * keff_plane + p];
  const double di = src[3 * keff_plane + p];
  const double sp = spins_b_ne[b * ne + i];

  if (!continuous_spin) {
    const double cup = 0.5 * (1.0 + sp);
    const double cdn = 0.5 * (1.0 - sp);
    A_re_out[idx] = cup * ur + cdn * dr;
    A_im_out[idx] = cup * ui + cdn * di;
  } else {
    double sn = 0.0, cs = 0.0;
    sincos(sp, &sn, &cs);
    // cup = cs + i*sn, cdn = cs - i*sn
    A_re_out[idx] = cs * ur - sn * ui + cs * dr + sn * di;
    A_im_out[idx] = cs * ui + sn * ur + cs * di - sn * dr;
  }
}

/// Exact IEEE FP64 per-matrix complex Gauss-Jordan `slogdet` + optional `A^{-1}` (`1 <= N` arbitrary!):
/// Uses fast shared memory when `N <= 16` (`8 KB` smem) and `d_aug` global arena memory when `N > 16`.
__global__ void complex_slogdet_inv_per_matrix_fp64_kernel(std::size_t M_mats,
                                                           std::size_t N,
                                                           bool need_inv,
                                                           const double* A_re_in,
                                                           const double* A_im_in,
                                                           double* aug_re_global,
                                                           double* aug_im_global,
                                                           double* phase_re_out,
                                                           double* phase_im_out,
                                                           double* logabs_out,
                                                           int* singular_out,
                                                           double* A_inv_re_out,
                                                           double* A_inv_im_out) {
  const std::size_t m = blockIdx.x;
  if (m >= M_mats)
    return;

  const std::size_t cols = need_inv ? (2 * N) : N;
  __shared__ double sm_re[16 * 32];
  __shared__ double sm_im[16 * 32];
  __shared__ double s_best_mag2[256];
  __shared__ std::size_t s_best_row[256];
  __shared__ int s_singular;
  __shared__ double s_phase_re, s_phase_im, s_logabs;
  __shared__ double s_inv_piv_re, s_inv_piv_im;

  double* W_re = (N <= 16) ? sm_re : (aug_re_global + m * N * cols);
  double* W_im = (N <= 16) ? sm_im : (aug_im_global + m * N * cols);

  const double* src_re = A_re_in + m * N * N;
  const double* src_im = A_im_in + m * N * N;
  for (std::size_t idx = threadIdx.x; idx < N * cols; idx += blockDim.x) {
    const std::size_t r = idx / cols;
    const std::size_t c = idx % cols;
    if (c < N) {
      W_re[idx] = src_re[r * N + c];
      W_im[idx] = src_im[r * N + c];
    } else {
      W_re[idx] = ((c - N) == r) ? 1.0 : 0.0;
      W_im[idx] = 0.0;
    }
  }
  if (threadIdx.x == 0) {
    s_singular = 0;
    s_phase_re = 1.0;
    s_phase_im = 0.0;
    s_logabs = 0.0;
  }
  __syncthreads();

  for (std::size_t p = 0; p < N; ++p) {
    double loc_max = -1.0;
    std::size_t loc_r = p;
    for (std::size_t r = p + threadIdx.x; r < N; r += blockDim.x) {
      const double vr = W_re[r * cols + p];
      const double vi = W_im[r * cols + p];
      const double mag2 = vr * vr + vi * vi;
      if (mag2 > loc_max) {
        loc_max = mag2;
        loc_r = r;
      }
    }
    s_best_mag2[threadIdx.x] = loc_max;
    s_best_row[threadIdx.x] = loc_r;
    __syncthreads();

    for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        const double o_m = s_best_mag2[threadIdx.x + stride];
        const std::size_t o_r = s_best_row[threadIdx.x + stride];
        if (o_m > s_best_mag2[threadIdx.x] || (o_m == s_best_mag2[threadIdx.x] && o_r < s_best_row[threadIdx.x])) {
          s_best_mag2[threadIdx.x] = o_m;
          s_best_row[threadIdx.x] = o_r;
        }
      }
      __syncthreads();
    }

    const double piv_mag2 = s_best_mag2[0];
    const std::size_t piv_r = s_best_row[0];
    if (!(piv_mag2 > 1.0e-600) || !isfinite(piv_mag2)) {
      if (threadIdx.x == 0)
        s_singular = 1;
      __syncthreads();
      break;
    }

    if (piv_r != p) {
      for (std::size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const double tr = W_re[p * cols + c];
        const double ti = W_im[p * cols + c];
        W_re[p * cols + c] = W_re[piv_r * cols + c];
        W_im[p * cols + c] = W_im[piv_r * cols + c];
        W_re[piv_r * cols + c] = tr;
        W_im[piv_r * cols + c] = ti;
      }
      if (threadIdx.x == 0) {
        s_phase_re = -s_phase_re;
        s_phase_im = -s_phase_im;
      }
      __syncthreads();
    }

    if (threadIdx.x == 0) {
      const double pr = W_re[p * cols + p];
      const double pi = W_im[p * cols + p];
      const double pmag = hypot(pr, pi);
      const double u_r = pr / pmag;
      const double u_i = pi / pmag;
      const double np_r = s_phase_re * u_r - s_phase_im * u_i;
      const double np_i = s_phase_re * u_i + s_phase_im * u_r;
      s_phase_re = np_r;
      s_phase_im = np_i;
      s_logabs += log(pmag);
      const double inv_m2 = 1.0 / (pmag * pmag);
      s_inv_piv_re = pr * inv_m2;
      s_inv_piv_im = -pi * inv_m2;
    }
    __syncthreads();

    const double ip_r = s_inv_piv_re;
    const double ip_i = s_inv_piv_im;
    for (std::size_t c = p + threadIdx.x; c < cols; c += blockDim.x) {
      const double vr = W_re[p * cols + c];
      const double vi = W_im[p * cols + c];
      W_re[p * cols + c] = (c == p) ? 1.0 : (vr * ip_r - vi * ip_i);
      W_im[p * cols + c] = (c == p) ? 0.0 : (vr * ip_i + vi * ip_r);
    }
    __syncthreads();

    const std::size_t r_start = need_inv ? 0 : (p + 1);
    const std::size_t n_rows = N - r_start;
    const std::size_t c_start = p + 1;
    const std::size_t n_cols = cols - c_start;
    for (std::size_t idx = threadIdx.x; idx < n_rows * n_cols; idx += blockDim.x) {
      const std::size_t r = r_start + (idx / n_cols);
      if (r == p)
        continue;
      const std::size_t c = c_start + (idx % n_cols);
      const double fr = W_re[r * cols + p];
      const double fi = W_im[r * cols + p];
      const double pr = W_re[p * cols + c];
      const double pi = W_im[p * cols + c];
      W_re[r * cols + c] -= (fr * pr - fi * pi);
      W_im[r * cols + c] -= (fr * pi + fi * pr);
    }
    __syncthreads();
    for (std::size_t r = r_start + threadIdx.x; r < N; r += blockDim.x) {
      if (r != p) {
        W_re[r * cols + p] = 0.0;
        W_im[r * cols + p] = 0.0;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    singular_out[m] = s_singular;
    if (s_singular) {
      phase_re_out[m] = 0.0;
      phase_im_out[m] = 0.0;
      logabs_out[m] = -1.0 / 0.0;
    } else {
      phase_re_out[m] = s_phase_re;
      phase_im_out[m] = s_phase_im;
      logabs_out[m] = s_logabs;
    }
  }

  if (need_inv) {
    double* dst_re = A_inv_re_out + m * N * N;
    double* dst_im = A_inv_im_out + m * N * N;
    for (std::size_t idx = threadIdx.x; idx < N * N; idx += blockDim.x) {
      if (s_singular) {
        dst_re[idx] = 0.0;
        dst_im[idx] = 0.0;
      } else {
        const std::size_t r = idx / N;
        const std::size_t c = idx % N;
        dst_re[idx] = W_re[r * cols + (N + c)];
        dst_im[idx] = W_im[r * cols + (N + c)];
      }
    }
  }
}

__global__ void logsumexp_complex_dets_fp64_kernel(std::size_t B_c,
                                                   std::size_t Keff,
                                                   const double* phase_re,
                                                   const double* phase_im,
                                                   const double* logabs,
                                                   const int* singular,
                                                   const double* j_val,
                                                   const double* s_val,
                                                   double* out_phase,
                                                   double* out_logabs,
                                                   double* alpha_re_out,
                                                   double* alpha_im_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  double max_ld = -1.0 / 0.0;
  for (std::size_t k = 0; k < Keff; ++k) {
    const std::size_t bk = b * Keff + k;
    if (!singular[bk] && logabs[bk] > max_ld)
      max_ld = logabs[bk];
  }

  if (!isfinite(max_ld)) {
    if (out_phase != nullptr)
      out_phase[b] = 0.0;
    if (out_logabs != nullptr)
      out_logabs[b] = -1.0 / 0.0;
    if (alpha_re_out != nullptr && alpha_im_out != nullptr) {
      for (std::size_t k = 0; k < Keff; ++k) {
        alpha_re_out[b * Keff + k] = 0.0;
        alpha_im_out[b * Keff + k] = 0.0;
      }
    }
    return;
  }

  double zr = 0.0, zi = 0.0;
  for (std::size_t k = 0; k < Keff; ++k) {
    const std::size_t bk = b * Keff + k;
    if (!singular[bk]) {
      const double sc = exp(logabs[bk] - max_ld);
      zr += phase_re[bk] * sc;
      zi += phase_im[bk] * sc;
    }
  }
  const double mag = hypot(zr, zi);
  if (!(mag > 0.0)) {
    if (out_phase != nullptr)
      out_phase[b] = 0.0;
    if (out_logabs != nullptr)
      out_logabs[b] = -1.0 / 0.0;
    if (alpha_re_out != nullptr && alpha_im_out != nullptr) {
      for (std::size_t k = 0; k < Keff; ++k) {
        alpha_re_out[b * Keff + k] = 0.0;
        alpha_im_out[b * Keff + k] = 0.0;
      }
    }
    return;
  }

  const double js = ((j_val != nullptr) ? j_val[b] : 0.0) + ((s_val != nullptr) ? s_val[b] : 0.0);
  if (out_phase != nullptr)
    out_phase[b] = atan2(zi, zr);
  if (out_logabs != nullptr)
    out_logabs[b] = log(mag) + max_ld + js;

  if (alpha_re_out != nullptr && alpha_im_out != nullptr) {
    const double inv_m2 = 1.0 / (mag * mag);
    for (std::size_t k = 0; k < Keff; ++k) {
      const std::size_t bk = b * Keff + k;
      if (singular[bk]) {
        alpha_re_out[bk] = 0.0;
        alpha_im_out[bk] = 0.0;
      } else {
        const double sc = exp(logabs[bk] - max_ld);
        const double cr = phase_re[bk] * sc;
        const double ci = phase_im[bk] * sc;
        alpha_re_out[bk] = (cr * zr + ci * zi) * inv_m2;
        alpha_im_out[bk] = (ci * zr - cr * zi) * inv_m2;
      }
    }
  }
}

/// Per-determinant `(b, k)` Forward-Laplacian trace `det_grad[b, k, d] = Tr(dA_d A^{-1})` and
/// `det_lap[b, k] = Tr(A^{-1} lap_A) - sum_d Tr((dA_d A^{-1})^2)` in IEEE FP64!
__global__ void slater_det_grad_lap_fp64_kernel(std::size_t B_c,
                                                std::size_t Keff,
                                                std::size_t ne,
                                                bool continuous_spin,
                                                const int* singular,
                                                const double* A_inv_re,
                                                const double* A_inv_im,
                                                const double* jac_b_d_4_keff,
                                                const double* lap_b_4_keff,
                                                const double* spins_b_ne,
                                                double* H_scratch_re,  // used only if ne > 24
                                                double* H_scratch_im,
                                                double* det_grad_re_out,
                                                double* det_grad_im_out,
                                                double* det_lap_re_out,
                                                double* det_lap_im_out) {
  const std::size_t bk = blockIdx.x;
  if (bk >= B_c * Keff)
    return;

  const std::size_t b = bk / Keff;
  const std::size_t k = bk % Keff;
  const std::size_t D = 3 * ne;
  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;

  if (singular[bk]) {
    for (std::size_t d = threadIdx.x; d < D; d += blockDim.x) {
      det_grad_re_out[bk * D + d] = 0.0;
      det_grad_im_out[bk * D + d] = 0.0;
    }
    if (threadIdx.x == 0) {
      det_lap_re_out[bk] = 0.0;
      det_lap_im_out[bk] = 0.0;
    }
    return;
  }

  __shared__ double sm_H_re[24 * 24];
  __shared__ double sm_H_im[24 * 24];
  __shared__ double sm_red_re[8];
  __shared__ double sm_red_im[8];

  auto block_reduce_cplx = [&](double vr, double vi, double& out_r, double& out_i) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    vr = warp_sum_sp(vr);
    vi = warp_sum_sp(vi);
    if (lane == 0) {
      sm_red_re[wid] = vr;
      sm_red_im[wid] = vi;
    }
    __syncthreads();
    double tr = (threadIdx.x < static_cast<unsigned int>(nw)) ? sm_red_re[threadIdx.x] : 0.0;
    double ti = (threadIdx.x < static_cast<unsigned int>(nw)) ? sm_red_im[threadIdx.x] : 0.0;
    if (wid == 0) {
      tr = warp_sum_sp(tr);
      ti = warp_sum_sp(ti);
    }
    out_r = tr;
    out_i = ti;
  };

  double* H_re = (ne <= 24) ? sm_H_re : (H_scratch_re + bk * nn);
  double* H_im = (ne <= 24) ? sm_H_im : (H_scratch_im + bk * nn);
  const double* Ai_re = A_inv_re + bk * nn;
  const double* Ai_im = A_inv_im + bk * nn;
  const double* lap_src = lap_b_4_keff + b * 4 * keff_plane;

  // 1. `tr_lap = sum_{i, j} A_inv[j, i] * lap_A[i, j]`:
  double loc_tl_r = 0.0, loc_tl_i = 0.0;
  for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
    const std::size_t i = ij / ne;
    const std::size_t j = ij % ne;
    const std::size_t p_off = (k * ne + i) * ne + j;
    const double lur = lap_src[0 * keff_plane + p_off];
    const double lui = lap_src[1 * keff_plane + p_off];
    const double ldr = lap_src[2 * keff_plane + p_off];
    const double ldi = lap_src[3 * keff_plane + p_off];
    const double sp = spins_b_ne[b * ne + i];
    double la_r = 0.0, la_i = 0.0;
    if (!continuous_spin) {
      const double cup = 0.5 * (1.0 + sp), cdn = 0.5 * (1.0 - sp);
      la_r = cup * lur + cdn * ldr;
      la_i = cup * lui + cdn * ldi;
    } else {
      double sn = 0.0, cs = 0.0;
      sincos(sp, &sn, &cs);
      la_r = cs * lur - sn * lui + cs * ldr + sn * ldi;
      la_i = cs * lui + sn * lur + cs * ldi - sn * ldr;
    }
    const double air = Ai_re[j * ne + i];
    const double aii = Ai_im[j * ne + i];
    loc_tl_r += air * la_r - aii * la_i;
    loc_tl_i += air * la_i + aii * la_r;
  }
  double tr_lap_r = 0.0, tr_lap_i = 0.0;
  block_reduce_cplx(loc_tl_r, loc_tl_i, tr_lap_r, tr_lap_i);
  __syncthreads();

  double sum_h2_r = 0.0, sum_h2_i = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const double* jac_d = jac_b_d_4_keff + (b * D + d) * 4 * keff_plane;
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t j = ij % ne;
      const double sp = spins_b_ne[b * ne + i];
      double cup_r = 0.0, cup_i = 0.0, cdn_r = 0.0, cdn_i = 0.0;
      if (!continuous_spin) {
        cup_r = 0.5 * (1.0 + sp);
        cdn_r = 0.5 * (1.0 - sp);
      } else {
        sincos(sp, &cup_i, &cup_r);
        cdn_r = cup_r;
        cdn_i = -cup_i;
      }

      double hr = 0.0, hi = 0.0;
      const std::size_t row_base = (k * ne + i) * ne;
      for (std::size_t p = 0; p < ne; ++p) {
        const std::size_t off = row_base + p;
        const double gur = jac_d[0 * keff_plane + off];
        const double gui = jac_d[1 * keff_plane + off];
        const double gdr = jac_d[2 * keff_plane + off];
        const double gdi = jac_d[3 * keff_plane + off];
        const double da_r = cup_r * gur - cup_i * gui + cdn_r * gdr - cdn_i * gdi;
        const double da_i = cup_r * gui + cup_i * gur + cdn_r * gdi + cdn_i * gdr;
        const double air = Ai_re[p * ne + j];
        const double aii = Ai_im[p * ne + j];
        hr += da_r * air - da_i * aii;
        hi += da_r * aii + da_i * air;
      }
      H_re[ij] = hr;
      H_im[ij] = hi;
    }
    __syncthreads();

    double loc_th_r = 0.0, loc_th_i = 0.0;
    double loc_h2_r = 0.0, loc_h2_i = 0.0;
    for (std::size_t ij = threadIdx.x; ij < nn; ij += blockDim.x) {
      const std::size_t i = ij / ne;
      const std::size_t j = ij % ne;
      const double h_ij_r = H_re[ij];
      const double h_ij_i = H_im[ij];
      if (i == j) {
        loc_th_r += h_ij_r;
        loc_th_i += h_ij_i;
      }
      const double h_ji_r = H_re[j * ne + i];
      const double h_ji_i = H_im[j * ne + i];
      loc_h2_r += h_ij_r * h_ji_r - h_ij_i * h_ji_i;
      loc_h2_i += h_ij_r * h_ji_i + h_ij_i * h_ji_r;
    }
    double th_r = 0.0, th_i = 0.0;
    block_reduce_cplx(loc_th_r, loc_th_i, th_r, th_i);
    if (threadIdx.x == 0) {
      det_grad_re_out[bk * D + d] = th_r;
      det_grad_im_out[bk * D + d] = th_i;
    }
    __syncthreads();
    double h2_r = 0.0, h2_i = 0.0;
    block_reduce_cplx(loc_h2_r, loc_h2_i, h2_r, h2_i);
    if (threadIdx.x == 0) {
      sum_h2_r += h2_r;
      sum_h2_i += h2_i;
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    det_lap_re_out[bk] = tr_lap_r - sum_h2_r;
    det_lap_im_out[bk] = tr_lap_i - sum_h2_i;
  }
}

__global__ void combine_multidet_jet_fp64_kernel(std::size_t B_c,
                                                 std::size_t Keff,
                                                 std::size_t D,
                                                 const int* singular,
                                                 const double* out_logabs,
                                                 const double* alpha_re,
                                                 const double* alpha_im,
                                                 const double* det_grad_re,
                                                 const double* det_grad_im,
                                                 const double* det_lap_re,
                                                 const double* det_lap_im,
                                                 const double* gj,
                                                 const double* gs,
                                                 const double* lap_j,
                                                 const double* lap_s,
                                                 double* grad_re_out,
                                                 double* grad_im_out,
                                                 double* lap_re_out,
                                                 double* lap_im_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  if (!isfinite(out_logabs[b])) {
    if (grad_re_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d)
        grad_re_out[b * D + d] = 0.0;
    }
    if (grad_im_out != nullptr) {
      for (std::size_t d = 0; d < D; ++d)
        grad_im_out[b * D + d] = 0.0;
    }
    if (lap_re_out != nullptr)
      lap_re_out[b] = 0.0;
    if (lap_im_out != nullptr)
      lap_im_out[b] = 0.0;
    return;
  }

  // First compute `g_tot[d] = sum_k alpha_k * det_grad_k[d]`:
  double lap_r = (lap_j != nullptr ? lap_j[b] : 0.0) + (lap_s != nullptr ? lap_s[b] : 0.0);
  double lap_i = 0.0;
  for (std::size_t k = 0; k < Keff; ++k) {
    const std::size_t bk = b * Keff + k;
    if (singular[bk])
      continue;
    const double ar = alpha_re[bk], ai = alpha_im[bk];
    const double lr = det_lap_re[bk], li = det_lap_im[bk];
    lap_r += ar * lr - ai * li;
    lap_i += ar * li + ai * lr;
  }

  for (std::size_t d = 0; d < D; ++d) {
    double gr = 0.0, gi = 0.0;
    for (std::size_t k = 0; k < Keff; ++k) {
      const std::size_t bk = b * Keff + k;
      if (singular[bk])
        continue;
      const double ar = alpha_re[bk], ai = alpha_im[bk];
      const double dgr = det_grad_re[bk * D + d];
      const double dgi = det_grad_im[bk * D + d];
      gr += ar * dgr - ai * dgi;
      gi += ar * dgi + ai * dgr;
    }
    for (std::size_t k = 0; k < Keff; ++k) {
      const std::size_t bk = b * Keff + k;
      if (singular[bk])
        continue;
      const double df_r = det_grad_re[bk * D + d] - gr;
      const double df_i = det_grad_im[bk * D + d] - gi;
      const double df2_r = df_r * df_r - df_i * df_i;
      const double df2_i = 2.0 * df_r * df_i;
      const double ar = alpha_re[bk], ai = alpha_im[bk];
      lap_r += ar * df2_r - ai * df2_i;
      lap_i += ar * df2_i + ai * df2_r;
    }
    if (grad_re_out != nullptr) {
      grad_re_out[b * D + d] = gr + (gj != nullptr ? gj[b * D + d] : 0.0) + (gs != nullptr ? gs[b * D + d] : 0.0);
    }
    if (grad_im_out != nullptr) {
      grad_im_out[b * D + d] = gi;
    }
  }

  if (lap_re_out != nullptr)
    lap_re_out[b] = lap_r;
  if (lap_im_out != nullptr)
    lap_im_out[b] = lap_i;
}

__global__ void combine_parity_primal_fp64_kernel(std::size_t B_c,
                                                  double parity_sgn,
                                                  const double* p1,
                                                  const double* l1,
                                                  const double* p2,
                                                  const double* l2,
                                                  double* p_out,
                                                  double* l_out,
                                                  double* w1_re_out,
                                                  double* w1_im_out,
                                                  double* w2_re_out,
                                                  double* w2_im_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  const double m = fmax(l1[b], l2[b]);
  if (!isfinite(m)) {
    if (p_out != nullptr)
      p_out[b] = 0.0;
    if (l_out != nullptr)
      l_out[b] = -1.0 / 0.0;
    if (w1_re_out != nullptr) {
      w1_re_out[b] = w1_im_out[b] = w2_re_out[b] = w2_im_out[b] = 0.0;
    }
    return;
  }

  double z1_r = 0.0, z1_i = 0.0, z2_r = 0.0, z2_i = 0.0;
  if (isfinite(l1[b])) {
    const double e1 = exp(l1[b] - m);
    z1_r = e1 * cos(p1[b]);
    z1_i = e1 * sin(p1[b]);
  }
  if (isfinite(l2[b])) {
    const double e2 = parity_sgn * exp(l2[b] - m);
    z2_r = e2 * cos(p2[b]);
    z2_i = e2 * sin(p2[b]);
  }
  const double zr = z1_r + z2_r;
  const double zi = z1_i + z2_i;
  const double mag = hypot(zr, zi);
  if (!(mag > 0.0)) {
    if (p_out != nullptr)
      p_out[b] = 0.0;
    if (l_out != nullptr)
      l_out[b] = -1.0 / 0.0;
    if (w1_re_out != nullptr) {
      w1_re_out[b] = w1_im_out[b] = w2_re_out[b] = w2_im_out[b] = 0.0;
    }
    return;
  }

  if (p_out != nullptr)
    p_out[b] = atan2(zi, zr);
  if (l_out != nullptr)
    l_out[b] = m + log(mag);
  if (w1_re_out != nullptr) {
    const double inv_m2 = 1.0 / (mag * mag);
    w1_re_out[b] = (z1_r * zr + z1_i * zi) * inv_m2;
    w1_im_out[b] = (z1_i * zr - z1_r * zi) * inv_m2;
    w2_re_out[b] = (z2_r * zr + z2_i * zi) * inv_m2;
    w2_im_out[b] = (z2_i * zr - z2_r * zi) * inv_m2;
  }
}

__global__ void combine_parity_jet_fp64_kernel(std::size_t B_c,
                                               std::size_t D,
                                               double parity_sgn,
                                               const double* p1,
                                               const double* l1,
                                               const double* g1_r,
                                               const double* g1_i,
                                               const double* lap1_r,
                                               const double* lap1_i,
                                               const double* p2,
                                               const double* l2,
                                               const double* g2_r,
                                               const double* g2_i,
                                               const double* lap2_r,
                                               const double* lap2_i,
                                               double* p_out,
                                               double* l_out,
                                               double* gr_out,
                                               double* gi_out,
                                               double* lap_r_out,
                                               double* lap_i_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  const double m = fmax(l1[b], l2[b]);
  if (!isfinite(m)) {
    if (p_out != nullptr)
      p_out[b] = 0.0;
    if (l_out != nullptr)
      l_out[b] = -1.0 / 0.0;
    if (gr_out != nullptr)
      for (std::size_t d = 0; d < D; ++d)
        gr_out[b * D + d] = 0.0;
    if (gi_out != nullptr)
      for (std::size_t d = 0; d < D; ++d)
        gi_out[b * D + d] = 0.0;
    if (lap_r_out != nullptr)
      lap_r_out[b] = 0.0;
    if (lap_i_out != nullptr)
      lap_i_out[b] = 0.0;
    return;
  }

  double z1_r = 0.0, z1_i = 0.0, z2_r = 0.0, z2_i = 0.0;
  if (isfinite(l1[b])) {
    const double e1 = exp(l1[b] - m);
    z1_r = e1 * cos(p1[b]);
    z1_i = e1 * sin(p1[b]);
  }
  if (isfinite(l2[b])) {
    const double e2 = parity_sgn * exp(l2[b] - m);
    z2_r = e2 * cos(p2[b]);
    z2_i = e2 * sin(p2[b]);
  }
  const double zr = z1_r + z2_r, zi = z1_i + z2_i;
  const double mag = hypot(zr, zi);
  if (!(mag > 0.0)) {
    if (p_out != nullptr)
      p_out[b] = 0.0;
    if (l_out != nullptr)
      l_out[b] = -1.0 / 0.0;
    if (gr_out != nullptr)
      for (std::size_t d = 0; d < D; ++d)
        gr_out[b * D + d] = 0.0;
    if (gi_out != nullptr)
      for (std::size_t d = 0; d < D; ++d)
        gi_out[b * D + d] = 0.0;
    if (lap_r_out != nullptr)
      lap_r_out[b] = 0.0;
    if (lap_i_out != nullptr)
      lap_i_out[b] = 0.0;
    return;
  }

  const double inv_m2 = 1.0 / (mag * mag);
  const double w1_r = (z1_r * zr + z1_i * zi) * inv_m2;
  const double w1_i = (z1_i * zr - z1_r * zi) * inv_m2;
  const double w2_r = (z2_r * zr + z2_i * zi) * inv_m2;
  const double w2_i = (z2_i * zr - z2_r * zi) * inv_m2;

  double diff1_r = 0.0, diff1_i = 0.0;
  double diff2_r = 0.0, diff2_i = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const double a1r = g1_r[b * D + d], a1i = g1_i[b * D + d];
    const double a2r = g2_r[b * D + d], a2i = g2_i[b * D + d];
    const double gtr = w1_r * a1r - w1_i * a1i + w2_r * a2r - w2_i * a2i;
    const double gti = w1_r * a1i + w1_i * a1r + w2_r * a2i + w2_i * a2r;
    if (gr_out != nullptr)
      gr_out[b * D + d] = gtr;
    if (gi_out != nullptr)
      gi_out[b * D + d] = gti;

    const double df1r = a1r - gtr, df1i = a1i - gti;
    const double df2r = a2r - gtr, df2i = a2i - gti;
    diff1_r += df1r * df1r - df1i * df1i;
    diff1_i += 2.0 * df1r * df1i;
    diff2_r += df2r * df2r - df2i * df2i;
    diff2_i += 2.0 * df2r * df2i;
  }

  const double t1r = lap1_r[b] + diff1_r, t1i = lap1_i[b] + diff1_i;
  const double t2r = lap2_r[b] + diff2_r, t2i = lap2_i[b] + diff2_i;
  if (p_out != nullptr)
    p_out[b] = atan2(zi, zr);
  if (l_out != nullptr)
    l_out[b] = m + log(mag);
  if (lap_r_out != nullptr)
    lap_r_out[b] = w1_r * t1r - w1_i * t1i + w2_r * t2r - w2_i * t2i;
  if (lap_i_out != nullptr)
    lap_i_out[b] = w1_r * t1i + w1_i * t1r + w2_r * t2i + w2_i * t2r;
}

// =============================================================================
// 7. Reverse-Mode Wirtinger Cotangents, Envelope/Norm VJP & Complex KFAC
// =============================================================================

__global__ void build_slater_wirtinger_cot_fp64_kernel(std::size_t B_c,
                                                       std::size_t Keff,
                                                       std::size_t ne,
                                                       bool continuous_spin,
                                                       const int* singular,
                                                       const double* out_logabs,
                                                       const double* alpha_re,
                                                       const double* alpha_im,
                                                       const double* A_inv_re,
                                                       const double* A_inv_im,
                                                       const double* spins_b_ne,
                                                       double* cot_re_b_4_keff,
                                                       double* cot_im_b_4_keff) {
  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const std::size_t total = B_c * keff_plane;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t p = idx % keff_plane;
  const std::size_t b = idx / keff_plane;
  const std::size_t k = p / nn;
  const std::size_t ij = p % nn;
  const std::size_t i = ij / ne;
  const std::size_t j = ij % ne;
  const std::size_t bk = b * Keff + k;

  double* dst_r = cot_re_b_4_keff + b * 4 * keff_plane;
  double* dst_i = cot_im_b_4_keff + b * 4 * keff_plane;
  if (singular[bk] || !isfinite(out_logabs[b])) {
    for (int c = 0; c < 4; ++c) {
      dst_r[c * keff_plane + p] = 0.0;
      dst_i[c * keff_plane + p] = 0.0;
    }
    return;
  }

  const double ar = alpha_re[bk], ai = alpha_im[bk];
  const double air = A_inv_re[bk * nn + (j * ne + i)];
  const double aii = A_inv_im[bk * nn + (j * ne + i)];
  const double wg_r = ar * air - ai * aii;
  const double wg_i = ar * aii + ai * air;

  const double sp = spins_b_ne[b * ne + i];
  double cup_r = 0.0, cup_i = 0.0, cdn_r = 0.0, cdn_i = 0.0;
  if (!continuous_spin) {
    cup_r = 0.5 * (1.0 + sp);
    cdn_r = 0.5 * (1.0 - sp);
  } else {
    sincos(sp, &cup_i, &cup_r);
    cdn_r = cup_r;
    cdn_i = -cup_i;
  }

  const double wu_r = wg_r * cup_r - wg_i * cup_i;
  const double wu_i = wg_r * cup_i + wg_i * cup_r;
  const double wd_r = wg_r * cdn_r - wg_i * cdn_i;
  const double wd_i = wg_r * cdn_i + wg_i * cdn_r;

  dst_r[0 * keff_plane + p] = +wu_r;
  dst_r[1 * keff_plane + p] = -wu_i;
  dst_r[2 * keff_plane + p] = +wd_r;
  dst_r[3 * keff_plane + p] = -wd_i;

  dst_i[0 * keff_plane + p] = +wu_i;
  dst_i[1 * keff_plane + p] = +wu_r;
  dst_i[2 * keff_plane + p] = +wd_i;
  dst_i[3 * keff_plane + p] = +wd_r;
}

template <typename T>
__global__ void unpack_cot_to_raw_and_denv_kernel(std::size_t B_eff,
                                                  std::size_t ne,
                                                  std::size_t na,
                                                  std::size_t so_atoms,
                                                  std::size_t Kb,
                                                  std::size_t n_orb,
                                                  bool norm_env,
                                                  std::size_t off_pi,
                                                  std::size_t off_sigma,
                                                  const T* params,
                                                  const T* raw_orb,
                                                  const T* ae,
                                                  const T* r_ae_sm,
                                                  const double* r_exact,
                                                  const double* c_s_tot,
                                                  const double* c_p_atoms,
                                                  const double* cot_eff_4_kb,
                                                  T* draw_orb_out,
                                                  double* denv_bi_orb_out) {
  const std::size_t M_det = Kb * ne;
  const std::size_t total = B_eff * ne * M_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;

  const std::size_t m = idx % M_det;
  const std::size_t bi = idx / M_det;
  const std::size_t i = bi % ne;
  const std::size_t bg = bi / ne;
  const std::size_t k = m / ne;
  const std::size_t j = m % ne;

  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t src_off = (k * ne + i) * ne + j;
  const double* cot = cot_eff_4_kb + bg * 4 * kb_plane;
  const double gur = cot[0 * kb_plane + src_off];
  const double gui = cot[1 * kb_plane + src_off];
  const double gdr = cot[2 * kb_plane + src_off];
  const double gdi = cot[3 * kb_plane + src_off];

  const double inv_sqrt_na = (na > 0) ? (1.0 / sqrt(static_cast<double>(na))) : 1.0;
  auto eval_env = [&](std::size_t orb_col) -> double {
    if (na == 0)
      return 1.0;
    double acc = 0.0;
    for (std::size_t a = 0; a < na; ++a) {
      const double r_in = static_cast<double>(r_ae_sm[bi * na + a]);
      const double pi_v = static_cast<double>(params[off_pi + a * n_orb + orb_col]);
      const double sg_v = static_cast<double>(params[off_sigma + a * n_orb + orb_col]);
      const double sc = norm_env ? (pow(fmax(sg_v, 0.5), 1.5) * inv_sqrt_na) : 1.0;
      acc += exp(-r_in * sg_v) * sc * pi_v;
    }
    return acc;
  };

  const T* ro = raw_orb + bi * (2 * n_orb);
  T* dro = draw_orb_out + bi * (2 * n_orb);
  double* denv = (denv_bi_orb_out != nullptr) ? (denv_bi_orb_out + bi * n_orb) : nullptr;

  auto write_ch = [&](std::size_t orb_col, double dp_r, double dp_i) {
    const double ev = eval_env(orb_col);
    dro[2 * orb_col + 0] = static_cast<T>(dp_r * ev);
    dro[2 * orb_col + 1] = static_cast<T>(dp_i * ev);
    if (denv != nullptr) {
      denv[orb_col] = dp_r * static_cast<double>(ro[2 * orb_col + 0]) + dp_i * static_cast<double>(ro[2 * orb_col + 1]);
    }
  };

  const double cs = (c_s_tot != nullptr) ? c_s_tot[bi] : 1.0;
  write_ch(0 * M_det + m, cs * gur, cs * gui);
  write_ch(1 * M_det + m, cs * gdr, cs * gdi);

  for (std::size_t a = 0; a < so_atoms; ++a) {
    const double inv_r = 1.0 / fmax(r_exact[bi * na + a], 1.0e-30);
    const T* aev = ae + (bi * na + a) * 3;
    const double rx = static_cast<double>(aev[0]) * inv_r;
    const double ry = static_cast<double>(aev[1]) * inv_r;
    const double rz = static_cast<double>(aev[2]) * inv_r;
    const double cp = (c_p_atoms != nullptr) ? c_p_atoms[bi * na + a] : 1.0;

    write_ch((2 + 2 * a) * M_det + m, cp * (rz * gur + rx * gdr + ry * gdi), cp * (rz * gui - ry * gdr + rx * gdi));
    write_ch((3 + 2 * a) * M_det + m, cp * (rx * gur - ry * gui - rz * gdr), cp * (ry * gur + rx * gui - rz * gdi));
  }
}

template <typename T>
__global__ void reduce_env_vjp_per_walker_kernel(std::size_t B_c,
                                                 std::size_t G_ne,
                                                 std::size_t na,
                                                 std::size_t n_orb,
                                                 bool norm_env,
                                                 std::size_t off_pi,
                                                 std::size_t off_sigma,
                                                 const T* params,
                                                 const T* r_ae_sm,
                                                 const double* denv_bi_orb,
                                                 DeviceMatrixView<T> O_c) {
  const std::size_t env_sz = na * n_orb;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * env_sz || O_c.empty())
    return;

  const std::size_t am = idx % env_sz;
  const std::size_t b = idx / env_sz;
  const std::size_t a = am / n_orb;
  const std::size_t m = am % n_orb;

  const double pi_m = static_cast<double>(params[off_pi + am]);
  const double sg_m = static_cast<double>(params[off_sigma + am]);
  const double inv_sqrt_na = 1.0 / sqrt(static_cast<double>(na));
  const double sc = norm_env ? (pow(fmax(sg_m, 0.5), 1.5) * inv_sqrt_na) : 1.0;
  const double dlog_sc = (norm_env && sg_m > 0.5) ? (1.5 / sg_m) : 0.0;

  double dpi = 0.0;
  double dsig = 0.0;
  for (std::size_t t = 0; t < G_ne; ++t) {
    const std::size_t bi = b * G_ne + t;
    const double r_in = static_cast<double>(r_ae_sm[bi * na + a]);
    const double de = denv_bi_orb[bi * n_orb + m];
    const double ex_sc = exp(-r_in * sg_m) * sc;
    dpi += de * ex_sc;
    dsig += de * (dlog_sc - r_in) * ex_sc * pi_m;
  }
  O_c(b, off_pi + am) = static_cast<T>(dpi);
  O_c(b, off_sigma + am) = static_cast<T>(dsig);
}

template <typename T>
__global__ void layernorm_vjp_sp_warp_kernel(const T* X_in,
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

  const T* x_r = X_in + row * C;
  const T* dy_r = dY + row * C;
  T* dx_r = dX_out + row * C;
  T* dyxh_r = dy_xh_out + row * C;
  const double inv_c = 1.0 / static_cast<double>(C);

  double sum_x = 0.0;
  for (std::size_t c = lane; c < C; c += 32)
    sum_x += static_cast<double>(x_r[c]);
  const double mean = warp_sum_sp(sum_x) * inv_c;

  double sum_u2 = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double u = static_cast<double>(x_r[c]) - mean;
    sum_u2 = fma(u, u, sum_u2);
  }
  const double s = rsqrt(warp_sum_sp(sum_u2) * inv_c + kNormEps);

  double sum_dxh = 0.0, sum_dxh_xh = 0.0;
  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(x_r[c]) - mean) * s;
    const double dyc = static_cast<double>(dy_r[c]);
    dyxh_r[c] = static_cast<T>(dyc * xh);
    const double dxh = dyc * static_cast<double>(scale[c]);
    sum_dxh += dxh;
    sum_dxh_xh = fma(dxh, xh, sum_dxh_xh);
  }
  const double mean_dxh = warp_sum_sp(sum_dxh) * inv_c;
  const double mean_dxh_xh = warp_sum_sp(sum_dxh_xh) * inv_c;

  for (std::size_t c = lane; c < C; c += 32) {
    const double xh = (static_cast<double>(x_r[c]) - mean) * s;
    const double dxh = static_cast<double>(dy_r[c]) * static_cast<double>(scale[c]);
    dx_r[c] = static_cast<T>(s * (dxh - mean_dxh - xh * mean_dxh_xh));
  }
}

template <typename T>
__global__ void rmsnorm_vjp_sp_warp_kernel(const T* X_in,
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

  primitives::rmsnorm_vjp_row(X_in + row * C, scale, dY + row * C, C, kNormEps, dX_out + row * C, dy_xh_out + row * C,
                              false, lane);
}

template <typename T>
__global__ void reduce_norm_params_per_walker_sp_kernel(std::size_t B_c,
                                                        std::size_t G_ne,
                                                        std::size_t C,
                                                        bool has_offset,
                                                        std::size_t off_offset,
                                                        std::size_t off_scale,
                                                        const T* dY,
                                                        const T* dy_xh,
                                                        DeviceMatrixView<T> O_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C || O_c.empty())
    return;
  const std::size_t b = idx / C;
  const std::size_t c = idx % C;

  double sum_off = 0.0, sum_sc = 0.0;
  for (std::size_t t = 0; t < G_ne; ++t) {
    const std::size_t row_c = (b * G_ne + t) * C + c;
    if (has_offset)
      sum_off += static_cast<double>(dY[row_c]);
    sum_sc += static_cast<double>(dy_xh[row_c]);
  }
  if (has_offset)
    O_c(b, off_offset + c) = static_cast<T>(sum_off);
  O_c(b, off_scale + c) = static_cast<T>(sum_sc);
}

template <typename T>
void accum_kfac_G_im_chunked(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             std::size_t num_tokens,
                             ConstDeviceMatrixView<T> dY_im,
                             DeviceKfacStats<T>* kfac_stats,
                             std::size_t blk_idx) {
  if (kfac_stats == nullptr || blk_idx >= kfac_stats->num_blocks() || !(*kfac_stats)[blk_idx].has_kronecker() ||
      B_c == 0 || num_tokens == 0) {
    return;
  }
  auto& kp = (*kfac_stats)[blk_idx].kron[0];
  const std::size_t M = B_c * num_tokens;
  const std::size_t d_g = kp.d_g;
  const T alpha = static_cast<T>(2.0 / static_cast<double>(B_total * num_tokens));
  blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, d_g, d_g, M, alpha, dY_im.data(), dY_im.ld(),
                dY_im.data(), dY_im.ld(), T(1), kp.d_G.data(), d_g);
}

template <typename T>
__global__ void accum_kfac_diag_complex_kernel(ConstDeviceMatrixView<T> O_re_c,
                                               ConstDeviceMatrixView<T> O_im_c,
                                               std::size_t param_offset,
                                               std::size_t param_size,
                                               double inv_b_total,
                                               T* diag_sq_acc,
                                               T* diag_sum_acc) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= param_size)
    return;
  const std::size_t B_c = O_re_c.rows();
  const std::size_t col = param_offset + i;
  double sum_sq = 0.0, sum_re = 0.0;
  for (std::size_t b = 0; b < B_c; ++b) {
    const double gr = static_cast<double>(O_re_c(b, col));
    const double gi = O_im_c.empty() ? 0.0 : static_cast<double>(O_im_c(b, col));
    sum_sq += gr * gr + gi * gi;
    sum_re += gr;
  }
  diag_sq_acc[i] = static_cast<T>(static_cast<double>(diag_sq_acc[i]) + (2.0 * inv_b_total) * sum_sq);
  if (diag_sum_acc != nullptr) {
    diag_sum_acc[i] = static_cast<T>(static_cast<double>(diag_sum_acc[i]) + inv_b_total * sum_re);
  }
}

template <typename T>
__global__ void combine_parity_O_chunk_kernel(std::size_t B_c,
                                              std::size_t P,
                                              const double* w1_re,
                                              const double* w1_im,
                                              const double* w2_re,
                                              const double* w2_im,
                                              ConstDeviceMatrixView<T> O1_re,
                                              ConstDeviceMatrixView<T> O1_im,
                                              ConstDeviceMatrixView<T> O2_re,
                                              ConstDeviceMatrixView<T> O2_im,
                                              DeviceMatrixView<T> O_re_out,
                                              DeviceMatrixView<T> O_im_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * P)
    return;
  const std::size_t b = idx / P;
  const std::size_t p = idx % P;

  const double a1r = static_cast<double>(O1_re(b, p));
  const double a1i = static_cast<double>(O1_im(b, p));
  const double a2r = static_cast<double>(O2_re(b, p));
  const double a2i = static_cast<double>(O2_im(b, p));

  O_re_out(b, p) = static_cast<T>(w1_re[b] * a1r - w1_im[b] * a1i + w2_re[b] * a2r - w2_im[b] * a2i);
  O_im_out(b, p) = static_cast<T>(w1_re[b] * a1i + w1_im[b] * a1r + w2_re[b] * a2i + w2_im[b] * a2r);
}

template <typename T>
__global__ void accum_weighted_complex_grad_kernel(ConstDeviceMatrixView<T> O_re_c,
                                                   ConstDeviceMatrixView<T> O_im_c,
                                                   const double* w_re_c,
                                                   const double* w_im_c,
                                                   T* grad_params_acc) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B_c = O_re_c.rows();
  const std::size_t P = O_re_c.cols();
  if (p >= P)
    return;

  double acc = 0.0;
  for (std::size_t b = 0; b < B_c; ++b) {
    const double wr = (w_re_c != nullptr) ? w_re_c[b] : 1.0;
    const double wi = (w_im_c != nullptr) ? w_im_c[b] : 0.0;
    const double oi = O_im_c.empty() ? 0.0 : static_cast<double>(O_im_c(b, p));
    acc += wr * static_cast<double>(O_re_c(b, p)) + wi * oi;
  }
  grad_params_acc[p] = static_cast<T>(static_cast<double>(grad_params_acc[p]) + acc);
}

template <typename T>
void eval_self_attn_vjp_sp(CudaContext& ctx,
                           std::size_t B_c,
                           std::size_t B_total,
                           std::size_t G,
                           std::size_t ne,
                           std::size_t H,
                           std::size_t dh,
                           ConstDeviceMatrixView<T> X,
                           const net::SpinorWavefunction::AttentionMeta& am,
                           const T* params,
                           ConstDeviceMatrixView<T> dOut,
                           DeviceMatrixView<T> dX_accum,
                           DeviceMatrixView<T> O_c,
                           DeviceKfacStats<T>* kfac_stats,
                           bool kfac_g_only) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t B_eff = B_c * G;
  const std::size_t G_ne = G * ne;
  const std::size_t d_attn = H * dh;
  const std::size_t tot = B_eff * ne * d_attn;
  const unsigned int blk = static_cast<unsigned int>((tot + 255) / 256);

  ConstDeviceMatrixView<T> W_q(params + am.q_w.off_w, d_attn, d_attn);
  ConstDeviceMatrixView<T> W_k(params + am.k_w.off_w, d_attn, d_attn);
  ConstDeviceMatrixView<T> W_v(params + am.v_w.off_w, d_attn, d_attn);
  ConstDeviceMatrixView<T> W_out(params + am.attn_output.off_w, d_attn, d_attn);

  DeviceMatrixView<T> Q = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  DeviceMatrixView<T> K = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  DeviceMatrixView<T> V = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  blas::gemm<T>(ctx, X, W_q, Q);
  blas::gemm<T>(ctx, X, W_k, K);
  blas::gemm<T>(ctx, X, W_v, V);

  T* Qh = ctx.arena().alloc<T>(tot);
  T* Kh = ctx.arena().alloc<T>(tot);
  T* Vh = ctx.arena().alloc<T>(tot);
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(Q.data(), Qh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(K.data(), Kh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(V.data(), Vh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();

  const std::size_t bh = B_eff * H;
  const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(dh)));
  T* Sh = ctx.arena().alloc<T>(bh * ne * ne);
  T* Ph = ctx.arena().alloc<T>(bh * ne * ne);
  T* Ah = ctx.arena().alloc<T>(tot);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, dh, scale, Qh, dh,
                                static_cast<long long>(ne * dh), Kh, dh, static_cast<long long>(ne * dh), T(0), Sh, ne,
                                static_cast<long long>(ne * ne), bh);
  const std::size_t s_rows = bh * ne;
  const unsigned int s_blk = static_cast<unsigned int>((s_rows * 32 + 127) / 128);
  softmax_primal_sp_warp_kernel<T><<<s_blk, 128, 0, ctx.stream()>>>(Sh, Ph, s_rows, ne);
  FERMINET_CUDA_LAUNCH_CHECK();
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, dh, ne, T(1), Ph, ne,
                                static_cast<long long>(ne * ne), Vh, dh, static_cast<long long>(ne * dh), T(0), Ah, dh,
                                static_cast<long long>(ne * dh), bh);

  DeviceMatrixView<T> cat = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  merge_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(Ah, cat.data(), B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();

  DeviceMatrixView<T> dAttn = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, cat, W_out, dOut, dAttn, DeviceMatrixView<T>{}, nullptr, false,
                                false, kfac_g_only ? nullptr : kfac_stats, am.attn_output.blk_idx, false, O_c,
                                am.attn_output.off_w, 0);
  if (kfac_g_only) {
    accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dOut, kfac_stats, am.attn_output.blk_idx);
  }

  T* dAh = ctx.arena().alloc<T>(tot);
  split_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(dAttn.data(), dAh, B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();

  T* dPh = ctx.arena().alloc<T>(bh * ne * ne);
  T* dSh = ctx.arena().alloc<T>(bh * ne * ne);
  T* dQh = ctx.arena().alloc<T>(tot);
  T* dKh = ctx.arena().alloc<T>(tot);
  T* dVh = ctx.arena().alloc<T>(tot);

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, ne, ne, dh, T(1), dAh, dh,
                                static_cast<long long>(ne * dh), Vh, dh, static_cast<long long>(ne * dh), T(0), dPh, ne,
                                static_cast<long long>(ne * ne), bh);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, dh, ne, T(1), Ph, ne,
                                static_cast<long long>(ne * ne), dAh, dh, static_cast<long long>(ne * dh), T(0), dVh,
                                dh, static_cast<long long>(ne * dh), bh);
  softmax_vjp_sp_warp_kernel<T><<<s_blk, 128, 0, ctx.stream()>>>(Ph, dPh, dSh, s_rows, ne);
  FERMINET_CUDA_LAUNCH_CHECK();
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, ne, dh, ne, scale, dSh, ne,
                                static_cast<long long>(ne * ne), Kh, dh, static_cast<long long>(ne * dh), T(0), dQh, dh,
                                static_cast<long long>(ne * dh), bh);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, dh, ne, scale, dSh, ne,
                                static_cast<long long>(ne * ne), Qh, dh, static_cast<long long>(ne * dh), T(0), dKh, dh,
                                static_cast<long long>(ne * dh), bh);

  DeviceMatrixView<T> dQ = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  DeviceMatrixView<T> dK = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  DeviceMatrixView<T> dV = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_attn);
  merge_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(dQh, dQ.data(), B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  merge_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(dKh, dK.data(), B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();
  merge_heads_sp_kernel<T><<<blk, 256, 0, ctx.stream()>>>(dVh, dV.data(), B_eff, ne, H, dh);
  FERMINET_CUDA_LAUNCH_CHECK();

  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, X, W_q, dQ, dX_accum, DeviceMatrixView<T>{}, nullptr, false,
                                true, kfac_g_only ? nullptr : kfac_stats, am.q_w.blk_idx, false, O_c, am.q_w.off_w, 0);
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, X, W_k, dK, dX_accum, DeviceMatrixView<T>{}, nullptr, false,
                                true, kfac_g_only ? nullptr : kfac_stats, am.k_w.blk_idx, false, O_c, am.k_w.off_w, 0);
  detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, X, W_v, dV, dX_accum, DeviceMatrixView<T>{}, nullptr, false,
                                true, kfac_g_only ? nullptr : kfac_stats, am.v_w.blk_idx, false, O_c, am.v_w.off_w, 0);
  if (kfac_g_only) {
    accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dQ, kfac_stats, am.q_w.blk_idx);
    accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dK, kfac_stats, am.k_w.blk_idx);
    accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dV, kfac_stats, am.v_w.blk_idx);
  }
}

// =============================================================================
// 8. Complex 2c-GHF Orbital-MSE Loss & Cotangent Kernel
// =============================================================================

__global__ void build_ghf_mse_cot_fp64_kernel(std::size_t B_c,
                                              std::size_t Keff,
                                              std::size_t ne,
                                              bool continuous_spin,
                                              bool has_jastrow,
                                              double inv_b_total,
                                              const double* comp_b_4_keff,
                                              const double* spins_b_ne,
                                              const double* j_val_b,
                                              const double* target_re_b_nn,
                                              const double* target_im_b_nn,
                                              double* loss_b_out,
                                              double* dj_scale_b_out,
                                              double* cot_comp_b_4_keff_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;

  const std::size_t nn = ne * ne;
  const std::size_t keff_plane = Keff * nn;
  const double inv_elem = inv_b_total / static_cast<double>(keff_plane);
  const double j_scale = has_jastrow ? exp(j_val_b[b] / static_cast<double>(ne)) : 1.0;

  const double* src = comp_b_4_keff + b * 4 * keff_plane;
  double* cot = (cot_comp_b_4_keff_out != nullptr) ? (cot_comp_b_4_keff_out + b * 4 * keff_plane) : nullptr;
  const double* tr = target_re_b_nn + b * nn;
  const double* ti = target_im_b_nn + b * nn;

  double loss_b = 0.0;
  double dot_cot_orb = 0.0;

  for (std::size_t k = 0; k < Keff; ++k) {
    for (std::size_t i = 0; i < ne; ++i) {
      const double sp = spins_b_ne[b * ne + i];
      double cup_r = 0.0, cup_i = 0.0, cdn_r = 0.0, cdn_i = 0.0;
      if (!continuous_spin) {
        cup_r = 0.5 * (1.0 + sp);
        cdn_r = 0.5 * (1.0 - sp);
      } else {
        sincos(sp, &cup_i, &cup_r);
        cdn_r = cup_r;
        cdn_i = -cup_i;
      }

      for (std::size_t j = 0; j < ne; ++j) {
        const std::size_t p = (k * ne + i) * ne + j;
        const double ur = src[0 * keff_plane + p];
        const double ui = src[1 * keff_plane + p];
        const double dr = src[2 * keff_plane + p];
        const double di = src[3 * keff_plane + p];

        const double orb_r = j_scale * (cup_r * ur - cup_i * ui + cdn_r * dr - cdn_i * di);
        const double orb_i = j_scale * (cup_r * ui + cup_i * ur + cdn_r * di + cdn_i * dr);

        const double err_r = orb_r - tr[i * ne + j];
        const double err_i = orb_i - ti[i * ne + j];
        loss_b += (err_r * err_r + err_i * err_i) * inv_elem;

        if (cot != nullptr) {
          const double cr = 2.0 * err_r * inv_elem;
          const double ci = 2.0 * err_i * inv_elem;
          dot_cot_orb += cr * orb_r + ci * orb_i;

          const double gar = j_scale * cr;
          const double gai = j_scale * ci;
          // conj(cup) * gamma_A, conj(cdn) * gamma_A
          cot[0 * keff_plane + p] = cup_r * gar + cup_i * gai;
          cot[1 * keff_plane + p] = cup_r * gai - cup_i * gar;
          cot[2 * keff_plane + p] = cdn_r * gar + cdn_i * gai;
          cot[3 * keff_plane + p] = cdn_r * gai - cdn_i * gar;
        }
      }
    }
  }

  loss_b_out[b] = loss_b;
  if (dj_scale_b_out != nullptr) {
    dj_scale_b_out[b] = dot_cot_orb / static_cast<double>(ne);
  }
}

template <typename T>
__global__ void scale_jastrow_col_in_O_kernel(std::size_t B_c,
                                              int jas_kind,
                                              std::size_t off_anti,
                                              std::size_t off_par,
                                              std::size_t off_iso,
                                              const double* dj_scale_b,
                                              DeviceMatrixView<T> O_c) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c || jas_kind == 0 || O_c.empty())
    return;
  const double sc = dj_scale_b[b];
  if (jas_kind == 2) {
    O_c(b, off_iso) = static_cast<T>(static_cast<double>(O_c(b, off_iso)) * sc);
  } else {
    O_c(b, off_anti) = static_cast<T>(static_cast<double>(O_c(b, off_anti)) * sc);
    O_c(b, off_par) = static_cast<T>(static_cast<double>(O_c(b, off_par)) * sc);
  }
}

}  // namespace

// =============================================================================
// GpuNuclearSingularityWavefunction<T> Implementation
// =============================================================================

template <typename T>
GpuNuclearSingularityWavefunction<T>::GpuNuclearSingularityWavefunction(CudaContext& ctx,
                                                                        std::shared_ptr<GpuWavefunction<T>> inner,
                                                                        const SystemSpec& sys,
                                                                        double singularity_radius,
                                                                        int ell,
                                                                        double speed_of_light)
    : inner_(std::move(inner)), nelec_(sys.num_electrons()), natoms_(sys.num_atoms()) {
  if (!inner_) {
    throw std::invalid_argument("GpuNuclearSingularityWavefunction: inner wavefunction is null");
  }
  const int ell_safe = std::max(ell, 0);
  const double c = speed_of_light;
  std::vector<AtomSingularityDev> h_atoms(natoms_);
  for (std::size_t a = 0; a < natoms_; ++a) {
    const double z_raw = sys.atoms[a].charge;
    h_atoms[a].x = sys.atoms[a].coords[0];
    h_atoms[a].y = sys.atoms[a].coords[1];
    h_atoms[a].z = sys.atoms[a].coords[2];
    if (z_raw > 0.0) {
      if (z_raw >= c) {
        throw std::invalid_argument("GpuNuclearSingularityWavefunction: Z must satisfy Z < c");
      }
      const double z_max = std::max(z_raw, 1.0);
      h_atoms[a].rho = (singularity_radius > 0.0) ? singularity_radius : std::max(0.5, 1.0 / z_max);
      h_atoms[a].s = std::sqrt(static_cast<double>(ell_safe * (ell_safe + 1)) + 1.0 - (z_raw / c) * (z_raw / c)) -
                     static_cast<double>(ell_safe + 1);
    } else {
      h_atoms[a].rho = (singularity_radius > 0.0) ? singularity_radius : 0.5;
      h_atoms[a].s = 0.0;
    }
  }
  if (!h_atoms.empty()) {
    d_sing_atoms_.upload(h_atoms.data(), h_atoms.size(), ctx.stream());
    ctx.synchronize();
  }
}

template <typename T>
void GpuNuclearSingularityWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                                              std::size_t B,
                                                              const T* d_R,
                                                              T* d_sign,
                                                              T* d_log_abs) const {
  inner_->eval_log_psi_batch(ctx, B, d_R, d_sign, d_log_abs);
  if (B == 0 || natoms_ == 0 || d_log_abs == nullptr)
    return;
  eval_nuc_singularity_wrapper_accum_kernel<T, AtomSingularityDev>
      <<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
          B, nelec_, natoms_, d_R, d_sing_atoms_.data(), nullptr, d_log_abs, nullptr, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuNuclearSingularityWavefunction<T>::eval_jet_batch(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          T* d_sign,
                                                          T* d_log_abs,
                                                          T* d_grad_r,
                                                          T* d_lap_r,
                                                          const T* d_metric_chol_LT) const {
  inner_->eval_jet_batch(ctx, B, d_R, d_sign, d_log_abs, d_grad_r, d_lap_r, d_metric_chol_LT);
  if (B == 0 || natoms_ == 0)
    return;
  eval_nuc_singularity_wrapper_accum_kernel<T, AtomSingularityDev>
      <<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
          B, nelec_, natoms_, d_R, d_sing_atoms_.data(), d_metric_chol_LT, d_log_abs, d_grad_r, d_lap_r);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuNuclearSingularityWavefunction<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                                      std::size_t B,
                                                                      const T* d_R,
                                                                      const T* d_walker_weights,
                                                                      T* d_grad_params_out,
                                                                      DeviceMatrixView<T> d_spring_O_out,
                                                                      DeviceKfacStats<T>* kfac_stats,
                                                                      T* d_sign_out,
                                                                      T* d_log_abs_out) const {
  inner_->eval_param_grad_batch_view(ctx, B, d_R, d_walker_weights, d_grad_params_out, d_spring_O_out, kfac_stats,
                                     d_sign_out, d_log_abs_out);
  if (B > 0 && natoms_ > 0 && d_log_abs_out != nullptr) {
    eval_nuc_singularity_wrapper_accum_kernel<T, AtomSingularityDev>
        <<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
            B, nelec_, natoms_, d_R, d_sing_atoms_.data(), nullptr, d_log_abs_out, nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// =============================================================================
// GpuSpinorWavefunction<T> Implementation
// =============================================================================

template <typename T>
GpuSpinorWavefunction<T>::GpuSpinorWavefunction(CudaContext& ctx, const net::SpinorWavefunction& cpu_wf)
    : ref_wf_(cpu_wf) {
  init_device_tables(ctx);
}

template <typename T>
GpuSpinorWavefunction<T>::GpuSpinorWavefunction(CudaContext& ctx,
                                                const SystemSpec& sys,
                                                const net::SpinorConfig& cfg,
                                                std::uint64_t init_seed)
    : ref_wf_(sys, cfg, init_seed) {
  init_device_tables(ctx);
}

template <typename T>
void GpuSpinorWavefunction<T>::init_device_tables(CudaContext& ctx) {
  const std::size_t P = ref_wf_.num_params();
  d_params_.resize(P, false, ctx.stream());
  upload_params(ctx, ref_wf_.params_data());

  const auto atoms_t = ref_wf_.system().atom_coords_tensor();
  if (!atoms_t.empty()) {
    d_atoms_.resize(atoms_t.size(), false, ctx.stream());
    detail::upload_fp64_array<T>(ctx, atoms_t.data(), d_atoms_.data(), atoms_t.size());
    d_atoms_f64_.upload(atoms_t.data(), atoms_t.size(), ctx.stream());
  }

  if (!ref_wf_.thomson_atoms().empty()) {
    d_thomson_atoms_.upload(ref_wf_.thomson_atoms().data(), ref_wf_.thomson_atoms().size(), ctx.stream());
  }
  if (!ref_wf_.sing_atoms().empty()) {
    d_sing_atoms_.upload(ref_wf_.sing_atoms().data(), ref_wf_.sing_atoms().size(), ctx.stream());
  }

  std::vector<GroupElemDev> h_ge(ref_wf_.group_elements().size());
  for (std::size_t g = 0; g < h_ge.size(); ++g) {
    const auto& src = ref_wf_.group_elements()[g];
    std::memcpy(h_ge[g].R_T, src.R_T.data(), 9 * sizeof(double));
    h_ge[g].u00_re = src.u00.real();
    h_ge[g].u00_im = src.u00.imag();
    h_ge[g].u01_re = src.u01.real();
    h_ge[g].u01_im = src.u01.imag();
    h_ge[g].u10_re = src.u10.real();
    h_ge[g].u10_im = src.u10.imag();
    h_ge[g].u11_re = src.u11.real();
    h_ge[g].u11_im = src.u11.imag();
  }
  d_group_elems_.upload(h_ge.data(), h_ge.size(), ctx.stream());

  if (!ref_wf_.feature_spec().z_scale.empty()) {
    d_z_scales_.upload(ref_wf_.feature_spec().z_scale.data(), ref_wf_.feature_spec().z_scale.size(), ctx.stream());
  }

  // Scale default chunk sizes inversely with group size `|G|` so VRAM stays bounded for `O` (24):
  const std::size_t G = std::max<std::size_t>(h_ge.size(), 1);
  this->log_psi_chunk_size_ = std::max<std::size_t>(4096 / G, 32);
  this->jet_chunk_size_ = std::max<std::size_t>(256 / G, 8);
  this->vjp_chunk_size_ = std::max<std::size_t>(128 / G, 8);
  ctx.synchronize();
}

template <typename T>
void GpuSpinorWavefunction<T>::upload_params(CudaContext& ctx, const double* h_params) {
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), ref_wf_.num_params());
}

template <typename T>
void GpuSpinorWavefunction<T>::download_params(CudaContext& ctx, double* h_params) const {
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, ref_wf_.num_params());
}

template <typename T>
void GpuSpinorWavefunction<T>::ensure_default_spins(CudaContext& ctx, std::size_t B) const {
  const std::size_t ne = system().num_electrons();
  if (B == 0 || d_spins_.size() >= B * ne)
    return;
  DeviceArenaScope scope(ctx.arena());
  double* d_canon = ctx.arena().alloc<double>(ne);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_canon, ref_wf_.current_spins().data(), ne * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  d_spins_.resize(B * ne, false, ctx.stream());
  broadcast_spins_kernel<T>
      <<<static_cast<unsigned int>((B * ne + 255) / 256), 256, 0, ctx.stream()>>>(d_canon, B, ne, d_spins_.data());
  FERMINET_CUDA_LAUNCH_CHECK();
  ctx.synchronize();
}

template <typename T>
void GpuSpinorWavefunction<T>::upload_spins(CudaContext& ctx, std::size_t B, const double* h_spins_b_x_ne) {
  const std::size_t ne = system().num_electrons();
  if (B == 0)
    return;
  d_spins_.upload(h_spins_b_x_ne, B * ne, ctx.stream());
  ctx.synchronize();
}

template <typename T>
void GpuSpinorWavefunction<T>::download_spins(CudaContext& ctx, std::size_t B, double* h_spins_b_x_ne_out) const {
  const std::size_t ne = system().num_electrons();
  if (B == 0)
    return;
  ensure_default_spins(ctx, B);
  d_spins_.download(h_spins_b_x_ne_out, B * ne, ctx.stream());
  ctx.synchronize();
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_spinor_jastrow_batch(CudaContext& ctx,
                                                         std::size_t B,
                                                         const T* d_R_b_x_3ne,
                                                         const double* d_spins_f64,
                                                         const T* d_metric_chol_LT,
                                                         double* d_j_val_out,
                                                         double* d_grad_j_out,
                                                         double* d_lap_j_out) const {
  if (B == 0)
    return;
  const auto& jm = ref_wf_.jas_meta();
  int jas_kind = 0;
  if (jm.kind == net::JastrowKind::kSimpleEE)
    jas_kind = 1;
  else if (jm.kind == net::JastrowKind::kSpatialEE)
    jas_kind = 2;
  eval_spinor_jastrow_fp64_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, system().num_electrons(), jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso,
      d_params_.data(), d_R_b_x_3ne, d_spins_f64, d_metric_chol_LT, d_j_val_out, d_grad_j_out, d_lap_j_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_spin_flip_jastrow_deltas_batch(CudaContext& ctx,
                                                                   std::size_t B,
                                                                   const T* d_R_b_x_3ne,
                                                                   const double* d_spins_f64,
                                                                   double* d_delta_j_b_ne_out,
                                                                   double* d_grad_delta_j_b_ne_3n_out) const {
  const std::size_t ne = system().num_electrons();
  if (B == 0)
    return;
  const auto& jm = ref_wf_.jas_meta();
  const bool active = !is_continuous_spin() && (jm.kind == net::JastrowKind::kSimpleEE) && (ne > 1);
  eval_spin_flip_jastrow_deltas_fp64_kernel<T>
      <<<static_cast<unsigned int>((B * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B, ne, active, jm.off_ee_anti, jm.off_ee_par, d_params_.data(), d_R_b_x_3ne, d_spins_f64, d_delta_j_b_ne_out,
          d_grad_delta_j_b_ne_3n_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_spinor_singularity_batch(CudaContext& ctx,
                                                             std::size_t B,
                                                             const T* d_R_b_x_3ne,
                                                             const T* d_metric_chol_LT,
                                                             double* d_s_val_out,
                                                             double* d_grad_s_out,
                                                             double* d_lap_s_out) const {
  if (B == 0)
    return;
  const std::size_t na = system().num_atoms();
  const bool enabled = config().nuclear_singularity && (na > 0);
  eval_spinor_singularity_fp64_kernel<T><<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(
      B, system().num_electrons(), na, enabled, d_R_b_x_3ne, d_atoms_f64_.data(), d_sing_atoms_.data(),
      d_metric_chol_LT, d_s_val_out, d_grad_s_out, d_lap_s_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_expanded_geoms_primal(CudaContext& ctx,
                                                          std::size_t B_eff,
                                                          const T* d_R_eff,
                                                          const double* d_spins_eff_f64,
                                                          double* d_comp_eff_4_kb_n_n_out) const {
  if (B_eff == 0)
    return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = system().num_electrons();
  const std::size_t na = system().num_atoms();
  const std::size_t Kb = base_determinants();
  const std::size_t n_orb = ref_wf_.env_meta().n_orb;
  const std::size_t d_orb_in = ref_wf_.d_orb_in();
  const auto fp = detail::GpuFeatureParams::from_spec(ref_wf_.feature_spec(), d_z_scales_.data());
  const bool use_thomson = config().thomson_cusp && (na > 0);
  const std::size_t so_atoms = config().so_adapted_orbitals ? na : 0;
  const bool need_ee = !ref_wf_.is_psiformer();

  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_eff * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_eff * ne * na) : nullptr;
  T* d_ee = need_ee ? ctx.arena().alloc<T>(B_eff * ne * ne * 3) : nullptr;
  T* d_r_ee = need_ee ? ctx.arena().alloc<T>(B_eff * ne * ne) : nullptr;
  detail::cuda_build_raw_coords_batch<T>(ctx, B_eff, ne, na, d_R_eff, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  double* d_r_exact = (na > 0) ? ctx.arena().alloc<double>(B_eff * ne * na) : nullptr;
  double* d_cs_tot = use_thomson ? ctx.arena().alloc<double>(B_eff * ne) : nullptr;
  double* d_cp_atoms = use_thomson ? ctx.arena().alloc<double>(B_eff * ne * na) : nullptr;
  if (na > 0) {
    prepare_thomson_primal_kernel<T><<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
        B_eff, ne, na, use_thomson, d_thomson_atoms_.data(), d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceMatrixView<T> h_to_orb = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_orb_in);
  const T* P = d_params_.data();

  if (ref_wf_.is_psiformer()) {
    const std::size_t d_attn = d_orb_in;
    const auto& emb = ref_wf_.embed_meta();
    T* d_ae_feat = (fp.d1_in > 0) ? ctx.arena().alloc<T>(B_eff * ne * fp.d1_in) : nullptr;
    detail::cuda_eval_input_features_primal_batch<T>(ctx, B_eff, fp, d_ae, d_r_ae, nullptr, nullptr, d_ae_feat,
                                                     nullptr);

    T* d_feat = d_ae_feat;
    if (ref_wf_.eff_spin_in_backbone()) {
      d_feat = ctx.arena().alloc<T>(B_eff * ne * emb.in_dim);
      append_per_walker_spins_1e_primal_kernel<T>
          <<<static_cast<unsigned int>((B_eff * ne * emb.in_dim + 255) / 256), 256, 0, ctx.stream()>>>(
              B_eff, ne, static_cast<std::size_t>(fp.d1_in), true, d_ae_feat, d_spins_eff_f64, d_feat);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_feat, B_eff * ne, emb.in_dim),
                  ConstDeviceMatrixView<T>(P + emb.off_w, emb.in_dim, d_attn), h_to_orb);

    const auto& cfg = config();
    const bool pre_norm =
        (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPre);
    const bool post_norm =
        (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPost);
    const std::size_t rows = B_eff * ne;
    const unsigned int norm_blk = static_cast<unsigned int>((rows * 32 + 127) / 128);

    auto run_norm = [&](const T* src, T* dst, const net::SpinorWavefunction::NormMeta& nm) {
      if (cfg.norm_type == net::SpinorNormKind::kLayerNorm) {
        layernorm_primal_sp_warp_kernel<T>
            <<<norm_blk, 128, 0, ctx.stream()>>>(src, P + nm.off_scale, P + nm.off_offset, dst, rows, d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        rmsnorm_primal_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(src, P + nm.off_scale, dst, rows, d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    };

    DeviceMatrixView<T> attn_out = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
    DeviceMatrixView<T> h_sub = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);

    for (std::size_t l = 0; l < cfg.num_layers; ++l) {
      ConstDeviceMatrixView<T> attn_in = h_to_orb;
      if (pre_norm) {
        run_norm(h_to_orb.data(), h_sub.data(), ref_wf_.norm_metas()[l].first);
        attn_in = h_sub;
      }
      eval_self_attn_primal_sp<T>(ctx, B_eff, ne, cfg.num_heads, cfg.heads_dim, attn_in, ref_wf_.attn_metas()[l], P,
                                  attn_out);
      add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
          h_to_orb.data(), attn_out.data(), h_to_orb.data(), rows * d_attn);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (post_norm) {
        run_norm(h_to_orb.data(), h_to_orb.data(), ref_wf_.norm_metas()[l].first);
      }

      ConstDeviceMatrixView<T> z = h_to_orb;
      if (pre_norm) {
        run_norm(h_to_orb.data(), h_sub.data(), ref_wf_.norm_metas()[l].second);
        z = h_sub;
      }
      const auto& mlp = ref_wf_.mlp_metas()[l];
      for (std::size_t p = 0; p < mlp.size(); ++p) {
        const auto& mm = mlp[p];
        DeviceMatrixView<T> z_nxt = make_device_arena_matrix<T>(ctx.arena(), rows, mm.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mm.off_w, mm.in_dim, mm.out_dim), z_nxt);
        const bool omit_tanh = cfg.mlp_linear_out && (p + 1 == mlp.size());
        add_bias_or_tanh_sp_kernel<T>
            <<<static_cast<unsigned int>((rows * mm.out_dim + 255) / 256), 256, 0, ctx.stream()>>>(
                z_nxt.data(), P + mm.off_b, omit_tanh, z_nxt.data(), rows, mm.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
        z = z_nxt;
      }
      add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
          h_to_orb.data(), z.data(), h_to_orb.data(), rows * d_attn);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (post_norm) {
        run_norm(h_to_orb.data(), h_to_orb.data(), ref_wf_.norm_metas()[l].second);
      }
    }

    if (cfg.norm_type != net::SpinorNormKind::kNone && cfg.final_norm) {
      run_norm(h_to_orb.data(), h_to_orb.data(), ref_wf_.final_norm_meta());
    }
  } else {
    // Spinor-FermiNet primal:
    T* d_ae_feat = (fp.d1_in > 0) ? ctx.arena().alloc<T>(B_eff * ne * fp.d1_in) : nullptr;
    T* d_ee_feat = ctx.arena().alloc<T>(B_eff * ne * ne * fp.d2_in);
    detail::cuda_eval_input_features_primal_batch<T>(ctx, B_eff, fp, d_ae, d_r_ae, d_ee, d_r_ee, d_ae_feat, d_ee_feat);

    const std::size_t d1_0 = static_cast<std::size_t>(fp.d1_in) + 1;
    const std::size_t d2_0 = static_cast<std::size_t>(fp.d2_in) + 1;
    T* d_h1 = ctx.arena().alloc<T>(B_eff * ne * d1_0);
    T* d_h2 = ctx.arena().alloc<T>(B_eff * ne * ne * d2_0);
    append_per_walker_spins_1e_primal_kernel<T>
        <<<static_cast<unsigned int>((B_eff * ne * d1_0 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, static_cast<std::size_t>(fp.d1_in), ref_wf_.eff_spin_in_backbone(), d_ae_feat, d_spins_eff_f64,
            d_h1);
    FERMINET_CUDA_LAUNCH_CHECK();
    append_per_walker_spins_2e_primal_kernel<T>
        <<<static_cast<unsigned int>((B_eff * ne * ne * d2_0 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, static_cast<std::size_t>(fp.d2_in), ref_wf_.eff_spin_in_backbone(), d_ee_feat, d_spins_eff_f64,
            d_h2);
    FERMINET_CUDA_LAUNCH_CHECK();

    const auto& fms = ref_wf_.fermi_metas();
    for (std::size_t l = 0; l < fms.size(); ++l) {
      const auto& fm = fms[l];
      T* d_sym = ctx.arena().alloc<T>(B_eff * ne * fm.d1_sym_in);
      build_spinor_sym_primal_kernel<T>
          <<<static_cast<unsigned int>((B_eff * ne * fm.d1_sym_in + 255) / 256), 256, 0, ctx.stream()>>>(
              B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), d_h1, d_h2, d_spins_eff_f64, d_sym);
      FERMINET_CUDA_LAUNCH_CHECK();

      T* d_h1_nxt = (l + 1 == fms.size()) ? h_to_orb.data() : ctx.arena().alloc<T>(B_eff * ne * fm.d1_out);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_sym, B_eff * ne, fm.d1_sym_in),
                    ConstDeviceMatrixView<T>(P + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                    DeviceMatrixView<T>(d_h1_nxt, B_eff * ne, fm.d1_out));
      tanh_bias_res_sp_kernel<T>
          <<<static_cast<unsigned int>((B_eff * ne * fm.d1_out + 255) / 256), 256, 0, ctx.stream()>>>(
              d_h1_nxt, P + fm.single.off_b, d_h1, fm.d1_in == fm.d1_out, nullptr, d_h1_nxt, B_eff * ne, fm.d1_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_h1 = d_h1_nxt;

      if (fm.has_double) {
        T* d_h2_nxt = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_out);
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_h2, B_eff * ne * ne, fm.d2_in),
                      ConstDeviceMatrixView<T>(P + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                      DeviceMatrixView<T>(d_h2_nxt, B_eff * ne * ne, fm.d2_out));
        tanh_bias_res_sp_kernel<T>
            <<<static_cast<unsigned int>((B_eff * ne * ne * fm.d2_out + 255) / 256), 256, 0, ctx.stream()>>>(
                d_h2_nxt, P + fm.doubles.off_b, d_h2, fm.d2_in == fm.d2_out, nullptr, d_h2_nxt, B_eff * ne * ne,
                fm.d2_out);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_h2 = d_h2_nxt;
      }
    }
  }

  // Linear `orbital/0` projection:
  const auto& om = ref_wf_.orbital_meta();
  DeviceMatrixView<T> raw_orb = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, 2 * n_orb);
  blas::gemm<T>(ctx, h_to_orb, ConstDeviceMatrixView<T>(P + om.off_w, d_orb_in, 2 * n_orb), raw_orb);
  if (om.has_bias) {
    add_bias_or_tanh_sp_kernel<T>
        <<<static_cast<unsigned int>((B_eff * ne * 2 * n_orb + 255) / 256), 256, 0, ctx.stream()>>>(
            raw_orb.data(), P + om.off_b, /*omit_tanh=*/true, raw_orb.data(), B_eff * ne, 2 * n_orb);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const bool norm_env = use_thomson && (ne > 1);
  const std::size_t M_det = Kb * ne;
  assemble_spinor_channels_primal_kernel<T>
      <<<static_cast<unsigned int>((B_eff * ne * M_det + 255) / 256), 256, 0, ctx.stream()>>>(
          B_eff, ne, na, so_atoms, Kb, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma, P,
          raw_orb.data(), d_ae, d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms, d_comp_eff_4_kb_n_n_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_spinor_components_batch(CudaContext& ctx,
                                                            std::size_t B,
                                                            const T* d_R_b_x_3ne,
                                                            const double* d_spins_f64,
                                                            double* d_comp_b_4_keff_n_n_out) const {
  if (B == 0)
    return;
  const std::size_t ne = system().num_electrons();
  const std::size_t Kb = base_determinants();
  const std::size_t G = group_size();
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = G * kb_plane;
  const auto& sc = config().symmetry_center;

  for (std::size_t b0 = 0; b0 < B; b0 += this->log_psi_chunk_size_) {
    const std::size_t B_c = std::min(this->log_psi_chunk_size_, B - b0);
    DeviceArenaScope scope(ctx.arena());
    const T* d_R_c = d_R_b_x_3ne + b0 * (3 * ne);
    const double* d_sp_c = (d_spins_f64 != nullptr) ? (d_spins_f64 + b0 * ne) : nullptr;
    double* d_out_c = d_comp_b_4_keff_n_n_out + b0 * 4 * keff_plane;

    if (G == 1) {
      eval_expanded_geoms_primal(ctx, B_c, d_R_c, d_sp_c, d_out_c);
    } else {
      const std::size_t B_eff = B_c * G;
      T* d_R_eff = ctx.arena().alloc<T>(B_eff * 3 * ne);
      double* d_sp_eff =
          (ref_wf_.eff_spin_in_backbone() && d_sp_c != nullptr) ? ctx.arena().alloc<double>(B_eff * ne) : nullptr;
      expand_group_coords_and_metric_kernel<T, GroupElemDev>
          <<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G, ne, sc[0], sc[1], sc[2], d_group_elems_.data(), d_R_c, d_sp_c, nullptr, d_R_eff, d_sp_eff,
              nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
      double* d_comp_eff = ctx.arena().alloc<double>(B_eff * 4 * kb_plane);
      eval_expanded_geoms_primal(ctx, B_eff, d_R_eff, d_sp_eff, d_comp_eff);
      apply_group_su2_primal_kernel<GroupElemDev>
          <<<static_cast<unsigned int>((B_eff * kb_plane + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G, kb_plane, d_group_elems_.data(), d_comp_eff, d_out_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_expanded_geoms_jet(CudaContext& ctx,
                                                       std::size_t B_eff,
                                                       const T* d_R_eff,
                                                       const double* d_spins_eff_f64,
                                                       const T* d_L_eff,
                                                       double* d_comp_eff_out,
                                                       double* d_jac_eff_out,
                                                       double* d_lap_eff_out) const {
  if (B_eff == 0)
    return;
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = system().num_electrons();
  const std::size_t na = system().num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t Kb = base_determinants();
  const std::size_t n_orb = ref_wf_.env_meta().n_orb;
  const std::size_t d_orb_in = ref_wf_.d_orb_in();
  const auto fp = detail::GpuFeatureParams::from_spec(ref_wf_.feature_spec(), d_z_scales_.data());
  const bool use_thomson = config().thomson_cusp && (na > 0);
  const std::size_t so_atoms = config().so_adapted_orbitals ? na : 0;

  const std::size_t h1_cols =
      ref_wf_.is_psiformer() ? ref_wf_.embed_meta().in_dim : (static_cast<std::size_t>(fp.d1_in) + 1);
  DeviceJetView<T> h1_jet =
      make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, h1_cols, /*zero_init=*/true, ctx.stream());
  double* d_rae_5p = (na > 0) ? ctx.arena().alloc<double>(B_eff * ne * na * 5) : nullptr;
  double* d_cs_5p = ctx.arena().alloc<double>(B_eff * ne * 5);
  double* d_w_so_5p = (so_atoms > 0) ? ctx.arena().alloc<double>(B_eff * ne * so_atoms * 15) : nullptr;
  double* d_lca_5p = (use_thomson && na > 0) ? ctx.arena().alloc<double>(B_eff * ne * na * 5) : nullptr;

  build_spinor_1e_and_thomson_jet_kernel<T>
      <<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_eff, fp, so_atoms, use_thomson, ref_wf_.eff_spin_in_backbone(), d_R_eff, d_spins_eff_f64,
          d_atoms_f64_.data(), d_thomson_atoms_.data(), d_L_eff, h1_jet, d_rae_5p, d_cs_5p, d_w_so_5p, d_lca_5p);
  FERMINET_CUDA_LAUNCH_CHECK();

  const T* P = d_params_.data();
  DeviceJetView<T> h_to_orb_jet = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, d_orb_in, /*zero_init=*/false);

  if (ref_wf_.is_psiformer()) {
    const std::size_t d_attn = d_orb_in;
    const auto& emb = ref_wf_.embed_meta();
    cuda_linear_jet<T>(ctx, h1_jet, ConstDeviceMatrixView<T>(P + emb.off_w, emb.in_dim, d_attn), nullptr, h_to_orb_jet);

    const auto& cfg = config();
    const bool pre_norm =
        (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPre);
    const bool post_norm =
        (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPost);

    DeviceJetView<T> attn_jet = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, d_attn);
    DeviceJetView<T> norm_tmp = (cfg.norm_type != net::SpinorNormKind::kNone)
                                    ? make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, d_attn)
                                    : DeviceJetView<T>{};

    auto apply_norm_j = [&](ConstDeviceJetView<T> in_j, const net::SpinorWavefunction::NormMeta& nm,
                            DeviceJetView<T> out_j) {
      if (cfg.norm_type == net::SpinorNormKind::kLayerNorm) {
        cuda_layernorm_jet<T>(ctx, in_j, P + nm.off_scale, P + nm.off_offset, kNormEps, out_j);
      } else {
        cuda_rmsnorm_jet<T>(ctx, in_j, P + nm.off_scale, kNormEps, out_j);
      }
    };

    for (std::size_t l = 0; l < cfg.num_layers; ++l) {
      ConstDeviceJetView<T> attn_in = h_to_orb_jet;
      if (pre_norm) {
        apply_norm_j(h_to_orb_jet, ref_wf_.norm_metas()[l].first, norm_tmp);
        attn_in = norm_tmp;
      }
      const auto& am = ref_wf_.attn_metas()[l];
      cuda_attention_jet<T>(ctx, attn_in, attn_in, attn_in, ConstDeviceMatrixView<T>(P + am.q_w.off_w, d_attn, d_attn),
                            ConstDeviceMatrixView<T>(P + am.k_w.off_w, d_attn, d_attn),
                            ConstDeviceMatrixView<T>(P + am.v_w.off_w, d_attn, d_attn),
                            ConstDeviceMatrixView<T>(P + am.attn_output.off_w, d_attn, d_attn), cfg.num_heads,
                            cfg.heads_dim, attn_jet);
      cuda_axpy_jet<T>(ctx, T(1), attn_jet, h_to_orb_jet);
      if (post_norm) {
        apply_norm_j(h_to_orb_jet, ref_wf_.norm_metas()[l].first, norm_tmp);
        cuda_copy_jet<T>(ctx, norm_tmp, h_to_orb_jet);
      }

      ConstDeviceJetView<T> z_jet = h_to_orb_jet;
      if (pre_norm) {
        apply_norm_j(h_to_orb_jet, ref_wf_.norm_metas()[l].second, norm_tmp);
        z_jet = norm_tmp;
      }
      const auto& mlp = ref_wf_.mlp_metas()[l];
      for (std::size_t p = 0; p < mlp.size(); ++p) {
        const auto& mm = mlp[p];
        DeviceJetView<T> z_nxt = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, mm.out_dim);
        cuda_linear_jet<T>(ctx, z_jet, ConstDeviceMatrixView<T>(P + mm.off_w, mm.in_dim, mm.out_dim), P + mm.off_b,
                           z_nxt);
        if (!(cfg.mlp_linear_out && (p + 1 == mlp.size()))) {
          cuda_tanh_jet<T>(ctx, z_nxt, z_nxt);
        }
        z_jet = z_nxt;
      }
      cuda_axpy_jet<T>(ctx, T(1), z_jet, h_to_orb_jet);
      if (post_norm) {
        apply_norm_j(h_to_orb_jet, ref_wf_.norm_metas()[l].second, norm_tmp);
        cuda_copy_jet<T>(ctx, norm_tmp, h_to_orb_jet);
      }
    }

    if (cfg.norm_type != net::SpinorNormKind::kNone && cfg.final_norm) {
      apply_norm_j(h_to_orb_jet, ref_wf_.final_norm_meta(), norm_tmp);
      cuda_copy_jet<T>(ctx, norm_tmp, h_to_orb_jet);
    }
  } else {
    // Spinor-FermiNet Jet:
    DeviceJetView<T> ee_full_jet =
        make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne * ne, static_cast<std::size_t>(fp.d2_in), false);
    detail::cuda_build_two_electron_full_feature_jet_batch<T>(ctx, B_eff, fp, d_R_eff, d_L_eff, ee_full_jet);
    const std::size_t d2_0 = static_cast<std::size_t>(fp.d2_in) + 1;
    DeviceJetView<T> h2_jet = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne * ne, d2_0, false);
    const std::size_t tot2 = B_eff * (D + 2) * ne * ne * d2_0;
    append_per_walker_spins_2e_jet_kernel<T><<<static_cast<unsigned int>((tot2 + 255) / 256), 256, 0, ctx.stream()>>>(
        ee_full_jet, ref_wf_.eff_spin_in_backbone(), d_spins_eff_f64, ne, h2_jet);
    FERMINET_CUDA_LAUNCH_CHECK();

    DeviceJetView<T> h1_cur = h1_jet;
    const auto& fms = ref_wf_.fermi_metas();
    for (std::size_t l = 0; l < fms.size(); ++l) {
      const auto& fm = fms[l];
      DeviceJetView<T> sym_jet = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, fm.d1_sym_in, false);
      const std::size_t sym_tot = B_eff * (D + 2) * ne * fm.d1_sym_in;
      build_spinor_sym_jet_kernel<T><<<static_cast<unsigned int>((sym_tot + 255) / 256), 256, 0, ctx.stream()>>>(
          h1_cur, h2_jet, ref_wf_.eff_spin_in_backbone(), d_spins_eff_f64, sym_jet);
      FERMINET_CUDA_LAUNCH_CHECK();

      DeviceJetView<T> h1_nxt =
          (l + 1 == fms.size()) ? h_to_orb_jet : make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, fm.d1_out, false);
      cuda_linear_jet<T>(ctx, sym_jet, ConstDeviceMatrixView<T>(P + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                         P + fm.single.off_b, h1_nxt);
      cuda_tanh_jet<T>(ctx, h1_nxt, h1_nxt);
      if (fm.d1_in == fm.d1_out) {
        cuda_axpy_jet<T>(ctx, T(1), h1_cur, h1_nxt);
        cuda_scale_jet<T>(ctx, static_cast<T>(kInvSqrt2), h1_nxt);
      }
      h1_cur = h1_nxt;

      if (fm.has_double) {
        DeviceJetView<T> h2_nxt = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne * ne, fm.d2_out, false);
        cuda_linear_jet<T>(ctx, h2_jet, ConstDeviceMatrixView<T>(P + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                           P + fm.doubles.off_b, h2_nxt);
        cuda_tanh_jet<T>(ctx, h2_nxt, h2_nxt);
        if (fm.d2_in == fm.d2_out) {
          cuda_axpy_jet<T>(ctx, T(1), h2_jet, h2_nxt);
          cuda_scale_jet<T>(ctx, static_cast<T>(kInvSqrt2), h2_nxt);
        }
        h2_jet = h2_nxt;
      }
    }
  }

  const auto& om = ref_wf_.orbital_meta();
  DeviceJetView<T> raw_orb_jet = make_device_arena_jet<T>(ctx.arena(), B_eff, D, ne, 2 * n_orb, false);
  cuda_linear_jet<T>(ctx, h_to_orb_jet, ConstDeviceMatrixView<T>(P + om.off_w, d_orb_in, 2 * n_orb),
                     om.has_bias ? (P + om.off_b) : nullptr, raw_orb_jet);

  const bool norm_env = use_thomson && (ne > 1);
  const std::size_t M_det = Kb * ne;
  assemble_spinor_channels_jet_kernel<T>
      <<<static_cast<unsigned int>((B_eff * ne * M_det + 255) / 256), 256, 0, ctx.stream()>>>(
          B_eff, ne, na, so_atoms, Kb, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma, P,
          raw_orb_jet, d_rae_5p, d_cs_5p, d_w_so_5p, d_comp_eff_out, d_jac_eff_out, d_lap_eff_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_spinor_components_jet_batch(CudaContext& ctx,
                                                                std::size_t B_c,
                                                                const T* d_R_b_x_3ne,
                                                                const double* d_spins_f64,
                                                                const T* d_metric_chol_LT,
                                                                double* d_comp_out,
                                                                double* d_jac_out,
                                                                double* d_lap_out) const {
  if (B_c == 0)
    return;
  const std::size_t ne = system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t Kb = base_determinants();
  const std::size_t G = group_size();
  const std::size_t kb_plane = Kb * ne * ne;
  const auto& sc = config().symmetry_center;

  if (G == 1) {
    eval_expanded_geoms_jet(ctx, B_c, d_R_b_x_3ne, d_spins_f64, d_metric_chol_LT, d_comp_out, d_jac_out, d_lap_out);
    return;
  }

  DeviceArenaScope scope(ctx.arena());
  const std::size_t B_eff = B_c * G;
  T* d_R_eff = ctx.arena().alloc<T>(B_eff * D);
  T* d_L_eff = ctx.arena().alloc<T>(B_eff * ne * 9);
  double* d_sp_eff =
      (ref_wf_.eff_spin_in_backbone() && d_spins_f64 != nullptr) ? ctx.arena().alloc<double>(B_eff * ne) : nullptr;

  expand_group_coords_and_metric_kernel<T, GroupElemDev>
      <<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, G, ne, sc[0], sc[1], sc[2], d_group_elems_.data(), d_R_b_x_3ne, d_spins_f64, d_metric_chol_LT, d_R_eff,
          d_sp_eff, d_L_eff);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* d_comp_eff = ctx.arena().alloc<double>(B_eff * 4 * kb_plane);
  double* d_jac_eff = (d_jac_out != nullptr) ? ctx.arena().alloc<double>(B_eff * D * 4 * kb_plane) : nullptr;
  double* d_lap_eff = (d_lap_out != nullptr) ? ctx.arena().alloc<double>(B_eff * 4 * kb_plane) : nullptr;

  eval_expanded_geoms_jet(ctx, B_eff, d_R_eff, d_sp_eff, d_L_eff, d_comp_eff, d_jac_eff, d_lap_eff);

  const unsigned int p_blk = static_cast<unsigned int>((B_eff * kb_plane + 255) / 256);
  apply_group_su2_primal_kernel<GroupElemDev>
      <<<p_blk, 256, 0, ctx.stream()>>>(B_c, G, kb_plane, d_group_elems_.data(), d_comp_eff, d_comp_out);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (d_lap_out != nullptr) {
    apply_group_su2_primal_kernel<GroupElemDev>
        <<<p_blk, 256, 0, ctx.stream()>>>(B_c, G, kb_plane, d_group_elems_.data(), d_lap_eff, d_lap_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (d_jac_out != nullptr) {
    apply_group_su2_jac_kernel<GroupElemDev>
        <<<static_cast<unsigned int>((B_eff * D * kb_plane + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, D, G, kb_plane, d_group_elems_.data(), d_jac_eff, d_jac_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_log_psi_with_spins_fp64_batch(CudaContext& ctx,
                                                                  std::size_t B,
                                                                  const T* d_R_b_x_3ne,
                                                                  const double* d_spins_f64,
                                                                  double* d_phase_out,
                                                                  double* d_log_abs_out) const {
  if (B == 0)
    return;
  const std::size_t ne = system().num_electrons();
  const std::size_t Keff = effective_determinants();
  const std::size_t keff_plane = Keff * ne * ne;
  const auto& sc = config().symmetry_center;

  auto eval_branch = [&](std::size_t B_c, const T* d_R_br, const double* d_sp_c, double* d_ph_c, double* d_la_c) {
    DeviceArenaScope br_scope(ctx.arena());
    double* d_comp = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
    eval_spinor_components_batch(ctx, B_c, d_R_br, d_sp_c, d_comp);

    const std::size_t M_mats = B_c * Keff;
    double* d_Are = ctx.arena().alloc<double>(M_mats * ne * ne);
    double* d_Aim = ctx.arena().alloc<double>(M_mats * ne * ne);
    assemble_complex_slater_mats_fp64_kernel<<<static_cast<unsigned int>((B_c * keff_plane + 255) / 256), 256, 0,
                                               ctx.stream()>>>(B_c, Keff, ne, is_continuous_spin(), d_comp, d_sp_c,
                                                               d_Are, d_Aim);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_aug_re = (ne > 16) ? ctx.arena().alloc<double>(M_mats * ne * ne) : nullptr;
    double* d_aug_im = (ne > 16) ? ctx.arena().alloc<double>(M_mats * ne * ne) : nullptr;
    double* d_pr = ctx.arena().alloc<double>(M_mats);
    double* d_pi = ctx.arena().alloc<double>(M_mats);
    double* d_ld = ctx.arena().alloc<double>(M_mats);
    int* d_sing = ctx.arena().alloc<int>(M_mats);

    complex_slogdet_inv_per_matrix_fp64_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
        M_mats, ne, /*need_inv=*/false, d_Are, d_Aim, d_aug_re, d_aug_im, d_pr, d_pi, d_ld, d_sing, nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_jv = ctx.arena().alloc<double>(B_c);
    double* d_sv = ctx.arena().alloc<double>(B_c);
    eval_spinor_jastrow_batch(ctx, B_c, d_R_br, d_sp_c, nullptr, d_jv, nullptr, nullptr);
    eval_spinor_singularity_batch(ctx, B_c, d_R_br, nullptr, d_sv, nullptr, nullptr);

    logsumexp_complex_dets_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, Keff, d_pr, d_pi, d_ld, d_sing, d_jv, d_sv, d_ph_c, d_la_c, nullptr, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  for (std::size_t b0 = 0; b0 < B; b0 += this->log_psi_chunk_size_) {
    const std::size_t B_c = std::min(this->log_psi_chunk_size_, B - b0);
    DeviceArenaScope scope(ctx.arena());
    const T* d_R_c = d_R_b_x_3ne + b0 * (3 * ne);
    const double* d_sp_c = d_spins_f64 + b0 * ne;
    double* d_ph_c = (d_phase_out != nullptr) ? (d_phase_out + b0) : nullptr;
    double* d_la_c = (d_log_abs_out != nullptr) ? (d_log_abs_out + b0) : nullptr;

    if (config().parity == 0) {
      eval_branch(B_c, d_R_c, d_sp_c, d_ph_c, d_la_c);
    } else {
      double* p1 = ctx.arena().alloc<double>(B_c);
      double* l1 = ctx.arena().alloc<double>(B_c);
      double* p2 = ctx.arena().alloc<double>(B_c);
      double* l2 = ctx.arena().alloc<double>(B_c);
      T* d_R_inv = ctx.arena().alloc<T>(B_c * 3 * ne);
      invert_parity_coords_and_metric_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, 2.0 * sc[0], 2.0 * sc[1], 2.0 * sc[2], d_R_c, nullptr, d_R_inv, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
      eval_branch(B_c, d_R_c, d_sp_c, p1, l1);
      eval_branch(B_c, d_R_inv, d_sp_c, p2, l2);
      combine_parity_primal_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, static_cast<double>(config().parity), p1, l1, p2, l2, d_ph_c, d_la_c, nullptr, nullptr, nullptr,
          nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_jet_with_spins_fp64_batch(CudaContext& ctx,
                                                              std::size_t B,
                                                              const T* d_R_b_x_3ne,
                                                              const double* d_spins_f64,
                                                              double* d_phase_out,
                                                              double* d_log_abs_out,
                                                              double* d_grad_log_abs_out,
                                                              double* d_grad_phase_out,
                                                              double* d_lap_log_abs_out,
                                                              double* d_lap_phase_out,
                                                              const T* d_metric_chol_LT) const {
  if (B == 0)
    return;
  const std::size_t ne = system().num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t Keff = effective_determinants();
  const std::size_t keff_plane = Keff * ne * ne;
  const auto& sc = config().symmetry_center;

  auto eval_branch_jet = [&](std::size_t B_c, const T* d_R_br, const T* d_L_br, const double* d_sp_c, double* ph_out,
                             double* la_out, double* gr_out, double* gi_out, double* lr_out, double* li_out) {
    DeviceArenaScope br_scope(ctx.arena());
    double* d_comp = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
    double* d_jac = ctx.arena().alloc<double>(B_c * D * 4 * keff_plane);
    double* d_lap = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
    eval_spinor_components_jet_batch(ctx, B_c, d_R_br, d_sp_c, d_L_br, d_comp, d_jac, d_lap);

    const std::size_t M_mats = B_c * Keff;
    double* d_Are = ctx.arena().alloc<double>(M_mats * ne * ne);
    double* d_Aim = ctx.arena().alloc<double>(M_mats * ne * ne);
    assemble_complex_slater_mats_fp64_kernel<<<static_cast<unsigned int>((B_c * keff_plane + 255) / 256), 256, 0,
                                               ctx.stream()>>>(B_c, Keff, ne, is_continuous_spin(), d_comp, d_sp_c,
                                                               d_Are, d_Aim);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_aug_re = (ne > 16) ? ctx.arena().alloc<double>(M_mats * ne * 2 * ne) : nullptr;
    double* d_aug_im = (ne > 16) ? ctx.arena().alloc<double>(M_mats * ne * 2 * ne) : nullptr;
    double* d_pr = ctx.arena().alloc<double>(M_mats);
    double* d_pi = ctx.arena().alloc<double>(M_mats);
    double* d_ld = ctx.arena().alloc<double>(M_mats);
    int* d_sing = ctx.arena().alloc<int>(M_mats);
    double* d_Ai_re = ctx.arena().alloc<double>(M_mats * ne * ne);
    double* d_Ai_im = ctx.arena().alloc<double>(M_mats * ne * ne);

    complex_slogdet_inv_per_matrix_fp64_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
        M_mats, ne, /*need_inv=*/true, d_Are, d_Aim, d_aug_re, d_aug_im, d_pr, d_pi, d_ld, d_sing, d_Ai_re, d_Ai_im);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_jv = ctx.arena().alloc<double>(B_c);
    double* d_gj = ctx.arena().alloc<double>(B_c * D);
    double* d_lj = ctx.arena().alloc<double>(B_c);
    eval_spinor_jastrow_batch(ctx, B_c, d_R_br, d_sp_c, d_L_br, d_jv, d_gj, d_lj);

    double* d_sv = ctx.arena().alloc<double>(B_c);
    double* d_gs = ctx.arena().alloc<double>(B_c * D);
    double* d_ls = ctx.arena().alloc<double>(B_c);
    eval_spinor_singularity_batch(ctx, B_c, d_R_br, d_L_br, d_sv, d_gs, d_ls);

    double* d_la_loc = (la_out != nullptr) ? la_out : ctx.arena().alloc<double>(B_c);
    double* d_ar = ctx.arena().alloc<double>(M_mats);
    double* d_ai = ctx.arena().alloc<double>(M_mats);
    logsumexp_complex_dets_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, Keff, d_pr, d_pi, d_ld, d_sing, d_jv, d_sv, ph_out, d_la_loc, d_ar, d_ai);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_H_re = (ne > 24) ? ctx.arena().alloc<double>(M_mats * ne * ne) : nullptr;
    double* d_H_im = (ne > 24) ? ctx.arena().alloc<double>(M_mats * ne * ne) : nullptr;
    double* d_dg_r = ctx.arena().alloc<double>(M_mats * D);
    double* d_dg_i = ctx.arena().alloc<double>(M_mats * D);
    double* d_dl_r = ctx.arena().alloc<double>(M_mats);
    double* d_dl_i = ctx.arena().alloc<double>(M_mats);

    slater_det_grad_lap_fp64_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
        B_c, Keff, ne, is_continuous_spin(), d_sing, d_Ai_re, d_Ai_im, d_jac, d_lap, d_sp_c, d_H_re, d_H_im, d_dg_r,
        d_dg_i, d_dl_r, d_dl_i);
    FERMINET_CUDA_LAUNCH_CHECK();

    combine_multidet_jet_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, Keff, D, d_sing, d_la_loc, d_ar, d_ai, d_dg_r, d_dg_i, d_dl_r, d_dl_i, d_gj, d_gs, d_lj, d_ls, gr_out,
        gi_out, lr_out, li_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  };

  for (std::size_t b0 = 0; b0 < B; b0 += this->jet_chunk_size_) {
    const std::size_t B_c = std::min(this->jet_chunk_size_, B - b0);
    DeviceArenaScope scope(ctx.arena());
    const T* d_R_c = d_R_b_x_3ne + b0 * D;
    const T* d_L_c = (d_metric_chol_LT != nullptr) ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
    const double* d_sp_c = d_spins_f64 + b0 * ne;

    double* ph_c = (d_phase_out != nullptr) ? (d_phase_out + b0) : nullptr;
    double* la_c = (d_log_abs_out != nullptr) ? (d_log_abs_out + b0) : nullptr;
    double* gr_c = (d_grad_log_abs_out != nullptr) ? (d_grad_log_abs_out + b0 * D) : nullptr;
    double* gi_c = (d_grad_phase_out != nullptr) ? (d_grad_phase_out + b0 * D) : nullptr;
    double* lr_c = (d_lap_log_abs_out != nullptr) ? (d_lap_log_abs_out + b0) : nullptr;
    double* li_c = (d_lap_phase_out != nullptr) ? (d_lap_phase_out + b0) : nullptr;

    if (config().parity == 0) {
      eval_branch_jet(B_c, d_R_c, d_L_c, d_sp_c, ph_c, la_c, gr_c, gi_c, lr_c, li_c);
    } else {
      double* p1 = ctx.arena().alloc<double>(B_c);
      double* l1 = ctx.arena().alloc<double>(B_c);
      double* g1r = ctx.arena().alloc<double>(B_c * D);
      double* g1i = ctx.arena().alloc<double>(B_c * D);
      double* lp1r = ctx.arena().alloc<double>(B_c);
      double* lp1i = ctx.arena().alloc<double>(B_c);

      double* p2 = ctx.arena().alloc<double>(B_c);
      double* l2 = ctx.arena().alloc<double>(B_c);
      double* g2r = ctx.arena().alloc<double>(B_c * D);
      double* g2i = ctx.arena().alloc<double>(B_c * D);
      double* lp2r = ctx.arena().alloc<double>(B_c);
      double* lp2i = ctx.arena().alloc<double>(B_c);

      T* d_R_inv = ctx.arena().alloc<T>(B_c * D);
      T* d_L_inv = ctx.arena().alloc<T>(B_c * ne * 9);
      invert_parity_coords_and_metric_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, 2.0 * sc[0], 2.0 * sc[1], 2.0 * sc[2], d_R_c, d_L_c, d_R_inv, d_L_inv);
      FERMINET_CUDA_LAUNCH_CHECK();

      eval_branch_jet(B_c, d_R_c, d_L_c, d_sp_c, p1, l1, g1r, g1i, lp1r, lp1i);
      eval_branch_jet(B_c, d_R_inv, d_L_inv, d_sp_c, p2, l2, g2r, g2i, lp2r, lp2i);

      combine_parity_jet_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, D, static_cast<double>(config().parity), p1, l1, g1r, g1i, lp1r, lp1i, p2, l2, g2r, g2i, lp2r, lp2i,
          ph_c, la_c, gr_c, gi_c, lr_c, li_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_branch_vjp_chunk(CudaContext& ctx,
                                                     std::size_t B_c,
                                                     std::size_t B_total,
                                                     const T* d_R_br,
                                                     const double* d_spins_c_f64,
                                                     double* d_phase_c_out,
                                                     double* d_log_abs_c_out,
                                                     bool need_vjp,
                                                     DeviceMatrixView<T> O_re_c_out,
                                                     DeviceMatrixView<T> O_im_c_out,
                                                     DeviceKfacStats<T>* kfac_stats) const {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t ne = system().num_electrons();
  const std::size_t na = system().num_atoms();
  const std::size_t Kb = base_determinants();
  const std::size_t G = group_size();
  const std::size_t Keff = G * Kb;
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = Keff * ne * ne;
  const std::size_t B_eff = B_c * G;
  const std::size_t G_ne = G * ne;
  const std::size_t G_npairs = G * ne * ne;
  const std::size_t n_orb = ref_wf_.env_meta().n_orb;
  const std::size_t d_orb_in = ref_wf_.d_orb_in();
  const auto fp = detail::GpuFeatureParams::from_spec(ref_wf_.feature_spec(), d_z_scales_.data());
  const bool use_thomson = config().thomson_cusp && (na > 0);
  const std::size_t so_atoms = config().so_adapted_orbitals ? na : 0;
  const auto& sc = config().symmetry_center;
  const T* P = d_params_.data();

  // 1. Expand group geometries (`bg = b * G + g`):
  const T* d_R_eff = d_R_br;
  const double* d_sp_eff = d_spins_c_f64;
  if (G > 1) {
    T* d_Re = ctx.arena().alloc<T>(B_eff * 3 * ne);
    double* d_se = ref_wf_.eff_spin_in_backbone() ? ctx.arena().alloc<double>(B_eff * ne) : nullptr;
    expand_group_coords_and_metric_kernel<T, GroupElemDev>
        <<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, G, ne, sc[0], sc[1], sc[2], d_group_elems_.data(), d_R_br, d_spins_c_f64, nullptr, d_Re, d_se,
            nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
    d_R_eff = d_Re;
    d_sp_eff = d_se;
  }

  // 2. Forward pass caching activations:
  const bool need_ee = !ref_wf_.is_psiformer();
  T* d_ae = (na > 0) ? ctx.arena().alloc<T>(B_eff * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(B_eff * ne * na) : nullptr;
  T* d_ee = need_ee ? ctx.arena().alloc<T>(B_eff * ne * ne * 3) : nullptr;
  T* d_r_ee = need_ee ? ctx.arena().alloc<T>(B_eff * ne * ne) : nullptr;
  detail::cuda_build_raw_coords_batch<T>(ctx, B_eff, ne, na, d_R_eff, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

  double* d_r_exact = (na > 0) ? ctx.arena().alloc<double>(B_eff * ne * na) : nullptr;
  double* d_cs_tot = use_thomson ? ctx.arena().alloc<double>(B_eff * ne) : nullptr;
  double* d_cp_atoms = use_thomson ? ctx.arena().alloc<double>(B_eff * ne * na) : nullptr;
  if (na > 0) {
    prepare_thomson_primal_kernel<T><<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
        B_eff, ne, na, use_thomson, d_thomson_atoms_.data(), d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  struct PfCache {
    DeviceMatrixView<T> x_before_attn;
    DeviceMatrixView<T> attn_in;
    DeviceMatrixView<T> post_attn_res;
    DeviceMatrixView<T> x_before_mlp;
    DeviceMatrixView<T> mlp_in;
    std::vector<DeviceMatrixView<T>> mlp_outs;
    DeviceMatrixView<T> post_mlp_res;
  };
  struct FmCache {
    T* h1_in = nullptr;
    T* h2_in = nullptr;
    T* sym_in = nullptr;
    T* h1_tanh = nullptr;
    T* h2_tanh = nullptr;
  };

  DeviceMatrixView<T> pf_feat{};
  DeviceMatrixView<T> pf_pre_final{};
  std::vector<PfCache> pf_caches;
  std::vector<FmCache> fm_caches;
  DeviceMatrixView<T> h_to_orb = make_device_arena_matrix<T>(ctx.arena(), B_eff * ne, d_orb_in);

  const auto& cfg = config();
  const bool pre_norm =
      (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPre);
  const bool post_norm =
      (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPost);
  const std::size_t rows = B_eff * ne;
  const unsigned int norm_blk = static_cast<unsigned int>((rows * 32 + 127) / 128);

  if (ref_wf_.is_psiformer()) {
    const std::size_t d_attn = d_orb_in;
    const auto& emb = ref_wf_.embed_meta();
    T* d_ae_feat = (fp.d1_in > 0) ? ctx.arena().alloc<T>(rows * fp.d1_in) : nullptr;
    detail::cuda_eval_input_features_primal_batch<T>(ctx, B_eff, fp, d_ae, d_r_ae, nullptr, nullptr, d_ae_feat,
                                                     nullptr);

    T* d_feat_ptr = d_ae_feat;
    if (ref_wf_.eff_spin_in_backbone()) {
      d_feat_ptr = ctx.arena().alloc<T>(rows * emb.in_dim);
      append_per_walker_spins_1e_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * emb.in_dim + 255) / 256), 256, 0, ctx.stream()>>>(
              B_eff, ne, static_cast<std::size_t>(fp.d1_in), true, d_ae_feat, d_sp_eff, d_feat_ptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    pf_feat = DeviceMatrixView<T>(d_feat_ptr, rows, emb.in_dim);

    auto run_norm = [&](const T* src, T* dst, const net::SpinorWavefunction::NormMeta& nm) {
      if (cfg.norm_type == net::SpinorNormKind::kLayerNorm) {
        layernorm_primal_sp_warp_kernel<T>
            <<<norm_blk, 128, 0, ctx.stream()>>>(src, P + nm.off_scale, P + nm.off_offset, dst, rows, d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        rmsnorm_primal_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(src, P + nm.off_scale, dst, rows, d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    };

    DeviceMatrixView<T> x = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
    blas::gemm<T>(ctx, pf_feat, ConstDeviceMatrixView<T>(P + emb.off_w, emb.in_dim, d_attn), x);

    pf_caches.resize(cfg.num_layers);
    for (std::size_t l = 0; l < cfg.num_layers; ++l) {
      PfCache& bc = pf_caches[l];
      bc.x_before_attn = x;
      if (pre_norm) {
        bc.attn_in = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        run_norm(x.data(), bc.attn_in.data(), ref_wf_.norm_metas()[l].first);
      } else {
        bc.attn_in = x;
      }

      DeviceMatrixView<T> attn_out = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
      eval_self_attn_primal_sp<T>(ctx, B_eff, ne, cfg.num_heads, cfg.heads_dim, bc.attn_in, ref_wf_.attn_metas()[l], P,
                                  attn_out);

      bc.post_attn_res = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
      add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
          x.data(), attn_out.data(), bc.post_attn_res.data(), rows * d_attn);
      FERMINET_CUDA_LAUNCH_CHECK();

      if (post_norm) {
        bc.x_before_mlp = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        run_norm(bc.post_attn_res.data(), bc.x_before_mlp.data(), ref_wf_.norm_metas()[l].first);
      } else {
        bc.x_before_mlp = bc.post_attn_res;
      }

      if (pre_norm) {
        bc.mlp_in = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        run_norm(bc.x_before_mlp.data(), bc.mlp_in.data(), ref_wf_.norm_metas()[l].second);
      } else {
        bc.mlp_in = bc.x_before_mlp;
      }

      const auto& mlp = ref_wf_.mlp_metas()[l];
      bc.mlp_outs.resize(mlp.size());
      DeviceMatrixView<T> z = bc.mlp_in;
      for (std::size_t p = 0; p < mlp.size(); ++p) {
        const auto& mm = mlp[p];
        bc.mlp_outs[p] = make_device_arena_matrix<T>(ctx.arena(), rows, mm.out_dim);
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mm.off_w, mm.in_dim, mm.out_dim), bc.mlp_outs[p]);
        const bool omit_tanh = cfg.mlp_linear_out && (p + 1 == mlp.size());
        add_bias_or_tanh_sp_kernel<T>
            <<<static_cast<unsigned int>((rows * mm.out_dim + 255) / 256), 256, 0, ctx.stream()>>>(
                bc.mlp_outs[p].data(), P + mm.off_b, omit_tanh, bc.mlp_outs[p].data(), rows, mm.out_dim);
        FERMINET_CUDA_LAUNCH_CHECK();
        z = bc.mlp_outs[p];
      }

      bc.post_mlp_res = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
      add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
          bc.x_before_mlp.data(), z.data(), bc.post_mlp_res.data(), rows * d_attn);
      FERMINET_CUDA_LAUNCH_CHECK();

      if (post_norm) {
        x = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        run_norm(bc.post_mlp_res.data(), x.data(), ref_wf_.norm_metas()[l].second);
      } else {
        x = bc.post_mlp_res;
      }
    }

    pf_pre_final = x;
    if (cfg.norm_type != net::SpinorNormKind::kNone && cfg.final_norm) {
      run_norm(x.data(), h_to_orb.data(), ref_wf_.final_norm_meta());
    } else {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_to_orb.data(), x.data(), rows * d_attn * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  } else {
    T* d_ae_feat = (fp.d1_in > 0) ? ctx.arena().alloc<T>(rows * fp.d1_in) : nullptr;
    T* d_ee_feat = ctx.arena().alloc<T>(B_eff * ne * ne * fp.d2_in);
    detail::cuda_eval_input_features_primal_batch<T>(ctx, B_eff, fp, d_ae, d_r_ae, d_ee, d_r_ee, d_ae_feat, d_ee_feat);

    const std::size_t d1_0 = static_cast<std::size_t>(fp.d1_in) + 1;
    const std::size_t d2_0 = static_cast<std::size_t>(fp.d2_in) + 1;
    T* d_h1 = ctx.arena().alloc<T>(rows * d1_0);
    T* d_h2 = ctx.arena().alloc<T>(B_eff * ne * ne * d2_0);
    append_per_walker_spins_1e_primal_kernel<T>
        <<<static_cast<unsigned int>((rows * d1_0 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, static_cast<std::size_t>(fp.d1_in), ref_wf_.eff_spin_in_backbone(), d_ae_feat, d_sp_eff, d_h1);
    FERMINET_CUDA_LAUNCH_CHECK();
    append_per_walker_spins_2e_primal_kernel<T>
        <<<static_cast<unsigned int>((B_eff * ne * ne * d2_0 + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, static_cast<std::size_t>(fp.d2_in), ref_wf_.eff_spin_in_backbone(), d_ee_feat, d_sp_eff, d_h2);
    FERMINET_CUDA_LAUNCH_CHECK();

    const auto& fms = ref_wf_.fermi_metas();
    fm_caches.resize(fms.size());
    for (std::size_t l = 0; l < fms.size(); ++l) {
      const auto& fm = fms[l];
      FmCache& fc = fm_caches[l];
      fc.h1_in = d_h1;
      fc.h2_in = d_h2;
      fc.sym_in = ctx.arena().alloc<T>(rows * fm.d1_sym_in);
      build_spinor_sym_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * fm.d1_sym_in + 255) / 256), 256, 0, ctx.stream()>>>(
              B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), d_h1, d_h2, d_sp_eff, fc.sym_in);
      FERMINET_CUDA_LAUNCH_CHECK();

      fc.h1_tanh = ctx.arena().alloc<T>(rows * fm.d1_out);
      T* d_h1_nxt = (l + 1 == fms.size()) ? h_to_orb.data() : ctx.arena().alloc<T>(rows * fm.d1_out);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(fc.sym_in, rows, fm.d1_sym_in),
                    ConstDeviceMatrixView<T>(P + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                    DeviceMatrixView<T>(fc.h1_tanh, rows, fm.d1_out));
      tanh_bias_res_sp_kernel<T><<<static_cast<unsigned int>((rows * fm.d1_out + 255) / 256), 256, 0, ctx.stream()>>>(
          fc.h1_tanh, P + fm.single.off_b, d_h1, fm.d1_in == fm.d1_out, fc.h1_tanh, d_h1_nxt, rows, fm.d1_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_h1 = d_h1_nxt;

      if (fm.has_double) {
        fc.h2_tanh = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_out);
        T* d_h2_nxt = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_out);
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_h2, B_eff * ne * ne, fm.d2_in),
                      ConstDeviceMatrixView<T>(P + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                      DeviceMatrixView<T>(fc.h2_tanh, B_eff * ne * ne, fm.d2_out));
        tanh_bias_res_sp_kernel<T>
            <<<static_cast<unsigned int>((B_eff * ne * ne * fm.d2_out + 255) / 256), 256, 0, ctx.stream()>>>(
                fc.h2_tanh, P + fm.doubles.off_b, d_h2, fm.d2_in == fm.d2_out, fc.h2_tanh, d_h2_nxt, B_eff * ne * ne,
                fm.d2_out);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_h2 = d_h2_nxt;
      }
    }
  }

  const auto& om = ref_wf_.orbital_meta();
  DeviceMatrixView<T> raw_orb = make_device_arena_matrix<T>(ctx.arena(), rows, 2 * n_orb);
  blas::gemm<T>(ctx, h_to_orb, ConstDeviceMatrixView<T>(P + om.off_w, d_orb_in, 2 * n_orb), raw_orb);
  if (om.has_bias) {
    add_bias_or_tanh_sp_kernel<T><<<static_cast<unsigned int>((rows * 2 * n_orb + 255) / 256), 256, 0, ctx.stream()>>>(
        raw_orb.data(), P + om.off_b, true, raw_orb.data(), rows, 2 * n_orb);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const bool norm_env = use_thomson && (ne > 1);
  const std::size_t M_det = Kb * ne;
  double* d_comp_eff = ctx.arena().alloc<double>(B_eff * 4 * kb_plane);
  assemble_spinor_channels_primal_kernel<T>
      <<<static_cast<unsigned int>((rows * M_det + 255) / 256), 256, 0, ctx.stream()>>>(
          B_eff, ne, na, so_atoms, Kb, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma, P,
          raw_orb.data(), d_ae, d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms, d_comp_eff);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* d_comp = d_comp_eff;
  if (G > 1) {
    d_comp = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
    apply_group_su2_primal_kernel<GroupElemDev>
        <<<static_cast<unsigned int>((B_eff * kb_plane + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, G, kb_plane, d_group_elems_.data(), d_comp_eff, d_comp);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 3. Complex Slater `slogdet` + `A_inv`:
  const std::size_t M_mats = B_c * Keff;
  double* d_Are = ctx.arena().alloc<double>(M_mats * ne * ne);
  double* d_Aim = ctx.arena().alloc<double>(M_mats * ne * ne);
  assemble_complex_slater_mats_fp64_kernel<<<static_cast<unsigned int>((B_c * keff_plane + 255) / 256), 256, 0,
                                             ctx.stream()>>>(B_c, Keff, ne, is_continuous_spin(), d_comp, d_spins_c_f64,
                                                             d_Are, d_Aim);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* d_aug_re = (ne > 16) ? ctx.arena().alloc<double>(M_mats * ne * (need_vjp ? 2 * ne : ne)) : nullptr;
  double* d_aug_im = (ne > 16) ? ctx.arena().alloc<double>(M_mats * ne * (need_vjp ? 2 * ne : ne)) : nullptr;
  double* d_pr = ctx.arena().alloc<double>(M_mats);
  double* d_pi = ctx.arena().alloc<double>(M_mats);
  double* d_ld = ctx.arena().alloc<double>(M_mats);
  int* d_sing = ctx.arena().alloc<int>(M_mats);
  double* d_Ai_re = need_vjp ? ctx.arena().alloc<double>(M_mats * ne * ne) : nullptr;
  double* d_Ai_im = need_vjp ? ctx.arena().alloc<double>(M_mats * ne * ne) : nullptr;

  complex_slogdet_inv_per_matrix_fp64_kernel<<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
      M_mats, ne, need_vjp, d_Are, d_Aim, d_aug_re, d_aug_im, d_pr, d_pi, d_ld, d_sing, d_Ai_re, d_Ai_im);
  FERMINET_CUDA_LAUNCH_CHECK();

  double* d_jv = ctx.arena().alloc<double>(B_c);
  double* d_sv = ctx.arena().alloc<double>(B_c);
  eval_spinor_jastrow_batch(ctx, B_c, d_R_br, d_spins_c_f64, nullptr, d_jv, nullptr, nullptr);
  eval_spinor_singularity_batch(ctx, B_c, d_R_br, nullptr, d_sv, nullptr, nullptr);

  double* d_la_loc = (d_log_abs_c_out != nullptr) ? d_log_abs_c_out : ctx.arena().alloc<double>(B_c);
  double* d_ar = need_vjp ? ctx.arena().alloc<double>(M_mats) : nullptr;
  double* d_ai = need_vjp ? ctx.arena().alloc<double>(M_mats) : nullptr;
  logsumexp_complex_dets_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, Keff, d_pr, d_pi, d_ld, d_sing, d_jv, d_sv, d_phase_c_out, d_la_loc, d_ar, d_ai);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (!need_vjp)
    return;

  // Zero `O_re_c_out` and `O_im_c_out`:
  const std::size_t P_cnt = num_params();
  FERMINET_CUDA_CHECK(cudaMemsetAsync(O_re_c_out.data(), 0, B_c * P_cnt * sizeof(T), ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemsetAsync(O_im_c_out.data(), 0, B_c * P_cnt * sizeof(T), ctx.stream()));

  // Jastrow unit-seed VJP (`O_re` only; `O_im` is 0 because `J` is real):
  const auto& jm = ref_wf_.jas_meta();
  int jas_kind = 0;
  if (jm.kind == net::JastrowKind::kSimpleEE)
    jas_kind = 1;
  else if (jm.kind == net::JastrowKind::kSpatialEE)
    jas_kind = 2;
  if (jas_kind != 0 && ne > 1) {
    spinor_jastrow_unit_vjp_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, P, d_R_br, d_spins_c_f64,
        O_re_c_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Determinant Wirtinger cotangents -> `[B_c, 4, Keff, ne, ne]`:
  double* d_cot_re = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
  double* d_cot_im = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
  build_slater_wirtinger_cot_fp64_kernel<<<static_cast<unsigned int>((B_c * keff_plane + 255) / 256), 256, 0,
                                           ctx.stream()>>>(B_c, Keff, ne, is_continuous_spin(), d_sing, d_la_loc, d_ar,
                                                           d_ai, d_Ai_re, d_Ai_im, d_spins_c_f64, d_cot_re, d_cot_im);
  FERMINET_CUDA_LAUNCH_CHECK();

  // Backprop helper for a single real cotangent plane (`re` seed or `im` seed):
  auto run_bwd_seed = [&](const double* d_cot_keff, DeviceMatrixView<T> O_c, bool is_im_pass) {
    DeviceArenaScope bwd_scope(ctx.arena());
    const double* d_cot_eff = d_cot_keff;
    if (G > 1) {
      double* tmp_ce = ctx.arena().alloc<double>(B_eff * 4 * kb_plane);
      pull_group_su2_cot_kernel<GroupElemDev>
          <<<static_cast<unsigned int>((B_eff * kb_plane + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G, kb_plane, d_group_elems_.data(), d_cot_keff, tmp_ce);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_cot_eff = tmp_ce;
    }

    DeviceMatrixView<T> draw_orb = make_device_arena_matrix<T>(ctx.arena(), rows, 2 * n_orb);
    double* d_denv = (na > 0) ? ctx.arena().alloc<double>(rows * n_orb) : nullptr;
    unpack_cot_to_raw_and_denv_kernel<T>
        <<<static_cast<unsigned int>((rows * M_det + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, na, so_atoms, Kb, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma, P,
            raw_orb.data(), d_ae, d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms, d_cot_eff, draw_orb.data(), d_denv);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (na > 0) {
      reduce_env_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * na * n_orb + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G_ne, na, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma, P, d_r_ae,
              d_denv, O_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    DeviceMatrixView<T> dh_orb = make_device_arena_matrix<T>(ctx.arena(), rows, d_orb_in);
    ConstDeviceMatrixView<T> W_orb(P + om.off_w, d_orb_in, 2 * n_orb);
    detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, h_to_orb, W_orb, draw_orb, dh_orb, DeviceMatrixView<T>{},
                                  nullptr, false, false, is_im_pass ? nullptr : kfac_stats, om.blk_idx, om.has_bias,
                                  O_c, om.off_w, om.off_b);
    if (is_im_pass) {
      accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, draw_orb, kfac_stats, om.blk_idx);
    }

    if (ref_wf_.is_psiformer()) {
      const std::size_t d_attn = d_orb_in;
      DeviceMatrixView<T> dx = dh_orb;

      auto bwd_norm = [&](const net::SpinorWavefunction::NormMeta& nm, ConstDeviceMatrixView<T> ln_in,
                          DeviceMatrixView<T>& dy_io) {
        T* dy_xh = ctx.arena().alloc<T>(rows * d_attn);
        DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        if (cfg.norm_type == net::SpinorNormKind::kLayerNorm) {
          layernorm_vjp_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(
              ln_in.data(), P + nm.off_scale, dy_io.data(), din.data(), dy_xh, rows, d_attn);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          rmsnorm_vjp_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(
              ln_in.data(), P + nm.off_scale, dy_io.data(), din.data(), dy_xh, rows, d_attn);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        reduce_norm_params_per_walker_sp_kernel<T>
            <<<static_cast<unsigned int>((B_c * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, G_ne, d_attn, nm.has_offset, nm.off_offset, nm.off_scale, dy_io.data(), dy_xh, O_c);
        FERMINET_CUDA_LAUNCH_CHECK();
        dy_io = din;
      };

      if (cfg.norm_type != net::SpinorNormKind::kNone && cfg.final_norm) {
        bwd_norm(ref_wf_.final_norm_meta(), pf_pre_final, dx);
      }

      for (std::size_t ll = cfg.num_layers; ll > 0; --ll) {
        const std::size_t l = ll - 1;
        const PfCache& bc = pf_caches[l];

        if (post_norm) {
          bwd_norm(ref_wf_.norm_metas()[l].second, bc.post_mlp_res, dx);
        }

        DeviceMatrixView<T> dx_skip = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx_skip.data(), dx.data(), rows * d_attn * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));

        DeviceMatrixView<T> dz = dx;
        const auto& mlp = ref_wf_.mlp_metas()[l];
        for (std::size_t pp = mlp.size(); pp > 0; --pp) {
          const std::size_t p = pp - 1;
          const auto& mm = mlp[p];
          const bool omit_tanh = cfg.mlp_linear_out && (p + 1 == mlp.size());
          ConstDeviceMatrixView<T> z_in = (p == 0) ? bc.mlp_in : bc.mlp_outs[p - 1];
          ConstDeviceMatrixView<T> z_out = bc.mlp_outs[p];

          DeviceMatrixView<T> dpre = make_device_arena_matrix<T>(ctx.arena(), rows, mm.out_dim);
          if (omit_tanh) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(dpre.data(), dz.data(), rows * mm.out_dim * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          } else {
            cuda_tanh_vjp_from_output<T>(ctx, z_out.data(), dz.data(), dpre.data(), rows * mm.out_dim, false);
          }

          DeviceMatrixView<T> dz_prev = make_device_arena_matrix<T>(ctx.arena(), rows, mm.in_dim);
          ConstDeviceMatrixView<T> W(P + mm.off_w, mm.in_dim, mm.out_dim);
          detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, z_in, W, dpre, dz_prev, DeviceMatrixView<T>{}, nullptr,
                                        false, false, is_im_pass ? nullptr : kfac_stats, mm.blk_idx, true, O_c,
                                        mm.off_w, mm.off_b);
          if (is_im_pass) {
            accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dpre, kfac_stats, mm.blk_idx);
          }
          dz = dz_prev;
        }

        if (pre_norm) {
          bwd_norm(ref_wf_.norm_metas()[l].second, bc.x_before_mlp, dz);
        }
        add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
            dx_skip.data(), dz.data(), dx_skip.data(), rows * d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
        dx = dx_skip;

        if (post_norm) {
          bwd_norm(ref_wf_.norm_metas()[l].first, bc.post_attn_res, dx);
        }

        DeviceMatrixView<T> dx_attn_skip = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx_attn_skip.data(), dx.data(), rows * d_attn * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));

        DeviceMatrixView<T> dattn_in = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        FERMINET_CUDA_CHECK(cudaMemsetAsync(dattn_in.data(), 0, rows * d_attn * sizeof(T), ctx.stream()));
        eval_self_attn_vjp_sp<T>(ctx, B_c, B_total, G, ne, cfg.num_heads, cfg.heads_dim, bc.attn_in,
                                 ref_wf_.attn_metas()[l], P, dx, dattn_in, O_c, kfac_stats, is_im_pass);

        if (pre_norm) {
          bwd_norm(ref_wf_.norm_metas()[l].first, bc.x_before_attn, dattn_in);
        }
        add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
            dx_attn_skip.data(), dattn_in.data(), dx_attn_skip.data(), rows * d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
        dx = dx_attn_skip;
      }

      const auto& emb = ref_wf_.embed_meta();
      ConstDeviceMatrixView<T> W_emb(P + emb.off_w, emb.in_dim, d_attn);
      detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, pf_feat, W_emb, dx, DeviceMatrixView<T>{},
                                    DeviceMatrixView<T>{}, nullptr, false, false, is_im_pass ? nullptr : kfac_stats,
                                    emb.blk_idx, false, O_c, emb.off_w, 0);
      if (is_im_pass) {
        accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dx, kfac_stats, emb.blk_idx);
      }
    } else {
      // Spinor-FermiNet backward:
      T* dh1 = dh_orb.data();
      T* dh2 = nullptr;
      const auto& fms = ref_wf_.fermi_metas();
      for (std::size_t ll = fms.size(); ll > 0; --ll) {
        const std::size_t l = ll - 1;
        const auto& fm = fms[l];
        const FmCache& fc = fm_caches[l];

        const double res1 = (fm.d1_in == fm.d1_out) ? kInvSqrt2 : 1.0;
        DeviceMatrixView<T> dpre1 = make_device_arena_matrix<T>(ctx.arena(), rows, fm.d1_out);
        tanh_res_vjp_sp_kernel<T><<<static_cast<unsigned int>((rows * fm.d1_out + 255) / 256), 256, 0, ctx.stream()>>>(
            fc.h1_tanh, dh1, res1, dpre1.data(), rows * fm.d1_out);
        FERMINET_CUDA_LAUNCH_CHECK();

        DeviceMatrixView<T> dsym = make_device_arena_matrix<T>(ctx.arena(), rows, fm.d1_sym_in);
        ConstDeviceMatrixView<T> sym_in_m(fc.sym_in, rows, fm.d1_sym_in);
        ConstDeviceMatrixView<T> W1(P + fm.single.off_w, fm.d1_sym_in, fm.d1_out);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_ne, sym_in_m, W1, dpre1, dsym, DeviceMatrixView<T>{},
                                      nullptr, false, false, is_im_pass ? nullptr : kfac_stats, fm.single.blk_idx, true,
                                      O_c, fm.single.off_w, fm.single.off_b);
        if (is_im_pass) {
          accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_ne, dpre1, kfac_stats, fm.single.blk_idx);
        }

        T* dh1_prev = ctx.arena().alloc<T>(rows * fm.d1_in);
        T* dh2_prev = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_in);
        spinor_sym_vjp_h1_kernel<T><<<static_cast<unsigned int>((rows * fm.d1_in + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), dsym.data(), d_sp_eff, dh1,
            fm.d1_in == fm.d1_out, dh1_prev);
        FERMINET_CUDA_LAUNCH_CHECK();
        spinor_sym_vjp_h2_kernel<T>
            <<<static_cast<unsigned int>((B_eff * ne * ne * fm.d2_in + 255) / 256), 256, 0, ctx.stream()>>>(
                B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), dsym.data(), d_sp_eff, dh2_prev);
        FERMINET_CUDA_LAUNCH_CHECK();

        if (fm.has_double) {
          const double res2 = (fm.d2_in == fm.d2_out) ? kInvSqrt2 : 1.0;
          const std::size_t rows2 = B_eff * ne * ne;
          DeviceMatrixView<T> dpre2 = make_device_arena_matrix<T>(ctx.arena(), rows2, fm.d2_out);
          tanh_res_vjp_sp_kernel<T>
              <<<static_cast<unsigned int>((rows2 * fm.d2_out + 255) / 256), 256, 0, ctx.stream()>>>(
                  fc.h2_tanh, dh2, res2, dpre2.data(), rows2 * fm.d2_out);
          FERMINET_CUDA_LAUNCH_CHECK();

          ConstDeviceMatrixView<T> h2_in_m(fc.h2_in, rows2, fm.d2_in);
          DeviceMatrixView<T> dh2_prev_m(dh2_prev, rows2, fm.d2_in);
          ConstDeviceMatrixView<T> W2(P + fm.doubles.off_w, fm.d2_in, fm.d2_out);
          detail::linear_vjp_chunked<T>(ctx, B_c, B_total, G_npairs, h2_in_m, W2, dpre2, dh2_prev_m,
                                        DeviceMatrixView<T>{}, nullptr, false, true, is_im_pass ? nullptr : kfac_stats,
                                        fm.doubles.blk_idx, true, O_c, fm.doubles.off_w, fm.doubles.off_b);
          if (is_im_pass) {
            accum_kfac_G_im_chunked<T>(ctx, B_c, B_total, G_npairs, dpre2, kfac_stats, fm.doubles.blk_idx);
          }
          if (fm.d2_in == fm.d2_out) {
            axpy_vec_sp_kernel<T><<<static_cast<unsigned int>((rows2 * fm.d2_in + 255) / 256), 256, 0, ctx.stream()>>>(
                kInvSqrt2, dh2, dh2_prev, rows2 * fm.d2_in);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }

        dh1 = dh1_prev;
        dh2 = dh2_prev;
      }
    }
  };

  run_bwd_seed(d_cot_re, O_re_c_out, /*is_im_pass=*/false);
  run_bwd_seed(d_cot_im, O_im_c_out, /*is_im_pass=*/true);

  if (kfac_stats != nullptr) {
    const double inv_b_tot = 1.0 / static_cast<double>(B_total);
    for (std::size_t bi = 0; bi < kfac_stats->num_blocks(); ++bi) {
      auto& st = (*kfac_stats)[bi];
      if (!st.has_diagonal() || st.meta.size == 0)
        continue;
      accum_kfac_diag_complex_kernel<T>
          <<<static_cast<unsigned int>((st.meta.size + 255) / 256), 256, 0, ctx.stream()>>>(
              O_re_c_out, O_im_c_out, st.meta.offset, st.meta.size, inv_b_tot, st.d_diag.data(),
              st.d_diag_sum.empty() ? nullptr : st.d_diag_sum.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_param_grad_complex_batch(CudaContext& ctx,
                                                             std::size_t B,
                                                             const T* d_R_b_x_3ne,
                                                             const double* d_spins_f64,
                                                             const double* d_w_re_f64,
                                                             const double* d_w_im_f64,
                                                             T* d_grad_params_out,
                                                             DeviceMatrixView<T> d_O_re_out,
                                                             DeviceMatrixView<T> d_O_im_out,
                                                             DeviceKfacStats<T>* kfac_stats,
                                                             double* d_phase_out,
                                                             double* d_log_abs_out) const {
  const std::size_t P = num_params();
  if (d_grad_params_out != nullptr && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    kfac_stats->zero_async(ctx);
  }
  if (B == 0 || P == 0)
    return;

  const std::size_t ne = system().num_electrons();
  const auto& sc = config().symmetry_center;
  const bool need_vjp =
      (d_grad_params_out != nullptr) || !d_O_re_out.empty() || !d_O_im_out.empty() || (kfac_stats != nullptr);

  // Cap chunk size so `2 * B_c * P * sizeof(T)` stays <= 256 MB in `ctx.arena()`:
  const std::size_t max_o_chunk =
      std::max<std::size_t>(1, (256ULL * 1024ULL * 1024ULL) / std::max<std::size_t>(2 * P * sizeof(T), 1));
  const std::size_t step_b = std::min(this->vjp_chunk_size_, max_o_chunk);

  for (std::size_t b0 = 0; b0 < B; b0 += step_b) {
    const std::size_t B_c = std::min(step_b, B - b0);
    DeviceArenaScope scope(ctx.arena());

    const T* d_R_c = d_R_b_x_3ne + b0 * (3 * ne);
    const double* d_sp_c = d_spins_f64 + b0 * ne;
    const double* d_wr_c = (d_w_re_f64 != nullptr) ? (d_w_re_f64 + b0) : nullptr;
    const double* d_wi_c = (d_w_im_f64 != nullptr) ? (d_w_im_f64 + b0) : nullptr;
    double* ph_c = (d_phase_out != nullptr) ? (d_phase_out + b0) : nullptr;
    double* la_c = (d_log_abs_out != nullptr) ? (d_log_abs_out + b0) : nullptr;

    DeviceMatrixView<T> O_re_c =
        (!d_O_re_out.empty() && d_O_re_out.is_contiguous())
            ? d_O_re_out.row_slice(b0, B_c)
            : (need_vjp ? make_device_arena_matrix<T>(ctx.arena(), B_c, P) : DeviceMatrixView<T>{});
    DeviceMatrixView<T> O_im_c =
        (!d_O_im_out.empty() && d_O_im_out.is_contiguous())
            ? d_O_im_out.row_slice(b0, B_c)
            : (need_vjp ? make_device_arena_matrix<T>(ctx.arena(), B_c, P) : DeviceMatrixView<T>{});

    if (config().parity == 0) {
      eval_branch_vjp_chunk(ctx, B_c, B, d_R_c, d_sp_c, ph_c, la_c, need_vjp, O_re_c, O_im_c, kfac_stats);
    } else {
      double* p1 = ctx.arena().alloc<double>(B_c);
      double* l1 = ctx.arena().alloc<double>(B_c);
      double* p2 = ctx.arena().alloc<double>(B_c);
      double* l2 = ctx.arena().alloc<double>(B_c);
      T* d_R_inv = ctx.arena().alloc<T>(B_c * 3 * ne);
      invert_parity_coords_and_metric_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, 2.0 * sc[0], 2.0 * sc[1], 2.0 * sc[2], d_R_c, nullptr, d_R_inv, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();

      DeviceMatrixView<T> O1_re = need_vjp ? make_device_arena_matrix<T>(ctx.arena(), B_c, P) : DeviceMatrixView<T>{};
      DeviceMatrixView<T> O1_im = need_vjp ? make_device_arena_matrix<T>(ctx.arena(), B_c, P) : DeviceMatrixView<T>{};
      DeviceMatrixView<T> O2_re = need_vjp ? make_device_arena_matrix<T>(ctx.arena(), B_c, P) : DeviceMatrixView<T>{};
      DeviceMatrixView<T> O2_im = need_vjp ? make_device_arena_matrix<T>(ctx.arena(), B_c, P) : DeviceMatrixView<T>{};

      eval_branch_vjp_chunk(ctx, B_c, B, d_R_c, d_sp_c, p1, l1, need_vjp, O1_re, O1_im, kfac_stats);
      eval_branch_vjp_chunk(ctx, B_c, B, d_R_inv, d_sp_c, p2, l2, need_vjp, O2_re, O2_im, nullptr);

      double* w1_r = need_vjp ? ctx.arena().alloc<double>(B_c) : nullptr;
      double* w1_i = need_vjp ? ctx.arena().alloc<double>(B_c) : nullptr;
      double* w2_r = need_vjp ? ctx.arena().alloc<double>(B_c) : nullptr;
      double* w2_i = need_vjp ? ctx.arena().alloc<double>(B_c) : nullptr;
      combine_parity_primal_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, static_cast<double>(config().parity), p1, l1, p2, l2, ph_c, la_c, w1_r, w1_i, w2_r, w2_i);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (need_vjp) {
        combine_parity_O_chunk_kernel<T><<<static_cast<unsigned int>((B_c * P + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, P, w1_r, w1_i, w2_r, w2_i, O1_re, O1_im, O2_re, O2_im, O_re_c, O_im_c);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    if (need_vjp) {
      if (!d_O_re_out.empty() && !d_O_re_out.is_contiguous()) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_O_re_out.row_ptr(b0), d_O_re_out.ld() * sizeof(T), O_re_c.data(),
                                              P * sizeof(T), P * sizeof(T), B_c, cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
      }
      if (!d_O_im_out.empty() && !d_O_im_out.is_contiguous()) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(d_O_im_out.row_ptr(b0), d_O_im_out.ld() * sizeof(T), O_im_c.data(),
                                              P * sizeof(T), P * sizeof(T), B_c, cudaMemcpyDeviceToDevice,
                                              ctx.stream()));
      }
      if (d_grad_params_out != nullptr) {
        accum_weighted_complex_grad_kernel<T><<<static_cast<unsigned int>((P + 255) / 256), 256, 0, ctx.stream()>>>(
            O_re_c, O_im_c, d_wr_c, d_wi_c, d_grad_params_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
}

template <typename T>
double GpuSpinorWavefunction<T>::eval_ghf_orbitals_mse_grad_batch(CudaContext& ctx,
                                                                  std::size_t B,
                                                                  const T* d_R_b_x_3ne,
                                                                  const double* d_spins_f64,
                                                                  const double* d_target_ghf_re_b_n_n,
                                                                  const double* d_target_ghf_im_b_n_n,
                                                                  T* d_grad_params_out) const {
  const std::size_t P = num_params();
  if (d_grad_params_out != nullptr && P > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, P * sizeof(T), ctx.stream()));
  }
  if (B == 0 || P == 0)
    return 0.0;

  const std::size_t ne = system().num_electrons();
  const std::size_t na = system().num_atoms();
  const std::size_t Kb = base_determinants();
  const std::size_t G = group_size();
  const std::size_t Keff = G * Kb;
  const std::size_t kb_plane = Kb * ne * ne;
  const std::size_t keff_plane = Keff * ne * ne;
  const std::size_t n_orb = ref_wf_.env_meta().n_orb;
  const std::size_t d_orb_in = ref_wf_.d_orb_in();
  const auto fp = detail::GpuFeatureParams::from_spec(ref_wf_.feature_spec(), d_z_scales_.data());
  const bool use_thomson = config().thomson_cusp && (na > 0);
  const std::size_t so_atoms = config().so_adapted_orbitals ? na : 0;
  const auto& sc = config().symmetry_center;
  const T* params = d_params_.data();
  const auto& cfg = config();
  const bool pre_norm =
      (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPre);
  const bool post_norm =
      (cfg.norm_type != net::SpinorNormKind::kNone) && (cfg.norm_position == net::SpinorNormPosition::kPost);

  const std::size_t max_o_chunk =
      std::max<std::size_t>(1, (256ULL * 1024ULL * 1024ULL) / std::max<std::size_t>(P * sizeof(T), 1));
  const std::size_t step_b = std::min(this->vjp_chunk_size_, max_o_chunk);
  const double inv_b_tot = 1.0 / static_cast<double>(B);
  double total_loss = 0.0;

  for (std::size_t b0 = 0; b0 < B; b0 += step_b) {
    const std::size_t B_c = std::min(step_b, B - b0);
    DeviceArenaScope scope(ctx.arena());
    const std::size_t B_eff = B_c * G;
    const std::size_t G_ne = G * ne;
    const std::size_t G_npairs = G * ne * ne;
    const std::size_t rows = B_eff * ne;
    const unsigned int norm_blk = static_cast<unsigned int>((rows * 32 + 127) / 128);

    const T* d_R_c = d_R_b_x_3ne + b0 * (3 * ne);
    const double* d_sp_c = d_spins_f64 + b0 * ne;
    const T* d_R_eff = d_R_c;
    const double* d_sp_eff = d_sp_c;
    if (G > 1) {
      T* d_Re = ctx.arena().alloc<T>(B_eff * 3 * ne);
      double* d_se = ref_wf_.eff_spin_in_backbone() ? ctx.arena().alloc<double>(B_eff * ne) : nullptr;
      expand_group_coords_and_metric_kernel<T, GroupElemDev>
          <<<static_cast<unsigned int>((B_eff * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G, ne, sc[0], sc[1], sc[2], d_group_elems_.data(), d_R_c, d_sp_c, nullptr, d_Re, d_se, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_R_eff = d_Re;
      d_sp_eff = d_se;
    }

    const bool need_ee = !ref_wf_.is_psiformer();
    T* d_ae = (na > 0) ? ctx.arena().alloc<T>(rows * na * 3) : nullptr;
    T* d_r_ae = (na > 0) ? ctx.arena().alloc<T>(rows * na) : nullptr;
    T* d_ee = need_ee ? ctx.arena().alloc<T>(B_eff * ne * ne * 3) : nullptr;
    T* d_r_ee = need_ee ? ctx.arena().alloc<T>(B_eff * ne * ne) : nullptr;
    detail::cuda_build_raw_coords_batch<T>(ctx, B_eff, ne, na, d_R_eff, d_atoms_.data(), d_ae, d_r_ae, d_ee, d_r_ee);

    double* d_r_exact = (na > 0) ? ctx.arena().alloc<double>(rows * na) : nullptr;
    double* d_cs_tot = use_thomson ? ctx.arena().alloc<double>(rows) : nullptr;
    double* d_cp_atoms = use_thomson ? ctx.arena().alloc<double>(rows * na) : nullptr;
    if (na > 0) {
      prepare_thomson_primal_kernel<T><<<static_cast<unsigned int>((rows + 255) / 256), 256, 0, ctx.stream()>>>(
          B_eff, ne, na, use_thomson, d_thomson_atoms_.data(), d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    struct PfCache {
      DeviceMatrixView<T> x_before_attn, attn_in, post_attn_res, x_before_mlp, mlp_in, post_mlp_res;
      std::vector<DeviceMatrixView<T>> mlp_outs;
    };
    struct FmCache {
      T *h1_in = nullptr, *h2_in = nullptr, *sym_in = nullptr, *h1_tanh = nullptr, *h2_tanh = nullptr;
    };
    DeviceMatrixView<T> pf_feat{}, pf_pre_final{};
    std::vector<PfCache> pf_caches;
    std::vector<FmCache> fm_caches;
    DeviceMatrixView<T> h_to_orb = make_device_arena_matrix<T>(ctx.arena(), rows, d_orb_in);

    if (ref_wf_.is_psiformer()) {
      const std::size_t d_attn = d_orb_in;
      const auto& emb = ref_wf_.embed_meta();
      T* d_ae_feat = (fp.d1_in > 0) ? ctx.arena().alloc<T>(rows * fp.d1_in) : nullptr;
      detail::cuda_eval_input_features_primal_batch<T>(ctx, B_eff, fp, d_ae, d_r_ae, nullptr, nullptr, d_ae_feat,
                                                       nullptr);
      T* d_feat_ptr = d_ae_feat;
      if (ref_wf_.eff_spin_in_backbone()) {
        d_feat_ptr = ctx.arena().alloc<T>(rows * emb.in_dim);
        append_per_walker_spins_1e_primal_kernel<T>
            <<<static_cast<unsigned int>((rows * emb.in_dim + 255) / 256), 256, 0, ctx.stream()>>>(
                B_eff, ne, static_cast<std::size_t>(fp.d1_in), true, d_ae_feat, d_sp_eff, d_feat_ptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      pf_feat = DeviceMatrixView<T>(d_feat_ptr, rows, emb.in_dim);

      auto run_norm = [&](const T* src, T* dst, const net::SpinorWavefunction::NormMeta& nm) {
        if (cfg.norm_type == net::SpinorNormKind::kLayerNorm) {
          layernorm_primal_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(
              src, params + nm.off_scale, params + nm.off_offset, dst, rows, d_attn);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          rmsnorm_primal_sp_warp_kernel<T>
              <<<norm_blk, 128, 0, ctx.stream()>>>(src, params + nm.off_scale, dst, rows, d_attn);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      };

      DeviceMatrixView<T> x = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
      blas::gemm<T>(ctx, pf_feat, ConstDeviceMatrixView<T>(params + emb.off_w, emb.in_dim, d_attn), x);
      pf_caches.resize(cfg.num_layers);
      for (std::size_t l = 0; l < cfg.num_layers; ++l) {
        PfCache& bc = pf_caches[l];
        bc.x_before_attn = x;
        bc.attn_in = pre_norm ? make_device_arena_matrix<T>(ctx.arena(), rows, d_attn) : x;
        if (pre_norm)
          run_norm(x.data(), bc.attn_in.data(), ref_wf_.norm_metas()[l].first);

        DeviceMatrixView<T> attn_out = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        eval_self_attn_primal_sp<T>(ctx, B_eff, ne, cfg.num_heads, cfg.heads_dim, bc.attn_in, ref_wf_.attn_metas()[l],
                                    params, attn_out);
        bc.post_attn_res = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
            x.data(), attn_out.data(), bc.post_attn_res.data(), rows * d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
        bc.x_before_mlp = post_norm ? make_device_arena_matrix<T>(ctx.arena(), rows, d_attn) : bc.post_attn_res;
        if (post_norm)
          run_norm(bc.post_attn_res.data(), bc.x_before_mlp.data(), ref_wf_.norm_metas()[l].first);
        bc.mlp_in = pre_norm ? make_device_arena_matrix<T>(ctx.arena(), rows, d_attn) : bc.x_before_mlp;
        if (pre_norm)
          run_norm(bc.x_before_mlp.data(), bc.mlp_in.data(), ref_wf_.norm_metas()[l].second);

        const auto& mlp = ref_wf_.mlp_metas()[l];
        bc.mlp_outs.resize(mlp.size());
        DeviceMatrixView<T> z = bc.mlp_in;
        for (std::size_t p = 0; p < mlp.size(); ++p) {
          const auto& mm = mlp[p];
          bc.mlp_outs[p] = make_device_arena_matrix<T>(ctx.arena(), rows, mm.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(params + mm.off_w, mm.in_dim, mm.out_dim), bc.mlp_outs[p]);
          add_bias_or_tanh_sp_kernel<T>
              <<<static_cast<unsigned int>((rows * mm.out_dim + 255) / 256), 256, 0, ctx.stream()>>>(
                  bc.mlp_outs[p].data(), params + mm.off_b, cfg.mlp_linear_out && (p + 1 == mlp.size()),
                  bc.mlp_outs[p].data(), rows, mm.out_dim);
          FERMINET_CUDA_LAUNCH_CHECK();
          z = bc.mlp_outs[p];
        }
        bc.post_mlp_res = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
            bc.x_before_mlp.data(), z.data(), bc.post_mlp_res.data(), rows * d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
        x = post_norm ? make_device_arena_matrix<T>(ctx.arena(), rows, d_attn) : bc.post_mlp_res;
        if (post_norm)
          run_norm(bc.post_mlp_res.data(), x.data(), ref_wf_.norm_metas()[l].second);
      }
      pf_pre_final = x;
      if (cfg.norm_type != net::SpinorNormKind::kNone && cfg.final_norm) {
        run_norm(x.data(), h_to_orb.data(), ref_wf_.final_norm_meta());
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_to_orb.data(), x.data(), rows * d_attn * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    } else {
      T* d_ae_feat = (fp.d1_in > 0) ? ctx.arena().alloc<T>(rows * fp.d1_in) : nullptr;
      T* d_ee_feat = ctx.arena().alloc<T>(B_eff * ne * ne * fp.d2_in);
      detail::cuda_eval_input_features_primal_batch<T>(ctx, B_eff, fp, d_ae, d_r_ae, d_ee, d_r_ee, d_ae_feat,
                                                       d_ee_feat);
      const std::size_t d1_0 = static_cast<std::size_t>(fp.d1_in) + 1;
      const std::size_t d2_0 = static_cast<std::size_t>(fp.d2_in) + 1;
      T* d_h1 = ctx.arena().alloc<T>(rows * d1_0);
      T* d_h2 = ctx.arena().alloc<T>(B_eff * ne * ne * d2_0);
      append_per_walker_spins_1e_primal_kernel<T>
          <<<static_cast<unsigned int>((rows * d1_0 + 255) / 256), 256, 0, ctx.stream()>>>(
              B_eff, ne, static_cast<std::size_t>(fp.d1_in), ref_wf_.eff_spin_in_backbone(), d_ae_feat, d_sp_eff, d_h1);
      FERMINET_CUDA_LAUNCH_CHECK();
      append_per_walker_spins_2e_primal_kernel<T>
          <<<static_cast<unsigned int>((B_eff * ne * ne * d2_0 + 255) / 256), 256, 0, ctx.stream()>>>(
              B_eff, ne, static_cast<std::size_t>(fp.d2_in), ref_wf_.eff_spin_in_backbone(), d_ee_feat, d_sp_eff, d_h2);
      FERMINET_CUDA_LAUNCH_CHECK();
      const auto& fms = ref_wf_.fermi_metas();
      fm_caches.resize(fms.size());
      for (std::size_t l = 0; l < fms.size(); ++l) {
        const auto& fm = fms[l];
        FmCache& fc = fm_caches[l];
        fc.h1_in = d_h1;
        fc.h2_in = d_h2;
        fc.sym_in = ctx.arena().alloc<T>(rows * fm.d1_sym_in);
        build_spinor_sym_primal_kernel<T>
            <<<static_cast<unsigned int>((rows * fm.d1_sym_in + 255) / 256), 256, 0, ctx.stream()>>>(
                B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), d_h1, d_h2, d_sp_eff, fc.sym_in);
        FERMINET_CUDA_LAUNCH_CHECK();
        fc.h1_tanh = ctx.arena().alloc<T>(rows * fm.d1_out);
        T* d_h1_nxt = (l + 1 == fms.size()) ? h_to_orb.data() : ctx.arena().alloc<T>(rows * fm.d1_out);
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(fc.sym_in, rows, fm.d1_sym_in),
                      ConstDeviceMatrixView<T>(params + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                      DeviceMatrixView<T>(fc.h1_tanh, rows, fm.d1_out));
        tanh_bias_res_sp_kernel<T><<<static_cast<unsigned int>((rows * fm.d1_out + 255) / 256), 256, 0, ctx.stream()>>>(
            fc.h1_tanh, params + fm.single.off_b, d_h1, fm.d1_in == fm.d1_out, fc.h1_tanh, d_h1_nxt, rows, fm.d1_out);
        FERMINET_CUDA_LAUNCH_CHECK();
        d_h1 = d_h1_nxt;
        if (fm.has_double) {
          fc.h2_tanh = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_out);
          T* d_h2_nxt = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_out);
          blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(d_h2, B_eff * ne * ne, fm.d2_in),
                        ConstDeviceMatrixView<T>(params + fm.doubles.off_w, fm.d2_in, fm.d2_out),
                        DeviceMatrixView<T>(fc.h2_tanh, B_eff * ne * ne, fm.d2_out));
          tanh_bias_res_sp_kernel<T>
              <<<static_cast<unsigned int>((B_eff * ne * ne * fm.d2_out + 255) / 256), 256, 0, ctx.stream()>>>(
                  fc.h2_tanh, params + fm.doubles.off_b, d_h2, fm.d2_in == fm.d2_out, fc.h2_tanh, d_h2_nxt,
                  B_eff * ne * ne, fm.d2_out);
          FERMINET_CUDA_LAUNCH_CHECK();
          d_h2 = d_h2_nxt;
        }
      }
    }

    const auto& om = ref_wf_.orbital_meta();
    DeviceMatrixView<T> raw_orb = make_device_arena_matrix<T>(ctx.arena(), rows, 2 * n_orb);
    blas::gemm<T>(ctx, h_to_orb, ConstDeviceMatrixView<T>(params + om.off_w, d_orb_in, 2 * n_orb), raw_orb);
    if (om.has_bias) {
      add_bias_or_tanh_sp_kernel<T>
          <<<static_cast<unsigned int>((rows * 2 * n_orb + 255) / 256), 256, 0, ctx.stream()>>>(
              raw_orb.data(), params + om.off_b, true, raw_orb.data(), rows, 2 * n_orb);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const bool norm_env = use_thomson && (ne > 1);
    const std::size_t M_det = Kb * ne;
    double* d_comp_eff = ctx.arena().alloc<double>(B_eff * 4 * kb_plane);
    assemble_spinor_channels_primal_kernel<T>
        <<<static_cast<unsigned int>((rows * M_det + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, na, so_atoms, Kb, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma,
            params, raw_orb.data(), d_ae, d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms, d_comp_eff);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_comp = d_comp_eff;
    if (G > 1) {
      d_comp = ctx.arena().alloc<double>(B_c * 4 * keff_plane);
      apply_group_su2_primal_kernel<GroupElemDev>
          <<<static_cast<unsigned int>((B_eff * kb_plane + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G, kb_plane, d_group_elems_.data(), d_comp_eff, d_comp);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const auto& jm = ref_wf_.jas_meta();
    const bool has_jas = (jm.kind != net::JastrowKind::kNone) && (ne > 1);
    double* d_jv = ctx.arena().alloc<double>(B_c);
    eval_spinor_jastrow_batch(ctx, B_c, d_R_c, d_sp_c, nullptr, d_jv, nullptr, nullptr);

    double* d_loss_b = ctx.arena().alloc<double>(B_c);
    double* d_dj_sc = (d_grad_params_out != nullptr) ? ctx.arena().alloc<double>(B_c) : nullptr;
    double* d_cot_comp = (d_grad_params_out != nullptr) ? ctx.arena().alloc<double>(B_c * 4 * keff_plane) : nullptr;

    build_ghf_mse_cot_fp64_kernel<<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, Keff, ne, is_continuous_spin(), has_jas, inv_b_tot, d_comp, d_sp_c, d_jv,
        d_target_ghf_re_b_n_n + b0 * ne * ne, d_target_ghf_im_b_n_n + b0 * ne * ne, d_loss_b, d_dj_sc, d_cot_comp);
    FERMINET_CUDA_LAUNCH_CHECK();

    std::vector<double> h_loss(B_c);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_loss.data(), d_loss_b, B_c * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (double lv : h_loss)
      total_loss += lv;

    if (d_grad_params_out == nullptr)
      continue;

    DeviceMatrixView<T> O_mse = make_device_arena_matrix<T>(ctx.arena(), B_c, P);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(O_mse.data(), 0, B_c * P * sizeof(T), ctx.stream()));

    int jas_kind = 0;
    if (jm.kind == net::JastrowKind::kSimpleEE)
      jas_kind = 1;
    else if (jm.kind == net::JastrowKind::kSpatialEE)
      jas_kind = 2;
    if (has_jas) {
      spinor_jastrow_unit_vjp_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, ne, jas_kind, jm.spatial_cusp, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, params, d_R_c, d_sp_c,
          O_mse);
      FERMINET_CUDA_LAUNCH_CHECK();
      scale_jastrow_col_in_O_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, jas_kind, jm.off_ee_anti, jm.off_ee_par, jm.off_ee_iso, d_dj_sc, O_mse);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    const double* d_cot_eff = d_cot_comp;
    if (G > 1) {
      double* tmp_ce = ctx.arena().alloc<double>(B_eff * 4 * kb_plane);
      pull_group_su2_cot_kernel<GroupElemDev>
          <<<static_cast<unsigned int>((B_eff * kb_plane + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G, kb_plane, d_group_elems_.data(), d_cot_comp, tmp_ce);
      FERMINET_CUDA_LAUNCH_CHECK();
      d_cot_eff = tmp_ce;
    }

    DeviceMatrixView<T> draw_orb = make_device_arena_matrix<T>(ctx.arena(), rows, 2 * n_orb);
    double* d_denv = (na > 0) ? ctx.arena().alloc<double>(rows * n_orb) : nullptr;
    unpack_cot_to_raw_and_denv_kernel<T>
        <<<static_cast<unsigned int>((rows * M_det + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, na, so_atoms, Kb, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma,
            params, raw_orb.data(), d_ae, d_r_ae, d_r_exact, d_cs_tot, d_cp_atoms, d_cot_eff, draw_orb.data(), d_denv);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (na > 0) {
      reduce_env_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * na * n_orb + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, G_ne, na, n_orb, norm_env, ref_wf_.env_meta().off_pi, ref_wf_.env_meta().off_sigma, params, d_r_ae,
              d_denv, O_mse);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    DeviceMatrixView<T> dh_orb = make_device_arena_matrix<T>(ctx.arena(), rows, d_orb_in);
    ConstDeviceMatrixView<T> W_orb(params + om.off_w, d_orb_in, 2 * n_orb);
    detail::linear_vjp_chunked<T>(ctx, B_c, B, G_ne, h_to_orb, W_orb, draw_orb, dh_orb, DeviceMatrixView<T>{}, nullptr,
                                  false, false, nullptr, om.blk_idx, om.has_bias, O_mse, om.off_w, om.off_b);

    if (ref_wf_.is_psiformer()) {
      const std::size_t d_attn = d_orb_in;
      DeviceMatrixView<T> dx = dh_orb;
      auto bwd_norm = [&](const net::SpinorWavefunction::NormMeta& nm, ConstDeviceMatrixView<T> ln_in,
                          DeviceMatrixView<T>& dy_io) {
        T* dy_xh = ctx.arena().alloc<T>(rows * d_attn);
        DeviceMatrixView<T> din = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        if (cfg.norm_type == net::SpinorNormKind::kLayerNorm) {
          layernorm_vjp_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(
              ln_in.data(), params + nm.off_scale, dy_io.data(), din.data(), dy_xh, rows, d_attn);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          rmsnorm_vjp_sp_warp_kernel<T><<<norm_blk, 128, 0, ctx.stream()>>>(
              ln_in.data(), params + nm.off_scale, dy_io.data(), din.data(), dy_xh, rows, d_attn);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        reduce_norm_params_per_walker_sp_kernel<T>
            <<<static_cast<unsigned int>((B_c * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, G_ne, d_attn, nm.has_offset, nm.off_offset, nm.off_scale, dy_io.data(), dy_xh, O_mse);
        FERMINET_CUDA_LAUNCH_CHECK();
        dy_io = din;
      };

      if (cfg.norm_type != net::SpinorNormKind::kNone && cfg.final_norm) {
        bwd_norm(ref_wf_.final_norm_meta(), pf_pre_final, dx);
      }
      for (std::size_t ll = cfg.num_layers; ll > 0; --ll) {
        const std::size_t l = ll - 1;
        const PfCache& bc = pf_caches[l];
        if (post_norm)
          bwd_norm(ref_wf_.norm_metas()[l].second, bc.post_mlp_res, dx);

        DeviceMatrixView<T> dx_skip = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx_skip.data(), dx.data(), rows * d_attn * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        DeviceMatrixView<T> dz = dx;
        const auto& mlp = ref_wf_.mlp_metas()[l];
        for (std::size_t pp = mlp.size(); pp > 0; --pp) {
          const std::size_t p = pp - 1;
          const auto& mm = mlp[p];
          const bool omit_tanh = cfg.mlp_linear_out && (p + 1 == mlp.size());
          ConstDeviceMatrixView<T> z_in = (p == 0) ? bc.mlp_in : bc.mlp_outs[p - 1];
          ConstDeviceMatrixView<T> z_out = bc.mlp_outs[p];
          DeviceMatrixView<T> dpre = make_device_arena_matrix<T>(ctx.arena(), rows, mm.out_dim);
          if (omit_tanh) {
            FERMINET_CUDA_CHECK(cudaMemcpyAsync(dpre.data(), dz.data(), rows * mm.out_dim * sizeof(T),
                                                cudaMemcpyDeviceToDevice, ctx.stream()));
          } else {
            cuda_tanh_vjp_from_output<T>(ctx, z_out.data(), dz.data(), dpre.data(), rows * mm.out_dim, false);
          }
          DeviceMatrixView<T> dz_prev = make_device_arena_matrix<T>(ctx.arena(), rows, mm.in_dim);
          detail::linear_vjp_chunked<T>(ctx, B_c, B, G_ne, z_in,
                                        ConstDeviceMatrixView<T>(params + mm.off_w, mm.in_dim, mm.out_dim), dpre,
                                        dz_prev, DeviceMatrixView<T>{}, nullptr, false, false, nullptr, mm.blk_idx,
                                        true, O_mse, mm.off_w, mm.off_b);
          dz = dz_prev;
        }
        if (pre_norm)
          bwd_norm(ref_wf_.norm_metas()[l].second, bc.x_before_mlp, dz);
        add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
            dx_skip.data(), dz.data(), dx_skip.data(), rows * d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
        dx = dx_skip;
        if (post_norm)
          bwd_norm(ref_wf_.norm_metas()[l].first, bc.post_attn_res, dx);

        DeviceMatrixView<T> dx_attn_skip = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx_attn_skip.data(), dx.data(), rows * d_attn * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        DeviceMatrixView<T> dattn_in = make_device_arena_matrix<T>(ctx.arena(), rows, d_attn);
        FERMINET_CUDA_CHECK(cudaMemsetAsync(dattn_in.data(), 0, rows * d_attn * sizeof(T), ctx.stream()));
        eval_self_attn_vjp_sp<T>(ctx, B_c, B, G, ne, cfg.num_heads, cfg.heads_dim, bc.attn_in, ref_wf_.attn_metas()[l],
                                 params, dx, dattn_in, O_mse, nullptr, false);
        if (pre_norm)
          bwd_norm(ref_wf_.norm_metas()[l].first, bc.x_before_attn, dattn_in);
        add_vec_sp_kernel<T><<<static_cast<unsigned int>((rows * d_attn + 255) / 256), 256, 0, ctx.stream()>>>(
            dx_attn_skip.data(), dattn_in.data(), dx_attn_skip.data(), rows * d_attn);
        FERMINET_CUDA_LAUNCH_CHECK();
        dx = dx_attn_skip;
      }
      const auto& emb = ref_wf_.embed_meta();
      detail::linear_vjp_chunked<T>(ctx, B_c, B, G_ne, pf_feat,
                                    ConstDeviceMatrixView<T>(params + emb.off_w, emb.in_dim, d_attn), dx,
                                    DeviceMatrixView<T>{}, DeviceMatrixView<T>{}, nullptr, false, false, nullptr,
                                    emb.blk_idx, false, O_mse, emb.off_w, 0);
    } else {
      T* dh1 = dh_orb.data();
      T* dh2 = nullptr;
      const auto& fms = ref_wf_.fermi_metas();
      for (std::size_t ll = fms.size(); ll > 0; --ll) {
        const std::size_t l = ll - 1;
        const auto& fm = fms[l];
        const FmCache& fc = fm_caches[l];
        const double res1 = (fm.d1_in == fm.d1_out) ? kInvSqrt2 : 1.0;
        DeviceMatrixView<T> dpre1 = make_device_arena_matrix<T>(ctx.arena(), rows, fm.d1_out);
        tanh_res_vjp_sp_kernel<T><<<static_cast<unsigned int>((rows * fm.d1_out + 255) / 256), 256, 0, ctx.stream()>>>(
            fc.h1_tanh, dh1, res1, dpre1.data(), rows * fm.d1_out);
        FERMINET_CUDA_LAUNCH_CHECK();
        DeviceMatrixView<T> dsym = make_device_arena_matrix<T>(ctx.arena(), rows, fm.d1_sym_in);
        detail::linear_vjp_chunked<T>(ctx, B_c, B, G_ne, ConstDeviceMatrixView<T>(fc.sym_in, rows, fm.d1_sym_in),
                                      ConstDeviceMatrixView<T>(params + fm.single.off_w, fm.d1_sym_in, fm.d1_out),
                                      dpre1, dsym, DeviceMatrixView<T>{}, nullptr, false, false, nullptr,
                                      fm.single.blk_idx, true, O_mse, fm.single.off_w, fm.single.off_b);
        T* dh1_prev = ctx.arena().alloc<T>(rows * fm.d1_in);
        T* dh2_prev = ctx.arena().alloc<T>(B_eff * ne * ne * fm.d2_in);
        spinor_sym_vjp_h1_kernel<T><<<static_cast<unsigned int>((rows * fm.d1_in + 255) / 256), 256, 0, ctx.stream()>>>(
            B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), dsym.data(), d_sp_eff, dh1,
            fm.d1_in == fm.d1_out, dh1_prev);
        FERMINET_CUDA_LAUNCH_CHECK();
        spinor_sym_vjp_h2_kernel<T>
            <<<static_cast<unsigned int>((B_eff * ne * ne * fm.d2_in + 255) / 256), 256, 0, ctx.stream()>>>(
                B_eff, ne, fm.d1_in, fm.d2_in, ref_wf_.eff_spin_in_backbone(), dsym.data(), d_sp_eff, dh2_prev);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (fm.has_double) {
          const double res2 = (fm.d2_in == fm.d2_out) ? kInvSqrt2 : 1.0;
          const std::size_t rows2 = B_eff * ne * ne;
          DeviceMatrixView<T> dpre2 = make_device_arena_matrix<T>(ctx.arena(), rows2, fm.d2_out);
          tanh_res_vjp_sp_kernel<T>
              <<<static_cast<unsigned int>((rows2 * fm.d2_out + 255) / 256), 256, 0, ctx.stream()>>>(
                  fc.h2_tanh, dh2, res2, dpre2.data(), rows2 * fm.d2_out);
          FERMINET_CUDA_LAUNCH_CHECK();
          detail::linear_vjp_chunked<T>(ctx, B_c, B, G_npairs, ConstDeviceMatrixView<T>(fc.h2_in, rows2, fm.d2_in),
                                        ConstDeviceMatrixView<T>(params + fm.doubles.off_w, fm.d2_in, fm.d2_out), dpre2,
                                        DeviceMatrixView<T>(dh2_prev, rows2, fm.d2_in), DeviceMatrixView<T>{}, nullptr,
                                        false, true, nullptr, fm.doubles.blk_idx, true, O_mse, fm.doubles.off_w,
                                        fm.doubles.off_b);
          if (fm.d2_in == fm.d2_out) {
            axpy_vec_sp_kernel<T><<<static_cast<unsigned int>((rows2 * fm.d2_in + 255) / 256), 256, 0, ctx.stream()>>>(
                kInvSqrt2, dh2, dh2_prev, rows2 * fm.d2_in);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
        dh1 = dh1_prev;
        dh2 = dh2_prev;
      }
    }

    accum_weighted_complex_grad_kernel<T><<<static_cast<unsigned int>((P + 255) / 256), 256, 0, ctx.stream()>>>(
        O_mse, DeviceMatrixView<T>{}, nullptr, nullptr, d_grad_params_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  return total_loss;
}

// =============================================================================
// `GpuWavefunction<T>` Base Interface Overrides
// =============================================================================

template <typename T>
void GpuSpinorWavefunction<T>::eval_log_psi_batch(CudaContext& ctx,
                                                  std::size_t B,
                                                  const T* d_R,
                                                  T* d_sign,
                                                  T* d_log_abs) const {
  if (B == 0)
    return;
  ensure_default_spins(ctx, B);
  if constexpr (std::is_same_v<T, double>) {
    eval_log_psi_with_spins_fp64_batch(ctx, B, d_R, d_spins_.data(), d_sign, d_log_abs);
  } else {
    DeviceArenaScope scope(ctx.arena());
    double* d_ph = (d_sign != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
    double* d_la = (d_log_abs != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
    eval_log_psi_with_spins_fp64_batch(ctx, B, d_R, d_spins_.data(), d_ph, d_la);
    const unsigned int blk = static_cast<unsigned int>((B + 255) / 256);
    if (d_sign != nullptr) {
      cast_arr_sp_kernel<double, T><<<blk, 256, 0, ctx.stream()>>>(d_ph, d_sign, B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (d_log_abs != nullptr) {
      cast_arr_sp_kernel<double, T><<<blk, 256, 0, ctx.stream()>>>(d_la, d_log_abs, B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_jet_batch(CudaContext& ctx,
                                              std::size_t B,
                                              const T* d_R,
                                              T* d_sign,
                                              T* d_log_abs,
                                              T* d_grad_r,
                                              T* d_lap_r,
                                              const T* d_metric_chol_LT) const {
  if (B == 0)
    return;
  ensure_default_spins(ctx, B);
  const std::size_t D = 3 * system().num_electrons();
  if constexpr (std::is_same_v<T, double>) {
    eval_jet_with_spins_fp64_batch(ctx, B, d_R, d_spins_.data(), d_sign, d_log_abs, d_grad_r, nullptr, d_lap_r, nullptr,
                                   d_metric_chol_LT);
  } else {
    DeviceArenaScope scope(ctx.arena());
    double* d_ph = (d_sign != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
    double* d_la = (d_log_abs != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
    double* d_gr = (d_grad_r != nullptr) ? ctx.arena().alloc<double>(B * D) : nullptr;
    double* d_lr = (d_lap_r != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
    eval_jet_with_spins_fp64_batch(ctx, B, d_R, d_spins_.data(), d_ph, d_la, d_gr, nullptr, d_lr, nullptr,
                                   d_metric_chol_LT);
    const unsigned int b_blk = static_cast<unsigned int>((B + 255) / 256);
    if (d_sign != nullptr) {
      cast_arr_sp_kernel<double, T><<<b_blk, 256, 0, ctx.stream()>>>(d_ph, d_sign, B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (d_log_abs != nullptr) {
      cast_arr_sp_kernel<double, T><<<b_blk, 256, 0, ctx.stream()>>>(d_la, d_log_abs, B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (d_lap_r != nullptr) {
      cast_arr_sp_kernel<double, T><<<b_blk, 256, 0, ctx.stream()>>>(d_lr, d_lap_r, B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (d_grad_r != nullptr) {
      cast_arr_sp_kernel<double, T>
          <<<static_cast<unsigned int>((B * D + 255) / 256), 256, 0, ctx.stream()>>>(d_gr, d_grad_r, B * D);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

template <typename T>
void GpuSpinorWavefunction<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          const T* d_walker_weights,
                                                          T* d_grad_params_out,
                                                          DeviceMatrixView<T> d_spring_O_out,
                                                          DeviceKfacStats<T>* kfac_stats,
                                                          T* d_sign_out,
                                                          T* d_log_abs_out) const {
  if (B == 0)
    return;
  ensure_default_spins(ctx, B);
  DeviceArenaScope scope(ctx.arena());
  double* d_wr = nullptr;
  if (d_walker_weights != nullptr) {
    if constexpr (std::is_same_v<T, double>) {
      d_wr = const_cast<double*>(d_walker_weights);
    } else {
      d_wr = ctx.arena().alloc<double>(B);
      cast_arr_sp_kernel<T, double>
          <<<static_cast<unsigned int>((B + 255) / 256), 256, 0, ctx.stream()>>>(d_walker_weights, d_wr, B);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
  double* d_ph = (d_sign_out != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
  double* d_la = (d_log_abs_out != nullptr) ? ctx.arena().alloc<double>(B) : nullptr;
  eval_param_grad_complex_batch(ctx, B, d_R, d_spins_.data(), d_wr, nullptr, d_grad_params_out, d_spring_O_out,
                                DeviceMatrixView<T>{}, kfac_stats, d_ph, d_la);
  const unsigned int blk = static_cast<unsigned int>((B + 255) / 256);
  if (d_sign_out != nullptr) {
    cast_arr_sp_kernel<double, T><<<blk, 256, 0, ctx.stream()>>>(d_ph, d_sign_out, B);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (d_log_abs_out != nullptr) {
    cast_arr_sp_kernel<double, T><<<blk, 256, 0, ctx.stream()>>>(d_la, d_log_abs_out, B);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
double GpuSpinorWavefunction<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                              std::size_t B,
                                                              const T* d_R,
                                                              const T* d_target_alpha,
                                                              const T* d_target_beta,
                                                              T* d_grad_params_out) const {
  if (B == 0)
    return 0.0;
  ensure_default_spins(ctx, B);
  const std::size_t nn = system().num_electrons() * system().num_electrons();
  DeviceArenaScope scope(ctx.arena());
  double* d_tr = ctx.arena().alloc<double>(B * nn);
  double* d_ti = ctx.arena().alloc<double>(B * nn);
  if (d_target_alpha != nullptr) {
    cast_arr_sp_kernel<T, double>
        <<<static_cast<unsigned int>((B * nn + 255) / 256), 256, 0, ctx.stream()>>>(d_target_alpha, d_tr, B * nn);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_tr, 0, B * nn * sizeof(double), ctx.stream()));
  }
  if (d_target_beta != nullptr) {
    cast_arr_sp_kernel<T, double>
        <<<static_cast<unsigned int>((B * nn + 255) / 256), 256, 0, ctx.stream()>>>(d_target_beta, d_ti, B * nn);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_ti, 0, B * nn * sizeof(double), ctx.stream()));
  }
  return eval_ghf_orbitals_mse_grad_batch(ctx, B, d_R, d_spins_.data(), d_tr, d_ti, d_grad_params_out);
}

template class GpuNuclearSingularityWavefunction<float>;
template class GpuNuclearSingularityWavefunction<double>;

template class GpuSpinorWavefunction<float>;
template class GpuSpinorWavefunction<double>;

}  // namespace ferminet::cuda
