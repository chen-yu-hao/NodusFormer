#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

enum class JastrowKind {
  kNone,
  kSimpleEE,
  kSpatialEE,
};

struct JastrowSpec {
  JastrowKind kind = JastrowKind::kNone;
  std::size_t n_alpha = 0;
  std::size_t n_beta = 0;
  std::size_t nelec = 0;
  bool pbc_enabled = false;
  double spatial_cusp = 0.5;  ///< Isotropic e-e cusp for `kSpatialEE` (`1/(ndim-1) = 0.5` in 3D, or `3/8`)
  std::array<double, 9> inv_lattice{1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::array<double, 9> metric{1, 0, 0, 0, 1, 0, 0, 0, 1};

  // Parameter offsets in flat `theta` (`ee_anti` then `ee_par` for `kSimpleEE`; `ee_iso` for `kSpatialEE`):
  std::size_t off_ee_anti = 0;
  std::size_t off_ee_par = 0;
  std::size_t off_ee_iso = 0;
  std::size_t block_idx_ee_anti = 0;
  std::size_t block_idx_ee_par = 0;
  std::size_t block_idx_ee_iso = 0;

  static JastrowSpec build(const SystemSpec& sys,
                           JastrowKind kind,
                           std::size_t& cur_offset,
                           std::vector<ParamBlockMeta>& blocks,
                           std::vector<double>& init_theta,
                           double spatial_cusp = 0.5);
};

/// Evaluate total scalar Jastrow exponent `J(R)` (sum over `0 <= i < j < N_e` of `-(c * alpha^2)/(alpha + r_ij)`).
double eval_jastrow_primal(const JastrowSpec& spec,
                           const double* theta,
                           const RawCoordFeatures& raw) noexcept;

/// Exact `O(N_e)` single-electron Jastrow difference `J(R') - J(R)` when electron `elec_idx` moves
/// from `r_e_old` to `r_e_new`.
double eval_jastrow_single_electron_delta(const JastrowSpec& spec,
                                          const double* theta,
                                          const double* r_e_new,
                                          const double* r_e_old,
                                          core::ConstMatrixView R_base_ne3,
                                          std::size_t elec_idx) noexcept;

/// Analytical Forward-Laplacian of `J(R)` (supporting both OBC & PBC, and both Euclidean & `metric_chol_LT`):
/// accumulates `nabla_R J` into `grad_out[0..3*N_e-1]` (if non-null) and returns `(J(R), Delta_R J(R))`.
std::pair<double, double> eval_jastrow_jet_accum(const JastrowSpec& spec,
                                                 const double* theta,
                                                 core::ConstMatrixView R_ne3,
                                                 const double* metric_chol_LT,
                                                 double* grad_accum_out,
                                                 core::Arena& arena);

/// Reverse-mode parameter VJP of `J(R)`:
/// accumulates `d_log_abs * dJ/d(ee_anti)` and `d_log_abs * dJ/d(ee_par)` into `dtheta_re` (if non-null),
/// and reports unit-seed diagonal Fisher sensitivities to `kfac_acc` (if non-null).
void eval_jastrow_vjp(const JastrowSpec& spec,
                      const double* theta,
                      const RawCoordFeatures& raw,
                      double d_log_abs,
                      double* dtheta_re,
                      KfacBlockAccumulator* kfac_acc) noexcept;

}  // namespace ferminet::net
