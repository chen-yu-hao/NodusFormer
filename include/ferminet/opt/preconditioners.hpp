#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::opt {

enum class WeightDecayMode {
  None,
  Decoupled,           ///< Standard AdamW-style `w_wd = mask * theta`
  Nullspace,           ///< Projected onto instantaneous QGT nullspace (`spring.py` default)
  NullspaceAnchor,     ///< Projected nullspace decay toward `theta_anchor` (`theta - theta_0`)
  NullspaceSpherical,  ///< 1-step cubic Newton-Schulz sphere-tangent isotropy in QGT nullspace
};

enum class TrustRegionMetric {
  None,
  FubiniStudy,        ///< `max(||O_bar phi||^2, phi^T D phi)` (`spring.py` default)
  DampedFubiniStudy,  ///< `||O_bar phi||^2 + phi^T D phi`
  FubiniStudyPure,    ///< `||O_bar phi||^2`
  Precond,            ///< `phi^T D phi`
  Euclidean,          ///< `||phi||_2^2`
  Feff,               ///< `(1-alpha) v^T K v + alpha ||O_bar_r v||^2 + gamma ||M_r^T v||^2` (`kspring`)
  HybridKl,           ///< `(1-alpha) ||u||^2 + alpha ||A_r u||^2` (`ekspring` default)
  SubspaceKl,         ///< `||A_r u||^2` (`ekspring`)
  EkfacKl,            ///< `||u||^2` (`ekspring`)
};

enum class SolverType {
  Cholesky,  ///< `dpotrf` + Schur-complement pivot guard `L_ii >= 0.5 * sqrt(lam)` + `eigh` fallback
  Eigh,      ///< Direct symmetric eigendecomposition `dsyevd` with PSD clamp `max(sigma, 0) + lam`
};

/// Construct structural weight-decay mask `mask[0..P-1]` in `{0.0, 1.0}` (`preconditioners.py:126-168`):
/// `1.0` iff `block.weight_decay == true` (or `shape.size() >= 2` and path excludes `envelope`/`jastrow`),
/// strictly `0.0` on biases (`bias_offset .. bias_offset + out_dim`), 1D norms, envelopes, and Jastrows.
std::vector<double> build_weight_decay_mask(const std::vector<ParamBlockMeta>& blocks,
                                            std::size_t num_params);

/// Build flat parameter-to-block-index map `ids[0..P-1]` in `0 .. blocks.size()`
/// (`blocks.size()` denotes any uncovered parameters), matching `KfacCurvatureEstimator` ownership.
std::vector<std::uint32_t> build_param_block_ids(const std::vector<ParamBlockMeta>& blocks,
                                                 std::size_t num_params);

/// Compute 1-step cubic Newton-Schulz constant-Frobenius-norm sphere-tangent isotropy target
/// `g_sph_out[0..P-1]` (`preconditioners.py:171-234`).
/// Guarantees `<g_sph(W), W>_F == 0` identically on every 2D+ active weight matrix!
void build_spherical_isotropy_target(const double* params,
                                     const std::vector<ParamBlockMeta>& blocks,
                                     std::size_t num_params,
                                     double* g_sph_out,
                                     core::Arena* scratch = nullptr);

/// Diagonal Fisher EMA preconditioner configuration (`preconditioners.py:236-353`).
struct DiagPrecondConfig {
  double beta = 0.25;          ///< `precond_power` (`0.0` -> exact identity `D = I`)
  double ema_decay = 0.95;     ///< `precond_ema_decay`
  double eps = 1.0e-8;         ///< `precond_eps`
  bool per_leaf_rms = false;   ///< `precond_per_leaf`: pool `f_hat` per parameter block
  bool normalize = true;       ///< `precond_normalize`: enforce `mean(D) == 1.0`
};

/// Computed diagonal preconditioner vectors `D`, `D^{-1}`, and `D^{-1/2}`.
struct DiagPrecondVectors {
  std::vector<double> d;
  std::vector<double> d_inv;
  std::vector<double> d_inv_sqrt;
  std::vector<double> f_eff_scratch;  ///< Reusable scratch to avoid `[P]` heap alloc per step
};

/// Update running diagonal Fisher EMA `ema_state[0..P-1]` with batch diagonal Fisher `batch_diag[0..P-1]`
/// at 0-indexed `step`, writing `(D, D^{-1}, D^{-1/2})` into reusable `out` (`preconditioners.py:236-353`).
void update_and_compute_diag_preconditioner_into(
    const DiagPrecondConfig& cfg,
    std::int64_t step,
    const double* batch_diag,
    double* ema_state,
    std::size_t num_params,
    DiagPrecondVectors& out,
    const std::vector<ParamBlockMeta>* blocks = nullptr);

/// Value-returning convenience wrapper around `update_and_compute_diag_preconditioner_into`.
DiagPrecondVectors update_and_compute_diag_preconditioner(
    const DiagPrecondConfig& cfg,
    std::int64_t step,
    const double* batch_diag,
    double* ema_state,
    std::size_t num_params,
    const std::vector<ParamBlockMeta>* blocks = nullptr);

/// Reusable SPD factorization of `G_sym + lambda * I` (`preconditioners.py:498-644`).
struct SpdFactor {
  std::size_t n = 0;
  double lambda_safe = 1.0e-30;
  bool used_cholesky = true;
  core::Tensor<double> chol_lower;  ///< `[n, n]` lower-triangular Cholesky factor `L` when `used_cholesky`
  core::Tensor<double> eigvecs;     ///< `[n, n]` orthonormal columns `V` when `!used_cholesky`
  std::vector<double> inv_eigs;     ///< `[n]` `1 / (max(sigma_i, 0) + lambda_safe)` when `!used_cholesky`
  std::vector<double> eig_scratch;  ///< Reusable scratch for fallback `eigh` / `solve_from_factor`
};

/// In-place factorization of `(0.5 * (G + G^T) + max(damping, 1e-30) * I)` into reusable `fac`
/// (zero `[n, n]` `mmap`/`munmap` and direct Fortran `dpotrf_` without `LAPACKE_ge_trans`!).
void factor_spd_system_into(core::ConstMatrixView G,
                            double damping,
                            SolverType solver,
                            SpdFactor& fac,
                            core::Arena* scratch = nullptr);

/// Factor `(0.5 * (G + G^T) + max(damping, 1e-30) * I)` with Schur-complement pivot guard
/// `L(i, i) >= 0.5 * sqrt(lambda_safe)` and automatic `dsyevd` PSD eigendecomposition fallback!
SpdFactor factor_spd_system(core::ConstMatrixView G,
                            double damping,
                            SolverType solver = SolverType::Cholesky,
                            core::Arena* scratch = nullptr);

/// Solve `(G_sym + lambda * I) x = rhs` from a pre-factored `SpdFactor` (`rhs` and `x` length `n`, may alias).
void solve_from_factor(const SpdFactor& factor, const double* rhs, double* x);

/// Solve `(G_sym + lambda * I) X = RHS` for `k` right-hand-side columns (`[n, k]` row-major, may alias).
void solve_multi_from_factor(const SpdFactor& factor,
                             core::ConstMatrixView rhs,
                             core::MatrixView<double> x);

/// Compute exact inverse trace `tr((G_sym + lambda * I)^{-1})` directly from `factor`
/// (`||L^{-1}||_F^2` for Cholesky, `sum inv_eigs` for Eigh).
double trace_inv_from_factor(const SpdFactor& factor);

/// Cancellation-free rank-1 (real) or rank-2 (complex) Sherman-Morrison-Woodbury cache for locking
/// the global log-norm gauge mode `gamma * M * M^T` (`rnc.py:151-352`).
struct GaugeLockCache {
  bool active = false;
  bool is_complex = false;
  std::size_t m_rows = 0;  ///< `B` (real) or `2*B` (complex)
  std::size_t p_cols = 0;  ///< `P`
  double damping = 1.0e-3;
  double gamma = 0.0;

  std::vector<double> mu_re;   ///< `[P]`
  std::vector<double> mu_im;   ///< `[P]` (complex only)
  std::vector<double> u_re;    ///< `[M]` `(G_c + lam I)^{-1} (O_tilde D^{-1/2} mu_re)`
  std::vector<double> u_im;    ///< `[M]` (complex only)
  std::vector<double> vg_re;   ///< `[P]` `D^{-1/2} * z_re`
  std::vector<double> vg_im;   ///< `[P]` `D^{-1/2} * z_im`

  double denom_real = 1.0;     ///< Real scalar capacitance `lam/gamma + lam ||u||^2 + ||z||^2`
  double c2x2[4]{1.0, 0.0, 0.0, 1.0};  ///< Complex 2x2 SPD capacitance `lam/gamma I_2 + lam U^T U + Z^T Z`
};

/// Build `GaugeLockCache` from preconditioned centered Jacobian `O_tilde` (`[M, P]`, or callbacks
/// `H = O_tilde * (D^{-1/2} M)` and `O_tilde^T * U` for streaming/Nyström!).
GaugeLockCache build_gauge_lock_cache_dense(core::ConstMatrixView O_tilde,
                                            const double* d_inv_sqrt,
                                            const double* mu_re,
                                            const double* mu_im,
                                            bool is_complex,
                                            double damping,
                                            double mean_score_weight,
                                            const SpdFactor& spd_factor);

/// Populate reusable `GaugeLockCache` from precomputed `U = (G_c + lam I)^{-1} (O_tilde M_tilde)` and
/// `OtU = O_tilde^T * U` with zero heap reallocations across steps!
void build_gauge_lock_cache_from_projections_into(std::size_t m_rows,
                                                  std::size_t p_cols,
                                                  const double* d_inv_sqrt,
                                                  const double* mu_re,
                                                  const double* mu_im,
                                                  const double* u_re,
                                                  const double* u_im,
                                                  const double* ot_u_re,
                                                  const double* ot_u_im,
                                                  bool is_complex,
                                                  double damping,
                                                  double mean_score_weight,
                                                  GaugeLockCache& cache);

/// Build `GaugeLockCache` from precomputed `H = O_tilde * M_tilde` (`[M]` or `[M, 2]`) and
/// `OtU = O_tilde^T * U` (used by `Streaming` and `Nystrom` Gram engines where `O_tilde` is not stored).
GaugeLockCache build_gauge_lock_cache_from_projections(std::size_t m_rows,
                                                       std::size_t p_cols,
                                                       const double* d_inv_sqrt,
                                                       const double* mu_re,
                                                       const double* mu_im,
                                                       const double* u_re,
                                                       const double* u_im,
                                                       const double* ot_u_re,
                                                       const double* ot_u_im,
                                                       bool is_complex,
                                                       double damping,
                                                       double mean_score_weight);

struct GaugeLockResult {
  double delta_o_scale_re = 0.0;  ///< `-lam * alpha_re` (`delta(O_bar x) = scale_re * u_re + scale_im * u_im`)
  double delta_o_scale_im = 0.0;
  double alpha_norm_sq = 0.0;     ///< `alpha_re^2 + alpha_im^2`
  double gamma_res_re = 0.0;      ///< `lam * alpha_re`
  double gamma_res_im = 0.0;      ///< `lam * alpha_im`
};

/// Apply rank-1/2 SMW gauge lock in-place on `x[0..P-1]`, optionally adding `delta(O_bar x)` into
/// `o_bar_x_inout[0..M-1]` (`rnc.py:255-315`).
GaugeLockResult apply_gauge_lock(const GaugeLockCache& cache,
                                 double* x_inout,
                                 double* o_bar_x_inout = nullptr,
                                 double b_gauge_re = 0.0,
                                 double b_gauge_im = 0.0) noexcept;

/// Compute dual-space trust-region scaling factor `trust_scale in (0, 1]` (`preconditioners.py:416-496`).
struct TrustRegionResult {
  double trust_scale = 1.0;
  double metric_norm_sq = 0.0;
  double step_norm = 0.0;
};

TrustRegionResult compute_trust_region_scale(double effective_lr,
                                             double norm_constraint,
                                             TrustRegionMetric metric,
                                             double fs_norm_sq,
                                             double precond_norm_sq,
                                             double param_norm_sq) noexcept;

}  // namespace ferminet::opt
