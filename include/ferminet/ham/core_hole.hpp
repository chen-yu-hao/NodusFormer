#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Estimator kind for the non-local core-hole projector
/// `\hat{N}_\chi = \sum_{j \in \sigma} |\chi\rangle\langle\chi|_j`.
enum class CoreHoleEstimatorKind {
  kQuadrature = 0,  ///< Gauss-Laguerre radial (alpha=2) x SO(3)-rotated spherical design
  kImportance = 1,  ///< Unbiased Monte Carlo importance sampling from fitted Gaussian mixture
  kStratified = 2,  ///< Unbiased stratified radial inverse-CDF x SO(3)-rotated spherical design
};

CoreHoleEstimatorKind parse_core_hole_estimator(const std::string& name);
const char* core_hole_estimator_name(CoreHoleEstimatorKind kind) noexcept;

/// Isotropic 3D Gaussian mixture proposal centered on target atom A:
///   q(A + u) = sum_m w_m (2 pi sigma_m^2)^{-3/2} exp(-|u|^2 / (2 sigma_m^2)).
struct GaussianMixtureProposalSpec {
  std::array<double, 3> center{0.0, 0.0, 0.0};
  std::vector<double> weights;  ///< `[K]` positive weights summing to 1
  std::vector<double> sigmas;   ///< `[K]` positive standard deviations (Bohr)

  bool empty() const noexcept { return weights.empty(); }
  std::size_t num_components() const noexcept { return weights.size(); }

  void validate() const;

  /// Evaluate `log q(A + u)` where `u = r - A`.
  double log_density(const double u[3]) const noexcept;

  /// Evaluate `q(A + u)` as a function of radius `r = |u|`.
  double density_r(double r) const noexcept;

  /// Radial CDF `P(|u| < r)` for `u ~ q`.
  double radial_cdf(double r) const noexcept;

  /// Inverse radial CDF `F^{-1}(u)` via bisection (`u in (0, 1)`).
  double radial_inverse_cdf(double u, int iterations = 48) const noexcept;

  /// Sample a single 3D displacement `u ~ q` (relative to `center`).
  void sample_u(core::PCG64& rng, double u_out[3]) const noexcept;
};

/// Real localized core orbital `\chi(r) = \sum_\mu c_\mu \phi_\mu(r)` expanded in a GTO `AOBasis`.
struct CoreOrbitalSpec {
  AOBasis basis{};
  std::vector<double> coeff;                    ///< `[N_AO]` normalized AO coefficients (`c^T S c = 1`)
  std::size_t atom_index = 0;                   ///< Target atom index `A` in `SystemSpec::atoms`
  std::array<double, 3> center{0.0, 0.0, 0.0};  ///< Target atom coordinates in Bohr
  double mean_r = 0.0;                          ///< Optional precomputed `<r>_\chi` (`<= 0` -> auto-computed)
  double mean_r2 = 0.0;                         ///< Optional precomputed `<r^2>_\chi`
  GaussianMixtureProposalSpec proposal{};       ///< Optional precomputed IS/stratified proposal

  bool enabled() const noexcept { return !coeff.empty() && basis.num_ao() > 0; }

  /// Validate basis/coeff consistency and finite parameters; throws `std::invalid_argument` on error.
  void validate(bool check_norm = false) const;

  /// Evaluate `\chi(r)` at a single 3D point `r[0..2]` (Bohr).
  double eval_point(const double r[3]) const noexcept;

  /// Evaluate `\chi(r_n)` across `N_pts = pts_n_x_3.rows()` points (`cols == 3`).
  void eval_batch(core::ConstMatrixView pts_n_x_3, double* chi_out) const noexcept;

  /// Smallest Gaussian exponent among shells with significant weight (`> rel_threshold * max|c|`).
  double min_exponent(double rel_threshold = 1e-3) const noexcept;

  /// Spherical average of `|\chi|^power` on the given radii using a Fibonacci sphere.
  std::vector<double> radial_profile(double power,
                                     const std::vector<double>& radii,
                                     int num_directions = 302) const;

  /// Compute `(<r>, <r^2>)` of `|\chi|^2` about `center` (exact parity with `core_hole.py`).
  std::pair<double, double> compute_radial_moments() const;

  /// Fit an isotropic Gaussian mixture proposal `q ~ <|\chi|^power>_angles` via Lawson-Hanson NNLS
  /// plus a broad safety component guaranteeing finite importance-sampling variance.
  GaussianMixtureProposalSpec fit_proposal(double power = 2.0,
                                           int num_components = 6,
                                           double broad_weight = 0.05) const;
};

/// Runtime options for `CoreHoleProjector` and `GpuCoreHoleProjector<T>`.
struct CoreHoleOptions {
  int hole_spin = 1;                       ///< Spin channel of core hole (`0 = alpha`, `1 = beta`)
  int num_electrons = 3;                   ///< Top-`k` hole-channel electrons closest to atom `A`
  CoreHoleEstimatorKind estimator = CoreHoleEstimatorKind::kQuadrature;
  int num_samples = 16;                    ///< `M` r' samples per evaluated electron (`importance`)
  bool antithetic = true;                  ///< Symmetric pairs `(A + u, A - u)` (`importance`, even `M`)
  int num_radial = 4;                      ///< Radial nodes / strata (`quadrature`, `stratified`)
  int num_angular = 6;                     ///< Spherical design size (`6` octahedral or `12` icosahedral)
  double quadrature_scale = 2.0;           ///< `\beta = quadrature_scale * 1.5 / <r>_\chi`
  int sample_electrons = 1;                ///< `0` (sum top-`k`) or `1` (unbiased Horvitz-Thompson 1-electron)
  double ht_eps = 0.01;                    ///< Defensive uniform mixture floor in `[0, 1]` for HT sampling
  double proposal_power = 2.0;             ///< Proposal fit exponent `q ~ <|\chi|^p>`
  int proposal_components = 6;             ///< Number of NNLS components (excluding broad safety tail)
  double proposal_broad_weight = 0.05;     ///< Weight of broad tail component
  double log_ratio_clip = 50.0;            ///< Clamp `ln|Psi(R')| - ln|Psi(R)|` (`<= 0` disables)

  void validate() const;
};

/// Linear penalty ramp schedule:
///   `lam(t) = lam0 + (lam - lam0) * clamp(t / ramp_steps, 0, 1)`, with `lam0 = min(lam_init, lam)`.
/// Clamping `lam0 <= lam` ensures a `lam = 0` collapse-control run stays strictly at `0`.
class LambdaSchedule {
 public:
  LambdaSchedule(double lam = 0.0, int ramp_steps = 0, double lam_init = 0.0) noexcept
      : lam_(lam),
        lam_init_(lam_init < lam ? lam_init : lam),
        ramp_steps_(ramp_steps > 0 ? ramp_steps : 0) {}

  bool dynamic() const noexcept { return ramp_steps_ > 0; }
  double lam() const noexcept { return lam_; }
  double lam_init() const noexcept { return lam_init_; }
  int ramp_steps() const noexcept { return ramp_steps_; }

  double value(std::int64_t step) const noexcept {
    if (ramp_steps_ <= 0) return lam_;
    if (step <= 0) return lam_init_;
    if (step >= static_cast<std::int64_t>(ramp_steps_)) return lam_;
    const double frac = static_cast<double>(step) / static_cast<double>(ramp_steps_);
    return lam_init_ + (lam_ - lam_init_) * frac;
  }

 private:
  double lam_ = 0.0;
  double lam_init_ = 0.0;
  int ramp_steps_ = 0;
};

/// Per-walker core-hole projector evaluation output.
struct CoreHoleWalkerResult {
  std::complex<double> n_local{0.0, 0.0};
  double max_chi_excl = 0.0;
};

/// Batch-reduced core-hole telemetry matching `core_hole.TRAIN_SCHEMA`.
struct CoreHoleBatchSummary {
  double e_h = 0.0;
  double n_chi = 0.0;
  double var_e_h = 0.0;
  double var_lam_n = 0.0;
  double max_chi_excl = 0.0;
  double lam = 0.0;
};

// =============================================================================
// Mathematical Primitives & Exact Analytical Helpers
// =============================================================================

/// Exact analytical AO overlap matrix `S_{\mu\nu} = \int \phi_\mu(r) \phi_\nu(r) d^3r` (`[N_AO, N_AO]`)
/// via McMurchie-Davidson Hermite expansion, supporting spherical and Cartesian GTOs up to `l <= 6`.
core::Tensor<double> compute_ao_overlap(const AOBasis& basis);

/// Compute `c^T S c` for a GTO orbital in `basis`.
double compute_orbital_norm(const AOBasis& basis, const std::vector<double>& coeff);

/// Exact generalized Gauss-Laguerre quadrature nodes `x_i > 0` and weights `w_i > 0` for
/// `\int_0^\infty x^\alpha e^{-x} f(x) dx \approx \sum_i w_i f(x_i)` via Golub-Welsch (`dsyevd`).
void gauss_laguerre_roots(int n, double alpha, std::vector<double>& x_out, std::vector<double>& w_out);

/// Canonical spherical design points on `S^2` (`num_angular` in `{6, 12}`):
///   - `6`:  octahedral 3-design `{+-x, +-y, +-z}` (exact for `l <= 3`),
///   - `12`: icosahedral 5-design (exact for `l <= 5`).
/// Output has length `3 * num_angular` (row-major `[num_angular, 3]`).
void spherical_design_points(int num_angular, std::vector<double>& pts_xyz_out);

/// Horvitz-Thompson single-electron selection probabilities:
///   `p_j = (1 - ht_eps) * |chi_j| / Z + ht_eps / k`, with uniform `1/k` fallback when `Z == 0`.
void ht_electron_probs(const double* chi_sel,
                       int k,
                       double ht_eps,
                       double* probs_out,
                       double& z_sum_out) noexcept;

/// Horvitz-Thompson single-electron weight `chi_J / p_J` with exact algebraic cancellation
/// (`sign(chi_J) * Z`) when `ht_eps == 0` and zero-division guards.
double ht_electron_weight(const double* chi_sel,
                          const double* probs,
                          double z_sum,
                          int j_idx,
                          double ht_eps) noexcept;

/// Reduce per-walker `(e_h, n_chi, max_chi_excl)` arrays into summary statistics.
CoreHoleBatchSummary summarize_core_hole_diagnostics(const double* e_h,
                                                     const double* n_chi,
                                                     const double* max_excl,
                                                     std::size_t n,
                                                     double lam) noexcept;

/// Build a standalone C++ STO-3G localized 1s core orbital on `atom_index` via the built-in
/// UHF solver (useful for pure C++ CLI runs and unit tests without Python/PySCF).
CoreOrbitalSpec build_sto3g_core_orbital(const SystemSpec& sys,
                                         std::size_t atom_index,
                                         int hole_spin = 1);

/// Exact analytical `N_L(R) = s^T A^{-1} chi(R)` for a single-determinant `ScfSpec`
/// (`s_i = <chi | phi_i>` computed analytically via `compute_ao_overlap` unless `overlap_s_vec` is supplied).
double eval_determinant_exact_n_local(const ScfSpec& scf,
                                      const CoreOrbitalSpec& chi,
                                      core::ConstMatrixView R,
                                      int hole_spin = 1,
                                      const double* overlap_s_vec = nullptr);

// =============================================================================
// CPU C++17 Core-Hole Projector Evaluator (`CoreHoleProjector`)
// =============================================================================

/// Evaluates the local core-hole projector estimator
///   `N_L(R) = \sum_{j \in top-k(\sigma)} \chi(r_j) \int \chi(r') [\Psi(R_{j \to r'}) / \Psi(R)] d^3r'`
/// (with optional unbiased Horvitz-Thompson single-electron sampling) on CPU with OpenMP batching.
class CoreHoleProjector {
 public:
  CoreHoleProjector(const SystemSpec& sys, CoreOrbitalSpec orbital, CoreHoleOptions opts = {});

  const SystemSpec& system() const noexcept { return sys_; }
  const CoreOrbitalSpec& orbital() const noexcept { return orbital_; }
  const CoreHoleOptions& options() const noexcept { return opts_; }

  int spin_offset() const noexcept { return spin_offset_; }
  int n_spin() const noexcept { return n_spin_; }
  int k_electrons() const noexcept { return k_; }
  int n_eval_electrons() const noexcept { return n_eval_e_; }
  int n_points_per_electron() const noexcept { return n_pts_; }
  double quadrature_beta() const noexcept { return quad_beta_; }

  const std::vector<double>& rad_r() const noexcept { return rad_r_; }
  const std::vector<double>& rad_w() const noexcept { return rad_w_; }
  const std::vector<double>& ang_pts() const noexcept { return ang_pts_; }
  const GaussianMixtureProposalSpec& proposal() const noexcept { return proposal_; }

  /// Evaluate `(N_L(R), max_chi_excl)` for a single walker `R` (`[N_e, 3]`).
  /// - `denom_psi`: optional precomputed `Psi(R)` (avoids a redundant forward call!).
  /// - `fixed_so3_rotations`: optional `[n_eval_e * num_radial, 9]` deterministic SO(3) matrices
  ///   (for bit-exact CPU-vs-GPU / reference verification in `quadrature` mode).
  CoreHoleWalkerResult eval_walker(const Wavefunction& wf,
                                   core::ConstMatrixView R,
                                   core::PCG64& rng,
                                   core::Arena& arena,
                                   const PsiVal* denom_psi = nullptr,
                                   const double* fixed_so3_rotations = nullptr) const;

  /// OpenMP-parallel batch evaluation over `B = positions_b_x_d.rows()` walkers (`cols == 3 * N_e`).
  void eval_batch(const Wavefunction& wf,
                  core::ConstMatrixView positions_b_x_d,
                  std::uint64_t base_seed,
                  std::uint64_t step,
                  double* n_re_out,
                  double* n_im_out = nullptr,
                  double* max_excl_out = nullptr,
                  const PsiVal* denom_psi = nullptr,
                  const double* fixed_so3_rotations = nullptr,
                  core::ThreadArenaPool& pool = core::global_arena_pool(),
                  int num_threads = 0) const;

 private:
  SystemSpec sys_{};
  CoreOrbitalSpec orbital_{};
  CoreHoleOptions opts_{};

  int spin_offset_ = 0;
  int n_spin_ = 0;
  int k_ = 0;
  int n_eval_e_ = 0;
  int n_pts_ = 0;
  double quad_beta_ = 0.0;

  std::vector<double> rad_r_;   ///< `[num_radial]` (quadrature)
  std::vector<double> rad_w_;   ///< `[num_radial]` (quadrature: `w_x * exp(x) / beta^3 * 4*pi / n_ang`)
  std::vector<double> ang_pts_; ///< `[3 * num_angular]` (quadrature / stratified)
  GaussianMixtureProposalSpec proposal_{};
};

}  // namespace ferminet::ham
