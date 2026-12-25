#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::vmc {

// =============================================================================
// 1. Gaussian-Basis Multi-Determinant Reference Wavefunction (`basis_anchor.py`)
// =============================================================================

/// Descending lexicographic Cartesian monomial powers `(i_x, i_y, i_z)` with `i_x + i_y + i_z == l`
/// (`length == (l + 1) * (l + 2) / 2`, matching PySCF / Libcint Cartesian shell ordering).
std::vector<std::array<int, 3>> cartesian_monomial_powers(int l);

/// Exact closed-form Cartesian-to-real-solid-harmonic transformation matrix `C^{(l)}`
/// of shape `[(l + 1)*(l + 2)/2, 2*l + 1]` matching PySCF spherical GTO convention
/// (`l = 0`: `[0]`, `l = 1`: `[+1, -1, 0]` = `(p_x, p_y, p_z)`, `l >= 2`: `[-l .. +l]`).
core::Tensor<double> real_solid_harmonic_cart_coeffs(int l);

/// Radial normalization factor `N_rad(l, alpha) = sqrt(2 * (2*alpha)^{l + 3/2} / Gamma(l + 3/2))`
/// such that `int |N_rad(l, alpha) * S_{lm}(r) * exp(-alpha * r^2)|^2 d^3r = 1`.
double gto_radial_norm(int l, double alpha) noexcept;

/// Input specification for a contracted Gaussian shell on atom `atom_idx`.
struct BasisShellSpec {
  int atom_idx = 0;
  int angular_momentum = 0;           ///< `l >= 0`
  std::vector<double> exponents;      ///< `[n_prim]` Gaussian exponents `alpha_p > 0`
  core::Tensor<double> contractions;  ///< `[n_prim, n_ctr]` primitive-normalized `_libcint_ctr_coeff` weights

  /// Build a `BasisShellSpec` with exact unit-normalized `_libcint_ctr_coeff` weights from raw
  /// contraction coefficients `raw_coeffs` (`[n_prim, n_ctr]`, or `[n_prim]` for 1 contraction).
  static BasisShellSpec from_raw_contractions(int atom_idx,
                                              int l,
                                              std::vector<double> exponents,
                                              core::ConstMatrixView raw_coeffs);

  static BasisShellSpec single_primitive(int atom_idx, int l, double exponent);
};

/// Deduplicated pure-algebraic Gaussian AO basis parameters (`basis_anchor.AOBasisParams`).
struct AOBasisParams {
  core::Tensor<double> atom_coords;      ///< `[n_atoms, 3]` in Bohr
  std::vector<int> uprim_atom;           ///< `[n_uprim]`
  std::vector<double> uprim_exp;         ///< `[n_uprim]`
  core::Tensor<double> rad_contraction;  ///< `[n_uprim, n_cshell]`
  std::vector<int> ix_arr;               ///< `[n_mono]`
  std::vector<int> iy_arr;               ///< `[n_mono]`
  std::vector<int> iz_arr;               ///< `[n_mono]`
  std::vector<int> ao_cshell;            ///< `[n_ao_cart]`
  std::vector<int> ao_atom;              ///< `[n_ao_cart]`
  std::vector<int> ao_mono;              ///< `[n_ao_cart]`
  core::Tensor<double> cart2ao;          ///< `[n_ao_cart, nao]`
  int l_max = 0;
  bool is_cart = false;
  std::size_t nao = 0;
  std::size_t n_ao_cart = 0;
};

AOBasisParams build_ao_params(const SystemSpec& sys, const std::vector<BasisShellSpec>& shells, bool is_cart = false);

/// Evaluate internal Cartesian shell functions (`[n_pts, n_ao_cart]`) at `coords` (`[n_pts, 3]`).
void eval_ao_raw_cart(const AOBasisParams& ao_params,
                      core::ConstMatrixView coords_n_x_3,
                      core::MatrixView<double> ao_cart_out);

/// Evaluate spherical or Cartesian GTO atomic orbitals (`[n_pts, nao]`) at `coords` (`[n_pts, 3]`).
void eval_ao(const AOBasisParams& ao_params,
             core::ConstMatrixView coords_n_x_3,
             core::MatrixView<double> ao_out,
             core::Arena* scratch = nullptr);

/// Generate all `C(n_orb, n_elec)` bitstrings in strictly ascending PySCF `cistring.make_strings` order.
std::vector<std::uint64_t> make_fci_strings(int n_orb, int n_elec);

/// Decode a CAS bitstring into strictly ascending spatial orbital indices `[0..n_core-1, n_core + p_1, ...]`.
std::vector<int> bitstring_to_sorted_orbitals(std::uint64_t bitstr, int n_core, int n_cas);

struct CanonicalDeterminants {
  std::vector<double> ci_coeffs;  ///< `[n_det]` pruned & normalized (`||c||_2 == 1`)
  core::Tensor<int> occ_alpha;    ///< `[n_det, n_alpha]` sorted spatial MO indices
  core::Tensor<int> occ_beta;     ///< `[n_det, n_beta]` sorted spatial MO indices
};

/// Canonicalize potentially unsorted determinant lists (`canonicalize_determinants` in `basis_anchor.py`):
/// sorts each occupation row, applies permutation parity `sgn(pi_alpha) * sgn(pi_beta)`, merges duplicates,
/// prunes `|c_d| <= prune_tol`, and optionally normalizes `||c||_2 = 1`.
CanonicalDeterminants canonicalize_determinants(const std::vector<double>& ci_coeffs,
                                                const std::vector<std::vector<int>>& occ_alpha_list,
                                                const std::vector<std::vector<int>>& occ_beta_list,
                                                int n_alpha,
                                                int n_beta,
                                                double prune_tol = 1.0e-12,
                                                bool normalize_ci = true);

/// Extract `CanonicalDeterminants` directly from a 2D PySCF FCI/CASCI matrix `ci_mat` (`[N_str_a, N_str_b]`).
CanonicalDeterminants determinants_from_ci_matrix(core::ConstMatrixView ci_mat,
                                                  int n_cas,
                                                  int n_elec_cas_a,
                                                  int n_elec_cas_b,
                                                  int n_core = 0,
                                                  double prune_tol = 1.0e-12,
                                                  bool normalize_ci = true);

/// Deduplicated multi-determinant reference wavefunction parameters (`basis_anchor.RefWavefunctionParams`).
struct RefWavefunctionParams {
  AOBasisParams ao_params;
  core::Tensor<double> cart_to_mo_alpha;  ///< `[n_ao_cart, n_used_alpha]`
  core::Tensor<double> cart_to_mo_beta;   ///< `[n_ao_cart, n_used_beta]`
  core::Tensor<int> uniq_occ_alpha;       ///< `[n_uniq_alpha, n_alpha]`
  core::Tensor<int> uniq_occ_beta;        ///< `[n_uniq_beta, n_beta]`
  std::vector<int> det_alpha_map;         ///< `[n_det]` -> `[0 .. n_uniq_alpha)`
  std::vector<int> det_beta_map;          ///< `[n_det]` -> `[0 .. n_uniq_beta)`
  std::vector<double> ci_signs;           ///< `[n_det]` in `{-1, +1}`
  std::vector<double> log_abs_ci;         ///< `[n_det]` `ln|c_d|`
  std::vector<double> abs_ci;             ///< `[n_det]` `|c_d|`
  double log_norm_const = 0.0;            ///< `-0.5 * (lgamma(n_a + 1) + lgamma(n_b + 1))`
  int n_alpha = 0;
  int n_beta = 0;
  std::size_t n_det = 0;
};

/// Build `RefWavefunctionParams` from AO basis, MO coefficient matrix (`[nao, nmo]` for RHF/ROHF/CAS,
/// or separate `mo_coeff_alpha`, `mo_coeff_beta` for UHF), and canonical determinants.
RefWavefunctionParams build_ref_params(const AOBasisParams& ao_params,
                                       core::ConstMatrixView mo_coeff_alpha,
                                       core::ConstMatrixView mo_coeff_beta,
                                       const CanonicalDeterminants& dets);

/// Evaluate normalized multi-determinant reference `(sign, ln|Phi(R)|)` at `R` (`[N_e, 3]`).
PsiVal eval_ref_phi(const RefWavefunctionParams& ref_params, core::ConstMatrixView R_ne_x_3, core::Arena& arena);

/// Full `Wavefunction` implementation wrapping `RefWavefunctionParams`, supporting `eval_log_psi`
/// AND exact analytical `C^infty` Forward-Laplacian `eval_jet` (via `core::jet::slater_slogdet_jet`
/// and `core::jet::logdet_matmul_jet`)!
class BasisAnchorWavefunction final : public Wavefunction {
 public:
  BasisAnchorWavefunction(SystemSpec sys, RefWavefunctionParams ref_params);

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return false; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_blocks_; }

  void get_params(double*) const override {}
  void set_params(const double*) override {}

  const RefWavefunctionParams& ref_params() const noexcept { return ref_; }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override;

  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* metric_chol_LT = nullptr) const override;

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_log_abs_out,
                         double* dtheta_phase_out,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc = nullptr) const override;

 private:
  SystemSpec sys_;
  RefWavefunctionParams ref_;
  std::vector<ParamBlockMeta> empty_blocks_;
};

// =============================================================================
// 2. Log-Domain Overlap, Multiplier, DPP & Guiding Estimators (`overlap_estimators.py`)
// =============================================================================

struct EstimateWithError {
  double value = 0.0;
  double std_err = std::numeric_limits<double>::infinity();
  double sign = 0.0;
  double log_abs = -std::numeric_limits<double>::infinity();
  double log_std_err = std::numeric_limits<double>::infinity();
  int n_blocks = 0;
  int block_size = 0;

  static EstimateWithError from_log_stats(double s, double la, double lse, int n_blk, int blk_sz) noexcept;
};

struct OverlapResult {
  EstimateWithError fidelity;
  EstimateWithError ratio_psi_chain;
  EstimateWithError ratio_phi_chain;
  double signed_overlap_proxy = 0.0;
};

struct MultiplierResult {
  EstimateWithError mu_squared;
  EstimateWithError factor_psi_chain;
  EstimateWithError factor_phi_chain;
  double mu_estimate = 0.0;
  double mu_std_err = std::numeric_limits<double>::infinity();
};

struct AnchorCache {
  core::Tensor<double> positions;   ///< `[n_cache, N_e, 3]`
  std::vector<double> signs;        ///< `[n_cache]`
  std::vector<double> log_abs_phi;  ///< `[n_cache]`
  double raw_tau_int = 1.0;
  double cached_tau_int = 1.0;
  double acceptance_rate = 1.0;
  std::string method = "dpp";
};

/// Overflow/underflow-safe signed log-mean-exp `(sign, log|mean(s_i * exp(la_i))|)`.
std::pair<double, double> signed_logmeanexp(const double* signs, const double* log_abs, std::size_t n) noexcept;

/// Flyvbjerg-Petersen dyadic blocking estimator in log domain (`blocking_estimate_log_domain`).
/// Pass `fixed_block_size > 0` for fixed block size, or `<= 0` for automatic plateau search.
EstimateWithError blocking_estimate_log_domain(const double* signs,
                                               const double* log_abs,
                                               std::size_t n,
                                               int fixed_block_size = 0,
                                               int min_blocks = 16);

/// Unbiased product `A * B` of two independent estimates with exact Goodman log-SE.
EstimateWithError product_of_independent_estimates(const EstimateWithError& est_a,
                                                   const EstimateWithError& est_b) noexcept;

/// Delta-method / jackknife ratio blocking in log domain for `E[Y] / E[X]` (`X > 0`).
EstimateWithError blocking_ratio_log_domain(const double* num_signs,
                                            const double* num_log_abs,
                                            const double* den_log_abs,
                                            std::size_t n,
                                            int n_blocks = 32);

/// Sample an offline `AnchorCache` from `|Phi(R)|^2` (`sample_anchor_cache` in `overlap_estimators.py`):
///   - `method == "auto"`: exact i.i.d. Hough-Krishnapur-Peres-Virag Projection DPP (`"dpp"`) when
///     `ref_params.n_det == 1`, or thinned RWMH (`"mcmc"`) when `n_det > 1`.
AnchorCache sample_anchor_cache(const SystemSpec& sys,
                                const RefWavefunctionParams& ref_params,
                                std::size_t n_cache,
                                std::uint64_t seed,
                                const std::string& method = "auto",
                                std::size_t n_walkers = 256,
                                int burn_in_steps = 300,
                                int thin_steps = 10,
                                double step_size = 0.45,
                                core::ThreadArenaPool& pool = core::global_arena_pool());

/// Sample `n_samples` thinned RWMH configurations (`[n_samples, N_e, ndim]`) from any `Wavefunction`.
/// Returns `(positions_n_x_ne_x_d, acceptance_rate)`.
std::pair<core::Tensor<double>, double> sample_wavefunction_chain(
    const Wavefunction& wf,
    std::size_t n_samples,
    core::ConstMatrixView init_walkers_w_x_d,
    std::uint64_t seed,
    int burn_in_steps = 200,
    int thin_steps = 5,
    double step_size = 0.4,
    core::ThreadArenaPool& pool = core::global_arena_pool());

/// Build an `AnchorCache` from any `Wavefunction` (e.g. frozen lower-state neural network).
AnchorCache sample_wavefunction_anchor_cache(const Wavefunction& wf,
                                             std::size_t n_cache,
                                             std::uint64_t seed,
                                             std::size_t n_walkers = 128,
                                             int burn_in_steps = 300,
                                             int thin_steps = 10,
                                             double step_size = 0.35,
                                             const std::string& method_label = "mcmc_frozen_nn",
                                             core::ThreadArenaPool& pool = core::global_arena_pool());

/// Guiding wavefunction `psi_g(R) = sqrt(|psi(R)|^2 + exp(log_w) * |Phi(R)|^2)` (`make_guiding_log_fn`).
class GuidingWavefunction final : public Wavefunction {
 public:
  GuidingWavefunction(const Wavefunction& psi_wf, const Wavefunction& phi_wf, double log_w = 0.0);

  const SystemSpec& system() const noexcept override { return psi_wf_.system(); }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_blocks_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override;

  JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&, const double*) const override;

  PsiVal eval_param_grad(core::ConstMatrixView, double*, double*, core::Arena&, KfacBlockAccumulator*) const override;

 private:
  const Wavefunction& psi_wf_;
  const Wavefunction& phi_wf_;
  double log_w_ = 0.0;
  std::vector<ParamBlockMeta> empty_blocks_;
};

/// Linear combination `Phi~(R) = sum_p coeffs[p] * basis_wfs[p](R)` evaluated purely in log domain
/// (`make_linear_combination_wf` in `overlap_estimators.py`, used for rotated Stiefel basis states).
class LinearCombinationWavefunction final : public Wavefunction {
 public:
  LinearCombinationWavefunction(std::vector<const Wavefunction*> basis_wfs, std::vector<double> coeffs);

  const SystemSpec& system() const noexcept override { return basis_wfs_.front()->system(); }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_blocks_; }
  void get_params(double*) const override {}
  void set_params(const double*) override {}

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override;

  JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&, const double*) const override;

  PsiVal eval_param_grad(core::ConstMatrixView, double*, double*, core::Arena&, KfacBlockAccumulator*) const override;

 private:
  std::vector<const Wavefunction*> basis_wfs_;
  std::vector<double> coeffs_;
  std::vector<ParamBlockMeta> empty_blocks_;
};

/// Unbiased scale-invariant two-chain fidelity `F = |<Phi|psi>|^2 / (<Phi|Phi><psi|psi>)`.
OverlapResult estimate_overlap_and_fidelity(const Wavefunction& psi_wf,
                                            const Wavefunction& phi_wf,
                                            core::ConstMatrixView samples_psi_n1_x_d,
                                            const AnchorCache& anchor_cache,
                                            int block_size_psi = 0,
                                            int block_size_phi = 0,
                                            core::ThreadArenaPool& pool = core::global_arena_pool());

/// Unbiased scale-invariant two-chain multiplier squared
/// `mu^2 = |<Phi | H - E_ref | psi>|^2 / (<Phi|Phi><psi|psi>)` using ONLY `E_L^psi`!
MultiplierResult estimate_multiplier_squared(const Wavefunction& psi_wf,
                                             const Wavefunction& phi_wf,
                                             const RealLocalEnergyFn& psi_local_energy_fn,
                                             core::ConstMatrixView samples_psi_n1_x_d,
                                             const AnchorCache& anchor_cache,
                                             double e_ref,
                                             std::uint64_t seed = 0,
                                             int block_size_psi = 0,
                                             int block_size_phi = 0,
                                             core::ThreadArenaPool& pool = core::global_arena_pool());

/// Compactly supported finite-variance guided fidelity estimator on two independent `rho_g` chains.
OverlapResult estimate_guided_overlap_and_fidelity(const Wavefunction& psi_wf,
                                                   const Wavefunction& phi_wf,
                                                   core::ConstMatrixView guide_samples_1_n_x_d,
                                                   core::ConstMatrixView guide_samples_2_n_x_d,
                                                   double log_w = 0.0,
                                                   int n_blocks = 32,
                                                   core::ThreadArenaPool& pool = core::global_arena_pool());

/// Compactly supported finite-variance guided `mu^2` estimator on two independent `rho_g` chains.
MultiplierResult estimate_guided_multiplier_squared(const Wavefunction& psi_wf,
                                                    const Wavefunction& phi_wf,
                                                    const RealLocalEnergyFn& psi_local_energy_fn,
                                                    core::ConstMatrixView guide_samples_1_n_x_d,
                                                    core::ConstMatrixView guide_samples_2_n_x_d,
                                                    double e_ref,
                                                    double log_w = 0.0,
                                                    std::uint64_t seed = 0,
                                                    int n_blocks = 32,
                                                    core::ThreadArenaPool& pool = core::global_arena_pool());

// =============================================================================
// 3. Basis-Anchored Excited-State VMC (`basis_anchored_vmc.py`)
// =============================================================================

struct AnchorSpec {
  std::string name;
  double penalty_lambda = 10.0;
  const Wavefunction* phi_wf = nullptr;
  AnchorCache cache;
  std::optional<double> ref_energy = std::nullopt;
  double anchor_fidelity_prior = 1.0;
};

// =============================================================================
// 3a. Point-Group Symmetry Constraints (`symmetry_constraints.py`)
// =============================================================================

enum class PointGroupOpKind {
  kMirror = 0,
  kInversion = 1,
  kRotation = 2,
  kImproperRotation = 3,
  kMatrix = 4,
};

struct PointGroupOpSpec {
  PointGroupOpKind kind = PointGroupOpKind::kMirror;
  double target = 1.0;                        ///< Target character `C_g` (typically `+1` or `-1`)
  std::array<double, 3> axis{0.0, 0.0, 1.0};  ///< Unit normal / rotation axis
  double angle = 0.0;                         ///< Rotation angle in radians (`kRotation` / `kImproperRotation`)
  std::string name;
  std::optional<std::array<double, 3>> origin;  ///< Optional per-op symmetry center in Bohr
  double weight = 1.0;                          ///< Multiplier on `omega_symm`
  double var_weight = 1.0;                      ///< Multiplier on `omega_symm_var`
  std::array<double, 9> matrix{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

  std::array<double, 9> orthogonal_matrix() const;
  std::array<double, 3> resolved_origin(const std::array<double, 3>& default_origin = {0.0, 0.0, 0.0}) const noexcept;

  static PointGroupOpSpec mirror(int axis_idx,
                                 double target,
                                 std::string name = "",
                                 double weight = 1.0,
                                 double var_weight = 1.0);
  static PointGroupOpSpec mirror_vec(const std::array<double, 3>& axis_vec,
                                     double target,
                                     std::string name = "",
                                     double weight = 1.0,
                                     double var_weight = 1.0);
  static PointGroupOpSpec inversion(double target,
                                    std::string name = "inversion",
                                    double weight = 1.0,
                                    double var_weight = 1.0);
  static PointGroupOpSpec rotation(int axis_idx,
                                   double angle_rad,
                                   double target,
                                   std::string name = "",
                                   double weight = 1.0,
                                   double var_weight = 1.0);
  static PointGroupOpSpec rotation_vec(const std::array<double, 3>& axis_vec,
                                       double angle_rad,
                                       double target,
                                       std::string name = "",
                                       double weight = 1.0,
                                       double var_weight = 1.0);
  static PointGroupOpSpec improper_rotation_vec(const std::array<double, 3>& axis_vec,
                                                double angle_rad,
                                                double target,
                                                std::string name = "",
                                                double weight = 1.0,
                                                double var_weight = 1.0);
};

struct PointGroupSymmetryConfig {
  std::vector<PointGroupOpSpec> ops;
  std::array<double, 3> origin{0.0, 0.0, 0.0};
  double omega_symm = 1.0;      ///< Base weight on `0.5 * (E[O_g] - C_g)^2`
  double omega_symm_var = 1.0;  ///< Base weight on `0.5 * E[(O_g - C_g)^2]`
  std::vector<double> per_op_omega_symm;
  std::vector<double> per_op_omega_symm_var;
  bool equalize_residuals = false;  ///< Dynamic `|E[O_g] - C_g| / max_j |E[O_j] - C_j|` scaling
  double clip_log_ratio = 10.0;     ///< Clamp `ln|psi(gR)| - ln|psi(R)|` to `[-c, +c]` (`<= 0` disables)
  double clip_symm_ratio = 5.0;     ///< Symmetric median `min(TV, 2 * P95)` clipping (`<= 0` disables)
  double clip_symm_abs_max = 0.0;   ///< Hard cap `|O_g| <= clip_symm_abs_max` (`<= 0` disables)
  bool clip_from_median = true;
  std::string point_group;
  std::string irrep;

  std::size_t n_ops() const noexcept { return ops.size(); }
  std::vector<double> resolved_mean_weights() const;
  std::vector<double> resolved_var_weights() const;
};

struct PointGroupOpDiagnostic {
  std::string name;
  double target = 1.0;
  double mean = 0.0;
  double std_err = 0.0;
  double abs_err = 0.0;
  double variance = 0.0;
  double target_msd = 0.0;
};

struct PointGroupSymmetryReport {
  std::string point_group;
  std::string irrep;
  double max_abs_err = 0.0;
  double max_target_msd = 0.0;
  std::vector<PointGroupOpDiagnostic> ops;
};

struct RydbergExtentStats {
  double mean_sum_r2 = 0.0;  ///< `<sum_i ||r_i - origin||^2>` in `a_0^2`
  double se_sum_r2 = 0.0;    ///< Blocking SE of `<sum_i r_i^2>`
  double mean_r_max = 0.0;   ///< `<max_i ||r_i - origin||>` in `a_0`
  double p95_r_max = 0.0;    ///< 95th percentile of `max_i ||r_i - origin||` in `a_0`
};

/// Charge-weighted nuclear centroid `(3,)` in Bohr (`(0,0,0)` when `sys.atoms.empty()`).
std::array<double, 3> nuclear_center_of_charge(const SystemSpec& sys) noexcept;

/// Verify bijective charge-matched nuclear invariance under all ops in `cfg` (`throws std::invalid_argument` on
/// mismatch).
std::vector<double> verify_nuclear_invariance(const SystemSpec& sys,
                                              const PointGroupSymmetryConfig& cfg,
                                              double tol = 1.0e-5);

/// Auto-detect symmetry axes/planes from molecular geometry and build verified `PointGroupSymmetryConfig`:
PointGroupSymmetryConfig build_c2v_symmetry(const SystemSpec& sys,
                                            const std::string& irrep,
                                            double omega_symm = 1.0,
                                            double omega_symm_var = 1.0,
                                            bool equalize_residuals = false,
                                            double tol = 1.0e-5);

/// Supports `D2h` irreps (`Ag, B1g, B2g, B3g, Au, B1u, B2u, B3u`) AND linear `D_inf_h` irreps
/// (`Sg+, Sg-, Su+, Su-, Dg, Du, Pg, Pu`, with optional spin/state prefix like `"1Sg+"`, `"B1Dg"`, `"A1Pu"`).
PointGroupSymmetryConfig build_d2h_symmetry(const SystemSpec& sys,
                                            const std::string& irrep,
                                            double omega_symm = 1.0,
                                            double omega_symm_var = 1.0,
                                            bool equalize_residuals = false,
                                            double tol = 1.0e-5);

PointGroupSymmetryConfig build_c3v_symmetry(const SystemSpec& sys,
                                            const std::string& irrep,
                                            double omega_symm = 1.0,
                                            double omega_symm_var = 1.0,
                                            bool equalize_residuals = false,
                                            double tol = 1.0e-5);

PointGroupSymmetryConfig build_cs_symmetry(const SystemSpec& sys,
                                           const std::string& irrep,
                                           double omega_symm = 1.0,
                                           double omega_symm_var = 1.0,
                                           bool equalize_residuals = false,
                                           double tol = 1.0e-5);

/// Evaluate Stage-3 blocking symmetry diagnostics on `[n_samples, D]` configurations.
PointGroupSymmetryReport evaluate_point_group_symmetry_diagnostics(
    const Wavefunction& wf,
    core::ConstMatrixView samples_n_x_d,
    const PointGroupSymmetryConfig& cfg,
    int n_blocks = 32,
    core::ThreadArenaPool& pool = core::global_arena_pool());

/// Evaluate Rydberg spatial extent statistics (`<sum r^2> +/- SE`, `P95(r_max)`) around charge centroid.
RydbergExtentStats evaluate_rydberg_extent_stats(const SystemSpec& sys, core::ConstMatrixView samples_n_x_d);

/// Clamp `SimpleEE` Jastrow parameters (`alpha_par`, `alpha_anti`) to `>= min_alpha` so `alpha + r` has no pole.
void clamp_jastrow_params_host(Wavefunction& wf, double min_alpha = 1.0e-2);

/// Stage-1 excited-state reference pretraining (`pretrain_to_reference_wf`):
/// aligns both nodal sign and amplitude of `wf` onto `target_cache` (`R_m ~ |Phi_k^ref|^2`) using
/// overflow-free `asinh(exp(d))` + Cauchy-Schwarz batch fidelity + learnable `log_c` with `Adam`,
/// Jastrow positivity clamping, and NaN-safe rollback.
/// Returns final mini-batch Cauchy-Schwarz fidelity in `[0, 1]`.
double pretrain_to_reference_wf(Wavefunction& wf,
                                const AnchorCache& target_cache,
                                std::uint64_t seed,
                                int iterations = 250,
                                std::size_t batch_size = 256,
                                double learning_rate = 3.0e-3,
                                core::ThreadArenaPool& pool = core::global_arena_pool(),
                                double max_grad_norm = 0.0);

struct BasisAnchoredLossConfig {
  std::size_t anchor_batch_size = 256;
  double clip_local_energy = 5.0;
  double clip_overlap = 5.0;
  bool clip_from_median = true;
  bool center_at_clipped_energy = true;
  std::optional<PointGroupSymmetryConfig> symmetry_config = std::nullopt;
};

struct BasisAnchoredAuxData {
  double loss = 0.0;  ///< `energy + penalty_loss + symm_loss`
  double energy = 0.0;
  double variance = 0.0;
  double clipped_energy = 0.0;
  double penalty_loss = 0.0;              ///< `sum_j lambda_j * fidelities[j]`
  std::vector<double> fidelities;         ///< `[k]`
  core::Tensor<double> local_energy;      ///< `[B]`
  core::Tensor<double> local_fidelities;  ///< `[B, k]`
  double symm_loss = 0.0;
  std::vector<double> symm_mean;           ///< `[n_symm]`
  std::vector<double> symm_err;            ///< `[n_symm]`
  std::vector<double> symm_var;            ///< `[n_symm]`
  std::vector<double> symm_target_msd;     ///< `[n_symm]`
  core::Tensor<double> local_symm_ratios;  ///< `[B, n_symm]`
};

/// Stage-2 log-domain scale-invariant Basis-Anchored VMC loss & single-pass custom-JVP evaluator
/// (`make_basis_anchored_loss` in `basis_anchored_vmc.py`), supporting `k >= 0` anchors and optional
/// point-group symmetry constraints (`n_symm >= 0`) with exact KFAC live-walker curvature registration.
/// Invariant to arbitrary global shifts `ln|psi_theta| -> ln|psi_theta| + C` (even `C = +220`)!
class BasisAnchorEvaluator {
 public:
  BasisAnchorEvaluator(RealLocalEnergyFn local_energy_fn,
                       std::vector<AnchorSpec> anchors,
                       BasisAnchoredLossConfig cfg = {});

  const std::vector<AnchorSpec>& anchors() const noexcept { return anchors_; }
  const BasisAnchoredLossConfig& config() const noexcept { return cfg_; }

  BasisAnchoredAuxData evaluate(const Wavefunction& wf,
                                core::ConstMatrixView walkers_b_x_d,
                                std::uint64_t base_seed,
                                std::uint64_t step_idx,
                                double* grad_params_out = nullptr,
                                KfacBlockAccumulator* kfac_acc = nullptr,
                                core::MatrixView<double> O_bar_out = {},
                                double* eps_bar_out = nullptr,
                                double* mu_O_out = nullptr,
                                const double* smc_weights = nullptr,
                                core::ThreadArenaPool& pool = core::global_arena_pool()) const;

 private:
  RealLocalEnergyFn local_energy_fn_;
  std::vector<AnchorSpec> anchors_;
  BasisAnchoredLossConfig cfg_;
};

/// Calibrate `log_w = ln(relative_weight) + 2 * median_pooled(ln|psi| - ln|Phi|)` (`calibrate_guiding_log_w`).
double calibrate_guiding_log_w(const Wavefunction& psi_wf,
                               const Wavefunction& phi_wf,
                               core::ConstMatrixView psi_walkers_b_x_d,
                               const AnchorCache& anchor_cache,
                               double relative_weight = 1.0,
                               core::ThreadArenaPool& pool = core::global_arena_pool());

struct AnchorDiagnostic {
  std::string name;
  double penalty_lambda = 0.0;
  double guiding_log_w = 0.0;
  OverlapResult overlap;
  MultiplierResult multiplier;
  std::optional<double> delta_E_j;
  std::optional<double> delta_E_j_se;
};

struct PostConvergenceReport {
  EstimateWithError final_energy;
  std::vector<AnchorDiagnostic> anchor_diagnostics;
  std::optional<double> total_delta_E_shift;
  std::optional<double> total_delta_E_shift_se;
  std::optional<double> bias_corrected_energy;
  RydbergExtentStats rydberg_extent{};
  std::optional<PointGroupSymmetryReport> symmetry_report;
};

/// Stage-3 post-convergence Guiding overlap, multiplier `mu_j^2`, Rydberg spatial extent,
/// point-group symmetry, and P2 variational bias report (`evaluate_post_convergence_diagnostics`).
PostConvergenceReport evaluate_post_convergence_diagnostics(
    const Wavefunction& wf,
    const RealLocalEnergyFn& local_energy_fn,
    core::ConstMatrixView psi_walkers_b_x_d,
    const std::vector<AnchorSpec>& anchors,
    std::uint64_t seed,
    std::size_t n_energy_samples = 2048,
    std::size_t n_guide_samples = 2048,
    int burn_in_steps = 200,
    int thin_steps = 5,
    double step_size = 0.35,
    core::ThreadArenaPool& pool = core::global_arena_pool(),
    const std::optional<PointGroupSymmetryConfig>& symmetry_config = std::nullopt);

// =============================================================================
// 4. Stiefel Max-Min Subspace Optimizer (`maxmin_anchor.py`)
// =============================================================================

enum class StiefelMetric {
  kCanonical = 0,  ///< `Delta = G - U (G^T U)` (Wen-Yin metric)
  kEuclidean = 1,  ///< `Delta = G - 0.5 * U (U^T G + G^T U)`
};

enum class StiefelRetraction {
  kCayley = 0,  ///< Exact Wen-Yin `(I - 0.5*eta*A)^{-1} (I + 0.5*eta*A) U`
  kPolar = 1,   ///< Thin-SVD polar retraction `polar(U + eta * Delta)`
};

enum class StiefelGradMode {
  kPenalty = 0,        ///< `G_U = 2 * M_sym * U * diag(lambdas)`
  kEulerLagrange = 1,  ///< `G_U = -2 * H_ov * U` (zero-variance centered, free of `lambda_j` noise)
};

/// Project Euclidean matrix `G` (`[P, k]`) onto `T_U St(P, k)` (`U^T Delta + Delta^T U = 0`).
core::Tensor<double> project_stiefel_tangent(core::ConstMatrixView U_p_x_k,
                                             core::ConstMatrixView G_p_x_k,
                                             StiefelMetric metric = StiefelMetric::kCanonical);

/// Thin-SVD polar retraction `U_polar = W * V^T` onto `St(P, k)`.
core::Tensor<double> stiefel_retract_polar(core::ConstMatrixView M_p_x_k);

struct StiefelAscentResult {
  core::Tensor<double> u_new;  ///< `[P, k]` in `St(P, k)` (`||U^T U - I_k||_F < 1e-13`)
  double effective_lr = 0.0;
  double tangent_fro_norm = 0.0;
};

/// Wen-Yin Cayley transform ascent step on `St(P, k)` with principal-angle trust region `max_step_angle`
/// (`<= 0` disables angle cap).
StiefelAscentResult stiefel_cayley_ascent(core::ConstMatrixView U_p_x_k,
                                          core::ConstMatrixView G_p_x_k,
                                          double lr,
                                          double max_step_angle = 0.25);

/// Polar retraction ascent step on `St(P, k)` with principal-angle trust region `max_step_angle`.
StiefelAscentResult stiefel_polar_ascent(core::ConstMatrixView U_p_x_k,
                                         core::ConstMatrixView G_p_x_k,
                                         double lr,
                                         double max_step_angle = 0.25);

/// Principal angles (radians, ascending in `[0, pi/2]`) between `col(U1)` and `col(U2)`.
std::vector<double> subspace_principal_angles(core::ConstMatrixView U1_p_x_k, core::ConstMatrixView U2_p_x_k);

/// Compute Euclidean Stiefel ascent gradient `G_U = dL / dU` (`[P, k]`).
core::Tensor<double> compute_stiefel_u_gradient(core::ConstMatrixView U_p_x_k,
                                                core::ConstMatrixView overlap_matrix_p_x_p,
                                                const std::vector<double>& lambdas,
                                                core::ConstMatrixView hamiltonian_overlap_p_x_p = {},
                                                StiefelGradMode mode = StiefelGradMode::kPenalty);

// --- Exact Dense-Matrix Max-Min Solver (`solve_exact_matrix_maxmin`) ---

struct MatrixMaxMinStep {
  int step = 0;
  double energy_inner = 0.0;
  double energy_penalized = 0.0;
  double delta_e = 0.0;
  double max_leakage = 0.0;
  std::vector<double> leakage_vec;
  double mu_norm = 0.0;
  double orth_err = 0.0;
  double grad_norm = 0.0;
  double principal_angle_to_opt = 0.0;
};

struct MatrixMaxMinResult {
  core::Tensor<double> u_init;
  core::Tensor<double> u_final;
  core::Tensor<double> u_zero_leak_opt;
  std::vector<MatrixMaxMinStep> history;
  double exact_e_k = 0.0;
};

/// Deterministic dense-matrix Max-Min solver (`inner_mode` in `{"penalty", "hard"}`) verifying
/// exact convergence to zero-leakage subspace `U^* in St(P, k)` and zero energy bias `delta_E -> 0`.
MatrixMaxMinResult solve_exact_matrix_maxmin(core::ConstMatrixView h_mat_n_x_n,
                                             const std::vector<double>& evals_n,
                                             core::ConstMatrixView psi_exact_n_x_n,
                                             core::ConstMatrixView phi_basis_n_x_p,
                                             std::size_t k_target,
                                             const std::vector<double>& lambdas = {},
                                             double penalty_factor = 10.0,
                                             core::ConstMatrixView u_init_p_x_k = {},
                                             int n_steps = 80,
                                             double lr_u = 0.35,
                                             double max_step_angle = 0.25,
                                             const std::string& inner_mode = "penalty",
                                             StiefelRetraction retraction = StiefelRetraction::kCayley);

// --- Scale-Invariant Log-Domain VMC Max-Min Evaluator & Stateful Optimizer ---

struct ReferenceSubspace {
  std::vector<std::string> names;
  std::vector<const Wavefunction*> phi_wfs;         ///< `[P]` orthonormal reference states
  std::vector<AnchorCache> caches;                  ///< `[P]` offline caches sampled ONCE
  std::vector<std::optional<double>> ref_energies;  ///< `[P]`
  std::vector<double> anchor_fidelity_priors;       ///< `[P]`

  std::size_t dim() const noexcept { return phi_wfs.size(); }
};

struct MaxMinLossConfig {
  std::size_t anchor_batch_size = 256;
  double clip_local_energy = 5.0;
  double clip_overlap = 5.0;
  bool clip_from_median = true;
  bool center_at_clipped_energy = true;
};

struct MaxMinAuxData {
  double loss = 0.0;  ///< `energy + penalty_loss`
  double energy = 0.0;
  double variance = 0.0;
  double clipped_energy = 0.0;
  double penalty_loss = 0.0;
  std::vector<double> fidelities;                   ///< `[k]`
  core::Tensor<double> local_energy;                ///< `[B]`
  core::Tensor<double> local_fidelities;            ///< `[B, k]`
  core::Tensor<double> overlap_matrix;              ///< `[P, P]` robust-clipped scale-invariant `M_pq`
  core::Tensor<double> overlap_matrix_raw;          ///< `[P, P]` unclipped unbiased `M_pq`
  core::Tensor<double> hamiltonian_overlap_matrix;  ///< `[P, P]` zero-variance-centered `H_ov`
};

/// Scale-invariant log-domain Max-Min VMC loss & custom-JVP evaluator (`make_maxmin_basis_anchored_loss`).
class MaxMinLossEvaluator {
 public:
  MaxMinLossEvaluator(RealLocalEnergyFn local_energy_fn,
                      ReferenceSubspace subspace,
                      std::vector<double> lambdas,
                      MaxMinLossConfig cfg = {});

  const ReferenceSubspace& subspace() const noexcept { return subspace_; }
  const std::vector<double>& lambdas() const noexcept { return lambdas_; }
  const MaxMinLossConfig& config() const noexcept { return cfg_; }

  MaxMinAuxData evaluate(const Wavefunction& wf,
                         core::ConstMatrixView walkers_b_x_d,
                         core::ConstMatrixView u_rot_p_x_k,
                         std::uint64_t base_seed,
                         std::uint64_t step_idx,
                         double* grad_params_out = nullptr,
                         KfacBlockAccumulator* kfac_acc = nullptr,
                         core::MatrixView<double> O_bar_out = {},
                         double* eps_bar_out = nullptr,
                         double* mu_O_out = nullptr,
                         const double* smc_weights = nullptr,
                         core::ThreadArenaPool& pool = core::global_arena_pool()) const;

 private:
  RealLocalEnergyFn local_energy_fn_;
  ReferenceSubspace subspace_;
  std::vector<double> lambdas_;
  MaxMinLossConfig cfg_;
};

struct MaxMinScheduleConfig {
  int total_iterations = 1000;
  int u_warmup_steps = 100;
  int u_freeze_last_steps = 200;
  int u_update_every = 10;
  double u_settle_frac = 0.4;  ///< Fraction of `u_update_every` skipped while `theta` relaxes
  double u_lr = 0.2;
  double u_lr_decay = 0.0;  ///< `lr_m = u_lr / (1 + u_lr_decay * m)`
  double u_max_step_angle = 0.15;
  double u_ema_decay = 0.0;  ///< `> 0` blends block mean into EMA with decay `beta`
  StiefelGradMode grad_mode = StiefelGradMode::kEulerLagrange;
  StiefelRetraction retraction = StiefelRetraction::kCayley;
};

struct MaxMinOptimizerStepInfo {
  bool u_updated = false;
  double u_grad_norm = 0.0;
  double u_step_angle = 0.0;
  double effective_lr = 0.0;
};

/// Stateful alternating block-averaged / EMA Stiefel `St(P, k)` subspace optimizer
/// (`run_maxmin_basis_anchored_vmc` outer loop logic in `maxmin_anchor.py`).
class MaxMinAnchorOptimizer {
 public:
  MaxMinAnchorOptimizer(std::size_t p_dim,
                        std::size_t k_dim,
                        std::vector<double> lambdas,
                        MaxMinScheduleConfig cfg = {},
                        core::ConstMatrixView u_init_p_x_k = {});

  core::ConstMatrixView current_u() const noexcept { return u_cur_.matrix_view(); }
  core::ConstMatrixView initial_u() const noexcept { return u_init_.matrix_view(); }
  int num_u_updates() const noexcept { return u_updates_done_; }

  /// Feed per-step `MaxMinAuxData` at outer iteration `step` (`0 <= step < total_iterations`),
  /// accumulating post-settle `(overlap_matrix, hamiltonian_overlap_matrix)` and applying a
  /// Cayley / Polar Stiefel ascent update at the end of each active `u_update_every` window.
  MaxMinOptimizerStepInfo observe_and_maybe_step(int step, const MaxMinAuxData& aux);

 private:
  std::size_t p_dim_ = 0;
  std::size_t k_dim_ = 0;
  std::vector<double> lambdas_;
  MaxMinScheduleConfig cfg_;

  core::Tensor<double> u_init_;
  core::Tensor<double> u_cur_;

  core::Tensor<double> m_block_sum_;
  core::Tensor<double> h_block_sum_;
  int block_accum_count_ = 0;
  int block_pos_ = 0;

  core::Tensor<double> m_ema_;
  core::Tensor<double> h_ema_;
  bool ema_initialized_ = false;
  int u_updates_done_ = 0;
};

namespace detail {

std::pair<double, double> clipped_signed_logmeanexp(const double* signs,
                                                    const double* log_abs,
                                                    std::size_t n,
                                                    double clip_scale,
                                                    bool clip_from_median = true);

bool prepare_normalized_smc_weights(const double* smc_weights, std::size_t B, std::vector<double>& p_norm_out);

}  // namespace detail

}  // namespace ferminet::vmc
