#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// CODATA 2018 inverse fine-structure constant `c = 1 / alpha` in atomic units (`relativistic.py`).
inline constexpr double kSpeedOfLight = 137.035999084;

/// Default smoothness exponent `p = 8` for `C^inf` `L_p` Minimum of Atomic Potentials (`zora_scaled.py`).
inline constexpr double kDefaultMapaSmoothP = 8.0;

/// Maximum electron count allowed for exact `2^N` spin marginalization (`2^20 = 1,048,576`).
inline constexpr int kMaxMarginalSpinElectrons = 20;

/// Exclusive upper bound on SO-ECP angular momentum channel `l` (`0 <= l < kMaxSoEcpL`).
inline constexpr int kMaxSoEcpL = 16;

enum class RelativisticHamiltonianKind {
  kNone = 0,
  kZora = 1,
  kZoraSo = 2,
  kSoEcp = 3,
};

enum class ZoraPotentialKind {
  kNuclear = 0,     ///< Bare Coulomb `-Z_A / r`
  kScreened = 1,    ///< Thomas-Fermi-Moliere 3-exponential screening
  kAtomicMapa = 2,  ///< 92-element Salvat HelFEM LDA 3-Yukawa `L_8`-MAPA (`'atomic'`)
  kAtomicSapa = 3,  ///< Additive superposition of 3-Yukawa atomic potentials (`'atomic_sapa'`)
};

enum class SoScreeningKind {
  kNone = 0,
  kBoettger = 1,  ///< Boettger / Filatov-Zou-Cremer SNSO core screening (`Q_p = min(2.34, 0.8 Z)`)
};

RelativisticHamiltonianKind parse_relativistic_hamiltonian(const std::string& name);
const char* relativistic_hamiltonian_name(RelativisticHamiltonianKind k) noexcept;

ZoraPotentialKind parse_zora_potential(const std::string& name);
const char* zora_potential_name(ZoraPotentialKind k) noexcept;

SoScreeningKind parse_so_screening(const std::string& name);
const char* so_screening_name(SoScreeningKind k) noexcept;

// =============================================================================
// 1. Exact 1e Analytic Dirac & ZORA Reference Energies & 92-Element Yukawa Table
// =============================================================================

/// Exact hydrogenic Dirac bound-state energy `E_Dirac - c^2` (in Ha) for `0 < Z < c`.
double exact_dirac_1e_energy(double z,
                             int n = 1,
                             int kappa_dirac = -1,
                             double speed_of_light = kSpeedOfLight);

/// Exact hydrogenic bare-Coulomb ZORA bound-state energy `E_Dirac / (1 + E_Dirac / (2 c^2))` (in Ha).
double exact_zora_1e_energy(double z,
                            int n = 1,
                            int kappa_dirac = -1,
                            double speed_of_light = kSpeedOfLight);

struct AtomicYukawaAtomParams {
  double charge = 0.0;
  std::array<double, 3> amps{1.0, 0.0, 0.0};
  std::array<double, 3> alphas{0.0, 0.0, 0.0};
};

/// Lookup 92-element Salvat 3-Yukawa HelFEM LDA neutral-atom parameters (with Moliere fallback).
AtomicYukawaAtomParams lookup_atomic_yukawa_params(double charge) noexcept;

// =============================================================================
// 2. ZORA Potential, Kinetic Metric `K(r)`, Spin-Orbit Field `w(r)` & Scaled ZORA
// =============================================================================

struct ZoraOptions {
  ZoraPotentialKind potential = ZoraPotentialKind::kNuclear;
  SoScreeningKind so_screening = SoScreeningKind::kNone;
  double speed_of_light = kSpeedOfLight;
  double mapa_smooth_p = kDefaultMapaSmoothP;
  bool spin_orbit = false;
  bool continuous_spin = false;
  bool marginalize_spins = false;
  int marginal_spin_max_electrons = 8;
};

class ZoraEvaluator {
 public:
  ZoraEvaluator() = default;
  ZoraEvaluator(const SystemSpec& sys, const ZoraOptions& opts = {});

  bool active() const noexcept { return active_; }
  const SystemSpec& system() const noexcept { return sys_; }
  const ZoraOptions& options() const noexcept { return opts_; }
  const std::vector<AtomicYukawaAtomParams>& yukawa_params() const noexcept { return yukawa_; }

  /// Evaluate per-electron `V_model(r_i)` (`[N_e]`, optional) and `nabla_i V_model(r_i)` (`[3 * N_e]`, optional).
  void eval_model_potential_and_grad(core::ConstMatrixView R_ne3,
                                     double* v_ne_out,
                                     double* grad_v_3ne_out) const;

  /// Evaluate `K(r_i) = c^2 / (2 c^2 - V_model(r_i))` (`[N_e]`) and `nabla_i K(r_i)` (`[3 * N_e]`).
  /// Note: `kappa(r_i) = 2 * K(r_i)` and `nabla_i kappa(r_i) = 2 * nabla_i K(r_i)`.
  void eval_k_and_grad(core::ConstMatrixView R_ne3,
                       double* k_ne_out,
                       double* grad_k_3ne_out) const;

  /// Populate isotropic diagonal Cholesky `L_i = sqrt(max(K_i, 1e-300)) * I_3` (`[N_e, 9]`) and
  /// `u_i = -nabla_i K_i / sqrt(max(K_i, 1e-300))` (`[N_e, 3]`) for 1-pass `eval_jet` ZORA kinetic energy!
  void eval_metric_chol_and_u(core::ConstMatrixView R_ne3,
                              double* metric_chol_LT_out,
                              double* u_vec_out) const;

  /// Evaluate ZORA spin-orbit vector field `w_i` (`[N_e, 3]`), honoring `so_screening` (`none` or `boettger`).
  void eval_spin_orbit_field(core::ConstMatrixView R_ne3,
                             double* w_3ne_out) const;

  /// Evaluate Scaled ZORA `zora_d_ibp = sum_i [c^2 / (2 c^2 - V_model(r_i))^2] * |nabla_i ln Psi|^2 >= 0`
  /// at zero extra wavefunction evaluations from Euclidean `grad_log_abs` and optional `grad_phase`.
  double eval_scaled_zora_d_ibp(core::ConstMatrixView R_ne3,
                                const double* grad_log_abs_3ne,
                                const double* grad_phase_3ne = nullptr) const;

  /// Evaluate Hermitian operator form `zora_d = Re[(\hat{D} Psi) / Psi]` in 1 `eval_jet` pass.
  double eval_scaled_zora_d_op(const Wavefunction& wf,
                               core::ConstMatrixView R_ne3,
                               core::Arena& arena,
                               const double* spins_override = nullptr) const;

 private:
  bool active_ = false;
  SystemSpec sys_{};
  ZoraOptions opts_{};
  std::vector<AtomicYukawaAtomParams> yukawa_;
};

struct ScaledZoraSummary {
  double mean_energy = 0.0;
  double mean_d = 0.0;
  double scaled_energy = 0.0;
  double scaled_standard_error = 0.0;
};

/// Compute `E_scaled = E_bar / (1 + D_bar)` and correlated blocking standard error on `Z_t`.
ScaledZoraSummary scaled_zora_energy_linearized(const double* energy_series,
                                                const double* d_series,
                                                std::size_t n_steps);

// =============================================================================
// 3. Relativistic Nuclear Singularity `(r / (r + rho))^s` & ZORA-Thomson Cusps
// =============================================================================

/// Weak ZORA/Dirac singularity exponent `s_A(l) = sqrt(l(l+1) + 1 - Z_A^2/c^2) - (l + 1) <= 0`.
double nuclear_singularity_exponent(double charge,
                                    double speed_of_light = kSpeedOfLight,
                                    int angular_momentum = 0);

struct NuclearSingularitySpec {
  bool enabled = false;
  int angular_momentum = 0;
  double speed_of_light = kSpeedOfLight;
  std::vector<std::array<double, 3>> atom_coords;
  std::vector<double> exponents;  ///< `s_A <= 0`
  std::vector<double> radii;      ///< `rho_A > 0`

  static NuclearSingularitySpec build(const SystemSpec& sys,
                                      double speed_of_light = kSpeedOfLight,
                                      double radius = 0.0,
                                      int angular_momentum = 0);

  double eval_log(core::ConstMatrixView R_ne3) const noexcept;

  /// Cancellation-free 3D analytical gradient & Hessian trace (`metric_chol_LT` aware!).
  double eval_jet_accum(core::ConstMatrixView R_ne3,
                        const double* metric_chol_LT,
                        double* grad_accum_3ne,
                        double& lap_accum) const noexcept;

  double eval_single_electron_delta(std::size_t elec_idx,
                                    const double* r_new,
                                    const double* r_old) const noexcept;
};

/// Parameter-free wrapper multiplying any `Wavefunction` (or `SpinorCapableWavefunction`) by
/// `\prod_{i, A} (r_{iA} / (r_{iA} + \rho_A))^{s_A}`.
class NuclearSingularityWavefunction final : public SpinorCapableWavefunction {
 public:
  NuclearSingularityWavefunction(std::shared_ptr<Wavefunction> base, NuclearSingularitySpec spec);

  const Wavefunction& base() const noexcept { return *base_; }
  Wavefunction& base() noexcept { return *base_; }
  const NuclearSingularitySpec& spec() const noexcept { return spec_; }

  const SystemSpec& system() const noexcept override { return base_->system(); }
  std::size_t num_states() const noexcept override { return base_->num_states(); }
  bool is_complex() const noexcept override { return base_->is_complex(); }
  std::size_t num_params() const noexcept override { return base_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return base_->param_blocks();
  }
  void get_params(double* out) const override { base_->get_params(out); }
  void set_params(const double* in) override { base_->set_params(in); }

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

  bool supports_single_electron() const noexcept override { return base_->supports_single_electron(); }
  std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R,
                                                            core::Arena& arena) const override;
  PsiVal ratio_single_electron(const SingleElectronState& state,
                               std::size_t elec_idx,
                               const double* new_pos,
                               core::Arena& arena) const override;
  void accept_single_electron(SingleElectronState& state,
                              std::size_t elec_idx,
                              const double* new_pos,
                              core::Arena& arena) const override;

  // SpinorCapableWavefunction forwarding (active iff `base_` implements `SpinorCapableWavefunction`):
  bool is_spinor() const noexcept override { return spinor_base_ != nullptr && spinor_base_->is_spinor(); }
  bool is_continuous_spin() const noexcept override;
  bool has_spin_free_components() const noexcept override;
  std::size_t effective_determinants() const noexcept override;
  const std::vector<double>& current_spins() const noexcept override;
  void set_current_spins(const double* spins, std::size_t n) override;
  PsiVal eval_log_psi_with_spins(core::ConstMatrixView R,
                                 const double* spins,
                                 core::Arena& arena) const override;
  JetEvalResult eval_jet_with_spins(core::ConstMatrixView R,
                                    const double* spins,
                                    double* grad_log_abs_out,
                                    double* grad_phase_out,
                                    core::Arena& arena,
                                    const double* metric_chol_LT = nullptr) const override;
  PsiVal eval_param_grad_with_spins(core::ConstMatrixView R,
                                    const double* spins,
                                    double* dtheta_log_abs_out,
                                    double* dtheta_phase_out,
                                    core::Arena& arena,
                                    KfacBlockAccumulator* kfac_acc = nullptr) const override;
  void eval_spinor_components_primal(core::ConstMatrixView R,
                                     double* comp_4_k_n_n_out,
                                     core::Arena& arena) const override;
  void eval_spinor_components_jet(core::ConstMatrixView R,
                                  const double* metric_chol_LT,
                                  double* comp_4_k_n_n_out,
                                  double* jac_d_4_k_n_n_out,
                                  double* lap_4_k_n_n_out,
                                  core::Arena& arena) const override;
  double eval_spinor_jastrow(core::ConstMatrixView R,
                             const double* spins,
                             const double* metric_chol_LT,
                             double* grad_j_3n_out,
                             double* lap_j_out,
                             core::Arena& arena) const override;
  void eval_spin_flip_jastrow_deltas(core::ConstMatrixView R,
                                     const double* spins,
                                     double* delta_j_ne_out,
                                     double* grad_delta_j_ne_x_3n_out) const override;
  double eval_spinor_singularity(core::ConstMatrixView R,
                                 const double* metric_chol_LT,
                                 double* grad_s_3n_out,
                                 double* lap_s_out) const override;

 private:
  std::shared_ptr<Wavefunction> base_;
  SpinorCapableWavefunction* spinor_base_ = nullptr;
  NuclearSingularitySpec spec_;
  std::vector<double> empty_spins_;
};

/// Precomputed ZORA `s_{1/2}` hyperboloid cusp & 2nd-order Pade-Thomson `p_{1/2}` bridge parameters per atom.
struct ZoraThomsonAtomParams {
  double z_scale = 1.0;
  double eps_cusp = 1.0;
  double t1_s = 0.0;
  double b1_p = 0.0;
  double b2_p = 0.0;
  double d1_p = 1.0;
  double scale_p = 1.0;
  double r_sat_p = 4.0;
};

std::vector<ZoraThomsonAtomParams> compute_zora_thomson_cusp_params(
    const SystemSpec& sys,
    double speed_of_light = kSpeedOfLight,
    double singularity_radius = 0.0,
    double cusp_scale = 1.0);

// =============================================================================
// 4. ZORA-SOC 1e Energy, `spin_orbit` Observable, Scalar BP & 2e BP-SO (`SSO+SOO`)
// =============================================================================

struct SpinOrbitObservableResult {
  double e_so = 0.0;
  double sz = 0.0;
  double lz = 0.0;
  double jz = 0.0;
};

struct BreitPauliScalarResult {
  double mv = 0.0;
  double d1 = 0.0;
  double d2 = 0.0;
  double ssc = 0.0;
  double oo = 0.0;
  double total = 0.0;
};

struct BpSo2eResult {
  double sso = 0.0;
  double soo = 0.0;
  double total = 0.0;
};

/// Evaluate full fused ZORA + ZORA-SOC local energy `(E_re, E_im)` for a `SpinorCapableWavefunction`
/// (automatically selecting exact `2^N` spin marginalization, `O(K N^3)` Sherman-Morrison 1-pass Jet,
/// continuous-spin mixed derivative, or generic spin-flip fallback!).
std::complex<double> eval_zora_so_walker_energy(const SpinorCapableWavefunction& wf,
                                                const ZoraEvaluator& zora,
                                                core::ConstMatrixView R_ne3,
                                                const double* spins_override,
                                                double v_coulomb,
                                                core::Arena& arena,
                                                double* grad_log_abs_out = nullptr,
                                                double* grad_phase_out = nullptr,
                                                PsiVal* psi_out = nullptr);

/// Evaluate `spin_orbit` observable `(e_so, sz, lz, jz)` about `center` (`{0,0,0}` default).
SpinOrbitObservableResult eval_zora_spin_orbit_observable(
    const SpinorCapableWavefunction& wf,
    const ZoraEvaluator& zora,
    core::ConstMatrixView R_ne3,
    const double* spins_override,
    const std::array<double, 3>& center,
    core::Arena& arena);

/// Evaluate 1st-order scalar Breit-Pauli `(mv, d1, d2, ssc, oo, total)` via Gaussian-switched IBP.
BreitPauliScalarResult eval_breit_pauli_scalar(const Wavefunction& wf,
                                               core::ConstMatrixView R_ne3,
                                               double contact_width,
                                               double speed_of_light,
                                               core::Arena& arena);

/// Evaluate Ewald-switched Coulomb fields `(a_lr [N_e, N_e, 3], phi_sr [N_e, N_e])` (`bp_so_2e.py`).
void eval_ewald_coulomb_fields_bp(core::ConstMatrixView R_ne3,
                                  double switch_width,
                                  double* a_lr_n_n_3_out,
                                  double* phi_sr_n_n_out,
                                  double r_cutoff = 1e-12) noexcept;

/// Evaluate explicit 2e Breit-Pauli spin-orbit `(bp_sso, bp_soo, bp_so_2e)` (`SSO + SOO`).
BpSo2eResult eval_bp_so_2e_observable(const SpinorCapableWavefunction& wf,
                                      core::ConstMatrixView R_ne3,
                                      const double* spins_override,
                                      double switch_width,
                                      double speed_of_light,
                                      bool marginalize_spins,
                                      core::Arena& arena);

/// Evaluate marginalized `<S^2>` across all `2^N` spin configurations (`spinor.make_marginalized_s2`).
double eval_spinor_marginalized_s2(const SpinorCapableWavefunction& wf,
                                   core::ConstMatrixView R_ne3,
                                   core::Arena& arena);

// =============================================================================
// 5. Two-Component Relativistic Spin-Orbit ECP (`SO-ECP`: `AREP + SOREP`)
// =============================================================================

struct SOECPPrimitive {
  int l = -1;       ///< `-1` = local channel; `>= 0` = AREP (`is_so=false`) or SOREP (`is_so=true`)
  bool is_so = false;
  int n = 2;        ///< Power in `coeff * r^(n - 2) * exp(-alpha * r^2)`
  double alpha = 1.0;
  double coeff = 0.0;
};

struct SOECPAtomSpec {
  std::string symbol;
  int core_electrons = 0;
  int l_max = 0;
  std::vector<SOECPPrimitive> terms;

  /// Convert local & AREP terms into standard `ECPAtomSpec` (for reuse of `LocalECPTable`!).
  ECPAtomSpec to_scalar_ecp_spec() const;
};

/// Parse an `SO-ECP` specification from NWChem text (supporting `SO` blocks and 2-column AREP+SOREP lines)
/// or JSON string `{ "core_electrons": ..., "terms": [...] }`.
SOECPAtomSpec parse_so_ecp_spec(const std::string& text, const std::string& target_symbol = "");

struct SOECPOptions {
  int quad_points = 26;       ///< `12` (icosahedron) or Lebedev `6, 14, 26, 38, 50, 74, 86, 110`
  bool random_rotation = true;
  double cutoff_tol = 1e-10;
  bool marginalize_spins = false;
  int marginal_spin_max_electrons = 8;
};

struct SOECPAtomEntry {
  std::size_t atom_idx = 0;
  int l_max = 0;
  double r_cut = 12.0;
  std::vector<std::vector<SOECPPrimitive>> arep_channels;   ///< `[l_max + 1]` (`l = 0..l_max`)
  std::vector<std::vector<SOECPPrimitive>> sorep_channels;  ///< `[l_max + 1]` (`l = 1..l_max`; `[0]` empty)
};

class SOECPEvaluator {
 public:
  SOECPEvaluator() = default;
  SOECPEvaluator(const SystemSpec& eff_sys,
                 const std::vector<const SOECPAtomSpec*>& atom_specs,
                 const SOECPOptions& opts = {});

  bool active() const noexcept { return !entries_.empty(); }
  const SystemSpec& effective_system() const noexcept { return eff_sys_; }
  const SOECPOptions& options() const noexcept { return opts_; }
  const std::vector<SOECPAtomEntry>& entries() const noexcept { return entries_; }
  const QuadratureRule& quad_rule() const noexcept { return rule_; }
  const QuadratureRule& observable_quad_rule() const noexcept { return obs_rule_; }

  /// Evaluate nonlocal `V_AREP + V_SOREP` (`(re, im)`) on walker `R_ne3` (`sorep_only = true` for `e_so`!).
  std::complex<double> eval_nonlocal(const SpinorCapableWavefunction& wf,
                                     core::ConstMatrixView R_ne3,
                                     const double* spins_override,
                                     core::PCG64& rng,
                                     core::Arena& arena,
                                     bool sorep_only = false,
                                     bool use_obs_grid = false,
                                     const double* fixed_so3_rotations = nullptr) const;

  SpinOrbitObservableResult eval_spin_orbit_observable(const SpinorCapableWavefunction& wf,
                                                       core::ConstMatrixView R_ne3,
                                                       const double* spins_override,
                                                       const std::array<double, 3>& center,
                                                       core::Arena& arena) const;

 private:
  SystemSpec eff_sys_{};
  SOECPOptions opts_{};
  std::vector<SOECPAtomEntry> entries_;
  QuadratureRule rule_;
  QuadratureRule obs_rule_;
};

/// Select canonical `QuadratureRule` matching `so_ecp.py::spherical_quadrature_rule(quad_points)`.
QuadratureRule get_so_ecp_quadrature_rule(int quad_points);

// =============================================================================
// 6. Complex Two-Component GHF Reference Specification (`SpinorGhfSpec`)
// =============================================================================

struct SpinorGhfSpec {
  SystemSpec system{};
  AOBasis basis{};
  /// Complex 2-component occupied MO coefficients `[2 * N_ao, N_e]`
  /// (rows `0 .. N_ao - 1` = spin-up component, rows `N_ao .. 2*N_ao - 1` = spin-down component):
  core::Tensor<double> mo_coeff_re;
  core::Tensor<double> mo_coeff_im;

  bool valid() const noexcept {
    const std::size_t nao = basis.num_ao();
    const std::size_t ne = system.num_electrons();
    return nao > 0 && ne > 0 &&
           mo_coeff_re.rank() == 2 && mo_coeff_re.dim(0) == 2 * nao && mo_coeff_re.dim(1) == ne;
  }
};

/// Evaluate complex GHF Slater matrix `(target_re_n_x_n, target_im_n_x_n)` and optional `slogdet`
/// `psi_out` at `(R_ne3, spins)` (`spinor.py::eval_ghf_orbitals_and_slogdet`).
void eval_spinor_ghf_slater_matrix(const SpinorGhfSpec& spec,
                                   core::ConstMatrixView R_ne3,
                                   const double* spins,
                                   bool continuous_spin,
                                   double* target_re_n_x_n_out,
                                   double* target_im_n_x_n_out,
                                   PsiVal* psi_out,
                                   core::Arena& arena);

}  // namespace ferminet::ham
