#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Nonlocal & Local Pseudopotential configuration options (`ferminet/pseudopotential.py`).
struct PPOptions {
  std::string quad_rule = "auto";           ///< `"auto"`, `"icosahedron-12"`, `"spherical-24"`, `"lebedev-50"`, ...
  bool adaptive_quad = false;               ///< 2-tier adaptive quadrature (`core` vs `outer_quad_rule`)
  std::string outer_quad_rule = "lebedev-6";
  double adaptive_v_threshold = 1e-2;       ///< Threshold (Ha) switching outer -> core rule
  double cutoff_tol = 1e-6;                 ///< Deterministic active-pair radial screening tolerance (Ha)
  double local_cutoff_tol = 1e-12;          ///< Short-range local ECP cutoff tolerance (Ha)
  double russian_roulette_tol = 0.0;        ///< If `> 0`, unbiased systematic Russian Roulette tail threshold (Ha)
  bool use_expm1_centering = true;          ///< Exact `Psi(r')/Psi(r) - 1` + analytic `V_0(r)` centering
  bool phase_control_variate = true;        ///< Exact Rayleigh-Bessel complex phase control variate
  double log_ratio_clip = 50.0;             ///< Clamp `ln|Psi(r')| - ln|Psi(r)| <= log_ratio_clip`

  static PPOptions fast_exact() {
    PPOptions o;
    o.quad_rule = "auto";
    o.adaptive_quad = true;
    o.outer_quad_rule = "lebedev-6";
    o.adaptive_v_threshold = 1e-2;
    o.cutoff_tol = 1e-6;
    o.russian_roulette_tol = 0.0;
    o.use_expm1_centering = true;
    o.phase_control_variate = true;
    return o;
  }
};

/// Spherical quadrature rule on `S^2` with unit-sum weights (`sum_q weights[q] == 1.0`).
struct QuadratureRule {
  std::string name;
  int degree = 0;
  bool antipodal = true;
  bool all_positive = true;
  core::Tensor<double> points;   ///< `[N_q, 3]` unit vectors on `S^2`
  std::vector<double> weights;   ///< `[N_q]` quadrature weights summing to `1.0`

  std::size_t num_points() const noexcept { return weights.size(); }
};

/// Retrieve any of the 23 canonical spherical quadrature rules (or aliases like `"ico-12"`, `"octahedron-6"`).
QuadratureRule get_quadrature_rule(const std::string& name);

/// Select optimal all-positive core quadrature rule for maximum nonlocal channel `l_max`.
std::string select_core_quad_rule_name(int l_max);

/// Sample exact Haar-uniform `SO(3)` rotation matrix via unit 4D Gaussian quaternion (Shoemake 1992),
/// matching `ferminet.pseudopotential.sample_so3_rotations`.
void sample_so3_quaternion(core::PCG64& rng, double R_out[9]) noexcept;

/// Evaluate real spherical Bessel functions `j_0(x) .. j_{n_channels - 1}(x)` via Taylor + Miller downward recurrence.
void sph_bessel_j_real(double x, int n_channels, double* j_out) noexcept;

/// Evaluate fused Bonnet Legendre kernel `K_q = w_q * sum_{l=0}^{L-1} (2*l + 1) * v_l * P_l(cos_theta_q)`.
void eval_legendre_fused_kernel(const double* cos_theta,
                                std::size_t n_q,
                                const double* v_channels,
                                int n_channels,
                                const double* weights,
                                double* k_out) noexcept;

/// Smooth `erf(gamma * r) / r` with 12-term Horner Taylor series near `r = 0` (`u = gamma^2 * r^2 < 0.25`).
double erf_over_r_exact(double r, double r2, double gamma) noexcept;

/// Single Gaussian primitive `coeff * r^(n - 2) * exp(-alpha * r^2)` in channel `l` (`l = -1` for local).
struct ECPGaussianTerm {
  int l = -1;
  int n = 2;
  double alpha = 1.0;
  double coeff = 0.0;
};

/// Parsed ECP specification for one element or atom.
struct ECPAtomSpec {
  std::string symbol;
  int core_electrons = 0;
  std::vector<ECPGaussianTerm> terms;
};

/// Load built-in `"ccecp"` or `"bfd"` ECP specification for `symbol`, or parse an NWChem ECP text block.
ECPAtomSpec load_ecp_spec(const std::string& ecp_name_or_nwchem, const std::string& symbol);

/// Species-grouped, cancellation-free Local ECP + Coulomb (`-Z_eff / r + U_loc(r)`) evaluator.
class LocalECPTable {
 public:
  struct ExpTermGroup {
    double alpha = 0.0;
    double c0 = 0.0;  ///< `n = 0` (`r^-2`)
    double c1 = 0.0;  ///< `n = 1` (`r^-1`)
    double c2 = 0.0;  ///< `n = 2` (`r^0`)
    double c3 = 0.0;  ///< `n = 3` (`r^1`)
    std::vector<std::pair<int, double>> higher_n;  ///< `n >= 4`
  };

  struct AtomEntry {
    std::size_t atom_idx = 0;
    double z_eff = 0.0;
    double z_res = 0.0;       ///< `z_eff - sum c1` (`0.0` on ccECP / BFD!)
    double delta_lin = 0.0;   ///< `sum c3 - sum (c1 * alpha)` (`0.0` on cusp-cancelled ECPs!)
    double r_cut = 0.0;
    std::vector<ExpTermGroup> exp_groups;
  };

  LocalECPTable() = default;

  LocalECPTable(const SystemSpec& sys,
                const std::vector<const ECPAtomSpec*>& per_atom_specs,
                double local_cutoff_tol = 1e-12);

  bool active() const noexcept { return !entries_.empty(); }
  double r_cut_max() const noexcept { return r_cut_max_; }
  const std::vector<AtomEntry>& entries() const noexcept { return entries_; }

  /// Evaluate pure `U_loc(r)` for local entry `entry_idx` (`0 .. entries().size()-1`).
  double eval_u_loc_single(std::size_t entry_idx, double r, double r2) const noexcept;

  /// Evaluate cancellation-free `-Z_eff / r + U_loc(r)` for local entry `entry_idx`.
  double eval_coulomb_plus_local_single(std::size_t entry_idx, double r, double r2) const noexcept;

  /// Evaluate total OBC electron-nuclear Coulomb + Local ECP across ALL atoms in `sys`
  /// (both ECP atoms via cancellation-free TwoSum and non-ECP atoms via `-Z_I / r_{iI}`).
  double eval_obc_total_with_coulomb(const SystemSpec& sys, core::ConstMatrixView R) const noexcept;

  /// Build `CoreLocalEwaldHook` for cancellation-free 3-set PBC Ewald fusion!
  CoreLocalEwaldHook make_ewald_hook() const;

 private:
  std::vector<AtomEntry> entries_;
  std::vector<int> atom_to_entry_;  ///< `-1` if atom has no local ECP
  double r_cut_max_ = 0.0;
};

/// Compacted, channel-fused Nonlocal ECP evaluator supporting:
///   - `SingleElectronState` incremental `O(N_e^2)` / `O(N_s)` batch quadrature ratios,
///   - `expm1` variance-reducing centering + systematic Russian Roulette,
///   - Rayleigh-Bessel complex phase control variate (`phase_control_variate`),
///   - Single-state & multi-state (`S x S` matrix `H_nl Psi`), OBC & LLL-reduced PBC,
///   - Optional deterministic `fixed_so3_rotations` override for bit-exact JAX golden verification!
class NonlocalECPTable {
 public:
  struct AtomChannelEntry {
    std::size_t atom_idx = 0;
    int l_max = -1;     ///< Maximum `l >= 0` with nonzero primitives
    int n_channels = 0; ///< `l_max + 1`
    double r_cut = 0.0;
    std::vector<std::vector<ECPGaussianTerm>> channel_terms;  ///< `[n_channels]`
  };

  NonlocalECPTable() = default;

  NonlocalECPTable(const SystemSpec& sys,
                   const std::vector<const ECPAtomSpec*>& per_atom_specs,
                   const PPOptions& opts = {});

  bool active() const noexcept { return !atoms_.empty(); }
  const PPOptions& options() const noexcept { return opts_; }
  const std::vector<AtomChannelEntry>& atoms() const noexcept { return atoms_; }

  /// Evaluate radial channel values `v_out[0 .. n_channels-1]` at distance `(r, r2)` for `nl_atom_idx`.
  void eval_radial_channels(std::size_t nl_atom_idx, double r, double r2, double* v_out) const noexcept;

  /// Evaluate nonlocal ECP energy `(re, im)` for a single walker `R` (`[N_e, 3]`):
  ///   - `denom_psi`: optional pre-evaluated `Psi(R)` from `eval_jet` (avoids redundant forward call!)
  ///   - `grad_phase`: optional `[N_e * 3]` phase gradient `nabla_R arg(Psi)` from `eval_jet` for PhaseCV
  ///   - `fixed_so3_rotations`: optional `[N_e * atoms().size() * n_img, 3, 3]` fixed rotation matrices
  std::complex<double> eval_walker(const Wavefunction& wf,
                                   core::ConstMatrixView R,
                                   core::PCG64& rng,
                                   core::Arena& arena,
                                   const PsiVal* denom_psi = nullptr,
                                   const double* grad_phase = nullptr,
                                   const double* fixed_so3_rotations = nullptr) const;

  /// Evaluate `(H_nl Psi_i)(R) / Psi_i(R)` across all `S = wf.num_states()` states simultaneously
  /// at a single configuration `R` (`[N_e, 3]`), writing `vnl_per_state_out[0..S-1]`.
  void eval_walker_states(const Wavefunction& wf,
                          core::ConstMatrixView R,
                          core::PCG64& rng,
                          core::Arena& arena,
                          const PsiVal* denom_states,
                          const core::ConstMatrixView& grad_phase_s_x_d,
                          std::complex<double>* vnl_per_state_out) const;

 private:
  SystemSpec sys_{};
  PPOptions opts_{};
  std::vector<AtomChannelEntry> atoms_;
  int max_channels_ = 0;

  // Quadrature rules (per-atom core rule + optional outer rule):
  std::vector<QuadratureRule> rules_;
  std::vector<std::size_t> atom_core_rule_idx_;
  std::size_t outer_rule_idx_ = 0;

  // LLL PBC plan for nonlocal images:
  bool pbc_enabled_ = false;
  std::array<double, 9> A_lll_{};
  std::array<double, 9> inv_A_lll_{};
  std::vector<std::array<double, 3>> pbc_shifts_;
};

}  // namespace ferminet::ham
