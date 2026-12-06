#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/system.hpp"

namespace ferminet::ham {

/// Polynomial-Gaussian term `coeff * s^power * exp(-alpha * s)` where `s = r^2` (`power >= 0`).
struct GenPolyGaussianTerm {
  int power = 0;
  double alpha = 1.0;
  double coeff = 0.0;
};

/// Canonical specification for one Generalized Analytic Full-Mass PH + Residual ECP element
/// (`ferminet/gen_ecp.py`, `gen_ecp_v1` JSON schema).
struct GenECPElementSpec {
  std::string symbol;
  int core_electrons = 0;
  double z_eff = 0.0;
  std::optional<double> erf_alpha = std::nullopt;  ///< If set, GTH `C^inf` `-z_eff * erf(erf_alpha * r) / r`
  std::vector<GenPolyGaussianTerm> a_terms;        ///< Radial/tangential `a(r^2)` in `M = [0.5 + a(r^2)] I_3 + g(r^2) d d^T`
  std::vector<GenPolyGaussianTerm> g_terms;        ///< Anisotropic `g(r^2)`
  std::vector<ECPGaussianTerm> local_ecp;          ///< `l = -1` local Gaussian terms `coeff * r^(n - 2) * exp(-alpha * r^2)`
  std::vector<ECPGaussianTerm> delta_nl_ecp;       ///< Optional residual semi-local `l >= 0` Gaussian terms

  bool has_mass_perturbation() const noexcept;
  bool is_pure_local() const noexcept;

  /// Verify strict SPD eigenvalues `m_perp(r) = 0.5 + a(r^2)` and `m_r(r) = 0.5 + a(r^2) + r^2 g(r^2)`
  /// across `[0, r_max]`; returns minimum eigenvalue `lambda_min`.
  double min_eigenvalue(double r_max = 10.0, std::size_t n_grid = 10001) const noexcept;
};

/// Return true if `symbol` is in the built-in 10-element `GEN_ECP_REGISTRY`
/// (`C, Cl, Cu, F, Fe, N, O, P, S, Si`).
bool is_builtin_gen_ecp_element(const std::string& symbol) noexcept;

/// Return sorted list of all built-in `GEN_ECP_REGISTRY` element symbols.
std::vector<std::string> builtin_gen_ecp_elements();

/// Retrieve built-in `GenECPElementSpec` for `symbol` (`C, Cl, Cu, F, Fe, N, O, P, S, Si`).
GenECPElementSpec load_builtin_gen_ecp(const std::string& symbol);

/// Return true if `preset` names a built-in Gen-PH registry preset:
///   - Default 10-element registry: `"gen_ecp"`, `"gen-ecp"`, `"gen_ph"`, `"gen-ph"`, `"genph"`
///   - Hypervalent `SF6` (`S_hybrid` + `F_sf6`): `"gen_ph_sf6"`, `"gen-ph-sf6"`, `"gen_ecp_sf6"`, `"sf6_gen_ph"`
///   - Pure-local zero-NL `SF6` (`S_pure_v2` + `F_sf6`): `"gen_ph_sf6_pure"`, `"gen-ph-sf6-pure"`, `"gen_ecp_sf6_pure"`, `"sf6_gen_ph_pure"`
bool is_builtin_gen_ecp_preset(const std::string& preset) noexcept;

/// Retrieve a `GenECPElementSpec` from the named built-in Gen-PH preset.
GenECPElementSpec load_builtin_gen_ecp_preset(const std::string& preset,
                                              const std::string& symbol);

/// Parse a `gen_ecp_v1` JSON string or JSON file path for `symbol` (supports `elements` & `variants`).
GenECPElementSpec parse_gen_ecp_json(const std::string& json_text_or_path,
                                     const std::string& symbol);

/// Packed shared-exponent Horner FMA evaluator for `GenECP` position-dependent mass & drift!
/// Zero `sqrt`, zero `1/r`, zero lookup tables (`C^inf` smooth at `r = 0`).
class GenMassTable {
 public:
  struct SharedExpGroup {
    double alpha = 0.0;
    std::vector<double> a_coeffs;  ///< Dense polynomial `[c_0, c_1, ..., c_P]` in `s = r^2`
    std::vector<double> g_coeffs;  ///< Dense polynomial `[d_0, d_1, ..., d_Q]` in `s = r^2`
  };

  struct AtomMassEntry {
    std::size_t atom_idx = 0;
    double r_cut_mass = 0.0;
    std::vector<SharedExpGroup> exp_groups;
  };

  GenMassTable() = default;

  GenMassTable(const SystemSpec& sys,
               const std::vector<const GenECPElementSpec*>& per_atom_specs,
               double mass_cutoff_tol = 1e-12);

  bool active() const noexcept { return !entries_.empty(); }
  double r_cut_max() const noexcept { return r_cut_max_; }

  /// Accumulate GenECP full-mass perturbation `Delta M_i` (`[N_e, 9]`) and analytic drift
  /// `b_i = -div(M_i)` (`[N_e, 3]`) ON TOP OF existing `mass_ne_x_9` and `drift_ne_x_3`!
  void accumulate_mass_and_drift(core::ConstMatrixView R,
                                 double* mass_ne_x_9,
                                 double* drift_ne_x_3) const noexcept;

 private:
  SystemSpec sys_{};
  std::vector<AtomMassEntry> entries_;
  double r_cut_max_ = 0.0;

  bool pbc_enabled_ = false;
  std::array<double, 9> A_lll_{};
  std::array<double, 9> inv_A_lll_{};
  std::vector<std::array<double, 3>> pbc_shifts_;
};

/// `C^inf` GTH-style `erf`-screened local potential table (`erf_alpha > 0` GenECP atoms).
/// (GenECP atoms with `erf_alpha == nullopt` route their `local_ecp` directly into `LocalECPTable`
/// and their `delta_nl_ecp` directly into `NonlocalECPTable`!)
class GenErfLocalTable {
 public:
  struct AtomErfEntry {
    std::size_t atom_idx = 0;
    double z_eff = 0.0;
    double erf_alpha = 1.0;
    double r_cut = 0.0;
    std::vector<ECPGaussianTerm> local_ecp;
  };

  GenErfLocalTable() = default;

  GenErfLocalTable(const SystemSpec& sys,
                   const std::vector<const GenECPElementSpec*>& per_atom_specs,
                   double local_cutoff_tol = 1e-12);

  bool active() const noexcept { return !entries_.empty(); }
  const std::vector<AtomErfEntry>& entries() const noexcept { return entries_; }

  /// Evaluate short-range Gaussian part `v_sr(r)` for entry `idx`.
  double eval_sr_single(std::size_t idx, double r, double r2) const noexcept;

  /// Evaluate full `C^inf` OBC potential `-Z_eff * erf(erf_alpha * r) / r + v_sr(r)` for entry `idx`.
  double eval_obc_single(std::size_t idx, double r, double r2) const noexcept;

  /// Evaluate total OBC contribution across all `erf_alpha` GenECP atoms (`replaces -Z_eff / r`).
  double eval_local_obc(core::ConstMatrixView R) const noexcept;

  /// Build `CoreLocalEwaldHook` for cancellation-free PBC Ewald fusion!
  CoreLocalEwaldHook make_ewald_hook() const;

 private:
  SystemSpec sys_{};
  std::vector<AtomErfEntry> entries_;
  double r_cut_max_ = 0.0;
};

}  // namespace ferminet::ham
