#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/ham/fde.hpp"
#include "ferminet/ham/gen_ecp.hpp"
#include "ferminet/ham/pseudo_hamiltonian.hpp"
#include "ferminet/ham/relativistic.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Unified Hamiltonian configuration (`ferminet/hamiltonian.py`, `pbc/hamiltonian.py`, `pseudo_hamiltonian.py`, `gen_ecp.py`).
struct HamiltonianOptions {
  /// Global pseudopotential type (`""` = all-electron, `"ccecp"`, `"bfd"`, `"ph"`, `"gen_ecp"`).
  std::string pp_type;

  /// Optional subset of element/atom symbols to apply `pp_type` to (empty = all atoms in `sys`).
  std::vector<std::string> pp_symbols;

  /// Optional per-element pseudopotential map allowing arbitrary mixing in one molecule/solid,
  /// e.g. `{{"Fe", "ph"}, {"O", "ccecp"}, {"C", "gen_ecp"}, {"H", ""}}`.
  std::unordered_map<std::string, std::string> pp_per_element;

  /// Optional custom / NWChem-parsed ECP specs keyed by element/atom symbol.
  std::unordered_map<std::string, ECPAtomSpec> custom_ecp_specs;

  /// Optional custom / JSON-parsed `GenECPElementSpec` keyed by element/atom symbol.
  std::unordered_map<std::string, GenECPElementSpec> custom_gen_ecp_specs;

  PPOptions pp_options{};
  EwaldOptions ewald_options{};

  /// Relativistic Hamiltonian options (`none`, `zora`, `zora_so`, `so_ecp`).
  RelativisticHamiltonianKind relativistic = RelativisticHamiltonianKind::kNone;
  ZoraOptions zora_options{};
  SOECPOptions so_ecp_options{};
  std::string so_ecp_spec;
  std::unordered_map<std::string, SOECPAtomSpec> custom_so_ecp_specs;

  /// Multi-state local energy mode (`wf.num_states() > 1`):
  ///   - `false`: full `S x S` matrix `E_mat = Psi_mat^{-1} * (H Psi)_mat`, `total = Tr(E_mat)`
  ///   - `true`:  diagonal state-specific local energies `E_s = (H Psi_s)(R_s) / Psi_s(R_s)`
  bool state_specific = false;

  /// Optional spatial gradient of local energy `nabla_R E_L` via central finite difference (WQMC).
  bool compute_energy_grad_r = false;
  double energy_grad_fd_step = 1e-5;

  /// Optional Frozen Density Embedding (FDE) external potential + constant energy offset.
  std::optional<FDEPotentialSpec> fde;
};

/// Detailed single-walker local energy decomposition (`total = kinetic + v_ee + v_ei_or_local + v_ii + v_nonlocal`).
struct LocalEnergyBreakdown {
  double kinetic_re = 0.0;
  double kinetic_im = 0.0;
  double v_ee = 0.0;
  double v_ei_or_local = 0.0;
  double v_ii = 0.0;
  double v_nonlocal_re = 0.0;
  double v_nonlocal_im = 0.0;
  double total_re = 0.0;
  double total_im = 0.0;
  PsiVal psi{};
};

/// Multi-state (`S = wf.num_states()`) local energy output.
struct MultiStateEnergyResult {
  core::Tensor<double> E_re;  ///< `[S, S]` if `!state_specific`, else `[S]`
  core::Tensor<double> E_im;  ///< `[S, S]` if `!state_specific`, else `[S]`
  double trace_re = 0.0;
  double trace_im = 0.0;
};

/// Pure Euclidean kinetic energy `-1/2 * (Delta ln|Psi| + ||nabla ln|Psi|||_^2)` (plus complex phase terms)
/// directly from `JetEvalResult` and gradient buffers.
std::complex<double> compute_euclidean_kinetic_from_jet(std::size_t coord_dim,
                                                        const JetEvalResult& jet_res,
                                                        const double* grad_log_abs,
                                                        const double* grad_phase = nullptr) noexcept;

/// Exact OBC electron-electron Coulomb `sum_{i < j} 1 / ||r_i - r_j||_2`.
double potential_electron_electron_obc(core::ConstMatrixView R) noexcept;

/// Exact OBC electron-nuclear Coulomb `-sum_{i, I} Z_I / ||r_i - R_I||_2`.
double potential_electron_nuclear_obc(const SystemSpec& sys, core::ConstMatrixView R) noexcept;

/// Exact OBC nuclear-nuclear Coulomb `sum_{I < J} Z_I Z_J / ||R_I - R_J||_2`.
double potential_nuclear_nuclear_obc(const SystemSpec& sys) noexcept;

/// Unified C++17 Local Energy Evaluator supporting:
///   - All-electron OBC & 3D PBC Ewald Coulomb (`V_ee, V_eI, V_II`),
///   - Semi-local `ccECP` / `BFD` / NWChem ECPs (`LocalECPTable` + `NonlocalECPTable`),
///   - Tabulated Ne-core Pseudo-Hamiltonians (`PHTable`) & Generalized Full-Mass PH (`GenECP`),
///   - Single-pass Forward-Laplacian Euclidean & Cholesky metric kinetic energy (real & complex),
///   - Ground-state & multi-state (`S x S` `Psi^{-1} H Psi`) wavefunctions,
///   - Thread-count-independent OpenMP batch walker evaluation (`eval_batch`).
class LocalEnergyEvaluator {
 public:
  explicit LocalEnergyEvaluator(const SystemSpec& sys, const HamiltonianOptions& opts = {});

  const SystemSpec& effective_system() const noexcept { return eff_sys_; }
  const HamiltonianOptions& options() const noexcept { return opts_; }
  bool has_metric_mass() const noexcept {
    return ph_table_.active() || gen_mass_table_.active() || zora_.active();
  }
  bool has_nonlocal_ecp() const noexcept { return nonlocal_ecp_.active() || so_ecp_.active(); }
  bool has_fde() const noexcept { return fde_eval_.active(); }
  bool is_pbc() const noexcept { return eff_sys_.pbc.enabled; }
  double nuclear_repulsion() const noexcept { return v_ii_obc_; }

  const EwaldEvaluator& ewald() const noexcept { return ewald_; }
  const LocalECPTable& local_ecp() const noexcept { return local_ecp_; }
  const NonlocalECPTable& nonlocal_ecp() const noexcept { return nonlocal_ecp_; }
  const PHTable& ph_table() const noexcept { return ph_table_; }
  const GenMassTable& gen_mass_table() const noexcept { return gen_mass_table_; }
  const FDEEvaluator& fde() const noexcept { return fde_eval_; }
  const ZoraEvaluator& zora() const noexcept { return zora_; }
  const SOECPEvaluator& so_ecp() const noexcept { return so_ecp_; }

  /// Hot-swap Frozen Density Embedding potential (including smooth B-spline, spin, & polarizable)
  /// without rebuilding wavefunction or ECP/Ewald tables.
  void update_fde(const FDEPotentialSpec& spec);

  /// Evaluate local potential terms `(v_ee, v_ei_or_local, v_ii)` without touching the wavefunction.
  void eval_local_potentials(core::ConstMatrixView R,
                             core::Arena& arena,
                             double& v_ee_out,
                             double& v_ei_or_local_out,
                             double& v_ii_out) const;

  /// Evaluate `M_i(R)` (`[N_e, 9]`), `b_i(R) = -div(M_i)` (`[N_e, 3]`), Cholesky `L_i` (`[N_e, 9]`),
  /// and `u_i = L_i^{-1} b_i` (`[N_e, 3]`) for PH / GenECP kinetic energy.
  void eval_metric_chol_and_u(core::ConstMatrixView R,
                              double* metric_chol_LT_out,
                              double* u_vec_out,
                              core::Arena& arena) const;

  /// Evaluate full local energy breakdown for one single-state walker `R` (`[N_e, 3]`).
  /// If `grad_log_abs_out != nullptr`, writes the true Euclidean gradient `nabla_R ln|Psi(R)|` (`[3 * N_e]`)
  /// at zero extra wavefunction passes (even when Cholesky PH/GenECP is active!).
  LocalEnergyBreakdown eval_walker(const Wavefunction& wf,
                                   core::ConstMatrixView R,
                                   core::PCG64& rng,
                                   core::Arena& arena,
                                   double* grad_log_abs_out = nullptr,
                                   double* grad_phase_out = nullptr,
                                   const double* fixed_so3_rotations = nullptr,
                                   double* grad_r_el_out = nullptr) const;

  /// Evaluate multi-state (`S = wf.num_states()`) local energy matrix on `S` configurations
  /// `R_states` (`[S, N_e * 3]` or `[S * N_e, 3]`, total `S * N_e * 3` scalars).
  void eval_walker_multistate(const Wavefunction& wf,
                              core::ConstMatrixView R_states,
                              core::PCG64& rng,
                              core::Arena& arena,
                              MultiStateEnergyResult& out) const;

  /// Parallel batch evaluation across `num_walkers` (`positions_b_x_d` has shape `[B, 3 * N_e]`):
  ///   - `el_re_out` (`[B]` required), optional `el_im_out` (`[B]`),
  ///   - optional `psi_out` (`[B]`),
  ///   - optional `grad_log_abs_b_x_d` (`[B, 3 * N_e]`),
  ///   - optional `grad_r_el_b_x_d` (`[B, 3 * N_e]` if `opts.compute_energy_grad_r` or non-null).
  void eval_batch(const Wavefunction& wf,
                  core::ConstMatrixView positions_b_x_d,
                  std::uint64_t base_seed,
                  std::uint64_t step,
                  double* el_re_out,
                  double* el_im_out = nullptr,
                  PsiVal* psi_out = nullptr,
                  core::MatrixView<double> grad_log_abs_b_x_d = {},
                  core::MatrixView<double> grad_r_el_b_x_d = {},
                  core::ThreadArenaPool& pool = core::global_arena_pool(),
                  int num_threads = 0) const;

 private:
  SystemSpec eff_sys_{};
  HamiltonianOptions opts_{};

  std::vector<ECPAtomSpec> owned_ecp_specs_;
  std::vector<GenECPElementSpec> owned_gen_specs_;
  std::vector<SOECPAtomSpec> owned_so_ecp_specs_;
  std::vector<bool> atom_replaces_obc_coulomb_;  ///< True for PH or GenErf atoms in OBC

  LocalECPTable local_ecp_;
  NonlocalECPTable nonlocal_ecp_;
  PHTable ph_table_;
  GenMassTable gen_mass_table_;
  GenErfLocalTable gen_erf_table_;
  ZoraEvaluator zora_;
  SOECPEvaluator so_ecp_;
  EwaldEvaluator ewald_;
  FDEEvaluator fde_eval_;

  double v_ii_obc_ = 0.0;
};

}  // namespace ferminet::ham
