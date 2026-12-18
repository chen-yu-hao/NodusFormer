#pragma once

#include <vector>

#include "ferminet/ham/gto.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/system.hpp"

namespace ferminet::ham {

/// Configuration options for standalone C++17 Hartree-Fock solver (`RHF` / `ROHF` / `UHF` + Pulay DIIS).
struct HartreeFockOptions {
  bool restricted = true;   ///< `true`: RHF if `n_alpha == n_beta`, else canonical ROHF; `false`: UHF
  int max_iter = 100;
  double conv_tol = 1e-10;  ///< Convergence threshold on both `|dE|` and RMS orbital gradient
  bool use_diis = true;
  int diis_max_subspace = 8;
};

/// Converged Hartree-Fock solution ready to construct `ScfWavefunction` directly (`ScfWavefunction(res.spec)`).
struct HartreeFockResult {
  ScfSpec spec;
  double energy = 0.0;
  std::vector<double> mo_energy_alpha;
  std::vector<double> mo_energy_beta;
  bool converged = false;
  int iterations = 0;
};

/// Run analytic-GTO all-electron OBC Hartree-Fock (`McMurchie-Davidson` 1e/2e integrals + `Pulay DIIS`)
/// on `(sys, basis)`. Supports general contracted spherical and Cartesian shells (`s, p, d, f, ...`).
HartreeFockResult run_hartree_fock(const SystemSpec& sys,
                                   const AOBasis& basis,
                                   const HartreeFockOptions& opts = {});

/// Convenience overload defaulting to built-in `AOBasis::sto3g(sys)`.
inline HartreeFockResult run_hartree_fock_sto3g(const SystemSpec& sys,
                                                const HartreeFockOptions& opts = {}) {
  return run_hartree_fock(sys, AOBasis::sto3g(sys, false), opts);
}

/// Configuration options for standalone C++17 CIS / CISD excited-state solver.
struct CisdOptions {
  HartreeFockOptions hf{};
  std::size_t max_dets = 512;   ///< Cap CISD determinant basis size by MO orbital-energy gap
  bool include_doubles = true;  ///< `true`: CISD (HF + S + D); `false`: CIS (HF + S)
};

/// Multi-state CIS / CISD eigenspectrum and `ScfSpec` ready for `ScfWavefunction` / `GpuScfTarget`
/// and multi-state NES-VMC pretraining.
struct CisdResult {
  ScfSpec spec;                         ///< Multi-state `ScfSpec` (`num_states`, `num_dets`, `ci_weights [S, K]`)
  double hf_energy = 0.0;               ///< Underlying Hartree-Fock reference energy (Ha)
  std::vector<double> state_energies;   ///< `[spec.num_states]` ascending CIS/CISD total energies (Ha)
  std::vector<double> mo_energy_alpha;  ///< HF alpha MO eigenvalues
  std::vector<double> mo_energy_beta;   ///< HF beta MO eigenvalues
  bool converged = false;               ///< `true` when HF converged and CI diagonalization succeeded
};

/// Run analytic-GTO Hartree-Fock + exact Slater-Condon CIS / CISD diagonalization on `(sys, basis)`.
/// Returns up to `num_states` lowest spin-preserving eigenstates (clamped to available determinant count).
CisdResult run_cisd(const SystemSpec& sys,
                    const AOBasis& basis,
                    std::size_t num_states,
                    const CisdOptions& opts = {});

/// Convenience overload defaulting to built-in `AOBasis::sto3g(sys)`.
inline CisdResult run_cisd_sto3g(const SystemSpec& sys,
                                 std::size_t num_states,
                                 const CisdOptions& opts = {}) {
  return run_cisd(sys, AOBasis::sto3g(sys, false), num_states, opts);
}

}  // namespace ferminet::ham
