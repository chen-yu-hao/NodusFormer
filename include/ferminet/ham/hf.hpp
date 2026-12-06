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

}  // namespace ferminet::ham
