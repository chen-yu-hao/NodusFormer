#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Parallel auxiliary RWMH state sampling `r' ~ p_HF(r')` for unbiased 1-RDM estimation
/// (`ferminet/density.py` + `ferminet/observables.py::DensityState`).
struct DensityState {
  std::size_t step = 0;
  core::Tensor<double> positions;      ///< `[num_walkers, 3]` auxiliary `r'` positions
  std::vector<double> probabilities;   ///< `[num_walkers]` cached `p_HF(r')`
  double move_width = 0.1;
  double last_pmove = 0.0;
};

/// One-body Reduced Density Matrix (`1-RDM`) evaluator in the Hartree-Fock MO basis (`get_rho` in `density.py`).
class DensityMatrixEvaluator {
 public:
  explicit DensityMatrixEvaluator(ScfSpec scf_spec);

  const ScfWavefunction& scf_anchor() const noexcept { return scf_wf_; }
  std::size_t num_spin_channels() const noexcept {
    return (scf_wf_.system().nspins[0] > 0 && scf_wf_.system().nspins[1] > 0) ? 2 : 1;
  }
  std::size_t num_mo_alpha() const noexcept {
    const auto& sp = scf_wf_.spec();
    if ((scf_wf_.system().nspins[0] == 0 || sp.mo_coeff_alpha.empty()) &&
        !sp.mo_coeff_beta.empty()) {
      return sp.mo_coeff_beta.dim(1);
    }
    return sp.mo_coeff_alpha.empty() ? sp.mo_coeff_beta.dim(1) : sp.mo_coeff_alpha.dim(1);
  }

  /// Evaluate normalized one-electron Hartree-Fock marginal density `p_HF(r') = mean_{occ} |phi_occ(r')|^2`.
  double eval_hf_prob(const double r_prime[3], core::Arena& arena) const;

  /// Initialize `DensityState` from walker batch `walker_positions` (`[B, 3 * N_e]`) and optionally
  /// run `burn_in_steps` of RWMH burn-in (`1000` in `observables.py`).
  DensityState init_state(core::ConstMatrixView walker_positions,
                          std::uint64_t seed,
                          std::size_t burn_in_steps = 1000,
                          std::size_t mcmc_steps_per_iter = 10,
                          std::size_t adapt_frequency = 100,
                          core::ThreadArenaPool& pool = core::global_arena_pool(),
                          int num_threads = 0) const;

  /// Advance the auxiliary `r' ~ p_HF(r')` chain by `mcmc_steps` RWMH steps across all walkers in parallel,
  /// adapting `state.move_width` every `adapt_frequency` calls.
  void update_state(DensityState& state,
                    std::uint64_t base_seed,
                    std::size_t mcmc_steps = 10,
                    std::size_t adapt_frequency = 100,
                    core::ThreadArenaPool& pool = core::global_arena_pool(),
                    int num_threads = 0) const;

  /// Evaluate batch-averaged 1-RDM `rho_out` (`[num_spin_channels(), N_MO, N_MO]`) across `B` walkers
  /// matching `ferminet/density.py::get_rho` (accelerated via `SingleElectronState` when supported!).
  void eval_one_rdm_batch(const Wavefunction& wf,
                          core::ConstMatrixView walker_positions_b_x_d,
                          const DensityState& state,
                          core::Tensor<double>& rho_out,
                          core::ThreadArenaPool& pool = core::global_arena_pool(),
                          int num_threads = 0) const;

 private:
  ScfWavefunction scf_wf_;
  std::vector<double> pmove_ring_;
};

}  // namespace ferminet::ham
