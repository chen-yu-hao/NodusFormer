#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::vmc {

// =============================================================================
// 1. Pretraining Target & Network Orbital Containers (`pretrain.py`)
// =============================================================================

/// Occupied SCF (RHF / UHF / CISD-excited) target orbitals for a single `N_e`-electron configuration `R`:
///   - `alpha`: `[K_state, n_alpha, n_alpha]` (`K_state = max(states, 1)`, empty if `n_alpha == 0`)
///   - `beta`:  `[K_state, n_beta, n_beta]` (empty if `n_beta == 0`)
struct ScfTargetOrbitals {
  core::Tensor<double> alpha;
  core::Tensor<double> beta;
};

/// Pre-determinant network orbital matrices for a single `N_e`-electron configuration `R`:
///   - When `full_det == true`:
///       `full_re` (`[K_state, n_det, N_e, N_e]`), optional `full_im` (`[K_state, n_det, N_e, N_e]`)
///   - When `full_det == false`:
///       `alpha_re` (`[K_state, n_det, n_alpha, n_alpha]`), optional `alpha_im`,
///       `beta_re`  (`[K_state, n_det, n_beta, n_beta]`),   optional `beta_im`
struct NetworkOrbitals {
  std::size_t num_states = 1;
  std::size_t num_dets = 1;
  bool full_det = false;
  bool is_complex = false;

  core::Tensor<double> full_re;
  core::Tensor<double> full_im;

  core::Tensor<double> alpha_re;
  core::Tensor<double> alpha_im;
  core::Tensor<double> beta_re;
  core::Tensor<double> beta_im;

  void allocate(std::size_t k_states,
                std::size_t n_dets,
                std::size_t n_alpha,
                std::size_t n_beta,
                bool is_full_det,
                bool complex_orbs,
                bool zero_init = true);
};

/// Callback evaluating occupied SCF target orbitals at a single configuration `R` (`[N_e, ndim]`).
using OrbitalTargetFn =
    std::function<void(core::ConstMatrixView R_ne_x_d, ScfTargetOrbitals& out, core::Arena& arena)>;

/// Optional override for `ln|Psi_SCF(X)|` (used when `scf_fraction > 0`).
/// When empty, `Pretrainer` automatically computes exact single-state or `K x K` meta-determinant
/// `ln|Psi_SCF(X)|` directly from `OrbitalTargetFn` via `eval_scf_slater_log_psi`.
using ScfLogPsiFn = std::function<double(core::ConstMatrixView X_cfg, core::Arena& arena)>;

/// Single-configuration forward + reverse-mode orbital VJP callback:
///   1. Evaluates network orbitals at `R_ne_x_d` (`[N_e, ndim]`) into `fwd_orbs_out`.
///   2. If `dtheta_acc_out != nullptr`, invokes `make_cotangent(fwd_orbs_out, cotangent_orbs)` to obtain
///      upstream orbital sensitivities `dL / dO` and accumulates `(dL / dO) * (dO / dtheta)` into
///      `dtheta_acc_out[0 .. wf.num_params() - 1]`.
using OrbitalVjpFn = std::function<void(
    const Wavefunction& wf,
    core::ConstMatrixView R_ne_x_d,
    NetworkOrbitals& fwd_orbs_out,
    const std::function<void(const NetworkOrbitals& fwd, NetworkOrbitals& cotangent_out)>& make_cotangent,
    double* dtheta_acc_out,
    core::Arena& arena)>;

/// Thread-safe parameter-explicit forward orbital evaluator `(params, R_ne_x_d, out, arena)`,
/// used by `make_fd_orbital_vjp` for testing or custom wavefunctions without analytical orbital VJP.
using ParametricOrbitalFn = std::function<void(const double* params,
                                               core::ConstMatrixView R_ne_x_d,
                                               NetworkOrbitals& out,
                                               core::Arena& arena)>;

/// Construct an OpenMP-safe `OrbitalVjpFn` from a `ParametricOrbitalFn` via central finite differences.
OrbitalVjpFn make_fd_orbital_vjp(ParametricOrbitalFn fn, double fd_eps = 1.0e-6);

/// Evaluate exact SCF Slater log-magnitude `ln|Psi_SCF(X)|` from `OrbitalTargetFn`:
///   - `states == 0`: `ln|det(T_alpha)| + ln|det(T_beta)|` on `X` (`[N_e, ndim]`).
///   - `states = K > 0`: `K x K` meta-Slater determinant with `maxlogdet` stabilization (`pretrain.py` L185-193)
///     on stacked `X` (`[K * N_e, ndim]`).
double eval_scf_slater_log_psi(const OrbitalTargetFn& target_fn,
                               const SystemSpec& sys,
                               std::size_t states,
                               core::ConstMatrixView X,
                               core::Arena& arena);

// =============================================================================
// 2. Hartree-Fock / CISD Orbital Matching Pretrainer (`pretrain_hartree_fock`)
// =============================================================================

struct PretrainConfig {
  int iterations = 1000;
  double learning_rate = 3.0e-4;
  double adam_b1 = 0.9;
  double adam_b2 = 0.999;
  double adam_eps = 1.0e-8;
  double scf_fraction = 0.0;  ///< In `[0, 1]`: `(1 - scf_fraction)*ln|Psi_NN| + scf_fraction*ln|Psi_SCF|`
  double mcmc_width = 0.02;
  int mcmc_steps = 1;
  bool full_det = false;
  int states = 0;             ///< `0` for ground state, `K > 0` for `K` excited states
};

struct PretrainStepResult {
  double loss = 0.0;
  double pmove = 0.0;
};

struct PretrainHistory {
  std::vector<double> losses;
  std::vector<double> pmoves;
};

/// Evaluates orbital-matching MSE loss & gradients and runs the `Adam(3e-4)` + mixture-RWMH pretrain loop.
class Pretrainer {
 public:
  Pretrainer(OrbitalTargetFn target_fn,
             OrbitalVjpFn orbital_vjp_fn,
             PretrainConfig cfg = {},
             ScfLogPsiFn custom_scf_log_psi_fn = {});

  const PretrainConfig& config() const noexcept { return cfg_; }

  /// Evaluate batch orbital MSE loss (and optional parameter gradient `grad_params_out[0..P-1]`)
  /// across `walkers_b_x_kd` (`[B, D]` if `states == 0`, `[B, K * D]` if `states == K > 0`).
  double evaluate_loss_and_grad(const Wavefunction& wf,
                                core::ConstMatrixView walkers_b_x_kd,
                                double* grad_params_out = nullptr,
                                core::ThreadArenaPool& pool = core::global_arena_pool()) const;

  /// Run `cfg.iterations` steps of Hartree-Fock pretraining (`pretrain_hartree_fock` in `pretrain.py`):
  ///   1. Compute orbital MSE loss and parameter gradient on current walkers.
  ///   2. Apply bias-corrected Optax-equivalent `Adam` update to `wf`.
  ///   3. Advance `walkers_b_x_kd` by `cfg.mcmc_steps` of isotropic RWMH (`width = cfg.mcmc_width`)
  ///      on `(1 - scf_fraction) * ln|Psi_NN| + scf_fraction * ln|Psi_SCF|`.
  PretrainHistory run(Wavefunction& wf,
                      core::MatrixView<double> walkers_b_x_kd,
                      std::uint64_t base_seed,
                      const std::function<void(int step, double loss, double pmove)>& logger = {},
                      core::ThreadArenaPool& pool = core::global_arena_pool()) const;

 private:
  OrbitalTargetFn target_fn_;
  OrbitalVjpFn orbital_vjp_fn_;
  PretrainConfig cfg_;
  ScfLogPsiFn custom_scf_log_psi_fn_;
};

}  // namespace ferminet::vmc
