#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::vmc {

// =============================================================================
// 1. Exact Quantile & Total-Variation Outlier Clipping (`loss.clip_local_values`)
// =============================================================================

/// Compute exact linear-interpolated quantile `q in [0, 1]` matching `jnp.percentile(vals, 100*q)`.
double exact_quantile(std::vector<double> vals, double q);

/// Clip real local operator estimates to `[center - clip_scale * width, center + clip_scale * width]`
/// (`loss.clip_local_values` when `use_p95_cap == false`; `basis_anchored_vmc._robust_clip_local_values`
/// with `width = min(TV, 2 * P95)` when `use_p95_cap == true`).
///   - `normalized_weights`: optional length-`n` non-negative weights summing to `1.0` (`nullptr` -> `1/n`).
///   - Writes centered deviations `diff_out[i] = clipped[i] - diff_center` and optional `clipped_out[i]`.
///   - Returns `diff_center`.
double clip_local_values(const double* local_values,
                         std::size_t n,
                         double mean_local_value,
                         double clip_scale,
                         bool clip_from_median,
                         bool center_at_clipped_value,
                         double* diff_out,
                         const double* normalized_weights = nullptr,
                         bool use_p95_cap = false,
                         double* clipped_out = nullptr,
                         bool use_mad_cap = false);

/// Complex local value clipping supporting both `loss.py` (`separate_imag_median = false`:
/// `clip_center = median(Re(v)) + 0i` when `clip_from_median = true`) and `spring.py`
/// (`separate_imag_median = true`: independent medians on real and imaginary parts).
void clip_local_values_complex(const double* local_re,
                               const double* local_im,
                               std::size_t n,
                               double mean_re,
                               double mean_im,
                               double clip_scale,
                               bool clip_from_median,
                               bool center_at_clipped_value,
                               bool separate_imag_median,
                               double& diff_center_re_out,
                               double& diff_center_im_out,
                               double* diff_re_out,
                               double* diff_im_out,
                               const double* normalized_weights = nullptr,
                               bool use_mad_cap = false);

// =============================================================================
// 2. Decoupled Local Energy Callback Signatures
// =============================================================================

/// General single-walker local energy callback (supports real, complex, and multi-state `S x S` matrix):
///   - `R`: `[N_e, ndim]` (if `S == 1`) or `[S * N_e, ndim]` (if `S > 1` ensemble)
///   - `e_mat_re_out` / `e_mat_im_out`: `[S, S]` if `S > 1` (empty when `S == 1`)
using FullLocalEnergyFn = std::function<void(core::ConstMatrixView R,
                                             core::PCG64& rng,
                                             core::Arena& arena,
                                             double& e_re_out,
                                             double& e_im_out,
                                             core::MatrixView<double> e_mat_re_out,
                                             core::MatrixView<double> e_mat_im_out)>;

/// Simple real scalar single-walker local energy callback `(R, rng, arena) -> E_L(R)`.
using RealLocalEnergyFn =
    std::function<double(core::ConstMatrixView R, core::PCG64& rng, core::Arena& arena)>;

/// Spatial local-energy-and-gradient callback for `WqmcLossEvaluator`:
/// writes `e_re_out = E_L(R)` and `grad_r_el_out[0..D-1] = nabla_R E_L(R)`.
using SpatialGradLocalEnergyFn = std::function<void(core::ConstMatrixView R,
                                                    core::PCG64& rng,
                                                    core::Arena& arena,
                                                    double& e_re_out,
                                                    double* grad_r_el_out)>;

/// State-specific local energy callback for `EnergyOverlapLossEvaluator` (`vmc_overlap`):
/// given stacked `X` (`[S * N_e, ndim]`), writes `e_states_out[0..S-1]` where
/// `e_states_out[i] = (H psi_i)(R^{(i)}) / psi_i(R^{(i)})`.
using StateSpecificLocalEnergyFn = std::function<void(core::ConstMatrixView X_stacked,
                                                      core::PCG64& rng,
                                                      core::Arena& arena,
                                                      double* e_states_out)>;

// =============================================================================
// 3. Standard & Ensemble Determinant-of-Ansatze Energy Loss (`make_loss`)
// =============================================================================

struct VmcLossConfig {
  double clip_local_energy = 5.0;  ///< `<= 0` disables clipping
  bool clip_from_median = true;
  bool use_mad_cap = false;
  bool center_at_clipped_energy = true;
};

struct VmcLossAuxData {
  double loss = 0.0;                  ///< `Re(energy)`
  double energy_real = 0.0;
  double energy_imag = 0.0;
  double variance = 0.0;
  double clipped_energy_real = 0.0;
  double clipped_energy_imag = 0.0;
  core::Tensor<double> local_energy_real;      ///< `[B]`
  core::Tensor<double> local_energy_imag;      ///< `[B]` (empty if real)
  core::Tensor<double> local_energy_mat_real;  ///< `[B, S, S]` if `S > 1`
  core::Tensor<double> local_energy_mat_imag;  ///< `[B, S, S]` if `S > 1` and complex
};

/// Evaluates VMC total energy loss + unbiased custom-JVP parameter gradients (`make_loss` in `loss.py`).
/// Supports:
///   - Ground-state VMC (`wf.num_states() == 1`, real and complex wavefunctions)
///   - Excited-state Determinant-of-Ansatze ensemble VMC (`wf.num_states() > 1`, via `EnsembleWavefunction`)
///   - Exact `1/2 * grad_theta <H>` covariance-gradient convention for real wavefunctions and exact
///     `((term1 - 2*term2).real) / B` complex convention (`loss.py` lines 291-305)
///   - Single-pass accumulation of `grad_params_out` (`[P]`), optional `KfacBlockAccumulator`, AND
///     optional centered SPRING/minSR matrix `O_bar_out` (`[B, P]` real or `[2B, P]` complex) +
///     `eps_bar_out` (`[B]` real or `[2B]` complex) + `mu_O_out` (`[P]` real or `[2P]` complex)!
class VmcLossEvaluator {
 public:
  VmcLossEvaluator(FullLocalEnergyFn local_energy_fn, VmcLossConfig cfg = {});
  VmcLossEvaluator(RealLocalEnergyFn real_local_energy_fn, VmcLossConfig cfg = {});

  const VmcLossConfig& config() const noexcept { return cfg_; }

  VmcLossAuxData evaluate(const Wavefunction& wf,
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
  FullLocalEnergyFn local_energy_fn_;
  VmcLossConfig cfg_;
};

// =============================================================================
// 4. Wasserstein QMC Score-Matching Loss (`make_wqmc_loss`)
// =============================================================================

struct WqmcLossConfig {
  double clip_local_energy = 5.0;
  bool clip_from_median = true;
  bool center_at_clipped_energy = true;
  double vmc_weight = 0.0;
  double directional_fd_step = 1.0e-4;  ///< Step `h` for O(h^4) 4-pt directional mixed derivative
};

struct WqmcLossAuxData {
  double loss = 0.0;
  double energy = 0.0;
  double variance = 0.0;
  double clipped_energy = 0.0;
  core::Tensor<double> local_energy;       ///< `[B]`
  core::Tensor<double> grad_local_energy;  ///< `[B, D]` (`tanh(stop_grad(nabla_R E_L))`)
};

class WqmcLossEvaluator {
 public:
  /// Construct from an explicit `(E_L, nabla_R E_L)` callback.
  WqmcLossEvaluator(SpatialGradLocalEnergyFn grad_el_fn, WqmcLossConfig cfg = {});

  /// Construct from a scalar `E_L(R)` callback (computes `nabla_R E_L` via 4-pt central FD).
  WqmcLossEvaluator(RealLocalEnergyFn real_el_fn, WqmcLossConfig cfg = {});

  WqmcLossAuxData evaluate(const Wavefunction& wf,
                           core::ConstMatrixView walkers_b_x_d,
                           std::uint64_t base_seed,
                           std::uint64_t step_idx,
                           double* grad_params_out = nullptr,
                           KfacBlockAccumulator* kfac_acc = nullptr,
                           core::ThreadArenaPool& pool = core::global_arena_pool()) const;

 private:
  SpatialGradLocalEnergyFn grad_el_fn_;
  WqmcLossConfig cfg_;
};

// =============================================================================
// 5. Orthogonal-Penalty Excited-State Loss (`make_energy_overlap_loss`)
// =============================================================================

struct EnergyOverlapLossConfig {
  double clip_local_energy = 0.0;
  bool clip_from_median = true;
  bool center_at_clipped_energy = true;
  double overlap_penalty = 1.0;
  std::vector<double> overlap_weights;  ///< Empty -> default `w_i propto 1/(1+i)`, sum = 1
};

struct EnergyOverlapAuxData {
  double loss = 0.0;                     ///< `weighted_energy + overlap_penalty * sum_{i<j} S_ij S_ji`
  std::vector<double> energy;            ///< `[S]` per-state mean energies
  std::vector<double> variance;          ///< `[S]` per-state variances
  double weighted_clipped_energy = 0.0;
  core::Tensor<double> local_energy;     ///< `[B, S]`
  core::Tensor<double> s_ij_local;       ///< `[B, S, S]`, `psi_j(x_i) / psi_i(x_i)`
  core::Tensor<double> mean_s_ij;        ///< `[S, S]`
};

class EnergyOverlapLossEvaluator {
 public:
  EnergyOverlapLossEvaluator(StateSpecificLocalEnergyFn state_el_fn,
                             EnergyOverlapLossConfig cfg = {});

  EnergyOverlapAuxData evaluate(const Wavefunction& wf,
                                core::ConstMatrixView walkers_b_x_sd,
                                std::uint64_t base_seed,
                                std::uint64_t step_idx,
                                double* grad_params_out = nullptr,
                                KfacBlockAccumulator* kfac_acc = nullptr,
                                core::ThreadArenaPool& pool = core::global_arena_pool()) const;

 private:
  StateSpecificLocalEnergyFn state_el_fn_;
  EnergyOverlapLossConfig cfg_;
};

}  // namespace ferminet::vmc
