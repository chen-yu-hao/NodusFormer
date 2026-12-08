#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::vmc {

// =============================================================================
// 1. Periodic Boundary Condition (PBC) Geometry Helpers
// =============================================================================

/// Map `n_points` row-major 3D coordinates (`[n_points, ndim]`, `ndim == 3`) back into the primary
/// simulation cell (`s = A^{-1} r`, `s_prim = s - floor(s) in [0, 1)`, `r_prim = A s_prim`).
/// No-op when `!pbc.enabled`.
void map_to_simulation_cell(double* pos,
                            std::size_t n_points,
                            int ndim,
                            const LatticeSpec& pbc) noexcept;

/// Compute minimum-image displacement `out = A (s - round(s))` where `s = A^{-1} disp` (`ndim == 3`).
/// Copies `disp` into `out` when `!pbc.enabled`. `disp` and `out` may alias.
void minimum_image_displacement(const double* disp,
                                int ndim,
                                const LatticeSpec& pbc,
                                double* out) noexcept;

// =============================================================================
// 2. Multi-State Wavefunction Adapters (`make_total_ansatz` & `make_state_trace`)
// =============================================================================

/// Generalized Slater Determinant-of-Ansatze (`networks.make_total_ansatz`, Pfau et al. 2024)
/// over `S = base_wf.num_states()` stacked electron configurations `X = [R^{(0)}; ...; R^{(S-1)}]`
/// (`[S * N_e, ndim]`). Evaluates `Psi_ens(X) = det_{0 <= i,j < S} [psi_j(R^{(i)})]` in log domain
/// with full `eval_log_psi`, `eval_jet`, and `eval_param_grad` support.
class EnsembleWavefunction final : public Wavefunction {
 public:
  explicit EnsembleWavefunction(const Wavefunction& base_wf);

  const SystemSpec& system() const noexcept override { return stacked_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return base_wf_.is_complex(); }
  std::size_t num_params() const noexcept override { return base_wf_.num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return base_wf_.param_blocks();
  }

  void get_params(double* out) const override { base_wf_.get_params(out); }
  void set_params(const double* in) override {
    throw std::logic_error("Call set_params on mutable underlying Wavefunction");
  }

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
  const Wavefunction& base_wf_;
  SystemSpec stacked_sys_;
};

/// Product-measure log-density wrapper (`networks.make_state_trace`) for orthogonal-penalty
/// excited-state MCMC (`vmc_overlap`): evaluates `sum_{i=0}^{S-1} ln|psi_i(R^{(i)})|` on stacked
/// `X = [R^{(0)}; ...; R^{(S-1)}]`, sampling `prod_i |psi_i(R^{(i)})|^2` independently.
class StateTraceWavefunction final : public Wavefunction {
 public:
  explicit StateTraceWavefunction(const Wavefunction& base_wf);

  const SystemSpec& system() const noexcept override { return stacked_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return false; }
  std::size_t num_params() const noexcept override { return base_wf_.num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return base_wf_.param_blocks();
  }

  void get_params(double* out) const override { base_wf_.get_params(out); }
  void set_params(const double* in) override {
    throw std::logic_error("Call set_params on mutable underlying Wavefunction");
  }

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
  const Wavefunction& base_wf_;
  SystemSpec stacked_sys_;
};

// =============================================================================
// 3. Legacy Metropolis-Hastings MCMC (`mcmc.py`)
// =============================================================================

struct LegacyMcmcConfig {
  int steps = 10;
  int blocks = 1;
  bool scale_by_nuclear_distance = false;  ///< All-atom harmonic mean `1 / mean_a(1 / r_{ia})`
  int adapt_frequency = 100;
  double pmove_min = 0.50;
  double pmove_max = 0.55;
};

/// Execute `steps * blocks` substeps of legacy `mcmc.py` Metropolis-Hastings on `walkers` (`[B, D]`).
/// Supports isotropic all-electron, harmonic-mean asymmetric all-electron, and zero-padded block RWMH.
/// Returns average acceptance probability `pmove` in `[0, 1]`.
double legacy_mcmc_step(const Wavefunction& wf,
                        core::MatrixView<double> walkers_b_x_d,
                        double width,
                        const LegacyMcmcConfig& cfg,
                        std::uint64_t base_seed,
                        std::uint64_t step_idx,
                        core::ThreadArenaPool& pool = core::global_arena_pool());

/// Legacy multiplicative hysteresis width update (`mcmc.update_mcmc_width`).
void update_mcmc_width(int t,
                       double& width,
                       int adapt_frequency,
                       double pmove,
                       std::vector<double>& pmoves,
                       double pmove_max = 0.55,
                       double pmove_min = 0.50);

// =============================================================================
// 4. Nuclear-Adaptive Local Length Scales & Block Partitioning (`local_scale.py`)
// =============================================================================

enum class ScaleMode {
  kSoftmin = 0,   ///< Boltzmann smooth min `sum_a softmax(-beta * r_eff) * r_eff`
  kMin = 1,       ///< Exact nearest regularized nucleus `min_a r_eff`
  kHarmonic = 2,  ///< Regularized harmonic mean `1 / mean_a(1 / r_eff)`
};

struct LocalScaleConfig {
  bool use_nuclear_scale = true;
  ScaleMode scale_mode = ScaleMode::kSoftmin;
  double c_core = 3.0;
  double s_min = 0.45;
  double s_max = 1.3;
  double softmin_beta = 10.0;
};

/// Compute per-electron local length scale `s_i(x)` for a single electron coordinate `r_e[0..ndim-1]`.
double compute_single_electron_local_scale(const double* r_e,
                                           const SystemSpec& sys,
                                           const LocalScaleConfig& cfg) noexcept;

/// Compute per-electron local length scales `scale_out[0..N_e-1]` for `pos_ne_x_d` (`[N_e, ndim]`).
void compute_local_scale(core::ConstMatrixView pos_ne_x_d,
                         const SystemSpec& sys,
                         const LocalScaleConfig& cfg,
                         double* scale_out) noexcept;

/// Compute per-electron local length scales `scale_out[0..N_e-1]` and optional analytic
/// spatial log-gradients `grad_log_s_out` (`[N_e, ndim]`, `nabla_{r_i} log s_i(x)`).
void compute_local_scale_and_log_grad(core::ConstMatrixView pos_ne_x_d,
                                      const SystemSpec& sys,
                                      const LocalScaleConfig& cfg,
                                      double* scale_out,
                                      core::MatrixView<double> grad_log_s_out = {}) noexcept;

/// Per-electron diagonal Gaussian log-density (omitting `-d/2 log(2*pi)`):
/// `-0.5 * ||mic(x_target - mu)||^2 / sigma^2 - d * log(sigma)`.
double log_prob_gaussian_per_electron(const double* x_target,
                                      const double* mu,
                                      double sigma,
                                      int ndim,
                                      const LatticeSpec& pbc) noexcept;

/// Summed Gaussian log-density over active electrons (`active_mask == nullptr` sums all `N_e`).
double log_prob_gaussian_masked(core::ConstMatrixView x_target_ne_x_d,
                                core::ConstMatrixView mu_ne_x_d,
                                const double* sigma_ne,
                                const bool* active_mask_ne,
                                const LatticeSpec& pbc) noexcept;

/// Disjoint non-empty boolean block masks partitioning `nelec` into `min(max(blocks, 1), nelec)` blocks
/// (matching `np.array_split(np.arange(nelec), eff_blocks)` with zero coordinate padding).
std::vector<std::vector<bool>> make_block_masks(std::size_t nelec, int blocks);

// =============================================================================
// 5. SamplerState, Step-Size Adaptation & Diagnostics (`samplers/__init__.py`, `diagnostics.py`)
// =============================================================================

enum class SamplerKernel {
  kRwmh = 0,            ///< Isotropic RWMH (`use_nuclear_scale` forced `false`)
  kMultiscaleRwmh = 1,  ///< Nuclear-adaptive Multi-Scale RWMH
  kUnrMala = 2,         ///< Nuclear-adaptive UNR-MALA or Barker drift-diffusion
  kSingleElectron = 3,  ///< Nuclear-adaptive Single-Electron Multiple-Try Metropolis (MTM)
  kHybrid = 4,          ///< Sequential UNR-MALA + secondary (`kMultiscaleRwmh` or `kSingleElectron`)
  kUnrGhmc = 5,         ///< Nuclear-adaptive UNR-GHMC with persistent momentum (`gamma = 0.65`)
};

enum class AdaptMode {
  kDualAveraging = 0,  ///< Damped PI / Hoffman-Gelman dual averaging (default)
  kRobbinsMonro = 1,   ///< Decaying-gain Robbins-Monro log-width update
  kLegacy = 2,         ///< Multiplicative 1.1x / (1/1.1)x hysteresis (`tol = 0.025`)
  kNone = 3,           ///< Fixed proposal width (strictly time-homogeneous Markov chain)
};

struct SamplerState {
  double width = 0.02;
  double secondary_width = 0.02;
  double log_width_avg = -3.912023005428146;
  double adapt_h = 0.0;
  int adapt_step = 0;
  std::vector<double> log_psi_prev;
  bool has_prev_log_psi = false;
  double pmove_ema = 0.574;
  double ess_ema = 1.0;
  std::vector<double> momentum;  ///< Optional `[B * D]` persistent GHMC momentum
  bool has_momentum = false;
};

SamplerState init_sampler_state(std::size_t batch_size,
                                double move_width = 0.02,
                                double secondary_move_width = 0.0,
                                double target_pmove = 0.574,
                                std::size_t pos_dim = 0,
                                bool with_momentum = false);

void adapt_primary_width(double& width,
                         double& log_width_avg,
                         double& adapt_h,
                         int& adapt_step,
                         double pmove,
                         bool should_adapt,
                         AdaptMode adapt_mode,
                         double target_pmove,
                         double adapt_rate = 0.05,
                         double min_width = 1.0e-4,
                         double max_width = 10.0) noexcept;

double adapt_secondary_width(double secondary_width,
                             int adapt_step_before,
                             double pmove_sec,
                             bool should_adapt,
                             AdaptMode adapt_mode,
                             double target_pmove_sec = 0.50,
                             double adapt_rate = 0.05,
                             double min_width = 1.0e-4,
                             double max_width = 10.0) noexcept;

/// Canonical 9-field online diagnostics matching `samplers/diagnostics.py`.
struct SamplerDiagnostics {
  double pmove = 0.0;
  double width = 0.0;
  double msjd = 0.0;
  double msjd_core = 0.0;
  double msjd_valence = 0.0;
  double lag1_autocorr = 0.0;
  double ess_ratio = 1.0;
  double smc_resampled = 0.0;
  double steps_taken = 0.0;
};

/// Classify electrons `[B, N_e]` into core (`true`) vs valence (`false`) (`compute_core_mask`).
void compute_core_mask(core::ConstMatrixView walkers_b_x_d,
                       const SystemSpec& sys,
                       bool* core_mask_b_x_ne_out,
                       double core_radius_factor = 2.0,
                       double min_heavy_z = 3.0) noexcept;

/// Compute `(msjd_total, msjd_core, msjd_valence)` between pre-MCMC and post-MCMC walkers (`[B, D]`).
void compute_msjd(core::ConstMatrixView pos_before_b_x_d,
                  core::ConstMatrixView pos_after_b_x_d,
                  const SystemSpec& sys,
                  double& msjd_total_out,
                  double& msjd_core_out,
                  double& msjd_valence_out);

/// Global Pearson lag-1 autocorrelation across walkers (`compute_lag1_autocorr`).
double compute_lag1_autocorr(const double* obs_before,
                             const double* obs_after,
                             std::size_t batch_size) noexcept;

/// Sokal automatic-windowing integrated autocorrelation time `tau_int >= 1.0` via exact zero-padded
/// FFT unbiased autocovariance across `series_t_x_b` (`[T, B]`; for 1D `[T]`, pass `[T, 1]`).
double integrated_autocorrelation_time(core::ConstMatrixView series_t_x_b,
                                       double c_window = 5.0,
                                       std::vector<double>* acf_out = nullptr);

// =============================================================================
// 6. UNR Drift Damping, Barker Proposal, Single-Electron MTM & SMC Primitives
// =============================================================================

/// Exact cancellation- and overflow-free UNR damped velocity `v_i(x)` (`[N_e, ndim]`),
/// with optional reversible global whitened drift norm cap `||tau * v / sigma||_{3N_e} <= R_max`.
void unr_damped_velocity(core::ConstMatrixView force_ne_x_d,
                         const double* tau_ne,
                         double unr_a,
                         double max_global_drift_norm,
                         core::MatrixView<double> vel_out) noexcept;

/// Exact cancellation- and overflow-free UNR damped drift displacement `tau_i * v_i(x)` (`[N_e, ndim]`).
void unr_damped_drift(core::ConstMatrixView force_ne_x_d,
                      const double* tau_ne,
                      double unr_a,
                      double max_global_drift_norm,
                      core::MatrixView<double> drift_out) noexcept;

/// Exact Livingstone-Zanella Barker skew-symmetric log-transition density over active electrons.
double barker_log_prob_masked(core::ConstMatrixView x_target_ne_x_d,
                              core::ConstMatrixView x_source_ne_x_d,
                              core::ConstMatrixView score_source_ne_x_d,
                              const double* sigma_source_ne,
                              const bool* active_mask_ne,
                              const LatticeSpec& pbc) noexcept;

/// Compute SMC importance weights (`mean == 1.0`), shifted unnormalized weights `u`, and `ESS / B`
/// with one-sided upper median-centered clipping (`log_weight_clip = 2.0`).
void compute_smc_weights_and_ess(const double* log_psi_curr,
                                 const double* log_psi_prev,
                                 std::size_t batch_size,
                                 bool has_prev_log_psi,
                                 double log_weight_clip,
                                 double* weights_mean1_out,
                                 double* unnorm_u_out,
                                 double& ess_ratio_out);

/// Exact low-variance systematic resampling ancestor indices (`nextafter(1, 0)`-clamped grid +
/// `std::upper_bound` matching `jnp.searchsorted(..., side='right')`).
void systematic_resample_indices(const double* unnorm_weights,
                                 std::size_t n,
                                 double u0,
                                 std::size_t* indices_out);

/// Schedule dynamic MCMC rejuvenation step count in log-KL space (`compute_adaptive_steps`).
int compute_adaptive_steps(double ess_ratio,
                           bool resampled,
                           int base_steps,
                           bool adaptive_steps = false,
                           int min_steps = 4,
                           int max_steps = 10,
                           double ess_threshold = 0.5,
                           double high_ess_threshold = 0.9) noexcept;

// =============================================================================
// 7. Unified QMC Sampler Engine (`make_sampler_step` equivalent)
// =============================================================================

/// Optional fast spatial value-and-gradient hook `(R, grad_log_abs_out, arena) -> PsiVal`.
/// When unset, `QmcSampler` uses `wf.eval_jet(R, grad_log_abs_out, nullptr, arena).psi`.
using SpatialValueAndGradFn =
    std::function<PsiVal(core::ConstMatrixView R, double* grad_log_abs_out, core::Arena& arena)>;

struct SamplerConfig {
  SamplerKernel kernel = SamplerKernel::kRwmh;
  int steps = 10;
  int blocks = 1;

  // Nuclear local length scaling
  LocalScaleConfig scale{};

  // UNR-MALA / UNR-GHMC / Barker parameters
  double unr_a = 1.0;
  bool unr_use_barker = false;
  double unr_max_global_drift_norm = 1.5;
  double unr_momentum_persistence = 0.0;  ///< `> 0` enables GHMC momentum; auto `0.70` for `kUnrGhmc`
  std::optional<bool> unr_metric_drift;   ///< `nullopt` -> auto (`true` for `kUnrGhmc`, `false` otherwise)

  // Hybrid kernel parameters
  int hybrid_mala_steps = 2;
  SamplerKernel hybrid_secondary_kernel = SamplerKernel::kMultiscaleRwmh;
  int hybrid_secondary_steps = 2;

  // Single-electron MTM parameters
  int single_electron_sweeps = 1;
  int single_electron_trials = 4;
  bool use_mtm_without_se_fn = false;

  // Width adaptation parameters
  AdaptMode adapt_mode = AdaptMode::kDualAveraging;
  double target_pmove = 0.0;  ///< `<= 0` -> auto (`0.574` for MALA/Hybrid, `0.50` otherwise)
  double adapt_rate = 0.05;
  double min_width = 1.0e-4;
  double max_width = 10.0;

  // Sequential Monte Carlo (SMC) parameters
  bool smc_enabled = false;
  double smc_ess_threshold = 0.5;
  bool smc_adaptive_steps = false;
  int smc_min_steps = 4;
  int smc_max_steps = 10;
  double smc_high_ess_threshold = 0.9;
  bool smc_pass_weights_to_optimizer = false;
  double smc_log_weight_clip = 2.0;

  // Online diagnostics
  bool compute_diagnostics = true;
};

class QmcSampler {
 public:
  explicit QmcSampler(SamplerConfig cfg = {}, SpatialValueAndGradFn custom_vg_fn = {});

  const SamplerConfig& config() const noexcept { return cfg_; }
  double effective_target_pmove() const noexcept { return eff_target_pmove_; }
  double effective_momentum_persistence() const noexcept { return eff_persistence_; }
  bool effective_metric_drift() const noexcept { return eff_metric_drift_; }

  /// Execute one full sampler step on `walkers_b_x_d` (`[B, D]` in-place), updating `sampler_state`.
  /// If `cfg.smc_pass_weights_to_optimizer && weights_out != nullptr`, writes `B` mean-1 weights
  /// (`1.0` if resampled or `steps_taken > 0`, else Radon-Nikodym IS weights).
  SamplerDiagnostics step(const Wavefunction& wf,
                          core::MatrixView<double> walkers_b_x_d,
                          SamplerState& sampler_state,
                          std::uint64_t base_seed,
                          std::uint64_t step_idx,
                          double* weights_out = nullptr,
                          core::ThreadArenaPool& pool = core::global_arena_pool()) const;

 private:
  SamplerConfig cfg_;
  LocalScaleConfig eff_scale_;
  double eff_target_pmove_ = 0.50;
  double eff_persistence_ = 0.0;
  bool eff_metric_drift_ = false;
  SpatialValueAndGradFn custom_vg_fn_;
};

}  // namespace ferminet::vmc
