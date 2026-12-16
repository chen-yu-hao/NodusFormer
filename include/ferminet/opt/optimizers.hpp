#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/opt/gram.hpp"
#include "ferminet/opt/preconditioners.hpp"
#include "ferminet/opt/rnc.hpp"
#include "ferminet/opt/schedules.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::opt {

// =============================================================================
// Common Optimizer Step Telemetry
// =============================================================================

struct OptimizerStepStats {
  std::int64_t step = 0;
  double loss_re = 0.0;
  double loss_im = 0.0;
  double variance = 0.0;
  double learning_rate = 0.0;
  double damping = 0.0;
  double momentum = 0.0;
  double alpha = 0.0;
  double trust_scale = 1.0;
  double buffer_scale = 1.0;
  double norm_constraint = 0.0;
  double step_norm = 0.0;
  double fs_norm_sq = 0.0;
  double precond_norm_sq = 0.0;
  double phi_norm_sq = 0.0;
  double gram_trace_mean = 0.0;
  double gauge_alpha_norm_sq = 0.0;
  double oos_fs_norm = 0.0;
  bool nan_rolled_back = false;
  RncDiagnostics rnc{};
};

/// EKFAC eigenbasis diagonal calibration mode (`ekspring.py` `VALID_EKFAC_MODES`).
enum class EkfacMode {
  TraceMatched,  ///< Per-block trace-matched to KFAC block trace (`tr(ek_tm) == tr(kfac_diag)`)
  FloorKfac,     ///< Elementwise `max(ekfac_hat, kfac_diag)`
  Raw,           ///< Raw empirical squared eigenbasis score EMA `ekfac_hat`
};

// =============================================================================
// 1. First-Order Optimizers: Adam & LAMB (`train.py:1406-1417`)
// =============================================================================

struct AdamConfig {
  LrScheduleConfig lr{};
  double b1 = 0.9;
  double b2 = 0.999;
  double eps = 1.0e-8;
  double eps_root = 0.0;
};

struct AdamState {
  std::int64_t step = 0;
  std::vector<double> mu;  ///< First moment `[P]`
  std::vector<double> nu;  ///< Second moment `[P]`

  void init(std::size_t num_params) {
    step = 0;
    mu.assign(num_params, 0.0);
    nu.assign(num_params, 0.0);
  }
};

class AdamOptimizer {
 public:
  explicit AdamOptimizer(AdamConfig cfg = {}) : cfg_(cfg) {}

  void init(std::size_t num_params) { state_.init(num_params); }

  OptimizerStepStats step(double* params_inout,
                          const double* grad,
                          std::size_t num_params,
                          double loss_re = 0.0,
                          double variance = 0.0);

  const AdamConfig& config() const noexcept { return cfg_; }
  AdamState& state() noexcept { return state_; }
  const AdamState& state() const noexcept { return state_; }

 private:
  AdamConfig cfg_;
  AdamState state_;
};

struct LambConfig {
  LrScheduleConfig lr{};
  double global_grad_clip = 1.0;
  double b1 = 0.9;
  double b2 = 0.999;
  double eps = 1.0e-7;
};

class LambOptimizer {
 public:
  explicit LambOptimizer(LambConfig cfg = {},
                         std::vector<ParamBlockMeta> blocks = {})
      : cfg_(cfg), blocks_(std::move(blocks)) {}

  void init(std::size_t num_params) { state_.init(num_params); }

  void set_blocks(std::vector<ParamBlockMeta> blocks) { blocks_ = std::move(blocks); }

  OptimizerStepStats step(double* params_inout,
                          const double* grad,
                          std::size_t num_params,
                          double loss_re = 0.0,
                          double variance = 0.0);

  const LambConfig& config() const noexcept { return cfg_; }
  AdamState& state() noexcept { return state_; }
  const AdamState& state() const noexcept { return state_; }

 private:
  LambConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  AdamState state_;
};

// =============================================================================
// 2. Native C++ Kronecker-Factored Curvature Engine & KFAC Optimizer
// =============================================================================

/// Generic diagonal block estimation mode (`spec_opt_train.md` §4.3 Block Type 5).
enum class KfacGenericDiagMode {
  PerWalkerExact,  ///< `(2 / B) * sum_b (O_re_b^2 + O_im_b^2)` (unbiased per-walker Fisher diagonal)
  KfacJaxNaive,    ///< `(2 / B) * ((sum_b O_re_b)^2 + (sum_b O_im_b)^2)` (exact `kfac_jax.NaiveDiagonal`)
};

/// Auto-bias-corrected running average matching `kfac_jax.utils.WeightedMovingAverage`.
struct WeightedMovingAverage {
  double weight = 0.0;
  core::Tensor<double> value;

  void init_zeros(std::initializer_list<std::size_t> dims) {
    weight = 0.0;
    value.resize(dims, true);
  }

  void update(const double* batch_stat, double ema_old, double ema_new = 1.0);
};

/// Native C++ Kronecker-factored curvature estimator supporting all 5 `ParamBlockType`s
/// (`DenseKronecker`, `RepeatedDenseKronecker`, `QmcBlockedDense`, `ScaleShiftDiagonal`, `Diagonal`),
/// single-pass `KfacBlockAccumulator` collection, pi-adjusted Kronecker inverses, and EKFAC eigenbases!
class KfacCurvatureEstimator final : public KfacBlockAccumulator {
 public:
  KfacCurvatureEstimator() = default;

  KfacCurvatureEstimator(const std::vector<ParamBlockMeta>& blocks,
                         std::size_t num_params,
                         KfacGenericDiagMode generic_mode = KfacGenericDiagMode::PerWalkerExact);

  void init(const std::vector<ParamBlockMeta>& blocks,
            std::size_t num_params,
            KfacGenericDiagMode generic_mode = KfacGenericDiagMode::PerWalkerExact);

  std::size_t num_params() const noexcept { return num_params_; }
  std::size_t num_blocks() const noexcept { return blocks_.size(); }
  const std::vector<ParamBlockMeta>& blocks() const noexcept { return blocks_; }

  /// Clear scratch batch accumulators before iterating over walkers `0 .. B-1`.
  void begin_batch();

  // --- `KfacBlockAccumulator` single-walker callbacks ---
  void accumulate_dense(std::size_t block_idx,
                        core::ConstMatrixView X,
                        bool has_bias,
                        core::ConstMatrixView dY_re,
                        core::ConstMatrixView dY_im = {}) override;

  void accumulate_qmc_blocked_dense(std::size_t block_idx,
                                    std::size_t atom_idx,
                                    core::ConstMatrixView ae_atom,
                                    core::ConstMatrixView dY_re,
                                    core::ConstMatrixView dY_im = {}) override;

  void accumulate_diagonal(std::size_t block_idx,
                           const double* dparam_re,
                           const double* dparam_im,
                           std::size_t n) override;

  /// Merge worker batch statistics for a single block `block_idx` (thread-safe across distinct `block_idx`).
  void merge_block_from(std::size_t block_idx, const KfacCurvatureEstimator& worker);

  /// Merge batch statistics accumulated by a worker thread's `KfacCurvatureEstimator` into `*this`.
  void merge_batch_from(const KfacCurvatureEstimator& worker);

  /// Normalize accumulated batch statistics by `num_walkers` and update `WeightedMovingAverage`
  /// factors with `cov_ema_decay` (`ema_old = cov_ema_decay`, `ema_new = 1.0`).
  void finalize_batch_and_update_ema(std::size_t num_walkers, double cov_ema_decay);

  /// Update cached pi-adjusted Kronecker factor inverses with `identity_weight = damping + l2_reg`.
  void update_inverses(double identity_weight, core::Arena* scratch = nullptr);

  /// Apply cached `(F_KFAC + identity_weight * I)^{-1}` to `grad_in[0..P-1]` -> `precond_out[0..P-1]`.
  void apply_inverse(const double* grad_in, double* precond_out) const;

  /// Batched inverse apply across `M` rows: `Z_out[i] = (F_KFAC + id * I)^{-1} O_in[i]` (`[M, P]`).
  void apply_inverse_batch(core::ConstMatrixView O_in, core::MatrixView<double> Z_out) const;

  /// Apply damped forward operator `(F_KFAC + identity_weight * I) * vec_in` -> `fv_out[0..P-1]`
  /// (exact `power = +1` block curvature multiply used by K-SPRING `feff` trust-region metric).
  void apply_damped_forward(const double* vec_in,
                            double* fv_out,
                            double identity_weight) const;

  // --- EKFAC Kronecker Eigenbasis Operations (`ekspring.py` Traps A & B) ---

  /// Refresh orthonormal Kronecker eigenvectors `(Q_A, Q_G)` and 1D factor eigenvalues `(s_A, s_G)`.
  void update_eigenbases(core::Arena* scratch = nullptr);

  /// Whether `update_eigenbases()` has populated `(Q_A, Q_G, s_A, s_G)` since construction.
  /// Checkpoints do not serialize Kronecker EMAs/eigenbases, so a restored optimizer starts `false`.
  bool eigenbases_ready() const noexcept { return eigenbases_ready_; }

  /// Extract flat `[P]` KFAC eigenbasis diagonal (`scale * (s_A kron s_G)` / `scale * diag`).
  void extract_kfac_diag(double* kfac_diag_out) const;

  /// Compute exact 1D pi-adjusted Kronecker cross-damping `m_cross = max(m_pi - kfac_diag, id_w)`.
  void compute_pi_damping_cross(const double* kfac_diag,
                                double identity_weight,
                                double* m_cross_out) const;

  /// Calibrate raw EKFAC diagonal `ekfac_hat` against `kfac_diag` (`TraceMatched` | `FloorKfac` | `Raw`).
  void calibrate_ekfac_diag(const double* ekfac_hat,
                            const double* kfac_diag,
                            EkfacMode mode,
                            double* calibrated_out) const;

  /// Project parameter vector into Kronecker eigenbasis: `u_out = P_k^T * v_in` (`[P]`).
  void project_to_eigenbasis(const double* v_in, double* u_out) const;

  /// Project batch of `M` rows into Kronecker eigenbasis: `U_out = O_in * P_k` (`[M, P]`).
  void project_batch_to_eigenbasis(core::ConstMatrixView O_in,
                                   core::MatrixView<double> U_out) const;

  /// Lift vector from Kronecker eigenbasis back to parameter space: `v_out = P_k * u_in` (`[P]`).
  void lift_from_eigenbasis(const double* u_in, double* v_out) const;

  /// Override eigenvectors of block `block_idx` (used by unit tests to inject +/-1 column sign flips!).
  void flip_eigenbasis_signs_for_test(std::size_t block_idx, std::uint64_t seed);

  /// Inspect current EMA factor matrices `(A, G)` of a Kronecker block (for unit verification).
  const core::Tensor<double>& factor_A(std::size_t block_idx, std::size_t sub_idx = 0) const;
  const core::Tensor<double>& factor_G(std::size_t block_idx, std::size_t sub_idx = 0) const;
  const core::Tensor<double>& factor_diag(std::size_t block_idx) const;

 private:
  struct SubKroneckerState {
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    WeightedMovingAverage ema_a;
    WeightedMovingAverage ema_g;
    core::Tensor<double> batch_a;
    core::Tensor<double> batch_g;
    core::Tensor<double> inv_a_scaled;  ///< `s^{-1/2} * A_hat^{-1}`
    core::Tensor<double> inv_g_scaled;  ///< `s^{-1/2} * G_hat^{-1}`
    core::Tensor<double> eig_q_a;       ///< `[d_a, d_a]` orthonormal columns
    core::Tensor<double> eig_q_g;       ///< `[d_g, d_g]` orthonormal columns
    std::vector<double> eig_s_a;        ///< `[d_a]` non-negative factor eigenvalues
    std::vector<double> eig_s_g;        ///< `[d_g]` non-negative factor eigenvalues
  };

  struct BlockState {
    ParamBlockMeta meta;
    std::vector<SubKroneckerState> kron;  ///< Size 1 for Dense/RepeatedDense, `N_atom` for QmcBlockedDense
    WeightedMovingAverage ema_diag;
    core::Tensor<double> batch_diag_sq;   ///< `sum_b 2 * (dw_re^2 + dw_im^2)`
    core::Tensor<double> batch_sum_re;    ///< `sum_b dw_re` (for `KfacJaxNaive`)
    core::Tensor<double> batch_sum_im;    ///< `sum_b dw_im` (for `KfacJaxNaive`)
    std::vector<double> inv_diag;         ///< `1 / (D + id_weight)`
  };

  std::size_t num_params_ = 0;
  KfacGenericDiagMode generic_mode_ = KfacGenericDiagMode::PerWalkerExact;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<BlockState> states_;
  std::vector<bool> covered_mask_;  ///< Tracks any parameter indices not covered by `blocks_`
  WeightedMovingAverage uncovered_ema_;
  std::vector<double> uncovered_inv_;
  bool inverses_ready_ = false;
  bool eigenbases_ready_ = false;
};

struct KfacConfig {
  LrScheduleConfig lr{};
  double damping = 1.0e-3;
  double min_damping = 1.0e-4;
  double l2_reg = 0.0;
  double momentum = 0.0;
  double norm_constraint = 1.0e-3;
  double cov_ema_decay = 0.95;
  int cov_update_every = 1;
  int invert_every = 1;
  KfacGenericDiagMode generic_diag_mode = KfacGenericDiagMode::PerWalkerExact;
};

class KfacOptimizer {
 public:
  KfacOptimizer(KfacConfig cfg,
                const std::vector<ParamBlockMeta>& blocks,
                std::size_t num_params);

  KfacCurvatureEstimator& estimator() noexcept { return estimator_; }
  const KfacCurvatureEstimator& estimator() const noexcept { return estimator_; }

  /// Step from already-accumulated curvature batch (`finalize_batch_and_update_ema` called if `batch_walkers > 0`)
  /// and energy gradient `grad[0..P-1]`.
  OptimizerStepStats step_from_grad(double* params_inout,
                                    const double* grad,
                                    std::size_t batch_walkers = 0,
                                    double loss_re = 0.0,
                                    double variance = 0.0);

  /// Full fused 1-backward-pass VMC KFAC step on `Wavefunction`:
  /// Evaluates `eval_param_grad(..., &kfac_acc)` across all walkers in parallel (accumulating BOTH
  /// KFAC `(A, G)` statistics AND clipped-energy-weighted parameter gradient `grad` in ONE pass!).
  OptimizerStepStats step_wavefunction(Wavefunction& wf,
                                       core::ConstMatrixView positions,
                                       const double* local_energy_re,
                                       const double* local_energy_im = nullptr,
                                       double clip_local_energy = 5.0,
                                       bool clip_from_median = false,
                                       bool center_at_clipped_energy = true,
                                       int num_threads = 0);

  std::int64_t step_count() const noexcept { return step_; }
  const std::vector<double>& velocities() const noexcept { return velocities_; }
  std::vector<double>& velocities() noexcept { return velocities_; }
  void reset_velocity() noexcept { std::fill(velocities_.begin(), velocities_.end(), 0.0); }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }

 private:
  KfacConfig cfg_;
  KfacCurvatureEstimator estimator_;
  std::int64_t step_ = 0;
  std::size_t data_seen_ = 0;
  std::vector<double> velocities_;
  // Persistent per-thread scratch buffers (eliminates per-step `[B, P]` mmap & estimator allocs!):
  std::vector<KfacCurvatureEstimator> thread_accs_;
  std::vector<std::vector<double>> thread_grads_;
  std::vector<double> grad_buf_;
  std::vector<double> theta_buf_;
  std::vector<double> p_grad_buf_;
};

// =============================================================================
// 3. Enhanced Preconditioned SPRING & RNC-SPRING (`spring.py`)
// =============================================================================

struct SpringConfig {
  LrScheduleConfig lr{0.05, 1.0, 100000.0};
  double step_scale = 1.0;

  MomentumScheduleConfig momentum{0.99, 0.80, 200};
  DampingConfig damping{1.0e-3, DampingMode::Fixed, 1.0e-5, 1.0e-1, 0.0, 10000.0, 1.0e-3, 0.95};
  DiagPrecondConfig precond{0.25, 0.95, 1.0e-8, false, true};
  GramConfig gram{};

  double norm_constraint = 1.0e-3;
  TrustRegionMetric trust_region_metric = TrustRegionMetric::FubiniStudy;
  bool constrain_momentum = true;

  double clip_local_energy = 5.0;
  bool clip_from_median = false;
  bool center_at_clipped_energy = true;

  double weight_decay = 0.0;
  WeightDecayMode weight_decay_mode = WeightDecayMode::Nullspace;

  RncConfig rnc{};
};

struct SpringState {
  std::int64_t step = 0;
  std::vector<double> phi;              ///< `[P]` carried Kaczmarz velocity `phi_{t-1}`
  std::vector<double> diag_fisher_ema;  ///< `[P]` running EMA of diagonal QGT
  std::vector<double> anchor_params;    ///< `[P]` initial anchor `theta_0` (`NullspaceAnchor`)

  void init(std::size_t num_params,
            const double* init_params = nullptr,
            bool save_anchor = false) {
    step = 0;
    phi.assign(num_params, 0.0);
    diag_fisher_ema.assign(num_params, 0.0);
    if (save_anchor && init_params != nullptr) {
      anchor_params.assign(init_params, init_params + num_params);
    } else {
      anchor_params.clear();
    }
  }
};

class SpringOptimizer {
 public:
  explicit SpringOptimizer(SpringConfig cfg = {},
                           std::vector<ParamBlockMeta> blocks = {});

  void init(std::size_t num_params, const double* init_params = nullptr);

  /// Core step from arbitrary `WalkerScoreProvider` (`MatrixScoreProvider` or `WavefunctionScoreProvider`)
  /// and unclipped local energies `local_energy_re` (`[B]`, plus optional `local_energy_im` and `walker_weights`).
  OptimizerStepStats step(double* params_inout,
                          const WalkerScoreProvider& score_provider,
                          const double* local_energy_re,
                          const double* local_energy_im = nullptr,
                          const double* walker_weights = nullptr,
                          const RncCurveEvaluator* rnc_evaluator = nullptr,
                          core::PCG64* rng = nullptr,
                          GramWorkspace* workspace_out = nullptr);

  /// Convenience step directly on a `Wavefunction` and walker positions `[B, D]`.
  OptimizerStepStats step_wavefunction(Wavefunction& wf,
                                       core::ConstMatrixView positions,
                                       const double* local_energy_re,
                                       const double* local_energy_im = nullptr,
                                       const double* walker_weights = nullptr,
                                       core::PCG64* rng = nullptr,
                                       int num_threads = 0);

  const SpringConfig& config() const noexcept { return cfg_; }
  SpringState& state() noexcept { return state_; }
  const SpringState& state() const noexcept { return state_; }
  void reset_velocity() noexcept { std::fill(state_.phi.begin(), state_.phi.end(), 0.0); }

 private:
  SpringConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> wd_mask_;
  SpringState state_;
  GramWorkspace workspace_cache_;  ///< Persistent workspace avoiding `[M, P]` mmap/munmap per step!
  std::vector<double> ema_backup_buf_;
  std::vector<double> delta1_buf_;
  std::vector<double> o_bar_delta1_buf_;
  std::vector<double> delta_theta_buf_;
  std::vector<double> phi_next_buf_;
  std::vector<double> w_wd_buf_;
  std::vector<double> v_wd_buf_;
  std::vector<double> theta_buf_;
};

// =============================================================================
// 4. Convex Woodbury Kronecker-Preconditioned SPRING (`K-SPRING`, `kspring.py`)
// =============================================================================

struct KSpringConfig {
  LrScheduleConfig lr{0.05, 1.0, 100000.0};
  double step_scale = 1.0;

  std::size_t subsample_size = 128;
  AlphaScheduleConfig alpha{0.8, AlphaScheduleMode::Fixed, 0.2, 1.0, 10000.0};
  double momentum = 0.9;

  DampingConfig damping{1.0e-3, DampingMode::Fixed, 1.0e-5, 1.0e-1, 0.0, 10000.0, 1.0e-3, 0.95};
  double l2_reg = 0.0;
  double cov_ema_decay = 0.95;
  int cov_update_every = 1;
  int invert_every = 5;

  double norm_constraint = 1.0e-3;
  TrustRegionMetric trust_region_metric = TrustRegionMetric::Feff;
  bool constrain_momentum = true;
  bool disjoint_grad = false;

  SolverType solver = SolverType::Cholesky;
  double mean_score_weight = 0.0;

  double clip_local_energy = 5.0;
  bool clip_from_median = false;
  bool center_at_clipped_energy = true;

  double weight_decay = 0.0;
  WeightDecayMode weight_decay_mode = WeightDecayMode::Nullspace;

  RncConfig rnc{};  ///< Supports `order == 1` or `2` (zero-extra-Cholesky Woodbury RNC)
};

struct KSpringState {
  std::int64_t step = 0;
  std::vector<double> velocity;       ///< `[P]` Heavy-ball velocity `v_{t-1}`
  std::vector<double> anchor_params;  ///< `[P]` optional anchor
};

class KSpringOptimizer {
 public:
  KSpringOptimizer(KSpringConfig cfg,
                   const std::vector<ParamBlockMeta>& blocks,
                   std::size_t num_params,
                   const double* init_params = nullptr);

  KfacCurvatureEstimator& estimator() noexcept { return estimator_; }
  const KfacCurvatureEstimator& estimator() const noexcept { return estimator_; }

  /// Step from full-batch gradient `grad_all` (`evaluate_loss` convention!), subsample uncentered
  /// Jacobians `O_sub_re` (`[r, P]`, optional `O_sub_im`), and optional local energies (for `disjoint_grad`).
  OptimizerStepStats step_from_subsample(double* params_inout,
                                         const double* grad_all,
                                         core::ConstMatrixView O_sub_re,
                                         core::ConstMatrixView O_sub_im,
                                         std::size_t full_batch_walkers,
                                         bool kfac_stats_accumulated,
                                         double loss_re = 0.0,
                                         double variance = 0.0,
                                         const LocalEnergyClipResult* full_clip = nullptr,
                                         const std::size_t* sub_indices = nullptr,
                                         const RncCurveEvaluator* sub_rnc_eval = nullptr);

  /// End-to-end step on `Wavefunction` + walker positions `[B, D]`.
  OptimizerStepStats step_wavefunction(Wavefunction& wf,
                                       core::ConstMatrixView positions,
                                       const double* local_energy_re,
                                       const double* local_energy_im = nullptr,
                                       int num_threads = 0);

  const KSpringConfig& config() const noexcept { return cfg_; }
  KSpringState& state() noexcept { return state_; }
  const KSpringState& state() const noexcept { return state_; }
  void reset_velocity() noexcept { std::fill(state_.velocity.begin(), state_.velocity.end(), 0.0); }

 private:
  KSpringConfig cfg_;
  KfacCurvatureEstimator estimator_;
  std::vector<double> wd_mask_;
  KSpringState state_;
  std::vector<KfacCurvatureEstimator> thread_accs_;
  core::Tensor<double> O_re_buf_;
  core::Tensor<double> O_im_buf_;
};

// =============================================================================
// 5. Whitened Predictive-Residual EK-SPRING (`ekspring.py`)
// =============================================================================

enum class SubsampleMode {
  JitteredStratified,
  Contiguous,
};

enum class MomentumGainMode {
  Calibrated,  ///< `1 - mu_gain = 1 + rho_t * (1 - mu_t)` (unit gain at `sigma=1`, `1 + 1/(rho*(1-mu))` on `ker(A_r)`)
  Ema,         ///< `1 - mu_gain = 1 - mu_t` (`1/rho` on `ker(A_r)`)
  UnitEma,     ///< `1 - mu_gain = rho_t * (1 - mu_t)` (`s_g = 1 - mu_t`: exact unit gain on `ker(A_r)` & `(1-mu)/(1+mu)` var reduction)
};

struct EkSpringConfig {
  LrScheduleConfig lr{0.05, 1.0, 100000.0};
  double step_scale = 1.0;
  double lr_damping_coscale = 0.0;          ///< EK-SPRING v3 co-scaling exponent `theta`: `eff_lr *= (lam_base/lam_0)^theta` (`0` = off)
  double damping_noise_floor_scale = 0.0;   ///< Optional batch-/variance-invariant noise floor `c_sigma * sqrt(ref_var / B)` (`0` = off)

  std::size_t subsample_size = 128;
  SubsampleMode subsample_mode = SubsampleMode::JitteredStratified;
  AlphaScheduleConfig alpha{0.20, AlphaScheduleMode::Fixed, 0.05, 1.0, 10000.0};

  MomentumScheduleConfig momentum{0.92, 0.0, 200};
  MomentumGainMode momentum_gain_mode = MomentumGainMode::UnitEma;

  DampingConfig damping{1.0e-3, DampingMode::Adaptive, 5.0e-4, 100.0, 0.0, 10000.0, 1.0e-3, 0.95};
  double l2_reg = 0.0;

  double cov_ema_decay = 0.95;
  int cov_update_every = 5;
  int eig_update_every = 25;
  int cov_warmup_steps = 50;
  bool use_ekfac = true;

  bool should_update_cov(std::int64_t t) const noexcept {
    if (t < std::max(cov_warmup_steps, 0)) return true;
    return (t % std::max(cov_update_every, 1)) == 0;
  }

  bool should_update_eig(std::int64_t t) const noexcept {
    const int e = std::max(eig_update_every, 1);
    if (t == 0 || e <= 1) return true;
    // Cold-start logarithmic eigenbasis refresh (skips t=1 to keep sign-flip tests valid).
    if (t < e && (t == 2 || t == 4 || t == 8 || t == 16)) return true;
    return (t % e) == 0;
  }
  EkfacMode ekfac_mode = EkfacMode::TraceMatched;
  bool use_pi_damping = true;
  double ekfac_ema_decay = 0.95;
  bool diag_raw_ekfac = false;               ///< Skip uncentered TraceMatched/pi_damping on Diagonal/ScaleShift blocks (unfreezes Jastrow)
  double envelope_pi_damping_mult = 1.0;     ///< Additive damping multiplier on `envelope*/pi` Diagonal blocks (`1.0` = off)
  double envelope_sigma_damping_mult = 1.0;  ///< Additive damping multiplier on `envelope*/sigma` Diagonal blocks (`1.0` = off)
  double det_weights_damping_mult = 1.0;     ///< Additive damping multiplier on `det_log_weights` Diagonal blocks (`1.0` = off)
  double lowrank_v_damping_mult = 1.0;       ///< Additive damping multiplier on `lowrank_v` Diagonal blocks (`1.0` = off)
  double det_weights_wd = 0.0;               ///< Optional decoupled L2 decay rate on `det_log_weights` (`0.0` = off)

  CosineAnnealConfig norm_anneal{1.0e-3, 1.0e-3, 10000};
  TrustRegionMetric trust_region_mode = TrustRegionMetric::HybridKl;
  bool use_oos_trust_region = true;
  std::size_t oos_subsample_size = 0;  ///< `0` -> matches `subsample_size`
  double oos_fs_scale = 2.2;
  bool constrain_momentum = true;
  double anti_windup_factor = 1.0;
  bool disjoint_grad = false;

  SolverType solver = SolverType::Cholesky;
  double mean_score_weight = 0.0;

  double clip_local_energy = 5.0;
  bool clip_from_median = false;
  bool center_at_clipped_energy = true;

  double weight_decay = 0.0;
  WeightDecayMode weight_decay_mode = WeightDecayMode::Decoupled;

  bool use_geodesic = true;
  double geodesic_max_ratio = 0.5;
  std::int64_t geodesic_warmup_steps = 100;
  RncConfig geodesic_guard{2, 0.5, 0.25, true, 0.85, 0.5, 2, 0.5, 0.25, 100};
};

struct EkSpringState {
  std::int64_t step = 0;
  std::int64_t ekfac_step = 0;
  std::vector<double> velocity;        ///< `[P]` primal-space velocity `v_{k-1}` (sign-flip invariant!)
  std::vector<double> kfac_diag;       ///< `[P]` cached KFAC eigenbasis diagonal
  std::vector<double> ekfac_diag_ema;  ///< `[P]` running EMA of eigenbasis squared scores `Lambda_k`
  AdaptiveVarState adaptive_var{};
  std::vector<double> anchor_params;
};

class EkSpringOptimizer {
 public:
  EkSpringOptimizer(EkSpringConfig cfg,
                    const std::vector<ParamBlockMeta>& blocks,
                    std::size_t num_params,
                    const double* init_params = nullptr);

  virtual ~EkSpringOptimizer() = default;

  KfacCurvatureEstimator& estimator() noexcept { return estimator_; }
  const KfacCurvatureEstimator& estimator() const noexcept { return estimator_; }

  /// Step from full-batch gradient `grad_all` and subsample uncentered Jacobians `O_sub_re` (`[r, P]`).
  /// If `skip_eigen_refresh == true`, keeps current `estimator_` eigenbasis untouched (used by sign-flip tests).
  /// Optional `O_oos_re` (`[r_oos, P]`) supplies disjoint out-of-sample scores for `use_oos_trust_region`.
  OptimizerStepStats step_from_subsample(double* params_inout,
                                         const double* grad_all,
                                         core::ConstMatrixView O_sub_re,
                                         core::ConstMatrixView O_sub_im,
                                         std::size_t full_batch_walkers,
                                         bool kfac_stats_accumulated,
                                         double loss_re = 0.0,
                                         double clipped_variance = 0.0,
                                         const LocalEnergyClipResult* full_clip = nullptr,
                                         const std::size_t* sub_indices = nullptr,
                                         const RncCurveEvaluator* sub_geodesic_eval = nullptr,
                                         bool skip_eigen_refresh = false,
                                         core::ConstMatrixView O_oos_re = {},
                                         core::ConstMatrixView O_oos_im = {});

  /// End-to-end step on `Wavefunction` + walker positions `[B, D]`.
  OptimizerStepStats step_wavefunction(Wavefunction& wf,
                                       core::ConstMatrixView positions,
                                       const double* local_energy_re,
                                       const double* local_energy_im = nullptr,
                                       std::uint64_t base_seed = 42,
                                       int num_threads = 0);

  const EkSpringConfig& config() const noexcept { return cfg_; }
  EkSpringState& state() noexcept { return state_; }
  const EkSpringState& state() const noexcept { return state_; }
  void reset_velocity() noexcept { std::fill(state_.velocity.begin(), state_.velocity.end(), 0.0); }

  /// Frozen-parameter curvature EMA warmup (finalizes accumulated KFAC stats & optionally refreshes
  /// eigenbases without modifying parameters or advancing `state_.step`).
  void warmup_curvature(std::size_t full_batch_walkers, bool refresh_eigenbases);

 private:
  EkSpringConfig cfg_;
  KfacCurvatureEstimator estimator_;
  std::vector<double> wd_mask_;
  std::vector<std::uint8_t> diag_mask_;
  std::vector<double> damp_mult_;
  std::vector<std::pair<std::size_t, std::size_t>> det_weight_spans_;
  EkSpringState state_;
  std::vector<KfacCurvatureEstimator> thread_accs_;
  core::Tensor<double> O_re_buf_;
  core::Tensor<double> O_im_buf_;
};

/// Build per-parameter diagonal-block mask (`1` for `Diagonal`/`ScaleShiftDiagonal`, `0` otherwise),
/// per-parameter damping multipliers (`1.0` default; `env_pi_mult` on `envelope*/pi`,
/// `env_sigma_mult` on `envelope*/sigma`, `det_weights_mult` on `det_log_weights`,
/// `lowrank_v_mult` on `lowrank_v` Diagonal blocks),
/// and optional `(offset, length)` spans of `det_log_weights` blocks.
inline void build_ekspring_diag_masks(
    const std::vector<ParamBlockMeta>& blocks,
    std::size_t num_params,
    double env_pi_mult,
    double env_sigma_mult,
    std::vector<std::uint8_t>& diag_mask_out,
    std::vector<double>& damp_mult_out,
    double det_weights_mult = 1.0,
    std::vector<std::pair<std::size_t, std::size_t>>* det_weight_spans_out = nullptr,
    double lowrank_v_mult = 1.0) {
  diag_mask_out.assign(num_params, 0u);
  damp_mult_out.assign(num_params, 1.0);
  if (det_weight_spans_out != nullptr) det_weight_spans_out->clear();
  auto ends_with = [](const std::string& s, const char* suf, std::size_t n) {
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
  };
  for (const auto& blk : blocks) {
    const bool is_diag = (blk.kfac_type == ParamBlockType::Diagonal ||
                          blk.kfac_type == ParamBlockType::ScaleShiftDiagonal);
    if (!is_diag || blk.offset >= num_params || blk.size == 0) continue;
    const std::size_t end = std::min(blk.offset + blk.size, num_params);
    for (std::size_t j = blk.offset; j < end; ++j) {
      diag_mask_out[j] = 1u;
    }
    if (blk.kfac_type == ParamBlockType::Diagonal) {
      std::string lower = blk.name;
      for (char& ch : lower) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
      }
      double mult = 1.0;
      const bool is_det_weights = (lower == "det_log_weights") ||
                                  (lower.find("det_log_weights") != std::string::npos) ||
                                  (lower == "det_weights") ||
                                  ends_with(lower, "/det_weights", 12);
      const bool is_lowrank_v = (lower == "lowrank_v") ||
                                (lower.find("lowrank_v") != std::string::npos);
      if (is_det_weights) {
        if (det_weight_spans_out != nullptr) {
          det_weight_spans_out->emplace_back(blk.offset, end - blk.offset);
        }
        if (det_weights_mult > 0.0) mult = det_weights_mult;
      } else if (is_lowrank_v) {
        if (lowrank_v_mult > 0.0) mult = lowrank_v_mult;
      } else if (lower.find("envelope") != std::string::npos) {
        const bool is_pi = ends_with(lower, "/pi", 3) ||
                           (lower.find("/pi/") != std::string::npos) ||
                           ends_with(lower, "_pi", 3);
        const bool is_sigma = ends_with(lower, "/sigma", 6) ||
                              (lower.find("/sigma/") != std::string::npos) ||
                              ends_with(lower, "_sigma", 6);
        if (is_pi && env_pi_mult > 0.0) {
          mult = env_pi_mult;
        } else if (is_sigma && env_sigma_mult > 0.0) {
          mult = env_sigma_mult;
        }
      }
      if (mult != 1.0) {
        for (std::size_t j = blk.offset; j < end; ++j) {
          damp_mult_out[j] = mult;
        }
      }
    }
  }
}

/// `proximal_ekspring` alias (`ekspring.py` `ProximalEkSpringOptimizer`).
class ProximalEkSpringOptimizer final : public EkSpringOptimizer {
 public:
  using EkSpringOptimizer::EkSpringOptimizer;
};

/// Universal Progressive Fubini-Study-Matched Adam-EK-SPRING configuration
/// (`optim.optimizer = "adam_ekspring"`).
///
/// Automatically transitions from exact EK-SPRING v2 Kaczmarz natural gradient in early high-SNR
/// descent (`w_t -> 0`) to scale-invariant, Fubini-Study-radius-matched Adam-EK-SPRING in mid/late
/// correlation plateaus (`w_t -> 1`), eliminating per-stage and per-molecule `norm_constraint`
/// tuning while preserving exact EK-SPRING v2 parity at `q_max = 0`.
struct AdamEkSpringConfig {
  double b1 = 0.9;                ///< First-moment EMA decay on unit-FS `p_hat = p_t / ||p_t||_{F_eff}`
  double b2 = 0.99;               ///< Second-moment EMA decay on `p_hat^2`
  double eps_rel = 1.0e-3;        ///< Scale-invariant relative floor on `sqrt(v_hat_j / v_bar)`
  double q_max = 0.5;             ///< Max Adam exponent (`0` = exact EK-SPRING v2, `0.5` = full Adam)
  double rho_0 = 0.065;           ///< Dimensionless FS trust-region threshold `r_ek / sqrt(nc_max)`
  double rho_ema_decay = 0.90;    ///< EMA smoothing for dimensionless utilization `rho_t`
  double adam_damping = 1.0e-3;   ///< Target damping floor as `w_t -> 1` (ramped as `w_t^2`)
  double fs_scale = 1.4;          ///< Target FS radius multiplier on `r_ek` as `w_t -> 1`
  double oos_fs_scale_adam = 1.2; ///< OOS empirical FS guard multiplier as `w_t -> 1`
  bool progressive = true;        ///< `true`: auto `w_t in [0, 1]`; `false`: fixed `w_t = 1 - b2^k`
};

struct AdamEkSpringState {
  std::int64_t adam_step = 0;
  double nat_fs_ratio_ema = -1.0;  ///< `< 0` -> uninitialized
  double last_prog_w = 0.0;
  std::vector<double> mu;          ///< `[P]` FP64 first moment `m_t`
  std::vector<double> nu;          ///< `[P]` FP64 second moment `v_t`
};

}  // namespace ferminet::opt
