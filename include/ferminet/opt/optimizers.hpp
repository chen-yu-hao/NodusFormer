#pragma once

#include <algorithm>
#include <cmath>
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
  double ps_clip_ess_ratio = 1.0;
  double prime_rho_range = 0.0;
  double prime_cos_theta = 0.0;
  double prime_d_eff = 0.0;
  double ms_sr_lambda_bar = 0.0;
  double fs_sgld_radius = 0.0;
  int r2_history_slots = 0;
  double r2_cos_ema = 0.0;
  double r2_r_spike = 1.0;
  double r2_r_prog = 1.0;
  bool nan_rolled_back = false;
  RncDiagnostics rnc{};
};

/// Configuration for Round-2 surgical CUDA breakthroughs (all strictly OFF by default -> 100% parity):
///   #R1. History-EK-SPRING (geodesic-decayed sliding-window QGT) + Rank-1 Mean-Score Gauge Lock
///   #R2. PT-Tempering (zero-extra-eval multi-rung parallel tempering + stratified Born weights)
///   #R3. SNR-2Way-TR (two-way fast/slow dual-EMA damping + directional-SNR & OOS trust region)
struct Round2OptConfig {
  // #R1: History-EK-SPRING + Rank-1 Mean-Score Gauge Lock
  int history_len = 0;             ///< 0 = off; >= 1 enables sliding-window History-EK-SPRING
  double history_gamma = 0.80;     ///< Geometric per-step decay gamma in (0, 1]
  double history_sigma_fs = 0.12;  ///< Cumulative FS travel decay scale sigma_FS > 0
  double gauge_weight = 0.0;       ///< Rank-1 mean-score gauge lock weight gamma_gauge (>= 0; 0 = off)

  // #R2: Zero-Extra-Eval Multi-Rung Parallel Tempering + Inverse-Variance Stratified Born
  int pt_rungs = 0;              ///< <= 1 disables PT-Tempering; >= 2 splits B into L geometric rungs
  double pt_gamma_init = 0.90;   ///< Initial geometric rung ratio alpha_l = 2 * gamma^l
  double pt_gamma_min = 0.70;    ///< Minimum adaptive gamma_pt
  double pt_target_swap = 0.40;  ///< Target adjacent-rung swap acceptance A_swap^*
  double pt_ctrl_gain = 0.05;    ///< Feedback controller gain on gamma_pt
  double pt_anneal_frac = 0.85;  ///< Fraction of horizon before annealing gamma_pt -> 1.0
  double pt_logw_clip = 6.0;     ///< Median-relative upper log-weight clip on hot rungs (<= 0 disables)

  // #R3: Two-Way Dual-EMA Damping + Directional-SNR Adaptive Trust Region (SNR-2Way-TR)
  bool two_way_damping = false;       ///< Enable two-way fast/slow dual-EMA damping
  double damping_min = 1.0e-4;        ///< Lower floor on two-way damping lambda_t
  double damping_max = 5.0e-2;        ///< Upper ceiling on two-way damping lambda_t
  bool snr_trust_region = false;      ///< Enable directional-persistence SNR + OOS adaptive nc_t
  double nc_min = 2.0e-4;             ///< Lower bound on SNR trust-region norm_constraint
  double nc_max = 4.0e-3;             ///< Upper bound on SNR trust-region norm_constraint
  double snr_c_lo = 0.05;             ///< Lower cosine persistence threshold
  double snr_c_hi = 0.60;             ///< Upper cosine persistence threshold
  double snr_oos_cap = 2.0;           ///< OOS distortion ratio triggering 0.85 contraction
  double snr_polish_frac = 0.20;      ///< Final cosine-cap polish fraction down to nc_min
  int snr_warmup_steps = 5;           ///< Warmup steps before anchoring v_0 for two-way damping
  std::int64_t total_iterations = 0;  ///< Schedule horizon (<= 0 auto-resolved from optim.iterations / run)

  bool history_active() const noexcept { return history_len > 0 || gauge_weight > 0.0; }
  bool pt_active() const noexcept { return pt_rungs >= 2; }
  bool any_enabled() const noexcept { return history_active() || pt_active() || two_way_damping || snr_trust_region; }
};

/// Persistent state for #R3 Two-Way Dual-EMA Damping & Directional-SNR Adaptive Trust Region.
struct Round2AdaptiveState {
  double v_fast = 0.0;
  double v_slow = 0.0;
  double v_0 = 0.0;
  int var_steps = 0;
  double last_r_spike = 1.0;
  double last_r_prog = 1.0;
  bool initialized = false;

  double cos_ema = 0.0;
  bool cos_initialized = false;
  double nc_dyn = 0.0;
  bool nc_initialized = false;
};

/// Configuration for orthogonal zero-extra-E_L-cost robust/adaptive SR breakthroughs
/// (PS-Clip Huber-IRLS, Multi-Shift LOO/GCV Spectral Filtering, PRIME-SR Adaptive Momentum,
///  and Fubini-Study Preconditioned Langevin + Cyclical SGDR Basin Hopping).
/// All flags default to OFF so existing baseline behavior is 100% unchanged.
struct RobustOptConfig {
  // #1. PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting
  bool ps_clip = false;
  double ps_clip_c_o = 5.0;       ///< Score threshold multiplier on 1.4826*MAD(s)
  double ps_clip_c_e = 5.0;       ///< Energy threshold multiplier on TV(E_L)
  double ps_clip_ess_min = 0.85;  ///< Minimum ESS(p_tilde)/B safeguard (raise c_O if lower)

  // #3a. Multi-Shift LOO/GCV Spectral Filtering (MS-SR)
  bool ms_sr = false;
  int ms_sr_k = 5;                   ///< Number of spectrum-adaptive shifts K (default 5)
  double ms_sr_lambda_min = 1.0e-6;  ///< Lower floor on spectrum-adaptive shifts lambda_m
  bool ms_sr_use_gcv = false;        ///< Use GCV softmax fallback instead of exact LOO simplex QP

  // #3b. PRIME-SR Adaptive Momentum
  bool prime_momentum = false;
  double prime_c0 = 0.25;              ///< Effective-dimension weight c_0 in [0.1, 0.5]
  double prime_mu_max = 0.985;         ///< Maximum adaptive momentum mu_max
  double prime_beta = 0.20;            ///< EMA smoothing rate beta_mu
  double prime_restart_cos = -0.10;    ///< Cosine alignment threshold triggering FS momentum restart
  double prime_restart_factor = 0.25;  ///< Momentum decay factor on FS momentum restart

  // #4a. Fubini-Study Preconditioned Langevin Noise (FS-SGLD)
  bool fs_sgld = false;
  double fs_sgld_sigma0 = 0.35;                ///< Initial FS noise radius fraction of sqrt(nc_t)
  double fs_sgld_max_radius = 0.03;            ///< Hard safeguard cap on sigma_FS(t)*sqrt(nc_t) (<=0 disables)
  double fs_sgld_polish_frac = 0.30;           ///< Final noiseless polish fraction (when sgdr_cycles <= 1)
  std::uint64_t fs_sgld_seed = 0x561D0001ULL;  ///< Base RNG seed for FS-SGLD noise draws

  // #4b. Cyclical SGDR Warm-Restart Basin Hopping
  int sgdr_cycles = 0;                ///< <= 1 disables cyclical SGDR; >= 2 enables M_cyc cosine cycles
  double sgdr_cycle_mult = 1.5;       ///< Geometric cycle-length growth factor (>= 1.0)
  double sgdr_lr_min_ratio = 0.10;    ///< Minimum cosine LR ratio at cycle end in [0, 1]
  bool sgdr_reset_velocity = true;    ///< Reset optimizer velocity/momentum buffer at cycle starts
  bool sgdr_best_restore = true;      ///< Track best-basin EMA energy and restore if cycle worsened
  double sgdr_ema_alpha = 0.10;       ///< Running EMA smoothing for per-cycle basin energy tracking
  int sgdr_eval_warmup = 5;           ///< Minimum steps in cycle before recording best basin
  std::int64_t total_iterations = 0;  ///< Schedule horizon (<=0 uses optim.iterations / run steps)

  bool any_enabled() const noexcept { return ps_clip || ms_sr || prime_momentum || fs_sgld || (sgdr_cycles >= 2); }
};

struct SgdrScheduleInfo {
  int cycle_idx = 0;
  int num_cycles = 1;
  bool is_cycle_start = false;
  bool is_cycle_end = false;
  bool is_polish_cycle = false;
  double tau_cycle = 0.0;
  double lr_mult = 1.0;
  double sigma_fs = 0.0;
};

inline SgdrScheduleInfo eval_sgdr_schedule(std::int64_t step,
                                           std::int64_t total_iters,
                                           const RobustOptConfig& rcfg) noexcept {
  constexpr double kPi = 3.141592653589793238462643383279502884;
  SgdrScheduleInfo info{};
  const std::int64_t T = (total_iters > 0) ? total_iters : ((rcfg.total_iterations > 0) ? rcfg.total_iterations : 1000);
  const std::int64_t t = (step < 0) ? 0 : step;

  if (rcfg.sgdr_cycles >= 2) {
    const int M = rcfg.sgdr_cycles;
    info.num_cycles = M;
    const double mult = (rcfg.sgdr_cycle_mult >= 1.0) ? rcfg.sgdr_cycle_mult : 1.0;
    const double lr_min =
        (rcfg.sgdr_lr_min_ratio < 0.0) ? 0.0 : ((rcfg.sgdr_lr_min_ratio > 1.0) ? 1.0 : rcfg.sgdr_lr_min_ratio);

    double total_w = 0.0;
    double w_cur = 1.0;
    for (int c = 0; c < M; ++c) {
      total_w += w_cur;
      w_cur *= mult;
    }
    const double mult_eff = (std::isfinite(total_w) && total_w > 0.0) ? mult : 1.0;
    if (mult_eff == 1.0 && (!std::isfinite(total_w) || total_w <= 0.0)) {
      total_w = static_cast<double>(M);
    }

    std::int64_t b_start = 0;
    std::int64_t b_end = T;
    int found_c = M - 1;
    double cum_w = 0.0;
    w_cur = 1.0;
    std::int64_t prev_b = 0;
    for (int c = 0; c < M; ++c) {
      cum_w += w_cur;
      w_cur *= mult_eff;
      std::int64_t next_b =
          (c == M - 1) ? T : static_cast<std::int64_t>(std::llround(static_cast<double>(T) * (cum_w / total_w)));
      if (T >= M) {
        const std::int64_t min_next = prev_b + 1;
        const std::int64_t max_next = T - static_cast<std::int64_t>(M - 1 - c);
        if (next_b < min_next)
          next_b = min_next;
        if (next_b > max_next)
          next_b = max_next;
      } else {
        if (next_b < prev_b)
          next_b = prev_b;
        if (next_b > T)
          next_b = T;
      }
      if (t < next_b || c == M - 1) {
        found_c = c;
        b_start = prev_b;
        b_end = next_b;
        break;
      }
      prev_b = next_b;
    }

    info.cycle_idx = found_c;
    info.is_cycle_start = (found_c > 0 && t == b_start);
    info.is_cycle_end = (b_end > b_start && (t + 1) == b_end);
    info.is_polish_cycle = (found_c == M - 1);
    const std::int64_t len = (b_end > b_start) ? (b_end - b_start) : 1;
    const std::int64_t pos = (t >= b_start) ? ((t < b_end) ? (t - b_start) : (len - 1)) : 0;
    const double tau = (len > 1) ? (static_cast<double>(pos) / static_cast<double>(len - 1)) : 1.0;
    info.tau_cycle = (tau < 0.0) ? 0.0 : ((tau > 1.0) ? 1.0 : tau);
    const double cos_half = 0.5 * (1.0 + std::cos(kPi * info.tau_cycle));
    info.lr_mult = lr_min + (1.0 - lr_min) * cos_half;
    if (rcfg.fs_sgld && !info.is_polish_cycle && rcfg.fs_sgld_sigma0 > 0.0) {
      info.sigma_fs = rcfg.fs_sgld_sigma0 * cos_half;
    } else {
      info.sigma_fs = 0.0;
    }
    return info;
  }

  // Standalone FS-SGLD without cyclical SGDR: cosine anneal over (1 - polish_frac)*T, then 0.
  info.cycle_idx = 0;
  info.num_cycles = 1;
  info.lr_mult = 1.0;
  if (rcfg.fs_sgld && rcfg.fs_sgld_sigma0 > 0.0) {
    const double pf =
        (rcfg.fs_sgld_polish_frac < 0.0) ? 0.0 : ((rcfg.fs_sgld_polish_frac > 1.0) ? 1.0 : rcfg.fs_sgld_polish_frac);
    const std::int64_t t_noise = static_cast<std::int64_t>(std::floor((1.0 - pf) * static_cast<double>(T)));
    if (t_noise > 0 && t < t_noise) {
      const double tau = (t_noise > 1) ? (static_cast<double>(t) / static_cast<double>(t_noise - 1)) : 0.0;
      info.tau_cycle = tau;
      info.is_polish_cycle = false;
      info.sigma_fs = rcfg.fs_sgld_sigma0 * 0.5 * (1.0 + std::cos(kPi * tau));
    } else {
      info.tau_cycle = 1.0;
      info.is_polish_cycle = true;
      info.sigma_fs = 0.0;
    }
  }
  return info;
}

/// EKFAC eigenbasis diagonal calibration mode (`ekspring.py` `VALID_EKFAC_MODES`).
enum class EkfacMode {
  TraceMatched,    ///< Per-block trace-matched to KFAC block trace (`tr(ek_tm) == tr(kfac_diag)`)
  FloorKfac,       ///< Elementwise `max(ekfac_hat, kfac_diag)`
  Raw,             ///< Raw empirical squared eigenbasis score EMA `ekfac_hat`
  CenteredShrink,  ///< Centered-trace shrinkage: `(1-tau)*ek_hat + tau*(tr_E/tr_K)*kfac_diag` on
                   ///< Kronecker blocks (preserving true centered QGT trace `tr_E`), centered variance
                   ///< on Diagonal / len<=1 blocks (unlocking `simple_ee`/`norm_g`), and trace-rescaled
                   ///< pi-damping!
};

// =============================================================================
// 0. Polymorphic Optimizer Interface
// =============================================================================

struct OptimizerWavefunctionContext {
  double clip_local_energy = 5.0;
  bool clip_from_median = false;
  bool center_at_clipped_energy = true;
  const double* smc_weights = nullptr;
  core::PCG64* rng = nullptr;
  std::uint64_t seed = 42;
  int num_threads = 0;
};

class Optimizer {
 public:
  virtual ~Optimizer() = default;
  virtual const char* name() const noexcept = 0;
  virtual bool uses_wavefunction() const noexcept { return false; }
  virtual void reset_velocity() noexcept = 0;

  virtual OptimizerStepStats apply_gradient(double* params_inout,
                                            const double* grad,
                                            std::size_t num_params,
                                            std::size_t batch_walkers = 0,
                                            double loss_re = 0.0,
                                            double variance = 0.0);

  virtual OptimizerStepStats step_wavefunction_with(Wavefunction& wf,
                                                    core::ConstMatrixView positions,
                                                    const double* local_energy_re,
                                                    const double* local_energy_im,
                                                    const OptimizerWavefunctionContext& ctx);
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

class AdamOptimizer final : public Optimizer {
 public:
  explicit AdamOptimizer(AdamConfig cfg = {}) : cfg_(cfg) {}

  const char* name() const noexcept override { return "adam"; }
  void reset_velocity() noexcept override {
    std::fill(state_.mu.begin(), state_.mu.end(), 0.0);
    std::fill(state_.nu.begin(), state_.nu.end(), 0.0);
  }
  OptimizerStepStats apply_gradient(double* params_inout,
                                    const double* grad,
                                    std::size_t num_params,
                                    std::size_t /*batch_walkers*/,
                                    double loss_re,
                                    double variance) override {
    return step(params_inout, grad, num_params, loss_re, variance);
  }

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

class LambOptimizer final : public Optimizer {
 public:
  explicit LambOptimizer(LambConfig cfg = {}, std::vector<ParamBlockMeta> blocks = {})
      : cfg_(cfg), blocks_(std::move(blocks)) {}

  const char* name() const noexcept override { return "lamb"; }
  void reset_velocity() noexcept override {
    std::fill(state_.mu.begin(), state_.mu.end(), 0.0);
    std::fill(state_.nu.begin(), state_.nu.end(), 0.0);
  }
  OptimizerStepStats apply_gradient(double* params_inout,
                                    const double* grad,
                                    std::size_t num_params,
                                    std::size_t /*batch_walkers*/,
                                    double loss_re,
                                    double variance) override {
    return step(params_inout, grad, num_params, loss_re, variance);
  }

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

struct DetDiagMitosisBlock {
  std::size_t block_idx = 0;
  std::size_t rows = 0;
  std::size_t cols_per_det = 0;
};

struct DetKronGMitosisBlock {
  std::size_t block_idx = 0;
  std::size_t cols_per_det = 0;
};

struct DetPerDetKronMitosisGroup {
  std::vector<std::size_t> det_block_indices;  ///< Size `num_dets`: `block_idx` for det `0 .. K-1`
};

/// Network-agnostic descriptor of determinant-indexed blocks for KFAC / K-SPRING / EK-SPRING
/// curvature transport upon dead-determinant mitosis (`parent_det -> child_det`).
struct DetCurvatureMitosisSpec {
  std::size_t num_dets = 0;
  std::vector<std::size_t> parents;
  std::vector<std::size_t> children;
  std::vector<DetDiagMitosisBlock> diag_blocks;
  std::vector<DetKronGMitosisBlock> joint_kron_blocks;
  std::vector<DetPerDetKronMitosisGroup> per_det_kron_groups;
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
  /// When `center_diag == true`, subtracts `2 * |E[O_i]|^2` on Diagonal/ScaleShift blocks (`2 * Var(O_i)`).
  void finalize_batch_and_update_ema(std::size_t num_walkers, double cov_ema_decay, bool center_diag = false);

  bool has_centered_diag() const noexcept { return has_centered_diag_; }

  /// Enable/disable exact centered marginal Kronecker curvature (`CK-EKFAC`).
  void set_centered_marginal_mode(bool enabled) noexcept { centered_marginal_mode_ = enabled; }
  bool centered_marginal_mode() const noexcept { return centered_marginal_mode_; }

  /// Update centered marginal Kronecker factors `(C_A, C_G)` and diagonal EMA directly from
  /// already-centered and Bessel-scaled subsample scores `A_centered` (`[M, P]`).
  void update_ema_from_centered_scores(core::ConstMatrixView A_centered, double cov_ema_decay);

  /// Update cached pi-adjusted Kronecker factor inverses with `identity_weight = damping + l2_reg`.
  void update_inverses(double identity_weight, core::Arena* scratch = nullptr);

  /// Apply cached `(F_KFAC + identity_weight * I)^{-1}` to `grad_in[0..P-1]` -> `precond_out[0..P-1]`.
  void apply_inverse(const double* grad_in, double* precond_out) const;

  /// Batched inverse apply across `M` rows: `Z_out[i] = (F_KFAC + id * I)^{-1} O_in[i]` (`[M, P]`).
  void apply_inverse_batch(core::ConstMatrixView O_in, core::MatrixView<double> Z_out) const;

  /// Apply damped forward operator `(F_KFAC + identity_weight * I) * vec_in` -> `fv_out[0..P-1]`
  /// (exact `power = +1` block curvature multiply used by K-SPRING `feff` trust-region metric).
  void apply_damped_forward(const double* vec_in, double* fv_out, double identity_weight) const;

  // --- EKFAC Kronecker Eigenbasis Operations (`ekspring.py` Traps A & B) ---

  /// Refresh orthonormal Kronecker eigenvectors `(Q_A, Q_G)` and 1D factor eigenvalues `(s_A, s_G)`.
  void update_eigenbases(core::Arena* scratch = nullptr);

  /// Whether `update_inverses()` has populated factor inverses since construction/invalidation.
  bool inverses_ready() const noexcept { return inverses_ready_; }

  /// Whether `update_eigenbases()` has populated `(Q_A, Q_G, s_A, s_G)` since construction.
  /// Checkpoints do not serialize Kronecker EMAs/eigenbases, so a restored optimizer starts `false`.
  bool eigenbases_ready() const noexcept { return eigenbases_ready_; }

  /// Mark cached Kronecker eigenbases & inverses dirty so the next optimizer step refreshes them.
  void invalidate_eigenbases() noexcept {
    eigenbases_ready_ = false;
    inverses_ready_ = false;
  }

  /// Extract flat `[P]` KFAC eigenbasis diagonal (`scale * (s_A kron s_G)` / `scale * diag`).
  void extract_kfac_diag(double* kfac_diag_out) const;

  /// Compute exact 1D pi-adjusted Kronecker cross-damping `m_cross = max(m_pi - kfac_diag, id_w)`.
  /// When `use_centered_ratios == true`, rescales each Kronecker block's cross term by `sqrt(tr_E / tr_K)`
  /// cached from the preceding `calibrate_ekfac_diag(..., EkfacMode::CenteredShrink, ...)` call.
  void compute_pi_damping_cross(const double* kfac_diag,
                                double identity_weight,
                                double* m_cross_out,
                                bool use_centered_ratios = false) const;

  /// Calibrate raw EKFAC diagonal `ekfac_hat` against `kfac_diag` (`TraceMatched` | `FloorKfac` | `Raw` |
  /// `CenteredShrink`).
  void calibrate_ekfac_diag(const double* ekfac_hat,
                            const double* kfac_diag,
                            EkfacMode mode,
                            double* calibrated_out,
                            double shrink_tau = 0.15) const;

  /// Project parameter vector into Kronecker eigenbasis: `u_out = P_k^T * v_in` (`[P]`).
  void project_to_eigenbasis(const double* v_in, double* u_out) const;

  /// Project batch of `M` rows into Kronecker eigenbasis: `U_out = O_in * P_k` (`[M, P]`).
  void project_batch_to_eigenbasis(core::ConstMatrixView O_in, core::MatrixView<double> U_out) const;

  /// Lift vector from Kronecker eigenbasis back to parameter space: `v_out = P_k * u_in` (`[P]`).
  void lift_from_eigenbasis(const double* u_in, double* v_out) const;

  /// Override eigenvectors of block `block_idx` (used by unit tests to inject +/-1 column sign flips!).
  void flip_eigenbasis_signs_for_test(std::size_t block_idx, std::uint64_t seed);

  /// Inspect current EMA factor matrices `(A, G)` of a Kronecker block (for unit verification).
  const core::Tensor<double>& factor_A(std::size_t block_idx, std::size_t sub_idx = 0) const;
  const core::Tensor<double>& factor_G(std::size_t block_idx, std::size_t sub_idx = 0) const;
  const core::Tensor<double>& factor_diag(std::size_t block_idx) const;

  /// Whether any curvature EMA statistics have been accumulated (or inverses/eigenbases populated).
  bool has_curvature_stats() const noexcept;

  /// Copy determinant-indexed `Diagonal` / `ScaleShiftDiagonal` `ema_diag` columns (`child_det <- parent_det`).
  void copy_diag_det_cols(std::size_t block_idx,
                          std::size_t rows,
                          std::size_t num_dets,
                          std::size_t cols_per_det,
                          std::size_t parent_det,
                          std::size_t child_det);

  /// PSD-preserving congruent parent->child clone `G' = T_{kp->kd} G T_{kp->kd}^T` on joint-determinant
  /// Kronecker `ema_g` (`DenseKronecker`, `RepeatedDenseKronecker`, or `QmcBlockedDense`).
  void clone_kron_g_det_cols(std::size_t block_idx,
                             std::size_t num_dets,
                             std::size_t cols_per_det,
                             std::size_t parent_det,
                             std::size_t child_det);

  /// Copy per-determinant Kronecker `(ema_a, ema_g)` from `src_block_idx` (`kp`) to `dst_block_idx` (`kd`).
  void copy_kron_block(std::size_t src_block_idx, std::size_t dst_block_idx);

  /// Apply all determinant-mitosis curvature copies (`ema_diag`, joint `ema_g`, and per-det Kronecker blocks).
  void apply_det_mitosis(const DetCurvatureMitosisSpec& spec);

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
    core::Tensor<double> batch_diag_sq;  ///< `sum_b 2 * (dw_re^2 + dw_im^2)`
    core::Tensor<double> batch_sum_re;   ///< `sum_b dw_re` (for `KfacJaxNaive`)
    core::Tensor<double> batch_sum_im;   ///< `sum_b dw_im` (for `KfacJaxNaive`)
    std::vector<double> inv_diag;        ///< `1 / (D + id_weight)`
  };

  std::size_t num_params_ = 0;
  KfacGenericDiagMode generic_mode_ = KfacGenericDiagMode::PerWalkerExact;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<BlockState> states_;
  std::vector<bool> covered_mask_;  ///< Tracks any parameter indices not covered by `blocks_`
  WeightedMovingAverage uncovered_ema_;
  std::vector<double> uncovered_inv_;
  mutable std::vector<double> last_centered_ratios_;
  bool inverses_ready_ = false;
  bool eigenbases_ready_ = false;
  bool has_centered_diag_ = false;
  bool centered_marginal_mode_ = false;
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
  bool center_diag = false;  ///< Subtract `2 * (E[O_i])^2` on Diagonal/ScaleShift blocks when batch mean is supplied
  KfacGenericDiagMode generic_diag_mode = KfacGenericDiagMode::PerWalkerExact;
};

class KfacOptimizer final : public Optimizer {
 public:
  KfacOptimizer(KfacConfig cfg, const std::vector<ParamBlockMeta>& blocks, std::size_t num_params);

  const char* name() const noexcept override { return "kfac"; }
  bool uses_wavefunction() const noexcept override { return true; }
  OptimizerStepStats apply_gradient(double* params_inout,
                                    const double* grad,
                                    std::size_t /*num_params*/,
                                    std::size_t batch_walkers,
                                    double loss_re,
                                    double variance) override {
    return step_from_grad(params_inout, grad, batch_walkers, loss_re, variance);
  }
  OptimizerStepStats step_wavefunction_with(Wavefunction& wf,
                                            core::ConstMatrixView positions,
                                            const double* local_energy_re,
                                            const double* local_energy_im,
                                            const OptimizerWavefunctionContext& ctx) override {
    return step_wavefunction(wf, positions, local_energy_re, local_energy_im, ctx.clip_local_energy,
                             ctx.clip_from_median, ctx.center_at_clipped_energy, ctx.num_threads, ctx.smc_weights);
  }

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
                                       int num_threads = 0,
                                       const double* smc_weights = nullptr);

  std::int64_t step_count() const noexcept { return step_; }
  const std::vector<double>& velocities() const noexcept { return velocities_; }
  std::vector<double>& velocities() noexcept { return velocities_; }
  void reset_velocity() noexcept override { std::fill(velocities_.begin(), velocities_.end(), 0.0); }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }

  /// Transport determinant-indexed curvature across mitosis pairs and synchronously refresh inverses.
  void sync_after_det_mitosis(const DetCurvatureMitosisSpec& spec);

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
  RobustOptConfig robust{};
  Round2OptConfig round2{};
};

struct SpringState {
  std::int64_t step = 0;
  std::vector<double> phi;              ///< `[P]` carried Kaczmarz velocity `phi_{t-1}`
  std::vector<double> diag_fisher_ema;  ///< `[P]` running EMA of diagonal QGT
  std::vector<double> anchor_params;    ///< `[P]` initial anchor `theta_0` (`NullspaceAnchor`)
  AdaptiveVarState adaptive_var{};      ///< Persistent adaptive damping state
  double prime_mu = -1.0;               ///< Persistent PRIME-SR adaptive momentum (`< 0` uninitialized)
  double last_ms_lambda = 0.0;          ///< Last MS-SR effective shift `bar_lambda`

  void init(std::size_t num_params, const double* init_params = nullptr, bool save_anchor = false) {
    step = 0;
    phi.assign(num_params, 0.0);
    diag_fisher_ema.assign(num_params, 0.0);
    adaptive_var = AdaptiveVarState{};
    prime_mu = -1.0;
    last_ms_lambda = 0.0;
    if (save_anchor && init_params != nullptr) {
      anchor_params.assign(init_params, init_params + num_params);
    } else {
      anchor_params.clear();
    }
  }
};

class SpringOptimizer final : public Optimizer {
 public:
  explicit SpringOptimizer(SpringConfig cfg = {}, std::vector<ParamBlockMeta> blocks = {});

  const char* name() const noexcept override { return "spring"; }
  bool uses_wavefunction() const noexcept override { return true; }
  OptimizerStepStats step_wavefunction_with(Wavefunction& wf,
                                            core::ConstMatrixView positions,
                                            const double* local_energy_re,
                                            const double* local_energy_im,
                                            const OptimizerWavefunctionContext& ctx) override {
    return step_wavefunction(wf, positions, local_energy_re, local_energy_im, ctx.smc_weights, ctx.rng,
                             ctx.num_threads);
  }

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
  void reset_velocity() noexcept override { std::fill(state_.phi.begin(), state_.phi.end(), 0.0); }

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
  AdaptiveVarState adaptive_var{};
};

class KSpringOptimizer final : public Optimizer {
 public:
  KSpringOptimizer(KSpringConfig cfg,
                   const std::vector<ParamBlockMeta>& blocks,
                   std::size_t num_params,
                   const double* init_params = nullptr);

  const char* name() const noexcept override { return "kspring"; }
  bool uses_wavefunction() const noexcept override { return true; }
  OptimizerStepStats step_wavefunction_with(Wavefunction& wf,
                                            core::ConstMatrixView positions,
                                            const double* local_energy_re,
                                            const double* local_energy_im,
                                            const OptimizerWavefunctionContext& ctx) override {
    return step_wavefunction(wf, positions, local_energy_re, local_energy_im, ctx.num_threads, ctx.smc_weights);
  }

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
                                       int num_threads = 0,
                                       const double* smc_weights = nullptr);

  const KSpringConfig& config() const noexcept { return cfg_; }
  KSpringState& state() noexcept { return state_; }
  const KSpringState& state() const noexcept { return state_; }
  void reset_velocity() noexcept override { std::fill(state_.velocity.begin(), state_.velocity.end(), 0.0); }

  /// Transport determinant-indexed curvature across mitosis pairs and synchronously refresh inverses.
  void sync_after_det_mitosis(const DetCurvatureMitosisSpec& spec);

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
  UnitEma,  ///< `1 - mu_gain = rho_t * (1 - mu_t)` (`s_g = 1 - mu_t`: exact unit gain on `ker(A_r)` & `(1-mu)/(1+mu)`
            ///< var reduction)
};

struct EkSpringConfig {
  LrScheduleConfig lr{0.05, 1.0, 100000.0};
  double step_scale = 1.0;
  double lr_damping_coscale =
      0.0;  ///< EK-SPRING v3 co-scaling exponent `theta`: `eff_lr *= (lam_base/lam_0)^theta` (`0` = off)
  double damping_noise_floor_scale =
      0.0;  ///< Optional batch-/variance-invariant noise floor `c_sigma * sqrt(ref_var / B)` (`0` = off)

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
    if (t < std::max(cov_warmup_steps, 0))
      return true;
    return (t % std::max(cov_update_every, 1)) == 0;
  }

  bool should_update_eig(std::int64_t t) const noexcept {
    const int e = std::max(eig_update_every, 1);
    if (t == 0 || e <= 1)
      return true;
    // Cold-start logarithmic eigenbasis refresh (skips t=1 to keep sign-flip tests valid).
    if (t < e &&
        (t == 2 || t == 4 || t == 8 || t == 16 || (centered_marginal_kfac && (t == 32 || t == 64 || t == 128)))) {
      return true;
    }
    return (t % e) == 0;
  }
  EkfacMode ekfac_mode = EkfacMode::TraceMatched;
  double centered_shrink_tau = 0.15;  ///< Shrinkage toward centered-trace KFAC spectrum in `CenteredShrink` mode
  bool center_diag = false;           ///< Center Diagonal/ScaleShift KFAC stats (`E[2 O^2] - 2 E[O]^2`) when available
  bool use_pi_damping = true;
  double ekfac_ema_decay = 0.95;
  bool diag_raw_ekfac =
      false;  ///< Skip uncentered TraceMatched/pi_damping on Diagonal/ScaleShift blocks (unfreezes Jastrow)
  double envelope_pi_damping_mult =
      1.0;  ///< Additive damping multiplier on `envelope*/pi` Diagonal blocks (`1.0` = off)
  double envelope_sigma_damping_mult =
      1.0;  ///< Additive damping multiplier on `envelope*/sigma` Diagonal blocks (`1.0` = off)
  double det_weights_damping_mult =
      1.0;  ///< Additive damping multiplier on `det_log_weights` Diagonal blocks (`1.0` = off)
  double lowrank_v_damping_mult = 1.0;  ///< Additive damping multiplier on `lowrank_v` Diagonal blocks (`1.0` = off)
  double det_weights_wd = 0.0;          ///< Optional decoupled L2 decay rate on `det_log_weights` (`0.0` = off)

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
  bool geodesic_full_batch_vjp = false;     ///< True: full-batch VJP curvature force + exact Ring Woodbury solve
  std::size_t geodesic_vjp_batch_size = 0;  ///< `0` = full batch `B`; `> 0` = capped VJP batch `min(B, N)`
  bool geodesic_self_curvature = false;     ///< True: 2-pt exact Riemannian self-curvature `D^2[Delta_1, Delta_1]`
  bool geodesic_compare_tangent = false;    ///< True: strict tangent vs geodesic guard (`defect2` vs `defect1`)
  double geodesic_min_fs_norm = 0.0;        ///< Lazy skip gate: run RNC only when FS norm `>= min_fs_norm`
  double geodesic_clip_mad = 5.0;           ///< Robust median+MAD winsorizing on `f2` before VJP (`<=0` disables)
  double geodesic_damping =
      0.0;  ///< Tikhonov geodesic damping `lam_geo` (`w_j = m_j/(m_j+lam_geo)`) suppressing P/B nullspace noise
  bool geodesic_oos_guard = false;  ///< Evaluate comparative guard & adaptive FS-TR on disjoint OOS walkers
  RncConfig geodesic_guard{2, 0.5, 0.25, true, 0.85, 0.5, 2, 0.5, 0.25, 100};

  // Unified Manifold-Defect Adaptive Fubini-Study Trust Region (identical rule for K=1 and K=2):
  bool adaptive_fs_tr = false;
  double adaptive_fs_nc_min = 5.0e-4;
  double adaptive_fs_nc_max = 2.0e-2;
  double adaptive_fs_target_defect = 0.15;
  double adaptive_fs_min_ess = 0.90;
  double adaptive_fs_grow = 1.15;
  double adaptive_fs_shrink = 0.70;
  RobustOptConfig robust{};
  Round2OptConfig round2{};

  // Centered Marginal Kronecker Curvature (`CK-EKFAC`) + Geodesic BF16 Streaming Fisher Ring (`P-I`):
  bool centered_marginal_kfac = false;
  std::size_t ring_slots = 1;           ///< `<= 1`: single-step; `H > 1`: multi-step whitened Fisher ring
  double ring_decay = 0.95;             ///< Geometric age decay `gamma in (0, 1]` across ring slots
  double ring_geodesic_sigma_fs = 0.0;  ///< `> 0`: smooth FS-distance Gaussian kernel `exp(-sum d_FS^2 / (2 sigma^2))`
  double ring_reset_fs_norm = 0.0;      ///< `> 0`: hard flush threshold when `ring_geodesic_sigma_fs == 0`
  double ring_vram_budget_gib = 6.0;    ///< Auto-VRAM cap (`min(budget, free_vram/3)`) for BF16 GPU ring
};

// =============================================================================
// 5b. RES (RNC-EKFAC-SPRING) Universal Second-Order Geometric Optimizer Config
// =============================================================================
// Unifies:
//   - Centered Kronecker-Marginal EKFAC (`ck_ekfac = true`, exact Bessel-centered marginals + pi-damping)
//   - Hybrid cross-layer Woodbury QGT (`subsample_size` = r, default 128)
//   - Geodesic-decayed Streaming Fisher Ring (`ring_slots` = H, default 16; tunable H in [1, 64])
//   - Centered Kronecker-Marginal EKFAC (`ck_ekfac` = true) with `CenteredShrink` (`tau = 0.15`)
//   - Full-batch VJP-Wiener (`geodesic_damping = 0.1`) + Self2pt + OOS-Cmp 2nd-order RNC geodesic
//     (`rnc_order` = K, default 2; K = 1 disables geodesic) + annealed OOS-FS trust region
//   - Primal-space sign-flip invariant momentum (`UnitEma`, mu = 0.92)
struct ResConfig : EkSpringConfig {
  int rnc_order = 2;     ///< `K` in {1, 2}: `2` = polarized 2nd-order RNC geodesic; `1` = tangent step
  bool ck_ekfac = true;  ///< Centered Kronecker-Marginal EKFAC (`CK-EKFAC`)

  ResConfig() noexcept {
    lr = {0.05, 1.0, 10000.0};
    subsample_mode = SubsampleMode::Contiguous;
    damping = {5.0e-4, DampingMode::Adaptive, 1.0e-4, 100.0, 1.5, 5000.0, 1.0e-3, 0.95};
    eig_update_every = 0;  ///< `0` = auto (`25` when `H == 1`, `500` when `H > 1`); `> 0` = explicit
    cov_warmup_steps = 0;
    ekfac_mode = EkfacMode::CenteredShrink;
    norm_anneal = {2.0e-3, 5.0e-4, 10000};
    clip_from_median = true;
    geodesic_warmup_steps = 25;
    geodesic_full_batch_vjp = true;
    geodesic_vjp_batch_size = 1024;
    geodesic_self_curvature = true;
    geodesic_compare_tangent = true;
    geodesic_damping = 0.1;
    geodesic_oos_guard = true;
    centered_marginal_kfac = true;
    ring_slots = 16;
    ring_geodesic_sigma_fs = 0.10;
  }

  int resolved_eig_update_every() const noexcept {
    if (eig_update_every > 0)
      return eig_update_every;
    return (ring_slots > 1) ? 500 : 25;
  }

  EkSpringConfig to_ekspring_config() const noexcept {
    EkSpringConfig ec = static_cast<const EkSpringConfig&>(*this);
    ec.eig_update_every = resolved_eig_update_every();
    ec.use_geodesic = (rnc_order >= 2);
    ec.geodesic_guard.order = rnc_order;
    ec.centered_marginal_kfac = ck_ekfac;
    return ec;
  }
};

inline std::size_t compute_capped_ring_slots(std::size_t requested_slots,
                                             std::size_t r_rows,
                                             std::size_t num_params,
                                             std::size_t elem_bytes,
                                             double budget_gib,
                                             std::size_t free_vram_bytes) noexcept {
  if (requested_slots <= 1 || budget_gib <= 0.0 || r_rows == 0 || num_params == 0 || elem_bytes == 0) {
    return std::max<std::size_t>(requested_slots, 1);
  }
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  double budget_bytes = budget_gib * kGiB;
  if (free_vram_bytes > 0) {
    budget_bytes = std::min(budget_bytes, static_cast<double>(free_vram_bytes) / 3.0);
  }
  const double slot_bytes =
      static_cast<double>(r_rows) * static_cast<double>(num_params) * static_cast<double>(elem_bytes);
  if (slot_bytes <= 0.0 || !std::isfinite(slot_bytes))
    return std::max<std::size_t>(requested_slots, 1);
  const double raw_k = std::floor(budget_bytes / slot_bytes);
  if (!std::isfinite(raw_k) || raw_k < 1.0)
    return 1;
  const std::size_t cap_k = static_cast<std::size_t>(std::min(raw_k, static_cast<double>(requested_slots)));
  return std::max<std::size_t>(cap_k, 1);
}

inline void compute_ring_slot_weights(std::size_t ring_L,
                                      std::size_t ring_s_cur,
                                      std::size_t K_cap,
                                      double ring_decay,
                                      double sigma_fs,
                                      const std::vector<double>& step_fs_sq,
                                      std::vector<double>& sw_out) {
  sw_out.assign(ring_L, 1.0);
  if (ring_L == 0)
    return;
  const bool use_geo = (sigma_fs > 0.0);
  const double inv_2sig2 = use_geo ? (0.5 / (sigma_fs * sigma_fs)) : 0.0;
  double cum_fs_sq = 0.0;
  double w_sum = 0.0;
  for (std::size_t age = 0; age < ring_L; ++age) {
    const std::size_t s = (ring_s_cur + K_cap - age) % K_cap;
    if (age > 0 && use_geo && s < step_fs_sq.size()) {
      cum_fs_sq += std::max(step_fs_sq[s], 0.0);
    }
    double ws = std::pow(ring_decay, static_cast<double>(age));
    if (use_geo && cum_fs_sq > 0.0) {
      ws *= std::exp(-cum_fs_sq * inv_2sig2);
    }
    if (s < ring_L) {
      sw_out[s] = ws;
      w_sum += ws;
    }
  }
  const double inv_sum = 1.0 / std::max(w_sum, 1.0e-30);
  for (std::size_t s = 0; s < ring_L; ++s) {
    sw_out[s] = std::sqrt(std::max(sw_out[s] * inv_sum, 0.0));
  }
}

struct EkSpringState {
  std::int64_t step = 0;
  std::int64_t ekfac_step = 0;
  std::vector<double> velocity;        ///< `[P]` primal-space velocity `v_{k-1}` (sign-flip invariant!)
  std::vector<double> kfac_diag;       ///< `[P]` cached KFAC eigenbasis diagonal
  std::vector<double> ekfac_diag_ema;  ///< `[P]` running EMA of eigenbasis squared scores `Lambda_k`
  AdaptiveVarState adaptive_var{};
  double adaptive_nc = -1.0;  ///< Dynamic FS trust-region radius `nc_dyn` (`<0` = uninitialized)
  std::vector<double> anchor_params;
  double prime_mu = -1.0;       ///< Persistent PRIME-SR adaptive momentum (`< 0` uninitialized)
  double last_ms_lambda = 0.0;  ///< Last MS-SR effective shift `bar_rho`
};

class EkSpringOptimizer : public Optimizer {
 public:
  EkSpringOptimizer(EkSpringConfig cfg,
                    const std::vector<ParamBlockMeta>& blocks,
                    std::size_t num_params,
                    const double* init_params = nullptr);

  ~EkSpringOptimizer() override = default;

  const char* name() const noexcept override { return "ekspring"; }
  bool uses_wavefunction() const noexcept override { return true; }
  OptimizerStepStats step_wavefunction_with(Wavefunction& wf,
                                            core::ConstMatrixView positions,
                                            const double* local_energy_re,
                                            const double* local_energy_im,
                                            const OptimizerWavefunctionContext& ctx) override {
    return step_wavefunction(wf, positions, local_energy_re, local_energy_im, ctx.seed, ctx.num_threads,
                             ctx.smc_weights);
  }

  KfacCurvatureEstimator& estimator() noexcept { return estimator_; }
  const KfacCurvatureEstimator& estimator() const noexcept { return estimator_; }

  /// Step from full-batch gradient `grad_all` and subsample uncentered Jacobians `O_sub_re` (`[r, P]`).
  /// If `skip_eigen_refresh == true`, keeps current `estimator_` eigenbasis untouched (used by sign-flip tests).
  /// Optional `O_oos_re` (`[r_oos, P]`) supplies disjoint out-of-sample scores for `use_oos_trust_region`
  /// and `geodesic_oos_guard`; optional `oos_geodesic_eval` evaluates trial log-wavefunctions strictly on
  /// those disjoint OOS walkers when `geodesic_oos_guard == true`.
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
                                         core::ConstMatrixView O_oos_im = {},
                                         const RncCurveEvaluator* oos_geodesic_eval = nullptr);

  /// End-to-end step on `Wavefunction` + walker positions `[B, D]`.
  OptimizerStepStats step_wavefunction(Wavefunction& wf,
                                       core::ConstMatrixView positions,
                                       const double* local_energy_re,
                                       const double* local_energy_im = nullptr,
                                       std::uint64_t base_seed = 42,
                                       int num_threads = 0,
                                       const double* smc_weights = nullptr);

  const EkSpringConfig& config() const noexcept { return cfg_; }
  EkSpringState& state() noexcept { return state_; }
  const EkSpringState& state() const noexcept { return state_; }
  std::size_t ring_count() const noexcept { return ring_len_; }
  std::size_t effective_ring_slots() const noexcept { return std::max<std::size_t>(cfg_.ring_slots, 1); }
  void flush_ring() noexcept {
    ring_len_ = 0;
    ring_next_slot_ = 0;
    ring_last_id_w_ = -1.0;
    last_step_fs_norm_ = 0.0;
    ring_step_fs_sq_.clear();
    ring_m_diag_ref_.clear();
  }
  void reset_velocity() noexcept override {
    std::fill(state_.velocity.begin(), state_.velocity.end(), 0.0);
    flush_ring();
  }

  /// Frozen-parameter curvature EMA warmup (finalizes accumulated KFAC stats & optionally refreshes
  /// eigenbases without modifying parameters or advancing `state_.step`).
  void warmup_curvature(std::size_t full_batch_walkers, bool refresh_eigenbases);

  /// Transport determinant-indexed curvature across mitosis pairs, synchronously refresh eigenbases &
  /// `state_.kfac_diag`, flush ring, and bias-aware reset affected Kronecker blocks' `ekfac_diag_ema`.
  void sync_after_det_mitosis(const DetCurvatureMitosisSpec& spec);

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
  std::vector<double> ring_A_;
  std::vector<double> ring_G_raw_;
  std::size_t ring_len_ = 0;
  std::size_t ring_next_slot_ = 0;
  std::size_t ring_m_tot_ = 0;
  std::size_t ring_P_ = 0;
  double ring_last_id_w_ = -1.0;
  double last_step_fs_norm_ = 0.0;
  std::vector<double> ring_step_fs_sq_;
  std::vector<double> ring_m_diag_ref_;
};

/// Build per-parameter diagonal-block mask (`1` for `Diagonal`/`ScaleShiftDiagonal`, `0` otherwise),
/// per-parameter damping multipliers (`1.0` default; `env_pi_mult` on `envelope*/pi`,
/// `env_sigma_mult` on `envelope*/sigma`, `det_weights_mult` on `det_log_weights`,
/// `lowrank_v_mult` on `lowrank_v` Diagonal blocks),
/// and optional `(offset, length)` spans of `det_log_weights` blocks.
inline void build_ekspring_diag_masks(const std::vector<ParamBlockMeta>& blocks,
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
  if (det_weight_spans_out != nullptr)
    det_weight_spans_out->clear();
  auto ends_with = [](const std::string& s, const char* suf, std::size_t n) {
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
  };
  for (const auto& blk : blocks) {
    const bool is_diag =
        (blk.kfac_type == ParamBlockType::Diagonal || blk.kfac_type == ParamBlockType::ScaleShiftDiagonal);
    if (!is_diag || blk.offset >= num_params || blk.size == 0)
      continue;
    const std::size_t end = std::min(blk.offset + blk.size, num_params);
    for (std::size_t j = blk.offset; j < end; ++j) {
      diag_mask_out[j] = 1u;
    }
    if (blk.kfac_type == ParamBlockType::Diagonal) {
      std::string lower = blk.name;
      for (char& ch : lower) {
        if (ch >= 'A' && ch <= 'Z')
          ch = static_cast<char>(ch - 'A' + 'a');
      }
      double mult = 1.0;
      const bool is_det_weights = (lower == "det_log_weights") ||
                                  (lower.find("det_log_weights") != std::string::npos) || (lower == "det_weights") ||
                                  ends_with(lower, "/det_weights", 12);
      const bool is_lowrank_v = (lower == "lowrank_v") || (lower.find("lowrank_v") != std::string::npos);
      if (is_det_weights) {
        if (det_weight_spans_out != nullptr) {
          det_weight_spans_out->emplace_back(blk.offset, end - blk.offset);
        }
        if (det_weights_mult > 0.0)
          mult = det_weights_mult;
      } else if (is_lowrank_v) {
        if (lowrank_v_mult > 0.0)
          mult = lowrank_v_mult;
      } else if (lower.find("envelope") != std::string::npos) {
        const bool is_pi =
            ends_with(lower, "/pi", 3) || (lower.find("/pi/") != std::string::npos) || ends_with(lower, "_pi", 3);
        const bool is_sigma = ends_with(lower, "/sigma", 6) || (lower.find("/sigma/") != std::string::npos) ||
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
  double b1 = 0.9;                 ///< First-moment EMA decay on unit-FS `p_hat = p_t / ||p_t||_{F_eff}`
  double b2 = 0.99;                ///< Second-moment EMA decay on `p_hat^2`
  double eps_rel = 1.0e-3;         ///< Scale-invariant relative floor on `sqrt(v_hat_j / v_bar)`
  double q_max = 0.5;              ///< Max Adam exponent (`0` = exact EK-SPRING v2, `0.5` = full Adam)
  double rho_0 = 0.065;            ///< Dimensionless FS trust-region threshold `r_ek / sqrt(nc_max)`
  double rho_ema_decay = 0.90;     ///< EMA smoothing for dimensionless utilization `rho_t`
  double adam_damping = 1.0e-3;    ///< Target damping floor as `w_t -> 1` (ramped as `w_t^2`)
  double fs_scale = 1.4;           ///< Target FS radius multiplier on `r_ek` as `w_t -> 1`
  double oos_fs_scale_adam = 1.2;  ///< OOS empirical FS guard multiplier as `w_t -> 1`
  bool progressive = true;         ///< `true`: auto `w_t in [0, 1]`; `false`: fixed `w_t = 1 - b2^k`
};

struct AdamEkSpringState {
  std::int64_t adam_step = 0;
  double nat_fs_ratio_ema = -1.0;  ///< `< 0` -> uninitialized
  double last_prog_w = 0.0;
  std::vector<double> mu;  ///< `[P]` FP64 first moment `m_t`
  std::vector<double> nu;  ///< `[P]` FP64 second moment `v_t`
};

}  // namespace ferminet::opt
