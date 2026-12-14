#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ferminet/core/tensor.hpp"

namespace ferminet::opt {

/// Full-lifecycle training phases for initialization-agnostic auto-phase EK-SPRING (`lifecycle_ekspring`).
enum class LifecyclePhase : int {
  Probe = 0,          ///< 0: Baseline EK-SPRING telemetry probe to classify initial physical regime
  Escape = 1,         ///< 1: Adiabatic V_ee over-repulsion homotopy with safe #R3 spike-only brake
  Descent = 2,        ///< 2: Zero-overhead Path 2A coherent canyon descent + safe #R3 SNR-2Way-TR
  SteadyHistory = 3,  ///< 3: High-rank #R1 History-EK-SPRING + Gauge Lock + full #R3 refinement
  PlateauBreak = 4,   ///< 4: Active plateau escape via single-alpha ESS-controlled Tempered-Born
  Polish = 5,         ///< 5: Strictly exact-H, exact-Born final cosine nc_t annealing
};

const char* lifecycle_phase_name(LifecyclePhase phase) noexcept;

/// Configuration tree for `optim.lifecycle.*` (all defaults calibrated so zero overrides are required).
struct LifecycleOptConfig {
  bool enabled = false;

  // Phase 0: PROBE
  int probe_steps = 12;

  // Scale-invariant physical regime thresholds (variance per electron VPE [Ha^2/e] & FS step norm):
  double steady_vpe_thresh = 0.035;       ///< VPE threshold separating converged vs from-scratch
  double steady_fs_thresh = 0.025;        ///< FS norm EMA threshold for DESCENT -> STEADY_HISTORY
  double probe_steady_fs_thresh = 0.035;  ///< FS norm median threshold at PROBE exit for converged ckpt
  double descent_rel_vpe_thresh = 0.08;   ///< Secondary VPE ceiling if VPE fell sharply from descent start
  double descent_rel_vpe_ratio = 0.15;    ///< Required relative VPE drop vs descent start for secondary ceiling
  double steady_vpe_ratio_min = 0.90;     ///< Variance deceleration gate: vpe_fast >= ratio_min * vpe_slow
  double steady_cos_max = 0.35;           ///< Deprecated/ignored (momentum cos_ema ~ mu_t ~ 0.92-0.99); kept for CLI/JSON compatibility

  // Phase 1: ESCAPE (Adiabatic Mode-A V_ee Over-Repulsion Homotopy)
  bool allow_homotopy = true;
  int homotopy_min_electrons = 6;
  double homotopy_max_vpe = 500.0;        ///< Reject true numerical explosions (>=500 Ha^2/e); covers RHF-pretrained C/N/O/F >=6e
  double homotopy_vee_scale_init = 1.5;   ///< Cosine s0 -> 1.0 over escape_steps
  double escape_frac = 0.20;              ///< Target escape fraction before [min, max] clamp
  int escape_min_steps = 250;
  int escape_max_steps = 900;             ///< Cap long-horizon escape so 20k runs never waste 4k+ steps

  // Phase 2: DESCENT (Path 2A + safe-clamped #R3)
  int min_descent_steps = 250;
  int max_descent_dwell_steps = 1000;     ///< Long-horizon cap for eff_min_descent = clamp(T/10, min, max)
  int steady_confirm_steps = 50;          ///< Hysteresis consecutive steps before DESCENT -> STEADY_HISTORY
  int steady_min_remaining_steps = 200;   ///< Minimum steps remaining before POLISH to enter STEADY_HISTORY
  double descent_damping_min = 3.0e-4;
  double descent_damping_max = 5.0e-2;
  double descent_nc_min = 2.0e-4;
  double descent_nc_max = 2.5e-3;

  // Phase 3: STEADY_HISTORY (#R1 History-EK-SPRING + Gauge Lock + full #R3)
  int history_len = 4;                    ///< Requested #R1 history slots H (auto-capped by VRAM budget)
  double history_vram_budget_gib = 6.0;   ///< VRAM budget (GiB) for #R1 history ring buffer
  double history_gamma = 0.80;
  double history_sigma_fs = 0.12;
  double history_gauge_weight = 1.0;
  double history_alpha_target = 0.45;     ///< Smoothly ramped from base alpha (0.20) -> target
  int alpha_ramp_steps = 100;
  double steady_damping_min = 1.5e-4;
  double steady_damping_max = 5.0e-2;
  double steady_nc_min = 2.0e-4;
  double steady_nc_max = 2.0e-3;
  int min_steady_steps = 250;
  int max_steady_dwell_steps = 800;       ///< Long-horizon cap for eff_min_steady = clamp(T/15, min, max)

  // Safety downshift (STEADY_HISTORY / PLATEAU_BREAK -> DESCENT)
  int downshift_grace_steps = 50;
  int downshift_confirm_steps = 3;        ///< Consecutive steps of vpe_blown/fs_blown required before downshift
  double downshift_vpe_mult = 4.0;
  double downshift_fs_mult = 2.5;
  double plateau_downshift_vpe_mult = 5.0;

  // Phase 4: PLATEAU_BREAK (Active Plateau Escape via ESS-controlled Tempered-Born)
  bool allow_plateau_break = true;
  int plateau_window = 200;               ///< Adjacent non-overlapping Welford window width W
  double plateau_z = 0.5;                 ///< Plateau trigger: E_curr - E_prev >= -plateau_z * SE_diff
  int max_plateau_bursts = 3;
  double plateau_burst_frac = 0.12;       ///< Target burst fraction before [min, max] clamp
  int plateau_burst_min_steps = 250;
  int plateau_burst_max_steps = 800;
  double temp_alpha_init = 1.85;
  double temp_alpha_min = 1.35;
  double temp_ess_start = 0.55;
  double temp_ess_end = 0.90;
  double temp_anneal_frac = 0.75;         ///< Final (1 - frac) smoothly cosine-anneals alpha -> 2.0
  double temp_ctrl_gain = 0.10;
  double temp_logw_clip = 4.0;

  // Phase 5: POLISH (Final exact-H, exact-Born cosine nc_t & LR annealing)
  double polish_frac = 0.15;
  int polish_min_steps = 100;
  double polish_hist_vpe_max = 0.05;
  double polish_hist_fs_max = 0.025;
  double polish_lr_min_ratio = 0.25;      ///< Cosine LR taper floor in POLISH (1.0 -> polish_lr_min_ratio)

  // Robust PS-Clip (default ON for >=6e molecules; disabled on <=4e to preserve crisp nuclear cusps)
  bool use_ps_clip = true;
  int ps_clip_min_electrons = 6;
  double ps_clip_c_o = 8.0;
  double ps_clip_c_e = 6.0;

  // Schedule horizon override (<= 0 auto-resolved from optim.iterations / trainer.run(N))
  std::int64_t total_iterations = 0;
};

/// Per-step control command produced by `LifecycleController::current_control()` BEFORE step `t`.
struct LifecycleStepControl {
  LifecyclePhase phase = LifecyclePhase::Probe;

  // Hamiltonian homotopy:
  double vee_scale = 1.0;
  double vee_soft_eps = 0.0;

  // Single-alpha Tempered-Born MCMC:
  bool tempered_active = false;
  double mcmc_alpha = 2.0;
  double temp_ess_target = 1.0;
  bool temp_in_ctrl_window = false;
  double temp_alpha_min = 1.35;
  double temp_ctrl_gain = 0.10;
  double temp_logw_clip = 4.0;

  // Optimizer runtime overrides (`GpuEkSpringOptimizer::set_lifecycle_overrides`):
  bool use_history = false;
  int history_len = 0;
  double alpha_eff = 0.20;
  double gauge_weight = 0.0;
  double history_gamma = 0.80;
  double history_sigma_fs = 0.12;
  bool use_ps_clip = true;
  double ps_clip_c_o = 8.0;
  double ps_clip_c_e = 6.0;
  bool use_two_way_damping = false;
  bool hold_rprog_unity = false;
  double damping_min = 3.0e-4;
  double damping_max = 5.0e-2;
  bool use_snr_tr = false;
  double nc_min = 2.0e-4;
  double nc_max = 2.5e-3;
  bool in_polish = false;
  double polish_progress = 0.0;
  double lr_mult = 1.0;
};

/// Scale-invariant telemetry fed into `LifecycleController::observe_step()` AFTER step `t`.
struct LifecycleStepObservation {
  std::int64_t step = 0;        ///< Global trainer step index `t` (for transition event logging)
  double energy_mean = 0.0;     ///< Unbiased bare Born mean energy
  double energy_var = 0.0;      ///< Unbiased bare Born energy variance
  double step_fs_norm = 0.0;    ///< Scale-invariant FS step norm (`oos_fs_norm` or `step_norm`)
  double cos_ema = 0.0;         ///< Directional-SNR cosine EMA from `#R3`
  double is_ess_norm = 1.0;     ///< Normalized Born IS ESS (for `PLATEAU_BREAK` alpha controller)
  bool is_stats_finite = true;  ///< Whether IS statistics were finite on this step
  bool finite = true;           ///< Whether the step succeeded without NaN/rollback
};

/// Recorded phase transition event (for stdout logging, diagnostics, and Python inspection).
struct LifecycleTransitionEvent {
  std::int64_t step = 0;
  LifecyclePhase from_phase = LifecyclePhase::Probe;
  LifecyclePhase to_phase = LifecyclePhase::Probe;
  std::string reason;
  double vpe = 0.0;
  double fs_ema = 0.0;
  double alpha_eff = 0.20;
};

/// Return payload from `LifecycleController::observe_step()`.
struct LifecycleStepResult {
  bool transitioned = false;
  LifecycleTransitionEvent event{};
  bool request_flush_history = false;
  bool request_reanchor_r3 = false;
  bool request_reset_tempered_alpha = false;
};

/// Pure C++17 auto-phase full-lifecycle state machine (zero CUDA dependency -> fully unit-testable).
class LifecycleController {
 public:
  LifecycleController() = default;

  /// Compute VRAM-safe `#R1` history slot cap `H` from `(r, P, sizeof(T), budget_gib, free_vram)`.
  static int compute_capped_history_len(int requested_h,
                                        std::size_t subsample_size,
                                        std::size_t num_params,
                                        std::size_t scalar_bytes,
                                        double budget_gib,
                                        std::size_t free_vram_bytes = 0) noexcept;

  void initialize(const LifecycleOptConfig& cfg,
                  int n_electrons,
                  std::int64_t total_steps,
                  double base_alpha = 0.20,
                  std::size_t subsample_size = 128,
                  std::size_t num_params = 0,
                  std::size_t scalar_bytes = 4,
                  std::size_t free_vram_bytes = 0);

  void disable() noexcept;

  /// Update total session horizon `total_steps` (e.g., when `trainer.run(N)` specifies `N`).
  void set_horizon(std::int64_t total_steps) noexcept;

  /// Reset controller back to `PROBE` at session step 0 while keeping hardware/system metadata.
  void reset_to_probe() noexcept;

  /// Produce exact control commands for the upcoming step `session_step_`.
  LifecycleStepControl current_control() const noexcept;

  /// Consume completed step telemetry and execute any phase transitions.
  LifecycleStepResult observe_step(const LifecycleStepObservation& obs);

  /// Compact IEEE-FP64 tensor serialization for `.npz` checkpoint round-trip.
  core::Tensor<double> serialize() const;
  bool deserialize(const core::Tensor<double>& state_tensor);

  /// Compact `[N, 6]` transition history serialization for `.npz` checkpoint round-trip.
  core::Tensor<double> serialize_transitions() const;
  void deserialize_transitions(const core::Tensor<double>& trans_tensor);

  // Accessors for testing, logging, and Python observability:
  bool enabled() const noexcept { return enabled_; }
  LifecyclePhase phase() const noexcept { return phase_; }
  const char* phase_name() const noexcept {
    return enabled_ ? lifecycle_phase_name(phase_) : "NONE";
  }
  const LifecycleOptConfig& config() const noexcept { return cfg_; }
  std::int64_t session_step() const noexcept { return session_step_; }
  std::int64_t total_steps() const noexcept { return total_steps_; }
  std::int64_t steps_in_phase() const noexcept { return steps_in_phase_; }
  int n_electrons() const noexcept { return n_electrons_; }
  int capped_history_len() const noexcept { return capped_history_len_; }
  double base_alpha() const noexcept { return base_alpha_; }
  double vpe_init() const noexcept { return vpe_init_; }
  double fs_init() const noexcept { return fs_init_; }
  double vpe_fast() const noexcept { return vpe_fast_; }
  double vpe_slow() const noexcept { return vpe_slow_; }
  double fs_ema() const noexcept { return fs_ema_; }
  double last_cos_ema() const noexcept { return last_cos_ema_; }
  double vpe_descent_start() const noexcept { return vpe_descent_start_; }
  double vpe_enter_steady() const noexcept { return vpe_enter_steady_; }
  int steady_confirm_count() const noexcept { return steady_confirm_count_; }
  int downshift_confirm_count() const noexcept { return downshift_confirm_count_; }
  int plateau_bursts_used() const noexcept { return plateau_bursts_used_; }
  double current_temp_alpha() const noexcept { return temp_alpha_; }
  bool polish_use_history() const noexcept { return polish_use_history_; }
  std::int64_t escape_steps() const noexcept;
  std::int64_t effective_min_descent_steps() const noexcept;
  std::int64_t effective_min_steady_steps() const noexcept;
  std::int64_t plateau_burst_steps() const noexcept;
  std::int64_t polish_steps() const noexcept;
  const std::vector<LifecycleTransitionEvent>& transitions() const noexcept { return transitions_; }

 private:
  struct WelfordWindow {
    std::int64_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;

    void reset() noexcept {
      count = 0;
      mean = 0.0;
      m2 = 0.0;
    }

    void push(double x) noexcept {
      ++count;
      const double d1 = x - mean;
      mean += d1 / static_cast<double>(count);
      const double d2 = x - mean;
      m2 += d1 * d2;
    }

    double sample_var() const noexcept {
      if (count <= 1) return 0.0;
      const double v = m2 / static_cast<double>(count - 1);
      return (v > 0.0) ? v : 0.0;
    }
  };

  void reset_plateau_windows() noexcept {
    prev_win_.reset();
    curr_win_.reset();
  }

  double current_steady_alpha() const noexcept;
  void enter_phase(LifecyclePhase next_phase,
                   std::int64_t global_step,
                   const std::string& reason,
                   LifecycleStepResult& res);

  bool enabled_ = false;
  LifecycleOptConfig cfg_{};
  LifecyclePhase phase_ = LifecyclePhase::Probe;

  int n_electrons_ = 1;
  double base_alpha_ = 0.20;
  int capped_history_len_ = 4;
  int local_history_cap_ = 16;
  bool has_local_history_cap_ = false;

  std::int64_t session_step_ = 0;
  std::int64_t total_steps_ = 1000;
  std::int64_t steps_in_phase_ = 0;

  // Probe statistics:
  std::vector<double> probe_vpe_samples_;
  std::vector<double> probe_fs_samples_;
  double vpe_init_ = 0.0;
  double fs_init_ = 0.0;

  // Online scale-invariant EMAs:
  double vpe_fast_ = 0.0;
  double vpe_slow_ = 0.0;
  bool vpe_ema_init_ = false;
  double fs_ema_ = 0.0;
  bool fs_ema_init_ = false;
  double last_cos_ema_ = 0.0;

  // Phase anchors & hysteresis:
  double vpe_descent_start_ = 0.0;
  double vpe_enter_steady_ = 0.0;
  int steady_confirm_count_ = 0;
  int downshift_confirm_count_ = 0;
  std::int64_t escape_duration_ = 250;
  std::int64_t alpha_ramp_step_ = 0;

  // Plateau detector & Tempered-Born burst state:
  WelfordWindow prev_win_{};
  WelfordWindow curr_win_{};
  int plateau_bursts_used_ = 0;
  std::int64_t burst_duration_ = 250;
  double temp_alpha_ = 2.0;
  double temp_alpha_anneal_start_ = 2.0;

  // Polish state:
  std::int64_t polish_duration_ = 100;
  bool polish_use_history_ = false;
  int consec_nonfinite_ = 0;

  std::vector<LifecycleTransitionEvent> transitions_;
};

}  // namespace ferminet::opt
