#include "ferminet/opt/lifecycle_controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ferminet::opt {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSerializeVersion = 2.0;
constexpr std::size_t kSerializeHeaderSize = 37;
constexpr std::int64_t kMaxProbeSamples = 1000000;

double finite_or(double v, double fallback) noexcept {
  return std::isfinite(v) ? v : fallback;
}

double safe_clamp(double v, double lo, double hi, double fallback) noexcept {
  return std::clamp(finite_or(v, fallback), lo, hi);
}

std::int64_t safe_i64(double v, std::int64_t lo, std::int64_t fallback) noexcept {
  if (!std::isfinite(v)) return std::max(lo, fallback);
  return std::max(lo, static_cast<std::int64_t>(std::llround(v)));
}

double compute_median(std::vector<double> vals, double fallback) noexcept {
  vals.erase(std::remove_if(vals.begin(), vals.end(),
                            [](double x) { return !std::isfinite(x); }),
             vals.end());
  if (vals.empty()) return fallback;
  std::sort(vals.begin(), vals.end());
  const std::size_t n = vals.size();
  if ((n & 1U) != 0U) return vals[n / 2];
  return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

double cosine_interp(double a, double b, double tau) noexcept {
  const double t = std::clamp(tau, 0.0, 1.0);
  return a + (b - a) * 0.5 * (1.0 - std::cos(kPi * t));
}

LifecyclePhase clamp_phase_int(int v) noexcept {
  if (v < static_cast<int>(LifecyclePhase::Probe)) return LifecyclePhase::Probe;
  if (v > static_cast<int>(LifecyclePhase::Polish)) return LifecyclePhase::Polish;
  return static_cast<LifecyclePhase>(v);
}

}  // namespace

const char* lifecycle_phase_name(LifecyclePhase phase) noexcept {
  switch (phase) {
    case LifecyclePhase::Probe:
      return "PROBE";
    case LifecyclePhase::Escape:
      return "ESCAPE";
    case LifecyclePhase::Descent:
      return "DESCENT";
    case LifecyclePhase::SteadyHistory:
      return "STEADY_HISTORY";
    case LifecyclePhase::PlateauBreak:
      return "PLATEAU_BREAK";
    case LifecyclePhase::Polish:
      return "POLISH";
  }
  return "UNKNOWN";
}

int LifecycleController::compute_capped_history_len(int requested_h,
                                                    std::size_t subsample_size,
                                                    std::size_t num_params,
                                                    std::size_t scalar_bytes,
                                                    double budget_gib,
                                                    std::size_t free_vram_bytes) noexcept {
  if (requested_h <= 0) return 0;
  if (subsample_size == 0 || num_params == 0 || scalar_bytes == 0) {
    return std::clamp(requested_h, 0, 16);
  }
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  double budget_bytes = std::max(0.0, budget_gib) * kGiB;
  if (free_vram_bytes > 0) {
    budget_bytes = std::min(budget_bytes, static_cast<double>(free_vram_bytes) / 3.0);
  }
  const double slot_bytes = static_cast<double>(subsample_size) *
                            static_cast<double>(num_params) *
                            static_cast<double>(scalar_bytes);
  if (slot_bytes <= 0.0 || !std::isfinite(slot_bytes)) {
    return std::clamp(requested_h, 0, 16);
  }
  if (budget_bytes < slot_bytes) {
    return 0;
  }
  const double raw_h = std::floor(budget_bytes / slot_bytes);
  const int max_h = (!std::isfinite(raw_h) || raw_h >= 16.0) ? 16 : static_cast<int>(raw_h);
  return std::clamp(std::min(requested_h, max_h), 0, 16);
}

void LifecycleController::initialize(const LifecycleOptConfig& cfg,
                                     int n_electrons,
                                     std::int64_t total_steps,
                                     double base_alpha,
                                     std::size_t subsample_size,
                                     std::size_t num_params,
                                     std::size_t scalar_bytes,
                                     std::size_t free_vram_bytes) {
  cfg_ = cfg;
  enabled_ = cfg.enabled;
  n_electrons_ = std::max(1, n_electrons);
  base_alpha_ = safe_clamp(base_alpha, 1.0e-4, 0.99, 0.20);
  local_history_cap_ = compute_capped_history_len(
      cfg_.history_len, subsample_size, num_params, scalar_bytes,
      cfg_.history_vram_budget_gib, free_vram_bytes);
  has_local_history_cap_ = true;
  capped_history_len_ = local_history_cap_;
  total_steps_ = std::max<std::int64_t>(
      1, (cfg_.total_iterations > 0) ? cfg_.total_iterations : total_steps);
  reset_to_probe();
}

void LifecycleController::disable() noexcept {
  enabled_ = false;
  reset_to_probe();
}

void LifecycleController::set_horizon(std::int64_t total_steps) noexcept {
  if (total_steps <= 0) return;
  total_steps_ = std::max<std::int64_t>(total_steps, session_step_ + 1);
  if (phase_ != LifecyclePhase::Polish) {
    polish_duration_ = std::max<std::int64_t>(1, polish_steps());
  }
}

void LifecycleController::reset_to_probe() noexcept {
  phase_ = LifecyclePhase::Probe;
  session_step_ = 0;
  steps_in_phase_ = 0;
  probe_vpe_samples_.clear();
  probe_fs_samples_.clear();
  vpe_init_ = 0.0;
  fs_init_ = 0.0;
  vpe_fast_ = 0.0;
  vpe_slow_ = 0.0;
  vpe_ema_init_ = false;
  fs_ema_ = 0.0;
  fs_ema_init_ = false;
  last_cos_ema_ = 0.0;
  vpe_descent_start_ = 0.0;
  vpe_enter_steady_ = 0.0;
  steady_confirm_count_ = 0;
  downshift_confirm_count_ = 0;
  escape_duration_ = escape_steps();
  alpha_ramp_step_ = 0;
  reset_plateau_windows();
  plateau_bursts_used_ = 0;
  burst_duration_ = plateau_burst_steps();
  temp_alpha_ = 2.0;
  temp_alpha_anneal_start_ = 2.0;
  polish_duration_ = std::max<std::int64_t>(1, polish_steps());
  polish_use_history_ = false;
  consec_nonfinite_ = 0;
  transitions_.clear();
}

std::int64_t LifecycleController::escape_steps() const noexcept {
  const std::int64_t raw = static_cast<std::int64_t>(
      std::llround(std::clamp(cfg_.escape_frac, 0.0, 1.0) * static_cast<double>(total_steps_)));
  const std::int64_t lo = std::max<std::int64_t>(1, cfg_.escape_min_steps);
  const std::int64_t hi = std::max<std::int64_t>(lo, cfg_.escape_max_steps);
  return std::clamp(raw, lo, hi);
}

std::int64_t LifecycleController::effective_min_descent_steps() const noexcept {
  const std::int64_t lo = std::max<std::int64_t>(0, cfg_.min_descent_steps);
  const std::int64_t hi = std::max<std::int64_t>(lo, cfg_.max_descent_dwell_steps);
  return std::clamp(total_steps_ / 10, lo, hi);
}

std::int64_t LifecycleController::effective_min_steady_steps() const noexcept {
  const std::int64_t lo = std::max<std::int64_t>(0, cfg_.min_steady_steps);
  const std::int64_t hi = std::max<std::int64_t>(lo, cfg_.max_steady_dwell_steps);
  return std::clamp(total_steps_ / 15, lo, hi);
}

std::int64_t LifecycleController::plateau_burst_steps() const noexcept {
  const std::int64_t raw = static_cast<std::int64_t>(
      std::llround(std::clamp(cfg_.plateau_burst_frac, 0.0, 1.0) *
                   static_cast<double>(total_steps_)));
  const std::int64_t lo = std::max<std::int64_t>(1, cfg_.plateau_burst_min_steps);
  const std::int64_t hi = std::max<std::int64_t>(lo, cfg_.plateau_burst_max_steps);
  return std::clamp(raw, lo, hi);
}

std::int64_t LifecycleController::polish_steps() const noexcept {
  if (total_steps_ <= 0 || cfg_.polish_frac <= 0.0) return 0;
  const std::int64_t raw = static_cast<std::int64_t>(
      std::llround(std::clamp(cfg_.polish_frac, 0.0, 1.0) * static_cast<double>(total_steps_)));
  const std::int64_t max_ps =
      std::max<std::int64_t>(0, total_steps_ - std::max(cfg_.probe_steps, 1) - 1);
  // Cap `polish_min_steps` proportionally to `max_ps / 3` so short budgets scale monotonically
  // without a discontinuous jump at `total_steps_ == probe_steps + polish_min_steps + 1`.
  const std::int64_t eff_min = std::min<std::int64_t>(cfg_.polish_min_steps, max_ps / 3);
  return std::min<std::int64_t>(max_ps, std::max<std::int64_t>(raw, eff_min));
}

double LifecycleController::current_steady_alpha() const noexcept {
  if (capped_history_len_ <= 0) return base_alpha_;
  const double target = std::clamp(cfg_.history_alpha_target, 1.0e-4, 0.99);
  if (cfg_.alpha_ramp_steps <= 0) return target;
  const double frac = std::clamp(
      static_cast<double>(alpha_ramp_step_) / static_cast<double>(cfg_.alpha_ramp_steps),
      0.0, 1.0);
  return base_alpha_ + (target - base_alpha_) * frac;
}

LifecycleStepControl LifecycleController::current_control() const noexcept {
  LifecycleStepControl c{};
  c.phase = phase_;
  c.vee_scale = 1.0;
  c.vee_soft_eps = 0.0;
  c.tempered_active = false;
  c.mcmc_alpha = 2.0;
  c.temp_ess_target = 1.0;
  c.temp_in_ctrl_window = false;
  c.temp_alpha_min = cfg_.temp_alpha_min;
  c.temp_ctrl_gain = cfg_.temp_ctrl_gain;
  c.temp_logw_clip = cfg_.temp_logw_clip;

  c.use_history = false;
  c.history_len = 0;
  c.alpha_eff = base_alpha_;
  c.gauge_weight = 0.0;
  c.history_gamma = cfg_.history_gamma;
  c.history_sigma_fs = cfg_.history_sigma_fs;

  c.use_ps_clip = cfg_.use_ps_clip && (n_electrons_ >= cfg_.ps_clip_min_electrons);
  c.ps_clip_c_o = cfg_.ps_clip_c_o;
  c.ps_clip_c_e = cfg_.ps_clip_c_e;

  c.use_two_way_damping = false;
  c.hold_rprog_unity = false;
  c.damping_min = cfg_.descent_damping_min;
  c.damping_max = cfg_.descent_damping_max;
  c.use_snr_tr = false;
  c.nc_min = cfg_.descent_nc_min;
  c.nc_max = cfg_.descent_nc_max;
  c.in_polish = false;
  c.polish_progress = 0.0;
  c.lr_mult = 1.0;

  switch (phase_) {
    case LifecyclePhase::Probe:
      // Baseline EK-SPRING: alpha=0.20, Path 2A, PS-Clip(8,6) ON, exact V_ee, exact Born 2.0.
      break;

    case LifecyclePhase::Escape: {
      // Mode-A V_ee cosine homotopy s0 -> 1.0 over escape_duration_, safe #R3 spike-only brake, nc=1e-3.
      const double denom = static_cast<double>(std::max<std::int64_t>(escape_duration_, 1));
      const double tau = std::clamp(static_cast<double>(steps_in_phase_) / denom, 0.0, 1.0);
      c.vee_scale = cosine_interp(cfg_.homotopy_vee_scale_init, 1.0, tau);
      c.vee_soft_eps = 0.0;
      c.use_two_way_damping = true;
      c.hold_rprog_unity = true;
      c.damping_min = cfg_.descent_damping_min;
      c.damping_max = cfg_.descent_damping_max;
      c.use_snr_tr = false;
      c.nc_min = 1.0e-3;
      c.nc_max = 1.0e-3;
      break;
    }

    case LifecyclePhase::Descent:
      // Coherent canyon traversal: 0%-overhead Path 2A + safe #R3 SNR-2Way-TR.
      c.use_two_way_damping = true;
      c.hold_rprog_unity = false;
      c.damping_min = cfg_.descent_damping_min;
      c.damping_max = cfg_.descent_damping_max;
      c.use_snr_tr = true;
      c.nc_min = cfg_.descent_nc_min;
      c.nc_max = cfg_.descent_nc_max;
      break;

    case LifecyclePhase::SteadyHistory:
      // High-rank curvature refinement: #R1 History-QGT + Gauge Lock + smooth alpha ramp + full #R3.
      c.use_history = (capped_history_len_ > 0);
      c.history_len = capped_history_len_;
      c.alpha_eff = current_steady_alpha();
      c.gauge_weight = c.use_history ? cfg_.history_gauge_weight : 0.0;
      c.use_two_way_damping = true;
      c.hold_rprog_unity = false;
      c.damping_min = cfg_.steady_damping_min;
      c.damping_max = cfg_.steady_damping_max;
      c.use_snr_tr = true;
      c.nc_min = cfg_.steady_nc_min;
      c.nc_max = cfg_.steady_nc_max;
      break;

    case LifecyclePhase::PlateauBreak: {
      // Active plateau escape: keep #R1 + #R3 + PS-Clip + activate single-alpha ESS Tempered-Born.
      c.use_history = (capped_history_len_ > 0);
      c.history_len = capped_history_len_;
      c.alpha_eff = current_steady_alpha();
      c.gauge_weight = c.use_history ? cfg_.history_gauge_weight : 0.0;
      c.use_two_way_damping = true;
      c.hold_rprog_unity = false;
      c.damping_min = cfg_.steady_damping_min;
      c.damping_max = cfg_.steady_damping_max;
      c.use_snr_tr = true;
      c.nc_min = cfg_.steady_nc_min;
      c.nc_max = cfg_.steady_nc_max;

      const std::int64_t dur = std::max<std::int64_t>(burst_duration_, 1);
      const std::int64_t t_ctrl = static_cast<std::int64_t>(
          std::floor(std::clamp(cfg_.temp_anneal_frac, 0.0, 1.0) * static_cast<double>(dur)));
      if (t_ctrl > 0 && steps_in_phase_ < t_ctrl) {
        const double tau = std::clamp(
            static_cast<double>(steps_in_phase_) / static_cast<double>(t_ctrl), 0.0, 1.0);
        c.temp_in_ctrl_window = true;
        c.temp_ess_target = cosine_interp(cfg_.temp_ess_start, cfg_.temp_ess_end, tau);
        c.mcmc_alpha = std::clamp(temp_alpha_, cfg_.temp_alpha_min, 2.0);
      } else {
        const std::int64_t span = std::max<std::int64_t>(dur - t_ctrl, 1);
        const double tau_a = std::clamp(
            static_cast<double>(steps_in_phase_ - t_ctrl + 1) / static_cast<double>(span),
            0.0, 1.0);
        const double a0 = std::clamp(temp_alpha_anneal_start_, cfg_.temp_alpha_min, 2.0);
        c.temp_in_ctrl_window = false;
        c.temp_ess_target = 1.0;
        c.mcmc_alpha = cosine_interp(a0, 2.0, tau_a);
      }
      c.tempered_active = (c.mcmc_alpha < 2.0 - 1.0e-12);
      break;
    }

    case LifecyclePhase::Polish: {
      // Final exact-H, exact-Born polish: keep/enable #R1 if smooth, cosine-anneal nc_t -> nc_min & lr -> r_min.
      c.use_history = polish_use_history_ && (capped_history_len_ > 0);
      c.history_len = c.use_history ? capped_history_len_ : 0;
      c.alpha_eff = c.use_history ? current_steady_alpha() : base_alpha_;
      c.gauge_weight = c.use_history ? cfg_.history_gauge_weight : 0.0;
      c.use_two_way_damping = true;
      c.hold_rprog_unity = false;
      c.damping_min = c.use_history ? cfg_.steady_damping_min : cfg_.descent_damping_min;
      c.damping_max = c.use_history ? cfg_.steady_damping_max : cfg_.descent_damping_max;
      c.use_snr_tr = true;
      c.nc_min = cfg_.steady_nc_min;
      c.nc_max = c.use_history ? cfg_.steady_nc_max : cfg_.descent_nc_max;
      c.in_polish = true;
      const double denom = static_cast<double>(std::max<std::int64_t>(polish_duration_ - 1, 1));
      c.polish_progress = std::clamp(static_cast<double>(steps_in_phase_) / denom, 0.0, 1.0);
      const double r_min = std::isfinite(cfg_.polish_lr_min_ratio)
                               ? std::clamp(cfg_.polish_lr_min_ratio, 1.0e-12, 1.0)
                               : 1.0;
      c.lr_mult = r_min + (1.0 - r_min) * 0.5 * (1.0 + std::cos(kPi * c.polish_progress));
      break;
    }
  }
  return c;
}

void LifecycleController::enter_phase(LifecyclePhase next_phase,
                                      std::int64_t global_step,
                                      const std::string& reason,
                                      LifecycleStepResult& res) {
  const LifecyclePhase prev = phase_;
  phase_ = next_phase;
  steps_in_phase_ = 0;
  consec_nonfinite_ = 0;
  downshift_confirm_count_ = 0;

  LifecycleTransitionEvent ev{};
  ev.step = global_step;
  ev.from_phase = prev;
  ev.to_phase = next_phase;
  ev.reason = reason;
  ev.vpe = vpe_ema_init_ ? vpe_slow_ : vpe_init_;
  ev.fs_ema = fs_ema_init_ ? fs_ema_ : fs_init_;
  ev.alpha_eff = current_control().alpha_eff;

  transitions_.push_back(ev);
  res.transitioned = true;
  res.event = std::move(ev);
}

LifecycleStepResult LifecycleController::observe_step(const LifecycleStepObservation& obs) {
  LifecycleStepResult res{};
  if (!enabled_) return res;

  // Capture control that governed the just-completed step (needed for PLATEAU_BREAK ESS controller).
  const LifecycleStepControl prev_ctrl = current_control();

  const double vpe = (obs.finite && std::isfinite(obs.energy_var) && obs.energy_var >= 0.0)
                         ? (obs.energy_var / static_cast<double>(n_electrons_))
                         : std::numeric_limits<double>::quiet_NaN();
  const double fs_val = (obs.finite && std::isfinite(obs.step_fs_norm))
                            ? std::clamp(obs.step_fs_norm, 0.0, 10.0)
                            : std::numeric_limits<double>::quiet_NaN();

  if (obs.finite) {
    consec_nonfinite_ = 0;
    if (std::isfinite(vpe)) {
      if (!vpe_ema_init_) {
        vpe_fast_ = vpe;
        vpe_slow_ = vpe;
        vpe_ema_init_ = true;
      } else {
        vpe_fast_ = 0.90 * vpe_fast_ + 0.10 * vpe;
        vpe_slow_ = 0.99 * vpe_slow_ + 0.01 * vpe;
      }
    }
    if (std::isfinite(fs_val)) {
      if (!fs_ema_init_) {
        fs_ema_ = fs_val;
        fs_ema_init_ = true;
      } else {
        fs_ema_ = 0.92 * fs_ema_ + 0.08 * fs_val;
      }
    }
    if (std::isfinite(obs.cos_ema)) {
      last_cos_ema_ = std::clamp(obs.cos_ema, -1.0, 1.0);
    }
  } else {
    ++consec_nonfinite_;
  }

  // Update ESS-controlled tempered alpha if we just ran a step inside PLATEAU_BREAK's control window.
  if (phase_ == LifecyclePhase::PlateauBreak) {
    if (prev_ctrl.temp_in_ctrl_window && obs.is_stats_finite && std::isfinite(obs.is_ess_norm)) {
      const double a_cur = std::clamp(temp_alpha_, cfg_.temp_alpha_min, 2.0);
      temp_alpha_ = std::clamp(
          a_cur + cfg_.temp_ctrl_gain * (prev_ctrl.temp_ess_target - obs.is_ess_norm),
          cfg_.temp_alpha_min, 2.0);
      temp_alpha_anneal_start_ = temp_alpha_;
    }
  }

  // Advance smooth alpha ramp when #R1 history is active.
  if (phase_ == LifecyclePhase::SteadyHistory || phase_ == LifecyclePhase::PlateauBreak ||
      (phase_ == LifecyclePhase::Polish && polish_use_history_)) {
    if (capped_history_len_ > 0 && alpha_ramp_step_ < cfg_.alpha_ramp_steps) {
      ++alpha_ramp_step_;
    }
  }

  // Record probe samples during PROBE.
  if (phase_ == LifecyclePhase::Probe && obs.finite) {
    if (std::isfinite(vpe)) probe_vpe_samples_.push_back(vpe);
    if (std::isfinite(fs_val)) probe_fs_samples_.push_back(fs_val);
  }

  // Advance step counters (now session_step_ is the index of the NEXT step to execute).
  ++session_step_;
  ++steps_in_phase_;

  const std::int64_t p_steps = polish_steps();
  const std::int64_t polish_start = total_steps_ - p_steps;
  const std::int64_t remaining_steps = std::max<std::int64_t>(0, total_steps_ - session_step_);
  const std::int64_t remaining_before_polish =
      std::max<std::int64_t>(0, polish_start - session_step_);

  // ---------------------------------------------------------------------------
  // Phase 0: PROBE exit classification
  // ---------------------------------------------------------------------------
  if (phase_ == LifecyclePhase::Probe) {
    const int p_req = std::max(1, cfg_.probe_steps);
    if (steps_in_phase_ >= p_req) {
      // If every PROBE step was non-finite (`probe_vpe_samples_` empty), avoid misclassifying a
      // diverging start as a low-VPE RHF run by falling back to `homotopy_max_vpe` (direct DESCENT).
      vpe_init_ = compute_median(
          probe_vpe_samples_, vpe_ema_init_ ? vpe_fast_ : std::max(cfg_.homotopy_max_vpe, 1.0));
      fs_init_ = compute_median(probe_fs_samples_, fs_ema_init_ ? fs_ema_ : 0.05);
      if (!vpe_ema_init_) {
        vpe_fast_ = vpe_init_;
        vpe_slow_ = vpe_init_;
        vpe_ema_init_ = true;
      }
      if (!fs_ema_init_) {
        fs_ema_ = fs_init_;
        fs_ema_init_ = true;
      }

      const std::int64_t esc_dur = escape_steps();
      if (vpe_init_ <= cfg_.steady_vpe_thresh && fs_init_ <= cfg_.probe_steady_fs_thresh) {
        // Already-converged checkpoint auto-detect: skip ESCAPE & DESCENT cleanly!
        vpe_enter_steady_ = std::max(vpe_init_, 1.0e-4);
        alpha_ramp_step_ = 0;
        reset_plateau_windows();
        res.request_flush_history = true;
        res.request_reanchor_r3 = true;
        enter_phase(LifecyclePhase::SteadyHistory, obs.step, "probe_converged_ckpt", res);
      } else if (cfg_.allow_homotopy && n_electrons_ >= cfg_.homotopy_min_electrons &&
                 vpe_init_ < cfg_.homotopy_max_vpe && remaining_steps >= 4 * esc_dur) {
        // From-scratch RHF / multireference auto-detect: launch Mode-A Homotopy ESCAPE!
        escape_duration_ = esc_dur;
        reset_plateau_windows();
        res.request_reanchor_r3 = true;
        enter_phase(LifecyclePhase::Escape, obs.step, "probe_from_scratch_homotopy", res);
      } else {
        // Cold no-pretrain, tiny 4e system, or short budget: enter DESCENT directly!
        vpe_descent_start_ = std::max(vpe_init_, 1.0e-6);
        steady_confirm_count_ = 0;
        reset_plateau_windows();
        res.request_reanchor_r3 = true;
        const std::string rsn =
            (vpe_init_ >= cfg_.homotopy_max_vpe)
                ? "probe_high_vpe_direct_descent"
                : ((n_electrons_ < cfg_.homotopy_min_electrons) ? "probe_small_ne_direct_descent"
                                                                : "probe_short_or_no_hom_descent");
        enter_phase(LifecyclePhase::Descent, obs.step, rsn, res);
      }
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // Global POLISH preemption (guaranteed exact-H, exact-Born tail window)
  // ---------------------------------------------------------------------------
  if (phase_ != LifecyclePhase::Polish && p_steps > 0 && session_step_ >= polish_start) {
    const LifecyclePhase prev = phase_;
    polish_duration_ = std::max<std::int64_t>(1, total_steps_ - session_step_);
    if (prev == LifecyclePhase::Escape) {
      polish_use_history_ = false;
      res.request_reanchor_r3 = true;
      reset_plateau_windows();
    } else if (prev == LifecyclePhase::PlateauBreak) {
      polish_use_history_ = (capped_history_len_ > 0);
      temp_alpha_ = 2.0;
      temp_alpha_anneal_start_ = 2.0;
      res.request_reset_tempered_alpha = true;
      reset_plateau_windows();
    } else if (prev == LifecyclePhase::SteadyHistory) {
      polish_use_history_ = (capped_history_len_ > 0);
      reset_plateau_windows();
    } else {
      // DESCENT -> POLISH: only enable #R1 with smooth ramp if already quiet & converged.
      const bool quiet_enough = (capped_history_len_ > 0) && vpe_ema_init_ && fs_ema_init_ &&
                                (vpe_slow_ <= cfg_.polish_hist_vpe_max) &&
                                (fs_ema_ <= cfg_.polish_hist_fs_max);
      polish_use_history_ = quiet_enough;
      if (quiet_enough) {
        vpe_enter_steady_ = std::max(vpe_slow_, 1.0e-4);
        alpha_ramp_step_ = 0;
        res.request_flush_history = true;
      }
    }
    enter_phase(LifecyclePhase::Polish, obs.step, "enter_final_polish_window", res);
    return res;
  }

  // ---------------------------------------------------------------------------
  // Phase 1: ESCAPE -> DESCENT
  // ---------------------------------------------------------------------------
  if (phase_ == LifecyclePhase::Escape) {
    if (consec_nonfinite_ >= 3 || steps_in_phase_ >= escape_duration_) {
      if (vpe_ema_init_) {
        vpe_slow_ = vpe_fast_;
      }
      vpe_descent_start_ = std::max(vpe_fast_, 1.0e-6);
      steady_confirm_count_ = 0;
      reset_plateau_windows();
      res.request_reanchor_r3 = true;
      enter_phase(LifecyclePhase::Descent, obs.step,
                  (consec_nonfinite_ >= 3) ? "escape_nonfinite_abort" : "escape_homotopy_complete",
                  res);
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // Phase 2: DESCENT -> STEADY_HISTORY (with variance deceleration & hysteresis)
  // ---------------------------------------------------------------------------
  if (phase_ == LifecyclePhase::Descent) {
    const bool vpe_ok =
        vpe_ema_init_ &&
        ((vpe_slow_ <= cfg_.steady_vpe_thresh) ||
         (vpe_slow_ <= cfg_.descent_rel_vpe_thresh &&
          vpe_slow_ <= cfg_.descent_rel_vpe_ratio * std::max(vpe_descent_start_, 1.0e-12)));
    const bool fs_ok = fs_ema_init_ && (fs_ema_ <= cfg_.steady_fs_thresh);
    const bool decel_ok =
        vpe_ema_init_ && (vpe_fast_ >= cfg_.steady_vpe_ratio_min * vpe_slow_) &&
        (vpe_fast_ <= cfg_.downshift_vpe_mult * std::max(vpe_slow_, cfg_.steady_vpe_thresh));

    if (obs.finite && vpe_ok && fs_ok && decel_ok) {
      ++steady_confirm_count_;
    } else {
      steady_confirm_count_ = 0;
    }

    if (steps_in_phase_ >= effective_min_descent_steps() &&
        steady_confirm_count_ >= std::max(1, cfg_.steady_confirm_steps) &&
        remaining_before_polish >= cfg_.steady_min_remaining_steps) {
      vpe_enter_steady_ = std::max(vpe_slow_, 1.0e-4);
      alpha_ramp_step_ = 0;
      steady_confirm_count_ = 0;
      reset_plateau_windows();
      res.request_flush_history = true;
      enter_phase(LifecyclePhase::SteadyHistory, obs.step, "descent_converged_to_steady", res);
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // Phase 3: STEADY_HISTORY -> Safety Downshift OR PLATEAU_BREAK
  // ---------------------------------------------------------------------------
  if (phase_ == LifecyclePhase::SteadyHistory) {
    // 1. Safety downshift to DESCENT on sustained basin breakout / destabilization:
    const double safe_vpe_ref = std::max(vpe_enter_steady_, cfg_.steady_vpe_thresh);
    const bool vpe_blown =
        vpe_ema_init_ && (vpe_fast_ > cfg_.downshift_vpe_mult * safe_vpe_ref);
    const bool fs_blown =
        fs_ema_init_ && (fs_ema_ > cfg_.downshift_fs_mult * cfg_.steady_fs_thresh);
    const bool nan_blown = (consec_nonfinite_ >= 3);

    if (steps_in_phase_ >= cfg_.downshift_grace_steps && obs.finite && (vpe_blown || fs_blown)) {
      ++downshift_confirm_count_;
    } else if (obs.finite) {
      downshift_confirm_count_ = 0;
    }
    const bool metric_blown =
        (downshift_confirm_count_ >= std::max(1, cfg_.downshift_confirm_steps));

    if (metric_blown || nan_blown) {
      vpe_descent_start_ = std::max(vpe_fast_, 1.0e-6);
      steady_confirm_count_ = 0;
      downshift_confirm_count_ = 0;
      reset_plateau_windows();
      res.request_flush_history = true;
      const std::string rsn =
          nan_blown ? "steady_downshift_nonfinite"
                    : (vpe_blown ? "steady_downshift_vpe_spike" : "steady_downshift_fs_spike");
      enter_phase(LifecyclePhase::Descent, obs.step, rsn, res);
      return res;
    }

    // 2. Rolling two-adjacent-window exact-Born energy plateau detector:
    if (obs.finite && std::isfinite(obs.energy_mean)) {
      curr_win_.push(obs.energy_mean);
      const std::int64_t W = std::max<std::int64_t>(2, cfg_.plateau_window);
      if (curr_win_.count >= W) {
        if (prev_win_.count >= W) {
          const double var_prev = prev_win_.sample_var();
          const double var_curr = curr_win_.sample_var();
          const double se_sq =
              (var_prev / static_cast<double>(prev_win_.count)) +
              (var_curr / static_cast<double>(curr_win_.count));
          const double se_diff = std::sqrt(std::max(0.0, se_sq));
          const double e_diff = curr_win_.mean - prev_win_.mean;
          const bool plateau_fired =
              std::isfinite(e_diff) && std::isfinite(se_diff) &&
              (e_diff >= (-cfg_.plateau_z * se_diff - 1.0e-15));
          const std::int64_t b_steps = plateau_burst_steps();
          if (plateau_fired && cfg_.allow_plateau_break &&
              steps_in_phase_ >= effective_min_steady_steps() &&
              plateau_bursts_used_ < cfg_.max_plateau_bursts &&
              remaining_before_polish >= b_steps) {
            ++plateau_bursts_used_;
            burst_duration_ = b_steps;
            temp_alpha_ = std::clamp(cfg_.temp_alpha_init, cfg_.temp_alpha_min, 2.0);
            temp_alpha_anneal_start_ = temp_alpha_;
            reset_plateau_windows();
            enter_phase(LifecyclePhase::PlateauBreak, obs.step, "steady_plateau_detected", res);
            return res;
          }
        }
        // Shift tumbling window cleanly (zero overlap -> independent adjacent SE_diff):
        prev_win_ = curr_win_;
        curr_win_.reset();
      }
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // Phase 4: PLATEAU_BREAK -> Safety Downshift OR return to STEADY_HISTORY
  // ---------------------------------------------------------------------------
  if (phase_ == LifecyclePhase::PlateauBreak) {
    const double safe_vpe_ref = std::max(vpe_enter_steady_, cfg_.steady_vpe_thresh);
    const bool vpe_blown =
        vpe_ema_init_ && (vpe_fast_ > cfg_.plateau_downshift_vpe_mult * safe_vpe_ref);
    const bool nan_blown = (consec_nonfinite_ >= 3);
    if (obs.finite && vpe_blown) {
      ++downshift_confirm_count_;
    } else if (obs.finite) {
      downshift_confirm_count_ = 0;
    }
    const bool metric_blown =
        (downshift_confirm_count_ >= std::max(1, cfg_.downshift_confirm_steps));
    if (metric_blown || nan_blown) {
      temp_alpha_ = 2.0;
      temp_alpha_anneal_start_ = 2.0;
      vpe_descent_start_ = std::max(vpe_fast_, 1.0e-6);
      steady_confirm_count_ = 0;
      downshift_confirm_count_ = 0;
      reset_plateau_windows();
      res.request_flush_history = true;
      res.request_reset_tempered_alpha = true;
      enter_phase(LifecyclePhase::Descent, obs.step,
                  nan_blown ? "plateau_downshift_nonfinite" : "plateau_downshift_vpe_spike", res);
      return res;
    }

    if (steps_in_phase_ >= burst_duration_) {
      temp_alpha_ = 2.0;
      temp_alpha_anneal_start_ = 2.0;
      reset_plateau_windows();
      res.request_reset_tempered_alpha = true;
      enter_phase(LifecyclePhase::SteadyHistory, obs.step, "plateau_burst_complete", res);
    }
    return res;
  }

  // ---------------------------------------------------------------------------
  // Phase 5: POLISH (stays strictly exact-H, exact-Born; safety-drops #R1 if destabilized)
  // ---------------------------------------------------------------------------
  if (phase_ == LifecyclePhase::Polish && polish_use_history_) {
    const double safe_ref = std::max(vpe_enter_steady_, cfg_.steady_vpe_thresh);
    const bool vpe_blown =
        vpe_ema_init_ && (vpe_fast_ > cfg_.plateau_downshift_vpe_mult * safe_ref);
    if (obs.finite && vpe_blown) {
      ++downshift_confirm_count_;
    } else if (obs.finite) {
      downshift_confirm_count_ = 0;
    }
    if (downshift_confirm_count_ >= std::max(1, cfg_.downshift_confirm_steps) ||
        consec_nonfinite_ >= 3) {
      polish_use_history_ = false;
      downshift_confirm_count_ = 0;
      res.request_flush_history = true;
    }
  }
  return res;
}

core::Tensor<double> LifecycleController::serialize() const {
  const std::size_t n_pv = probe_vpe_samples_.size();
  const std::size_t n_pf = probe_fs_samples_.size();
  core::Tensor<double> t({kSerializeHeaderSize + n_pv + n_pf}, true);
  t[0] = kSerializeVersion;
  t[1] = static_cast<double>(static_cast<int>(phase_));
  t[2] = static_cast<double>(session_step_);
  t[3] = static_cast<double>(total_steps_);
  t[4] = static_cast<double>(steps_in_phase_);
  t[5] = static_cast<double>(n_electrons_);
  t[6] = base_alpha_;
  t[7] = static_cast<double>(capped_history_len_);
  t[8] = vpe_init_;
  t[9] = fs_init_;
  t[10] = vpe_fast_;
  t[11] = vpe_slow_;
  t[12] = vpe_ema_init_ ? 1.0 : 0.0;
  t[13] = fs_ema_;
  t[14] = fs_ema_init_ ? 1.0 : 0.0;
  t[15] = last_cos_ema_;
  t[16] = vpe_descent_start_;
  t[17] = vpe_enter_steady_;
  t[18] = static_cast<double>(steady_confirm_count_);
  t[19] = static_cast<double>(escape_duration_);
  t[20] = static_cast<double>(alpha_ramp_step_);
  t[21] = static_cast<double>(plateau_bursts_used_);
  t[22] = static_cast<double>(burst_duration_);
  t[23] = temp_alpha_;
  t[24] = temp_alpha_anneal_start_;
  t[25] = static_cast<double>(polish_duration_);
  t[26] = polish_use_history_ ? 1.0 : 0.0;
  t[27] = static_cast<double>(consec_nonfinite_);
  t[28] = static_cast<double>(prev_win_.count);
  t[29] = prev_win_.mean;
  t[30] = prev_win_.m2;
  t[31] = static_cast<double>(curr_win_.count);
  t[32] = curr_win_.mean;
  t[33] = curr_win_.m2;
  t[34] = static_cast<double>(downshift_confirm_count_);
  t[35] = static_cast<double>(n_pv);
  t[36] = static_cast<double>(n_pf);
  for (std::size_t i = 0; i < n_pv; ++i) t[kSerializeHeaderSize + i] = probe_vpe_samples_[i];
  for (std::size_t i = 0; i < n_pf; ++i) t[kSerializeHeaderSize + n_pv + i] = probe_fs_samples_[i];
  return t;
}

bool LifecycleController::deserialize(const core::Tensor<double>& t) {
  if (t.size() < 36 || !std::isfinite(t[0])) return false;
  const long long ver = std::llround(t[0]);
  if (ver != 1 && ver != static_cast<long long>(kSerializeVersion)) return false;

  const std::size_t hdr_size = (ver >= 2) ? kSerializeHeaderSize : 36;
  if (t.size() < hdr_size) return false;
  const std::size_t idx_npv = (ver >= 2) ? 35 : 34;
  const std::size_t idx_npf = (ver >= 2) ? 36 : 35;
  if (!std::isfinite(t[idx_npv]) || !std::isfinite(t[idx_npf])) return false;
  const auto n_pv_raw = static_cast<std::int64_t>(std::llround(t[idx_npv]));
  const auto n_pf_raw = static_cast<std::int64_t>(std::llround(t[idx_npf]));
  if (n_pv_raw < 0 || n_pf_raw < 0 || n_pv_raw > kMaxProbeSamples || n_pf_raw > kMaxProbeSamples) {
    return false;
  }
  const std::size_t n_pv = static_cast<std::size_t>(n_pv_raw);
  const std::size_t n_pf = static_cast<std::size_t>(n_pf_raw);
  if (t.size() < hdr_size + n_pv + n_pf) return false;

  transitions_.clear();
  phase_ = clamp_phase_int(static_cast<int>(safe_i64(t[1], 0, 0)));
  session_step_ = safe_i64(t[2], 0, 0);
  total_steps_ = safe_i64(t[3], 1, 1);
  steps_in_phase_ = safe_i64(t[4], 0, 0);
  n_electrons_ = static_cast<int>(safe_i64(t[5], 1, 1));
  base_alpha_ = safe_clamp(t[6], 1.0e-4, 0.99, 0.20);
  const int saved_h = std::clamp(static_cast<int>(safe_i64(t[7], 0, 0)), 0, 16);
  capped_history_len_ =
      has_local_history_cap_ ? std::min(saved_h, local_history_cap_) : saved_h;
  vpe_init_ = std::max(0.0, finite_or(t[8], 0.0));
  fs_init_ = std::max(0.0, finite_or(t[9], 0.0));
  vpe_fast_ = std::max(0.0, finite_or(t[10], vpe_init_));
  vpe_slow_ = std::max(0.0, finite_or(t[11], vpe_fast_));
  vpe_ema_init_ = std::isfinite(t[12]) && (t[12] > 0.5) && std::isfinite(t[10]) && std::isfinite(t[11]);
  fs_ema_ = std::max(0.0, finite_or(t[13], fs_init_));
  fs_ema_init_ = std::isfinite(t[14]) && (t[14] > 0.5) && std::isfinite(t[13]);
  last_cos_ema_ = safe_clamp(t[15], -1.0, 1.0, 0.0);
  vpe_descent_start_ = std::max(0.0, finite_or(t[16], vpe_fast_));
  vpe_enter_steady_ = std::max(0.0, finite_or(t[17], cfg_.steady_vpe_thresh));
  steady_confirm_count_ = static_cast<int>(safe_i64(t[18], 0, 0));
  escape_duration_ = safe_i64(t[19], 1, escape_steps());
  alpha_ramp_step_ = safe_i64(t[20], 0, 0);
  plateau_bursts_used_ = static_cast<int>(safe_i64(t[21], 0, 0));
  burst_duration_ = safe_i64(t[22], 1, plateau_burst_steps());
  temp_alpha_ = safe_clamp(t[23], cfg_.temp_alpha_min, 2.0, 2.0);
  temp_alpha_anneal_start_ = safe_clamp(t[24], cfg_.temp_alpha_min, 2.0, temp_alpha_);
  polish_duration_ = safe_i64(t[25], 1, std::max<std::int64_t>(1, polish_steps()));
  polish_use_history_ = std::isfinite(t[26]) && (t[26] > 0.5) && (capped_history_len_ > 0);
  consec_nonfinite_ = static_cast<int>(safe_i64(t[27], 0, 0));
  prev_win_.count = safe_i64(t[28], 0, 0);
  prev_win_.mean = finite_or(t[29], 0.0);
  prev_win_.m2 = std::max(0.0, finite_or(t[30], 0.0));
  if (!std::isfinite(t[28]) || prev_win_.count == 0 || !std::isfinite(t[29]) ||
      !std::isfinite(t[30])) {
    prev_win_.reset();
  }
  curr_win_.count = safe_i64(t[31], 0, 0);
  curr_win_.mean = finite_or(t[32], 0.0);
  curr_win_.m2 = std::max(0.0, finite_or(t[33], 0.0));
  if (!std::isfinite(t[31]) || curr_win_.count == 0 || !std::isfinite(t[32]) ||
      !std::isfinite(t[33])) {
    curr_win_.reset();
  }
  downshift_confirm_count_ = (ver >= 2) ? static_cast<int>(safe_i64(t[34], 0, 0)) : 0;
  probe_vpe_samples_.clear();
  probe_vpe_samples_.reserve(n_pv);
  for (std::size_t i = 0; i < n_pv; ++i) {
    const double v = t[hdr_size + i];
    if (std::isfinite(v) && v >= 0.0) probe_vpe_samples_.push_back(v);
  }
  probe_fs_samples_.clear();
  probe_fs_samples_.reserve(n_pf);
  for (std::size_t i = 0; i < n_pf; ++i) {
    const double v = t[hdr_size + n_pv + i];
    if (std::isfinite(v) && v >= 0.0) probe_fs_samples_.push_back(v);
  }
  return true;
}

core::Tensor<double> LifecycleController::serialize_transitions() const {
  if (transitions_.empty()) return core::Tensor<double>{};
  core::Tensor<double> t({transitions_.size(), 6}, false);
  for (std::size_t i = 0; i < transitions_.size(); ++i) {
    const auto& ev = transitions_[i];
    t(i, 0) = static_cast<double>(ev.step);
    t(i, 1) = static_cast<double>(static_cast<int>(ev.from_phase));
    t(i, 2) = static_cast<double>(static_cast<int>(ev.to_phase));
    t(i, 3) = ev.vpe;
    t(i, 4) = ev.fs_ema;
    t(i, 5) = ev.alpha_eff;
  }
  return t;
}

void LifecycleController::deserialize_transitions(const core::Tensor<double>& t) {
  transitions_.clear();
  if (t.empty() || t.rank() != 2 || t.dim(1) < 6) return;
  const std::size_t n = t.dim(0);
  transitions_.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    LifecycleTransitionEvent ev{};
    ev.step = safe_i64(t(i, 0), 0, 0);
    ev.from_phase = clamp_phase_int(static_cast<int>(safe_i64(t(i, 1), 0, 0)));
    ev.to_phase = clamp_phase_int(static_cast<int>(safe_i64(t(i, 2), 0, 0)));
    ev.reason = "restored";
    ev.vpe = std::max(0.0, finite_or(t(i, 3), 0.0));
    ev.fs_ema = std::max(0.0, finite_or(t(i, 4), 0.0));
    ev.alpha_eff = safe_clamp(t(i, 5), 1.0e-4, 0.99, base_alpha_);
    transitions_.push_back(std::move(ev));
  }
}

}  // namespace ferminet::opt
