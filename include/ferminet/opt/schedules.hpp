#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ferminet::opt {

/// Inverse-time power-law learning rate schedule (`train.py:1399-1401`):
/// `lr(t) = rate * (1 / (1 + t / delay))^decay`.
struct LrScheduleConfig {
  double rate = 0.05;
  double decay = 1.0;
  double delay = 100000.0;

  double eval(std::int64_t step) const noexcept {
    if (delay <= 0.0 || decay == 0.0) {
      return rate;
    }
    const double t = static_cast<double>(step < 0 ? 0 : step);
    return rate * std::pow(1.0 / (1.0 + t / delay), decay);
  }
};

/// Linear warmup momentum schedule (`preconditioners.py:355-372`).
struct MomentumScheduleConfig {
  double mu = 0.99;
  double mu_init = 0.80;
  std::int64_t warmup_steps = 200;

  double eval(std::int64_t step) const noexcept {
    if (warmup_steps <= 0) {
      return mu;
    }
    double frac = static_cast<double>(step) / static_cast<double>(warmup_steps);
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    return mu_init + frac * (mu - mu_init);
  }
};

/// Tikhonov / proximal damping modes across SPRING, K-SPRING, EK-SPRING, and KFAC.
enum class DampingMode {
  Fixed,
  Decay,
  Spectral,
  Variance,
  Adaptive,
};

struct DampingConfig {
  double damping = 1.0e-3;
  DampingMode mode = DampingMode::Fixed;
  double damping_min = 1.0e-5;
  double damping_max = 1.0e-1;
  double damping_decay = 0.0;
  double damping_delay = 10000.0;
  double spectral_scale = 1.0e-3;
  double var_ema_decay = 0.95;  ///< Used by `DampingMode::Adaptive` (EK-SPRING)
};

/// Persistent running variance state for `DampingMode::Adaptive` (`ekspring.py:1084-1133`).
struct AdaptiveVarState {
  double ema_energy_var = 0.0;
  double ref_energy_var = 0.0;
  bool initialized = false;
};

/// Compute shock-proof lower-envelope variance brake `sqrt(clamp(ema_var / ref_var, 1, 1e4)) >= 1.0`,
/// updating `adaptive_state` in-place.
double compute_adaptive_var_brake(const DampingConfig& cfg,
                                  std::int64_t step,
                                  double energy_variance,
                                  AdaptiveVarState* adaptive_state) noexcept;

/// Compute deterministic learning-rate co-scaling factor `decay_fac(t)^coscale_exp` coupled
/// to damping decay (decoupled from `var_brake` so variance spikes never raise the learning rate).
inline double compute_lr_damping_coscale(const DampingConfig& cfg,
                                         std::int64_t step,
                                         double coscale_exp) noexcept {
  if (coscale_exp <= 0.0 || cfg.damping <= 0.0 || cfg.damping_decay <= 0.0 ||
      cfg.damping_delay <= 0.0 ||
      (cfg.mode != DampingMode::Adaptive && cfg.mode != DampingMode::Decay)) {
    return 1.0;
  }
  const double t = static_cast<double>(step < 0 ? 0 : step);
  const double raw_fac = std::pow(1.0 + t / cfg.damping_delay, -cfg.damping_decay);
  const double min_fac = std::min(std::max(cfg.damping_min / cfg.damping, 1.0e-6), 1.0);
  const double decay_fac = std::min(std::max(raw_fac, min_fac), 1.0);
  return std::pow(decay_fac, coscale_exp);
}

struct CoscaledDampingResult {
  double lam = 0.0;
  double lam_base = 0.0;
  double lr_coscale = 1.0;
};

/// Evaluate `DampingMode::Adaptive` damping with optional batch-/variance-invariant noise floor
/// `noise_floor_scale * sqrt(ref_energy_var / batch_walkers)` and coupled LR co-scaling
/// `(lam_base / cfg.damping)^lr_coscale_exp` (EK-SPRING v3 co-scaling law).
inline CoscaledDampingResult compute_coscaled_adaptive_damping(
    const DampingConfig& cfg,
    std::int64_t step,
    double clipped_variance,
    std::size_t batch_walkers,
    double noise_floor_scale,
    double lr_coscale_exp,
    AdaptiveVarState* adaptive_state) noexcept {
  const double brake = compute_adaptive_var_brake(cfg, step, clipped_variance, adaptive_state);
  const double t = static_cast<double>(step < 0 ? 0 : step);
  const bool has_decay = (cfg.damping_delay > 0.0 && cfg.damping_decay > 0.0);
  const double decay_fac =
      has_decay ? std::pow(1.0 + t / cfg.damping_delay, -cfg.damping_decay) : 1.0;
  double raw_base = cfg.damping * decay_fac;
  bool noise_active = false;
  if (noise_floor_scale > 0.0 && batch_walkers > 0 && adaptive_state != nullptr &&
      adaptive_state->initialized && std::isfinite(adaptive_state->ref_energy_var) &&
      adaptive_state->ref_energy_var > 0.0) {
    const double lam_noise =
        noise_floor_scale *
        std::sqrt(adaptive_state->ref_energy_var / static_cast<double>(batch_walkers));
    const double capped_noise = std::min(lam_noise, cfg.damping);
    if (capped_noise > raw_base) {
      raw_base = capped_noise;
      noise_active = true;
    }
  }
  const double lam_hi = std::min(std::max(cfg.damping, cfg.damping_min), cfg.damping_max);
  const double lam_base = std::min(std::max(raw_base, cfg.damping_min), lam_hi);
  const double lam = std::min(std::max(lam_base * brake, cfg.damping_min), cfg.damping_max);
  double lr_coscale = 1.0;
  if (lr_coscale_exp > 0.0 && has_decay && cfg.damping > 0.0) {
    double ratio = 1.0;
    if (noise_active) {
      ratio = std::min(std::max(lam_base / cfg.damping, 1.0e-6), 1.0);
    } else {
      const double min_fac = std::min(std::max(cfg.damping_min / cfg.damping, 1.0e-6), 1.0);
      ratio = std::min(std::max(decay_fac, min_fac), 1.0);
    }
    lr_coscale = std::pow(ratio, lr_coscale_exp);
  }
  return {lam, lam_base, lr_coscale};
}

/// Evaluate scheduled late-stage local-energy clip multiplier:
/// holds `clip_init` for `step < ramp_start`, then linearly ramps to `clip_late` over `ramp_start`
/// steps (`ramp_start == 0` switches immediately to `clip_late`; `clip_late <= 0` disables).
inline double eval_scheduled_clip(double clip_init,
                                  double clip_late,
                                  std::int64_t ramp_start,
                                  std::int64_t step) noexcept {
  if (clip_late <= 0.0 || clip_init <= 0.0) return clip_init;
  if (ramp_start <= 0) return clip_late;
  if (step <= ramp_start) return clip_init;
  const double prog =
      std::min(static_cast<double>(step - ramp_start) / static_cast<double>(ramp_start), 1.0);
  return clip_init + prog * (clip_late - clip_init);
}

/// Evaluate damping `lambda_t` according to `cfg.mode` (`preconditioners.py:375-413`,
/// `spring.py:569-572`, `ekspring.py:1084-1133`).
double compute_damping(const DampingConfig& cfg,
                       std::int64_t step,
                       double gram_trace_mean = 0.0,
                       double energy_variance = 0.0,
                       AdaptiveVarState* adaptive_state = nullptr) noexcept;

/// Compute intensive Gram trace mean `tr(G_c) / min(max(M_total, 1), ref_m)` (`spring.py:569-571`),
/// where `ref_m = 512 * (is_complex ? 2 : 1)`.
double compute_intensive_gram_trace_mean(double gram_trace,
                                         std::size_t m_total,
                                         bool is_complex) noexcept;

/// Subspace blending weight schedule `alpha_t in (0, 1)` for K-SPRING and EK-SPRING.
enum class AlphaScheduleMode {
  Fixed,
  Decay,
  Cosine,
};

struct AlphaScheduleConfig {
  double alpha = 0.8;
  AlphaScheduleMode mode = AlphaScheduleMode::Fixed;
  double alpha_min = 0.2;
  double alpha_decay = 1.0;
  double alpha_delay = 10000.0;

  double eval(std::int64_t step) const noexcept;
};

/// Cosine trust-region norm-constraint annealing (`ekspring.py:256-281`).
struct CosineAnnealConfig {
  double nc_init = 3.0e-3;
  double nc_min = 1.0e-3;
  std::int64_t anneal_steps = 10000;

  double eval(std::int64_t step) const noexcept;
};

/// Output of weighted local-energy clipping and centering (`spring.py:179-245`, `loss.py:92-151`).
struct LocalEnergyClipResult {
  double mean_re = 0.0;
  double mean_im = 0.0;
  double clipped_mean_re = 0.0;
  double clipped_mean_im = 0.0;
  double variance = 0.0;
  double clipped_variance = 0.0;
  std::vector<double> weights;      ///< Normalized walker probabilities `p_i` (`sum p_i = 1`)
  std::vector<double> clipped_re;   ///< Clipped real local energies `[B]`
  std::vector<double> clipped_im;   ///< Clipped imag local energies `[B]` (empty if `!is_complex`)
  std::vector<double> eps_bar;      ///< `[B]` real or `[2*B]` (`[eps_re; eps_im]`) weighted residuals
};

/// Weighted median of `values[0..n-1]` with non-negative weights `probs[0..n-1]` (`spring.py:136-162`).
double weighted_median(const double* values, const double* probs, std::size_t n);

/// Clip and center local energies for SPRING / VMC (`spring.py:179-245`):
///   - `local_energy_re`: `[B]` real parts of local energy
///   - `local_energy_im`: optional `[B]` imaginary parts (`nullptr` when `!is_complex`)
///   - `raw_weights`: optional `[B]` non-negative SMC/importance weights (`nullptr` -> uniform `1/B`)
///   - `clip_local_energy`: total-variation multiplier `c` (`<= 0` disables clipping)
///   - `clip_from_median`: center TV window around weighted median (`true`) vs weighted mean (`false`)
///   - `center_at_clipped_energy`: center residual `eps_bar` at clipped mean (`true`) vs unclipped mean (`false`)
LocalEnergyClipResult clip_and_center_local_energies(const double* local_energy_re,
                                                     const double* local_energy_im,
                                                     std::size_t num_walkers,
                                                     bool is_complex,
                                                     double clip_local_energy = 5.0,
                                                     bool clip_from_median = false,
                                                     bool center_at_clipped_energy = true,
                                                     const double* raw_weights = nullptr);

}  // namespace ferminet::opt
