#include "ferminet/opt/schedules.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace ferminet::opt {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

double clamp_val(double x, double lo, double hi) noexcept {
  return x < lo ? lo : (x > hi ? hi : x);
}

void clip_1d_component(const double* v,
                       const double* p,
                       std::size_t n,
                       double clip_local_energy,
                       bool clip_from_median,
                       bool center_at_clipped_energy,
                       double& mean_out,
                       double& clipped_mean_out,
                       double& unclipped_var_out,
                       double& clipped_var_out,
                       double* v_clipped_out,
                       double* eps_bar_out) {
  double v_mean = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    v_mean += p[i] * v[i];
  }
  mean_out = v_mean;

  double var_raw = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = v[i] - v_mean;
    var_raw += p[i] * d * d;
  }
  unclipped_var_out = var_raw;

  if (clip_local_energy > 0.0) {
    double center = clip_from_median ? weighted_median(v, p, n) : v_mean;
    if (!std::isfinite(center)) center = 0.0;
    double tv = 0.0;
    double w_fin = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isfinite(v[i])) {
        const double wi = (std::isfinite(p[i]) && p[i] > 0.0) ? p[i] : 0.0;
        tv += wi * std::abs(v[i] - center);
        w_fin += wi;
      }
    }
    if (w_fin > 0.0) tv /= w_fin;
    const double half_w = clip_local_energy * tv;
    const double lo = center - half_w;
    const double hi = center + half_w;
    for (std::size_t i = 0; i < n; ++i) {
      v_clipped_out[i] = std::isnan(v[i]) ? center : clamp_val(v[i], lo, hi);
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      v_clipped_out[i] = v[i];
    }
  }

  double c_mean = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    c_mean += p[i] * v_clipped_out[i];
  }
  clipped_mean_out = c_mean;

  double var_clip = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = v_clipped_out[i] - c_mean;
    var_clip += p[i] * d * d;
  }
  clipped_var_out = var_clip;

  const double ref = (center_at_clipped_energy || !std::isfinite(v_mean)) ? c_mean : v_mean;
  for (std::size_t i = 0; i < n; ++i) {
    eps_bar_out[i] = std::sqrt(p[i]) * (v_clipped_out[i] - ref);
  }
}

}  // namespace

double compute_intensive_gram_trace_mean(double gram_trace,
                                         std::size_t m_total,
                                         bool is_complex) noexcept {
  const std::size_t ref_m = is_complex ? 1024 : 512;
  const std::size_t eff_m = std::min(std::max<std::size_t>(m_total, 1), ref_m);
  return gram_trace / static_cast<double>(eff_m);
}

double compute_adaptive_var_brake(const DampingConfig& cfg,
                                  std::int64_t step,
                                  double energy_variance,
                                  AdaptiveVarState* adaptive_state) noexcept {
  // A non-finite variance (NaN/Inf walker batch) must not poison the persistent EMA state:
  // reuse the current EMA (or a neutral 1.0 before initialization) for this step.
  double cur_var = std::max(energy_variance, 1.0e-12);
  if (!std::isfinite(energy_variance)) {
    cur_var = (adaptive_state != nullptr && adaptive_state->initialized &&
               std::isfinite(adaptive_state->ema_energy_var))
                  ? adaptive_state->ema_energy_var
                  : 1.0;
  }
  double ratio = 1.0;
  if (adaptive_state != nullptr) {
    if (!adaptive_state->initialized || step == 0) {
      adaptive_state->ema_energy_var = cur_var;
      adaptive_state->ref_energy_var = cur_var;
      adaptive_state->initialized = true;
    } else {
      adaptive_state->ema_energy_var =
          cfg.var_ema_decay * adaptive_state->ema_energy_var +
          (1.0 - cfg.var_ema_decay) * cur_var;
      // Continuously track the lowest smoothed variance envelope achieved so far:
      // - During healthy variance descent, ref_energy_var follows ema_energy_var downward
      //   (ratio = 1.0), so high pretrain variance never pins damping at damping_min.
      // - Whenever variance rebounds above the best smoothed floor (destabilization / spikes),
      //   ratio = ema_energy_var / ref_energy_var > 1.0 immediately brakes by raising damping.
      if (adaptive_state->ema_energy_var < adaptive_state->ref_energy_var) {
        adaptive_state->ref_energy_var = adaptive_state->ema_energy_var;
      }
    }
    ratio = clamp_val(adaptive_state->ema_energy_var /
                          std::max(adaptive_state->ref_energy_var, 1.0e-12),
                      1.0, 1.0e4);
  }
  return std::sqrt(ratio);
}

double compute_damping(const DampingConfig& cfg,
                       std::int64_t step,
                       double gram_trace_mean,
                       double energy_variance,
                       AdaptiveVarState* adaptive_state) noexcept {
  const double t = static_cast<double>(step < 0 ? 0 : step);
  double decay_fac = 1.0;
  if (cfg.damping_delay > 0.0 && cfg.damping_decay > 0.0) {
    decay_fac = std::pow(1.0 + t / cfg.damping_delay, -cfg.damping_decay);
  }

  switch (cfg.mode) {
    case DampingMode::Fixed:
      // Exact match to `preconditioners.py:395`: `'fixed'` returns `damping` unclipped.
      return cfg.damping;
    case DampingMode::Decay:
      return clamp_val(cfg.damping * decay_fac, cfg.damping_min, cfg.damping_max);
    case DampingMode::Spectral:
      return clamp_val(cfg.spectral_scale * gram_trace_mean * decay_fac,
                       cfg.damping_min, cfg.damping_max);
    case DampingMode::Variance: {
      const double sigma = std::sqrt(std::max(energy_variance, 0.0));
      return clamp_val(cfg.damping * sigma, cfg.damping_min, cfg.damping_max);
    }
    case DampingMode::Adaptive: {
      const double brake = compute_adaptive_var_brake(cfg, step, energy_variance, adaptive_state);
      // Clamp deterministic decayed base damping to `[damping_min, damping_max]` before applying
      // `brake` so variance-rebound braking stays active even after late damping reaches `damping_min`.
      const double base_lam = clamp_val(cfg.damping * decay_fac, cfg.damping_min, cfg.damping_max);
      return clamp_val(base_lam * brake, cfg.damping_min, cfg.damping_max);
    }
  }
  return cfg.damping;
}

double AlphaScheduleConfig::eval(std::int64_t step) const noexcept {
  const double t = static_cast<double>(step < 0 ? 0 : step);
  double val = alpha;
  switch (mode) {
    case AlphaScheduleMode::Fixed:
      val = alpha;
      break;
    case AlphaScheduleMode::Decay:
      if (alpha_delay > 0.0) {
        val = alpha_min + (alpha - alpha_min) * std::pow(1.0 + t / alpha_delay, -alpha_decay);
      }
      break;
    case AlphaScheduleMode::Cosine:
      if (alpha_delay > 0.0) {
        const double prog = clamp_val(t / alpha_delay, 0.0, 1.0);
        val = alpha_min + 0.5 * (alpha - alpha_min) * (1.0 + std::cos(kPi * prog));
      }
      break;
  }
  return clamp_val(val, 1.0e-6, 1.0 - 1.0e-6);
}

double CosineAnnealConfig::eval(std::int64_t step) const noexcept {
  if (anneal_steps <= 0) {
    return nc_init;
  }
  const double prog = clamp_val(static_cast<double>(step) / static_cast<double>(anneal_steps),
                                0.0, 1.0);
  return nc_min + 0.5 * (nc_init - nc_min) * (1.0 + std::cos(kPi * prog));
}

double weighted_median(const double* values, const double* probs, std::size_t n) {
  if (n == 0) return 0.0;

  std::vector<std::size_t> order;
  order.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(values[i]) && std::isfinite(probs[i]) && probs[i] >= 0.0) {
      order.push_back(i);
    }
  }
  if (order.empty()) return 0.0;
  if (order.size() == 1) return values[order[0]];

  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return values[a] < values[b];
  });

  double total_p = 0.0;
  for (std::size_t idx : order) {
    total_p += probs[idx];
  }
  const double half = 0.5 * total_p;
  double cum = 0.0;
  for (std::size_t idx : order) {
    cum += probs[idx];
    if (cum >= half) {
      return values[idx];
    }
  }
  return values[order.back()];
}

LocalEnergyClipResult clip_and_center_local_energies(const double* local_energy_re,
                                                     const double* local_energy_im,
                                                     std::size_t num_walkers,
                                                     bool is_complex,
                                                     double clip_local_energy,
                                                     bool clip_from_median,
                                                     bool center_at_clipped_energy,
                                                     const double* raw_weights) {
  LocalEnergyClipResult res;
  if (num_walkers == 0) {
    return res;
  }

  res.weights.resize(num_walkers, 1.0 / static_cast<double>(num_walkers));
  if (raw_weights != nullptr) {
    double w_sum = 0.0;
    for (std::size_t i = 0; i < num_walkers; ++i) {
      const double wi = (std::isfinite(raw_weights[i]) && raw_weights[i] > 0.0)
                            ? raw_weights[i]
                            : 0.0;
      res.weights[i] = wi;
      w_sum += wi;
    }
    if (std::isfinite(w_sum) && w_sum > 0.0) {
      const double inv_w = 1.0 / w_sum;
      for (std::size_t i = 0; i < num_walkers; ++i) {
        res.weights[i] *= inv_w;
      }
    } else {
      std::fill(res.weights.begin(), res.weights.end(),
                1.0 / static_cast<double>(num_walkers));
    }
  }

  res.clipped_re.resize(num_walkers, 0.0);
  res.eps_bar.resize(is_complex ? (2 * num_walkers) : num_walkers, 0.0);

  double var_re = 0.0;
  double cvar_re = 0.0;
  clip_1d_component(local_energy_re, res.weights.data(), num_walkers,
                    clip_local_energy, clip_from_median, center_at_clipped_energy,
                    res.mean_re, res.clipped_mean_re, var_re, cvar_re,
                    res.clipped_re.data(), res.eps_bar.data());

  double var_im = 0.0;
  double cvar_im = 0.0;
  if (is_complex) {
    res.clipped_im.resize(num_walkers, 0.0);
    std::vector<double> zero_im;
    const double* im_ptr = local_energy_im;
    if (im_ptr == nullptr) {
      zero_im.assign(num_walkers, 0.0);
      im_ptr = zero_im.data();
    }
    clip_1d_component(im_ptr, res.weights.data(), num_walkers,
                      clip_local_energy, clip_from_median, center_at_clipped_energy,
                      res.mean_im, res.clipped_mean_im, var_im, cvar_im,
                      res.clipped_im.data(), res.eps_bar.data() + num_walkers);
  }

  res.variance = var_re + var_im;
  res.clipped_variance = cvar_re + cvar_im;
  return res;
}

}  // namespace ferminet::opt
