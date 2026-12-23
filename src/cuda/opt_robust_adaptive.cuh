#pragma once

// =============================================================================
// src/cuda/opt_robust_adaptive.cuh
//
// Zero-extra-E_L-cost robust & adaptive SR breakthroughs for GpuSpringOptimizer
// and GpuEkSpringOptimizer:
//   #1. PS-Clip / Huber-IRLS Joint Score+Energy Robust Weighting
//   #3. Multi-Shift LOO/GCV Spectral Filtering (MS-SR) + PRIME-SR Adaptive Momentum
//   #4. Fubini-Study Preconditioned Langevin (FS-SGLD) + Cyclical SGDR helpers
//
// Included inside `namespace ferminet::cuda::opt` from `src/cuda/opt.cu`
// (standard headers are included at file scope in `src/cuda/opt.cu`).
// =============================================================================

namespace robust_detail {

// -----------------------------------------------------------------------------
// Host robust statistics helpers (median, MAD, PS-Clip Huber-IRLS weights)
// -----------------------------------------------------------------------------

inline double host_median_of_finite(std::vector<double> vals) {
  std::size_t m = 0;
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (std::isfinite(vals[i])) vals[m++] = vals[i];
  }
  vals.resize(m);
  if (m == 0) return 0.0;
  const std::size_t h = m / 2;
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(h), vals.end());
  double med = vals[h];
  if ((m % 2) == 0) {
    med = 0.5 * (med + *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(h)));
  }
  return med;
}

struct PsClipWeightsResult {
  std::vector<double> p_tilde;     ///< `[M]` renormalized Huber-IRLS walker weights (sum = 1)
  std::vector<double> q;           ///< `[M]` `sqrt(p_tilde[b] / p_base[b])`
  std::vector<double> u;           ///< `[M]` `sqrt(p_tilde[b])` (`||u||_2 = 1`)
  std::vector<double> w_shift;     ///< `[M]` `p_tilde[b] / sqrt(p_base[b]) = q[b] * u[b]`
  std::vector<double> w_score;     ///< `[M]` score Huber weight `w_b^O in [0, 1]`
  std::vector<double> w_energy;    ///< `[M]` energy Huber weight `w_b^E in [0, 1]`
  double ess_ratio = 1.0;          ///< `ESS(p_tilde) / M = 1 / (M * sum_b p_tilde_b^2)`
  double effective_c_o = 5.0;      ///< Final `c_O` after ESS safeguard
  bool any_downweighted = false;
};

/// Compute consistent joint score + energy Huber-IRLS walker weights `p_tilde_b` with
/// ESS safeguard raising `c_O` whenever `ESS(p_tilde) / M < ess_min`.
inline PsClipWeightsResult compute_ps_clip_weights_host(const double* p_base,
                                                        const double* score_norms,
                                                        const double* local_energy,
                                                        std::size_t M,
                                                        double c_o,
                                                        double c_e,
                                                        double ess_min,
                                                        const double* local_energy_im = nullptr) {
  PsClipWeightsResult res;
  res.p_tilde.assign(M, 0.0);
  res.q.assign(M, 1.0);
  res.u.assign(M, 0.0);
  res.w_shift.assign(M, 0.0);
  res.w_score.assign(M, 1.0);
  res.w_energy.assign(M, 1.0);
  res.effective_c_o = c_o;
  if (M == 0) return res;

  // Normalize base probabilities `p[b]`:
  std::vector<double> p(M, 0.0);
  double p_sum = 0.0;
  for (std::size_t b = 0; b < M; ++b) {
    const double pb = (p_base != nullptr) ? p_base[b] : (1.0 / static_cast<double>(M));
    if (std::isfinite(pb) && pb > 0.0) {
      p[b] = pb;
      p_sum += pb;
    }
  }
  if (p_sum <= 1.0e-30) {
    const double unif = 1.0 / static_cast<double>(M);
    std::fill(p.begin(), p.end(), unif);
  } else {
    for (double& pb : p) pb /= p_sum;
  }

  // 1. Energy Huber weights `w_b^E` (real or complex radial residual):
  if (local_energy != nullptr && c_e > 0.0) {
    std::vector<double> er_vec(local_energy, local_energy + M);
    const double med_er = host_median_of_finite(er_vec);
    double med_ei = 0.0;
    if (local_energy_im != nullptr) {
      std::vector<double> ei_vec(local_energy_im, local_energy_im + M);
      med_ei = host_median_of_finite(ei_vec);
    }
    double tv = 0.0;
    double p_fin_sum = 0.0;
    for (std::size_t b = 0; b < M; ++b) {
      const bool fin = std::isfinite(local_energy[b]) &&
                       (local_energy_im == nullptr || std::isfinite(local_energy_im[b]));
      if (fin) {
        const double der = local_energy[b] - med_er;
        const double dei = (local_energy_im != nullptr) ? (local_energy_im[b] - med_ei) : 0.0;
        const double r = (local_energy_im != nullptr) ? std::hypot(der, dei) : std::abs(der);
        tv += p[b] * r;
        p_fin_sum += p[b];
      }
    }
    if (p_fin_sum > 1.0e-30 && p_fin_sum < 1.0 - 1.0e-12) tv /= p_fin_sum;
    const double tau_e = c_e * tv;
    for (std::size_t b = 0; b < M; ++b) {
      const bool fin = std::isfinite(local_energy[b]) &&
                       (local_energy_im == nullptr || std::isfinite(local_energy_im[b]));
      if (!fin) {
        res.w_energy[b] = 0.0;
      } else if (tv <= 1.0e-30) {
        // Exact eigenstate (constant E_L): zero residuals -> unit energy weights.
        res.w_energy[b] = 1.0;
      } else {
        const double der = local_energy[b] - med_er;
        const double dei = (local_energy_im != nullptr) ? (local_energy_im[b] - med_ei) : 0.0;
        const double r = (local_energy_im != nullptr) ? std::hypot(der, dei) : std::abs(der);
        if (r <= tau_e) {
          res.w_energy[b] = 1.0;
        } else {
          const double ratio = tau_e / r;
          res.w_energy[b] = ratio * ratio;
        }
      }
    }
  } else if (local_energy != nullptr) {
    for (std::size_t b = 0; b < M; ++b) {
      const bool fin = std::isfinite(local_energy[b]) &&
                       (local_energy_im == nullptr || std::isfinite(local_energy_im[b]));
      res.w_energy[b] = fin ? 1.0 : 0.0;
    }
  }

  // Compute baseline energy-only ESS so the `c_O` safeguard never loops when `p * w_E`
  // already sits below `ess_min`:
  double ess_e_only = 1.0;
  {
    double s1 = 0.0, s2 = 0.0;
    for (std::size_t b = 0; b < M; ++b) {
      const double pe = p[b] * res.w_energy[b];
      s1 += pe;
      s2 += pe * pe;
    }
    if (s1 > 1.0e-30 && s2 > 1.0e-60) {
      ess_e_only = (s1 * s1) / (static_cast<double>(M) * s2);
    }
  }
  const double ess_target = std::min(ess_min, 0.995 * ess_e_only);

  // 2. Score Huber weights `w_b^O` with ESS safeguard raising `c_O`:
  double med_s = 0.0;
  double mad_s = 0.0;
  bool has_scores = (score_norms != nullptr);
  if (has_scores) {
    std::vector<double> s_vec(M);
    for (std::size_t b = 0; b < M; ++b) {
      s_vec[b] = (std::isfinite(score_norms[b]) && score_norms[b] >= 0.0)
                     ? score_norms[b]
                     : std::numeric_limits<double>::quiet_NaN();
    }
    med_s = host_median_of_finite(s_vec);
    std::vector<double> abs_dev;
    abs_dev.reserve(M);
    for (double sv : s_vec) {
      if (std::isfinite(sv)) abs_dev.push_back(std::abs(sv - med_s));
    }
    mad_s = host_median_of_finite(abs_dev);
    // Floor MAD >= 1e-6 * median(s) (prevents zero-threshold collapse on uniform norms):
    const double mad_floor = 1.0e-6 * std::max(med_s, 1.0e-30);
    if (mad_s < mad_floor) mad_s = mad_floor;
  }

  double c_o_eff = c_o;
  const int max_ess_iters = (has_scores && c_o > 0.0 && med_s > 1.0e-30) ? 14 : 1;
  for (int it = 0; it < max_ess_iters; ++it) {
    const double tau_s = med_s + c_o_eff * 1.4826 * mad_s;
    bool any_score_clipped = false;
    for (std::size_t b = 0; b < M; ++b) {
      if (!has_scores) {
        res.w_score[b] = 1.0;
      } else if (!std::isfinite(score_norms[b]) || score_norms[b] < 0.0) {
        res.w_score[b] = 0.0;
      } else if (c_o <= 0.0 || med_s <= 1.0e-30) {
        res.w_score[b] = 1.0;
      } else {
        const double sb = score_norms[b];
        double wo = 1.0;
        if (sb > tau_s) {
          const double ratio = tau_s / sb;
          wo = ratio * ratio;
        }
        res.w_score[b] = wo;
        if (wo < 1.0 - 1.0e-9) any_score_clipped = true;
      }
    }

    double u_sum = 0.0;
    for (std::size_t b = 0; b < M; ++b) {
      res.p_tilde[b] = p[b] * res.w_score[b] * res.w_energy[b];
      u_sum += res.p_tilde[b];
    }
    if (u_sum <= 1.0e-30) {
      res.p_tilde = p;
      std::fill(res.w_score.begin(), res.w_score.end(), 1.0);
      std::fill(res.w_energy.begin(), res.w_energy.end(), 1.0);
      u_sum = 1.0;
    } else {
      for (double& pt : res.p_tilde) pt /= u_sum;
    }

    double sum_sq = 0.0;
    for (double pt : res.p_tilde) sum_sq += pt * pt;
    res.ess_ratio = (sum_sq > 1.0e-60) ? (1.0 / (static_cast<double>(M) * sum_sq)) : 1.0;
    res.effective_c_o = c_o_eff;

    if (res.ess_ratio >= ess_target || !any_score_clipped) break;
    c_o_eff *= 1.5;
  }

  res.any_downweighted = false;
  for (std::size_t b = 0; b < M; ++b) {
    const double wc = res.w_score[b] * res.w_energy[b];
    if (std::abs(wc - 1.0) > 1.0e-12) res.any_downweighted = true;
    const double pt = res.p_tilde[b];
    res.u[b] = std::sqrt(std::max(pt, 0.0));
    if (p[b] > 1.0e-30) {
      res.q[b] = std::sqrt(std::max(pt / p[b], 0.0));
      res.w_shift[b] = pt / std::sqrt(p[b]);
    } else {
      res.q[b] = 0.0;
      res.w_shift[b] = 0.0;
    }
  }
  return res;
}

/// Recompute centered/clipped `eps_bar_b = sqrt(p_tilde_b) * (E_clip_b - E_ref_tilde)` on host
/// using `p_tilde` consistently (guarantees exact `eps_bar == 0` when `E_L == const`).
inline void compute_reweighted_eps_bar_host(const double* local_energy,
                                            const double* p_tilde,
                                            std::size_t B,
                                            double clip_mult,
                                            bool clip_from_median,
                                            bool center_at_clipped,
                                            std::vector<double>& eps_bar_out,
                                            double& mean_re_out,
                                            double& var_out) {
  eps_bar_out.assign(B, 0.0);
  if (B == 0) {
    mean_re_out = 0.0;
    var_out = 0.0;
    return;
  }
  const ferminet::opt::LocalEnergyClipResult clip = ferminet::opt::clip_and_center_local_energies(
      local_energy, nullptr, B, /*is_complex=*/false, clip_mult, clip_from_median,
      center_at_clipped, p_tilde);
  eps_bar_out = clip.eps_bar;
  mean_re_out = clip.mean_re;
  var_out = clip.variance;
}

// -----------------------------------------------------------------------------
// MS-SR (Multi-Shift LOO / GCV Stacking) & PRIME-SR Host Solvers
// -----------------------------------------------------------------------------

/// Generate K spectrum-adaptive shifts `lambda_m = max(lambda_min, quantile_{q_m}(sigma_+))`
/// with `q_m = (m + 0.5) / K` (`{0.1, 0.3, 0.5, 0.7, 0.9}` for `K = 5`).
inline std::vector<double> build_ms_sr_shifts_host(const std::vector<double>& sigma_clamped,
                                                   int K,
                                                   double lambda_min,
                                                   double lambda_fallback) {
  const int k_safe = std::clamp(K, 1, 16);
  const double lmin = std::max(lambda_min, 1.0e-30);
  double max_sig = 0.0;
  for (double s : sigma_clamped) {
    if (std::isfinite(s) && s > max_sig) max_sig = s;
  }
  std::vector<double> pos;
  pos.reserve(sigma_clamped.size());
  const double pos_thresh = 1.0e-12 * max_sig;
  for (double s : sigma_clamped) {
    if (std::isfinite(s) && s > pos_thresh) pos.push_back(s);
  }
  std::vector<double> shifts(static_cast<std::size_t>(k_safe), std::max(lmin, lambda_fallback));
  if (pos.empty()) return shifts;
  std::sort(pos.begin(), pos.end());
  const std::size_t np = pos.size();
  for (int m = 0; m < k_safe; ++m) {
    const double q = (static_cast<double>(m) + 0.5) / static_cast<double>(k_safe);
    const double idx_f = q * static_cast<double>(np - 1);
    const std::size_t i0 = static_cast<std::size_t>(std::floor(idx_f));
    const std::size_t i1 = std::min(i0 + 1, np - 1);
    const double frac = idx_f - static_cast<double>(i0);
    const double val = (1.0 - frac) * pos[i0] + frac * pos[i1];
    shifts[static_cast<std::size_t>(m)] = std::max(lmin, val);
  }
  return shifts;
}

/// Exact Euclidean projection onto the probability simplex `Delta^{K-1}` (Duchi et al. 2008).
inline void project_onto_simplex_host(std::vector<double>& w) {
  const std::size_t K = w.size();
  if (K == 0) return;
  if (K == 1) {
    w[0] = 1.0;
    return;
  }
  std::vector<double> u = w;
  std::sort(u.begin(), u.end(), std::greater<double>());
  double cssv = 0.0;
  std::size_t rho = 0;
  for (std::size_t i = 0; i < K; ++i) {
    cssv += u[i];
    const double t = (cssv - 1.0) / static_cast<double>(i + 1);
    if (u[i] - t > 0.0) rho = i;
  }
  double sum_rho = 0.0;
  for (std::size_t i = 0; i <= rho; ++i) sum_rho += u[i];
  const double theta = (sum_rho - 1.0) / static_cast<double>(rho + 1);
  double w_sum = 0.0;
  for (std::size_t i = 0; i < K; ++i) {
    w[i] = std::max(w[i] - theta, 0.0);
    w_sum += w[i];
  }
  if (w_sum > 1.0e-30) {
    for (double& x : w) x /= w_sum;
  } else {
    std::fill(w.begin(), w.end(), 1.0 / static_cast<double>(K));
  }
}

/// Solve tiny `K x K` simplex QP: `w* = argmin_{w in Delta^{K-1}} w^T Q w`
/// via Nesterov Accelerated Projected Gradient Descent (converges to <1e-12 in <10 us).
inline std::vector<double> solve_simplex_qp_host(const std::vector<double>& Q_rowmajor, int K) {
  const std::size_t k = static_cast<std::size_t>(std::max(K, 1));
  std::vector<double> w(k, 1.0 / static_cast<double>(k));
  if (k == 1 || Q_rowmajor.size() < k * k) return w;

  double max_diag = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    const double d = Q_rowmajor[i * k + i];
    if (std::isfinite(d) && d > max_diag) max_diag = d;
  }
  if (!(max_diag > 1.0e-30)) return w;

  // Symmetrize & normalize `Q_hat = 0.5*(Q + Q^T) / max_diag + 1e-12 * I`:
  std::vector<double> Qh(k * k, 0.0);
  double frob_sq = 0.0;
  for (std::size_t i = 0; i < k; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      double qij = 0.5 * (Q_rowmajor[i * k + j] + Q_rowmajor[j * k + i]) / max_diag;
      if (!std::isfinite(qij)) qij = 0.0;
      if (i == j) qij = std::max(qij, 0.0) + 1.0e-12;
      Qh[i * k + j] = qij;
      frob_sq += qij * qij;
    }
  }
  const double L = std::max(std::sqrt(frob_sq), 1.0e-12);
  const double step = 1.0 / L;

  // Warm-start at minimum diagonal entry (best single shift):
  std::size_t best_m = 0;
  for (std::size_t i = 1; i < k; ++i) {
    if (Qh[i * k + i] < Qh[best_m * k + best_m]) best_m = i;
  }
  std::fill(w.begin(), w.end(), 0.0);
  w[best_m] = 1.0;

  std::vector<double> y = w;
  std::vector<double> grad(k, 0.0);
  double t_nes = 1.0;

  auto quad_val = [&](const std::vector<double>& x) {
    double val = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
      double row = 0.0;
      for (std::size_t j = 0; j < k; ++j) row += Qh[i * k + j] * x[j];
      val += x[i] * row;
    }
    return val;
  };

  double best_obj = quad_val(w);
  std::vector<double> w_best = w;

  for (int it = 0; it < 300; ++it) {
    for (std::size_t i = 0; i < k; ++i) {
      double g = 0.0;
      for (std::size_t j = 0; j < k; ++j) g += Qh[i * k + j] * y[j];
      grad[i] = g;
    }
    std::vector<double> w_next(k);
    for (std::size_t i = 0; i < k; ++i) w_next[i] = y[i] - step * grad[i];
    project_onto_simplex_host(w_next);

    const double obj_next = quad_val(w_next);
    if (obj_next < best_obj) {
      best_obj = obj_next;
      w_best = w_next;
    }

    // Adaptive restart (O'Donoghue & Candes): if objective increased, restart momentum
    double diff_sq = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
      const double d = w_next[i] - w[i];
      diff_sq += d * d;
    }
    if (obj_next > quad_val(w) + 1.0e-15) {
      t_nes = 1.0;
      y = w_next;
    } else {
      const double t_next = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_nes * t_nes));
      const double beta = (t_nes - 1.0) / t_next;
      for (std::size_t i = 0; i < k; ++i) {
        y[i] = w_next[i] + beta * (w_next[i] - w[i]);
      }
      t_nes = t_next;
    }
    w = std::move(w_next);
    if (diff_sq < 1.0e-26) break;
  }

  project_onto_simplex_host(w_best);
  return w_best;
}

/// Scale-invariant numerically stable GCV softmax weights `w in Delta^{K-1}`.
inline std::vector<double> solve_gcv_weights_host(const std::vector<double>& gcv_vals) {
  const std::size_t k = gcv_vals.size();
  std::vector<double> w(k, (k > 0) ? (1.0 / static_cast<double>(k)) : 0.0);
  if (k <= 1) return w;

  double g_min = std::numeric_limits<double>::infinity();
  for (double g : gcv_vals) {
    if (std::isfinite(g) && g >= 0.0 && g < g_min) g_min = g;
  }
  if (!std::isfinite(g_min)) return w;

  constexpr double kGcvSharpness = 10.0;
  const double denom = std::max(g_min, 1.0e-30);
  double w_sum = 0.0;
  for (std::size_t m = 0; m < k; ++m) {
    if (std::isfinite(gcv_vals[m]) && gcv_vals[m] >= 0.0) {
      const double rel = (gcv_vals[m] - g_min) / denom;
      w[m] = std::exp(-std::min(kGcvSharpness * rel, 60.0));
    } else {
      w[m] = 0.0;
    }
    w_sum += w[m];
  }
  if (w_sum > 1.0e-30) {
    for (double& x : w) x /= w_sum;
  } else {
    std::fill(w.begin(), w.end(), 1.0 / static_cast<double>(k));
  }
  return w;
}

struct PrimeSrResult {
  double mu_new = 0.0;
  double mu_raw = 0.0;
  double d_eff = 0.0;
  double rho_range = 0.0;
  double cos_theta = 0.0;
  bool restarted = false;
};

/// Compute PRIME-SR adaptive momentum from exact eigenspectrum `(sigma, V^T o_prev)`
/// and tangent alignment `cos(theta_t) = <o_prev, rhs> / (||o_prev|| ||rhs||)`.
inline PrimeSrResult compute_prime_sr_momentum_host(const std::vector<double>& sigma_clamped,
                                                    const std::vector<double>& vt_oprev,
                                                    double prev_metric_norm_sq,
                                                    double oprev_dot_rhs,
                                                    double oprev_norm_sq,
                                                    double rhs_norm_sq,
                                                    double lambda_ref,
                                                    double prev_mu,
                                                    const ferminet::opt::RobustOptConfig& rcfg) {
  PrimeSrResult out{};
  const std::size_t M = sigma_clamped.size();
  const double lam = std::max(lambda_ref, 1.0e-30);

  double d_eff = 0.0;
  double range_num = 0.0;
  for (std::size_t i = 0; i < M; ++i) {
    const double s = std::max(sigma_clamped[i], 0.0);
    const double denom = s + lam;
    d_eff += s / denom;
    if (i < vt_oprev.size()) {
      const double vp = vt_oprev[i];
      range_num += (s / (denom * denom)) * (vp * vp);
    }
  }
  out.d_eff = d_eff;
  const double mu_max = std::clamp(rcfg.prime_mu_max, 0.0, 0.9999);
  const double prev_mu_safe = std::clamp(prev_mu, 0.0, mu_max);

  // If no carried velocity yet (step 0 or right after reset), keep initialized `prev_mu`
  // without artificially collapsing momentum to 0:
  if (!(prev_metric_norm_sq > 1.0e-24) || M == 0) {
    out.rho_range = 0.0;
    out.cos_theta = 0.0;
    out.mu_raw = prev_mu_safe;
    out.mu_new = prev_mu_safe;
    return out;
  }

  out.rho_range = std::clamp(range_num / std::max(prev_metric_norm_sq, 1.0e-30), 0.0, 1.0);
  const double cos_denom = std::sqrt(std::max(oprev_norm_sq, 0.0) * std::max(rhs_norm_sq, 0.0));
  out.cos_theta = (cos_denom > 1.0e-30) ? std::clamp(oprev_dot_rhs / cos_denom, -1.0, 1.0) : 0.0;

  const double frac_deff = d_eff / static_cast<double>(M);
  const double raw_denom = out.rho_range + rcfg.prime_c0 * frac_deff;
  out.mu_raw = (raw_denom > 1.0e-30) ? (mu_max * (out.rho_range / raw_denom)) : 0.0;

  if (cos_denom > 1.0e-30 && out.cos_theta < rcfg.prime_restart_cos) {
    out.mu_new = std::clamp(rcfg.prime_restart_factor * prev_mu_safe, 0.0, mu_max);
    out.restarted = true;
  } else {
    const double beta = std::clamp(rcfg.prime_beta, 1.0e-4, 1.0);
    out.mu_new = std::clamp((1.0 - beta) * prev_mu_safe + beta * out.mu_raw, 0.0, mu_max);
    out.restarted = false;
  }
  return out;
}

// -----------------------------------------------------------------------------
// CUDA Kernels: PS-Clip Algebraic Re-Centering `(I - u u^T) Q`
// -----------------------------------------------------------------------------

template <typename T>
__global__ void extract_gram_diag_f64_kernel(const T* G_t, std::size_t M, double* diag_out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < M) {
    diag_out[i] = static_cast<double>(G_t[i * M + i]);
  }
}

void launch_ps_clip_scale_gram_f64(CudaContext& ctx,
                                   double* G_f64,
                                   const double* q,
                                   std::size_t M);

void launch_ps_clip_recenter_gram_f64(CudaContext& ctx,
                                      double* G_f64,
                                      double* G_chol_f64,
                                      const double* u,
                                      const double* gqu,
                                      const double* utgqu_ptr,
                                      std::size_t M,
                                      double lambda_diag);

/// Apply `(I - u u^T) Q` to a vector `x_in[0..M)` -> `x_out[0..M)` (supports in-place).
template <typename T>
__global__ void ps_clip_apply_proj_q_vec_kernel(const T* x_in,
                                                const double* q,
                                                const double* u,
                                                std::size_t M,
                                                T* x_out) {
  __shared__ double smem[8];
  __shared__ double s_dot;
  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < M; i += blockDim.x) {
    const double qx = q[i] * static_cast<double>(x_in[i]);
    loc = fma(u[i], qx, loc);
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) s_dot = tot;
  __syncthreads();
  const double dot = s_dot;
  for (std::size_t i = threadIdx.x; i < M; i += blockDim.x) {
    const double qx = q[i] * static_cast<double>(x_in[i]);
    x_out[i] = static_cast<T>(qx - u[i] * dot);
  }
}

/// Apply transpose `Q (I - u u^T)` to each row of `[K, M]` (`vecs_km -> out_km`, supports in-place).
template <typename T>
__global__ void ps_clip_apply_q_proj_T_rows_kernel(ConstDeviceMatrixView<T> vecs_km,
                                                   const double* q,
                                                   const double* u,
                                                   DeviceMatrixView<T> out_km) {
  __shared__ double smem[8];
  __shared__ double s_dot;
  const std::size_t row = blockIdx.x;
  const std::size_t M = vecs_km.cols();
  if (row >= vecs_km.rows()) return;
  const T* src = vecs_km.row_ptr(row);
  T* dst = out_km.row_ptr(row);

  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < M; i += blockDim.x) {
    loc = fma(u[i], static_cast<double>(src[i]), loc);
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) s_dot = tot;
  __syncthreads();
  const double dot = s_dot;
  for (std::size_t i = threadIdx.x; i < M; i += blockDim.x) {
    dst[i] = static_cast<T>(q[i] * (static_cast<double>(src[i]) - u[i] * dot));
  }
}

/// Recompute clean Huber-IRLS diagonal Fisher EMA in SPRING from `O_tilde` so rank-1 nodal
/// `1/Psi` spikes never corrupt future `d_diag_ema_`.
template <typename T>
__global__ void ps_clip_recompute_spring_ema_kernel(ConstDeviceMatrixView<T> O_tilde,
                                                    const T* d_D,
                                                    const double* q,
                                                    const double* w_shift,
                                                    double gamma_f,
                                                    const double* ema_backup,
                                                    double* ema_inout) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = O_tilde.rows();
  const std::size_t P = O_tilde.cols();
  const std::size_t ld = O_tilde.ld();
  if (j >= P) return;

  const T* col = O_tilde.data() + j;
  double s_sq = 0.0;
  double s_mean = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    const double v = static_cast<double>(col[i * ld]);
    const double qv = q[i] * v;
    s_sq = fma(qv, qv, s_sq);
    s_mean = fma(w_shift[i], v, s_mean);
  }
  const double dj = static_cast<double>(d_D[j]);
  const double m2_new = fmax(dj * (s_sq - s_mean * s_mean), 0.0);
  ema_inout[j] = gamma_f * ema_backup[j] + (1.0 - gamma_f) * m2_new;
}

/// Recompute clean Huber-IRLS EKFAC diagonal EMA (Path 2B) from whitened `A_r`.
template <typename T>
__global__ void ps_clip_recompute_ekfac_ema_mat_kernel(ConstDeviceMatrixView<T> A_r,
                                                       const T* m_inv_sqrt,
                                                       const double* q,
                                                       const double* w_shift,
                                                       double beta_ek,
                                                       const double* ema_in,
                                                       double* ema_next_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t r = A_r.rows();
  const std::size_t P = A_r.cols();
  const std::size_t ld = A_r.ld();
  if (j >= P) return;

  const double mis = static_cast<double>(m_inv_sqrt[j]);
  if (mis <= 1.0e-150) {
    ema_next_out[j] = beta_ek * ema_in[j];
    return;
  }
  const double mj = 1.0 / (mis * mis);
  const T* col = A_r.data() + j;
  double s_sq = 0.0;
  double s_mean = 0.0;
  for (std::size_t i = 0; i < r; ++i) {
    const double v = static_cast<double>(col[i * ld]);
    const double qv = q[i] * v;
    s_sq = fma(qv, qv, s_sq);
    s_mean = fma(w_shift[i], v, s_mean);
  }
  const double sb_new = fmax(mj * (s_sq - s_mean * s_mean), 0.0);
  ema_next_out[j] = beta_ek * ema_in[j] + (1.0 - beta_ek) * sb_new;
}

/// Recompute clean Huber-IRLS EKFAC diagonal EMA (Path 2A packed slabs) from whitened `A_r`.
template <typename T, typename KronDesc, typename SlabDesc>
__global__ void ps_clip_recompute_ekfac_ema_slabs_kernel(const T* A_r_base,
                                                         std::size_t r,
                                                         const SlabDesc* slabs,
                                                         std::size_t num_slabs,
                                                         const T* m_inv_sqrt_packed,
                                                         std::size_t total_kron,
                                                         const KronDesc* kron_descs,
                                                         std::size_t num_kron,
                                                         const std::uint32_t* nonkron_indices,
                                                         const double* q,
                                                         const double* w_shift,
                                                         double beta_ek,
                                                         const double* ema_in,
                                                         double* ema_next_out) {
  const std::uint32_t bid = blockIdx.x;
  std::size_t lo = 0, hi = num_slabs;
  while (lo + 1 < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1);
    if (slabs[mid].tile0 <= bid) lo = mid;
    else hi = mid;
  }
  const SlabDesc sb = slabs[lo];
  const std::size_t lc = static_cast<std::size_t>(bid - sb.tile0) * blockDim.x + threadIdx.x;
  if (lc >= sb.K) return;
  const std::size_t col = sb.col0 + lc;
  const double mis = static_cast<double>(m_inv_sqrt_packed[col]);
  double sb_new = 0.0;
  if (mis > 1.0e-150) {
    const double mj = 1.0 / (mis * mis);
    const T* col_ptr = A_r_base + r * sb.col0 + lc;
    double s_sq = 0.0;
    double s_mean = 0.0;
    for (std::size_t i = 0; i < r; ++i) {
      const double v = static_cast<double>(col_ptr[i * sb.K]);
      const double qv = q[i] * v;
      s_sq = fma(qv, qv, s_sq);
      s_mean = fma(w_shift[i], v, s_mean);
    }
    sb_new = fmax(mj * (s_sq - s_mean * s_mean), 0.0);
  }

  std::size_t p_idx = 0;
  if (col < total_kron) {
    // Binary search `kron_descs` by `packed_off`:
    std::size_t klo = 0, khi = num_kron;
    while (klo + 1 < khi) {
      const std::size_t km = klo + ((khi - klo) >> 1);
      if (kron_descs[km].packed_off <= col) klo = km;
      else khi = km;
    }
    const KronDesc kd = kron_descs[klo];
    const std::size_t rem = col - kd.packed_off;
    p_idx = kron_sub_param_index(kd, rem);
  } else {
    p_idx = static_cast<std::size_t>(nonkron_indices[col - total_kron]);
  }
  ema_next_out[p_idx] = beta_ek * ema_in[p_idx] + (1.0 - beta_ek) * sb_new;
}

/// Update `d_mu_eff[j] = d_mu[j] + sqrt(d_D[j]) * ot_wshift[j]` for exact PS-Clip gauge lock.
template <typename T>
__global__ void ps_clip_update_mu_gauge_kernel(const T* d_mu,
                                               const T* d_D,
                                               const T* ot_wshift,
                                               std::size_t P,
                                               T* d_mu_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    const double d_sqrt = sqrt(fmax(static_cast<double>(d_D[j]), 0.0));
    d_mu_out[j] = static_cast<T>(static_cast<double>(d_mu[j]) +
                                 d_sqrt * static_cast<double>(ot_wshift[j]));
  }
}

/// Add `G_c * w_shift` to `h_re` before `(I - u u^T) Q` projection.
template <typename T>
__global__ void add_f64_to_t_vec_kernel(const T* a, const double* b_f64, std::size_t n, T* out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = static_cast<T>(static_cast<double>(a[i]) + b_f64[i]);
  }
}

/// Block-diagonal scaling `G_c <- diag(Q, Q) * G_c * diag(Q, Q)` for complex SPRING (`M = 2*B`).
void launch_ps_clip_scale_gram_complex_f64(CudaContext& ctx,
                                           double* G_f64,
                                           const double* q,
                                           std::size_t B);

/// Build row-major `[2*B, 2]` orthonormal block projector `U = [[u, 0], [0, u]]`.
void launch_ps_clip_build_u_complex_f64(CudaContext& ctx,
                                        const double* u,
                                        std::size_t B,
                                        double* U_m2);

/// Exact complex Gram re-centering `G <- (I - U U^T) G (I - U U^T)` for `U = [[u, 0], [0, u]]` (`M = 2*B`).
void launch_ps_clip_recenter_gram_complex_f64(CudaContext& ctx,
                                              double* G_f64,
                                              double* G_chol_f64,
                                              const double* u,
                                              const double* GU_m2,
                                              const double* UtGU_22,
                                              std::size_t B,
                                              double lambda_diag);

/// Recompute clean Huber-IRLS diagonal Fisher EMA in complex SPRING (`O_tilde_mp = [O_re; O_im]`).
template <typename T>
__global__ void ps_clip_recompute_spring_complex_ema_kernel(ConstDeviceMatrixView<T> O_tilde_mp,
                                                            std::size_t B,
                                                            const T* d_D,
                                                            const double* q,
                                                            const double* w_shift,
                                                            double gamma_f,
                                                            const double* ema_backup,
                                                            double* ema_inout) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t P = O_tilde_mp.cols();
  const std::size_t ld = O_tilde_mp.ld();
  if (j >= P) return;

  const T* col_re = O_tilde_mp.data() + j;
  const T* col_im = O_tilde_mp.data() + B * ld + j;
  double s_sq_re = 0.0, s_mean_re = 0.0;
  double s_sq_im = 0.0, s_mean_im = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    const double qi = q[i];
    const double wi = w_shift[i];
    const double vr = static_cast<double>(col_re[i * ld]);
    const double vi = static_cast<double>(col_im[i * ld]);
    const double qvr = qi * vr;
    const double qvi = qi * vi;
    s_sq_re = fma(qvr, qvr, s_sq_re);
    s_mean_re = fma(wi, vr, s_mean_re);
    s_sq_im = fma(qvi, qvi, s_sq_im);
    s_mean_im = fma(wi, vi, s_mean_im);
  }
  const double dj = static_cast<double>(d_D[j]);
  const double m2_new = fmax(dj * (s_sq_re - s_mean_re * s_mean_re), 0.0) +
                        fmax(dj * (s_sq_im - s_mean_im * s_mean_im), 0.0);
  ema_inout[j] = gamma_f * ema_backup[j] + (1.0 - gamma_f) * m2_new;
}

/// Pack `[w_shift; 0]` and `[0; w_shift]` for complex PS-Clip gauge shift (`M = 2*B`).
void launch_ps_clip_pack_wshift_complex_f64(CudaContext& ctx,
                                            const double* w_shift,
                                            std::size_t B,
                                            double* w_re_2b,
                                            double* w_im_2b);

// -----------------------------------------------------------------------------
// CUDA Kernels: MS-SR Multi-Shift LOO / GCV Spectral Filtering
// -----------------------------------------------------------------------------

struct MsSrSolveResult {
  double lambda_bar = 0.0;
  std::vector<double> shifts;
  std::vector<double> weights;
};

/// Execute FP64 Multi-Shift LOO/GCV spectral filtering in eigenspace `G = V diag(sigma) V^T`.
/// Writes `c_star` into `d_c_star_out[b * out_stride]` (`out_stride = 1` or `2`).
MsSrSolveResult run_ms_sr_eigenspace_f64(CudaContext& ctx,
                                         const double* d_V_f64,
                                         const double* d_sigma_f64,
                                         const std::vector<double>& h_sigma_clamped,
                                         const double* d_rhs_f64,
                                         std::size_t M,
                                         double lambda_fallback,
                                         const ferminet::opt::RobustOptConfig& rcfg,
                                         double* d_c_star_out,
                                         std::size_t out_stride);

void launch_copy_add_diag_f64(CudaContext& ctx,
                              const double* G_f64,
                              double* G_chol_f64,
                              std::size_t M,
                              double lambda_diag);

void launch_extract_strided_f64(CudaContext& ctx,
                                const double* src,
                                std::size_t M,
                                std::size_t stride,
                                std::size_t col,
                                double* dst);

void launch_scatter_strided_f64(CudaContext& ctx,
                                const double* src,
                                std::size_t M,
                                std::size_t stride,
                                std::size_t col,
                                double* dst);

void launch_sub_vec_f64(CudaContext& ctx,
                        const double* a,
                        const double* b,
                        std::size_t n,
                        double* out);

#ifdef FERMINET_OPT_DEFINE_ROBUST_KERNELS

__global__ void ms_sr_build_scaled_vtr_and_filt_kernel(const double* sigma,
                                                       const double* vt_r,
                                                       const double* shifts,
                                                       std::size_t M,
                                                       int K,
                                                       double* scaled_vtr_mk,
                                                       double* filt_mk) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = M * static_cast<std::size_t>(K);
  if (idx >= total) return;
  const std::size_t i = idx / static_cast<std::size_t>(K);
  const std::size_t m = idx % static_cast<std::size_t>(K);
  const double s = fmax(sigma[i], 0.0);
  const double lam = fmax(shifts[m], 1.0e-30);
  const double inv_d = 1.0 / fmax(s + lam, 1.0e-30);
  scaled_vtr_mk[idx] = vt_r[i] * inv_d;
  if (filt_mk != nullptr) {
    filt_mk[idx] = s * inv_d;
  }
}

__global__ void square_matrix_f64_kernel(const double* V, double* V_sq, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const double v = V[idx];
    V_sq[idx] = v * v;
  }
}

__global__ void ms_sr_build_loo_residuals_kernel(const double* C_mk,
                                                 const double* H_mk,
                                                 const double* shifts,
                                                 std::size_t M,
                                                 int K,
                                                 double* E_loo_mk) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = M * static_cast<std::size_t>(K);
  if (idx >= total) return;
  const std::size_t m = idx % static_cast<std::size_t>(K);
  const double lam = shifts[m];
  const double denom = fmax(1.0 - H_mk[idx], 1.0e-6);
  E_loo_mk[idx] = (lam * C_mk[idx]) / denom;
}

__global__ void ms_sr_combine_c_kernel(const double* C_mk,
                                       const double* w_k,
                                       std::size_t M,
                                       int K,
                                       double* c_star_out,
                                       std::size_t out_stride) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= M) return;
  double acc = 0.0;
  const std::size_t base = b * static_cast<std::size_t>(K);
  for (int m = 0; m < K; ++m) {
    acc = fma(w_k[m], C_mk[base + static_cast<std::size_t>(m)], acc);
  }
  c_star_out[b * out_stride] = acc;
}

__global__ void ms_sr_gcv_col_norms_kernel(const double* C_mk,
                                           const double* shifts,
                                           std::size_t M,
                                           int K,
                                           double* resid_sq_k_out) {
  __shared__ double smem[8];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= K) return;
  const double lam = shifts[m];
  double loc = 0.0;
  for (std::size_t b = threadIdx.x; b < M; b += blockDim.x) {
    const double r_bm = lam * C_mk[b * static_cast<std::size_t>(K) + static_cast<std::size_t>(m)];
    loc = fma(r_bm, r_bm, loc);
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) resid_sq_k_out[m] = tot;
}

inline MsSrSolveResult run_ms_sr_eigenspace_f64_impl(CudaContext& ctx,
                                                const double* d_V_f64,
                                                const double* d_sigma_f64,
                                                const std::vector<double>& h_sigma_clamped,
                                                const double* d_rhs_f64,
                                                std::size_t M,
                                                double lambda_fallback,
                                                const ferminet::opt::RobustOptConfig& rcfg,
                                                double* d_c_star_out,
                                                std::size_t out_stride) {
  MsSrSolveResult res{};
  const int K = std::clamp(rcfg.ms_sr_k, 1, 16);
  res.shifts = build_ms_sr_shifts_host(h_sigma_clamped, K, rcfg.ms_sr_lambda_min, lambda_fallback);

  DeviceArenaScope scope(ctx.arena());
  double* d_shifts = ctx.arena().alloc<double>(static_cast<std::size_t>(K));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_shifts, res.shifts.data(),
                                      static_cast<std::size_t>(K) * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();

  // 1. `vt_r = V^T * rhs`:
  double* d_vt_r = ctx.arena().alloc<double>(M);
  blas::gemv<double>(ctx, blas::Transpose::kTrans, M, M, 1.0, d_V_f64, M, d_rhs_f64, 0.0, d_vt_r);

  // 2. Build `scaled_vtr[i, m] = (V^T r)_i / (sigma_i + lam_m)` & `filt[i, m] = sigma_i / (sigma_i + lam_m)`:
  const std::size_t mk = M * static_cast<std::size_t>(K);
  const unsigned int mk_blk = static_cast<unsigned int>((mk + kBlockThreads - 1) / kBlockThreads);
  double* d_scaled_vtr = ctx.arena().alloc<double>(mk);
  double* d_filt = rcfg.ms_sr_use_gcv ? nullptr : ctx.arena().alloc<double>(mk);
  ms_sr_build_scaled_vtr_and_filt_kernel<<<mk_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_sigma_f64, d_vt_r, d_shifts, M, K, d_scaled_vtr, d_filt);
  FERMINET_CUDA_LAUNCH_CHECK();

  // 3. `C_mk = V * scaled_vtr` (`[M, K]`, all K shifts in ONE GEMM):
  double* d_C_mk = ctx.arena().alloc<double>(mk);
  blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M,
                     static_cast<std::size_t>(K), M, 1.0, d_V_f64, M, d_scaled_vtr,
                     static_cast<std::size_t>(K), 0.0, d_C_mk, static_cast<std::size_t>(K));

  if (!rcfg.ms_sr_use_gcv) {
    // 4a. Exact hat-matrix LOO residuals: `H_mk = (V .* V) * filt`, `E_loo = lam * C / (1 - H)`:
    double* d_V_sq = ctx.arena().alloc<double>(M * M);
    const unsigned int mm_blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
    square_matrix_f64_kernel<<<mm_blk, kBlockThreads, 0, ctx.stream()>>>(d_V_f64, d_V_sq, M * M);
    FERMINET_CUDA_LAUNCH_CHECK();

    double* d_H_mk = ctx.arena().alloc<double>(mk);
    blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, M,
                       static_cast<std::size_t>(K), M, 1.0, d_V_sq, M, d_filt,
                       static_cast<std::size_t>(K), 0.0, d_H_mk, static_cast<std::size_t>(K));

    double* d_E_loo = ctx.arena().alloc<double>(mk);
    ms_sr_build_loo_residuals_kernel<<<mk_blk, kBlockThreads, 0, ctx.stream()>>>(
        d_C_mk, d_H_mk, d_shifts, M, K, d_E_loo);
    FERMINET_CUDA_LAUNCH_CHECK();

    // `Q_kk = E_loo^T * E_loo` (`[K, K]`):
    double* d_Q_kk = ctx.arena().alloc<double>(static_cast<std::size_t>(K * K));
    blas::gemm<double>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans,
                       static_cast<std::size_t>(K), static_cast<std::size_t>(K), M, 1.0, d_E_loo,
                       static_cast<std::size_t>(K), d_E_loo, static_cast<std::size_t>(K), 0.0,
                       d_Q_kk, static_cast<std::size_t>(K));

    std::vector<double> h_Q(static_cast<std::size_t>(K * K), 0.0);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_Q.data(), d_Q_kk,
                                        static_cast<std::size_t>(K * K) * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    res.weights = solve_simplex_qp_host(h_Q, K);
  } else {
    // 4b. GCV fallback: `GCV_m = ||lam_m c^(m)||_2^2 / (1 - (1/M) sum_i sigma_i/(sigma_i+lam_m))^2`:
    double* d_res_sq = ctx.arena().alloc<double>(static_cast<std::size_t>(K));
    ms_sr_gcv_col_norms_kernel<<<static_cast<unsigned int>(K), kBlockThreads, 0, ctx.stream()>>>(
        d_C_mk, d_shifts, M, K, d_res_sq);
    FERMINET_CUDA_LAUNCH_CHECK();
    std::vector<double> h_res_sq(static_cast<std::size_t>(K), 0.0);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_res_sq.data(), d_res_sq,
                                        static_cast<std::size_t>(K) * sizeof(double),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();

    std::vector<double> gcv(static_cast<std::size_t>(K), 0.0);
    for (int m = 0; m < K; ++m) {
      const double lam = res.shifts[static_cast<std::size_t>(m)];
      double tr_h = 0.0;
      for (double s : h_sigma_clamped) tr_h += s / std::max(s + lam, 1.0e-30);
      const double denom = std::max(1.0 - tr_h / static_cast<double>(std::max<std::size_t>(M, 1)), 1.0e-6);
      gcv[static_cast<std::size_t>(m)] = h_res_sq[static_cast<std::size_t>(m)] / (denom * denom);
    }
    res.weights = solve_gcv_weights_host(gcv);
  }

  double lam_bar = 0.0;
  for (int m = 0; m < K; ++m) {
    lam_bar += res.weights[static_cast<std::size_t>(m)] * res.shifts[static_cast<std::size_t>(m)];
  }
  res.lambda_bar = std::max(lam_bar, std::max(rcfg.ms_sr_lambda_min, 1.0e-30));

  double* d_w = ctx.arena().alloc<double>(static_cast<std::size_t>(K));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_w, res.weights.data(),
                                      static_cast<std::size_t>(K) * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();
  const unsigned int m_blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
  ms_sr_combine_c_kernel<<<m_blk, kBlockThreads, 0, ctx.stream()>>>(
      d_C_mk, d_w, M, K, d_c_star_out, out_stride);
  FERMINET_CUDA_LAUNCH_CHECK();
  return res;
}

MsSrSolveResult run_ms_sr_eigenspace_f64(CudaContext& ctx,
                                         const double* d_V_f64,
                                         const double* d_sigma_f64,
                                         const std::vector<double>& h_sigma_clamped,
                                         const double* d_rhs_f64,
                                         std::size_t M,
                                         double lambda_fallback,
                                         const ferminet::opt::RobustOptConfig& rcfg,
                                         double* d_c_star_out,
                                         std::size_t out_stride) {
  return run_ms_sr_eigenspace_f64_impl(ctx, d_V_f64, d_sigma_f64, h_sigma_clamped, d_rhs_f64, M,
                                       lambda_fallback, rcfg, d_c_star_out, out_stride);
}

#endif  // FERMINET_OPT_DEFINE_ROBUST_KERNELS

// -----------------------------------------------------------------------------
// CUDA Kernels: FS-SGLD Merged Lift & Noise Injection (Zero Momentum Leakage)
// -----------------------------------------------------------------------------

/// Single-pass coalesced transpose back-projection for 1, 2, or 3 vectors simultaneously!
/// Reads `[B, P]` `O_tilde` ONCE even when lifting `[dual_c, u_re, c_noise]`.
template <typename T>
__global__ void col_dots_1to3_kernel(ConstDeviceMatrixView<T> A,
                                     const T* c0_b,
                                     const T* c1_b,
                                     const T* c2_b,
                                     T* out0_p,
                                     T* out1_p,
                                     T* out2_p) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t B = A.rows();
  const std::size_t nc = A.cols();
  const std::size_t ld = A.ld();
  if (j >= nc) return;

  const T* col_ptr = A.data() + j;
  const bool has1 = (c1_b != nullptr && out1_p != nullptr);
  const bool has2 = (c2_b != nullptr && out2_p != nullptr);

  if constexpr (std::is_same_v<T, float>) {
    constexpr std::size_t kChunk = 64;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    for (std::size_t i0 = 0; i0 < B; i0 += kChunk) {
      const std::size_t i_end = (i0 + kChunk < B) ? (i0 + kChunk) : B;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
      for (std::size_t i = i0; i < i_end; ++i) {
        const float a = col_ptr[i * ld];
        s0 = fmaf(c0_b[i], a, s0);
        if (has1) s1 = fmaf(c1_b[i], a, s1);
        if (has2) s2 = fmaf(c2_b[i], a, s2);
      }
      acc0 += static_cast<double>(s0);
      if (has1) acc1 += static_cast<double>(s1);
      if (has2) acc2 += static_cast<double>(s2);
    }
    out0_p[j] = static_cast<float>(acc0);
    if (has1) out1_p[j] = static_cast<float>(acc1);
    if (has2) out2_p[j] = static_cast<float>(acc2);
  } else {
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      const double a = col_ptr[i * ld];
      acc0 = fma(c0_b[i], a, acc0);
      if (has1) acc1 = fma(c1_b[i], a, acc1);
      if (has2) acc2 = fma(c2_b[i], a, acc2);
    }
    out0_p[j] = acc0;
    if (has1) out1_p[j] = acc1;
    if (has2) out2_p[j] = acc2;
  }
}

/// Exact `O(B)` Fubini-Study squared norm of SPRING Langevin noise:
/// `||O_bar * xi_t||_2^2 = ||(z - lambda * c_noise) - lambda * alpha_noise * u_re||_2^2`.
void launch_spring_noise_obar_norm_f64(CudaContext& ctx,
                                       const double* z_f64,
                                       const double* c_noise_f64,
                                       const double* sol_gauge_2col,
                                       std::size_t B,
                                       double lambda_eff,
                                       bool use_gauge,
                                       double neg_lam_alpha_noise,
                                       double* norm_sq_out);

/// Assemble `xi_t = D^{-1/2} * ot_noise` in SPRING.
template <typename T>
__global__ void spring_scale_noise_xi_kernel(const T* d_inv_sqrt,
                                             const T* ot_noise,
                                             std::size_t P,
                                             T* xi_out) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j < P) {
    xi_out[j] = static_cast<T>(static_cast<double>(d_inv_sqrt[j]) * static_cast<double>(ot_noise[j]));
  }
}

/// Apply SPRING parameter update WITH optional FS-SGLD noise `noise_scale * xi_noise`,
/// while strictly keeping `phi_state_out = mom_scale * phi_new` (ZERO noise leakage into momentum!).
template <typename T>
__global__ void spring_apply_step_with_noise_kernel(T* params_inout,
                                                    T* phi_state_out,
                                                    const T* phi_new,
                                                    const T* v_wd,
                                                    const T* xi_noise,
                                                    std::size_t P,
                                                    double scale_1,
                                                    double wd_coeff,
                                                    double noise_scale,
                                                    double mom_scale) {
  const std::size_t j = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= P) return;
  const double ph = static_cast<double>(phi_new[j]);
  double delta = scale_1 * ph;
  if (v_wd != nullptr && wd_coeff != 0.0) {
    delta -= wd_coeff * static_cast<double>(v_wd[j]);
  }
  if (xi_noise != nullptr && noise_scale != 0.0) {
    delta += noise_scale * static_cast<double>(xi_noise[j]);
  }
  params_inout[j] = static_cast<T>(static_cast<double>(params_inout[j]) + delta);
  phi_state_out[j] = static_cast<T>(mom_scale * ph);
}

/// Stateless deterministic SplitMix64 hash on device for reproducible Box-Muller Gaussian draws.
__device__ __forceinline__ std::uint64_t splitmix64_dev(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

/// Draw `z ~ N(0, I_P)` on GPU, scale `u_unw[j] = m_inv_sqrt[j] * z[j]`, and reduce `||z||_2^2`.
template <typename T>
__global__ void ekspring_draw_eigenbasis_noise_kernel(std::size_t P,
                                                      std::uint64_t seed,
                                                      std::uint64_t step_u64,
                                                      const T* m_inv_sqrt,
                                                      T* z_out,
                                                      T* u_unw_out,
                                                      double* z_sq_partials) {
  __shared__ double smem[8];
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t n_pairs = (P + 1) / 2;
  const std::uint64_t base_key = splitmix64_dev(seed ^ (step_u64 * 0xD6E8FEB86659FD93ULL));
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  constexpr double kInv2p53 = 1.0 / 9007199254740992.0;

  double loc_sq = 0.0;
  for (std::size_t pair_idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       pair_idx < n_pairs;
       pair_idx += stride) {
    const std::uint64_t h0 = splitmix64_dev(base_key ^ (pair_idx * 0x9E3779B97F4A7C15ULL + 1ULL));
    const std::uint64_t h1 = splitmix64_dev(base_key ^ (pair_idx * 0xBF58476D1CE4E5B9ULL + 2ULL));
    // Map to `(0, 1]` safely avoiding `log(0)`:
    const double u1 = (static_cast<double>(h0 >> 11) + 0.5) * kInv2p53;
    const double u2 = (static_cast<double>(h1 >> 11) + 0.5) * kInv2p53;
    const double rad = sqrt(-2.0 * log(u1));
    const double ang = kTwoPi * u2;
    const double g0 = rad * cos(ang);
    const double g1 = rad * sin(ang);

    const std::size_t j0 = 2 * pair_idx;
    if (j0 < P) {
      z_out[j0] = static_cast<T>(g0);
      u_unw_out[j0] = static_cast<T>(static_cast<double>(m_inv_sqrt[j0]) * g0);
      loc_sq = fma(g0, g0, loc_sq);
    }
    const std::size_t j1 = j0 + 1;
    if (j1 < P) {
      z_out[j1] = static_cast<T>(g1);
      u_unw_out[j1] = static_cast<T>(static_cast<double>(m_inv_sqrt[j1]) * g1);
      loc_sq = fma(g1, g1, loc_sq);
    }
  }
  const double bsum = block_sum_f64(loc_sq, smem);
  if (threadIdx.x == 0) z_sq_partials[blockIdx.x] = bsum;
}

/// Compute `out_r[m] = dot(A_r[m, :], z_packed)` across Path 2A packed slabs for exact EK-SPRING
/// FS-SGLD hybrid-KL norm `(1 - alpha) ||z||^2 + alpha ||A_r z||^2`.
template <typename T, typename SlabDesc>
__global__ void ekspring_slabs_row_dot_1vec_kernel(const T* A_r_base,
                                                   std::size_t r,
                                                   const SlabDesc* slabs,
                                                   std::size_t num_slabs,
                                                   const T* z_packed,
                                                   double* out_r_f64) {
  __shared__ double smem[8];
  const std::size_t m = blockIdx.x;
  if (m >= r) return;
  double loc = 0.0;
  for (std::size_t s = 0; s < num_slabs; ++s) {
    const SlabDesc sb = slabs[s];
    const T* a_row = A_r_base + r * sb.col0 + m * sb.K;
    const T* z_sub = z_packed + sb.col0;
    for (std::size_t c = threadIdx.x; c < sb.K; c += blockDim.x) {
      loc = fma(static_cast<double>(a_row[c]), static_cast<double>(z_sub[c]), loc);
    }
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) out_r_f64[m] = tot;
}

/// Compute `out_r[m] = dot(A_r[m, :], z)` on contiguous `[r, P]` (Path 2B).
template <typename T>
__global__ void ekspring_mat_row_dot_1vec_kernel(ConstDeviceMatrixView<T> A_r,
                                                 const T* z,
                                                 double* out_r_f64) {
  __shared__ double smem[8];
  const std::size_t m = blockIdx.x;
  const std::size_t P = A_r.cols();
  if (m >= A_r.rows()) return;
  const T* a_row = A_r.row_ptr(m);
  double loc = 0.0;
  for (std::size_t j = threadIdx.x; j < P; j += blockDim.x) {
    loc = fma(static_cast<double>(a_row[j]), static_cast<double>(z[j]), loc);
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) out_r_f64[m] = tot;
}

#ifdef FERMINET_OPT_DEFINE_ROBUST_KERNELS

/// Helper copying `G_f64` to `G_chol_f64` while adding `lambda_diag` on the diagonal.
__global__ void copy_add_diag_f64_kernel(const double* G_f64,
                                         double* G_chol_f64,
                                         std::size_t M,
                                         double lambda_diag) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * M) return;
  const std::size_t r = idx / M;
  const std::size_t c = idx % M;
  G_chol_f64[idx] = (r == c) ? (G_f64[idx] + lambda_diag) : G_f64[idx];
}

/// Extract column 0 of `[M, 2]` interleaved FP64 matrix into contiguous `[M]`, or scatter
/// contiguous `[M]` into column `col` (`0` or `1`) of `[M, 2]`.
__global__ void extract_strided_f64_kernel(const double* src,
                                           std::size_t M,
                                           std::size_t stride,
                                           std::size_t col,
                                           double* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < M) dst[i] = src[i * stride + col];
}

__global__ void scatter_strided_f64_kernel(const double* src,
                                           std::size_t M,
                                           std::size_t stride,
                                           std::size_t col,
                                           double* dst) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < M) dst[i * stride + col] = src[i];
}

/// Helper computing `a - b` in FP64 (`r` elements) for exact `ar_uk = rhs1 - G_w * w1_star`.
__global__ void sub_vec_f64_kernel(const double* a, const double* b, std::size_t n, double* out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] - b[i];
}

void launch_copy_add_diag_f64(CudaContext& ctx,
                              const double* G_f64,
                              double* G_chol_f64,
                              std::size_t M,
                              double lambda_diag) {
  if (M == 0) return;
  const unsigned int blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
  copy_add_diag_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
      G_f64, G_chol_f64, M, lambda_diag);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_extract_strided_f64(CudaContext& ctx,
                                const double* src,
                                std::size_t M,
                                std::size_t stride,
                                std::size_t col,
                                double* dst) {
  if (M == 0) return;
  const unsigned int blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
  extract_strided_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(src, M, stride, col, dst);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_scatter_strided_f64(CudaContext& ctx,
                                const double* src,
                                std::size_t M,
                                std::size_t stride,
                                std::size_t col,
                                double* dst) {
  if (M == 0) return;
  const unsigned int blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
  scatter_strided_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(src, M, stride, col, dst);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_sub_vec_f64(CudaContext& ctx,
                        const double* a,
                        const double* b,
                        std::size_t n,
                        double* out) {
  if (n == 0) return;
  const unsigned int blk = static_cast<unsigned int>((n + kBlockThreads - 1) / kBlockThreads);
  sub_vec_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(a, b, n, out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

__global__ void ps_clip_scale_gram_f64_kernel(double* G_f64,
                                              const double* q,
                                              std::size_t M) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * M) return;
  const std::size_t r = idx / M;
  const std::size_t c = idx % M;
  G_f64[idx] *= q[r] * q[c];
}

__global__ void ps_clip_recenter_gram_f64_kernel(double* G_f64,
                                                 double* G_chol_f64,
                                                 const double* u,
                                                 const double* gqu,
                                                 const double* utgqu_ptr,
                                                 std::size_t M,
                                                 double lambda_diag) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * M) return;
  const std::size_t r = idx / M;
  const std::size_t c = idx % M;
  const double ur = u[r];
  const double uc = u[c];
  const double utgqu = *utgqu_ptr;
  const double val = G_f64[idx] - ur * gqu[c] - gqu[r] * uc + utgqu * ur * uc;
  G_f64[idx] = val;
  if (G_chol_f64 != nullptr) {
    G_chol_f64[idx] = (r == c) ? (val + lambda_diag) : val;
  }
}

__global__ void ps_clip_scale_gram_complex_f64_kernel(double* G_f64,
                                                      const double* q,
                                                      std::size_t B) {
  const std::size_t M = 2 * B;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * M) return;
  const std::size_t r = idx / M;
  const std::size_t c = idx % M;
  const std::size_t rb = (r < B) ? r : (r - B);
  const std::size_t cb = (c < B) ? c : (c - B);
  G_f64[idx] *= q[rb] * q[cb];
}

__global__ void ps_clip_build_u_complex_f64_kernel(const double* u,
                                                   std::size_t B,
                                                   double* U_m2) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t M = 2 * B;
  if (i >= M) return;
  if (i < B) {
    U_m2[2 * i + 0] = u[i];
    U_m2[2 * i + 1] = 0.0;
  } else {
    U_m2[2 * i + 0] = 0.0;
    U_m2[2 * i + 1] = u[i - B];
  }
}

__global__ void ps_clip_recenter_gram_complex_f64_kernel(double* G_f64,
                                                         double* G_chol_f64,
                                                         const double* u,
                                                         const double* GU_m2,
                                                         const double* UtGU_22,
                                                         std::size_t B,
                                                         double lambda_diag) {
  const std::size_t M = 2 * B;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * M) return;
  const std::size_t r = idx / M;
  const std::size_t c = idx % M;
  const std::size_t a = (r < B) ? 0 : 1;
  const std::size_t b = (c < B) ? 0 : 1;
  const double ur = u[r - a * B];
  const double uc = u[c - b * B];
  const double val = G_f64[idx] - ur * GU_m2[2 * c + a] - GU_m2[2 * r + b] * uc +
                     ur * uc * UtGU_22[2 * a + b];
  G_f64[idx] = val;
  if (G_chol_f64 != nullptr) {
    G_chol_f64[idx] = (r == c) ? (val + lambda_diag) : val;
  }
}

__global__ void ps_clip_pack_wshift_complex_f64_kernel(const double* w_shift,
                                                       std::size_t B,
                                                       double* w_re_2b,
                                                       double* w_im_2b) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t M = 2 * B;
  if (i >= M) return;
  if (i < B) {
    w_re_2b[i] = w_shift[i];
    w_im_2b[i] = 0.0;
  } else {
    w_re_2b[i] = 0.0;
    w_im_2b[i] = w_shift[i - B];
  }
}

__global__ void spring_noise_obar_norm_f64_kernel(const double* z_f64,
                                                  const double* c_noise_f64,
                                                  const double* sol_gauge_2col,
                                                  std::size_t B,
                                                  double lambda_eff,
                                                  bool use_gauge,
                                                  double neg_lam_alpha_noise,
                                                  double* norm_sq_out) {
  __shared__ double smem[8];
  double loc = 0.0;
  for (std::size_t i = threadIdx.x; i < B; i += blockDim.x) {
    double v = z_f64[i] - lambda_eff * c_noise_f64[i];
    if (use_gauge && sol_gauge_2col != nullptr) {
      v = fma(neg_lam_alpha_noise, sol_gauge_2col[2 * i + 1], v);
    }
    loc = fma(v, v, loc);
  }
  const double tot = block_sum_f64(loc, smem);
  if (threadIdx.x == 0) *norm_sq_out = tot;
}

void launch_ps_clip_scale_gram_f64(CudaContext& ctx,
                                   double* G_f64,
                                   const double* q,
                                   std::size_t M) {
  if (M == 0) return;
  const unsigned int blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
  ps_clip_scale_gram_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(G_f64, q, M);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_ps_clip_recenter_gram_f64(CudaContext& ctx,
                                      double* G_f64,
                                      double* G_chol_f64,
                                      const double* u,
                                      const double* gqu,
                                      const double* utgqu_ptr,
                                      std::size_t M,
                                      double lambda_diag) {
  if (M == 0) return;
  const unsigned int blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
  ps_clip_recenter_gram_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
      G_f64, G_chol_f64, u, gqu, utgqu_ptr, M, lambda_diag);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_ps_clip_scale_gram_complex_f64(CudaContext& ctx,
                                           double* G_f64,
                                           const double* q,
                                           std::size_t B) {
  if (B == 0) return;
  const std::size_t M = 2 * B;
  const unsigned int blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
  ps_clip_scale_gram_complex_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(G_f64, q, B);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_ps_clip_build_u_complex_f64(CudaContext& ctx,
                                        const double* u,
                                        std::size_t B,
                                        double* U_m2) {
  if (B == 0) return;
  const std::size_t M = 2 * B;
  const unsigned int blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
  ps_clip_build_u_complex_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(u, B, U_m2);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_ps_clip_recenter_gram_complex_f64(CudaContext& ctx,
                                              double* G_f64,
                                              double* G_chol_f64,
                                              const double* u,
                                              const double* GU_m2,
                                              const double* UtGU_22,
                                              std::size_t B,
                                              double lambda_diag) {
  if (B == 0) return;
  const std::size_t M = 2 * B;
  const unsigned int blk = static_cast<unsigned int>((M * M + kBlockThreads - 1) / kBlockThreads);
  ps_clip_recenter_gram_complex_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
      G_f64, G_chol_f64, u, GU_m2, UtGU_22, B, lambda_diag);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_ps_clip_pack_wshift_complex_f64(CudaContext& ctx,
                                            const double* w_shift,
                                            std::size_t B,
                                            double* w_re_2b,
                                            double* w_im_2b) {
  if (B == 0) return;
  const std::size_t M = 2 * B;
  const unsigned int blk = static_cast<unsigned int>((M + kBlockThreads - 1) / kBlockThreads);
  ps_clip_pack_wshift_complex_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(
      w_shift, B, w_re_2b, w_im_2b);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_spring_noise_obar_norm_f64(CudaContext& ctx,
                                       const double* z_f64,
                                       const double* c_noise_f64,
                                       const double* sol_gauge_2col,
                                       std::size_t B,
                                       double lambda_eff,
                                       bool use_gauge,
                                       double neg_lam_alpha_noise,
                                       double* norm_sq_out) {
  spring_noise_obar_norm_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(
      z_f64, c_noise_f64, sol_gauge_2col, B, lambda_eff, use_gauge, neg_lam_alpha_noise,
      norm_sq_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

#endif  // FERMINET_OPT_DEFINE_ROBUST_KERNELS

/// Compute 3 FP64 dot products on length-`n` vectors (`<a, b>`, `||a||^2`, `||b||^2`) in 1 block!
template <typename TA, typename TB>
__global__ void vec_pair_dots_f64_kernel(const TA* a, const TB* b, std::size_t n, double* out_3) {
  __shared__ double smem[8];
  double dab = 0.0, daa = 0.0, dbb = 0.0;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
    const double av = static_cast<double>(a[i]);
    const double bv = static_cast<double>(b[i]);
    dab = fma(av, bv, dab);
    daa = fma(av, av, daa);
    dbb = fma(bv, bv, dbb);
  }
  const double sab = block_sum_f64(dab, smem);
  __syncthreads();
  const double saa = block_sum_f64(daa, smem);
  __syncthreads();
  const double sbb = block_sum_f64(dbb, smem);
  if (threadIdx.x == 0) {
    out_3[0] = sab;
    out_3[1] = saa;
    out_3[2] = sbb;
  }
}

}  // namespace robust_detail
