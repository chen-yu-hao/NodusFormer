#include "ferminet/vmc/loss.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "ferminet/core/linalg.hpp"
#include "ferminet/vmc/samplers.hpp"

namespace ferminet::vmc {

namespace {

std::vector<double> normalize_walker_weights(const double* smc_weights, std::size_t B) {
  std::vector<double> p(B, 1.0 / static_cast<double>(std::max<std::size_t>(B, 1)));
  if (smc_weights == nullptr || B == 0)
    return p;

  double sum = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double w = smc_weights[b];
    if (std::isfinite(w) && w > 0.0) {
      p[b] = w;
      sum += w;
    } else {
      p[b] = 0.0;
    }
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    std::fill(p.begin(), p.end(), 1.0 / static_cast<double>(B));
    return p;
  }
  const double inv = 1.0 / sum;
  for (std::size_t b = 0; b < B; ++b)
    p[b] *= inv;
  return p;
}

double weighted_median(const double* vals, const double* norm_weights, std::size_t n) {
  if (n == 0)
    return 0.0;
  std::vector<std::size_t> order;
  order.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(vals[i]) && std::isfinite(norm_weights[i]) && norm_weights[i] >= 0.0) {
      order.push_back(i);
    }
  }
  if (order.empty())
    return 0.0;
  if (order.size() == 1)
    return vals[order[0]];
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return vals[a] < vals[b]; });
  double total_w = 0.0;
  for (std::size_t idx : order)
    total_w += norm_weights[idx];
  const double half = 0.5 * total_w;
  double cdf = 0.0;
  for (std::size_t idx : order) {
    cdf += norm_weights[idx];
    if (cdf >= half)
      return vals[idx];
  }
  return vals[order.back()];
}

}  // namespace

// =============================================================================
// 1. Quantiles & Total-Variation Clipping
// =============================================================================

double exact_quantile(std::vector<double> vals, double q) {
  vals.erase(std::remove_if(vals.begin(), vals.end(), [](double v) { return !std::isfinite(v); }), vals.end());
  if (vals.empty())
    return 0.0;
  if (vals.size() == 1)
    return vals[0];
  q = std::clamp(q, 0.0, 1.0);
  const double pos = q * static_cast<double>(vals.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(lo), vals.end());
  const double v_lo = vals[lo];
  if (hi == lo)
    return v_lo;
  const double v_hi = *std::min_element(vals.begin() + static_cast<std::ptrdiff_t>(lo + 1), vals.end());
  const double frac = pos - static_cast<double>(lo);
  return (1.0 - frac) * v_lo + frac * v_hi;
}

double clip_local_values(const double* local_values,
                         std::size_t n,
                         double mean_local_value,
                         double clip_scale,
                         bool clip_from_median,
                         bool center_at_clipped_value,
                         double* diff_out,
                         const double* normalized_weights,
                         bool use_p95_cap,
                         double* clipped_out) {
  if (n == 0)
    return 0.0;

  if (clip_scale <= 0.0) {
    for (std::size_t i = 0; i < n; ++i) {
      if (clipped_out != nullptr)
        clipped_out[i] = local_values[i];
      if (diff_out != nullptr)
        diff_out[i] = local_values[i] - mean_local_value;
    }
    return mean_local_value;
  }

  double clip_center = mean_local_value;
  if (clip_from_median) {
    if (normalized_weights != nullptr) {
      clip_center = weighted_median(local_values, normalized_weights, n);
    } else {
      std::vector<double> tmp(local_values, local_values + n);
      clip_center = exact_quantile(std::move(tmp), 0.5);
    }
  }

  if (!std::isfinite(clip_center))
    clip_center = 0.0;

  double tv = 0.0;
  std::vector<double> abs_dev;
  if (use_p95_cap)
    abs_dev.reserve(n);

  if (normalized_weights != nullptr) {
    double w_fin = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isfinite(local_values[i])) {
        const double d = std::abs(local_values[i] - clip_center);
        const double w = std::isfinite(normalized_weights[i]) ? std::max(normalized_weights[i], 0.0) : 0.0;
        tv += w * d;
        w_fin += w;
        if (use_p95_cap)
          abs_dev.push_back(d);
      }
    }
    if (w_fin > 0.0)
      tv /= w_fin;
  } else {
    std::size_t n_fin = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isfinite(local_values[i])) {
        const double d = std::abs(local_values[i] - clip_center);
        tv += d;
        ++n_fin;
        if (use_p95_cap)
          abs_dev.push_back(d);
      }
    }
    if (n_fin > 0)
      tv /= static_cast<double>(n_fin);
  }

  double width = tv;
  if (use_p95_cap) {
    const double p95 = exact_quantile(std::move(abs_dev), 0.95);
    if (p95 > 0.0)
      width = std::min(tv, 2.0 * p95);
  }

  const double lo = clip_center - clip_scale * width;
  const double hi = clip_center + clip_scale * width;

  std::vector<double> local_clipped;
  double* c_buf = clipped_out;
  if (c_buf == nullptr) {
    local_clipped.resize(n);
    c_buf = local_clipped.data();
  }

  auto clamp_safe = [&](double v) { return std::isnan(v) ? clip_center : std::clamp(v, lo, hi); };

  double clipped_mean = 0.0;
  if (normalized_weights != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      c_buf[i] = clamp_safe(local_values[i]);
      const double w = std::isfinite(normalized_weights[i]) ? std::max(normalized_weights[i], 0.0) : 0.0;
      clipped_mean += w * c_buf[i];
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      c_buf[i] = clamp_safe(local_values[i]);
      clipped_mean += c_buf[i];
    }
    clipped_mean /= static_cast<double>(n);
  }

  const double diff_center =
      (center_at_clipped_value || !std::isfinite(mean_local_value)) ? clipped_mean : mean_local_value;
  if (diff_out != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      diff_out[i] = c_buf[i] - diff_center;
    }
  }
  return diff_center;
}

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
                               const double* normalized_weights) {
  if (n == 0) {
    diff_center_re_out = diff_center_im_out = 0.0;
    return;
  }
  diff_center_re_out = clip_local_values(local_re, n, mean_re, clip_scale, clip_from_median, center_at_clipped_value,
                                         diff_re_out, normalized_weights, false, nullptr);

  if (!clip_from_median || separate_imag_median) {
    diff_center_im_out = clip_local_values(local_im, n, mean_im, clip_scale, clip_from_median, center_at_clipped_value,
                                           diff_im_out, normalized_weights, false, nullptr);
    return;
  }

  // Exact `loss.py` behavior when `clip_from_median == true` (`clip_center = median(v.real)` has
  // `clip_center.imag == 0.0`, while `diff_center` uses `mean(clipped_im)` or `mean_im`!).
  if (clip_scale <= 0.0) {
    diff_center_im_out = mean_im;
    if (diff_im_out != nullptr) {
      for (std::size_t i = 0; i < n; ++i)
        diff_im_out[i] = local_im[i] - mean_im;
    }
    return;
  }

  double tv_im = 0.0;
  if (normalized_weights != nullptr) {
    double w_fin = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isfinite(local_im[i])) {
        const double w = std::isfinite(normalized_weights[i]) ? std::max(normalized_weights[i], 0.0) : 0.0;
        tv_im += w * std::abs(local_im[i]);
        w_fin += w;
      }
    }
    if (w_fin > 0.0)
      tv_im /= w_fin;
  } else {
    std::size_t n_fin = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (std::isfinite(local_im[i])) {
        tv_im += std::abs(local_im[i]);
        ++n_fin;
      }
    }
    if (n_fin > 0)
      tv_im /= static_cast<double>(n_fin);
  }
  const double bound = clip_scale * tv_im;
  auto clamp_im_safe = [&](double v) { return std::isnan(v) ? 0.0 : std::clamp(v, -bound, bound); };
  std::vector<double> c_im(n);
  double mean_c_im = 0.0;
  if (normalized_weights != nullptr) {
    for (std::size_t i = 0; i < n; ++i) {
      c_im[i] = clamp_im_safe(local_im[i]);
      const double w = std::isfinite(normalized_weights[i]) ? std::max(normalized_weights[i], 0.0) : 0.0;
      mean_c_im += w * c_im[i];
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      c_im[i] = clamp_im_safe(local_im[i]);
      mean_c_im += c_im[i];
    }
    mean_c_im /= static_cast<double>(n);
  }
  diff_center_im_out = (center_at_clipped_value || !std::isfinite(mean_im)) ? mean_c_im : mean_im;
  if (diff_im_out != nullptr) {
    for (std::size_t i = 0; i < n; ++i)
      diff_im_out[i] = c_im[i] - diff_center_im_out;
  }
}

// =============================================================================
// 3. `VmcLossEvaluator`
// =============================================================================

VmcLossEvaluator::VmcLossEvaluator(FullLocalEnergyFn local_energy_fn, VmcLossConfig cfg)
    : local_energy_fn_(std::move(local_energy_fn)), cfg_(cfg) {}

VmcLossEvaluator::VmcLossEvaluator(RealLocalEnergyFn real_local_energy_fn, VmcLossConfig cfg) : cfg_(cfg) {
  local_energy_fn_ = [fn = std::move(real_local_energy_fn)](core::ConstMatrixView R, core::PCG64& rng,
                                                            core::Arena& arena, double& e_re_out, double& e_im_out,
                                                            core::MatrixView<double>, core::MatrixView<double>) {
    e_re_out = fn(R, rng, arena);
    e_im_out = 0.0;
  };
}

VmcLossAuxData VmcLossEvaluator::evaluate(const Wavefunction& wf,
                                          core::ConstMatrixView walkers_b_x_d,
                                          std::uint64_t base_seed,
                                          std::uint64_t step_idx,
                                          double* grad_params_out,
                                          KfacBlockAccumulator* kfac_acc,
                                          core::MatrixView<double> O_bar_out,
                                          double* eps_bar_out,
                                          double* mu_O_out,
                                          const double* smc_weights,
                                          core::ThreadArenaPool& pool) const {
  const std::size_t B = walkers_b_x_d.rows();
  const std::size_t S = wf.num_states();
  std::unique_ptr<EnsembleWavefunction> ens_holder;
  const Wavefunction* eval_wf = &wf;
  if (S > 1) {
    ens_holder = std::make_unique<EnsembleWavefunction>(wf);
    eval_wf = ens_holder.get();
  }

  const SystemSpec& sys = eval_wf->system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t D = sys.coord_dim();
  const std::size_t P = eval_wf->num_params();
  const bool is_complex = eval_wf->is_complex();
  if (walkers_b_x_d.cols() != D) {
    throw std::invalid_argument("VmcLossEvaluator::evaluate: walker column count != coord_dim");
  }

  VmcLossAuxData aux{};
  if (B == 0)
    return aux;

  aux.local_energy_real.resize({B}, true);
  if (is_complex)
    aux.local_energy_imag.resize({B}, true);
  if (S > 1) {
    aux.local_energy_mat_real.resize({B, S, S}, true);
    if (is_complex)
      aux.local_energy_mat_imag.resize({B, S, S}, true);
  }

  const std::vector<double> p_w = normalize_walker_weights(smc_weights, B);
  const double* w_ptr = (smc_weights != nullptr) ? p_w.data() : nullptr;

  // 1. Evaluate local energies across walkers in parallel.
  core::parallel_for_walkers(
      B, base_seed, step_idx * 2ULL + 0ULL,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView rb(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
        core::MatrixView<double> mat_re{};
        core::MatrixView<double> mat_im{};
        if (S > 1) {
          mat_re = core::MatrixView<double>(aux.local_energy_mat_real.data() + b * S * S, S, S);
          if (is_complex) {
            mat_im = core::MatrixView<double>(aux.local_energy_mat_imag.data() + b * S * S, S, S);
          }
        }
        double e_re = 0.0;
        double e_im = 0.0;
        local_energy_fn_(rb, rng, arena, e_re, e_im, mat_re, mat_im);
        aux.local_energy_real[b] = e_re;
        if (is_complex)
          aux.local_energy_imag[b] = e_im;
      },
      pool);

  // 2. Mean energy and variance (deterministic walker-ordered reduction).
  double mean_re = 0.0;
  double mean_im = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    mean_re += p_w[b] * aux.local_energy_real[b];
    if (is_complex)
      mean_im += p_w[b] * aux.local_energy_imag[b];
  }
  double var = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double dre = aux.local_energy_real[b] - mean_re;
    const double dim = is_complex ? (aux.local_energy_imag[b] - mean_im) : 0.0;
    var += p_w[b] * (dre * dre + dim * dim);
  }
  aux.loss = mean_re;
  aux.energy_real = mean_re;
  aux.energy_imag = mean_im;
  aux.variance = var;
  aux.clipped_energy_real = mean_re;
  aux.clipped_energy_imag = mean_im;

  // 3. Clipping & centered deviations.
  std::vector<double> diff_re(B, 0.0);
  std::vector<double> diff_im(is_complex ? B : 0, 0.0);

  if (!is_complex) {
    aux.clipped_energy_real =
        clip_local_values(aux.local_energy_real.data(), B, mean_re, cfg_.clip_local_energy, cfg_.clip_from_median,
                          cfg_.center_at_clipped_energy, diff_re.data(), w_ptr);
  } else {
    clip_local_values_complex(aux.local_energy_real.data(), aux.local_energy_imag.data(), B, mean_re, mean_im,
                              cfg_.clip_local_energy, cfg_.clip_from_median, cfg_.center_at_clipped_energy, false,
                              aux.clipped_energy_real, aux.clipped_energy_imag, diff_re.data(), diff_im.data(), w_ptr);
  }

  const bool want_grad = (grad_params_out != nullptr) && (P > 0);
  const bool want_spring = (!O_bar_out.empty()) || (eps_bar_out != nullptr) || (mu_O_out != nullptr);
  const bool want_kfac = (kfac_acc != nullptr);

  if (!want_grad && !want_spring && !want_kfac) {
    return aux;
  }

  // 4. Evaluate per-walker parameter sensitivities `O_re = nabla_theta ln|Psi|` (and `O_im`).
  // `eval_param_grad` overwrites every requested sensitivity entry, so zero-initialization
  // would only add a full B x P memset to every optimization step.
  core::Tensor<double> O_re({B, P}, false);
  core::Tensor<double> O_im;
  if (is_complex)
    O_im.resize({B, P}, false);

  if (want_kfac) {
    // Run sequentially in walker order when `kfac_acc != nullptr` so non-thread-safe accumulators
    // receive deterministic, race-free updates.
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::Arena& arena = pool.get(0);
    for (std::size_t b = 0; b < B; ++b) {
      core::ArenaScope scope(arena);
      core::ConstMatrixView rb(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
      double* p_re = (P > 0) ? O_re.matrix_view().row_ptr(b) : nullptr;
      double* p_im = (is_complex && P > 0) ? O_im.matrix_view().row_ptr(b) : nullptr;
      eval_wf->eval_param_grad(rb, p_re, p_im, arena, kfac_acc);
    }
  } else {
    core::parallel_for_walkers(
        B, base_seed, step_idx * 2ULL + 1ULL,
        [&](std::size_t b, core::Arena& arena, core::PCG64&) {
          core::ConstMatrixView rb(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
          double* p_re = (P > 0) ? O_re.matrix_view().row_ptr(b) : nullptr;
          double* p_im = (is_complex && P > 0) ? O_im.matrix_view().row_ptr(b) : nullptr;
          eval_wf->eval_param_grad(rb, p_re, p_im, arena, nullptr);
        },
        pool);
  }

  // 5. Assemble parameter gradient `grad_params_out` via MKL GEMV (deterministic).
  if (want_grad) {
    if (!is_complex) {
      std::vector<double> w_diff(B);
      for (std::size_t b = 0; b < B; ++b)
        w_diff[b] = p_w[b] * diff_re[b];
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_re.matrix_view(), w_diff.data(), grad_params_out, 1.0, 0.0);
    } else {
      // Exact `loss.py` lines 291-299:
      // ((term1 - 2 * term2).real) / B = sum_b p_b * [2 * diff_re[b] * O_re[b] + 2 * clipped_im[b] * O_im[b]]
      std::vector<double> w_re(B);
      std::vector<double> w_im(B);
      for (std::size_t b = 0; b < B; ++b) {
        const double clipped_im_b = diff_im[b] + aux.clipped_energy_imag;
        w_re[b] = 2.0 * p_w[b] * diff_re[b];
        w_im[b] = 2.0 * p_w[b] * clipped_im_b;
      }
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_re.matrix_view(), w_re.data(), grad_params_out, 1.0, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_im.matrix_view(), w_im.data(), grad_params_out, 1.0, 1.0);
    }
  }

  // 6. Populate centered SPRING / minSR Jacobian `O_bar_out` and residuals `eps_bar_out`.
  if (want_spring) {
    std::vector<double> mu_re(P, 0.0);
    if (P > 0) {
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_re.matrix_view(), p_w.data(), mu_re.data(), 1.0, 0.0);
    }
    if (!is_complex) {
      if (mu_O_out != nullptr && P > 0) {
        std::memcpy(mu_O_out, mu_re.data(), P * sizeof(double));
      }
      if (!O_bar_out.empty()) {
        assert(O_bar_out.rows() == B && O_bar_out.cols() == P);
        for (std::size_t b = 0; b < B; ++b) {
          const double sw = std::sqrt(p_w[b]);
          const double* src = O_re.matrix_view().row_ptr(b);
          double* dst = O_bar_out.row_ptr(b);
          for (std::size_t p = 0; p < P; ++p)
            dst[p] = sw * (src[p] - mu_re[p]);
        }
      }
      if (eps_bar_out != nullptr) {
        for (std::size_t b = 0; b < B; ++b) {
          eps_bar_out[b] = std::sqrt(p_w[b]) * diff_re[b];
        }
      }
    } else {
      std::vector<double> mu_im(P, 0.0);
      if (P > 0) {
        core::linalg::gemv(core::linalg::Transpose::kTrans, O_im.matrix_view(), p_w.data(), mu_im.data(), 1.0, 0.0);
      }
      if (mu_O_out != nullptr && P > 0) {
        std::memcpy(mu_O_out, mu_re.data(), P * sizeof(double));
        std::memcpy(mu_O_out + P, mu_im.data(), P * sizeof(double));
      }
      // `spring.py` clips real and imag parts with independent medians:
      std::vector<double> sp_diff_re(B, 0.0);
      std::vector<double> sp_diff_im(B, 0.0);
      double sp_c_re = 0.0;
      double sp_c_im = 0.0;
      clip_local_values_complex(aux.local_energy_real.data(), aux.local_energy_imag.data(), B, mean_re, mean_im,
                                cfg_.clip_local_energy, cfg_.clip_from_median, cfg_.center_at_clipped_energy, true,
                                sp_c_re, sp_c_im, sp_diff_re.data(), sp_diff_im.data(), w_ptr);

      if (!O_bar_out.empty()) {
        assert(O_bar_out.rows() == 2 * B && O_bar_out.cols() == P);
        for (std::size_t b = 0; b < B; ++b) {
          const double sw = std::sqrt(p_w[b]);
          const double* src_re = O_re.matrix_view().row_ptr(b);
          const double* src_im = O_im.matrix_view().row_ptr(b);
          double* dst_re = O_bar_out.row_ptr(b);
          double* dst_im = O_bar_out.row_ptr(B + b);
          for (std::size_t p = 0; p < P; ++p) {
            dst_re[p] = sw * (src_re[p] - mu_re[p]);
            dst_im[p] = sw * (src_im[p] - mu_im[p]);
          }
        }
      }
      if (eps_bar_out != nullptr) {
        for (std::size_t b = 0; b < B; ++b) {
          const double sw = std::sqrt(p_w[b]);
          eps_bar_out[b] = sw * sp_diff_re[b];
          eps_bar_out[B + b] = sw * sp_diff_im[b];
        }
      }
    }
  }

  return aux;
}

// =============================================================================
// 4. `WqmcLossEvaluator`
// =============================================================================

WqmcLossEvaluator::WqmcLossEvaluator(SpatialGradLocalEnergyFn grad_el_fn, WqmcLossConfig cfg)
    : grad_el_fn_(std::move(grad_el_fn)), cfg_(cfg) {}

WqmcLossEvaluator::WqmcLossEvaluator(RealLocalEnergyFn real_el_fn, WqmcLossConfig cfg) : cfg_(cfg) {
  grad_el_fn_ = [fn = std::move(real_el_fn)](core::ConstMatrixView R, core::PCG64& rng, core::Arena& arena,
                                             double& e_re_out, double* grad_r_el_out) {
    const std::size_t ne = R.rows();
    const std::size_t nd = R.cols();
    const std::size_t D = ne * nd;
    const core::PCG64 saved_rng = rng;
    e_re_out = fn(R, rng, arena);
    if (grad_r_el_out == nullptr)
      return;

    constexpr double h = 1.0e-4;
    core::ArenaScope scope(arena);
    core::MatrixView<double> r_pert = core::make_arena_matrix<double>(arena, ne, nd, false);
    std::memcpy(r_pert.data(), R.data(), D * sizeof(double));
    double* rp = r_pert.data();

    for (std::size_t d = 0; d < D; ++d) {
      const double orig = rp[d];
      core::PCG64 r1 = saved_rng;
      rp[d] = orig + 2.0 * h;
      const double f_p2 = fn(r_pert, r1, arena);

      core::PCG64 r2 = saved_rng;
      rp[d] = orig + h;
      const double f_p1 = fn(r_pert, r2, arena);

      core::PCG64 r3 = saved_rng;
      rp[d] = orig - h;
      const double f_m1 = fn(r_pert, r3, arena);

      core::PCG64 r4 = saved_rng;
      rp[d] = orig - 2.0 * h;
      const double f_m2 = fn(r_pert, r4, arena);

      rp[d] = orig;
      grad_r_el_out[d] = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);
    }
  };
}

WqmcLossAuxData WqmcLossEvaluator::evaluate(const Wavefunction& wf,
                                            core::ConstMatrixView walkers_b_x_d,
                                            std::uint64_t base_seed,
                                            std::uint64_t step_idx,
                                            double* grad_params_out,
                                            KfacBlockAccumulator* kfac_acc,
                                            core::ThreadArenaPool& pool) const {
  const std::size_t B = walkers_b_x_d.rows();
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t D = sys.coord_dim();
  const std::size_t P = wf.num_params();
  assert(walkers_b_x_d.cols() == D);

  WqmcLossAuxData aux{};
  if (B == 0)
    return aux;
  aux.local_energy.resize({B}, true);
  aux.grad_local_energy.resize({B, D}, true);

  // 1. Evaluate E_L and tanh(stop_grad(nabla_R E_L)).
  core::parallel_for_walkers(
      B, base_seed, step_idx * 2ULL + 0ULL,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView rb(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
        double* g_el = aux.grad_local_energy.matrix_view().row_ptr(b);
        double el = 0.0;
        grad_el_fn_(rb, rng, arena, el, g_el);
        aux.local_energy[b] = el;
        for (std::size_t d = 0; d < D; ++d) {
          g_el[d] = std::tanh(g_el[d]);
        }
      },
      pool);

  double mean_e = 0.0;
  for (std::size_t b = 0; b < B; ++b)
    mean_e += aux.local_energy[b];
  mean_e /= static_cast<double>(B);

  double var = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double df = aux.local_energy[b] - mean_e;
    var += df * df;
  }
  var /= static_cast<double>(B);

  aux.loss = mean_e;
  aux.energy = mean_e;
  aux.variance = var;
  aux.clipped_energy = mean_e;

  std::vector<double> diff(B, 0.0);
  aux.clipped_energy = clip_local_values(aux.local_energy.data(), B, mean_e, cfg_.clip_local_energy,
                                         cfg_.clip_from_median, cfg_.center_at_clipped_energy, diff.data());

  if (grad_params_out == nullptr && kfac_acc == nullptr) {
    return aux;
  }

  // 2. Evaluate spatial score `s_b = nabla_R ln|Psi|` and score norms `||s_b||_2`.
  std::vector<double> score_norms(B, 0.0);
  core::parallel_for_walkers(
      B, base_seed, step_idx * 2ULL + 1ULL,
      [&](std::size_t b, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView rb(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
        double* s_buf = arena.alloc<double>(D);
        wf.eval_jet(rb, s_buf, nullptr, arena);
        score_norms[b] = core::linalg::nrm2(D, s_buf);
      },
      pool);

  const double med_norm = exact_quantile(score_norms, 0.5);
  double mad_norm = 0.0;
  for (std::size_t b = 0; b < B; ++b)
    mad_norm += std::abs(score_norms[b] - med_norm);
  mad_norm /= static_cast<double>(B);
  const double thresh = med_norm + 5.0 * mad_norm;

  std::vector<uint8_t> mask(B, 0);
  std::size_t mask_sum = 0;
  for (std::size_t b = 0; b < B; ++b) {
    if (score_norms[b] < thresh) {
      mask[b] = 1;
      ++mask_sum;
    }
  }
  const double mask_rescale = (mask_sum > 0) ? (static_cast<double>(B) / static_cast<double>(mask_sum)) : 0.0;

  // 3. Directional O(h^4) mixed derivative `(d_theta nabla_R ln|Psi|) . (mask_rescale * M_b * g_{E,b})`
  //    plus optional `vmc_weight * diff_b * d_theta ln|Psi|`.
  core::Tensor<double> per_w_grad({B, P}, true);
  const double h = cfg_.directional_fd_step;
  const bool add_vmc = (cfg_.vmc_weight > 1.0e-9);

  auto eval_walker_wqmc_grad = [&](std::size_t b, core::Arena& arena, KfacBlockAccumulator* kacc) {
    core::ConstMatrixView rb(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
    double* out_b = (P > 0) ? per_w_grad.matrix_view().row_ptr(b) : nullptr;
    if (out_b != nullptr && P > 0)
      std::memset(out_b, 0, P * sizeof(double));

    if (kacc != nullptr || add_vmc) {
      double* dp_center = (P > 0) ? arena.alloc<double>(P) : nullptr;
      wf.eval_param_grad(rb, dp_center, nullptr, arena, kacc);
      if (add_vmc && out_b != nullptr && P > 0) {
        core::linalg::axpy(P, cfg_.vmc_weight * diff[b], dp_center, out_b);
      }
    }

    if (mask[b] == 0 || out_b == nullptr || P == 0 || !(mask_rescale > 0.0)) {
      return;
    }

    const double* g_el = aux.grad_local_energy.matrix_view().row_ptr(b);
    const double g_norm = core::linalg::nrm2(D, g_el);
    if (!(g_norm > 1.0e-30))
      return;

    core::MatrixView<double> r_pert = core::make_arena_matrix<double>(arena, ne, static_cast<std::size_t>(ndim), false);
    double* gp2 = arena.alloc<double>(P);
    double* gp1 = arena.alloc<double>(P);
    double* gm1 = arena.alloc<double>(P);
    double* gm2 = arena.alloc<double>(P);

    auto eval_shifted = [&](double step_mult, double* dp_out) {
      const double alpha = step_mult * h / g_norm;
      for (std::size_t d = 0; d < D; ++d) {
        r_pert.data()[d] = walkers_b_x_d.row_ptr(b)[d] + alpha * g_el[d];
      }
      wf.eval_param_grad(r_pert, dp_out, nullptr, arena, nullptr);
    };

    eval_shifted(+2.0, gp2);
    eval_shifted(+1.0, gp1);
    eval_shifted(-1.0, gm1);
    eval_shifted(-2.0, gm2);

    const double coeff = (mask_rescale * g_norm) / (12.0 * h);
    for (std::size_t p = 0; p < P; ++p) {
      out_b[p] += coeff * (-gp2[p] + 8.0 * gp1[p] - 8.0 * gm1[p] + gm2[p]);
    }
  };

  if (kfac_acc != nullptr) {
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::Arena& arena = pool.get(0);
    for (std::size_t b = 0; b < B; ++b) {
      core::ArenaScope scope(arena);
      eval_walker_wqmc_grad(b, arena, kfac_acc);
    }
  } else {
    core::parallel_for_walkers(
        B, base_seed, step_idx * 2ULL + 2ULL,
        [&](std::size_t b, core::Arena& arena, core::PCG64&) { eval_walker_wqmc_grad(b, arena, nullptr); }, pool);
  }

  if (grad_params_out != nullptr && P > 0) {
    std::vector<double> unif(B, 1.0 / static_cast<double>(B));
    core::linalg::gemv(core::linalg::Transpose::kTrans, per_w_grad.matrix_view(), unif.data(), grad_params_out, 1.0,
                       0.0);
  }
  return aux;
}

// =============================================================================
// 5. `EnergyOverlapLossEvaluator` (`make_energy_overlap_loss`)
// =============================================================================

EnergyOverlapLossEvaluator::EnergyOverlapLossEvaluator(StateSpecificLocalEnergyFn state_el_fn,
                                                       EnergyOverlapLossConfig cfg)
    : state_el_fn_(std::move(state_el_fn)), cfg_(std::move(cfg)) {}

EnergyOverlapAuxData EnergyOverlapLossEvaluator::evaluate(const Wavefunction& wf,
                                                          core::ConstMatrixView walkers_b_x_sd,
                                                          std::uint64_t base_seed,
                                                          std::uint64_t step_idx,
                                                          double* grad_params_out,
                                                          KfacBlockAccumulator* kfac_acc,
                                                          core::ThreadArenaPool& pool) const {
  if (wf.is_complex()) {
    throw std::invalid_argument("Complex output is not supported with penalty method gradients for excited states.");
  }
  const std::size_t B = walkers_b_x_sd.rows();
  const std::size_t S = wf.num_states();
  if (S < 1) {
    throw std::invalid_argument("EnergyOverlapLossEvaluator requires num_states() >= 1");
  }
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t d_single = sys.coord_dim();
  const std::size_t P = wf.num_params();
  assert(walkers_b_x_sd.cols() == S * d_single);

  std::vector<double> w_arr = cfg_.overlap_weights;
  if (w_arr.empty()) {
    w_arr.resize(S);
    double wsum = 0.0;
    for (std::size_t i = 0; i < S; ++i) {
      w_arr[i] = 1.0 / (1.0 + static_cast<double>(i));
      wsum += w_arr[i];
    }
    for (std::size_t i = 0; i < S; ++i)
      w_arr[i] /= wsum;
  } else if (w_arr.size() != S) {
    throw std::invalid_argument("overlap_weights length must match wf.num_states()");
  }

  EnergyOverlapAuxData aux{};
  aux.energy.assign(S, 0.0);
  aux.variance.assign(S, 0.0);
  if (B == 0)
    return aux;

  aux.local_energy.resize({B, S}, true);
  aux.s_ij_local.resize({B, S, S}, true);
  aux.mean_s_ij.resize({S, S}, true);

  // 1. Evaluate state-specific local energies and S x S state matrix per walker.
  core::parallel_for_walkers(
      B, base_seed, step_idx * 2ULL + 0ULL,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        const double* xb = walkers_b_x_sd.row_ptr(b);
        core::ConstMatrixView x_stacked(xb, S * ne, static_cast<std::size_t>(ndim));
        state_el_fn_(x_stacked, rng, arena, aux.local_energy.matrix_view().row_ptr(b));

        std::vector<PsiVal> mat(S * S);
        for (std::size_t i = 0; i < S; ++i) {
          core::ConstMatrixView xi(xb + i * d_single, ne, static_cast<std::size_t>(ndim));
          wf.eval_states_log_psi(xi, mat.data() + i * S, arena);
        }
        for (std::size_t i = 0; i < S; ++i) {
          const PsiVal& diag_i = mat[i * S + i];
          for (std::size_t j = 0; j < S; ++j) {
            const PsiVal& mij = mat[i * S + j];
            double val = 0.0;
            if (diag_i.sign_or_phase != 0.0 && mij.sign_or_phase != 0.0 && std::isfinite(diag_i.log_abs) &&
                std::isfinite(mij.log_abs)) {
              val = mij.sign_or_phase * diag_i.sign_or_phase * std::exp(mij.log_abs - diag_i.log_abs);
            }
            aux.s_ij_local(b, i, j) = val;
          }
        }
      },
      pool);

  // 2. Mean energies, variances, S_ij, and total loss.
  const double inv_b = 1.0 / static_cast<double>(B);
  double weighted_e = 0.0;
  for (std::size_t i = 0; i < S; ++i) {
    double sum_e = 0.0;
    for (std::size_t b = 0; b < B; ++b)
      sum_e += aux.local_energy(b, i);
    const double mean_i = sum_e * inv_b;
    aux.energy[i] = mean_i;
    weighted_e += mean_i * w_arr[i];

    double sum_v = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      const double df = aux.local_energy(b, i) - mean_i;
      sum_v += df * df;
    }
    aux.variance[i] = sum_v * inv_b;
  }

  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = 0; j < S; ++j) {
      double sum_s = 0.0;
      for (std::size_t b = 0; b < B; ++b)
        sum_s += aux.s_ij_local(b, i, j);
      aux.mean_s_ij(i, j) = sum_s * inv_b;
    }
  }

  double total_overlap = 0.0;
  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = i + 1; j < S; ++j) {
      total_overlap += aux.mean_s_ij(i, j) * aux.mean_s_ij(j, i);
    }
  }
  aux.loss = weighted_e + cfg_.overlap_penalty * total_overlap;
  aux.weighted_clipped_energy = weighted_e;

  if (grad_params_out == nullptr && kfac_acc == nullptr) {
    return aux;
  }

  // 3. Energy & overlap deviations matching `loss.py` lines 604-658.
  core::Tensor<double> energy_diff({B, S}, true);
  if (cfg_.clip_local_energy > 0.0) {
    double w_clip_e = 0.0;
    std::vector<double> col_in(B);
    std::vector<double> col_diff(B);
    for (std::size_t j = 0; j < S; ++j) {
      for (std::size_t b = 0; b < B; ++b)
        col_in[b] = aux.local_energy(b, j);
      const double c_j = clip_local_values(col_in.data(), B, aux.energy[j], cfg_.clip_local_energy,
                                           cfg_.clip_from_median, cfg_.center_at_clipped_energy, col_diff.data());
      w_clip_e += c_j * w_arr[j];
      for (std::size_t b = 0; b < B; ++b)
        energy_diff(b, j) = col_diff[b];
    }
    aux.weighted_clipped_energy = w_clip_e;
  } else {
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t j = 0; j < S; ++j) {
        energy_diff(b, j) = aux.local_energy(b, j) - aux.energy[j];
      }
    }
  }

  core::Tensor<double> ov_diff_mat({B, S, S}, true);
  core::Tensor<double> clipped_ov_center({S, S}, true);
  if (cfg_.clip_local_energy > 0.0) {
    std::vector<double> col_in(B);
    std::vector<double> col_diff(B);
    for (std::size_t i = 0; i < S; ++i) {
      for (std::size_t j = 0; j < S; ++j) {
        for (std::size_t b = 0; b < B; ++b)
          col_in[b] = aux.s_ij_local(b, i, j);
        clipped_ov_center(i, j) =
            clip_local_values(col_in.data(), B, aux.mean_s_ij(i, j), cfg_.clip_local_energy, cfg_.clip_from_median,
                              cfg_.center_at_clipped_energy, col_diff.data());
        for (std::size_t b = 0; b < B; ++b)
          ov_diff_mat(b, i, j) = col_diff[b];
      }
    }
  } else {
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t i = 0; i < S; ++i) {
        for (std::size_t j = 0; j < S; ++j) {
          ov_diff_mat(b, i, j) = aux.s_ij_local(b, i, j) - aux.mean_s_ij(i, j);
        }
      }
    }
  }

  // `tangent_loss[b, j] = w_j * energy_diff[b, j] + overlap_penalty * 2 * sum_{i < j} ...`
  core::Tensor<double> tangent_loss({B, S}, true);
  for (std::size_t b = 0; b < B; ++b) {
    for (std::size_t j = 0; j < S; ++j) {
      double ov_j = 0.0;
      for (std::size_t i = 0; i < j; ++i) {
        const double factor_ij = (cfg_.clip_local_energy > 0.0) ? clipped_ov_center(i, j) : aux.s_ij_local(b, i, j);
        ov_j += 2.0 * factor_ij * ov_diff_mat(b, j, i);
      }
      tangent_loss(b, j) = w_arr[j] * energy_diff(b, j) + cfg_.overlap_penalty * ov_j;
    }
  }

  // 4. Evaluate diagonal state parameter gradients `dtheta ln|psi_j(x_b^{(j)})|` and contract.
  core::Tensor<double> per_w_grad({B, P}, true);
  auto eval_walker_ov_grad = [&](std::size_t b, core::Arena& arena, KfacBlockAccumulator* kacc) {
    const double* xb = walkers_b_x_sd.row_ptr(b);
    double* out_b = (P > 0) ? per_w_grad.matrix_view().row_ptr(b) : nullptr;
    if (out_b != nullptr && P > 0)
      std::memset(out_b, 0, P * sizeof(double));

    std::vector<PsiVal> st_vals(S);
    core::MatrixView<double> dp_s_x_p = core::make_arena_matrix<double>(arena, S, P, true);
    for (std::size_t j = 0; j < S; ++j) {
      core::ArenaScope sub_scope(arena);
      core::ConstMatrixView xj(xb + j * d_single, ne, static_cast<std::size_t>(ndim));
      dp_s_x_p.set_zero();
      wf.eval_states_param_grad(xj, st_vals.data(), dp_s_x_p, core::MatrixView<double>{}, arena, kacc);
      if (out_b != nullptr && P > 0) {
        core::linalg::axpy(P, tangent_loss(b, j), dp_s_x_p.row_ptr(j), out_b);
      }
    }
  };

  if (kfac_acc != nullptr) {
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::Arena& arena = pool.get(0);
    for (std::size_t b = 0; b < B; ++b) {
      core::ArenaScope scope(arena);
      eval_walker_ov_grad(b, arena, kfac_acc);
    }
  } else {
    core::parallel_for_walkers(
        B, base_seed, step_idx * 2ULL + 1ULL,
        [&](std::size_t b, core::Arena& arena, core::PCG64&) { eval_walker_ov_grad(b, arena, nullptr); }, pool);
  }

  if (grad_params_out != nullptr && P > 0) {
    std::vector<double> unif(B, inv_b);
    core::linalg::gemv(core::linalg::Transpose::kTrans, per_w_grad.matrix_view(), unif.data(), grad_params_out, 1.0,
                       0.0);
  }
  return aux;
}

}  // namespace ferminet::vmc
