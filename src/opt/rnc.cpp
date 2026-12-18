#include "ferminet/opt/rnc.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"

namespace ferminet::opt {

namespace {

/// RAII guard restoring `Wavefunction` parameters even if an exception occurs.
class ScopedWavefunctionParams {
 public:
  explicit ScopedWavefunctionParams(Wavefunction& wf)
      : wf_(wf), saved_(wf.num_params(), 0.0) {
    wf_.get_params(saved_.data());
  }
  ~ScopedWavefunctionParams() {
    wf_.set_params(saved_.data());
  }

 private:
  Wavefunction& wf_;
  std::vector<double> saved_;
};

void eval_directional_first_deriv_batch(Wavefunction& wf,
                                        core::ConstMatrixView positions,
                                        const double* theta,
                                        const double* tangent,
                                        double* d1_re_out,
                                        double* d1_im_out,
                                        int num_threads) {
  const std::size_t B = positions.rows();
  const std::size_t P = wf.num_params();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf.system().ndim);
  const bool cmplx = wf.is_complex();

  wf.set_params(theta);
  core::parallel_for_walkers(
      B, 0, 0,
      [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
        core::ConstMatrixView R_w(positions.row_ptr(w), ne, nd);
        double* g_re = arena.alloc<double>(P);
        double* g_im = cmplx ? arena.alloc<double>(P) : nullptr;
        wf.eval_param_grad(R_w, g_re, g_im, arena, nullptr);
        d1_re_out[w] = core::linalg::dot(P, g_re, tangent);
        if (cmplx && d1_im_out != nullptr) {
          d1_im_out[w] = core::linalg::dot(P, g_im, tangent);
        }
      },
      core::global_arena_pool(), num_threads);
}

void split_weighted_mean_and_bar(const double* f_re,
                                 const double* f_im,
                                 const double* weights,
                                 std::size_t B,
                                 bool is_complex,
                                 double& mean_re,
                                 double& mean_im,
                                 std::vector<double>& F_bar) {
  mean_re = 0.0;
  mean_im = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    mean_re += weights[i] * f_re[i];
  }
  F_bar.assign(B * (is_complex ? 2 : 1), 0.0);
  for (std::size_t i = 0; i < B; ++i) {
    F_bar[i] = std::sqrt(weights[i]) * (f_re[i] - mean_re);
  }
  if (is_complex && f_im != nullptr) {
    for (std::size_t i = 0; i < B; ++i) {
      mean_im += weights[i] * f_im[i];
    }
    for (std::size_t i = 0; i < B; ++i) {
      F_bar[B + i] = std::sqrt(weights[i]) * (f_im[i] - mean_im);
    }
  }
}

double d_norm(const double* v, const double* d, std::size_t P) noexcept {
  double s = 0.0;
  for (std::size_t j = 0; j < P; ++j) {
    s += d[j] * v[j] * v[j];
  }
  return std::sqrt(std::max(s, 0.0));
}

bool params_match_cache(const double* theta, const double* cached_theta, std::size_t P) noexcept {
  if (theta == nullptr || cached_theta == nullptr) return false;
  if (theta == cached_theta) return true;
  for (std::size_t j = 0; j < P; ++j) {
    if (theta[j] != cached_theta[j]) return false;
  }
  return true;
}

void eval_log_psi_real_batch(Wavefunction& wf,
                             core::ConstMatrixView positions,
                             const double* theta,
                             double* log_re_out,
                             int num_threads) {
  const std::size_t B = positions.rows();
  if (B == 0) return;
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf.system().ndim);
  wf.set_params(theta);
  core::parallel_for_walkers(
      B, 0, 0,
      [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
        core::ConstMatrixView R_w(positions.row_ptr(w), ne, nd);
        const PsiVal p = wf.eval_log_psi(R_w, arena);
        log_re_out[w] = p.log_abs;
      },
      core::global_arena_pool(), num_threads);
}

/// Robust (median + MAD) outlier clipping, exact FP64 centering, and `1 / n_valid` scaling of
/// per-walker second-directional curvature `f2[0..B)` matching CUDA `robust_clip_center_scale_f2_host`.
bool robust_clip_center_scale_f2(const std::vector<double>& f2,
                                 double clip_mad_mult,
                                 std::vector<double>& w_out) {
  const std::size_t n = f2.size();
  w_out.assign(n, 0.0);
  std::vector<double> fin;
  fin.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(f2[i])) fin.push_back(f2[i]);
  }
  const std::size_t m = fin.size();
  if (m < 2) return false;

  const bool do_clip = std::isfinite(clip_mad_mult) && (clip_mad_mult > 0.0);
  double lo = -1.0e300;
  double hi = +1.0e300;
  if (do_clip) {
    std::vector<double> tmp(fin);
    auto median_of = [](std::vector<double>& v) {
      const std::size_t h = v.size() / 2;
      std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h), v.end());
      double med = v[h];
      if ((v.size() % 2) == 0) {
        med = 0.5 * (med + *std::max_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(h)));
      }
      return med;
    };
    const double med = median_of(tmp);
    double mean_abs = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      tmp[i] = std::abs(fin[i] - med);
      mean_abs += tmp[i];
    }
    mean_abs /= static_cast<double>(m);
    const double mad = median_of(tmp);
    double half_w = 1.0e300;
    if (mad > 0.0) {
      half_w = clip_mad_mult * 1.4826 * mad;
    } else if (mean_abs > 0.0) {
      half_w = clip_mad_mult * mean_abs;
    }
    if (!std::isfinite(med) || !std::isfinite(half_w)) {
      return false;
    }
    lo = med - half_w;
    hi = med + half_w;
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
      return false;
    }
  }

  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(f2[i])) {
      sum += do_clip ? std::clamp(f2[i], lo, hi) : f2[i];
    }
  }
  if (!std::isfinite(sum)) return false;
  const double mean = sum / static_cast<double>(m);
  if (!std::isfinite(mean)) return false;
  const double inv_m = 1.0 / static_cast<double>(m);
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(f2[i])) {
      const double vc = do_clip ? std::clamp(f2[i], lo, hi) : f2[i];
      w_out[i] = (vc - mean) * inv_m;
    }
  }
  return true;
}

}  // namespace

// -----------------------------------------------------------------------------
// WavefunctionCurveEvaluator
// -----------------------------------------------------------------------------

void WavefunctionCurveEvaluator::eval_log_psi(const double* theta,
                                              double* log_re_out,
                                              double* log_im_out) const {
  const std::size_t B = positions_.rows();
  if (B == 0) return;
  const std::size_t P = wf_.num_params();
  const bool cmplx = wf_.is_complex();
  if (!cmplx && cached_log_psi0_ != nullptr && params_match_cache(theta, cached_theta_, P)) {
    std::memcpy(log_re_out, cached_log_psi0_, B * sizeof(double));
    return;
  }

  ScopedWavefunctionParams guard(wf_);
  wf_.set_params(theta);

  const std::size_t ne = wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf_.system().ndim);

  core::parallel_for_walkers(
      B, 0, 0,
      [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
        core::ConstMatrixView R_w(positions_.row_ptr(w), ne, nd);
        const PsiVal p = wf_.eval_log_psi(R_w, arena);
        log_re_out[w] = p.log_abs;
        if (cmplx && log_im_out != nullptr) {
          log_im_out[w] = p.sign_or_phase;
        }
      },
      core::global_arena_pool(), num_threads_);
}

void WavefunctionCurveEvaluator::eval_d2_log_psi(const double* theta,
                                                 const double* v1,
                                                 const double* v2,
                                                 double* f2_re_out,
                                                 double* f2_im_out) const {
  const std::size_t B = positions_.rows();
  const std::size_t P = wf_.num_params();
  const bool cmplx = wf_.is_complex();
  std::memset(f2_re_out, 0, B * sizeof(double));
  if (cmplx && f2_im_out != nullptr) {
    std::memset(f2_im_out, 0, B * sizeof(double));
  }
  if (B == 0 || P == 0) return;

  const double n1 = core::linalg::nrm2(P, v1);
  const double n2 = core::linalg::nrm2(P, v2);
  if (n1 <= 1.0e-30 || n2 <= 1.0e-30) return;

  ScopedWavefunctionParams guard(wf_);

  // Unit-normalize `v1 = n1 * u1` and differentiate exact directional derivative `<nabla ln Psi(theta + s u1), v2>`
  // via central difference `h = 1e-6 * max(1, ||theta|| / sqrt(P))`:
  const double theta_rms = std::max(1.0, core::linalg::nrm2(P, theta) / std::sqrt(static_cast<double>(P)));
  const double h = 1.0e-6 * theta_rms;
  const double step_scale = h / n1;

  std::vector<double> theta_p(P), theta_m(P);
  for (std::size_t j = 0; j < P; ++j) {
    theta_p[j] = theta[j] + step_scale * v1[j];
    theta_m[j] = theta[j] - step_scale * v1[j];
  }

  std::vector<double> gp_re(B, 0.0), gm_re(B, 0.0);
  std::vector<double> gp_im(cmplx ? B : 0, 0.0), gm_im(cmplx ? B : 0, 0.0);

  eval_directional_first_deriv_batch(wf_, positions_, theta_p.data(), v2,
                                     gp_re.data(), cmplx ? gp_im.data() : nullptr, num_threads_);
  eval_directional_first_deriv_batch(wf_, positions_, theta_m.data(), v2,
                                     gm_re.data(), cmplx ? gm_im.data() : nullptr, num_threads_);

  const double factor = n1 / (2.0 * h);
  for (std::size_t i = 0; i < B; ++i) {
    f2_re_out[i] = factor * (gp_re[i] - gm_re[i]);
    if (cmplx && f2_im_out != nullptr) {
      f2_im_out[i] = factor * (gp_im[i] - gm_im[i]);
    }
  }
}

bool WavefunctionCurveEvaluator::eval_full_batch_d2_vjp(const double* theta,
                                                        const double* v1,
                                                        const double* v2,
                                                        double clip_mad,
                                                        double* g_geo_out) const {
  const std::size_t B = positions_.rows();
  const std::size_t P = wf_.num_params();
  if (g_geo_out != nullptr && P > 0) {
    std::memset(g_geo_out, 0, P * sizeof(double));
  }
  if (theta == nullptr || v1 == nullptr || v2 == nullptr || g_geo_out == nullptr) {
    return false;
  }
  if (wf_.is_complex() || B < 2 || P == 0) {
    return false;
  }
  for (std::size_t j = 0; j < P; ++j) {
    if (!std::isfinite(theta[j]) || !std::isfinite(v1[j]) || !std::isfinite(v2[j])) {
      return false;
    }
  }

  const double n1 = core::linalg::nrm2(P, v1);
  const double n2 = core::linalg::nrm2(P, v2);
  if (!std::isfinite(n1) || !std::isfinite(n2)) {
    return false;
  }
  if (n1 <= 1.0e-30 || n2 <= 1.0e-30) {
    return true;
  }

  bool is_self = (v1 == v2);
  if (!is_self) {
    is_self = true;
    for (std::size_t j = 0; j < P; ++j) {
      if (v1[j] != v2[j]) {
        is_self = false;
        break;
      }
    }
  }

  const bool cache_ok = params_match_cache(theta, cached_theta_, P);

  ScopedWavefunctionParams guard(wf_);

  const double theta_rms =
      std::max(1.0, core::linalg::nrm2(P, theta) / std::sqrt(static_cast<double>(P)));
  const double h = 1.0e-4 * theta_rms;

  std::vector<double> f2(B, 0.0);
  if (is_self) {
    const double s1 = h / n1;
    std::vector<double> theta_p(P), theta_m(P);
    for (std::size_t j = 0; j < P; ++j) {
      theta_p[j] = theta[j] + s1 * v1[j];
      theta_m[j] = theta[j] - s1 * v1[j];
    }

    std::vector<double> lp0_buf;
    const double* lp0 = nullptr;
    if (cache_ok && cached_log_psi0_ != nullptr) {
      lp0 = cached_log_psi0_;
    } else {
      lp0_buf.resize(B, 0.0);
      eval_log_psi_real_batch(wf_, positions_, theta, lp0_buf.data(), num_threads_);
      lp0 = lp0_buf.data();
    }

    std::vector<double> lp_p(B, 0.0), lp_m(B, 0.0);
    eval_log_psi_real_batch(wf_, positions_, theta_p.data(), lp_p.data(), num_threads_);
    eval_log_psi_real_batch(wf_, positions_, theta_m.data(), lp_m.data(), num_threads_);

    const double scale = (n1 / h) * (n1 / h);
    for (std::size_t i = 0; i < B; ++i) {
      f2[i] = ((lp_p[i] - lp0[i]) + (lp_m[i] - lp0[i])) * scale;
    }
  } else {
    const double s1 = h / n1;
    const double s2 = h / n2;
    std::vector<double> th_pp(P), th_pm(P), th_mp(P), th_mm(P);
    for (std::size_t j = 0; j < P; ++j) {
      const double dv1 = s1 * v1[j];
      const double dv2 = s2 * v2[j];
      th_pp[j] = theta[j] + dv1 + dv2;
      th_pm[j] = theta[j] + dv1 - dv2;
      th_mp[j] = theta[j] - dv1 + dv2;
      th_mm[j] = theta[j] - dv1 - dv2;
    }

    std::vector<double> lp_pp(B, 0.0), lp_pm(B, 0.0), lp_mp(B, 0.0), lp_mm(B, 0.0);
    eval_log_psi_real_batch(wf_, positions_, th_pp.data(), lp_pp.data(), num_threads_);
    eval_log_psi_real_batch(wf_, positions_, th_pm.data(), lp_pm.data(), num_threads_);
    eval_log_psi_real_batch(wf_, positions_, th_mp.data(), lp_mp.data(), num_threads_);
    eval_log_psi_real_batch(wf_, positions_, th_mm.data(), lp_mm.data(), num_threads_);

    const double scale = (n1 / (2.0 * h)) * (n2 / (2.0 * h));
    for (std::size_t i = 0; i < B; ++i) {
      f2[i] = ((lp_pp[i] - lp_pm[i]) - (lp_mp[i] - lp_mm[i])) * scale;
    }
  }

  std::vector<double> w_geo;
  if (!robust_clip_center_scale_f2(f2, clip_mad, w_geo)) {
    return false;
  }

  if (cache_ok && !cached_O_re_.empty() && cached_O_re_.rows() == B && cached_O_re_.cols() == P) {
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::linalg::gemv(core::linalg::Transpose::kTrans, cached_O_re_,
                       w_geo.data(), g_geo_out, 1.0, 0.0);
  } else {
    wf_.set_params(theta);
    const std::size_t ne = wf_.system().num_electrons();
    const std::size_t nd = static_cast<std::size_t>(wf_.system().ndim);
    const int nthreads = num_threads_ > 0 ? num_threads_ : core::max_threads();
    const std::size_t nt = static_cast<std::size_t>(std::max(nthreads, 1));
    std::vector<std::vector<double>> thread_g(nt, std::vector<double>(P, 0.0));

    core::parallel_for_walkers(
        B, 0, 0,
        [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
          const double ww = w_geo[w];
          if (ww == 0.0) return;
          core::ConstMatrixView R_w(positions_.row_ptr(w), ne, nd);
          double* g_re = arena.alloc<double>(P);
          wf_.eval_param_grad(R_w, g_re, nullptr, arena, nullptr);
          const int raw_tid = core::thread_id();
          const std::size_t tid =
              (nt > 1 && B > 1 && raw_tid >= 0 && static_cast<std::size_t>(raw_tid) < nt)
                  ? static_cast<std::size_t>(raw_tid)
                  : 0;
          double* dst = thread_g[tid].data();
          for (std::size_t j = 0; j < P; ++j) {
            dst[j] += ww * g_re[j];
          }
        },
        core::global_arena_pool(), nthreads, core::WalkerSchedule::kStatic);

    for (std::size_t t = 0; t < nt; ++t) {
      const double* src = thread_g[t].data();
      for (std::size_t j = 0; j < P; ++j) {
        g_geo_out[j] += src[j];
      }
    }
  }

  for (std::size_t j = 0; j < P; ++j) {
    if (!std::isfinite(g_geo_out[j])) {
      std::memset(g_geo_out, 0, P * sizeof(double));
      return false;
    }
  }
  return true;
}

void WavefunctionCurveEvaluator::eval_d3_curve_log_psi(const double* theta,
                                                       const double* delta1,
                                                       const double* delta2,
                                                       double* f3_re_out,
                                                       double* f3_im_out) const {
  const std::size_t B = positions_.rows();
  const std::size_t P = wf_.num_params();
  const bool cmplx = wf_.is_complex();
  std::memset(f3_re_out, 0, B * sizeof(double));
  if (cmplx && f3_im_out != nullptr) {
    std::memset(f3_im_out, 0, B * sizeof(double));
  }
  if (B == 0 || P == 0) return;

  const double n1 = core::linalg::nrm2(P, delta1);
  if (n1 <= 1.0e-30) return;

  ScopedWavefunctionParams guard(wf_);

  // Rescale curve parameter `u = s * n1` so unit step along curve is O(1):
  // `gamma(u) = theta + (u / n1) delta1 + 0.5 * (u / n1)^2 delta2`
  // Exact 1st derivative wrt `s` at `s = tau`: `phi'(tau) = <nabla ln Psi(gamma(tau)), delta1 + tau * delta2>`!
  // Using 5-point central 2nd-derivative stencil on exact analytical `phi'(s)` at `s in {-2h, -h, 0, +h, +2h}`
  // gives `phi'''(0) = (-phi'(2h) + 16 phi'(h) - 30 phi'(0) + 16 phi'(-h) - phi'(-2h)) / (12 h^2)` with O(h^4) accuracy!
  const double h_unit = 1.0e-3;
  const double h = h_unit / n1;

  auto eval_phi_prime = [&](double s, std::vector<double>& out_re, std::vector<double>& out_im) {
    std::vector<double> th(P), tang(P);
    for (std::size_t j = 0; j < P; ++j) {
      const double d2j = (delta2 != nullptr) ? delta2[j] : 0.0;
      th[j] = theta[j] + s * delta1[j] + 0.5 * s * s * d2j;
      tang[j] = delta1[j] + s * d2j;
    }
    eval_directional_first_deriv_batch(wf_, positions_, th.data(), tang.data(),
                                       out_re.data(), cmplx ? out_im.data() : nullptr, num_threads_);
  };

  std::vector<double> p0_re(B), pp1_re(B), pm1_re(B), pp2_re(B), pm2_re(B);
  std::vector<double> p0_im(cmplx ? B : 0), pp1_im(cmplx ? B : 0), pm1_im(cmplx ? B : 0),
      pp2_im(cmplx ? B : 0), pm2_im(cmplx ? B : 0);

  eval_phi_prime(0.0, p0_re, p0_im);
  eval_phi_prime(+h, pp1_re, pp1_im);
  eval_phi_prime(-h, pm1_re, pm1_im);
  eval_phi_prime(+2.0 * h, pp2_re, pp2_im);
  eval_phi_prime(-2.0 * h, pm2_re, pm2_im);

  const double inv_12h2 = 1.0 / (12.0 * h * h);
  for (std::size_t i = 0; i < B; ++i) {
    f3_re_out[i] = (-pp2_re[i] + 16.0 * pp1_re[i] - 30.0 * p0_re[i] +
                    16.0 * pm1_re[i] - pm2_re[i]) * inv_12h2;
    if (cmplx && f3_im_out != nullptr) {
      f3_im_out[i] = (-pp2_im[i] + 16.0 * pp1_im[i] - 30.0 * p0_im[i] +
                      16.0 * pm1_im[i] - pm2_im[i]) * inv_12h2;
    }
  }
}

void WavefunctionCurveEvaluator::eval_weighted_hvp(const double* theta,
                                                   const double* delta1,
                                                   const double* alpha_re,
                                                   const double* alpha_im,
                                                   double* hvp_out) const {
  const std::size_t B = positions_.rows();
  const std::size_t P = wf_.num_params();
  const std::size_t ne = wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf_.system().ndim);
  const bool cmplx = wf_.is_complex();
  std::memset(hvp_out, 0, P * sizeof(double));
  if (B == 0 || P == 0) return;

  const double n1 = core::linalg::nrm2(P, delta1);
  if (n1 <= 1.0e-30) return;

  ScopedWavefunctionParams guard(wf_);
  const double h = 1.0e-6;
  const double step_s = h / n1;

  auto eval_weighted_grad = [&](double sign_s, std::vector<double>& g_sum) {
    std::vector<double> th(P);
    for (std::size_t j = 0; j < P; ++j) th[j] = theta[j] + sign_s * step_s * delta1[j];
    wf_.set_params(th.data());

    core::Tensor<double> O_re({B, P}, false);
    core::Tensor<double> O_im;
    if (cmplx) O_im.resize({B, P}, false);

    core::parallel_for_walkers(
        B, 0, 0,
        [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
          core::ConstMatrixView R_w(positions_.row_ptr(w), ne, nd);
          wf_.eval_param_grad(R_w, O_re.matrix_view().row_ptr(w),
                              cmplx ? O_im.matrix_view().row_ptr(w) : nullptr, arena, nullptr);
        },
        core::global_arena_pool(), num_threads_);

    g_sum.assign(P, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_re.matrix_view(),
                       alpha_re, g_sum.data(), 1.0, 0.0);
    if (cmplx && alpha_im != nullptr) {
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_im.matrix_view(),
                         alpha_im, g_sum.data(), 1.0, 1.0);
    }
  };

  std::vector<double> gp, gm;
  eval_weighted_grad(+1.0, gp);
  eval_weighted_grad(-1.0, gm);
  const double scale = n1 / (2.0 * h);
  for (std::size_t j = 0; j < P; ++j) {
    hvp_out[j] = scale * (gp[j] - gm[j]);
  }
}

// -----------------------------------------------------------------------------
// Forward-Only ESS & Manifold-Defect Backtracking Curve Search
// -----------------------------------------------------------------------------

void curve_search_backtrack(const RncCurveEvaluator& evaluator,
                            const double* theta_base,
                            const double* base_log_re,
                            const double* base_log_im,
                            const double* weights,
                            const double* delta1,
                            const double* delta2,
                            const double* delta3,
                            const double* o_bar_delta1,
                            const RncConfig& cfg,
                            double* delta_theta_out,
                            RncDiagnostics& diag_out) {
  const std::size_t B = evaluator.num_walkers();
  const std::size_t P = evaluator.num_params();
  const bool cmplx = evaluator.is_complex();
  const std::size_t M = B * (cmplx ? 2 : 1);

  auto assemble_curve = [&](double alpha, double* dtheta) {
    const double c1 = alpha;
    const double c2 = 0.5 * alpha * alpha;
    const double c3 = (alpha * alpha * alpha) / 6.0;
    for (std::size_t j = 0; j < P; ++j) {
      double v = c1 * delta1[j];
      if (delta2 != nullptr) v += c2 * delta2[j];
      if (delta3 != nullptr) v += c3 * delta3[j];
      dtheta[j] = v;
    }
  };

  if ((cfg.min_ess <= 0.0 && cfg.max_defect <= 0.0) || B == 0 || P == 0) {
    assemble_curve(1.0, delta_theta_out);
    diag_out.step_fraction = 1.0;
    diag_out.ess = 1.0;
    diag_out.defect = 0.0;
    diag_out.backtracks = 0;
    return;
  }

  std::vector<double> base_re_buf;
  std::vector<double> base_im_buf;
  if (base_log_re == nullptr) {
    base_re_buf.resize(B, 0.0);
    if (cmplx) base_im_buf.resize(B, 0.0);
    evaluator.eval_log_psi(theta_base, base_re_buf.data(), cmplx ? base_im_buf.data() : nullptr);
    base_log_re = base_re_buf.data();
    base_log_im = cmplx ? base_im_buf.data() : nullptr;
  }

  const double pred_base_norm = core::linalg::nrm2(M, o_bar_delta1);

  std::vector<double> trial_theta(P, 0.0);
  std::vector<double> trial_re(B, 0.0);
  std::vector<double> trial_im(cmplx ? B : 0, 0.0);

  double alpha = 1.0;
  const int max_bt = std::max(cfg.max_backtracks, 0);

  for (int bt = 0; bt <= max_bt; ++bt) {
    assemble_curve(alpha, delta_theta_out);
    for (std::size_t j = 0; j < P; ++j) {
      trial_theta[j] = theta_base[j] + delta_theta_out[j];
    }
    evaluator.eval_log_psi(trial_theta.data(), trial_re.data(), cmplx ? trial_im.data() : nullptr);

    bool all_fin = true;
    double max_delta = -1.0e300;
    for (std::size_t i = 0; i < B; ++i) {
      const double dr = trial_re[i] - base_log_re[i];
      if (!std::isfinite(dr) || (cmplx && !std::isfinite(trial_im[i]))) {
        all_fin = false;
        break;
      }
      if (dr > max_delta) max_delta = dr;
    }

    double ess = 0.0;
    double defect = 1.0e30;
    if (all_fin) {
      double sum_pu = 0.0;
      double sum_pu2 = 0.0;
      double mean_dre = 0.0;
      double mean_dim = 0.0;
      for (std::size_t i = 0; i < B; ++i) {
        const double dr = trial_re[i] - base_log_re[i];
        const double u = std::exp(2.0 * (dr - max_delta));
        sum_pu += weights[i] * u;
        sum_pu2 += weights[i] * u * u;
        mean_dre += weights[i] * dr;
        if (cmplx && base_log_im != nullptr) {
          mean_dim += weights[i] * (trial_im[i] - base_log_im[i]);
        }
      }
      ess = (sum_pu * sum_pu) / std::max(sum_pu2, 1.0e-30);

      double diff_sq = 0.0;
      for (std::size_t i = 0; i < B; ++i) {
        const double df_re = std::sqrt(weights[i]) * ((trial_re[i] - base_log_re[i]) - mean_dre);
        const double err_re = df_re - alpha * o_bar_delta1[i];
        diff_sq += err_re * err_re;
        if (cmplx && base_log_im != nullptr) {
          const double df_im = std::sqrt(weights[i]) * ((trial_im[i] - base_log_im[i]) - mean_dim);
          const double err_im = df_im - alpha * o_bar_delta1[B + i];
          diff_sq += err_im * err_im;
        }
      }
      defect = std::sqrt(diff_sq) / std::max(alpha * pred_base_norm, 1.0e-15);
    }

    const bool ess_ok = (cfg.min_ess <= 0.0) || (std::isfinite(ess) && ess >= cfg.min_ess);
    const bool def_ok = (cfg.max_defect <= 0.0) || (std::isfinite(defect) && defect <= cfg.max_defect);

    diag_out.step_fraction = alpha;
    diag_out.ess = ess;
    diag_out.defect = defect;
    diag_out.backtracks = bt;

    if (all_fin && ess_ok && def_ok) {
      return;
    }
    if (bt == max_bt || alpha <= cfg.min_step_fraction) {
      if (!all_fin) {
        // Fallback to safe first-order chord `alpha_min * delta1`
        const double a_min = cfg.min_step_fraction;
        for (std::size_t j = 0; j < P; ++j) delta_theta_out[j] = a_min * delta1[j];
        diag_out.step_fraction = a_min;
      }
      return;
    }
    alpha = std::max(alpha * cfg.backtrack_factor, cfg.min_step_fraction);
  }
}

// -----------------------------------------------------------------------------
// Full RNC-SPRING Step Assembly (K = 1, 2, 3)
// -----------------------------------------------------------------------------

RncDiagnostics compute_rnc_spring_step(const RncConfig& cfg,
                                       std::int64_t step,
                                       const double* theta_base,
                                       const double* delta1,
                                       const double* o_bar_delta1,
                                       const GramWorkspace& ws,
                                       const RncCurveEvaluator* evaluator,
                                       double* delta_theta_out) {
  RncDiagnostics diag;
  const std::size_t P = ws.num_params;
  const std::size_t B = ws.num_walkers;
  const std::size_t M = ws.m_total;

  if (cfg.order <= 1 || step < cfg.warmup_steps || evaluator == nullptr || P == 0 || B == 0) {
    std::memcpy(delta_theta_out, delta1, P * sizeof(double));
    return diag;
  }

  const double d1_d_norm = d_norm(delta1, ws.precond.d.data(), P);
  if (d1_d_norm <= 1.0e-30) {
    std::memcpy(delta_theta_out, delta1, P * sizeof(double));
    return diag;
  }

  // --- Order K >= 2: Geodesic Acceleration `Delta_2` ---
  std::vector<double> f2_re(B, 0.0);
  std::vector<double> f2_im(ws.is_complex ? B : 0, 0.0);
  evaluator->eval_d2_log_psi(theta_base, delta1, delta1,
                             f2_re.data(), ws.is_complex ? f2_im.data() : nullptr);

  double f2_mean_re = 0.0;
  double f2_mean_im = 0.0;
  std::vector<double> F2_bar;
  split_weighted_mean_and_bar(f2_re.data(), ws.is_complex ? f2_im.data() : nullptr,
                              ws.weights.data(), B, ws.is_complex,
                              f2_mean_re, f2_mean_im, F2_bar);

  std::vector<double> delta2_raw(P, 0.0);
  std::vector<double> o_bar_d2_raw(M, 0.0);
  ws.solve_rnc_rhs(F2_bar.data(), f2_mean_re, f2_mean_im, delta2_raw.data(), o_bar_d2_raw.data());

  const double half_d2_d_norm = 0.5 * d_norm(delta2_raw.data(), ws.precond.d.data(), P);
  const double c2 = std::min(1.0, (cfg.max_accel_ratio * d1_d_norm) /
                                      std::max(half_d2_d_norm, 1.0e-30));
  std::vector<double> delta2(P, 0.0);
  for (std::size_t j = 0; j < P; ++j) delta2[j] = c2 * delta2_raw[j];

  diag.accel_scale = c2;
  diag.d2_norm_sq = 4.0 * half_d2_d_norm * half_d2_d_norm * c2 * c2;

  // --- Order K == 3: Cubic Correction `Delta_3` + Optional Tangent-Space Rotation ---
  std::vector<double> delta3;
  if (cfg.order >= 3) {
    std::vector<double> f3_re(B, 0.0);
    std::vector<double> f3_im(ws.is_complex ? B : 0, 0.0);
    evaluator->eval_d3_curve_log_psi(theta_base, delta1, delta2.data(),
                                     f3_re.data(), ws.is_complex ? f3_im.data() : nullptr);

    double f3_mean_re = 0.0;
    double f3_mean_im = 0.0;
    std::vector<double> F3_bar;
    split_weighted_mean_and_bar(f3_re.data(), ws.is_complex ? f3_im.data() : nullptr,
                                ws.weights.data(), B, ws.is_complex,
                                f3_mean_re, f3_mean_im, F3_bar);

    std::vector<double> delta3_raw(P, 0.0);
    ws.solve_rnc_rhs(F3_bar.data(), f3_mean_re, f3_mean_im, delta3_raw.data(), nullptr);

    if (cfg.k3_tangent_rotation) {
      // Extrinsic 2nd-order residual `r_2 = F2_bar + c2 * (O_bar * delta2_raw)`
      std::vector<double> r2_bar(M, 0.0);
      for (std::size_t i = 0; i < M; ++i) {
        r2_bar[i] = F2_bar[i] + c2 * o_bar_d2_raw[i];
      }
      double sum_r2_re = 0.0;
      for (std::size_t i = 0; i < B; ++i) sum_r2_re += std::sqrt(ws.weights[i]) * r2_bar[i];

      const double g_res_re = ws.gauge_cache.active
                                  ? ws.gauge_cache.gamma *
                                        (core::linalg::dot(P, ws.mu_re.data(), delta2.data()) + f2_mean_re)
                                  : 0.0;
      std::vector<double> alpha_re(B, 0.0);
      for (std::size_t i = 0; i < B; ++i) {
        alpha_re[i] = std::sqrt(ws.weights[i]) * r2_bar[i] +
                      ws.weights[i] * (g_res_re - sum_r2_re);
      }

      std::vector<double> alpha_im;
      if (ws.is_complex) {
        double sum_r2_im = 0.0;
        for (std::size_t i = 0; i < B; ++i) sum_r2_im += std::sqrt(ws.weights[i]) * r2_bar[B + i];
        const double g_res_im = ws.gauge_cache.active
                                    ? ws.gauge_cache.gamma *
                                          (core::linalg::dot(P, ws.mu_im.data(), delta2.data()) + f2_mean_im)
                                    : 0.0;
        alpha_im.resize(B, 0.0);
        for (std::size_t i = 0; i < B; ++i) {
          alpha_im[i] = std::sqrt(ws.weights[i]) * r2_bar[B + i] +
                        ws.weights[i] * (g_res_im - sum_r2_im);
        }
      }

      std::vector<double> r_rot(P, 0.0);
      evaluator->eval_weighted_hvp(theta_base, delta1, alpha_re.data(),
                                   ws.is_complex ? alpha_im.data() : nullptr, r_rot.data());
      for (std::size_t j = 0; j < P; ++j) r_rot[j] *= -3.0;

      std::vector<double> delta3_rot(P, 0.0);
      ws.solve_row_projected(r_rot.data(), delta3_rot.data());
      core::linalg::axpy(P, 1.0, delta3_rot.data(), delta3_raw.data());
    }

    const double sixth_d3_d_norm = (1.0 / 6.0) * d_norm(delta3_raw.data(), ws.precond.d.data(), P);
    const double c3 = std::min(1.0, (cfg.max_k3_ratio * d1_d_norm) /
                                        std::max(sixth_d3_d_norm, 1.0e-30));
    delta3.resize(P, 0.0);
    for (std::size_t j = 0; j < P; ++j) delta3[j] = c3 * delta3_raw[j];

    diag.k3_scale = c3;
    diag.d3_norm_sq = 36.0 * sixth_d3_d_norm * sixth_d3_d_norm * c3 * c3;
  }

  // --- Forward-Only Curve Search Backtracking ---
  curve_search_backtrack(*evaluator, theta_base, nullptr, nullptr,
                         ws.weights.data(), delta1, delta2.data(),
                         delta3.empty() ? nullptr : delta3.data(),
                         o_bar_delta1, cfg, delta_theta_out, diag);
  return diag;
}

}  // namespace ferminet::opt
