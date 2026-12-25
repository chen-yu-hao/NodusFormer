#include "ferminet/opt/optimizers.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"

namespace ferminet::opt {

namespace {

bool all_finite(const double* x, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i]))
      return false;
  }
  return true;
}

/// Robust (median + MAD) winsorized variance of `x[0..n)` matching CUDA `robust_winsorized_var_host`.
/// Returns `NaN` if ANY entry is non-finite (or the resulting variance is non-finite / negative),
/// `0.0` if `n < 2` and all entries are finite, otherwise clips finite entries to
/// `median +/- clip_mad_mult * 1.4826 * MAD` (fallback `clip_mad_mult * mean(|x - median|)`)
/// and returns population variance.
double robust_winsorized_var(const double* x, std::size_t n, double clip_mad_mult) {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) {
      return std::numeric_limits<double>::quiet_NaN();
    }
  }
  if (n < 2)
    return 0.0;

  std::vector<double> work(x, x + n);
  std::vector<double> tmp(work);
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
  for (std::size_t i = 0; i < n; ++i) {
    tmp[i] = std::abs(work[i] - med);
    mean_abs += tmp[i];
  }
  mean_abs /= static_cast<double>(n);
  const double mad = median_of(tmp);
  const bool do_clip = std::isfinite(clip_mad_mult) && (clip_mad_mult > 0.0);
  double half_w = 1.0e300;
  if (do_clip) {
    if (mad > 0.0) {
      half_w = clip_mad_mult * 1.4826 * mad;
    } else if (mean_abs > 0.0) {
      half_w = clip_mad_mult * mean_abs;
    }
  }
  if (!std::isfinite(med) || !std::isfinite(half_w)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (do_clip) {
      work[i] = std::clamp(work[i], med - half_w, med + half_w);
    }
    s += work[i];
  }
  const double mean = s / static_cast<double>(n);
  if (!std::isfinite(mean)) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double v = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = work[i] - mean;
    v = std::fma(d, d, v);
  }
  const double var = v / static_cast<double>(n);
  if (!std::isfinite(var) || var < 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return var;
}

void compute_raw_wd_target(WeightDecayMode mode,
                           const double* params,
                           const std::vector<double>& wd_mask,
                           const std::vector<double>& anchor_params,
                           const std::vector<ParamBlockMeta>& blocks,
                           std::size_t P,
                           std::vector<double>& w_wd_out) {
  w_wd_out.assign(P, 0.0);
  switch (mode) {
    case WeightDecayMode::None:
      return;
    case WeightDecayMode::Decoupled:
    case WeightDecayMode::Nullspace:
      for (std::size_t j = 0; j < P; ++j) {
        w_wd_out[j] = wd_mask[j] * params[j];
      }
      return;
    case WeightDecayMode::NullspaceAnchor:
      for (std::size_t j = 0; j < P; ++j) {
        const double ref = (j < anchor_params.size()) ? anchor_params[j] : 0.0;
        w_wd_out[j] = wd_mask[j] * (params[j] - ref);
      }
      return;
    case WeightDecayMode::NullspaceSpherical:
      build_spherical_isotropy_target(params, blocks, P, w_wd_out.data());
      return;
  }
}

/// Subset `Wavefunction` curve evaluator restricted to `sub_indices[0..r-1]` (for K-SPRING & EK-SPRING),
/// with optional full-batch (`0..vjp_count-1`) `eval_full_batch_d2_vjp` delegation reusing cached
/// `(theta, log_psi0, O_re)` when provided.
class IndexedWavefunctionCurveEvaluator final : public RncCurveEvaluator {
 public:
  IndexedWavefunctionCurveEvaluator(Wavefunction& wf,
                                    core::ConstMatrixView full_positions,
                                    const std::size_t* sub_indices,
                                    std::size_t r_count,
                                    int num_threads = 0,
                                    std::size_t vjp_count = 0,
                                    const double* cached_theta = nullptr,
                                    const double* full_log_psi0 = nullptr,
                                    core::ConstMatrixView full_O_re = {})
      : sub_positions_({r_count, full_positions.cols()}, false),
        sub_log_psi0_(full_log_psi0 != nullptr ? r_count : 0, 0.0),
        inner_(wf,
               sub_positions_.matrix_view(),
               num_threads,
               cached_theta,
               full_log_psi0 != nullptr ? sub_log_psi0_.data() : nullptr) {
    const std::size_t D = full_positions.cols();
    for (std::size_t i = 0; i < r_count; ++i) {
      const std::size_t w = sub_indices[i];
      std::memcpy(sub_positions_.matrix_view().row_ptr(i), full_positions.row_ptr(w), D * sizeof(double));
      if (full_log_psi0 != nullptr) {
        sub_log_psi0_[i] = full_log_psi0[w];
      }
    }
    if (vjp_count > 0 && vjp_count <= full_positions.rows()) {
      core::ConstMatrixView vjp_pos(full_positions.data(), vjp_count, D, full_positions.ld());
      core::ConstMatrixView vjp_O;
      if (!full_O_re.empty() && full_O_re.rows() >= vjp_count && full_O_re.cols() == wf.num_params()) {
        vjp_O = core::ConstMatrixView(full_O_re.data(), vjp_count, full_O_re.cols(), full_O_re.ld());
      }
      vjp_inner_ =
          std::make_unique<WavefunctionCurveEvaluator>(wf, vjp_pos, num_threads, cached_theta, full_log_psi0, vjp_O);
    }
  }

  std::size_t num_walkers() const noexcept override { return inner_.num_walkers(); }
  std::size_t num_params() const noexcept override { return inner_.num_params(); }
  bool is_complex() const noexcept override { return inner_.is_complex(); }

  void eval_log_psi(const double* theta, double* re, double* im) const override { inner_.eval_log_psi(theta, re, im); }
  void eval_d2_log_psi(const double* theta, const double* v1, const double* v2, double* re, double* im) const override {
    inner_.eval_d2_log_psi(theta, v1, v2, re, im);
  }
  bool eval_full_batch_d2_vjp(const double* theta,
                              const double* v1,
                              const double* v2,
                              double clip_mad,
                              double* g_geo_out) const override {
    if (vjp_inner_) {
      return vjp_inner_->eval_full_batch_d2_vjp(theta, v1, v2, clip_mad, g_geo_out);
    }
    return inner_.eval_full_batch_d2_vjp(theta, v1, v2, clip_mad, g_geo_out);
  }
  void eval_d3_curve_log_psi(const double* theta,
                             const double* d1,
                             const double* d2,
                             double* re,
                             double* im) const override {
    inner_.eval_d3_curve_log_psi(theta, d1, d2, re, im);
  }
  void eval_weighted_hvp(const double* theta,
                         const double* d1,
                         const double* ar,
                         const double* ai,
                         double* out) const override {
    inner_.eval_weighted_hvp(theta, d1, ar, ai, out);
  }

 private:
  core::Tensor<double> sub_positions_;
  std::vector<double> sub_log_psi0_;
  WavefunctionCurveEvaluator inner_;
  std::unique_ptr<WavefunctionCurveEvaluator> vjp_inner_;
};

/// Reconstruct subsample gradient `g_sub` from `O_sub` (`[r, P]`) and full-batch clipped local energies
/// so `disjoint_grad = (B * g_all - r * g_sub) / (B - r)` — wait: check exact `kspring.py:678-715`!
/// In `kspring.py`, `g_sub_sum = sum_{i in sub} w_i * O_i` where `g_sub` is the subsample MEAN `(1/r) sum_{i in sub}`,
/// or `B * g_all - r * g_sub_mean`! Wait: let's check `kspring.py` exact equation:
/// `g_all = (1/B) sum_{i=1}^B (E_clip_i - E_bar) O_i`, and `sum_{i in sub} (E_clip_i - E_bar) O_i = r * g_sub_mean`,
/// so `(1 / (B - r)) * sum_{i not in sub} (E_clip_i - E_bar) O_i = (B * g_all - r * g_sub_mean) / (B - r)`!
/// Let's compute `sum_{i in sub} (E_clip_i - E_bar) O_i` directly as `g_sub_sum`, then
/// `g_disjoint = (B * g_all - g_sub_sum) / (B - r)`! That is 100% exact!
void compute_disjoint_gradient(const double* grad_all,
                               core::ConstMatrixView O_sub_re,
                               core::ConstMatrixView O_sub_im,
                               bool is_complex,
                               std::size_t B_tot,
                               const LocalEnergyClipResult& full_clip,
                               const std::size_t* sub_indices,
                               bool center_at_clipped,
                               std::vector<double>& grad_out) {
  const std::size_t r = O_sub_re.rows();
  const std::size_t P = O_sub_re.cols();
  grad_out.assign(grad_all, grad_all + P);
  if (r == 0 || r >= B_tot || sub_indices == nullptr)
    return;

  const bool has_weights = (full_clip.weights.size() == B_tot);
  const double inv_b = 1.0 / static_cast<double>(B_tot);
  const double ref_re = center_at_clipped ? full_clip.clipped_mean_re : full_clip.mean_re;
  std::vector<double> w_re(r, 0.0);
  double p_sub = 0.0;
  for (std::size_t i = 0; i < r; ++i) {
    const std::size_t idx = sub_indices[i];
    const double pw = has_weights ? full_clip.weights[idx] : inv_b;
    p_sub += pw;
    w_re[i] = (is_complex ? 2.0 : 1.0) * pw * (full_clip.clipped_re[idx] - ref_re);
  }
  const double p_comp = 1.0 - p_sub;
  if (!(p_comp > 1.0e-12))
    return;

  std::vector<double> g_sub_sum(P, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, O_sub_re, w_re.data(), g_sub_sum.data(), 1.0, 0.0);
  if (is_complex && !O_sub_im.empty()) {
    std::vector<double> w_im(r, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
      const std::size_t idx = sub_indices[i];
      const double pw = has_weights ? full_clip.weights[idx] : inv_b;
      w_im[i] = 2.0 * pw * full_clip.clipped_im[idx];
    }
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_sub_im, w_im.data(), g_sub_sum.data(), 1.0, 1.0);
  }

  const double inv_comp = 1.0 / p_comp;
  for (std::size_t j = 0; j < P; ++j) {
    grad_out[j] = (grad_all[j] - g_sub_sum[j]) * inv_comp;
  }
}

void project_nullspace_orthogonal(core::ConstMatrixView O_bar_r, const double* w_wd, std::vector<double>& v_wd_out) {
  const std::size_t m = O_bar_r.rows();
  const std::size_t P = O_bar_r.cols();
  v_wd_out.assign(w_wd, w_wd + P);
  if (m == 0 || P == 0)
    return;

  core::linalg::ScopedBlasSingleThread blas_guard;
  core::Tensor<double> G_raw({m, m}, false);
  core::linalg::gemm(O_bar_r, O_bar_r, G_raw.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kNoTrans,
                     core::linalg::Transpose::kTrans);
  std::vector<double> evals(m, 0.0);
  core::Tensor<double> V({m, m}, false);
  if (core::linalg::eigh_symmetric(G_raw.matrix_view(), evals.data(), V.matrix_view()) != 0) {
    return;
  }
  const double max_eig = evals.empty() ? 0.0 : std::max(evals.back(), 0.0);
  const double tol = std::max(1.0e-12 * max_eig, 1.0e-24);

  std::vector<double> ow(m, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_bar_r, w_wd, ow.data(), 1.0, 0.0);
  std::vector<double> v_ow(m, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, V.matrix_view(), ow.data(), v_ow.data(), 1.0, 0.0);
  for (std::size_t k = 0; k < m; ++k) {
    v_ow[k] = (evals[k] > tol) ? (v_ow[k] / evals[k]) : 0.0;
  }
  std::vector<double> c(m, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, V.matrix_view(), v_ow.data(), c.data(), 1.0, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, O_bar_r, c.data(), v_wd_out.data(), -1.0, 1.0);
}

}  // namespace

// =============================================================================
// 0. Polymorphic Optimizer Base Defaults
// =============================================================================

OptimizerStepStats Optimizer::apply_gradient(double*, const double*, std::size_t, std::size_t, double, double) {
  throw std::logic_error(std::string(name()) + "::apply_gradient is not supported (uses wavefunction)");
}

OptimizerStepStats Optimizer::step_wavefunction_with(Wavefunction&,
                                                     core::ConstMatrixView,
                                                     const double*,
                                                     const double*,
                                                     const OptimizerWavefunctionContext&) {
  throw std::logic_error(std::string(name()) + "::step_wavefunction_with is not supported");
}

// =============================================================================
// 1. AdamOptimizer & LambOptimizer
// =============================================================================

OptimizerStepStats AdamOptimizer::step(double* params_inout,
                                       const double* grad,
                                       std::size_t num_params,
                                       double loss_re,
                                       double variance) {
  if (state_.mu.size() != num_params) {
    state_.init(num_params);
  }

  const std::int64_t t = state_.step;
  const double lr_t = cfg_.lr.eval(t);  // `scale_by_schedule` evaluates at 0-indexed `t`
  const double count_inc = static_cast<double>(t + 1);
  const double bc1 = 1.0 - std::pow(cfg_.b1, count_inc);
  const double bc2 = 1.0 - std::pow(cfg_.b2, count_inc);
  const double one_m_b1 = 1.0 - cfg_.b1;
  const double one_m_b2 = 1.0 - cfg_.b2;

  double step_sq = 0.0;
  for (std::size_t j = 0; j < num_params; ++j) {
    const double gj = grad[j];
    state_.mu[j] = cfg_.b1 * state_.mu[j] + one_m_b1 * gj;
    state_.nu[j] = cfg_.b2 * state_.nu[j] + one_m_b2 * gj * gj;

    const double mu_hat = state_.mu[j] / bc1;
    const double nu_hat = state_.nu[j] / bc2;
    const double upd = -lr_t * (mu_hat / (std::sqrt(nu_hat + cfg_.eps_root) + cfg_.eps));
    params_inout[j] += upd;
    step_sq += upd * upd;
  }

  OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.step_norm = std::sqrt(step_sq);

  ++state_.step;
  return st;
}

OptimizerStepStats LambOptimizer::step(double* params_inout,
                                       const double* grad,
                                       std::size_t num_params,
                                       double loss_re,
                                       double variance) {
  if (state_.mu.size() != num_params) {
    state_.init(num_params);
  }

  const std::int64_t t = state_.step;
  const double lr_t = cfg_.lr.eval(t);

  // 1. `optax.clip_by_global_norm(1.0)`
  const double g_norm = core::linalg::nrm2(num_params, grad);
  const double g_clip_scale =
      (cfg_.global_grad_clip > 0.0 && g_norm > cfg_.global_grad_clip) ? (cfg_.global_grad_clip / g_norm) : 1.0;

  // 2. `optax.scale_by_adam(b1=0.9, b2=0.999, eps=1e-7)`
  const double count_inc = static_cast<double>(t + 1);
  const double bc1 = 1.0 - std::pow(cfg_.b1, count_inc);
  const double bc2 = 1.0 - std::pow(cfg_.b2, count_inc);
  const double one_m_b1 = 1.0 - cfg_.b1;
  const double one_m_b2 = 1.0 - cfg_.b2;

  std::vector<double> u(num_params, 0.0);
  for (std::size_t j = 0; j < num_params; ++j) {
    const double gj = g_clip_scale * grad[j];
    state_.mu[j] = cfg_.b1 * state_.mu[j] + one_m_b1 * gj;
    state_.nu[j] = cfg_.b2 * state_.nu[j] + one_m_b2 * gj * gj;
    const double mu_hat = state_.mu[j] / bc1;
    const double nu_hat = state_.nu[j] / bc2;
    u[j] = mu_hat / (std::sqrt(nu_hat) + cfg_.eps);
  }

  // 3. `optax.scale_by_trust_ratio()` per leaf
  auto apply_leaf = [&](std::size_t off, std::size_t len) {
    if (len == 0 || off + len > num_params)
      return;
    const double p_norm = core::linalg::nrm2(len, params_inout + off);
    const double u_norm = core::linalg::nrm2(len, u.data() + off);
    const double ratio = (p_norm == 0.0 || u_norm == 0.0) ? 1.0 : (p_norm / u_norm);
    core::linalg::scal(len, ratio, u.data() + off);
  };

  if (blocks_.empty()) {
    apply_leaf(0, num_params);
  } else {
    std::vector<bool> touched(num_params, false);
    for (const auto& blk : blocks_) {
      if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
        const std::size_t w_sz = blk.in_dim * blk.out_dim;
        apply_leaf(blk.offset, w_sz);
        apply_leaf(blk.bias_offset, blk.out_dim);
        for (std::size_t j = 0; j < w_sz && blk.offset + j < num_params; ++j)
          touched[blk.offset + j] = true;
        for (std::size_t j = 0; j < blk.out_dim && blk.bias_offset + j < num_params; ++j)
          touched[blk.bias_offset + j] = true;
      } else {
        apply_leaf(blk.offset, blk.size);
        for (std::size_t j = 0; j < blk.size && blk.offset + j < num_params; ++j)
          touched[blk.offset + j] = true;
      }
    }
    // Any uncovered tail slice:
    std::size_t idx = 0;
    while (idx < num_params) {
      if (touched[idx]) {
        ++idx;
        continue;
      }
      std::size_t start = idx;
      while (idx < num_params && !touched[idx])
        ++idx;
      apply_leaf(start, idx - start);
    }
  }

  double step_sq = 0.0;
  for (std::size_t j = 0; j < num_params; ++j) {
    const double upd = -lr_t * u[j];
    params_inout[j] += upd;
    step_sq += upd * upd;
  }

  OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = lr_t;
  st.trust_scale = g_clip_scale;
  st.step_norm = std::sqrt(step_sq);

  ++state_.step;
  return st;
}

// =============================================================================
// 3. SpringOptimizer (`spring.py`)
// =============================================================================

SpringOptimizer::SpringOptimizer(SpringConfig cfg, std::vector<ParamBlockMeta> blocks)
    : cfg_(cfg), blocks_(std::move(blocks)) {
  if (cfg_.gram.mode == GramMode::Nystrom && cfg_.rnc.order > 1) {
    throw std::invalid_argument("SpringOptimizer: GramMode::Nystrom cannot be combined with rnc.order > 1");
  }
  if (cfg_.rnc.order < 1 || cfg_.rnc.order > 3) {
    throw std::invalid_argument("SpringOptimizer: rnc.order must be 1, 2, or 3");
  }
}

void SpringOptimizer::init(std::size_t num_params, const double* init_params) {
  wd_mask_ = build_weight_decay_mask(blocks_, num_params);
  state_.init(num_params, init_params, cfg_.weight_decay_mode == WeightDecayMode::NullspaceAnchor);
}

OptimizerStepStats SpringOptimizer::step(double* params_inout,
                                         const WalkerScoreProvider& score_provider,
                                         const double* local_energy_re,
                                         const double* local_energy_im,
                                         const double* walker_weights,
                                         const RncCurveEvaluator* rnc_evaluator,
                                         core::PCG64* rng,
                                         GramWorkspace* workspace_out) {
  const std::size_t P = score_provider.num_params();
  const std::size_t B = score_provider.num_walkers();
  const bool cmplx = score_provider.is_complex();

  if (state_.phi.size() != P) {
    init(P, params_inout);
  }

  const std::int64_t t = state_.step;
  const double lr_t = cfg_.lr.eval(t);
  const double eff_lr = lr_t * cfg_.step_scale;
  const double mu_t = cfg_.momentum.eval(t);

  LocalEnergyClipResult clip =
      clip_and_center_local_energies(local_energy_re, local_energy_im, B, cmplx, cfg_.clip_local_energy,
                                     cfg_.clip_from_median, cfg_.center_at_clipped_energy, walker_weights);

  // Backup EMA & adaptive damping state in case of NaN rollback (reusing persistent capacity):
  ema_backup_buf_.assign(state_.diag_fisher_ema.begin(), state_.diag_fisher_ema.end());
  const AdaptiveVarState adaptive_var_backup = state_.adaptive_var;

  GramWorkspace& ws = (workspace_out != nullptr) ? *workspace_out : workspace_cache_;
  solve_spring_gram_into(score_provider, clip.eps_bar.data(), clip.weights.data(), state_.phi.data(),
                         state_.diag_fisher_ema.data(), t, mu_t, cfg_.precond, cfg_.damping, clip.variance, cfg_.gram,
                         ws, blocks_.empty() ? nullptr : &blocks_, rng, nullptr, &state_.adaptive_var);

  const TrustRegionResult tr = compute_trust_region_scale(eff_lr, cfg_.norm_constraint, cfg_.trust_region_metric,
                                                          ws.fs_norm_sq, ws.precond_norm_sq, ws.phi_norm_sq);

  const double scale_1 = -eff_lr * tr.trust_scale;
  delta1_buf_.resize(P);
  for (std::size_t j = 0; j < P; ++j) {
    delta1_buf_[j] = scale_1 * ws.phi[j];
  }

  delta_theta_buf_.resize(P);
  RncDiagnostics rnc_diag{};
  if (cfg_.rnc.order > 1 && rnc_evaluator != nullptr && t >= cfg_.rnc.warmup_steps) {
    o_bar_delta1_buf_.resize(ws.m_total);
    for (std::size_t i = 0; i < ws.m_total; ++i) {
      o_bar_delta1_buf_[i] = scale_1 * ws.o_bar_phi[i];
    }
    rnc_diag = compute_rnc_spring_step(cfg_.rnc, t, params_inout, delta1_buf_.data(), o_bar_delta1_buf_.data(), ws,
                                       rnc_evaluator, delta_theta_buf_.data());
  } else {
    std::memcpy(delta_theta_buf_.data(), delta1_buf_.data(), P * sizeof(double));
  }

  // Momentum write-back (`constrain_momentum` + RNC `alpha < 1` attenuation):
  const double mom_scale = cfg_.constrain_momentum ? (tr.trust_scale * rnc_diag.step_fraction) : 1.0;
  phi_next_buf_.resize(P);
  for (std::size_t j = 0; j < P; ++j) {
    phi_next_buf_[j] = mom_scale * ws.phi[j];
  }

  // Decoupled / Nullspace Weight Decay (strictly outside carried momentum `phi_next`!):
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != WeightDecayMode::None) {
    compute_raw_wd_target(cfg_.weight_decay_mode, params_inout, wd_mask_, state_.anchor_params, blocks_, P, w_wd_buf_);
    v_wd_buf_.assign(P, 0.0);
    if (cfg_.weight_decay_mode == WeightDecayMode::Decoupled) {
      std::memcpy(v_wd_buf_.data(), w_wd_buf_.data(), P * sizeof(double));
    } else {
      ws.project_nullspace(w_wd_buf_.data(), v_wd_buf_.data());
    }
    const double wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::linalg::axpy(P, -wd_coeff, v_wd_buf_.data(), delta_theta_buf_.data());
  }

  // NaN Rollback Guard (`spring.py:740-760`):
  const bool finite_ok = std::isfinite(clip.mean_re) && (!cmplx || std::isfinite(clip.mean_im)) &&
                         all_finite(delta_theta_buf_.data(), P) && all_finite(phi_next_buf_.data(), P);

  OptimizerStepStats stats;
  stats.step = t;
  stats.loss_re = clip.mean_re;
  stats.loss_im = clip.mean_im;
  stats.variance = clip.variance;
  stats.learning_rate = eff_lr;
  stats.damping = ws.damping;
  stats.momentum = mu_t;
  stats.trust_scale = tr.trust_scale;
  stats.norm_constraint = cfg_.norm_constraint;
  stats.step_norm = tr.step_norm;
  stats.fs_norm_sq = ws.fs_norm_sq;
  stats.precond_norm_sq = ws.precond_norm_sq;
  stats.phi_norm_sq = ws.phi_norm_sq;
  stats.gram_trace_mean = ws.gram_trace_mean;
  stats.gauge_alpha_norm_sq = ws.gauge_alpha_norm_sq;
  stats.rnc = rnc_diag;

  if (finite_ok) {
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::linalg::axpy(P, 1.0, delta_theta_buf_.data(), params_inout);
    std::memcpy(state_.phi.data(), phi_next_buf_.data(), P * sizeof(double));
  } else {
    std::memcpy(state_.diag_fisher_ema.data(), ema_backup_buf_.data(), P * sizeof(double));
    state_.adaptive_var = adaptive_var_backup;
    stats.nan_rolled_back = true;
  }

  ++state_.step;
  return stats;
}

OptimizerStepStats SpringOptimizer::step_wavefunction(Wavefunction& wf,
                                                      core::ConstMatrixView positions,
                                                      const double* local_energy_re,
                                                      const double* local_energy_im,
                                                      const double* walker_weights,
                                                      core::PCG64* rng,
                                                      int num_threads) {
  const std::size_t P = wf.num_params();
  if (blocks_.empty()) {
    blocks_ = wf.param_blocks();
  }
  theta_buf_.resize(P);
  wf.get_params(theta_buf_.data());
  if (state_.phi.size() != P) {
    init(P, theta_buf_.data());
  }

  WavefunctionScoreProvider score_prov(wf, positions, 0, static_cast<std::uint64_t>(state_.step), num_threads);
  std::unique_ptr<WavefunctionCurveEvaluator> curve_eval;
  if (cfg_.rnc.order > 1) {
    curve_eval = std::make_unique<WavefunctionCurveEvaluator>(wf, positions, num_threads);
  }

  OptimizerStepStats st = step(theta_buf_.data(), score_prov, local_energy_re, local_energy_im, walker_weights,
                               curve_eval.get(), rng, nullptr);
  wf.set_params(theta_buf_.data());
  return st;
}

// =============================================================================
// 4. KSpringOptimizer (`kspring.py`)
// =============================================================================

KSpringOptimizer::KSpringOptimizer(KSpringConfig cfg,
                                   const std::vector<ParamBlockMeta>& blocks,
                                   std::size_t num_params,
                                   const double* init_params)
    : cfg_(cfg), estimator_(blocks, num_params), wd_mask_(build_weight_decay_mask(blocks, num_params)) {
  state_.step = 0;
  state_.velocity.assign(num_params, 0.0);
  if (cfg_.weight_decay_mode == WeightDecayMode::NullspaceAnchor && init_params != nullptr) {
    state_.anchor_params.assign(init_params, init_params + num_params);
  }
}

OptimizerStepStats KSpringOptimizer::step_from_subsample(double* params_inout,
                                                         const double* grad_all,
                                                         core::ConstMatrixView O_sub_re,
                                                         core::ConstMatrixView O_sub_im,
                                                         std::size_t full_batch_walkers,
                                                         bool kfac_stats_accumulated,
                                                         double loss_re,
                                                         double variance,
                                                         const LocalEnergyClipResult* full_clip,
                                                         const std::size_t* sub_indices,
                                                         const RncCurveEvaluator* sub_rnc_eval) {
  const std::size_t P = estimator_.num_params();
  const std::size_t r = O_sub_re.rows();
  const bool cmplx = !O_sub_im.empty();
  const std::size_t m_tot = r * (cmplx ? 2 : 1);

  const std::int64_t t = state_.step;
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale;
  const double alpha_t = cfg_.alpha.eval(t);
  const double one_m_alpha = 1.0 - alpha_t;
  const double c_t = one_m_alpha / alpha_t;
  const double lam_t = compute_damping(cfg_.damping, t, 0.0, variance, &state_.adaptive_var);
  const double id_weight = lam_t + cfg_.l2_reg;

  if (kfac_stats_accumulated && full_batch_walkers > 0 &&
      (!estimator_.inverses_ready() || (t % std::max(cfg_.cov_update_every, 1) == 0))) {
    estimator_.finalize_batch_and_update_ema(full_batch_walkers, cfg_.cov_ema_decay);
  }
  if (!estimator_.inverses_ready() || t == 0 || (t % std::max(cfg_.invert_every, 1) == 0)) {
    estimator_.update_inverses(id_weight);
  }

  // Center subsample Jacobian `O_bar_r` (`[m_tot, P]`) and mean score `M_r`:
  std::vector<double> mu_re(P, 0.0), mu_im(cmplx ? P : 0, 0.0);
  const double inv_r = 1.0 / static_cast<double>(std::max<std::size_t>(r, 1));
  const double inv_sqrt_r = std::sqrt(inv_r);
  for (std::size_t i = 0; i < r; ++i) {
    core::linalg::axpy(P, inv_r, O_sub_re.row_ptr(i), mu_re.data());
    if (cmplx)
      core::linalg::axpy(P, inv_r, O_sub_im.row_ptr(i), mu_im.data());
  }

  core::Tensor<double> O_bar_r({m_tot, P}, false);
  for (std::size_t i = 0; i < r; ++i) {
    const double* sr = O_sub_re.row_ptr(i);
    double* dr = O_bar_r.matrix_view().row_ptr(i);
    for (std::size_t j = 0; j < P; ++j)
      dr[j] = inv_sqrt_r * (sr[j] - mu_re[j]);
    if (cmplx) {
      const double* si = O_sub_im.row_ptr(i);
      double* di = O_bar_r.matrix_view().row_ptr(r + i);
      for (std::size_t j = 0; j < P; ++j)
        di[j] = inv_sqrt_r * (si[j] - mu_im[j]);
    }
  }

  // Optional zero-extra-pass `disjoint_grad`:
  std::vector<double> g_eff(grad_all, grad_all + P);
  if (cfg_.disjoint_grad && full_clip != nullptr && sub_indices != nullptr && r < full_batch_walkers) {
    compute_disjoint_gradient(grad_all, O_sub_re, O_sub_im, cmplx, full_batch_walkers, *full_clip, sub_indices,
                              cfg_.center_at_clipped_energy, g_eff);
  }
  if (cmplx) {
    // Halve complex `evaluate_loss` gradient to match single-covariant `O^T O` QGT scaling:
    core::linalg::scal(P, 0.5, g_eff.data());
  }

  // Exact `m_tot x m_tot` Woodbury solve:
  // `Z_r = K_t^{-1} O_bar_r^T` (`[m_tot, P]`), `G_K = O_bar_r * Z_r^T` (`[m_tot, m_tot]`):
  core::Tensor<double> Z_r({m_tot, P}, false);
  estimator_.apply_inverse_batch(O_bar_r.matrix_view(), Z_r.matrix_view());

  core::linalg::ScopedBlasSingleThread blas_guard;
  core::Tensor<double> G_K({m_tot, m_tot}, false);
  core::linalg::gemm(O_bar_r.matrix_view(), Z_r.matrix_view(), G_K.matrix_view(), 1.0, 0.0,
                     core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);

  SpdFactor ak_factor = factor_spd_system(G_K.matrix_view(), c_t, cfg_.solver);

  auto apply_feff0_inv = [&](const double* rhs_p, double* sol_p) {
    std::vector<double> p_kfac(P, 0.0);
    estimator_.apply_inverse(rhs_p, p_kfac.data());
    std::vector<double> ob_pk(m_tot, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_bar_r.matrix_view(), p_kfac.data(), ob_pk.data(), 1.0, 0.0);
    std::vector<double> y(m_tot, 0.0);
    solve_from_factor(ak_factor, ob_pk.data(), y.data());
    std::vector<double> zt_y(P, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kTrans, Z_r.matrix_view(), y.data(), zt_y.data(), 1.0, 0.0);
    const double inv_oma = 1.0 / one_m_alpha;
    for (std::size_t j = 0; j < P; ++j) {
      sol_p[j] = inv_oma * (p_kfac[j] - zt_y[j]);
    }
  };

  std::vector<double> d1(P, 0.0);
  apply_feff0_inv(g_eff.data(), d1.data());

  // Optional rank-1/2 SMW gauge lock on `F_eff = F_eff0 + gamma M_r M_r^T`:
  std::vector<double> q_m_re, q_m_im;
  double gauge_c00 = 1.0, gauge_c01 = 0.0, gauge_c11 = 1.0;
  const double gamma = cfg_.mean_score_weight;
  if (gamma > 0.0) {
    q_m_re.resize(P, 0.0);
    apply_feff0_inv(mu_re.data(), q_m_re.data());
    if (!cmplx) {
      gauge_c00 = std::max((1.0 / gamma) + core::linalg::dot(P, mu_re.data(), q_m_re.data()), 1.0e-30);
      const double a0 = core::linalg::dot(P, mu_re.data(), d1.data()) / gauge_c00;
      core::linalg::axpy(P, -a0, q_m_re.data(), d1.data());
    } else {
      q_m_im.resize(P, 0.0);
      apply_feff0_inv(mu_im.data(), q_m_im.data());
      gauge_c00 = (1.0 / gamma) + core::linalg::dot(P, mu_re.data(), q_m_re.data());
      gauge_c01 = core::linalg::dot(P, mu_re.data(), q_m_im.data());
      gauge_c11 = (1.0 / gamma) + core::linalg::dot(P, mu_im.data(), q_m_im.data());
      const double det = std::max(gauge_c00 * gauge_c11 - gauge_c01 * gauge_c01, 1.0e-60);
      const double r0 = core::linalg::dot(P, mu_re.data(), d1.data());
      const double r1 = core::linalg::dot(P, mu_im.data(), d1.data());
      const double a0 = (gauge_c11 * r0 - gauge_c01 * r1) / det;
      const double a1 = (-gauge_c01 * r0 + gauge_c00 * r1) / det;
      core::linalg::axpy(P, -a0, q_m_re.data(), d1.data());
      core::linalg::axpy(P, -a1, q_m_im.data(), d1.data());
    }
  }

  // Heavy-ball velocity update `v_t = mu * v_{t-1} + d_1`:
  std::vector<double> v_t(P, 0.0);
  for (std::size_t j = 0; j < P; ++j) {
    v_t[j] = cfg_.momentum * state_.velocity[j] + d1[j];
  }

  std::vector<double> ob_vt(m_tot, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_bar_r.matrix_view(), v_t.data(), ob_vt.data(), 1.0, 0.0);
  const double fs_sq = core::linalg::dot(m_tot, ob_vt.data(), ob_vt.data());
  const double param_sq = core::linalg::dot(P, v_t.data(), v_t.data());

  double feff_sq = fs_sq;
  if (cfg_.trust_region_metric == TrustRegionMetric::Feff) {
    std::vector<double> kt_vt(P, 0.0);
    estimator_.apply_damped_forward(v_t.data(), kt_vt.data(), id_weight);
    const double k_quad = std::max(core::linalg::dot(P, v_t.data(), kt_vt.data()), 0.0);
    double g_quad = 0.0;
    if (gamma > 0.0) {
      const double mr0 = core::linalg::dot(P, mu_re.data(), v_t.data());
      g_quad += gamma * mr0 * mr0;
      if (cmplx) {
        const double mr1 = core::linalg::dot(P, mu_im.data(), v_t.data());
        g_quad += gamma * mr1 * mr1;
      }
    }
    feff_sq = one_m_alpha * k_quad + alpha_t * fs_sq + g_quad;
  }

  const TrustRegionResult tr =
      compute_trust_region_scale(eff_lr, cfg_.norm_constraint, cfg_.trust_region_metric, fs_sq, feff_sq, param_sq);

  const double s1 = -eff_lr * tr.trust_scale;
  std::vector<double> delta1(P, 0.0);
  for (std::size_t j = 0; j < P; ++j)
    delta1[j] = s1 * v_t[j];

  // Zero-extra-Cholesky RNC K=2 on subsample (`kspring.py:965-1035`):
  std::vector<double> delta_theta = delta1;
  RncDiagnostics rnc_diag{};
  if (cfg_.rnc.order >= 2 && sub_rnc_eval != nullptr && t >= cfg_.rnc.warmup_steps && tr.step_norm > 1.0e-30) {
    std::vector<double> f2_re(r, 0.0), f2_im(cmplx ? r : 0, 0.0);
    sub_rnc_eval->eval_d2_log_psi(params_inout, delta1.data(), delta1.data(), f2_re.data(),
                                  cmplx ? f2_im.data() : nullptr);
    double f2_m_re = 0.0, f2_m_im = 0.0;
    for (std::size_t i = 0; i < r; ++i)
      f2_m_re += inv_r * f2_re[i];
    if (cmplx) {
      for (std::size_t i = 0; i < r; ++i)
        f2_m_im += inv_r * f2_im[i];
    }

    std::vector<double> F2_bar(m_tot, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
      F2_bar[i] = inv_sqrt_r * (f2_re[i] - f2_m_re);
      if (cmplx)
        F2_bar[r + i] = inv_sqrt_r * (f2_im[i] - f2_m_im);
    }

    // `c_2 = (G_K + c_t I)^{-1} F2_bar`, `delta2_raw = -Z_r^T c_2`!
    std::vector<double> c2_vec(m_tot, 0.0);
    solve_from_factor(ak_factor, F2_bar.data(), c2_vec.data());

    std::vector<double> d2_raw(P, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kTrans, Z_r.matrix_view(), c2_vec.data(), d2_raw.data(), -1.0, 0.0);

    // Optional SMW gauge-lock adjustment on `d2_raw` when `mean_score_weight > 0`:
    double d2_feff_norm = 0.0;
    if (gamma > 0.0) {
      if (!cmplx) {
        const double b0 = core::linalg::dot(P, mu_re.data(), d2_raw.data()) + f2_m_re;
        const double a0 = b0 / gauge_c00;
        core::linalg::axpy(P, -a0, q_m_re.data(), d2_raw.data());
      } else {
        const double r0 = core::linalg::dot(P, mu_re.data(), d2_raw.data()) + f2_m_re;
        const double r1 = core::linalg::dot(P, mu_im.data(), d2_raw.data()) + f2_m_im;
        const double det = std::max(gauge_c00 * gauge_c11 - gauge_c01 * gauge_c01, 1.0e-60);
        const double a0 = (gauge_c11 * r0 - gauge_c01 * r1) / det;
        const double a1 = (-gauge_c01 * r0 + gauge_c00 * r1) / det;
        core::linalg::axpy(P, -a0, q_m_re.data(), d2_raw.data());
        core::linalg::axpy(P, -a1, q_m_im.data(), d2_raw.data());
      }
      // Exact `F_eff` norm with gauge term: `(1-a) d2^T K d2 + a ||O_bar d2||^2 + gamma ||M^T d2||^2`
      std::vector<double> kt_d2(P, 0.0);
      estimator_.apply_damped_forward(d2_raw.data(), kt_d2.data(), id_weight);
      const double k_q = std::max(core::linalg::dot(P, d2_raw.data(), kt_d2.data()), 0.0);
      std::vector<double> ob_d2(m_tot, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_bar_r.matrix_view(), d2_raw.data(), ob_d2.data(), 1.0,
                         0.0);
      const double fs_q = core::linalg::dot(m_tot, ob_d2.data(), ob_d2.data());
      double g_q = 0.0;
      const double m0 = core::linalg::dot(P, mu_re.data(), d2_raw.data());
      g_q += gamma * m0 * m0;
      if (cmplx) {
        const double m1 = core::linalg::dot(P, mu_im.data(), d2_raw.data());
        g_q += gamma * m1 * m1;
      }
      d2_feff_norm = std::sqrt(std::max(one_m_alpha * k_q + alpha_t * fs_q + g_q, 0.0));
    } else {
      // Cancellation-free `O(r^2)` norm `||d2_raw||_{F_eff0}^2 = alpha_t * (||G_K c_2||^2 + c_t * max(c_2^T G_K c_2,
      // 0))`!
      std::vector<double> gk_c2(m_tot, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, G_K.matrix_view(), c2_vec.data(), gk_c2.data(), 1.0, 0.0);
      const double gk_norm_sq = core::linalg::dot(m_tot, gk_c2.data(), gk_c2.data());
      const double c2_gk_c2 = std::max(core::linalg::dot(m_tot, c2_vec.data(), gk_c2.data()), 0.0);
      d2_feff_norm = std::sqrt(std::max(alpha_t * (gk_norm_sq + c_t * c2_gk_c2), 0.0));
    }

    const double scale_d2 =
        std::min(1.0, (cfg_.rnc.max_accel_ratio * tr.step_norm) / std::max(0.5 * d2_feff_norm, 1.0e-30));
    std::vector<double> delta2(P, 0.0);
    for (std::size_t j = 0; j < P; ++j)
      delta2[j] = scale_d2 * d2_raw[j];

    rnc_diag.accel_scale = scale_d2;
    rnc_diag.d2_norm_sq = (scale_d2 * d2_feff_norm) * (scale_d2 * d2_feff_norm);

    std::vector<double> sub_weights(r, inv_r);
    std::vector<double> ob_d1(m_tot, 0.0);
    for (std::size_t i = 0; i < m_tot; ++i)
      ob_d1[i] = s1 * ob_vt[i];
    curve_search_backtrack(*sub_rnc_eval, params_inout, nullptr, nullptr, sub_weights.data(), delta1.data(),
                           delta2.data(), nullptr, ob_d1.data(), cfg_.rnc, delta_theta.data(), rnc_diag);
  }

  const double v_scale = cfg_.constrain_momentum ? (tr.trust_scale * rnc_diag.step_fraction) : 1.0;
  for (std::size_t j = 0; j < P; ++j) {
    state_.velocity[j] = v_scale * v_t[j];
  }

  // Optional weight decay:
  if (cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != WeightDecayMode::None) {
    std::vector<double> w_wd;
    compute_raw_wd_target(cfg_.weight_decay_mode, params_inout, wd_mask_, state_.anchor_params, estimator_.blocks(), P,
                          w_wd);
    const double wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    if (cfg_.weight_decay_mode == WeightDecayMode::Decoupled) {
      core::linalg::axpy(P, -wd_coeff, w_wd.data(), delta_theta.data());
    } else {
      std::vector<double> v_wd;
      project_nullspace_orthogonal(O_bar_r.matrix_view(), w_wd.data(), v_wd);
      core::linalg::axpy(P, -wd_coeff, v_wd.data(), delta_theta.data());
    }
  }

  if (all_finite(delta_theta.data(), P)) {
    core::linalg::axpy(P, 1.0, delta_theta.data(), params_inout);
  }

  OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = variance;
  st.learning_rate = eff_lr;
  st.damping = lam_t;
  st.momentum = cfg_.momentum;
  st.alpha = alpha_t;
  st.trust_scale = tr.trust_scale;
  st.norm_constraint = cfg_.norm_constraint;
  st.step_norm = tr.step_norm;
  st.fs_norm_sq = fs_sq;
  st.precond_norm_sq = feff_sq;
  st.phi_norm_sq = param_sq;
  st.rnc = rnc_diag;

  ++state_.step;
  return st;
}

OptimizerStepStats KSpringOptimizer::step_wavefunction(Wavefunction& wf,
                                                       core::ConstMatrixView positions,
                                                       const double* local_energy_re,
                                                       const double* local_energy_im,
                                                       int num_threads,
                                                       const double* smc_weights) {
  const std::size_t B = positions.rows();
  const std::size_t P = wf.num_params();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf.system().ndim);
  const bool cmplx = wf.is_complex();

  LocalEnergyClipResult clip =
      clip_and_center_local_energies(local_energy_re, local_energy_im, B, cmplx, cfg_.clip_local_energy,
                                     cfg_.clip_from_median, cfg_.center_at_clipped_energy, smc_weights);

  const bool update_cov = !estimator_.inverses_ready() || (state_.step % std::max(cfg_.cov_update_every, 1) == 0);
  if (update_cov)
    estimator_.begin_batch();

  const int nthreads = num_threads > 0 ? num_threads : core::max_threads();
  const std::size_t nt = static_cast<std::size_t>(std::max(nthreads, 1));
  if (update_cov && nt > 1 && B > 1) {
    if (thread_accs_.size() < nt) {
      const std::size_t old_sz = thread_accs_.size();
      thread_accs_.resize(nt);
      for (std::size_t t = old_sz; t < nt; ++t)
        thread_accs_[t].init(estimator_.blocks(), P);
    }
    for (std::size_t t = 0; t < nt; ++t)
      thread_accs_[t].begin_batch();
  }

  O_re_buf_.resize({B, P}, false);
  if (cmplx)
    O_im_buf_.resize({B, P}, false);

  core::parallel_for_walkers(
      B, 0, static_cast<std::uint64_t>(state_.step),
      [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
        core::ConstMatrixView R_w(positions.row_ptr(w), ne, nd);
        KfacBlockAccumulator* sink = nullptr;
        if (update_cov) {
          sink = (nt <= 1 || B <= 1)
                     ? static_cast<KfacBlockAccumulator*>(&estimator_)
                     : static_cast<KfacBlockAccumulator*>(&thread_accs_[static_cast<std::size_t>(core::thread_id())]);
        }
        wf.eval_param_grad(R_w, O_re_buf_.matrix_view().row_ptr(w),
                           cmplx ? O_im_buf_.matrix_view().row_ptr(w) : nullptr, arena, sink);
      },
      core::global_arena_pool(), nthreads, core::WalkerSchedule::kStatic);

  if (update_cov && nt > 1 && B > 1) {
    for (std::size_t t = 0; t < nt; ++t)
      estimator_.merge_batch_from(thread_accs_[t]);
  }

  // Full-batch `evaluate_loss` gradient:
  std::vector<double> grad_all(P, 0.0);
  const double ref_re = cfg_.center_at_clipped_energy ? clip.clipped_mean_re : clip.mean_re;
  std::vector<double> w_re(B, 0.0);
  for (std::size_t i = 0; i < B; ++i)
    w_re[i] = (cmplx ? 2.0 : 1.0) * clip.weights[i] * (clip.clipped_re[i] - ref_re);
  {
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_re_buf_.matrix_view(), w_re.data(), grad_all.data(), 1.0,
                       0.0);
    if (cmplx) {
      std::vector<double> w_im(B, 0.0);
      for (std::size_t i = 0; i < B; ++i)
        w_im[i] = 2.0 * clip.weights[i] * clip.clipped_im[i];
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_im_buf_.matrix_view(), w_im.data(), grad_all.data(), 1.0,
                         1.0);
    }
  }

  // Rotating contiguous subsample `offset = (step * r) % B`:
  const std::size_t r = std::min(B, std::max<std::size_t>(cfg_.subsample_size, 1));
  const std::size_t offset = (static_cast<std::size_t>(state_.step) * r) % B;
  std::vector<std::size_t> sub_idx(r);
  core::Tensor<double> O_sub_re({r, P}, false);
  core::Tensor<double> O_sub_im;
  if (cmplx)
    O_sub_im.resize({r, P}, false);
  for (std::size_t i = 0; i < r; ++i) {
    const std::size_t w = (offset + i) % B;
    sub_idx[i] = w;
    std::memcpy(O_sub_re.matrix_view().row_ptr(i), O_re_buf_.matrix_view().row_ptr(w), P * sizeof(double));
    if (cmplx) {
      std::memcpy(O_sub_im.matrix_view().row_ptr(i), O_im_buf_.matrix_view().row_ptr(w), P * sizeof(double));
    }
  }

  std::unique_ptr<IndexedWavefunctionCurveEvaluator> sub_eval;
  if (cfg_.rnc.order >= 2) {
    sub_eval = std::make_unique<IndexedWavefunctionCurveEvaluator>(wf, positions, sub_idx.data(), r, nthreads);
  }

  std::vector<double> theta(P, 0.0);
  wf.get_params(theta.data());
  OptimizerStepStats st = step_from_subsample(theta.data(), grad_all.data(), O_sub_re.matrix_view(),
                                              cmplx ? O_sub_im.matrix_view() : core::ConstMatrixView{}, B, update_cov,
                                              clip.mean_re, clip.variance, &clip, sub_idx.data(), sub_eval.get());
  st.loss_im = clip.mean_im;
  wf.set_params(theta.data());
  return st;
}

void KSpringOptimizer::sync_after_det_mitosis(const DetCurvatureMitosisSpec& spec) {
  const bool was_inv_ready = estimator_.inverses_ready();
  const bool was_eig_ready = estimator_.eigenbases_ready();
  const bool has_stats = was_inv_ready || was_eig_ready || estimator_.has_curvature_stats();
  estimator_.apply_det_mitosis(spec);
  if (has_stats) {
    AdaptiveVarState av_copy = state_.adaptive_var;
    const double ref_var = av_copy.initialized ? av_copy.ema_energy_var : 0.0;
    const double lam_t = compute_damping(cfg_.damping, state_.step, 0.0, ref_var, &av_copy);
    const double id_weight = std::max(lam_t + cfg_.l2_reg, 1.0e-30);
    estimator_.update_inverses(id_weight);
    if (was_eig_ready) {
      estimator_.update_eigenbases();
    }
  }
}

// =============================================================================
// 5. EkSpringOptimizer (`ekspring.py`)
// =============================================================================

EkSpringOptimizer::EkSpringOptimizer(EkSpringConfig cfg,
                                     const std::vector<ParamBlockMeta>& blocks,
                                     std::size_t num_params,
                                     const double* init_params)
    : cfg_(cfg), estimator_(blocks, num_params), wd_mask_(build_weight_decay_mask(blocks, num_params)) {
  if (cfg_.diag_raw_ekfac || cfg_.envelope_pi_damping_mult != 1.0 || cfg_.envelope_sigma_damping_mult != 1.0 ||
      cfg_.det_weights_damping_mult != 1.0 || cfg_.lowrank_v_damping_mult != 1.0 || cfg_.det_weights_wd > 0.0) {
    build_ekspring_diag_masks(blocks, num_params, cfg_.envelope_pi_damping_mult, cfg_.envelope_sigma_damping_mult,
                              diag_mask_, damp_mult_, cfg_.det_weights_damping_mult, &det_weight_spans_,
                              cfg_.lowrank_v_damping_mult);
  }
  state_.step = 0;
  state_.ekfac_step = 0;
  state_.velocity.assign(num_params, 0.0);
  state_.kfac_diag.assign(num_params, 0.0);
  state_.ekfac_diag_ema.assign(num_params, 0.0);
  estimator_.set_centered_marginal_mode(cfg_.centered_marginal_kfac);
  if (cfg_.weight_decay_mode == WeightDecayMode::NullspaceAnchor && init_params != nullptr) {
    state_.anchor_params.assign(init_params, init_params + num_params);
  }
}

void EkSpringOptimizer::warmup_curvature(std::size_t full_batch_walkers, bool refresh_eigenbases) {
  if (full_batch_walkers > 0) {
    estimator_.finalize_batch_and_update_ema(full_batch_walkers, cfg_.cov_ema_decay, cfg_.center_diag);
  }
  if (refresh_eigenbases) {
    if (state_.kfac_diag.size() != estimator_.num_params()) {
      state_.kfac_diag.assign(estimator_.num_params(), 0.0);
    }
    estimator_.update_eigenbases();
    estimator_.extract_kfac_diag(state_.kfac_diag.data());
    flush_ring();
  }
}

void EkSpringOptimizer::sync_after_det_mitosis(const DetCurvatureMitosisSpec& spec) {
  const std::size_t P = estimator_.num_params();
  const auto& blocks = estimator_.blocks();
  const std::size_t n_pairs = std::min(spec.parents.size(), spec.children.size());

  // 1. Copy per-determinant Diagonal / ScaleShiftDiagonal slots in `state_.ekfac_diag_ema`:
  if (spec.num_dets >= 2 && state_.ekfac_diag_ema.size() == P) {
    for (std::size_t pi = 0; pi < n_pairs; ++pi) {
      const std::size_t kp = spec.parents[pi];
      const std::size_t kd = spec.children[pi];
      if (kp >= spec.num_dets || kd >= spec.num_dets || kp == kd) {
        continue;
      }
      for (const auto& db : spec.diag_blocks) {
        if (db.block_idx >= blocks.size() || db.rows == 0 || db.cols_per_det == 0) {
          continue;
        }
        const ParamBlockMeta& bm = blocks[db.block_idx];
        if (bm.kfac_type != ParamBlockType::Diagonal && bm.kfac_type != ParamBlockType::ScaleShiftDiagonal) {
          continue;
        }
        const std::size_t stride = spec.num_dets * db.cols_per_det;
        if (bm.size != db.rows * stride || bm.offset + bm.size > P) {
          continue;
        }
        double* base = state_.ekfac_diag_ema.data() + bm.offset;
        for (std::size_t r = 0; r < db.rows; ++r) {
          double* row = base + r * stride;
          std::memcpy(row + kd * db.cols_per_det, row + kp * db.cols_per_det, db.cols_per_det * sizeof(double));
        }
      }
    }
  }

  // 2. Transport `ema_diag`, PSD-preserving `ema_g`, and per-det Kronecker `(ema_a, ema_g)`:
  const bool was_inv_ready = estimator_.inverses_ready();
  const bool was_eig_ready = estimator_.eigenbases_ready();
  const bool has_stats = was_inv_ready || was_eig_ready || estimator_.has_curvature_stats();
  estimator_.apply_det_mitosis(spec);
  flush_ring();

  if (!has_stats) {
    return;
  }

  // 3. Synchronously refresh eigenbases & `state_.kfac_diag` (and inverses if active):
  if (state_.kfac_diag.size() != P) {
    state_.kfac_diag.assign(P, 0.0);
  }
  estimator_.update_eigenbases();
  estimator_.extract_kfac_diag(state_.kfac_diag.data());
  if (was_inv_ready) {
    AdaptiveVarState av_copy = state_.adaptive_var;
    const double ref_var = av_copy.initialized ? av_copy.ema_energy_var : 0.0;
    double lam_t = 0.0;
    if (cfg_.damping.mode == DampingMode::Adaptive) {
      lam_t = compute_coscaled_adaptive_damping(cfg_.damping, state_.step, ref_var,
                                                std::max<std::size_t>(cfg_.subsample_size, 1),
                                                cfg_.damping_noise_floor_scale, cfg_.lr_damping_coscale, &av_copy)
                  .lam;
    } else {
      lam_t = compute_damping(cfg_.damping, state_.step, 0.0, ref_var, &av_copy);
    }
    estimator_.update_inverses(std::max(lam_t + cfg_.l2_reg, 1.0e-30));
  }

  // 4. Reset ONLY affected Kronecker blocks' `ekfac_diag_ema` in the refreshed eigenbasis with
  //    exact EMA bias-correction matching `(1 - beta_ek^ek_steps) * kfac_diag` (`0.0` if `ek_steps == 0`):
  if (state_.ekfac_diag_ema.size() != P) {
    state_.ekfac_diag_ema.assign(P, 0.0);
  }
  const double beta_ek = cfg_.ekfac_ema_decay;
  const double ema_bias_scale =
      (state_.ekfac_step > 0)
          ? ((beta_ek > 0.0) ? std::max(1.0 - std::pow(beta_ek, static_cast<double>(state_.ekfac_step)), 0.0) : 1.0)
          : 0.0;

  std::vector<std::uint8_t> reset_blk(blocks.size(), 0u);
  for (const auto& jb : spec.joint_kron_blocks) {
    if (jb.block_idx < blocks.size()) {
      reset_blk[jb.block_idx] = 1u;
    }
  }
  for (std::size_t pi = 0; pi < n_pairs; ++pi) {
    const std::size_t kp = spec.parents[pi];
    const std::size_t kd = spec.children[pi];
    if (kp >= spec.num_dets || kd >= spec.num_dets || kp == kd) {
      continue;
    }
    for (const auto& grp : spec.per_det_kron_groups) {
      if (grp.det_block_indices.size() == spec.num_dets) {
        const std::size_t child_blk = grp.det_block_indices[kd];
        if (child_blk < blocks.size()) {
          reset_blk[child_blk] = 1u;
        }
      }
    }
  }

  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    if (!reset_blk[bi]) {
      continue;
    }
    const ParamBlockMeta& m = blocks[bi];
    auto reset_span = [&](std::size_t off, std::size_t len) {
      if (off >= P) {
        return;
      }
      const std::size_t end = std::min(off + len, P);
      for (std::size_t j = off; j < end; ++j) {
        state_.ekfac_diag_ema[j] = ema_bias_scale * state_.kfac_diag[j];
      }
    };
    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      reset_span(m.offset, m.in_dim * m.out_dim);
      if (m.has_bias) {
        reset_span(m.bias_offset, m.out_dim);
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      reset_span(m.offset, m.size);
    }
  }
}

OptimizerStepStats EkSpringOptimizer::step_from_subsample(double* params_inout,
                                                          const double* grad_all,
                                                          core::ConstMatrixView O_sub_re,
                                                          core::ConstMatrixView O_sub_im,
                                                          std::size_t full_batch_walkers,
                                                          bool kfac_stats_accumulated,
                                                          double loss_re,
                                                          double clipped_variance,
                                                          const LocalEnergyClipResult* full_clip,
                                                          const std::size_t* sub_indices,
                                                          const RncCurveEvaluator* sub_geodesic_eval,
                                                          bool skip_eigen_refresh,
                                                          core::ConstMatrixView O_oos_re,
                                                          core::ConstMatrixView O_oos_im,
                                                          const RncCurveEvaluator* oos_geodesic_eval) {
  const std::size_t P = estimator_.num_params();
  const std::size_t r = O_sub_re.rows();
  const bool cmplx = !O_sub_im.empty();
  const std::size_t m_tot = r * (cmplx ? 2 : 1);

  if (state_.kfac_diag.size() != P)
    state_.kfac_diag.assign(P, 0.0);
  if (state_.ekfac_diag_ema.size() != P)
    state_.ekfac_diag_ema.assign(P, 0.0);
  if (state_.velocity.size() != P)
    state_.velocity.assign(P, 0.0);

  const std::vector<double> ekfac_ema_backup = state_.ekfac_diag_ema;
  const std::int64_t ekfac_step_backup = state_.ekfac_step;
  const AdaptiveVarState adaptive_var_backup = state_.adaptive_var;

  const std::int64_t t = state_.step;
  const double alpha_t = std::clamp(cfg_.alpha.eval(t), 1.0e-7, 1.0 - 1.0e-6);
  const double one_m_alpha = 1.0 - alpha_t;
  const double rho_t = one_m_alpha / alpha_t;
  const double mu_t = (t == 0) ? 0.0 : cfg_.momentum.eval(t);
  double lam_t = 0.0;
  double lr_coscale = 1.0;
  const std::size_t B_eff = (full_batch_walkers > 0) ? full_batch_walkers : r;
  if (cfg_.damping.mode == DampingMode::Adaptive) {
    const auto dres =
        compute_coscaled_adaptive_damping(cfg_.damping, t, clipped_variance, B_eff, cfg_.damping_noise_floor_scale,
                                          cfg_.lr_damping_coscale, &state_.adaptive_var);
    lam_t = dres.lam;
    lr_coscale = dres.lr_coscale;
  } else {
    lam_t = compute_damping(cfg_.damping, t, 0.0, clipped_variance, &state_.adaptive_var);
    lr_coscale = compute_lr_damping_coscale(cfg_.damping, t, cfg_.lr_damping_coscale);
  }
  const double eff_lr = cfg_.lr.eval(t) * cfg_.step_scale * lr_coscale;
  const double id_w = std::max(lam_t + cfg_.l2_reg, 1.0e-30);

  // Center subsample Jacobian `O_bar_r` (`[m_tot, P]`) with exact Bessel `1/sqrt(max(r-1,1))`
  // when `centered_marginal_kfac == true` (so `tr(K_c) / tr(ekfac_hat) == 1.000000` identically):
  const bool use_ck = cfg_.centered_marginal_kfac;
  std::vector<double> mu_re(P, 0.0), mu_im(cmplx ? P : 0, 0.0);
  const double inv_r = 1.0 / static_cast<double>(std::max<std::size_t>(r, 1));
  const double inv_sqrt_r =
      use_ck ? (1.0 / std::sqrt(static_cast<double>(std::max<std::size_t>(r > 1 ? (r - 1) : 1, 1)))) : std::sqrt(inv_r);
  for (std::size_t i = 0; i < r; ++i) {
    core::linalg::axpy(P, inv_r, O_sub_re.row_ptr(i), mu_re.data());
    if (cmplx)
      core::linalg::axpy(P, inv_r, O_sub_im.row_ptr(i), mu_im.data());
  }

  core::Tensor<double> O_bar_r({m_tot, P}, false);
  for (std::size_t i = 0; i < r; ++i) {
    const double* sr = O_sub_re.row_ptr(i);
    double* dr = O_bar_r.matrix_view().row_ptr(i);
    for (std::size_t j = 0; j < P; ++j)
      dr[j] = inv_sqrt_r * (sr[j] - mu_re[j]);
    if (cmplx) {
      const double* si = O_sub_im.row_ptr(i);
      double* di = O_bar_r.matrix_view().row_ptr(r + i);
      for (std::size_t j = 0; j < P; ++j)
        di[j] = inv_sqrt_r * (si[j] - mu_im[j]);
    }
  }

  // Trap A: Lazy Kronecker covariance & eigenbasis refresh (+ cold-start warmup & `CK-EKFAC`).
  const bool eig_missing = !estimator_.eigenbases_ready();
  if (use_ck) {
    if (eig_missing || cfg_.should_update_cov(t)) {
      estimator_.update_ema_from_centered_scores(O_bar_r.matrix_view(), cfg_.cov_ema_decay);
    }
  } else if (kfac_stats_accumulated && full_batch_walkers > 0 && (eig_missing || cfg_.should_update_cov(t))) {
    estimator_.finalize_batch_and_update_ema(full_batch_walkers, cfg_.cov_ema_decay, cfg_.center_diag);
  }
  bool eig_refreshed = false;
  if ((!skip_eigen_refresh || eig_missing) && (eig_missing || cfg_.should_update_eig(t))) {
    estimator_.update_eigenbases();
    estimator_.extract_kfac_diag(state_.kfac_diag.data());
    eig_refreshed = true;
  }

  // Project `O_bar_r` into Kronecker eigenbasis `U_proj = O_bar_r * P_k` (`[m_tot, P]`)
  // and update unbiased EKFAC diagonal second-moment EMA `Lambda_k`!
  core::Tensor<double> U_proj({m_tot, P}, false);
  estimator_.project_batch_to_eigenbasis(O_bar_r.matrix_view(), U_proj.matrix_view());

  core::linalg::ScopedBlasSingleThread blas_guard;
  std::vector<double> s_batch(P, 0.0);
  for (std::size_t i = 0; i < m_tot; ++i) {
    const double* row = U_proj.matrix_view().row_ptr(i);
    for (std::size_t j = 0; j < P; ++j) {
      s_batch[j] += row[j] * row[j];
    }
  }

  const double beta_ek = cfg_.ekfac_ema_decay;
  const double bias_ek =
      (beta_ek > 0.0) ? std::max(1.0 - std::pow(beta_ek, static_cast<double>(state_.ekfac_step + 1)), 1.0e-12) : 1.0;
  std::vector<double> ekfac_hat(P, 0.0);
  for (std::size_t j = 0; j < P; ++j) {
    state_.ekfac_diag_ema[j] = beta_ek * state_.ekfac_diag_ema[j] + (1.0 - beta_ek) * s_batch[j];
    ekfac_hat[j] = state_.ekfac_diag_ema[j] / bias_ek;
  }
  ++state_.ekfac_step;

  // EK-SPRING v2 metric diagonal `M_k = calibrate(ekfac_hat, kfac_diag) + m_cross` (EK_tm + pi)!
  std::vector<double> diag_eig(P, 0.0);
  if (cfg_.use_ekfac) {
    estimator_.calibrate_ekfac_diag(ekfac_hat.data(), state_.kfac_diag.data(), cfg_.ekfac_mode, diag_eig.data(),
                                    cfg_.centered_shrink_tau);
  } else {
    diag_eig = state_.kfac_diag;
  }

  std::vector<double> m_cross(P, id_w);
  if (cfg_.use_pi_damping) {
    const bool use_centered_pi = !use_ck && cfg_.use_ekfac && (cfg_.ekfac_mode == EkfacMode::CenteredShrink);
    estimator_.compute_pi_damping_cross(state_.kfac_diag.data(), id_w, m_cross.data(), use_centered_pi);
  }

  const bool has_diag_override = cfg_.diag_raw_ekfac && (diag_mask_.size() == P);
  const bool has_damp_mult =
      (damp_mult_.size() == P) && (cfg_.envelope_pi_damping_mult != 1.0 || cfg_.envelope_sigma_damping_mult != 1.0 ||
                                   cfg_.det_weights_damping_mult != 1.0 || cfg_.lowrank_v_damping_mult != 1.0);
  std::vector<double> m_diag(P, 0.0);
  std::vector<double> m_inv_sqrt(P, 0.0);
  std::vector<double> m_sqrt(P, 0.0);
  for (std::size_t j = 0; j < P; ++j) {
    double deig = diag_eig[j];
    double mc = m_cross[j];
    const double mult = has_damp_mult ? damp_mult_[j] : 1.0;
    if (has_diag_override && diag_mask_[j] != 0u) {
      deig = cfg_.use_ekfac ? ekfac_hat[j] : state_.kfac_diag[j];
      mc = mult * id_w;
    } else if (has_damp_mult && mult != 1.0) {
      mc = std::max(mc - id_w, 0.0) + mult * id_w;
    }
    const double mj = std::max(deig + mc, 1.0e-30);
    m_diag[j] = mj;
    m_sqrt[j] = std::sqrt(mj);
    m_inv_sqrt[j] = 1.0 / m_sqrt[j];
  }

  // Whitened subsample rows `A_r = U_proj * diag(m_diag^{-1/2})` + optional Geodesic Streaming Fisher Ring:
  core::Tensor<double> A_r({m_tot, P}, false);
  for (std::size_t i = 0; i < m_tot; ++i) {
    const double* sr = U_proj.matrix_view().row_ptr(i);
    double* dr = A_r.matrix_view().row_ptr(i);
    for (std::size_t j = 0; j < P; ++j)
      dr[j] = sr[j] * m_inv_sqrt[j];
  }

  const bool use_ring = (cfg_.ring_slots > 1 && m_tot > 0 && P > 0);
  std::size_t ring_L = 1;
  std::size_t ring_s_cur = 0;
  std::size_t R_act = m_tot;
  std::vector<double> ring_sw(1, 1.0);
  core::ConstMatrixView A_act_view = A_r.matrix_view();
  core::Tensor<double> G_w;

  if (use_ring) {
    const std::size_t K_cap = cfg_.ring_slots;
    const bool use_geo_ring = (cfg_.ring_geodesic_sigma_fs > 0.0);
    const double id_log_thresh = use_geo_ring ? 0.50 : 0.25;
    constexpr double kRingMDiagDriftThresh = 0.35;
    bool m_diag_drifted = false;
    if (ring_len_ > 0 && ring_m_diag_ref_.size() == P) {
      double sum_log_sq = 0.0;
      for (std::size_t j = 0; j < P; ++j) {
        const double cur_j = std::max(m_diag[j], 1.0e-30);
        const double ref_j = std::max(ring_m_diag_ref_[j], 1.0e-30);
        const double lr_j = std::log(cur_j / ref_j);
        sum_log_sq += lr_j * lr_j;
      }
      const double rms_log_drift = std::sqrt(sum_log_sq / static_cast<double>(P));
      if (!std::isfinite(rms_log_drift) || rms_log_drift > kRingMDiagDriftThresh) {
        m_diag_drifted = true;
      }
    }
    const bool flush_now =
        eig_refreshed || (t < std::max(cfg_.cov_warmup_steps, 0)) || (ring_m_tot_ != m_tot) || (ring_P_ != P) ||
        (ring_len_ > 0 && ring_last_id_w_ > 0.0 && std::abs(std::log(id_w / ring_last_id_w_)) > id_log_thresh) ||
        (!use_geo_ring && ring_len_ > 0 && cfg_.ring_reset_fs_norm > 0.0 &&
         last_step_fs_norm_ > cfg_.ring_reset_fs_norm) ||
        m_diag_drifted;
    if (flush_now) {
      ring_len_ = 0;
      ring_next_slot_ = 0;
      ring_m_tot_ = m_tot;
      ring_P_ = P;
      ring_step_fs_sq_.assign(K_cap, 0.0);
      ring_m_diag_ref_.clear();
    }
    const std::size_t R_cap = K_cap * m_tot;
    if (ring_A_.size() != R_cap * P)
      ring_A_.assign(R_cap * P, 0.0);
    if (ring_G_raw_.size() != R_cap * R_cap)
      ring_G_raw_.assign(R_cap * R_cap, 0.0);
    if (ring_step_fs_sq_.size() != K_cap)
      ring_step_fs_sq_.assign(K_cap, 0.0);

    ring_s_cur = ring_next_slot_;
    ring_L = std::min(ring_len_ + 1, K_cap);
    R_act = ring_L * m_tot;

    // Copy current whitened slot `A_r` into slot `ring_s_cur` and update incremental raw Gram:
    std::memcpy(ring_A_.data() + ring_s_cur * m_tot * P, A_r.data(), m_tot * P * sizeof(double));
    A_act_view = core::ConstMatrixView(ring_A_.data(), R_act, P, P);

    core::Tensor<double> C_cross({m_tot, R_act}, false);
    core::linalg::gemm(A_r.matrix_view(), A_act_view, C_cross.matrix_view(), 1.0, 0.0,
                       core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
    const std::size_t row0 = ring_s_cur * m_tot;
    for (std::size_t i = 0; i < m_tot; ++i) {
      const double* crow = C_cross.matrix_view().row_ptr(i);
      for (std::size_t j = 0; j < R_act; ++j) {
        ring_G_raw_[(row0 + i) * R_cap + j] = crow[j];
        ring_G_raw_[j * R_cap + (row0 + i)] = crow[j];
      }
    }

    compute_ring_slot_weights(ring_L, ring_s_cur, K_cap, cfg_.ring_decay, cfg_.ring_geodesic_sigma_fs, ring_step_fs_sq_,
                              ring_sw);
    G_w.resize({R_act, R_act}, false);
    for (std::size_t i = 0; i < R_act; ++i) {
      const double sw_i = ring_sw[i / m_tot];
      const double* raw_row = ring_G_raw_.data() + i * R_cap;
      double* g_row = G_w.matrix_view().row_ptr(i);
      for (std::size_t j = 0; j < R_act; ++j) {
        g_row[j] = sw_i * ring_sw[j / m_tot] * raw_row[j];
      }
    }
  } else {
    G_w.resize({m_tot, m_tot}, false);
    core::linalg::gemm(A_r.matrix_view(), A_r.matrix_view(), G_w.matrix_view(), 1.0, 0.0,
                       core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
  }

  SpdFactor gw_factor = factor_spd_system(G_w.matrix_view(), rho_t, cfg_.solver);

  // Effective gradient:
  std::vector<double> g_eff(grad_all, grad_all + P);
  if (cfg_.disjoint_grad && full_clip != nullptr && sub_indices != nullptr && r < full_batch_walkers) {
    compute_disjoint_gradient(grad_all, O_sub_re, O_sub_im, cmplx, full_batch_walkers, *full_clip, sub_indices,
                              cfg_.center_at_clipped_energy, g_eff);
  }
  if (cmplx) {
    core::linalg::scal(P, 0.5, g_eff.data());
  }

  // Trap B: Project `g_eff` and primal-space `v_{k-1}` into whitened eigenbasis:
  std::vector<double> g_eig(P, 0.0);
  estimator_.project_to_eigenbasis(g_eff.data(), g_eig.data());
  std::vector<double> g_tilde(P, 0.0);
  for (std::size_t j = 0; j < P; ++j)
    g_tilde[j] = g_eig[j] * m_inv_sqrt[j];

  std::vector<double> u_prev(P, 0.0);
  if (t > 0) {
    std::vector<double> v_eig(P, 0.0);
    estimator_.project_to_eigenbasis(state_.velocity.data(), v_eig.data());
    for (std::size_t j = 0; j < P; ++j)
      u_prev[j] = v_eig[j] * m_sqrt[j];
  }

  const double c_gain =
      (cfg_.momentum_gain_mode == MomentumGainMode::UnitEma)
          ? (rho_t * (1.0 - mu_t))
          : ((cfg_.momentum_gain_mode == MomentumGainMode::Calibrated) ? (1.0 + rho_t * (1.0 - mu_t)) : (1.0 - mu_t));
  const double s_g = c_gain / rho_t;

  std::vector<double> ar_g(R_act, 0.0), ar_uprev(R_act, 0.0), rhs1(R_act, 0.0), w1_tilde(R_act, 0.0),
      w1_weighted(R_act, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, A_act_view, g_tilde.data(), ar_g.data(), 1.0, 0.0);
  if (t > 0 && (mu_t != 0.0 || cfg_.use_geodesic)) {
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, A_act_view, u_prev.data(), ar_uprev.data(), 1.0, 0.0);
  }
  for (std::size_t i = 0; i < R_act; ++i) {
    const double sw_i = use_ring ? ring_sw[i / m_tot] : 1.0;
    rhs1[i] = sw_i * (s_g * ar_g[i] + mu_t * ar_uprev[i]);
  }
  solve_from_factor(gw_factor, rhs1.data(), w1_tilde.data());
  for (std::size_t i = 0; i < R_act; ++i) {
    w1_weighted[i] = (use_ring ? ring_sw[i / m_tot] : 1.0) * w1_tilde[i];
  }

  std::vector<double> art_w1(P, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, A_act_view, w1_weighted.data(), art_w1.data(), 1.0, 0.0);

  std::vector<double> u_k(P, 0.0);
  std::vector<double> u_unwhitened(P, 0.0);
  for (std::size_t j = 0; j < P; ++j) {
    u_k[j] = mu_t * u_prev[j] + s_g * g_tilde[j] - art_w1[j];
    u_unwhitened[j] = m_inv_sqrt[j] * u_k[j];
  }

  std::vector<double> v_raw(P, 0.0);
  estimator_.lift_from_eigenbasis(u_unwhitened.data(), v_raw.data());

  // Trap C: Cosine-annealed `nc_t` (co-scaled by `lr_coscale^2`, or unified manifold-defect adaptive) + OOS empirical
  // FS TR:
  double nc_t = cfg_.norm_anneal.eval(t) * (lr_coscale * lr_coscale);
  if (cfg_.adaptive_fs_tr) {
    if (state_.adaptive_nc <= 0.0 || !std::isfinite(state_.adaptive_nc)) {
      state_.adaptive_nc = std::clamp(nc_t, cfg_.adaptive_fs_nc_min, cfg_.adaptive_fs_nc_max);
    }
    nc_t = state_.adaptive_nc;
  }
  const double u_norm_sq = core::linalg::dot(P, u_k.data(), u_k.data());
  // Exact identity `A_tilde u_k = rho_t w1_tilde` (`sum_s w_s ||A_s u_k||^2 = rho_t^2 ||w1_tilde||^2`)!
  const double ar_uk_sq = (rho_t * rho_t) * core::linalg::dot(R_act, w1_tilde.data(), w1_tilde.data());
  const double q_feff = one_m_alpha * u_norm_sq + alpha_t * ar_uk_sq;

  double q_metric = 0.0;
  switch (cfg_.trust_region_mode) {
    case TrustRegionMetric::HybridKl:
    case TrustRegionMetric::Feff:
      q_metric = q_feff;
      break;
    case TrustRegionMetric::SubspaceKl:
    case TrustRegionMetric::FubiniStudy:
    case TrustRegionMetric::FubiniStudyPure:
      q_metric = ar_uk_sq;
      break;
    case TrustRegionMetric::EkfacKl:
    case TrustRegionMetric::Precond:
      q_metric = u_norm_sq;
      break;
    default:
      q_metric = 0.0;
      break;
  }

  // Out-of-sample empirical Fubini-Study variance `q_fs_oos = robust_winsorized_var(O_oos * v_raw, 10.0)`:
  double q_fs_oos = 0.0;
  bool oos_invalid = false;
  std::vector<double> j_oos_re_saved;
  std::vector<double> j_oos_im_saved;
  const bool has_oos_scores = !O_oos_re.empty() && O_oos_re.rows() > 0 && O_oos_re.cols() == P;
  if (has_oos_scores && (cfg_.use_oos_trust_region || cfg_.geodesic_oos_guard)) {
    const std::size_t r_oos = O_oos_re.rows();
    j_oos_re_saved.assign(r_oos, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_oos_re, v_raw.data(), j_oos_re_saved.data(), 1.0, 0.0);
    const bool has_oos_im = cmplx && !O_oos_im.empty() && O_oos_im.rows() == r_oos && O_oos_im.cols() == P;
    if (has_oos_im) {
      j_oos_im_saved.assign(r_oos, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_oos_im, v_raw.data(), j_oos_im_saved.data(), 1.0, 0.0);
    }
    const bool oos_j_fin =
        all_finite(j_oos_re_saved.data(), r_oos) && (!has_oos_im || all_finite(j_oos_im_saved.data(), r_oos));
    if (!oos_j_fin) {
      oos_invalid = true;
      q_fs_oos = 0.0;
      j_oos_re_saved.clear();
      j_oos_im_saved.clear();
    } else if (cfg_.use_oos_trust_region) {
      double q_var = robust_winsorized_var(j_oos_re_saved.data(), r_oos, 10.0);
      if (has_oos_im) {
        q_var += robust_winsorized_var(j_oos_im_saved.data(), r_oos, 10.0);
      }
      if (!std::isfinite(q_var) || q_var < 0.0) {
        oos_invalid = true;
        q_fs_oos = 0.0;
        j_oos_re_saved.clear();
        j_oos_im_saved.clear();
      } else {
        q_fs_oos = q_var;
        if (cfg_.trust_region_mode != TrustRegionMetric::None && nc_t > 0.0 && cfg_.oos_fs_scale > 0.0) {
          q_metric = std::max(q_metric, q_fs_oos / (cfg_.oos_fs_scale * cfg_.oos_fs_scale));
        }
      }
    }
  }

  double s_k = 1.0;
  if (oos_invalid) {
    s_k = 0.0;
  } else if (cfg_.trust_region_mode != TrustRegionMetric::None && nc_t > 0.0 && q_metric > 0.0) {
    s_k = std::min(1.0, std::sqrt(nc_t) / std::max(eff_lr * std::sqrt(q_metric), 1.0e-30));
  }
  const double step_norm = oos_invalid ? 0.0 : (eff_lr * s_k * std::sqrt(std::max(q_metric, 0.0)));
  const double delta1_feff_norm = oos_invalid ? 0.0 : (eff_lr * s_k * std::sqrt(std::max(q_feff, 0.0)));
  const double oos_fs_norm = oos_invalid ? 0.0 : (eff_lr * s_k * std::sqrt(std::max(q_fs_oos, 0.0)));

  const double scale_1 = -eff_lr * s_k;
  std::vector<double> delta1(P, 0.0);
  if (!oos_invalid) {
    for (std::size_t j = 0; j < P; ++j)
      delta1[j] = scale_1 * v_raw[j];
  }

  // Challenge 2: RNC Geodesic (Full-Batch VJP Woodbury or legacy single-slot) + Adaptive FS TR:
  std::vector<double> delta_theta = delta1;
  RncDiagnostics geo_diag{};
  const double sw_cur = use_ring ? ring_sw[ring_s_cur] : 1.0;
  const std::size_t cur_off = ring_s_cur * m_tot;
  const double sqrt_lin_r = 1.0 / inv_sqrt_r;

  const bool use_oos_guard = cfg_.geodesic_oos_guard && !oos_invalid && (oos_geodesic_eval != nullptr) &&
                             (oos_geodesic_eval->num_walkers() > 0) &&
                             (j_oos_re_saved.size() == oos_geodesic_eval->num_walkers()) &&
                             (!cmplx || j_oos_im_saved.size() == oos_geodesic_eval->num_walkers());
  const RncCurveEvaluator* guard_eval = use_oos_guard ? oos_geodesic_eval : sub_geodesic_eval;
  const std::size_t n_guard = use_oos_guard ? oos_geodesic_eval->num_walkers() : r;
  const double inv_n_guard = 1.0 / static_cast<double>(std::max<std::size_t>(n_guard, 1));
  const double sqrt_n_guard = std::sqrt(static_cast<double>(n_guard));

  auto eval_trial_metrics = [&](const std::vector<double>& base_re, const std::vector<double>& base_im,
                                const std::vector<double>& trial_re, const std::vector<double>& trial_im,
                                double& ess_out, double& defect_out) -> bool {
    bool all_fin = true;
    double mean_dre = 0.0, mean_dim = 0.0;
    for (std::size_t i = 0; i < n_guard; ++i) {
      const double dr = trial_re[i] - base_re[i];
      if (!std::isfinite(dr) || (cmplx && !std::isfinite(trial_im[i] - base_im[i]))) {
        all_fin = false;
        break;
      }
      mean_dre += inv_n_guard * dr;
      if (cmplx)
        mean_dim += inv_n_guard * (trial_im[i] - base_im[i]);
    }
    ess_out = 0.0;
    defect_out = 1.0e30;
    if (!all_fin || n_guard == 0)
      return false;
    double max_2dl = -1.0e300;
    for (std::size_t i = 0; i < n_guard; ++i) {
      max_2dl = std::max(max_2dl, 2.0 * ((trial_re[i] - base_re[i]) - mean_dre));
    }
    double s1 = 0.0, s2 = 0.0, lin_sq = 0.0, def_sq = 0.0;
    if (use_oos_guard) {
      double mean_j_re = 0.0, mean_j_im = 0.0;
      for (std::size_t i = 0; i < n_guard; ++i) {
        if (!std::isfinite(j_oos_re_saved[i]) || (cmplx && !std::isfinite(j_oos_im_saved[i]))) {
          return false;
        }
        mean_j_re += inv_n_guard * j_oos_re_saved[i];
        if (cmplx)
          mean_j_im += inv_n_guard * j_oos_im_saved[i];
      }
      for (std::size_t i = 0; i < n_guard; ++i) {
        const double d_act_re = (trial_re[i] - base_re[i]) - mean_dre;
        const double u = std::exp(2.0 * d_act_re - max_2dl);
        s1 += u;
        s2 += u * u;
        const double d_lin_re = scale_1 * (j_oos_re_saved[i] - mean_j_re);
        lin_sq += d_lin_re * d_lin_re;
        def_sq += (d_act_re - d_lin_re) * (d_act_re - d_lin_re);
        if (cmplx) {
          const double d_act_im = (trial_im[i] - base_im[i]) - mean_dim;
          const double d_lin_im = scale_1 * (j_oos_im_saved[i] - mean_j_im);
          lin_sq += d_lin_im * d_lin_im;
          def_sq += (d_act_im - d_lin_im) * (d_act_im - d_lin_im);
        }
      }
    } else {
      const double rho_over_sw = rho_t / std::max(sw_cur, 1.0e-30);
      for (std::size_t i = 0; i < r; ++i) {
        const double d_act_re = (trial_re[i] - base_re[i]) - mean_dre;
        const double u = std::exp(2.0 * d_act_re - max_2dl);
        s1 += u;
        s2 += u * u;
        const double d_lin_re = scale_1 * (rho_over_sw * w1_tilde[cur_off + i]) * sqrt_lin_r;
        lin_sq += d_lin_re * d_lin_re;
        def_sq += (d_act_re - d_lin_re) * (d_act_re - d_lin_re);
        if (cmplx) {
          const double d_act_im = (trial_im[i] - base_im[i]) - mean_dim;
          const double d_lin_im = scale_1 * (rho_over_sw * w1_tilde[cur_off + r + i]) * sqrt_lin_r;
          lin_sq += d_lin_im * d_lin_im;
          def_sq += (d_act_im - d_lin_im) * (d_act_im - d_lin_im);
        }
      }
    }
    ess_out = (s2 > 0.0) ? ((s1 * s1) / (static_cast<double>(n_guard) * s2)) : 0.0;
    const double denom =
        std::max({std::sqrt(lin_sq), sqrt_n_guard * oos_fs_norm, 0.25 * sqrt_n_guard * delta1_feff_norm, 1.0e-12});
    defect_out = std::sqrt(def_sq) / denom;
    return std::isfinite(ess_out) && std::isfinite(defect_out);
  };

  bool has_exec_metrics = false;
  bool exec_ok = true;
  double exec_ess = 1.0;
  double exec_def = 0.0;

  const std::int64_t min_geo_step = cfg_.geodesic_self_curvature
                                        ? std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 0)
                                        : std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 1);
  const double cur_fs_ref = std::max(delta1_feff_norm, oos_fs_norm);
  const bool geo_fs_ok = (cfg_.geodesic_min_fs_norm <= 0.0) || (cur_fs_ref >= cfg_.geodesic_min_fs_norm);
  if (cfg_.use_geodesic && sub_geodesic_eval != nullptr && geo_fs_ok && t >= min_geo_step &&
      delta1_feff_norm > 1.0e-30) {
    bool dir_ready = cfg_.geodesic_self_curvature;
    std::vector<double> v_bar_prev;
    if (!cfg_.geodesic_self_curvature) {
      const double prev_u_sq = core::linalg::dot(P, u_prev.data(), u_prev.data());
      double prev_ar_sq = 0.0;
      for (std::size_t i = 0; i < R_act; ++i) {
        const double v = (use_ring ? ring_sw[i / m_tot] : 1.0) * ar_uprev[i];
        prev_ar_sq += v * v;
      }
      const double v_prev_feff = std::sqrt(std::max(one_m_alpha * prev_u_sq + alpha_t * prev_ar_sq, 0.0));
      if (v_prev_feff > 1.0e-12) {
        v_bar_prev.assign(P, 0.0);
        const double match_scale = -delta1_feff_norm / v_prev_feff;
        for (std::size_t j = 0; j < P; ++j) {
          v_bar_prev[j] = match_scale * state_.velocity[j];
        }
        dir_ready = true;
      }
    }

    if (dir_ready) {
      const double* v1_ptr = cfg_.geodesic_self_curvature ? delta1.data() : v_bar_prev.data();
      std::vector<double> u2(P, 0.0);
      double v2_feff = 0.0;

      // Full-batch VJP curvature force `g_geo = Cov_{B_geo}[nabla log|psi|, f2]` + exact
      // Woodbury solve `F_eff delta_2 = -g_geo` across ALL P params & ALL `R_act` ring slots:
      std::vector<double> g_geo(P, 0.0);
      const bool used_vjp = cfg_.geodesic_full_batch_vjp && !cmplx &&
                            sub_geodesic_eval->eval_full_batch_d2_vjp(params_inout, v1_ptr, delta1.data(),
                                                                      cfg_.geodesic_clip_mad, g_geo.data());
      if (used_vjp) {
        std::vector<double> g_geo_eig(P, 0.0), g_geo_tilde(P, 0.0);
        estimator_.project_to_eigenbasis(g_geo.data(), g_geo_eig.data());
        const double geo_damp = std::max(cfg_.geodesic_damping, 0.0);
        for (std::size_t j = 0; j < P; ++j) {
          const double ms = m_inv_sqrt[j];
          const double w_geo = (geo_damp > 0.0) ? (1.0 / (1.0 + geo_damp * ms * ms)) : 1.0;
          g_geo_tilde[j] = g_geo_eig[j] * ms * w_geo;
        }
        std::vector<double> ar_g2(R_act, 0.0), rhs2(R_act, 0.0);
        if (R_act > 0) {
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, A_act_view, g_geo_tilde.data(), ar_g2.data(), 1.0, 0.0);
          for (std::size_t i = 0; i < R_act; ++i) {
            rhs2[i] = (use_ring ? ring_sw[i / m_tot] : 1.0) * ar_g2[i];
          }
        }
        std::vector<double> c2_tilde(R_act, 0.0), c2_weighted(R_act, 0.0);
        if (R_act > 0) {
          solve_from_factor(gw_factor, rhs2.data(), c2_tilde.data());
          for (std::size_t i = 0; i < R_act; ++i) {
            c2_weighted[i] = (use_ring ? ring_sw[i / m_tot] : 1.0) * c2_tilde[i];
          }
        }
        std::vector<double> at_c2(P, 0.0);
        if (R_act > 0) {
          core::linalg::gemv(core::linalg::Transpose::kTrans, A_act_view, c2_weighted.data(), at_c2.data(), 1.0, 0.0);
        }
        const double inv_oma = 1.0 / one_m_alpha;
        for (std::size_t j = 0; j < P; ++j) {
          u2[j] = -inv_oma * (g_geo_tilde[j] - at_c2[j]);
        }
        const double v2_feff_sq = -core::linalg::dot(P, u2.data(), g_geo_tilde.data());
        v2_feff = std::sqrt(std::max(v2_feff_sq, 0.0));
      } else {
        std::vector<double> f2_re(r, 0.0), f2_im(cmplx ? r : 0, 0.0);
        sub_geodesic_eval->eval_d2_log_psi(params_inout, v1_ptr, delta1.data(), f2_re.data(),
                                           cmplx ? f2_im.data() : nullptr);

        double f2_m_re = 0.0, f2_m_im = 0.0;
        for (std::size_t i = 0; i < r; ++i)
          f2_m_re += inv_r * f2_re[i];
        if (cmplx) {
          for (std::size_t i = 0; i < r; ++i)
            f2_m_im += inv_r * f2_im[i];
        }
        // Exact Woodbury inverse scaling: A_tilde = diag(sw) * A_ring, so dividing by sw_cur
        // recovers exact unbiased -A_cur^T F2_bar (matching H=1 and #R2).
        const double inv_sw_cur = use_ring ? (1.0 / std::max(sw_cur, 1.0e-12)) : 1.0;
        std::vector<double> F2_bar(R_act, 0.0);
        for (std::size_t i = 0; i < r; ++i) {
          F2_bar[cur_off + i] = inv_sw_cur * inv_sqrt_r * (f2_re[i] - f2_m_re);
          if (cmplx)
            F2_bar[cur_off + r + i] = inv_sw_cur * inv_sqrt_r * (f2_im[i] - f2_m_im);
        }

        std::vector<double> c2_tilde(R_act, 0.0), c2_weighted(R_act, 0.0);
        solve_from_factor(gw_factor, F2_bar.data(), c2_tilde.data());
        for (std::size_t i = 0; i < R_act; ++i) {
          c2_weighted[i] = (use_ring ? ring_sw[i / m_tot] : 1.0) * c2_tilde[i];
        }

        core::linalg::gemv(core::linalg::Transpose::kTrans, A_act_view, c2_weighted.data(), u2.data(), -1.0, 0.0);

        std::vector<double> gw_c2(R_act, 0.0);
        core::linalg::gemv(core::linalg::Transpose::kNoTrans, G_w.matrix_view(), c2_tilde.data(), gw_c2.data(), 1.0,
                           0.0);
        const double v2_feff_sq = one_m_alpha * core::linalg::dot(P, u2.data(), u2.data()) +
                                  alpha_t * core::linalg::dot(R_act, gw_c2.data(), gw_c2.data());
        v2_feff = std::sqrt(std::max(v2_feff_sq, 0.0));
      }

      const double geo_scale =
          std::min(1.0, (cfg_.geodesic_max_ratio * delta1_feff_norm) / std::max(0.5 * v2_feff, 1.0e-30));

      std::vector<double> u2_unw(P, 0.0), delta2(P, 0.0);
      for (std::size_t j = 0; j < P; ++j)
        u2_unw[j] = geo_scale * m_inv_sqrt[j] * u2[j];
      estimator_.lift_from_eigenbasis(u2_unw.data(), delta2.data());

      geo_diag.accel_scale = geo_scale;
      geo_diag.d2_norm_sq = (geo_scale * v2_feff) * (geo_scale * v2_feff);

      const bool geo_guard_enabled =
          (guard_eval != nullptr) && (cfg_.geodesic_compare_tangent || cfg_.adaptive_fs_tr ||
                                      cfg_.geodesic_guard.min_ess > 0.0 || cfg_.geodesic_guard.max_defect > 0.0);
      if (!geo_guard_enabled) {
        for (std::size_t j = 0; j < P; ++j)
          delta_theta[j] = delta1[j] + 0.5 * delta2[j];
        geo_diag.step_fraction = 1.0;
        geo_diag.ess = 1.0;
        geo_diag.defect = 0.0;
        geo_diag.backtracks = 0;
      } else {
        std::vector<double> base_re(n_guard, 0.0), base_im(cmplx ? n_guard : 0, 0.0);
        guard_eval->eval_log_psi(params_inout, base_re.data(), cmplx ? base_im.data() : nullptr);
        std::vector<double> trial2_theta(P, 0.0);
        for (std::size_t j = 0; j < P; ++j) {
          trial2_theta[j] = params_inout[j] + delta1[j] + 0.5 * delta2[j];
        }
        std::vector<double> trial2_re(n_guard, 0.0), trial2_im(cmplx ? n_guard : 0, 0.0);
        guard_eval->eval_log_psi(trial2_theta.data(), trial2_re.data(), cmplx ? trial2_im.data() : nullptr);

        double ess2 = 0.0, def2 = 1.0e30;
        const bool ok2 = eval_trial_metrics(base_re, base_im, trial2_re, trial2_im, ess2, def2);

        const bool ess_ok = (cfg_.geodesic_guard.min_ess <= 0.0) || (ess2 >= cfg_.geodesic_guard.min_ess);
        const bool def_ok = (cfg_.geodesic_guard.max_defect <= 0.0) || (def2 <= cfg_.geodesic_guard.max_defect);
        bool accept_geo = ok2 && ess_ok && def_ok;

        bool ok1 = false;
        double ess1 = 0.0, def1 = 1.0e30;
        if (cfg_.geodesic_compare_tangent) {
          std::vector<double> trial1_theta(P, 0.0);
          for (std::size_t j = 0; j < P; ++j)
            trial1_theta[j] = params_inout[j] + delta1[j];
          std::vector<double> trial1_re(n_guard, 0.0), trial1_im(cmplx ? n_guard : 0, 0.0);
          guard_eval->eval_log_psi(trial1_theta.data(), trial1_re.data(), cmplx ? trial1_im.data() : nullptr);
          ok1 = eval_trial_metrics(base_re, base_im, trial1_re, trial1_im, ess1, def1);
          const bool abs_ok = ok2 && ess_ok && def_ok;
          accept_geo = ok2 && (ess2 >= 0.5) &&
                       (!ok1 || ((def2 <= def1 * 1.05 + 1.0e-3) && (ess2 >= 0.95 * ess1) &&
                                 (abs_ok || (def2 < def1 && ess2 >= 0.98 * ess1))));
        }

        geo_diag.step_fraction = 1.0;
        if (accept_geo) {
          for (std::size_t j = 0; j < P; ++j)
            delta_theta[j] = delta1[j] + 0.5 * delta2[j];
          geo_diag.ess = ess2;
          geo_diag.defect = def2;
          geo_diag.backtracks = 0;
          has_exec_metrics = true;
          exec_ok = ok2;
          exec_ess = ess2;
          exec_def = def2;
        } else {
          delta_theta = delta1;
          geo_diag.accel_scale = 0.0;
          geo_diag.backtracks = 1;
          if (cfg_.geodesic_compare_tangent) {
            geo_diag.ess = ess1;
            geo_diag.defect = def1;
            has_exec_metrics = true;
            exec_ok = ok1;
            exec_ess = ess1;
            exec_def = def1;
          } else {
            geo_diag.ess = ess2;
            geo_diag.defect = def2;
            has_exec_metrics = true;
            exec_ok = ok2;
            exec_ess = ess2;
            exec_def = def2;
          }
        }
      }
    }
  }

  // Unified Manifold-Defect Adaptive FS Trust-Region probe for K=1 (or skipped K=2):
  if (cfg_.adaptive_fs_tr && !has_exec_metrics && guard_eval != nullptr && delta1_feff_norm > 1.0e-30) {
    std::vector<double> base_re(n_guard, 0.0), base_im(cmplx ? n_guard : 0, 0.0);
    guard_eval->eval_log_psi(params_inout, base_re.data(), cmplx ? base_im.data() : nullptr);
    std::vector<double> trial1_theta(P, 0.0);
    for (std::size_t j = 0; j < P; ++j)
      trial1_theta[j] = params_inout[j] + delta1[j];
    std::vector<double> trial1_re(n_guard, 0.0), trial1_im(cmplx ? n_guard : 0, 0.0);
    guard_eval->eval_log_psi(trial1_theta.data(), trial1_re.data(), cmplx ? trial1_im.data() : nullptr);
    exec_ok = eval_trial_metrics(base_re, base_im, trial1_re, trial1_im, exec_ess, exec_def);
    has_exec_metrics = true;
    geo_diag.ess = exec_ess;
    geo_diag.defect = exec_def;
  }

  double next_adaptive_nc = state_.adaptive_nc;
  if (cfg_.adaptive_fs_tr && has_exec_metrics) {
    const double target_def = cfg_.adaptive_fs_target_defect;
    const double min_ess_tr = cfg_.adaptive_fs_min_ess;
    if (!exec_ok || exec_def > 2.0 * target_def || exec_ess < min_ess_tr) {
      next_adaptive_nc = std::max(cfg_.adaptive_fs_nc_min, state_.adaptive_nc * cfg_.adaptive_fs_shrink);
      if (!exec_ok || exec_ess < 0.5 || exec_def > 4.0 * target_def) {
        for (std::size_t j = 0; j < P; ++j)
          delta_theta[j] *= 0.5;
        geo_diag.step_fraction *= 0.5;
      }
    } else if (exec_def < 0.75 * target_def && exec_ess >= std::min(0.99, min_ess_tr + 0.04) && s_k < 0.99) {
      next_adaptive_nc = std::min(cfg_.adaptive_fs_nc_max, state_.adaptive_nc * cfg_.adaptive_fs_grow);
    }
  }

  // Decoupled anti-windup velocity write-back `s_buf = min(1, gamma_aw * s_k)`:
  const double s_buf =
      oos_invalid ? 0.0
                  : (cfg_.constrain_momentum
                         ? ((cfg_.anti_windup_factor > 0.0) ? std::min(1.0, cfg_.anti_windup_factor * s_k) : 1.0)
                         : 1.0);

  if (!oos_invalid && cfg_.weight_decay > 0.0 && cfg_.weight_decay_mode != WeightDecayMode::None) {
    std::vector<double> w_wd;
    compute_raw_wd_target(cfg_.weight_decay_mode, params_inout, wd_mask_, state_.anchor_params, estimator_.blocks(), P,
                          w_wd);
    const double wd_coeff = std::min(eff_lr * cfg_.weight_decay, 0.5);
    if (cfg_.weight_decay_mode == WeightDecayMode::Decoupled) {
      core::linalg::axpy(P, -wd_coeff, w_wd.data(), delta_theta.data());
    } else {
      std::vector<double> v_wd;
      project_nullspace_orthogonal(O_bar_r.matrix_view(), w_wd.data(), v_wd);
      core::linalg::axpy(P, -wd_coeff, v_wd.data(), delta_theta.data());
    }
  }
  if (!oos_invalid && cfg_.det_weights_wd > 0.0 && !det_weight_spans_.empty()) {
    const double dw_coeff = std::min(eff_lr * cfg_.det_weights_wd, 0.5);
    for (const auto& sp : det_weight_spans_) {
      const std::size_t end = std::min(sp.first + sp.second, P);
      for (std::size_t j = sp.first; j < end; ++j) {
        delta_theta[j] -= dw_coeff * params_inout[j];
      }
    }
  }

  const bool finite_ok =
      !oos_invalid && std::isfinite(loss_re) && all_finite(delta_theta.data(), P) && all_finite(v_raw.data(), P);

  OptimizerStepStats st;
  st.step = t;
  st.loss_re = loss_re;
  st.variance = clipped_variance;
  st.learning_rate = eff_lr;
  st.damping = lam_t;
  st.momentum = mu_t;
  st.alpha = alpha_t;
  st.trust_scale = s_k;
  st.buffer_scale = s_buf;
  st.norm_constraint = nc_t;
  st.step_norm = step_norm;
  st.fs_norm_sq = ar_uk_sq;
  st.precond_norm_sq = q_metric;
  st.oos_fs_norm = oos_fs_norm;
  st.rnc = geo_diag;

  if (finite_ok) {
    if (cfg_.adaptive_fs_tr) {
      state_.adaptive_nc = next_adaptive_nc;
    }
    core::linalg::axpy(P, 1.0, delta_theta.data(), params_inout);
    for (std::size_t j = 0; j < P; ++j) {
      state_.velocity[j] = s_buf * v_raw[j];
    }
    if (use_ring) {
      const bool capture_ref = (ring_len_ == 0 || ring_m_diag_ref_.size() != P);
      ring_len_ = ring_L;
      ring_next_slot_ = (ring_s_cur + 1) % cfg_.ring_slots;
      ring_last_id_w_ = id_w;
      if (capture_ref) {
        ring_m_diag_ref_ = m_diag;
      }
      const double fs_live = (oos_fs_norm > 0.0) ? oos_fs_norm : (eff_lr * s_k * std::sqrt(std::max(ar_uk_sq, 0.0)));
      last_step_fs_norm_ = fs_live;
      if (ring_s_cur < ring_step_fs_sq_.size()) {
        ring_step_fs_sq_[ring_s_cur] = fs_live * fs_live;
      }
    }
  } else {
    if (cfg_.adaptive_fs_tr && state_.adaptive_nc > 0.0) {
      state_.adaptive_nc = std::max(cfg_.adaptive_fs_nc_min, state_.adaptive_nc * cfg_.adaptive_fs_shrink);
    }
    state_.ekfac_diag_ema = ekfac_ema_backup;
    state_.ekfac_step = ekfac_step_backup;
    state_.adaptive_var = adaptive_var_backup;
    if (use_ring)
      flush_ring();
    st.nan_rolled_back = true;
  }

  ++state_.step;
  return st;
}

OptimizerStepStats EkSpringOptimizer::step_wavefunction(Wavefunction& wf,
                                                        core::ConstMatrixView positions,
                                                        const double* local_energy_re,
                                                        const double* local_energy_im,
                                                        std::uint64_t base_seed,
                                                        int num_threads,
                                                        const double* smc_weights) {
  const std::size_t B = positions.rows();
  const std::size_t P = wf.num_params();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf.system().ndim);
  const bool cmplx = wf.is_complex();

  LocalEnergyClipResult clip =
      clip_and_center_local_energies(local_energy_re, local_energy_im, B, cmplx, cfg_.clip_local_energy,
                                     cfg_.clip_from_median, cfg_.center_at_clipped_energy, smc_weights);

  const bool update_cov =
      !cfg_.centered_marginal_kfac && (cfg_.should_update_cov(state_.step) || !estimator_.eigenbases_ready());
  if (update_cov)
    estimator_.begin_batch();

  const int nthreads = num_threads > 0 ? num_threads : core::max_threads();
  const std::size_t nt = static_cast<std::size_t>(std::max(nthreads, 1));
  if (update_cov && nt > 1 && B > 1) {
    if (thread_accs_.size() < nt) {
      const std::size_t old_sz = thread_accs_.size();
      thread_accs_.resize(nt);
      for (std::size_t t = old_sz; t < nt; ++t)
        thread_accs_[t].init(estimator_.blocks(), P);
    }
    for (std::size_t t = 0; t < nt; ++t)
      thread_accs_[t].begin_batch();
  }

  O_re_buf_.resize({B, P}, false);
  if (cmplx)
    O_im_buf_.resize({B, P}, false);
  std::vector<double> log_psi0_buf(B, 0.0);

  core::parallel_for_walkers(
      B, base_seed, static_cast<std::uint64_t>(state_.step),
      [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
        core::ConstMatrixView R_w(positions.row_ptr(w), ne, nd);
        KfacBlockAccumulator* sink = nullptr;
        if (update_cov) {
          sink = (nt <= 1 || B <= 1)
                     ? static_cast<KfacBlockAccumulator*>(&estimator_)
                     : static_cast<KfacBlockAccumulator*>(&thread_accs_[static_cast<std::size_t>(core::thread_id())]);
        }
        const PsiVal pv = wf.eval_param_grad(R_w, O_re_buf_.matrix_view().row_ptr(w),
                                             cmplx ? O_im_buf_.matrix_view().row_ptr(w) : nullptr, arena, sink);
        log_psi0_buf[w] = pv.log_abs;
      },
      core::global_arena_pool(), nthreads, core::WalkerSchedule::kStatic);

  if (update_cov && nt > 1 && B > 1) {
    for (std::size_t t = 0; t < nt; ++t)
      estimator_.merge_batch_from(thread_accs_[t]);
  }

  std::vector<double> grad_all(P, 0.0);
  const double ref_re = cfg_.center_at_clipped_energy ? clip.clipped_mean_re : clip.mean_re;
  std::vector<double> w_re(B, 0.0);
  for (std::size_t i = 0; i < B; ++i)
    w_re[i] = (cmplx ? 2.0 : 1.0) * clip.weights[i] * (clip.clipped_re[i] - ref_re);
  {
    core::linalg::ScopedBlasSingleThread blas_guard;
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_re_buf_.matrix_view(), w_re.data(), grad_all.data(), 1.0,
                       0.0);
    if (cmplx) {
      std::vector<double> w_im(B, 0.0);
      for (std::size_t i = 0; i < B; ++i)
        w_im[i] = 2.0 * clip.weights[i] * clip.clipped_im[i];
      core::linalg::gemv(core::linalg::Transpose::kTrans, O_im_buf_.matrix_view(), w_im.data(), grad_all.data(), 1.0,
                         1.0);
    }
  }

  // Subsample selection (`JitteredStratified` vs `Contiguous`, `ekspring.py:228-253`):
  const std::size_t r = std::min(B, std::max<std::size_t>(cfg_.subsample_size, 1));
  std::vector<std::size_t> sub_idx(r);
  if (cfg_.subsample_mode == SubsampleMode::JitteredStratified && r < B) {
    core::PCG64 sub_rng = core::PCG64::for_walker(base_seed, static_cast<std::uint64_t>(state_.step), 0xE459ULL);
    for (std::size_t i = 0; i < r; ++i) {
      const std::size_t s0 = (i * B) / r;
      const std::size_t s1 = std::max(s0 + 1, ((i + 1) * B) / r);
      sub_idx[i] = s0 + static_cast<std::size_t>(sub_rng.bounded_u64(s1 - s0));
    }
  } else {
    const std::size_t offset = (static_cast<std::size_t>(state_.step) * r) % B;
    for (std::size_t i = 0; i < r; ++i)
      sub_idx[i] = (offset + i) % B;
  }

  core::Tensor<double> O_sub_re({r, P}, false);
  core::Tensor<double> O_sub_im;
  if (cmplx)
    O_sub_im.resize({r, P}, false);
  for (std::size_t i = 0; i < r; ++i) {
    const std::size_t w = sub_idx[i];
    std::memcpy(O_sub_re.matrix_view().row_ptr(i), O_re_buf_.matrix_view().row_ptr(w), P * sizeof(double));
    if (cmplx) {
      std::memcpy(O_sub_im.matrix_view().row_ptr(i), O_im_buf_.matrix_view().row_ptr(w), P * sizeof(double));
    }
  }

  // Strictly disjoint out-of-sample walker scores for `use_oos_trust_region` & `geodesic_oos_guard`
  // (zero extra VJP pass!):
  core::Tensor<double> O_oos_re;
  core::Tensor<double> O_oos_im;
  std::vector<std::size_t> oos_idx;
  if ((cfg_.use_oos_trust_region || cfg_.geodesic_oos_guard) && B > r) {
    const std::size_t oos_target = (cfg_.oos_subsample_size > 0) ? cfg_.oos_subsample_size : r;
    const std::size_t r_oos = std::min(oos_target, B - r);
    oos_idx.reserve(r_oos);
    if (cfg_.subsample_mode == SubsampleMode::JitteredStratified && r_oos == r && B >= 2 * r) {
      core::PCG64 oos_rng = core::PCG64::for_walker(base_seed, static_cast<std::uint64_t>(state_.step), 0x005F5ULL);
      for (std::size_t i = 0; i < r; ++i) {
        const std::size_t s0 = (i * B) / r;
        const std::size_t s1 = std::max(s0 + 1, ((i + 1) * B) / r);
        const std::size_t len = s1 - s0;
        const std::size_t j1 = sub_idx[i] - s0;
        const std::size_t shift = (len > 1) ? (1 + static_cast<std::size_t>(oos_rng.bounded_u64(len - 1))) : 0;
        oos_idx.push_back(s0 + ((j1 + shift) % len));
      }
    } else if (cfg_.subsample_mode == SubsampleMode::Contiguous && B >= r + r_oos) {
      const std::size_t offset = ((static_cast<std::size_t>(state_.step) * r) + r) % B;
      for (std::size_t i = 0; i < r_oos; ++i)
        oos_idx.push_back((offset + i) % B);
    } else {
      std::vector<uint8_t> is_sub(B, 0);
      for (std::size_t w : sub_idx)
        is_sub[w] = 1;
      std::vector<std::size_t> comp;
      comp.reserve(B - r);
      for (std::size_t w = 0; w < B; ++w) {
        if (!is_sub[w])
          comp.push_back(w);
      }
      if (r_oos == comp.size()) {
        oos_idx = std::move(comp);
      } else {
        core::PCG64 oos_rng = core::PCG64::for_walker(base_seed, static_cast<std::uint64_t>(state_.step), 0x005F5ULL);
        for (std::size_t i = 0; i < r_oos; ++i) {
          const std::size_t s0 = (i * comp.size()) / r_oos;
          const std::size_t s1 = std::max(s0 + 1, ((i + 1) * comp.size()) / r_oos);
          oos_idx.push_back(comp[s0 + static_cast<std::size_t>(oos_rng.bounded_u64(s1 - s0))]);
        }
      }
    }
    O_oos_re.resize({oos_idx.size(), P}, false);
    if (cmplx)
      O_oos_im.resize({oos_idx.size(), P}, false);
    for (std::size_t i = 0; i < oos_idx.size(); ++i) {
      const std::size_t w = oos_idx[i];
      std::memcpy(O_oos_re.matrix_view().row_ptr(i), O_re_buf_.matrix_view().row_ptr(w), P * sizeof(double));
      if (cmplx) {
        std::memcpy(O_oos_im.matrix_view().row_ptr(i), O_im_buf_.matrix_view().row_ptr(w), P * sizeof(double));
      }
    }
  }

  std::vector<double> theta(P, 0.0);
  wf.get_params(theta.data());

  const std::int64_t min_geo_step = cfg_.geodesic_self_curvature
                                        ? std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 0)
                                        : std::max<std::int64_t>(cfg_.geodesic_warmup_steps, 1);
  const bool need_geo_eval = (cfg_.use_geodesic && state_.step >= min_geo_step) || cfg_.adaptive_fs_tr;
  std::unique_ptr<IndexedWavefunctionCurveEvaluator> sub_eval;
  std::unique_ptr<IndexedWavefunctionCurveEvaluator> oos_eval;
  if (need_geo_eval) {
    const std::size_t b_geo =
        (cfg_.geodesic_full_batch_vjp && !cmplx)
            ? ((cfg_.geodesic_vjp_batch_size > 0) ? std::min<std::size_t>(B, cfg_.geodesic_vjp_batch_size) : B)
            : 0;
    sub_eval = std::make_unique<IndexedWavefunctionCurveEvaluator>(
        wf, positions, sub_idx.data(), r, nthreads, b_geo, theta.data(), log_psi0_buf.data(),
        (!cmplx && b_geo > 0) ? O_re_buf_.matrix_view() : core::ConstMatrixView{});
    if (cfg_.geodesic_oos_guard && !oos_idx.empty()) {
      oos_eval = std::make_unique<IndexedWavefunctionCurveEvaluator>(wf, positions, oos_idx.data(), oos_idx.size(),
                                                                     nthreads, 0, theta.data(), log_psi0_buf.data());
    }
  }

  OptimizerStepStats st = step_from_subsample(
      theta.data(), grad_all.data(), O_sub_re.matrix_view(), cmplx ? O_sub_im.matrix_view() : core::ConstMatrixView{},
      B, update_cov, clip.mean_re, clip.clipped_variance, &clip, sub_idx.data(), sub_eval.get(), false,
      O_oos_re.empty() ? core::ConstMatrixView{} : O_oos_re.matrix_view(),
      O_oos_im.empty() ? core::ConstMatrixView{} : O_oos_im.matrix_view(), oos_eval.get());
  st.loss_im = clip.mean_im;
  wf.set_params(theta.data());
  return st;
}

}  // namespace ferminet::opt
