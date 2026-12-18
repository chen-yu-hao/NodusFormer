#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/opt/gram.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::opt {

struct RncConfig {
  int order = 1;                       ///< `1`, `2`, or `3`
  double max_accel_ratio = 0.5;        ///< `||0.5 Delta_2||_D <= max_accel_ratio * ||Delta_1||_D`
  double max_k3_ratio = 0.25;          ///< `||(1/6) Delta_3||_D <= max_k3_ratio * ||Delta_1||_D`
  bool k3_tangent_rotation = false;    ///< Include Riemannian tangent-basis rotation HVP in `K=3`
  double min_ess = 0.85;               ///< Minimum normalized importance-sampling ESS (`<=0` disables)
  double max_defect = 0.5;             ///< Maximum relative manifold linearization defect (`<=0` disables)
  int max_backtracks = 3;              ///< Maximum forward-only backtracking shrink steps
  double backtrack_factor = 0.5;       ///< Shrink factor `beta_bt in (0, 1)`
  double min_step_fraction = 0.125;    ///< Minimum step fraction `alpha_min`
  std::int64_t warmup_steps = 0;       ///< Gate RNC ON when `step >= warmup_steps`
};

struct RncDiagnostics {
  double step_fraction = 1.0;
  double ess = 1.0;
  double defect = 0.0;
  double accel_scale = 0.0;
  double d2_norm_sq = 0.0;
  double k3_scale = 0.0;
  double d3_norm_sq = 0.0;
  int backtracks = 0;
};

/// Abstract directional-derivative & forward log-wavefunction evaluator for RNC ($K=1,2,3$),
/// K-SPRING ($K=2$), and EK-SPRING cross-step polarized geodesic updates.
class RncCurveEvaluator {
 public:
  virtual ~RncCurveEvaluator() = default;

  virtual std::size_t num_walkers() const noexcept = 0;
  virtual std::size_t num_params() const noexcept = 0;
  virtual bool is_complex() const noexcept = 0;

  /// Forward-only evaluation of `ln Psi(x_i; theta)` for all `B` walkers (`log_im_out` optional if real).
  virtual void eval_log_psi(const double* theta,
                            double* log_re_out,
                            double* log_im_out) const = 0;

  /// Bilinear directional second derivative `f2[i] = D^2 ln Psi(x_i; theta)[v1, v2]`.
  /// Covers both standard single-direction `v1 == v2 == Delta_1` and EK-SPRING cross-step
  /// polarized `v1 = v_bar_{k-1}, v2 = Delta_1`.
  virtual void eval_d2_log_psi(const double* theta,
                               const double* v1,
                               const double* v2,
                               double* f2_re_out,
                               double* f2_im_out) const = 0;

  /// Optional full-batch VJP geodesic curvature force `g_geo = Cov_{B_geo}[nabla log|psi|, f2]` (`[P]`).
  /// Returns `true` if supported and populated `g_geo_out[0..P-1]`, `false` to use legacy `eval_d2_log_psi`.
  virtual bool eval_full_batch_d2_vjp(const double* /*theta*/,
                                      const double* /*v1*/,
                                      const double* /*v2*/,
                                      double /*clip_mad*/,
                                      double* /*g_geo_out*/) const {
    return false;
  }

  /// Third directional derivative along quadratic curve `gamma_2(s) = theta + s*delta1 + 0.5*s^2*delta2`:
  /// `f3[i] = (d^3 / ds^3) ln Psi(x_i; gamma_2(s)) |_{s=0} = D^3 ln Psi[delta1^3] + 3 D^2 ln Psi[delta1, delta2]`.
  virtual void eval_d3_curve_log_psi(const double* theta,
                                     const double* delta1,
                                     const double* delta2,
                                     double* f3_re_out,
                                     double* f3_im_out) const = 0;

  /// Reverse-over-forward HVP `hvp_out = (d/ds) (sum_i (alpha_re[i] nabla Re ln Psi_i + alpha_im[i] nabla Im ln Psi_i))(theta + s*delta1) |_{s=0}`
  /// used when `rnc_k3_tangent_rotation == true`.
  virtual void eval_weighted_hvp(const double* theta,
                                 const double* delta1,
                                 const double* alpha_re,
                                 const double* alpha_im,
                                 double* hvp_out) const = 0;
};

/// Concrete `RncCurveEvaluator` wrapping any `ferminet::Wavefunction` and walker batch `positions` (`[B, D]`).
/// Uses exact analytical `eval_param_grad` first-derivative stencils (`O(h^2)` / `O(h^4)` -> `< 1e-11` accuracy)
/// while restoring the wavefunction's original parameters on return!
class WavefunctionCurveEvaluator final : public RncCurveEvaluator {
 public:
  /// Optional cached `(cached_theta, cached_log_psi0[B], cached_O_re[B,P])` must remain valid and
  /// unmodified for the evaluator's lifetime when provided.
  WavefunctionCurveEvaluator(Wavefunction& wf,
                             core::ConstMatrixView positions,
                             int num_threads = 0,
                             const double* cached_theta = nullptr,
                             const double* cached_log_psi0 = nullptr,
                             core::ConstMatrixView cached_O_re = {}) noexcept
      : wf_(wf),
        positions_(positions),
        num_threads_(num_threads),
        cached_theta_(cached_theta),
        cached_log_psi0_(cached_log_psi0),
        cached_O_re_(cached_O_re) {}

  std::size_t num_walkers() const noexcept override { return positions_.rows(); }
  std::size_t num_params() const noexcept override { return wf_.num_params(); }
  bool is_complex() const noexcept override { return wf_.is_complex(); }

  void eval_log_psi(const double* theta,
                    double* log_re_out,
                    double* log_im_out) const override;

  void eval_d2_log_psi(const double* theta,
                       const double* v1,
                       const double* v2,
                       double* f2_re_out,
                       double* f2_im_out) const override;

  bool eval_full_batch_d2_vjp(const double* theta,
                              const double* v1,
                              const double* v2,
                              double clip_mad,
                              double* g_geo_out) const override;

  void eval_d3_curve_log_psi(const double* theta,
                             const double* delta1,
                             const double* delta2,
                             double* f3_re_out,
                             double* f3_im_out) const override;

  void eval_weighted_hvp(const double* theta,
                         const double* delta1,
                         const double* alpha_re,
                         const double* alpha_im,
                         double* hvp_out) const override;

 private:
  Wavefunction& wf_;
  core::ConstMatrixView positions_;
  int num_threads_ = 0;
  const double* cached_theta_ = nullptr;
  const double* cached_log_psi0_ = nullptr;
  core::ConstMatrixView cached_O_re_{};
};

/// Forward-only importance-sampling ESS & manifold-defect backtracking curve search (`rnc.py:553-687`):
/// Evaluates `theta_K(alpha) = theta + alpha * delta1 + 0.5 * alpha^2 * delta2 + (1/6) * alpha^3 * delta3`
/// for `alpha <- max(alpha * backtrack_factor, min_step_fraction)` up to `max_backtracks` steps.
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
                            RncDiagnostics& diag_out);

/// Assemble complete RNC-SPRING parameter step `delta_theta_out[0..P-1]` for `K in {1, 2, 3}` (`rnc.py`),
/// reusing `GramWorkspace` (`spd_factor` & `gauge_cache`) with zero extra Cholesky factorizations!
RncDiagnostics compute_rnc_spring_step(const RncConfig& cfg,
                                       std::int64_t step,
                                       const double* theta_base,
                                       const double* delta1,
                                       const double* o_bar_delta1,
                                       const GramWorkspace& ws,
                                       const RncCurveEvaluator* evaluator,
                                       double* delta_theta_out);

}  // namespace ferminet::opt
