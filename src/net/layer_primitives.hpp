#pragma once

#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/pair_rbf.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net::detail {

inline constexpr double kDefaultRmsNormEps = 1e-5;
inline constexpr std::size_t kNumRbfPerSpin = kNfNumRbfPerSpin;
inline constexpr std::size_t kPairFeatDim = kNfPairFeatDim;

inline double stable_sigmoid(double x) noexcept {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

inline double eval_silu(double x) noexcept {
  return x * stable_sigmoid(x);
}

/// Smooth `s(r) = log(1 + r) / r` and 1st/2nd radial derivatives wrt `r` (matches `src/net/features.cpp`).
inline void rescale_scale_and_derivs(double r, double& s, double& ds, double& d2s) noexcept {
  if (r < 1e-4) {
    const double r2 = r * r;
    const double r3 = r2 * r;
    const double r4 = r2 * r2;
    const double r5 = r4 * r;
    const double r6 = r3 * r3;
    s = 1.0 - 0.5 * r + (1.0 / 3.0) * r2 - 0.25 * r3 + 0.2 * r4 - (1.0 / 6.0) * r5 + (1.0 / 7.0) * r6;
    ds = -0.5 + (2.0 / 3.0) * r - 0.75 * r2 + 0.8 * r3 - (5.0 / 6.0) * r4 + (6.0 / 7.0) * r5;
    d2s = (2.0 / 3.0) - 1.5 * r + 2.4 * r2 - (10.0 / 3.0) * r3 + (30.0 / 7.0) * r4;
  } else {
    const double lp = std::log1p(r);
    const double inv_r = 1.0 / r;
    const double inv_1pr = 1.0 / (1.0 + r);
    s = lp * inv_r;
    ds = (inv_1pr - s) * inv_r;
    d2s = (2.0 * lp * inv_r - (2.0 + 3.0 * r) * inv_1pr * inv_1pr) * inv_r * inv_r;
  }
}

/// Evaluate 16 smooth C^infinity RBF values (and optional d1, d2 wrt u = r^2).
inline void eval_rbf_16(double u,
                        bool core_rbf,
                        double* vals,
                        double* d1 = nullptr,
                        double* d2 = nullptr) noexcept {
  if (core_rbf) {
    for (int k = 0; k < static_cast<int>(kNumRbfPerSpin); ++k) {
      eval_rbf_single_hd<double, true>(k, u, vals[k], d1 ? &d1[k] : nullptr, d2 ? &d2[k] : nullptr);
    }
  } else {
    for (int k = 0; k < static_cast<int>(kNumRbfPerSpin); ++k) {
      eval_rbf_single_hd<double, false>(k, u, vals[k], d1 ? &d1[k] : nullptr, d2 ? &d2[k] : nullptr);
    }
  }
}

inline void eval_rbf_16(double u,
                        double* vals,
                        double* d1 = nullptr,
                        double* d2 = nullptr) noexcept {
  eval_rbf_16(u, false, vals, d1, d2);
}

/// Pair metric Jacobians for `v = R[j] - R[i]`:
/// `Ji[c][a] = d v_a / d r~_{i, c}`, `Jj[c][a] = d v_a / d r~_{j, c}`.
inline void get_pair_jacobians(std::size_t i,
                               std::size_t j,
                               const double* metric_chol_LT,
                               double Ji[3][3],
                               double Jj[3][3]) noexcept {
  if (!metric_chol_LT) {
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = (c == a) ? -1.0 : 0.0;
        Jj[c][a] = (c == a) ? 1.0 : 0.0;
      }
    }
  } else {
    const double* Li = metric_chol_LT + i * 9;
    const double* Lj = metric_chol_LT + j * 9;
    for (int c = 0; c < 3; ++c) {
      for (int a = 0; a < 3; ++a) {
        Ji[c][a] = -Li[a * 3 + c];
        Jj[c][a] = Lj[a * 3 + c];
      }
    }
  }
}

/// Primal RMSNorm: `Y = scale * X * rsqrt(mean(X^2) + eps)` (`X` and `Y` may alias).
inline void apply_rmsnorm_primal(core::ConstMatrixView X,
                                 const double* scale,
                                 core::MatrixView<double> Y,
                                 double eps = kDefaultRmsNormEps) noexcept {
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  if (T == 0 || C == 0) return;
  const double inv_c = 1.0 / static_cast<double>(C);
  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    double* yr = Y.row_ptr(t);
    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xr[c] * xr[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + eps);
    for (std::size_t c = 0; c < C; ++c) yr[c] = scale[c] * xr[c] * s;
  }
}

/// Single-row RMSNorm in-place: `x = scale * x * rsqrt(mean(x^2) + eps)`.
inline void apply_rmsnorm_row_inplace(double* x,
                                      const double* scale,
                                      std::size_t C,
                                      double eps = kDefaultRmsNormEps) noexcept {
  if (C == 0) return;
  const double inv_c = 1.0 / static_cast<double>(C);
  double ms = 0.0;
  for (std::size_t c = 0; c < C; ++c) ms += x[c] * x[c];
  const double s = 1.0 / std::sqrt(ms * inv_c + eps);
  for (std::size_t c = 0; c < C; ++c) x[c] = scale[c] * x[c] * s;
}

/// Exact Forward-Laplacian RMSNorm for any JetView (supports in-place `X.data() == Y.data()`).
inline void apply_rmsnorm_jet(core::jet::ConstJetView X,
                              const double* scale,
                              core::jet::JetView<double> Y,
                              core::Arena& arena,
                              double eps = kDefaultRmsNormEps) {
  core::ArenaScope scope(arena);
  const std::size_t D = X.coord_dim();
  const std::size_t T = X.num_tokens();
  const std::size_t C = X.channels();
  if (T == 0 || C == 0) return;
  const double inv_c = 1.0 / static_cast<double>(C);

  double* y_unit = arena.alloc<double>(C);
  double* sum_ag = arena.alloc<double>(C);

  for (std::size_t t = 0; t < T; ++t) {
    const double* x = X.val_matrix().row_ptr(t);
    const double* lx = X.lap_matrix().row_ptr(t);
    double* y_out = Y.val_matrix().row_ptr(t);
    double* ly_out = Y.lap_matrix().row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += x[c] * x[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + eps);

    double beta = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = x[c] * s;
      y_unit[c] = yu;
      y_out[c] = scale[c] * yu;
      beta += yu * lx[c];
      sum_ag[c] = 0.0;
    }
    beta *= inv_c;

    double sum_quad = 0.0;
    for (std::size_t k = 0; k < D; ++k) {
      const double* gk = X.grad_matrix(k).row_ptr(t);
      double a = 0.0;
      double g2 = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        a += y_unit[c] * gk[c];
        g2 += gk[c] * gk[c];
      }
      a *= inv_c;
      g2 *= inv_c;
      sum_quad += 3.0 * a * a - g2;

      double* dyk = Y.grad_matrix(k).row_ptr(t);
      for (std::size_t c = 0; c < C; ++c) {
        const double g = gk[c];
        sum_ag[c] += a * g;
        dyk[c] = scale[c] * s * (g - y_unit[c] * a);
      }
    }

    const double s2 = s * s;
    for (std::size_t c = 0; c < C; ++c) {
      const double lu =
          s * (lx[c] - y_unit[c] * beta) + s2 * (y_unit[c] * sum_quad - 2.0 * sum_ag[c]);
      ly_out[c] = scale[c] * lu;
    }
  }
}

/// Reverse-mode VJP of RMSNorm: `y = scale * (x * s)`, `s = rsqrt(mean(x^2) + eps)`.
inline void apply_rmsnorm_vjp(core::ConstMatrixView X,
                              const double* scale,
                              core::ConstMatrixView dY,
                              core::MatrixView<double> dX,
                              double* dscale,
                              bool accumulate_dx,
                              KfacBlockAccumulator* kfac_acc,
                              std::size_t blk_scale,
                              core::Arena& arena,
                              double eps = kDefaultRmsNormEps) {
  core::ArenaScope scope(arena);
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  if (C == 0) return;
  const double inv_c = 1.0 / static_cast<double>(C);
  double* ds_local = kfac_acc ? arena.alloc_zero<double>(C) : nullptr;

  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    const double* dyr = dY.row_ptr(t);
    double* dxr = dX.row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) ms += xr[c] * xr[c];
    const double s = 1.0 / std::sqrt(ms * inv_c + eps);

    double dot = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xr[c] * s;
      const double ds = dyr[c] * yu;
      if (dscale) dscale[c] += ds;
      if (ds_local) ds_local[c] += ds;
      dot += (dyr[c] * scale[c]) * yu;
    }
    const double coeff = dot * inv_c;
    for (std::size_t c = 0; c < C; ++c) {
      const double yu = xr[c] * s;
      const double val = s * (dyr[c] * scale[c] - yu * coeff);
      dxr[c] = accumulate_dx ? (dxr[c] + val) : val;
    }
  }
  if (kfac_acc) {
    kfac_acc->accumulate_diagonal(blk_scale, ds_local, nullptr, C);
  }
}

/// Reusable reverse-mode closure tape for dynamic network evaluation graphs.
class BackwardTape {
 public:
  template <typename Fn>
  void push(Fn&& fn) {
    ops_.emplace_back(std::forward<Fn>(fn));
  }

  void run_reverse() {
    for (auto it = ops_.rbegin(); it != ops_.rend(); ++it) {
      (*it)();
    }
  }

  void clear() noexcept { ops_.clear(); }
  bool empty() const noexcept { return ops_.empty(); }

 private:
  std::vector<std::function<void()>> ops_;
};

}  // namespace ferminet::net::detail
