#include "ferminet/opt/gram.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <numeric>

#include "ferminet/core/linalg.hpp"

#if defined(FERMINET_HAS_MKL_H)
#include <mkl_cblas.h>
#include <mkl_service.h>
#else
extern "C" {
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
void cblas_dsyrk(CBLAS_ORDER order, CBLAS_UPLO uplo, CBLAS_TRANSPOSE trans,
                 int n, int k, double alpha, const double* a, int lda,
                 double beta, double* c, int ldc);
void cblas_dgemm(CBLAS_ORDER order, CBLAS_TRANSPOSE transa, CBLAS_TRANSPOSE transb,
                 int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc);
}
#endif

namespace ferminet::opt {

GramMode resolve_gram_mode(GramMode requested,
                           std::size_t num_walkers,
                           bool is_complex,
                           std::size_t num_params,
                           std::size_t streaming_max_bytes,
                           std::size_t num_devices) noexcept {
  if (requested != GramMode::Auto) {
    return requested;
  }
  const std::size_t m_dev = (num_walkers / std::max<std::size_t>(num_devices, 1)) *
                            (is_complex ? 2 : 1);
  const double bytes = static_cast<double>(m_dev) * static_cast<double>(num_params) *
                       static_cast<double>(sizeof(double));
  if (bytes > static_cast<double>(streaming_max_bytes)) {
    return GramMode::Streaming;
  }
  return num_devices > 1 ? GramMode::Sharded : GramMode::Dense;
}

// -----------------------------------------------------------------------------
// WalkerScoreProvider implementations
// -----------------------------------------------------------------------------

void WalkerScoreProvider::weighted_backproject(const double* alpha_re,
                                               const double* alpha_im,
                                               double* param_out,
                                               std::size_t chunk_size) const {
  const std::size_t B = num_walkers();
  const std::size_t P = num_params();
  std::memset(param_out, 0, P * sizeof(double));
  if (B == 0 || P == 0) return;

  const std::size_t cs = chunk_size > 0 ? std::min(chunk_size, B) : std::min<std::size_t>(B, 64);
  core::Tensor<double> chunk_re({cs, P}, false);
  core::Tensor<double> chunk_im;
  if (is_complex()) {
    chunk_im.resize({cs, P}, false);
  }

  for (std::size_t w0 = 0; w0 < B; w0 += cs) {
    const std::size_t nw = std::min(cs, B - w0);
    core::MatrixView<double> v_re(chunk_re.data(), nw, P);
    core::MatrixView<double> v_im = is_complex()
                                        ? core::MatrixView<double>(chunk_im.data(), nw, P)
                                        : core::MatrixView<double>{};
    eval_chunk(w0, nw, v_re, v_im);
    core::linalg::gemv(core::linalg::Transpose::kTrans, v_re,
                       alpha_re + w0, param_out, 1.0, 1.0);
    if (is_complex() && alpha_im != nullptr) {
      core::linalg::gemv(core::linalg::Transpose::kTrans, v_im,
                         alpha_im + w0, param_out, 1.0, 1.0);
    }
  }
}

void MatrixScoreProvider::eval_chunk(std::size_t w_start,
                                     std::size_t count,
                                     core::MatrixView<double> O_re_out,
                                     core::MatrixView<double> O_im_out) const {
  const std::size_t P = O_re_.cols();
  for (std::size_t i = 0; i < count; ++i) {
    std::memcpy(O_re_out.row_ptr(i), O_re_.row_ptr(w_start + i), P * sizeof(double));
  }
  if (complex_ && !O_im_out.empty()) {
    for (std::size_t i = 0; i < count; ++i) {
      std::memcpy(O_im_out.row_ptr(i), O_im_.row_ptr(w_start + i), P * sizeof(double));
    }
  }
}

void MatrixScoreProvider::weighted_backproject(const double* alpha_re,
                                               const double* alpha_im,
                                               double* param_out,
                                               std::size_t chunk_size) const {
  (void)chunk_size;
  const std::size_t P = O_re_.cols();
  if (P == 0) return;
  core::linalg::gemv(core::linalg::Transpose::kTrans, O_re_,
                     alpha_re, param_out, 1.0, 0.0);
  if (complex_ && alpha_im != nullptr) {
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_im_,
                       alpha_im, param_out, 1.0, 1.0);
  }
}

void WavefunctionScoreProvider::eval_chunk(std::size_t w_start,
                                           std::size_t count,
                                           core::MatrixView<double> O_re_out,
                                           core::MatrixView<double> O_im_out) const {
  const std::size_t ne = wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf_.system().ndim);
  const bool cmplx = wf_.is_complex();

  core::parallel_for_walkers(
      count, seed_, step_,
      [&](std::size_t local_w, core::Arena& arena, core::PCG64& /*rng*/) {
        const std::size_t global_w = w_start + local_w;
        core::ConstMatrixView R_w(positions_.row_ptr(global_w), ne, nd);
        double* g_re = O_re_out.row_ptr(local_w);
        double* g_im = (cmplx && !O_im_out.empty()) ? O_im_out.row_ptr(local_w) : nullptr;
        wf_.eval_param_grad(R_w, g_re, g_im, arena, nullptr);
      },
      core::global_arena_pool(), num_threads_);
}

// -----------------------------------------------------------------------------
// ChanAccumulator
// -----------------------------------------------------------------------------

namespace {

void compute_batch_mean_and_m2_into(core::ConstMatrixView X,
                                    const double* weights,
                                    double w_b,
                                    std::vector<double>& mu_out,
                                    std::vector<double>& m2_out,
                                    bool accumulate_m2 = false) {
  const std::size_t B = X.rows();
  const std::size_t P = X.cols();
  mu_out.assign(P, 0.0);
  if (!accumulate_m2) {
    m2_out.assign(P, 0.0);
  }
  if (B == 0 || P == 0 || w_b <= 0.0) return;

  const double inv_wb = 1.0 / w_b;
#ifdef FERMINET_HAS_OPENMP
  if (B * P >= 32768) {
    // `256`-column tiles (`[B=1024, 256] = 2.0 MB`) fit inside L2/L3 cache so Pass 2 (`m2`) hits
    // on-chip cache and `124` tiles balance dynamically across all 56 cores!
    constexpr std::size_t kColTile = 256;
    const std::size_t n_tiles = (P + kColTile - 1) / kColTile;
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t t = 0; t < n_tiles; ++t) {
      const std::size_t c0 = t * kColTile;
      const std::size_t nc = std::min(kColTile, P - c0);
      double* mu_t = mu_out.data() + c0;
      double* m2_t = m2_out.data() + c0;
      for (std::size_t i = 0; i < B; ++i) {
        const double wi = weights[i] * inv_wb;
        if (wi <= 0.0) continue;
        const double* row = X.row_ptr(i) + c0;
#pragma omp simd
        for (std::size_t j = 0; j < nc; ++j) {
          mu_t[j] += wi * row[j];
        }
      }
      for (std::size_t i = 0; i < B; ++i) {
        const double wi = weights[i];
        if (wi <= 0.0) continue;
        const double* row = X.row_ptr(i) + c0;
#pragma omp simd
        for (std::size_t j = 0; j < nc; ++j) {
          const double d = row[j] - mu_t[j];
          m2_t[j] += wi * d * d;
        }
      }
    }
    return;
  }
#endif
  {
    core::linalg::ScopedBlasSingleThread guard;
    for (std::size_t i = 0; i < B; ++i) {
      const double wi = weights[i] * inv_wb;
      if (wi > 0.0) {
        core::linalg::axpy(P, wi, X.row_ptr(i), mu_out.data());
      }
    }
    for (std::size_t i = 0; i < B; ++i) {
      const double wi = weights[i];
      if (wi <= 0.0) continue;
      const double* row = X.row_ptr(i);
#pragma omp simd
      for (std::size_t j = 0; j < P; ++j) {
        const double d = row[j] - mu_out[j];
        m2_out[j] += wi * d * d;
      }
    }
  }
}

}  // namespace

void ChanAccumulator::update_batch(core::ConstMatrixView X, const double* weights) {
  const std::size_t B = X.rows();
  const std::size_t P = X.cols();
  if (B == 0 || P == 0) return;
  if (mean.size() != P) {
    mean.assign(P, 0.0);
    m2.assign(P, 0.0);
    weight_sum = 0.0;
  }

  double w_b = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    w_b += weights[i];
  }
  if (w_b <= 0.0) return;

  if (weight_sum <= 0.0) {
    compute_batch_mean_and_m2_into(X, weights, w_b, mean, m2, false);
    weight_sum = w_b;
    return;
  }

  std::vector<double> mu_b;
  std::vector<double> m2_b;
  compute_batch_mean_and_m2_into(X, weights, w_b, mu_b, m2_b, false);

  const double w_new = weight_sum + w_b;
  const double r_b = w_b / w_new;
  const double cross = (weight_sum * w_b) / w_new;
  for (std::size_t j = 0; j < P; ++j) {
    const double delta = mu_b[j] - mean[j];
    mean[j] += r_b * delta;
    m2[j] += m2_b[j] + cross * delta * delta;
  }
  weight_sum = w_new;
}

void ChanAccumulator::merge(const ChanAccumulator& other) {
  if (other.weight_sum <= 0.0) return;
  if (weight_sum <= 0.0) {
    *this = other;
    return;
  }
  const std::size_t P = mean.size();
  const double w_new = weight_sum + other.weight_sum;
  const double r_b = other.weight_sum / w_new;
  const double cross = (weight_sum * other.weight_sum) / w_new;
  for (std::size_t j = 0; j < P; ++j) {
    const double delta = other.mean[j] - mean[j];
    mean[j] += r_b * delta;
    m2[j] += other.m2[j] + cross * delta * delta;
  }
  weight_sum = w_new;
}

// -----------------------------------------------------------------------------
// GramWorkspace helper methods
// -----------------------------------------------------------------------------

namespace {

void nystrom_apply_operator(const GramWorkspace& ws, const double* x, double* ax_out) {
  const std::size_t M = ws.m_total;
  const std::size_t r = ws.nys_eigs.size();
  if (r == 0) {
    const double scale = (ws.nys_reg == NystromDiagReg::Projected) ? ws.damping : ws.nys_lam_perp;
    for (std::size_t i = 0; i < M; ++i) ax_out[i] = scale * x[i];
    return;
  }

  // ut_x = U^T * x ([r])
  std::vector<double> ut_x(r, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, ws.nys_U.matrix_view(),
                     x, ut_x.data(), 1.0, 0.0);

  if (ws.nys_reg == NystromDiagReg::Projected) {
    std::vector<double> scaled(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      scaled[k] = (ws.nys_eigs[k] + ws.damping) * ut_x[k];
    }
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, ws.nys_U.matrix_view(),
                       scaled.data(), ax_out, 1.0, 0.0);
  } else {
    // A_nys x = lam_perp * x + U * diag(lam_k + lam - lam_perp) * U^T x
    std::vector<double> diff(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      diff[k] = (ws.nys_eigs[k] + ws.damping - ws.nys_lam_perp) * ut_x[k];
    }
    for (std::size_t i = 0; i < M; ++i) {
      ax_out[i] = ws.nys_lam_perp * x[i];
    }
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, ws.nys_U.matrix_view(),
                       diff.data(), ax_out, 1.0, 1.0);
  }
}

void nystrom_direct_solve(const GramWorkspace& ws, const double* rhs, double* c_out) {
  const std::size_t M = ws.m_total;
  const std::size_t r = ws.nys_eigs.size();
  if (r == 0) {
    const double inv_l = (ws.nys_reg == NystromDiagReg::Projected)
                             ? 0.0
                             : (1.0 / std::max(ws.nys_lam_perp, 1.0e-30));
    for (std::size_t i = 0; i < M; ++i) c_out[i] = inv_l * rhs[i];
    return;
  }

  std::vector<double> ut_r(r, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, ws.nys_U.matrix_view(),
                     rhs, ut_r.data(), 1.0, 0.0);

  if (ws.nys_reg == NystromDiagReg::Projected) {
    for (std::size_t k = 0; k < r; ++k) {
      ut_r[k] /= std::max(ws.nys_eigs[k] + ws.damping, 1.0e-30);
    }
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, ws.nys_U.matrix_view(),
                       ut_r.data(), c_out, 1.0, 0.0);
    return;
  }

  // c = (1 / lam_perp) * rhs + U * (1/(lam_k + lam) - 1/lam_perp) * (U^T rhs)
  const double inv_perp = 1.0 / std::max(ws.nys_lam_perp, 1.0e-30);
  std::vector<double> coeff(r, 0.0);
  for (std::size_t k = 0; k < r; ++k) {
    const double inv_k = 1.0 / std::max(ws.nys_eigs[k] + ws.damping, 1.0e-30);
    coeff[k] = (inv_k - inv_perp) * ut_r[k];
  }
  for (std::size_t i = 0; i < M; ++i) {
    c_out[i] = inv_perp * rhs[i];
  }
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, ws.nys_U.matrix_view(),
                     coeff.data(), c_out, 1.0, 1.0);
}

}  // namespace

void GramWorkspace::multiply_o_bar(const double* v, double* out_m) const {
  if (m_total == 0 || num_params == 0) return;

  if (!O_tilde.empty()) {
    std::vector<double> d_sqrt_v(num_params, 0.0);
    for (std::size_t j = 0; j < num_params; ++j) {
      d_sqrt_v[j] = std::sqrt(precond.d[j]) * v[j];
    }
#ifdef FERMINET_HAS_OPENMP
    if (m_total * num_params >= 65536) {
#pragma omp parallel for schedule(dynamic, 4)
      for (std::size_t i = 0; i < m_total; ++i) {
        core::linalg::ScopedBlasSingleThread guard;
        out_m[i] = core::linalg::dot(num_params, O_tilde.matrix_view().row_ptr(i), d_sqrt_v.data());
      }
      return;
    }
#endif
    core::linalg::ScopedBlasSingleThread guard;
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_tilde.matrix_view(),
                       d_sqrt_v.data(), out_m, 1.0, 0.0);
    return;
  }

  assert(provider != nullptr);
  const std::size_t B = num_walkers;
  const std::size_t P = num_params;
  const std::size_t cs = chunk_size > 0 ? std::min(chunk_size, B) : std::min<std::size_t>(B, 64);

  const double mu_re_dot_v = core::linalg::dot(P, mu_re.data(), v);
  const double mu_im_dot_v = is_complex ? core::linalg::dot(P, mu_im.data(), v) : 0.0;

  core::Tensor<double> ch_re({cs, P}, false);
  core::Tensor<double> ch_im;
  if (is_complex) ch_im.resize({cs, P}, false);

  std::vector<double> tmp(cs, 0.0);
  for (std::size_t w0 = 0; w0 < B; w0 += cs) {
    const std::size_t nw = std::min(cs, B - w0);
    core::MatrixView<double> v_re(ch_re.data(), nw, P);
    core::MatrixView<double> v_im = is_complex
                                        ? core::MatrixView<double>(ch_im.data(), nw, P)
                                        : core::MatrixView<double>{};
    provider->eval_chunk(w0, nw, v_re, v_im);
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, v_re, v, tmp.data(), 1.0, 0.0);
    for (std::size_t i = 0; i < nw; ++i) {
      out_m[w0 + i] = std::sqrt(weights[w0 + i]) * (tmp[i] - mu_re_dot_v);
    }
    if (is_complex) {
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, v_im, v, tmp.data(), 1.0, 0.0);
      for (std::size_t i = 0; i < nw; ++i) {
        out_m[B + w0 + i] = std::sqrt(weights[w0 + i]) * (tmp[i] - mu_im_dot_v);
      }
    }
  }
}

void GramWorkspace::multiply_o_tilde_transpose(const double* c_m, double* out_p) const {
  if (num_params == 0) return;
  if (!O_tilde.empty()) {
#ifdef FERMINET_HAS_OPENMP
    if (m_total * num_params >= 65536) {
      constexpr std::size_t kColTile = 1024;
      const std::size_t n_tiles = (num_params + kColTile - 1) / kColTile;
#pragma omp parallel for schedule(dynamic, 1)
      for (std::size_t t = 0; t < n_tiles; ++t) {
        core::linalg::ScopedBlasSingleThread guard;
        const std::size_t c0 = t * kColTile;
        const std::size_t nc = std::min(kColTile, num_params - c0);
        core::ConstMatrixView sub = O_tilde.matrix_view().submatrix(0, c0, m_total, nc);
        core::linalg::gemv(core::linalg::Transpose::kTrans, sub,
                           c_m, out_p + c0, 1.0, 0.0);
      }
      return;
    }
#endif
    core::linalg::ScopedBlasSingleThread guard;
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_tilde.matrix_view(),
                       c_m, out_p, 1.0, 0.0);
    return;
  }

  // Single-VJP back-projection (`gram.py` Pass 3):
  // O_bar^T c = sum_i alpha_i * O_raw[i], where alpha_i = c_i * sqrt(p_i) - p_i * sum_j c_j * sqrt(p_j)
  assert(provider != nullptr);
  const std::size_t B = num_walkers;
  const std::size_t P = num_params;

  double sum_c_re = 0.0;
  for (std::size_t i = 0; i < B; ++i) {
    sum_c_re += c_m[i] * std::sqrt(weights[i]);
  }
  std::vector<double> alpha_re(B, 0.0);
  for (std::size_t i = 0; i < B; ++i) {
    alpha_re[i] = c_m[i] * std::sqrt(weights[i]) - weights[i] * sum_c_re;
  }

  std::vector<double> alpha_im;
  if (is_complex) {
    double sum_c_im = 0.0;
    for (std::size_t i = 0; i < B; ++i) {
      sum_c_im += c_m[B + i] * std::sqrt(weights[i]);
    }
    alpha_im.resize(B, 0.0);
    for (std::size_t i = 0; i < B; ++i) {
      alpha_im[i] = c_m[B + i] * std::sqrt(weights[i]) - weights[i] * sum_c_im;
    }
  }

  provider->weighted_backproject(alpha_re.data(),
                                 is_complex ? alpha_im.data() : nullptr,
                                 out_p, chunk_size);
  for (std::size_t j = 0; j < P; ++j) {
    out_p[j] *= precond.d_inv_sqrt[j];
  }
}

void GramWorkspace::solve_dual(const double* rhs_m, double* u_out) const {
  if (resolved_mode == GramMode::Nystrom) {
    nystrom_direct_solve(*this, rhs_m, u_out);
    // 1-step iterative refinement (`_nystrom_solve` in `gram.py:1650-1665`):
    std::vector<double> ax(m_total, 0.0);
    std::vector<double> res(m_total, 0.0);
    std::vector<double> dc(m_total, 0.0);
    nystrom_apply_operator(*this, u_out, ax.data());
    for (std::size_t i = 0; i < m_total; ++i) {
      res[i] = rhs_m[i] - ax[i];
    }
    nystrom_direct_solve(*this, res.data(), dc.data());
    core::linalg::axpy(m_total, 1.0, dc.data(), u_out);
    return;
  }

  solve_from_factor(spd_factor, rhs_m, u_out);
}

GaugeLockResult GramWorkspace::solve_rnc_rhs(const double* F_bar_m,
                                             double f_mean_re,
                                             double f_mean_im,
                                             double* x_out,
                                             double* o_bar_x_out) const {
  std::vector<double> u(m_total, 0.0);
  solve_dual(F_bar_m, u.data());

  std::vector<double> ot_u(num_params, 0.0);
  multiply_o_tilde_transpose(u.data(), ot_u.data());
  for (std::size_t j = 0; j < num_params; ++j) {
    x_out[j] = -precond.d_inv_sqrt[j] * ot_u[j];
  }

  if (o_bar_x_out != nullptr) {
    if (!G_c.empty()) {
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, G_c.matrix_view(),
                         u.data(), o_bar_x_out, -1.0, 0.0);
    } else {
      multiply_o_bar(x_out, o_bar_x_out);
    }
  }

  // Note: for centered base solve `x_c = -H_0^{-1} O_bar^T F_bar`, adding `-gamma M f_mean`
  // means `(H_0 + gamma M M^T) x = -O_bar^T F_bar - gamma M f_mean`, so the SMW RHS is
  // `M^T x_c + f_mean`!
  return apply_gauge_lock(gauge_cache, x_out, o_bar_x_out, f_mean_re, f_mean_im);
}

void GramWorkspace::project_nullspace(const double* w_wd, double* v_null_out) const {
  // Exact `(O_bar^T O_bar + gamma M M^T + lam D)^{-1} (lam D w_wd)`:
  // First compute `H_0^{-1} (lam D w_wd) = w_wd - D^{-1/2} O_tilde^T (G_c + lam I)^{-1} (O_bar w_wd)`
  std::vector<double> q_w(m_total, 0.0);
  multiply_o_bar(w_wd, q_w.data());

  std::vector<double> c_w(m_total, 0.0);
  solve_dual(q_w.data(), c_w.data());

  std::vector<double> ot_cw(num_params, 0.0);
  multiply_o_tilde_transpose(c_w.data(), ot_cw.data());
  for (std::size_t j = 0; j < num_params; ++j) {
    v_null_out[j] = w_wd[j] - precond.d_inv_sqrt[j] * ot_cw[j];
  }
  apply_gauge_lock(gauge_cache, v_null_out, nullptr, 0.0, 0.0);
}

void GramWorkspace::solve_row_projected(const double* rhs_p, double* delta_out) const {
  // Project `w_rot = D^{-1} * rhs_p` onto `Row(A)` in metric `D` and solve `(A^T A + lam D) delta = Pi(rhs_p)`:
  // Note `H^{-1} (A^T A w_rot) = w_rot - H^{-1} (lam D w_rot) = w_rot - project_nullspace(w_rot)`?
  // Wait: let's check the exact scaling!
  // Let `H = A^T A + lam D` and `P_row` be the `D`-orthogonal projector onto `Row(A)`.
  // On a singular mode `(sigma^2, v)` of `A D^{-1/2}` with `sigma > 0`:
  //   `(A^T A + lam D)^{-1} P_row(rhs_p)` acts as `1 / (sigma^2 + lam)` on `Row(A)` and `0` on `Null(A)`!
  // Let's check what `u_rot = (G_c + lam I)^{-1} (O_bar (D^{-1} rhs_p))`, `v_c = D^{-1/2} O_tilde^T u_rot` gives:
  // `O_bar (D^{-1} rhs_p) = O_tilde (D^{-1/2} rhs_p)`, so `v_c = D^{-1/2} O_tilde^T (O_tilde O_tilde^T + lam I)^{-1} O_tilde (D^{-1/2} rhs_p)`!
  // Look at eigenvalues of `v_c`: on mode `sigma`, `sigma^2 / (sigma^2 + lam) * (D^{-1} rhs_p)` — WAIT:
  // `(A^T A + lam D)^{-1} rhs_p` on `Row(A)` has eigenvalue `1 / (sigma^2 + lam)`, NOT `sigma^2 / (sigma^2 + lam)`!
  // Let's check `rnc.py`! In `rnc.py`, first `w_proj` is the `D`-orthogonal projection of `D^{-1} rhs_p` onto `Row(A)`
  // (using minimal ridge `eps_proj ~ 1e-12`, OR notice in `G_c` via SVD/Cholesky: if `rhs_p` is projected onto `Row(O_tilde)`
  // via `O_tilde^T G_c^+ O_tilde`), AND THEN `(A^T A + lam D)^{-1}` is applied!
  // Let's compute exact `D`-orthogonal projection onto `Row([O_tilde; sqrt(gamma) M_tilde^T])` via QR/SVD of `[O_tilde; M_tilde^T]^T`?
  // Even better and $O(M^2 P)$: `G_raw = O_tilde O_tilde^T` (`M x M`)! Eigendecompose `G_c = V diag(sigma_k) V^T` (`M x M`!).
  // For every `sigma_k > 1e-12 * max(sigma)`, the orthonormal `D`-unit parameter basis vector is `q_k = (1 / sqrt(sigma_k)) D^{-1/2} O_tilde^T v_k`,
  // and `(O_bar^T O_bar + lam D)^{-1}` on `Row(O_bar)` is **EXACTLY**:
  //   `delta_c = D^{-1/2} O_tilde^T (V diag(1 / (sigma_k * (sigma_k + lam))) V^T) (O_tilde D^{-1/2} rhs_p)`!!
  // Verify that identity:
  // Substitute `O_tilde = sum_k sqrt(sigma_k) v_k w_k^T`:
  //   `O_tilde D^{-1/2} rhs_p = sum_k sqrt(sigma_k) v_k (w_k^T D^{-1/2} rhs_p)`
  //   Multiply by `1 / (sigma_k * (sigma_k + lam))` and `D^{-1/2} O_tilde^T`:
  //   `sum_{sigma_k > tol} (1 / (sigma_k + lam)) D^{-1/2} w_k (w_k^T D^{-1/2} rhs_p)`!!
  // That has **EXACT** eigenvalue `1 / (sigma_k + lam)` on `Row(O_bar)` and **IDENTICALLY ZERO** on `Null(O_bar)`!
  std::vector<double> d_inv_rhs(num_params, 0.0);
  for (std::size_t j = 0; j < num_params; ++j) {
    d_inv_rhs[j] = precond.d_inv[j] * rhs_p[j];
  }

  std::vector<double> proj_m(m_total, 0.0);
  multiply_o_bar(d_inv_rhs.data(), proj_m.data());

  // Eigendecompose `G_c` (`M x M`) to invert `sigma_k * (sigma_k + lam)` cleanly on `Row(O_bar)`:
  std::vector<double> u_m(m_total, 0.0);
  if (!G_c.empty()) {
    core::Tensor<double> V({m_total, m_total}, false);
    std::vector<double> eigs(m_total, 0.0);
    if (core::linalg::eigh_symmetric(G_c.matrix_view(), eigs.data(), V.matrix_view()) == 0) {
      const double max_eig = eigs.empty() ? 0.0 : std::max(eigs.back(), 0.0);
      const double tol = std::max(1.0e-12 * max_eig, 1.0e-24);
      std::vector<double> vt_p(m_total, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kTrans, V.matrix_view(),
                         proj_m.data(), vt_p.data(), 1.0, 0.0);
      for (std::size_t k = 0; k < m_total; ++k) {
        if (eigs[k] > tol) {
          vt_p[k] /= (eigs[k] * (eigs[k] + damping));
        } else {
          vt_p[k] = 0.0;
        }
      }
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, V.matrix_view(),
                         vt_p.data(), u_m.data(), 1.0, 0.0);
    }
  } else if (resolved_mode == GramMode::Nystrom && !nys_eigs.empty()) {
    const std::size_t r = nys_eigs.size();
    const double max_eig = *std::max_element(nys_eigs.begin(), nys_eigs.end());
    const double tol = std::max(1.0e-12 * max_eig, 1.0e-24);
    std::vector<double> ut_p(r, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kTrans, nys_U.matrix_view(),
                       proj_m.data(), ut_p.data(), 1.0, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      ut_p[k] = (nys_eigs[k] > tol) ? (ut_p[k] / (nys_eigs[k] * (nys_eigs[k] + damping))) : 0.0;
    }
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, nys_U.matrix_view(),
                       ut_p.data(), u_m.data(), 1.0, 0.0);
  }

  std::vector<double> ot_u(num_params, 0.0);
  multiply_o_tilde_transpose(u_m.data(), ot_u.data());
  for (std::size_t j = 0; j < num_params; ++j) {
    delta_out[j] = precond.d_inv_sqrt[j] * ot_u[j];
  }

  // Also include the gauge-mode component in `Row(A)` when `gauge_cache.active`:
  if (gauge_cache.active) {
    // Component of `rhs_p` along `M` orthogonal to `Row(O_bar)` is captured by `z = M_tilde - O_tilde^T G^+ O_tilde M_tilde`
    apply_gauge_lock(gauge_cache, delta_out, nullptr, 0.0, 0.0);
  }
}

// -----------------------------------------------------------------------------
// Full Gram Engine (`Dense`, `Sharded`, `Streaming`, `Nystrom`)
// -----------------------------------------------------------------------------

void solve_spring_gram_into(const WalkerScoreProvider& provider,
                            const double* eps_bar,
                            const double* walker_weights,
                            const double* phi_prev,
                            double* diag_fisher_ema_inout,
                            std::int64_t step,
                            double mu_t,
                            const DiagPrecondConfig& precond_cfg,
                            const DampingConfig& damping_cfg,
                            double energy_variance,
                            const GramConfig& gram_cfg,
                            GramWorkspace& ws,
                            const std::vector<ParamBlockMeta>* blocks,
                            core::PCG64* rng,
                            core::Arena* scratch,
                            AdaptiveVarState* adaptive_state) {
  ws.provider = &provider;
  ws.is_complex = provider.is_complex();
  ws.num_walkers = provider.num_walkers();
  ws.m_total = ws.num_walkers * (ws.is_complex ? 2 : 1);
  ws.num_params = provider.num_params();
  ws.gauge_cache.active = false;
  ws.gauge_alpha_norm_sq = 0.0;
  ws.fs_norm_sq = 0.0;
  ws.precond_norm_sq = 0.0;
  ws.phi_norm_sq = 0.0;
  ws.nys_eigs.clear();

  const std::size_t B = ws.num_walkers;
  const std::size_t M = ws.m_total;
  const std::size_t P = ws.num_params;

  ws.resolved_mode = resolve_gram_mode(gram_cfg.mode, B, ws.is_complex, P,
                                       gram_cfg.streaming_max_bytes, 1);
  ws.chunk_size = gram_cfg.jacobian_chunk_size > 0
                      ? std::min(gram_cfg.jacobian_chunk_size, B)
                      : (ws.resolved_mode == GramMode::Streaming
                             ? std::min<std::size_t>(B, 64)
                             : B);

  ws.weights.assign(B, B > 0 ? (1.0 / static_cast<double>(B)) : 0.0);
  if (walker_weights != nullptr && B > 0) {
    std::memcpy(ws.weights.data(), walker_weights, B * sizeof(double));
  }

  ws.phi.assign(P, 0.0);
  ws.dual_c.assign(M, 0.0);
  ws.o_bar_phi.assign(M, 0.0);
  if (B == 0 || P == 0) {
    return;
  }

  // ===========================================================================
  // MODE 1 & 2: DENSE and SHARDED (Column-Tiled)
  // ===========================================================================
  if (ws.resolved_mode == GramMode::Dense || ws.resolved_mode == GramMode::Sharded) {
    ws.O_tilde.resize({M, P}, false);  // Reuses persistent capacity when `ws` is cached!

    const core::ConstMatrixView direct_re = provider.direct_re_view();
    const core::ConstMatrixView direct_im = provider.direct_im_view();
    const bool has_direct = !direct_re.empty() && (!ws.is_complex || !direct_im.empty());

    if (has_direct) {
      // Zero-copy, zero-alloc L2-tiled weighted mean & variance directly into `ws.mu_re` / `ws.batch_diag`!
      double w_sum = 0.0;
      for (std::size_t i = 0; i < B; ++i) w_sum += ws.weights[i];
      compute_batch_mean_and_m2_into(direct_re, ws.weights.data(), w_sum, ws.mu_re, ws.batch_diag, false);
      if (ws.is_complex) {
        compute_batch_mean_and_m2_into(direct_im, ws.weights.data(), w_sum, ws.mu_im, ws.batch_diag, true);
      }
    } else {
      ChanAccumulator chan_re(P);
      ChanAccumulator chan_im(ws.is_complex ? P : 0);
      const std::size_t cs = ws.chunk_size > 0 ? ws.chunk_size : B;
      for (std::size_t w0 = 0; w0 < B; w0 += cs) {
        const std::size_t nw = std::min(cs, B - w0);
        core::MatrixView<double> sub_re = ws.O_tilde.matrix_view().row_slice(w0, nw);
        core::MatrixView<double> sub_im = ws.is_complex
                                              ? ws.O_tilde.matrix_view().row_slice(B + w0, nw)
                                              : core::MatrixView<double>{};
        provider.eval_chunk(w0, nw, sub_re, sub_im);
        chan_re.update_batch(sub_re, ws.weights.data() + w0);
        if (ws.is_complex) {
          chan_im.update_batch(sub_im, ws.weights.data() + w0);
        }
      }
      ws.mu_re.assign(chan_re.mean.begin(), chan_re.mean.end());
      ws.batch_diag.assign(chan_re.m2.begin(), chan_re.m2.end());
      if (ws.is_complex) {
        ws.mu_im.assign(chan_im.mean.begin(), chan_im.mean.end());
        for (std::size_t j = 0; j < P; ++j) {
          ws.batch_diag[j] += chan_im.m2[j];
        }
      }
    }

    update_and_compute_diag_preconditioner_into(
        precond_cfg, step, ws.batch_diag.data(), diag_fisher_ema_inout, P, ws.precond, blocks);

    {
      core::linalg::ScopedBlasSingleThread guard;
      ws.gram_trace = core::linalg::dot(P, ws.batch_diag.data(), ws.precond.d_inv.data());
    }
    ws.gram_trace_mean = compute_intensive_gram_trace_mean(ws.gram_trace, M, ws.is_complex);
    ws.damping = compute_damping(damping_cfg, step, ws.gram_trace_mean, energy_variance, adaptive_state);

    const bool need_o_prev = (phi_prev != nullptr && mu_t != 0.0);
    const bool use_gauge = (gram_cfg.mean_score_weight > 0.0);

    ws.o_prev_buf.assign(M, 0.0);
    if (need_o_prev) {
      ws.d_sqrt_prev_buf.resize(P);
      const double* d_ptr = ws.precond.d.data();
#pragma omp simd
      for (std::size_t j = 0; j < P; ++j) {
        ws.d_sqrt_prev_buf[j] = std::sqrt(d_ptr[j]) * phi_prev[j];
      }
    }
    if (use_gauge) {
      ws.m_tilde_re_buf.resize(P);
      ws.h_re_buf.assign(M, 0.0);
      const double* dis = ws.precond.d_inv_sqrt.data();
      const double* mr = ws.mu_re.data();
#pragma omp simd
      for (std::size_t j = 0; j < P; ++j) {
        ws.m_tilde_re_buf[j] = dis[j] * mr[j];
      }
      if (ws.is_complex) {
        ws.m_tilde_im_buf.resize(P);
        ws.h_im_buf.assign(M, 0.0);
        const double* mi = ws.mu_im.data();
#pragma omp simd
        for (std::size_t j = 0; j < P; ++j) {
          ws.m_tilde_im_buf[j] = dis[j] * mi[j];
        }
      }
    }

    // Fused pass: populate `ws.O_tilde = O_bar * D_t^{-1/2}` AND compute `o_prev = O_bar * phi_prev`
    // + `h = O_tilde * M_tilde` in registers (eliminates TWO `258.5 MB` DRAM scans & TWO barriers!):
    const double* mu_re_ptr = ws.mu_re.data();
    const double* mu_im_ptr = ws.is_complex ? ws.mu_im.data() : nullptr;
    const double* dis_ptr = ws.precond.d_inv_sqrt.data();
    const double* dsp_ptr = need_o_prev ? ws.d_sqrt_prev_buf.data() : nullptr;
    const double* mtr_ptr = use_gauge ? ws.m_tilde_re_buf.data() : nullptr;
    const double* mti_ptr = (use_gauge && ws.is_complex) ? ws.m_tilde_im_buf.data() : nullptr;

#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (B * P >= 32768)
#endif
    for (std::size_t i = 0; i < B; ++i) {
      const double sp = std::sqrt(ws.weights[i]);
      double* dst_re = ws.O_tilde.matrix_view().row_ptr(i);
      const double* src_re = has_direct ? direct_re.row_ptr(i) : dst_re;
      double dot_prev_re = 0.0;
      double dot_h_rr = 0.0;
      double dot_h_ri = 0.0;
      if (need_o_prev && use_gauge && ws.is_complex) {
#pragma omp simd reduction(+ : dot_prev_re, dot_h_rr, dot_h_ri)
        for (std::size_t j = 0; j < P; ++j) {
          const double v = sp * (src_re[j] - mu_re_ptr[j]) * dis_ptr[j];
          dst_re[j] = v;
          dot_prev_re += v * dsp_ptr[j];
          dot_h_rr += v * mtr_ptr[j];
          dot_h_ri += v * mti_ptr[j];
        }
      } else if (need_o_prev && use_gauge) {
#pragma omp simd reduction(+ : dot_prev_re, dot_h_rr)
        for (std::size_t j = 0; j < P; ++j) {
          const double v = sp * (src_re[j] - mu_re_ptr[j]) * dis_ptr[j];
          dst_re[j] = v;
          dot_prev_re += v * dsp_ptr[j];
          dot_h_rr += v * mtr_ptr[j];
        }
      } else if (need_o_prev) {
#pragma omp simd reduction(+ : dot_prev_re)
        for (std::size_t j = 0; j < P; ++j) {
          const double v = sp * (src_re[j] - mu_re_ptr[j]) * dis_ptr[j];
          dst_re[j] = v;
          dot_prev_re += v * dsp_ptr[j];
        }
      } else if (use_gauge) {
#pragma omp simd reduction(+ : dot_h_rr, dot_h_ri)
        for (std::size_t j = 0; j < P; ++j) {
          const double v = sp * (src_re[j] - mu_re_ptr[j]) * dis_ptr[j];
          dst_re[j] = v;
          dot_h_rr += v * mtr_ptr[j];
          if (mti_ptr != nullptr) dot_h_ri += v * mti_ptr[j];
        }
      } else {
#pragma omp simd
        for (std::size_t j = 0; j < P; ++j) {
          dst_re[j] = sp * (src_re[j] - mu_re_ptr[j]) * dis_ptr[j];
        }
      }
      if (need_o_prev) ws.o_prev_buf[i] = dot_prev_re;
      if (use_gauge) {
        ws.h_re_buf[i] = dot_h_rr;
        if (ws.is_complex) ws.h_im_buf[i] = dot_h_ri;
      }

      if (ws.is_complex) {
        double* dst_im = ws.O_tilde.matrix_view().row_ptr(B + i);
        const double* src_im = has_direct ? direct_im.row_ptr(i) : dst_im;
        double dot_prev_im = 0.0;
        double dot_h_ir = 0.0;
        double dot_h_ii = 0.0;
#pragma omp simd reduction(+ : dot_prev_im, dot_h_ir, dot_h_ii)
        for (std::size_t j = 0; j < P; ++j) {
          const double v = sp * (src_im[j] - mu_im_ptr[j]) * dis_ptr[j];
          dst_im[j] = v;
          if (dsp_ptr != nullptr) dot_prev_im += v * dsp_ptr[j];
          if (mtr_ptr != nullptr) dot_h_ir += v * mtr_ptr[j];
          if (mti_ptr != nullptr) dot_h_ii += v * mti_ptr[j];
        }
        if (need_o_prev) ws.o_prev_buf[B + i] = dot_prev_im;
        if (use_gauge) {
          ws.h_re_buf[B + i] = dot_h_ir;
          ws.h_im_buf[B + i] = dot_h_ii;
        }
      }
    }

    ws.G_c.resize({M, M}, false);
    if (ws.resolved_mode == GramMode::Dense) {
      bool used_threaded_mkl = false;
#if defined(FERMINET_HAS_MKL_H)
      if (M * M * P >= (1ULL << 20) && mkl_get_max_threads() > 1) {
        // Native multi-threaded MKL AVX-512 `cblas_dsyrk` (shared panel packing across all cores!):
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(P),
                    1.0, ws.O_tilde.data(), static_cast<int>(P),
                    0.0, ws.G_c.data(), static_cast<int>(M));
        double* g_base = ws.G_c.data();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (M >= 256)
#endif
        for (std::size_t i = 0; i < M; ++i) {
          for (std::size_t j = i + 1; j < M; ++j) {
            g_base[j * M + i] = g_base[i * M + j];
          }
        }
        used_threaded_mkl = true;
      }
#endif
#ifdef FERMINET_HAS_OPENMP
      if (!used_threaded_mkl && M * M * P >= (1ULL << 20)) {
        // Fallback when linked against `mkl_sequential` / single-threaded BLAS:
        // L3-Slabbed Symmetric Upper-Triangular `dsyrk` + `dgemm` with `b_tile = 64` (`136` tiles for `M=1024`!):
        const std::size_t b_tile = (M >= 256) ? 64 : 32;
        const std::size_t nt = (M + b_tile - 1) / b_tile;
        const std::size_t num_pairs = (nt * (nt + 1)) / 2;
        const std::size_t max_slab_cols =
            std::max<std::size_t>(512, (32ULL * 1024ULL * 1024ULL) /
                                           std::max<std::size_t>(M * sizeof(double), 1));
        const std::size_t k_slab = std::min(P, max_slab_cols);

        const double* o_base = ws.O_tilde.data();
        double* g_base = ws.G_c.data();
        const int lda = static_cast<int>(P);
        const int ldc = static_cast<int>(M);

#pragma omp parallel
        {
          core::linalg::ScopedBlasSingleThread guard;
          for (std::size_t c0 = 0; c0 < P; c0 += k_slab) {
            const std::size_t nc = std::min(k_slab, P - c0);
            const double beta = (c0 == 0) ? 0.0 : 1.0;
            const int ki = static_cast<int>(nc);

#pragma omp for schedule(dynamic, 1)
            for (std::size_t pair_idx = 0; pair_idx < num_pairs; ++pair_idx) {
              std::size_t bi = 0;
              std::size_t rem = pair_idx;
              std::size_t row_len = nt;
              while (rem >= row_len) {
                rem -= row_len;
                ++bi;
                --row_len;
              }
              const std::size_t bj = bi + rem;

              const std::size_t r_i = bi * b_tile;
              const std::size_t r_j = bj * b_tile;
              const std::size_t nr_i = std::min(b_tile, M - r_i);
              const std::size_t nr_j = std::min(b_tile, M - r_j);

              const double* a_ptr = o_base + r_i * P + c0;
              double* c_ptr = g_base + r_i * M + r_j;
              if (bi == bj) {
                cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                            static_cast<int>(nr_i), ki, 1.0, a_ptr, lda, beta, c_ptr, ldc);
              } else {
                const double* b_ptr = o_base + r_j * P + c0;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            static_cast<int>(nr_i), static_cast<int>(nr_j), ki,
                            1.0, a_ptr, lda, b_ptr, lda, beta, c_ptr, ldc);
              }
            }
          }

          // Mirror strict upper triangle to strict lower triangle:
#pragma omp for schedule(static)
          for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = i + 1; j < M; ++j) {
              g_base[j * M + i] = g_base[i * M + j];
            }
          }
        }
      } else
#endif
      if (!used_threaded_mkl) {
        core::linalg::ScopedBlasSingleThread guard;
        cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(P),
                    1.0, ws.O_tilde.data(), static_cast<int>(P),
                    0.0, ws.G_c.data(), static_cast<int>(M));
        double* g_base = ws.G_c.data();
        for (std::size_t i = 0; i < M; ++i) {
          for (std::size_t j = i + 1; j < M; ++j) {
            g_base[j * M + i] = g_base[i * M + j];
          }
        }
      }
    } else {
      // Sharded / column-tiled Gram accumulation (`gram.py` `_compute_sharded_gram`):
      const std::size_t max_cols_by_bytes = std::max<std::size_t>(
          1, gram_cfg.sharded_tile_bytes / std::max<std::size_t>(M * sizeof(double), 1));
      const std::size_t shard_cols = std::min(
          max_cols_by_bytes,
          std::max<std::size_t>(1, (P + gram_cfg.sharded_num_shards - 1) /
                                       std::max<std::size_t>(gram_cfg.sharded_num_shards, 1)));
      bool used_mt_sharded = false;
#if defined(FERMINET_HAS_MKL_H)
      if (M * M * P >= (1ULL << 20) && mkl_get_max_threads() > 1) {
        for (std::size_t c0 = 0; c0 < P; c0 += shard_cols) {
          const std::size_t nc = std::min(shard_cols, P - c0);
          const double beta = (c0 == 0) ? 0.0 : 1.0;
          cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                      static_cast<int>(M), static_cast<int>(nc),
                      1.0, ws.O_tilde.data() + c0, static_cast<int>(P),
                      beta, ws.G_c.data(), static_cast<int>(M));
        }
        used_mt_sharded = true;
      }
#endif
      if (!used_mt_sharded) {
        core::linalg::ScopedBlasSingleThread guard;
        for (std::size_t c0 = 0; c0 < P; c0 += shard_cols) {
          const std::size_t nc = std::min(shard_cols, P - c0);
          const double beta = (c0 == 0) ? 0.0 : 1.0;
          cblas_dsyrk(CblasRowMajor, CblasUpper, CblasNoTrans,
                      static_cast<int>(M), static_cast<int>(nc),
                      1.0, ws.O_tilde.data() + c0, static_cast<int>(P),
                      beta, ws.G_c.data(), static_cast<int>(M));
        }
      }
      double* g_base = ws.G_c.data();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (M >= 256)
#endif
      for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = i + 1; j < M; ++j) {
          g_base[j * M + i] = g_base[i * M + j];
        }
      }
    }

    {
      core::linalg::ScopedBlasSingleThread guard;
      factor_spd_system_into(ws.G_c.matrix_view(), ws.damping, gram_cfg.solver, ws.spd_factor, scratch);
    }

    ws.rhs_buf.resize(M);
    for (std::size_t i = 0; i < M; ++i) {
      ws.rhs_buf[i] = eps_bar[i] - mu_t * ws.o_prev_buf[i];
    }
    {
      core::linalg::ScopedBlasSingleThread guard;
      solve_from_factor(ws.spd_factor, ws.rhs_buf.data(), ws.dual_c.data());
      if (use_gauge) {
        ws.u_re_buf.resize(M);
        solve_from_factor(ws.spd_factor, ws.h_re_buf.data(), ws.u_re_buf.data());
        if (ws.is_complex) {
          ws.u_im_buf.resize(M);
          solve_from_factor(ws.spd_factor, ws.h_im_buf.data(), ws.u_im_buf.data());
        }
      }
    }

    // Fused unit-stride SIMD back-projection: computes `ot_c = O_tilde^T * dual_c` AND
    // `ot_u = O_tilde^T * u_gauge` + `ws.phi` in ONE pass over `O_tilde` (saves 258.5 MB DRAM read!):
    ws.ot_c_buf.assign(P, 0.0);
    if (use_gauge) {
      ws.ot_u_re_buf.assign(P, 0.0);
      if (ws.is_complex) ws.ot_u_im_buf.assign(P, 0.0);
    }

    const double* c_ptr = ws.dual_c.data();
    const double* ur_ptr = use_gauge ? ws.u_re_buf.data() : nullptr;
    const double* ui_ptr = (use_gauge && ws.is_complex) ? ws.u_im_buf.data() : nullptr;

#ifdef FERMINET_HAS_OPENMP
    if (M * P >= 32768) {
      constexpr std::size_t kColTile = 256;
      const std::size_t n_tiles = (P + kColTile - 1) / kColTile;
#pragma omp parallel for schedule(dynamic, 1)
      for (std::size_t t = 0; t < n_tiles; ++t) {
        const std::size_t c0 = t * kColTile;
        const std::size_t nc = std::min(kColTile, P - c0);
        double* ot_c_t = ws.ot_c_buf.data() + c0;
        double* ot_ur_t = use_gauge ? (ws.ot_u_re_buf.data() + c0) : nullptr;
        double* ot_ui_t = (use_gauge && ws.is_complex) ? (ws.ot_u_im_buf.data() + c0) : nullptr;

        if (use_gauge && ws.is_complex) {
          for (std::size_t i = 0; i < M; ++i) {
            const double ci = c_ptr[i];
            const double uri = ur_ptr[i];
            const double uii = ui_ptr[i];
            const double* row = ws.O_tilde.matrix_view().row_ptr(i) + c0;
#pragma omp simd
            for (std::size_t j = 0; j < nc; ++j) {
              const double rj = row[j];
              ot_c_t[j] += ci * rj;
              ot_ur_t[j] += uri * rj;
              ot_ui_t[j] += uii * rj;
            }
          }
        } else if (use_gauge) {
          for (std::size_t i = 0; i < M; ++i) {
            const double ci = c_ptr[i];
            const double uri = ur_ptr[i];
            const double* row = ws.O_tilde.matrix_view().row_ptr(i) + c0;
#pragma omp simd
            for (std::size_t j = 0; j < nc; ++j) {
              const double rj = row[j];
              ot_c_t[j] += ci * rj;
              ot_ur_t[j] += uri * rj;
            }
          }
        } else {
          for (std::size_t i = 0; i < M; ++i) {
            const double ci = c_ptr[i];
            const double* row = ws.O_tilde.matrix_view().row_ptr(i) + c0;
#pragma omp simd
            for (std::size_t j = 0; j < nc; ++j) {
              ot_c_t[j] += ci * row[j];
            }
          }
        }

        double* phi_t = ws.phi.data() + c0;
        const double* dis_t = dis_ptr + c0;
        if (phi_prev != nullptr) {
          const double* prev_t = phi_prev + c0;
#pragma omp simd
          for (std::size_t j = 0; j < nc; ++j) {
            phi_t[j] = mu_t * prev_t[j] + dis_t[j] * ot_c_t[j];
          }
        } else {
#pragma omp simd
          for (std::size_t j = 0; j < nc; ++j) {
            phi_t[j] = dis_t[j] * ot_c_t[j];
          }
        }
      }
    } else
#endif
    {
      core::linalg::ScopedBlasSingleThread guard;
      core::linalg::gemv(core::linalg::Transpose::kTrans, ws.O_tilde.matrix_view(),
                         c_ptr, ws.ot_c_buf.data(), 1.0, 0.0);
      if (use_gauge) {
        core::linalg::gemv(core::linalg::Transpose::kTrans, ws.O_tilde.matrix_view(),
                           ur_ptr, ws.ot_u_re_buf.data(), 1.0, 0.0);
        if (ws.is_complex) {
          core::linalg::gemv(core::linalg::Transpose::kTrans, ws.O_tilde.matrix_view(),
                             ui_ptr, ws.ot_u_im_buf.data(), 1.0, 0.0);
        }
      }
      for (std::size_t j = 0; j < P; ++j) {
        const double carry = (phi_prev != nullptr) ? (mu_t * phi_prev[j]) : 0.0;
        ws.phi[j] = carry + dis_ptr[j] * ws.ot_c_buf[j];
      }
    }

    // Exact `O_bar * phi_c = mu_t * o_prev + G_c * c` (zero extra JVP!):
    {
      core::linalg::ScopedBlasSingleThread guard;
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, ws.G_c.matrix_view(),
                         ws.dual_c.data(), ws.o_bar_phi.data(), 1.0, 0.0);
      if (need_o_prev) {
        core::linalg::axpy(M, mu_t, ws.o_prev_buf.data(), ws.o_bar_phi.data());
      }
    }

    if (use_gauge) {
      build_gauge_lock_cache_from_projections_into(
          M, P, dis_ptr, ws.mu_re.data(), ws.is_complex ? ws.mu_im.data() : nullptr,
          ws.u_re_buf.data(), ws.is_complex ? ws.u_im_buf.data() : nullptr,
          ws.ot_u_re_buf.data(), ws.is_complex ? ws.ot_u_im_buf.data() : nullptr,
          ws.is_complex, ws.damping, gram_cfg.mean_score_weight, ws.gauge_cache);
      if (ws.gauge_cache.active) {
        const GaugeLockResult gr = apply_gauge_lock(ws.gauge_cache, ws.phi.data(), ws.o_bar_phi.data());
        ws.gauge_alpha_norm_sq = gr.alpha_norm_sq;
      }
    }
  }
  // ===========================================================================
  // MODE 3: STREAMING (Zero `[B, P]` Memory: 3-Pass Chan + Block-Gram + 1-VJP)
  // ===========================================================================
  else if (ws.resolved_mode == GramMode::Streaming) {
    ws.O_tilde.clear();
    const std::size_t cs = std::max<std::size_t>(1, ws.chunk_size);
    ChanAccumulator chan_re(P);
    ChanAccumulator chan_im(ws.is_complex ? P : 0);

    core::Tensor<double> ch_a_re({cs, P}, false);
    core::Tensor<double> ch_a_im;
    if (ws.is_complex) ch_a_im.resize({cs, P}, false);

    std::vector<double> o_raw_phi(M, 0.0);
    // Pass 1: Online Chan stats + raw `O * phi_prev`
    for (std::size_t w0 = 0; w0 < B; w0 += cs) {
      const std::size_t nw = std::min(cs, B - w0);
      core::MatrixView<double> sub_re(ch_a_re.data(), nw, P);
      core::MatrixView<double> sub_im = ws.is_complex
                                            ? core::MatrixView<double>(ch_a_im.data(), nw, P)
                                            : core::MatrixView<double>{};
      provider.eval_chunk(w0, nw, sub_re, sub_im);
      chan_re.update_batch(sub_re, ws.weights.data() + w0);
      if (phi_prev != nullptr && mu_t != 0.0) {
        core::linalg::gemv(core::linalg::Transpose::kNoTrans, sub_re,
                           phi_prev, o_raw_phi.data() + w0, 1.0, 0.0);
      }
      if (ws.is_complex) {
        chan_im.update_batch(sub_im, ws.weights.data() + w0);
        if (phi_prev != nullptr && mu_t != 0.0) {
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, sub_im,
                             phi_prev, o_raw_phi.data() + B + w0, 1.0, 0.0);
        }
      }
    }

    ws.mu_re = std::move(chan_re.mean);
    ws.batch_diag = std::move(chan_re.m2);
    if (ws.is_complex) {
      ws.mu_im = std::move(chan_im.mean);
      for (std::size_t j = 0; j < P; ++j) ws.batch_diag[j] += chan_im.m2[j];
    }

    ws.precond = update_and_compute_diag_preconditioner(
        precond_cfg, step, ws.batch_diag.data(), diag_fisher_ema_inout, P, blocks);
    ws.gram_trace = core::linalg::dot(P, ws.batch_diag.data(), ws.precond.d_inv.data());
    ws.gram_trace_mean = compute_intensive_gram_trace_mean(ws.gram_trace, M, ws.is_complex);
    ws.damping = compute_damping(damping_cfg, step, ws.gram_trace_mean, energy_variance, adaptive_state);

    std::vector<double> o_prev(M, 0.0);
    if (phi_prev != nullptr && mu_t != 0.0) {
      const double mu_re_phi = core::linalg::dot(P, ws.mu_re.data(), phi_prev);
      const double mu_im_phi = ws.is_complex ? core::linalg::dot(P, ws.mu_im.data(), phi_prev) : 0.0;
      for (std::size_t i = 0; i < B; ++i) {
        o_prev[i] = std::sqrt(ws.weights[i]) * (o_raw_phi[i] - mu_re_phi);
        if (ws.is_complex) {
          o_prev[B + i] = std::sqrt(ws.weights[i]) * (o_raw_phi[B + i] - mu_im_phi);
        }
      }
    }

    // Pass 2: Symmetric block outer-products `G_ab = O_tilde_a * O_tilde_b^T` + gauge projections `H = O_tilde * M_tilde`
    ws.G_c.resize({M, M}, true);
    const std::size_t rows_mul = ws.is_complex ? 2 : 1;
    core::Tensor<double> tilde_a({rows_mul * cs, P}, false);
    core::Tensor<double> tilde_b({rows_mul * cs, P}, false);
    core::Tensor<double> ch_b_re({cs, P}, false);
    core::Tensor<double> ch_b_im;
    if (ws.is_complex) ch_b_im.resize({cs, P}, false);

    std::vector<double> m_tilde_re(P, 0.0), m_tilde_im;
    std::vector<double> h_re(M, 0.0), h_im;
    const bool use_gauge = (gram_cfg.mean_score_weight > 0.0);
    if (use_gauge) {
      for (std::size_t j = 0; j < P; ++j) m_tilde_re[j] = ws.precond.d_inv_sqrt[j] * ws.mu_re[j];
      if (ws.is_complex) {
        m_tilde_im.resize(P, 0.0);
        h_im.resize(M, 0.0);
        for (std::size_t j = 0; j < P; ++j) m_tilde_im[j] = ws.precond.d_inv_sqrt[j] * ws.mu_im[j];
      }
    }

    auto make_tilde_chunk = [&](std::size_t w0, std::size_t nw,
                                core::MatrixView<double> raw_re,
                                core::MatrixView<double> raw_im,
                                core::Tensor<double>& dst_buf) {
      provider.eval_chunk(w0, nw, raw_re, raw_im);
      const double* mu_r = ws.mu_re.data();
      const double* mu_i = ws.is_complex ? ws.mu_im.data() : nullptr;
      const double* dis = ws.precond.d_inv_sqrt.data();
      double* dst = dst_buf.data();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (nw * P >= 32768)
#endif
      for (std::size_t i = 0; i < nw; ++i) {
        const double sp = std::sqrt(ws.weights[w0 + i]);
        const double* sr = raw_re.row_ptr(i);
        double* dr = dst + i * P;
#pragma omp simd
        for (std::size_t j = 0; j < P; ++j) {
          dr[j] = sp * (sr[j] - mu_r[j]) * dis[j];
        }
        if (ws.is_complex) {
          const double* si = raw_im.row_ptr(i);
          double* di = dst + (nw + i) * P;
#pragma omp simd
          for (std::size_t j = 0; j < P; ++j) {
            di[j] = sp * (si[j] - mu_i[j]) * dis[j];
          }
        }
      }
    };

    for (std::size_t a0 = 0; a0 < B; a0 += cs) {
      const std::size_t na = std::min(cs, B - a0);
      core::MatrixView<double> ra_re(ch_a_re.data(), na, P);
      core::MatrixView<double> ra_im = ws.is_complex
                                           ? core::MatrixView<double>(ch_a_im.data(), na, P)
                                           : core::MatrixView<double>{};
      make_tilde_chunk(a0, na, ra_re, ra_im, tilde_a);
      core::ConstMatrixView ta(tilde_a.data(), rows_mul * na, P);

      if (use_gauge) {
        std::vector<double> tmp_h(rows_mul * na, 0.0);
        core::linalg::gemv(core::linalg::Transpose::kNoTrans, ta,
                           m_tilde_re.data(), tmp_h.data(), 1.0, 0.0);
        for (std::size_t i = 0; i < na; ++i) h_re[a0 + i] = tmp_h[i];
        if (ws.is_complex) {
          for (std::size_t i = 0; i < na; ++i) h_re[B + a0 + i] = tmp_h[na + i];
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, ta,
                             m_tilde_im.data(), tmp_h.data(), 1.0, 0.0);
          for (std::size_t i = 0; i < na; ++i) {
            h_im[a0 + i] = tmp_h[i];
            h_im[B + a0 + i] = tmp_h[na + i];
          }
        }
      }

      for (std::size_t b0 = a0; b0 < B; b0 += cs) {
        const std::size_t nb = std::min(cs, B - b0);
        core::ConstMatrixView tb = ta;
        if (b0 != a0) {
          core::MatrixView<double> rb_re(ch_b_re.data(), nb, P);
          core::MatrixView<double> rb_im = ws.is_complex
                                               ? core::MatrixView<double>(ch_b_im.data(), nb, P)
                                               : core::MatrixView<double>{};
          make_tilde_chunk(b0, nb, rb_re, rb_im, tilde_b);
          tb = core::ConstMatrixView(tilde_b.data(), rows_mul * nb, P);
        }

        core::Tensor<double> blk({rows_mul * na, rows_mul * nb}, false);
        core::linalg::gemm(ta, tb, blk.matrix_view(), 1.0, 0.0,
                           core::linalg::Transpose::kNoTrans,
                           core::linalg::Transpose::kTrans);

        auto scatter_sub = [&](std::size_t r_off_a, std::size_t r_off_b,
                               std::size_t sub_a, std::size_t sub_b) {
          for (std::size_t ia = 0; ia < na; ++ia) {
            for (std::size_t ib = 0; ib < nb; ++ib) {
              const double v = blk(sub_a + ia, sub_b + ib);
              ws.G_c(r_off_a + ia, r_off_b + ib) = v;
              ws.G_c(r_off_b + ib, r_off_a + ia) = v;
            }
          }
        };
        scatter_sub(a0, b0, 0, 0);
        if (ws.is_complex) {
          scatter_sub(a0, B + b0, 0, nb);
          scatter_sub(B + a0, b0, na, 0);
          scatter_sub(B + a0, B + b0, na, nb);
        }
      }
    }

    ws.spd_factor = factor_spd_system(ws.G_c.matrix_view(), ws.damping, gram_cfg.solver, scratch);

    std::vector<double> rhs(M, 0.0);
    for (std::size_t i = 0; i < M; ++i) rhs[i] = eps_bar[i] - mu_t * o_prev[i];
    solve_from_factor(ws.spd_factor, rhs.data(), ws.dual_c.data());

    // Pass 3: Single-VJP back-projection (`multiply_o_tilde_transpose`)
    std::vector<double> ot_c(P, 0.0);
    ws.multiply_o_tilde_transpose(ws.dual_c.data(), ot_c.data());
    for (std::size_t j = 0; j < P; ++j) {
      const double carry = (phi_prev != nullptr) ? (mu_t * phi_prev[j]) : 0.0;
      ws.phi[j] = carry + ws.precond.d_inv_sqrt[j] * ot_c[j];
    }

    core::linalg::gemv(core::linalg::Transpose::kNoTrans, ws.G_c.matrix_view(),
                       ws.dual_c.data(), ws.o_bar_phi.data(), 1.0, 0.0);
    if (phi_prev != nullptr && mu_t != 0.0) {
      core::linalg::axpy(M, mu_t, o_prev.data(), ws.o_bar_phi.data());
    }

    if (use_gauge) {
      std::vector<double> u_re(M, 0.0), ot_u_re(P, 0.0);
      solve_from_factor(ws.spd_factor, h_re.data(), u_re.data());
      ws.multiply_o_tilde_transpose(u_re.data(), ot_u_re.data());

      if (!ws.is_complex) {
        ws.gauge_cache = build_gauge_lock_cache_from_projections(
            M, P, ws.precond.d_inv_sqrt.data(), ws.mu_re.data(), nullptr,
            u_re.data(), nullptr, ot_u_re.data(), nullptr,
            false, ws.damping, gram_cfg.mean_score_weight);
      } else {
        std::vector<double> u_im(M, 0.0), ot_u_im(P, 0.0);
        solve_from_factor(ws.spd_factor, h_im.data(), u_im.data());
        ws.multiply_o_tilde_transpose(u_im.data(), ot_u_im.data());
        ws.gauge_cache = build_gauge_lock_cache_from_projections(
            M, P, ws.precond.d_inv_sqrt.data(), ws.mu_re.data(), ws.mu_im.data(),
            u_re.data(), u_im.data(), ot_u_re.data(), ot_u_im.data(),
            true, ws.damping, gram_cfg.mean_score_weight);
      }
      const GaugeLockResult gr = apply_gauge_lock(ws.gauge_cache, ws.phi.data(), ws.o_bar_phi.data());
      ws.gauge_alpha_norm_sq = gr.alpha_norm_sq;
    }
  }
  // ===========================================================================
  // MODE 4: NYSTRÖM (`O(M * R^2)` Landmark Eigendecomposition + Thin SVD + 1-Step IR)
  // ===========================================================================
  else {
    ws.O_tilde.clear();
    ws.G_c.clear();
    const std::size_t cs = ws.chunk_size > 0 ? std::min(ws.chunk_size, B) : std::min<std::size_t>(B, 64);
    ChanAccumulator chan_re(P);
    ChanAccumulator chan_im(ws.is_complex ? P : 0);

    core::Tensor<double> ch_re({cs, P}, false);
    core::Tensor<double> ch_im;
    if (ws.is_complex) ch_im.resize({cs, P}, false);

    std::vector<double> o_raw_phi(M, 0.0);
    for (std::size_t w0 = 0; w0 < B; w0 += cs) {
      const std::size_t nw = std::min(cs, B - w0);
      core::MatrixView<double> sub_re(ch_re.data(), nw, P);
      core::MatrixView<double> sub_im = ws.is_complex
                                            ? core::MatrixView<double>(ch_im.data(), nw, P)
                                            : core::MatrixView<double>{};
      provider.eval_chunk(w0, nw, sub_re, sub_im);
      chan_re.update_batch(sub_re, ws.weights.data() + w0);
      if (phi_prev != nullptr && mu_t != 0.0) {
        core::linalg::gemv(core::linalg::Transpose::kNoTrans, sub_re,
                           phi_prev, o_raw_phi.data() + w0, 1.0, 0.0);
      }
      if (ws.is_complex) {
        chan_im.update_batch(sub_im, ws.weights.data() + w0);
        if (phi_prev != nullptr && mu_t != 0.0) {
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, sub_im,
                             phi_prev, o_raw_phi.data() + B + w0, 1.0, 0.0);
        }
      }
    }

    ws.mu_re = std::move(chan_re.mean);
    ws.batch_diag = std::move(chan_re.m2);
    if (ws.is_complex) {
      ws.mu_im = std::move(chan_im.mean);
      for (std::size_t j = 0; j < P; ++j) ws.batch_diag[j] += chan_im.m2[j];
    }

    ws.precond = update_and_compute_diag_preconditioner(
        precond_cfg, step, ws.batch_diag.data(), diag_fisher_ema_inout, P, blocks);
    ws.gram_trace = core::linalg::dot(P, ws.batch_diag.data(), ws.precond.d_inv.data());
    ws.gram_trace_mean = compute_intensive_gram_trace_mean(ws.gram_trace, M, ws.is_complex);
    ws.damping = compute_damping(damping_cfg, step, ws.gram_trace_mean, energy_variance, adaptive_state);

    // Sample `R = min(nystrom_rank, B)` landmark walkers without replacement (Fisher-Yates):
    const std::size_t R = std::min(std::max<std::size_t>(gram_cfg.nystrom_rank, 1), B);
    std::vector<std::size_t> perm(B);
    std::iota(perm.begin(), perm.end(), 0);
    core::PCG64 local_rng(0x5EEDBEEFULL ^ static_cast<std::uint64_t>(step));
    core::PCG64& active_rng = (rng != nullptr) ? *rng : local_rng;
    if (R < B) {
      for (std::size_t i = 0; i < R; ++i) {
        const std::size_t j = i + static_cast<std::size_t>(active_rng.bounded_u64(B - i));
        std::swap(perm[i], perm[j]);
      }
      std::sort(perm.begin(), perm.begin() + static_cast<std::ptrdiff_t>(R));
    }

    const std::size_t R_tot = R * (ws.is_complex ? 2 : 1);
    core::Tensor<double> L_re({R, P}, false);
    core::Tensor<double> L_im;
    if (ws.is_complex) L_im.resize({R, P}, false);
    provider.eval_indexed(perm.data(), R, L_re.matrix_view(),
                          ws.is_complex ? L_im.matrix_view() : core::MatrixView<double>{});

    core::Tensor<double> O_tilde_L({R_tot, P}, false);
    for (std::size_t i = 0; i < R; ++i) {
      const double sp = std::sqrt(ws.weights[perm[i]]);
      const double* sr = L_re.matrix_view().row_ptr(i);
      double* dr = O_tilde_L.matrix_view().row_ptr(i);
      for (std::size_t j = 0; j < P; ++j) {
        dr[j] = sp * (sr[j] - ws.mu_re[j]) * ws.precond.d_inv_sqrt[j];
      }
      if (ws.is_complex) {
        const double* si = L_im.matrix_view().row_ptr(i);
        double* di = O_tilde_L.matrix_view().row_ptr(R + i);
        for (std::size_t j = 0; j < P; ++j) {
          di[j] = sp * (si[j] - ws.mu_im[j]) * ws.precond.d_inv_sqrt[j];
        }
      }
    }

    // Stream cross-Gram `C = O_tilde * O_tilde_L^T` (`[M, R_tot]`) + optional gauge `H`:
    ws.nys_C.resize({M, R_tot}, true);
    const bool use_gauge = (gram_cfg.mean_score_weight > 0.0);
    std::vector<double> m_tilde_re(P, 0.0), m_tilde_im;
    std::vector<double> h_re(M, 0.0), h_im;
    if (use_gauge) {
      for (std::size_t j = 0; j < P; ++j) m_tilde_re[j] = ws.precond.d_inv_sqrt[j] * ws.mu_re[j];
      if (ws.is_complex) {
        m_tilde_im.resize(P, 0.0);
        h_im.resize(M, 0.0);
        for (std::size_t j = 0; j < P; ++j) m_tilde_im[j] = ws.precond.d_inv_sqrt[j] * ws.mu_im[j];
      }
    }

    core::Tensor<double> tilde_ch({cs, P}, false);
    for (std::size_t w0 = 0; w0 < B; w0 += cs) {
      const std::size_t nw = std::min(cs, B - w0);
      core::MatrixView<double> sub_re(ch_re.data(), nw, P);
      core::MatrixView<double> sub_im = ws.is_complex
                                            ? core::MatrixView<double>(ch_im.data(), nw, P)
                                            : core::MatrixView<double>{};
      provider.eval_chunk(w0, nw, sub_re, sub_im);

      for (std::size_t i = 0; i < nw; ++i) {
        const double sp = std::sqrt(ws.weights[w0 + i]);
        const double* sr = sub_re.row_ptr(i);
        double* dr = tilde_ch.data() + i * P;
        for (std::size_t j = 0; j < P; ++j) {
          dr[j] = sp * (sr[j] - ws.mu_re[j]) * ws.precond.d_inv_sqrt[j];
        }
      }
      core::ConstMatrixView tc_re(tilde_ch.data(), nw, P);
      core::linalg::gemm(tc_re, O_tilde_L.matrix_view(),
                         ws.nys_C.matrix_view().row_slice(w0, nw), 1.0, 0.0,
                         core::linalg::Transpose::kNoTrans,
                         core::linalg::Transpose::kTrans);
      if (use_gauge) {
        core::linalg::gemv(core::linalg::Transpose::kNoTrans, tc_re,
                           m_tilde_re.data(), h_re.data() + w0, 1.0, 0.0);
        if (ws.is_complex) {
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, tc_re,
                             m_tilde_im.data(), h_im.data() + w0, 1.0, 0.0);
        }
      }

      if (ws.is_complex) {
        for (std::size_t i = 0; i < nw; ++i) {
          const double sp = std::sqrt(ws.weights[w0 + i]);
          const double* si = sub_im.row_ptr(i);
          double* di = tilde_ch.data() + i * P;
          for (std::size_t j = 0; j < P; ++j) {
            di[j] = sp * (si[j] - ws.mu_im[j]) * ws.precond.d_inv_sqrt[j];
          }
        }
        core::ConstMatrixView tc_im(tilde_ch.data(), nw, P);
        core::linalg::gemm(tc_im, O_tilde_L.matrix_view(),
                           ws.nys_C.matrix_view().row_slice(B + w0, nw), 1.0, 0.0,
                           core::linalg::Transpose::kNoTrans,
                           core::linalg::Transpose::kTrans);
        if (use_gauge) {
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, tc_im,
                             m_tilde_re.data(), h_re.data() + B + w0, 1.0, 0.0);
          core::linalg::gemv(core::linalg::Transpose::kNoTrans, tc_im,
                             m_tilde_im.data(), h_im.data() + B + w0, 1.0, 0.0);
        }
      }
    }

    // Extract landmark block `W` (`[R_tot, R_tot]`) from rows of `C`:
    core::Tensor<double> W({R_tot, R_tot}, false);
    for (std::size_t i = 0; i < R; ++i) {
      std::memcpy(W.matrix_view().row_ptr(i),
                  ws.nys_C.matrix_view().row_ptr(perm[i]), R_tot * sizeof(double));
      if (ws.is_complex) {
        std::memcpy(W.matrix_view().row_ptr(R + i),
                    ws.nys_C.matrix_view().row_ptr(B + perm[i]), R_tot * sizeof(double));
      }
    }
    for (std::size_t i = 0; i < R_tot; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        const double v = 0.5 * (W(i, j) + W(j, i));
        W(i, j) = v;
        W(j, i) = v;
      }
    }

    core::Tensor<double> V_w({R_tot, R_tot}, false);
    std::vector<double> sig_w(R_tot, 0.0);
    core::linalg::eigh_symmetric(W.matrix_view(), sig_w.data(), V_w.matrix_view(), scratch);

    const double max_sw = sig_w.empty() ? 0.0 : std::max(sig_w.back(), 0.0);
    const double tol_w = std::max(1.0e-6 * max_sw, 1.0e-30);
    std::vector<std::size_t> kept;
    for (std::size_t k = 0; k < R_tot; ++k) {
      if (sig_w[k] > tol_w) kept.push_back(k);
    }

    ws.nys_reg = gram_cfg.nystrom_diagonal_reg;
    if (!kept.empty()) {
      const std::size_t r_kept = kept.size();
      core::Tensor<double> V_scaled({R_tot, r_kept}, false);
      for (std::size_t r = 0; r < R_tot; ++r) {
        for (std::size_t c = 0; c < r_kept; ++c) {
          const std::size_t col = kept[c];
          V_scaled(r, c) = V_w(r, col) / std::sqrt(sig_w[col]);
        }
      }

      // `B_fac = C * V_scaled` (`[M, r_kept]`), thin SVD `B_fac = U_k * diag(S_k) * Vt`:
      core::Tensor<double> B_fac({M, r_kept}, false);
      core::linalg::gemm(ws.nys_C.matrix_view(), V_scaled.matrix_view(),
                         B_fac.matrix_view(), 1.0, 0.0);

      const std::size_t k_svd = std::min(M, r_kept);
      ws.nys_U.resize({M, k_svd}, false);
      std::vector<double> s_vals(k_svd, 0.0);
      core::Tensor<double> Vt({k_svd, r_kept}, false);
      core::linalg::svd_thin(B_fac.matrix_view(), ws.nys_U.matrix_view(),
                             s_vals.data(), Vt.matrix_view(), scratch);

      ws.nys_eigs.resize(k_svd, 0.0);
      double eig_sum = 0.0;
      for (std::size_t k = 0; k < k_svd; ++k) {
        ws.nys_eigs[k] = s_vals[k] * s_vals[k];
        eig_sum += ws.nys_eigs[k];
      }

      if (ws.nys_reg == NystromDiagReg::TailMean) {
        const std::size_t n_zero = ws.is_complex ? 2 : 1;
        const std::size_t tail_dof = (M > n_zero + k_svd) ? (M - n_zero - k_svd) : 1;
        const double tail_mean = std::max(ws.gram_trace - eig_sum, 0.0) /
                                 static_cast<double>(tail_dof);
        ws.nys_lam_perp = ws.damping + tail_mean;
      } else {
        ws.nys_lam_perp = ws.damping;
      }
    } else {
      ws.nys_lam_perp = ws.damping;
    }

    std::vector<double> o_prev(M, 0.0);
    if (phi_prev != nullptr && mu_t != 0.0) {
      const double mu_re_phi = core::linalg::dot(P, ws.mu_re.data(), phi_prev);
      const double mu_im_phi = ws.is_complex ? core::linalg::dot(P, ws.mu_im.data(), phi_prev) : 0.0;
      for (std::size_t i = 0; i < B; ++i) {
        o_prev[i] = std::sqrt(ws.weights[i]) * (o_raw_phi[i] - mu_re_phi);
        if (ws.is_complex) {
          o_prev[B + i] = std::sqrt(ws.weights[i]) * (o_raw_phi[B + i] - mu_im_phi);
        }
      }
    }

    std::vector<double> rhs(M, 0.0);
    for (std::size_t i = 0; i < M; ++i) rhs[i] = eps_bar[i] - mu_t * o_prev[i];
    ws.solve_dual(rhs.data(), ws.dual_c.data());

    std::vector<double> ot_c(P, 0.0);
    ws.multiply_o_tilde_transpose(ws.dual_c.data(), ot_c.data());
    for (std::size_t j = 0; j < P; ++j) {
      const double carry = (phi_prev != nullptr) ? (mu_t * phi_prev[j]) : 0.0;
      ws.phi[j] = carry + ws.precond.d_inv_sqrt[j] * ot_c[j];
    }

    if (use_gauge) {
      std::vector<double> u_re(M, 0.0), ot_u_re(P, 0.0);
      ws.solve_dual(h_re.data(), u_re.data());
      ws.multiply_o_tilde_transpose(u_re.data(), ot_u_re.data());
      if (!ws.is_complex) {
        ws.gauge_cache = build_gauge_lock_cache_from_projections(
            M, P, ws.precond.d_inv_sqrt.data(), ws.mu_re.data(), nullptr,
            u_re.data(), nullptr, ot_u_re.data(), nullptr,
            false, ws.damping, gram_cfg.mean_score_weight);
      } else {
        std::vector<double> u_im(M, 0.0), ot_u_im(P, 0.0);
        ws.solve_dual(h_im.data(), u_im.data());
        ws.multiply_o_tilde_transpose(u_im.data(), ot_u_im.data());
        ws.gauge_cache = build_gauge_lock_cache_from_projections(
            M, P, ws.precond.d_inv_sqrt.data(), ws.mu_re.data(), ws.mu_im.data(),
            u_re.data(), u_im.data(), ot_u_re.data(), ot_u_im.data(),
            true, ws.damping, gram_cfg.mean_score_weight);
      }
      const GaugeLockResult gr = apply_gauge_lock(ws.gauge_cache, ws.phi.data(), nullptr);
      ws.gauge_alpha_norm_sq = gr.alpha_norm_sq;
    }

    // Exact `O_bar * phi_new` via 1 chunked pass (`_jvp_o_bar_vec` in `gram.py:1945`):
    ws.multiply_o_bar(ws.phi.data(), ws.o_bar_phi.data());
  }

  // Final metric norms:
  double fs_sq = 0.0, phi_sq = 0.0, d_sq = 0.0;
  {
    core::linalg::ScopedBlasSingleThread guard;
    fs_sq = core::linalg::dot(M, ws.o_bar_phi.data(), ws.o_bar_phi.data());
  }
  const double* phi_p = ws.phi.data();
  const double* d_p = ws.precond.d.data();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : phi_sq, d_sq) if (P >= 32768)
#endif
  for (std::size_t j = 0; j < P; ++j) {
    const double pj = phi_p[j];
    const double pj2 = pj * pj;
    phi_sq += pj2;
    d_sq += d_p[j] * pj2;
  }
  ws.fs_norm_sq = fs_sq;
  ws.phi_norm_sq = phi_sq;
  ws.precond_norm_sq = d_sq;
}

GramWorkspace solve_spring_gram(const WalkerScoreProvider& provider,
                                const double* eps_bar,
                                const double* walker_weights,
                                const double* phi_prev,
                                double* diag_fisher_ema_inout,
                                std::int64_t step,
                                double mu_t,
                                const DiagPrecondConfig& precond_cfg,
                                const DampingConfig& damping_cfg,
                                double energy_variance,
                                const GramConfig& gram_cfg,
                                const std::vector<ParamBlockMeta>* blocks,
                                core::PCG64* rng,
                                core::Arena* scratch,
                                AdaptiveVarState* adaptive_state) {
  GramWorkspace ws;
  solve_spring_gram_into(provider, eps_bar, walker_weights, phi_prev, diag_fisher_ema_inout,
                         step, mu_t, precond_cfg, damping_cfg, energy_variance, gram_cfg,
                         ws, blocks, rng, scratch, adaptive_state);
  return ws;
}

}  // namespace ferminet::opt
