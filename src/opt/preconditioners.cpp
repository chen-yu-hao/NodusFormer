#include "ferminet/opt/preconditioners.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <string>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"

#if defined(FERMINET_HAS_MKL_H)
#include <mkl_cblas.h>
#else
extern "C" {
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
enum CBLAS_DIAG { CblasNonUnit = 131, CblasUnit = 132 };
enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 };
void cblas_dtrsm(CBLAS_ORDER order, CBLAS_SIDE side, CBLAS_UPLO uplo,
                 CBLAS_TRANSPOSE transa, CBLAS_DIAG diag, int m, int n,
                 double alpha, const double* a, int lda, double* b, int ldb);
}
#endif

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs,
             const double* a, const int* lda, double* b, const int* ldb, int* info);
}

namespace ferminet::opt {

namespace {

bool path_excludes_wd(const std::string& name) {
  std::string lower = name;
  for (char& ch : lower) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return (lower.find("envelope") != std::string::npos) ||
         (lower.find("jastrow") != std::string::npos) ||
         (lower.find("state_scale") != std::string::npos);
}

void apply_spherical_2d(const double* W,
                        std::size_t m,
                        std::size_t n,
                        double* out,
                        std::vector<double>& gram_buf,
                        std::vector<double>& y_buf,
                        std::vector<double>& w_ns_buf) {
  const std::size_t sz = m * n;
  if (sz == 0) return;

  const double w_norm_sq = core::linalg::dot(sz, W, W);
  if (w_norm_sq <= 1.0e-24) {
    std::memset(out, 0, sz * sizeof(double));
    return;
  }

  const double w_norm = std::sqrt(w_norm_sq);
  const double inv_w_norm = 1.0 / w_norm;

  y_buf.resize(sz);
  for (std::size_t i = 0; i < sz; ++i) {
    y_buf[i] = W[i] * inv_w_norm;  // W_hat, ||W_hat||_F = 1
  }

  // 1-step cubic Newton-Schulz: Y = 1.5 * W_hat - 0.5 * W_hat * (W_hat^T * W_hat)
  w_ns_buf.resize(sz);
  if (m >= n) {
    gram_buf.resize(n * n);
    // gram = W_hat^T * W_hat ([n, n])
    core::linalg::gemm(core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans,
                       n, n, m, 1.0, y_buf.data(), n, y_buf.data(), n, 0.0, gram_buf.data(), n);
    std::memcpy(w_ns_buf.data(), y_buf.data(), sz * sizeof(double));
    // w_ns = -0.5 * W_hat * gram + 1.5 * W_hat
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       m, n, n, -0.5, y_buf.data(), n, gram_buf.data(), n, 1.5, w_ns_buf.data(), n);
  } else {
    gram_buf.resize(m * m);
    // gram = W_hat * W_hat^T ([m, m])
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans,
                       m, m, n, 1.0, y_buf.data(), n, y_buf.data(), n, 0.0, gram_buf.data(), m);
    std::memcpy(w_ns_buf.data(), y_buf.data(), sz * sizeof(double));
    // w_ns = -0.5 * gram * W_hat + 1.5 * W_hat
    core::linalg::gemm(core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kNoTrans,
                       m, n, m, -0.5, gram_buf.data(), m, y_buf.data(), n, 1.5, w_ns_buf.data(), n);
  }

  const double y_norm_sq = core::linalg::dot(sz, w_ns_buf.data(), w_ns_buf.data());
  const double y_norm = std::sqrt(std::max(y_norm_sq, 1.0e-24));
  const double scale = w_norm / y_norm;
  double dot_ns_w = 0.0;
  for (std::size_t i = 0; i < sz; ++i) {
    const double v = w_ns_buf[i] * scale;
    w_ns_buf[i] = v;
    dot_ns_w += v * W[i];
  }

  // Tangent projection onto constant-Frobenius-norm sphere:
  // g_sph = (<W_ns, W> / ||W||_F^2) * W - W_ns  =>  <g_sph, W> == 0 identically!
  const double proj = dot_ns_w / w_norm_sq;
  for (std::size_t i = 0; i < sz; ++i) {
    out[i] = proj * W[i] - w_ns_buf[i];
  }
}

}  // namespace

std::vector<double> build_weight_decay_mask(const std::vector<ParamBlockMeta>& blocks,
                                            std::size_t num_params) {
  std::vector<double> mask(num_params, 0.0);
  for (const auto& blk : blocks) {
    if (path_excludes_wd(blk.name)) {
      continue;
    }
    const bool is_2d_weight = blk.weight_decay ||
                              (blk.shape.size() >= 2) ||
                              (blk.in_dim > 1 && blk.out_dim > 1 &&
                               (blk.kfac_type == ParamBlockType::DenseKronecker ||
                                blk.kfac_type == ParamBlockType::RepeatedDenseKronecker));
    if (!is_2d_weight) {
      continue;
    }
    if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
      // Only the 2D weight matrix gets mask = 1.0; the 1D bias gets 0.0!
      const std::size_t w_sz = blk.in_dim * blk.out_dim;
      if (blk.offset + w_sz <= num_params) {
        std::fill(mask.begin() + static_cast<std::ptrdiff_t>(blk.offset),
                  mask.begin() + static_cast<std::ptrdiff_t>(blk.offset + w_sz),
                  1.0);
      }
    } else {
      const std::size_t end = std::min(blk.offset + blk.size, num_params);
      if (blk.offset < end) {
        std::fill(mask.begin() + static_cast<std::ptrdiff_t>(blk.offset),
                  mask.begin() + static_cast<std::ptrdiff_t>(end),
                  1.0);
      }
    }
  }
  return mask;
}

std::vector<std::uint32_t> build_param_block_ids(const std::vector<ParamBlockMeta>& blocks,
                                                 std::size_t num_params) {
  const std::uint32_t uncovered = static_cast<std::uint32_t>(blocks.size());
  std::vector<std::uint32_t> ids(num_params, uncovered);
  for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
    const ParamBlockMeta& m = blocks[bi];
    const std::uint32_t bid = static_cast<std::uint32_t>(bi);
    auto mark = [&](std::size_t off, std::size_t len) {
      const std::size_t end = std::min(off + len, num_params);
      for (std::size_t idx = off; idx < end; ++idx) ids[idx] = bid;
    };
    if (m.kfac_type == ParamBlockType::DenseKronecker ||
        m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      mark(m.offset, m.in_dim * m.out_dim);
      if (m.has_bias) mark(m.bias_offset, m.out_dim);
    } else {
      mark(m.offset, m.size);
    }
  }
  return ids;
}

void build_spherical_isotropy_target(const double* params,
                                     const std::vector<ParamBlockMeta>& blocks,
                                     std::size_t num_params,
                                     double* g_sph_out,
                                     core::Arena* scratch) {
  (void)scratch;
  if (num_params == 0) return;
  std::memset(g_sph_out, 0, num_params * sizeof(double));

  struct SphTask {
    std::size_t offset;
    std::size_t m;
    std::size_t n;
  };
  std::vector<SphTask> tasks;
  tasks.reserve(blocks.size());
  for (const auto& blk : blocks) {
    if (path_excludes_wd(blk.name)) {
      continue;
    }
    std::size_t m = 0;
    std::size_t n = 0;
    const std::size_t w_offset = blk.offset;
    if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
      m = blk.in_dim;
      n = blk.out_dim;
    } else if (blk.shape.size() >= 2 && blk.size > 0) {
      m = blk.shape[0];
      n = blk.size / std::max<std::size_t>(m, 1);
    } else if (blk.weight_decay && blk.in_dim > 0 && blk.out_dim > 0) {
      m = blk.in_dim;
      n = blk.out_dim;
    }
    if (m >= 1 && n >= 1 && (m * n > 1) && (w_offset + m * n <= num_params) &&
        (blk.weight_decay || blk.shape.size() >= 2 || (blk.in_dim > 1 && blk.out_dim > 1))) {
      tasks.push_back(SphTask{w_offset, m, n});
    }
  }

#ifdef FERMINET_HAS_OPENMP
  if (tasks.size() >= 4 && num_params >= 16384) {
    core::linalg::ScopedBlasSingleThread outer_guard;
#pragma omp parallel
    {
      core::linalg::ScopedBlasSingleThread guard;
      std::vector<double> gram_buf;
      std::vector<double> y_buf;
      std::vector<double> w_ns_buf;
#pragma omp for schedule(dynamic, 1)
      for (std::size_t ti = 0; ti < tasks.size(); ++ti) {
        apply_spherical_2d(params + tasks[ti].offset, tasks[ti].m, tasks[ti].n,
                           g_sph_out + tasks[ti].offset, gram_buf, y_buf, w_ns_buf);
      }
    }
    return;
  }
#endif
  std::vector<double> gram_buf;
  std::vector<double> y_buf;
  std::vector<double> w_ns_buf;
  for (const auto& t : tasks) {
    apply_spherical_2d(params + t.offset, t.m, t.n, g_sph_out + t.offset, gram_buf, y_buf,
                       w_ns_buf);
  }
}

void update_and_compute_diag_preconditioner_into(
    const DiagPrecondConfig& cfg,
    std::int64_t step,
    const double* batch_diag,
    double* ema_state,
    std::size_t num_params,
    DiagPrecondVectors& out,
    const std::vector<ParamBlockMeta>* blocks) {
  out.d.resize(num_params);
  out.d_inv.resize(num_params);
  out.d_inv_sqrt.resize(num_params);
  if (num_params == 0) {
    return;
  }

  const double gamma_f = cfg.ema_decay;
  const double one_minus = 1.0 - gamma_f;
  const double bias_corr = std::max(1.0 - std::pow(gamma_f, static_cast<double>(step + 1)),
                                    1.0e-8);
  const double inv_bias = 1.0 / bias_corr;

  out.f_eff_scratch.resize(num_params);
  double* f_eff = out.f_eff_scratch.data();
  double f_sum = 0.0;
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : f_sum) if (num_params >= 32768)
#endif
  for (std::size_t j = 0; j < num_params; ++j) {
    const double e = gamma_f * ema_state[j] + one_minus * batch_diag[j];
    ema_state[j] = e;
    const double f_hat = e * inv_bias;
    const double fe = f_hat > 0.0 ? f_hat : 0.0;
    f_eff[j] = fe;
    f_sum += fe;
  }

  // Fast path: beta == 0 -> exact isotropic SPRING (`D = I`)
  if (cfg.beta == 0.0) {
    std::fill(out.d.begin(), out.d.end(), 1.0);
    std::fill(out.d_inv.begin(), out.d_inv.end(), 1.0);
    std::fill(out.d_inv_sqrt.begin(), out.d_inv_sqrt.end(), 1.0);
    return;
  }

  if (cfg.per_leaf_rms && blocks != nullptr) {
    for (const auto& blk : *blocks) {
      if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
        const std::size_t w_sz = blk.in_dim * blk.out_dim;
        if (blk.offset + w_sz <= num_params && w_sz > 0) {
          double s = 0.0;
          for (std::size_t j = 0; j < w_sz; ++j) s += f_eff[blk.offset + j];
          const double avg = s / static_cast<double>(w_sz);
          for (std::size_t j = 0; j < w_sz; ++j) f_eff[blk.offset + j] = avg;
        }
        if (blk.bias_offset + blk.out_dim <= num_params && blk.out_dim > 0) {
          double s = 0.0;
          for (std::size_t j = 0; j < blk.out_dim; ++j) s += f_eff[blk.bias_offset + j];
          const double avg = s / static_cast<double>(blk.out_dim);
          for (std::size_t j = 0; j < blk.out_dim; ++j) f_eff[blk.bias_offset + j] = avg;
        }
      } else if (blk.size > 0 && blk.offset + blk.size <= num_params) {
        double s = 0.0;
        for (std::size_t j = 0; j < blk.size; ++j) s += f_eff[blk.offset + j];
        const double avg = s / static_cast<double>(blk.size);
        for (std::size_t j = 0; j < blk.size; ++j) f_eff[blk.offset + j] = avg;
      }
    }
    if (cfg.normalize) {
      f_sum = 0.0;
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : f_sum) if (num_params >= 32768)
#endif
      for (std::size_t j = 0; j < num_params; ++j) f_sum += f_eff[j];
    }
  }

  const bool beta_quarter = (cfg.beta == 0.25);
  const bool beta_half = (cfg.beta == 0.5);
  auto fast_pow = [beta_quarter, beta_half, beta = cfg.beta](double x) noexcept -> double {
    if (beta_quarter) return std::sqrt(std::sqrt(x));
    if (beta_half) return std::sqrt(x);
    return std::pow(x, beta);
  };

  double* d_ptr = out.d.data();
  double* di_ptr = out.d_inv.data();
  double* dis_ptr = out.d_inv_sqrt.data();

  if (cfg.normalize) {
    const double f_mean = f_sum / static_cast<double>(num_params);
    const bool use_rel = (f_mean > 1.0e-30);
    const double inv_f_mean = use_rel ? (1.0 / f_mean) : 1.0;

    double d_raw_sum = 0.0;
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : d_raw_sum) if (num_params >= 32768)
#endif
    for (std::size_t j = 0; j < num_params; ++j) {
      const double f_rel = use_rel ? (f_eff[j] * inv_f_mean) : 1.0;
      const double dj = fast_pow(f_rel + cfg.eps);
      d_ptr[j] = dj;
      d_raw_sum += dj;
    }
    const double d_mean = std::max(d_raw_sum / static_cast<double>(num_params), 1.0e-30);
    const double inv_d_mean = 1.0 / d_mean;
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (num_params >= 32768)
#endif
    for (std::size_t j = 0; j < num_params; ++j) {
      const double dj = d_ptr[j] * inv_d_mean;
      d_ptr[j] = dj;
      const double inv_dj = 1.0 / dj;
      di_ptr[j] = inv_dj;
      dis_ptr[j] = std::sqrt(inv_dj);
    }
  } else {
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (num_params >= 32768)
#endif
    for (std::size_t j = 0; j < num_params; ++j) {
      const double dj = fast_pow(f_eff[j] + cfg.eps);
      d_ptr[j] = dj;
      const double inv_dj = 1.0 / dj;
      di_ptr[j] = inv_dj;
      dis_ptr[j] = std::sqrt(inv_dj);
    }
  }
}

DiagPrecondVectors update_and_compute_diag_preconditioner(
    const DiagPrecondConfig& cfg,
    std::int64_t step,
    const double* batch_diag,
    double* ema_state,
    std::size_t num_params,
    const std::vector<ParamBlockMeta>* blocks) {
  DiagPrecondVectors out;
  update_and_compute_diag_preconditioner_into(cfg, step, batch_diag, ema_state, num_params, out, blocks);
  return out;
}

void factor_spd_system_into(core::ConstMatrixView G,
                            double damping,
                            SolverType solver,
                            SpdFactor& fac,
                            core::Arena* scratch) {
  const std::size_t n = G.rows();
  fac.n = n;
  fac.lambda_safe = std::max(damping, 1.0e-30);
  if (n == 0) {
    return;
  }

  // Symmetrize directly into reusable `fac.chol_lower` (`[n, n]`, zero intermediate `g_sym` mmap!):
  fac.chol_lower.resize({n, n}, false);
  double* chol_data = fac.chol_lower.data();
  const double add_diag = (solver == SolverType::Cholesky) ? fac.lambda_safe : 0.0;
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
  for (std::size_t i = 0; i < n; ++i) {
    double* row_i = chol_data + i * n;
    for (std::size_t j = 0; j < i; ++j) {
      const double v = 0.5 * (G(i, j) + G(j, i));
      row_i[j] = v;
      chol_data[j * n + i] = v;
    }
    row_i[i] = G(i, i) + add_diag;
  }

  if (solver == SolverType::Cholesky) {
    // Direct Fortran `dpotrf_("U")` on symmetric row-major buffer writes row-major lower-triangular `L`
    // (`G_sym + lam I = L * L^T`) with ZERO `LAPACKE_ge_trans` transpose or `malloc`/`munmap`!
    const char uplo = 'U';
    const int ni = static_cast<int>(n);
    int info = 0;
    dpotrf_(&uplo, &ni, fac.chol_lower.data(), &ni, &info);
    bool chol_ok = (info == 0);
    if (chol_ok) {
      const double min_pivot = 0.5 * std::sqrt(fac.lambda_safe);
      int bad = 0;
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(| : bad) if (n >= 256)
#endif
      for (std::size_t i = 0; i < n; ++i) {
        if (bad) continue;
        const double* row_i = chol_data + i * n;
        const double diag_i = row_i[i];
        if (!std::isfinite(diag_i) || diag_i < min_pivot) {
          bad = 1;
          continue;
        }
        for (std::size_t j = 0; j < i; ++j) {
          if (!std::isfinite(row_i[j])) {
            bad = 1;
            break;
          }
        }
      }
      chol_ok = (bad == 0);
    }
    if (chol_ok) {
      fac.used_cholesky = true;
      return;
    }
    // Re-symmetrize `fac.chol_lower` from `G` if Cholesky failed mid-way and fallback `eigh` is needed:
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
    for (std::size_t i = 0; i < n; ++i) {
      double* row_i = chol_data + i * n;
      for (std::size_t j = 0; j <= i; ++j) {
        const double v = 0.5 * (G(i, j) + G(j, i));
        row_i[j] = v;
        chol_data[j * n + i] = v;
      }
    }
  }

  // Fallback (or explicit `SolverType::Eigh`): PSD eigendecomposition `G_sym = V diag(sigma) V^T`
  fac.used_cholesky = false;
  fac.eigvecs.resize({n, n}, false);
  fac.eig_scratch.assign(n, 0.0);
  const int einfo = core::linalg::eigh_symmetric(fac.chol_lower.matrix_view(), fac.eig_scratch.data(),
                                                 fac.eigvecs.matrix_view(), scratch);
  fac.inv_eigs.resize(n);
  if (einfo == 0) {
    for (std::size_t i = 0; i < n; ++i) {
      const double clamped = std::max(fac.eig_scratch[i], 0.0);
      fac.inv_eigs[i] = 1.0 / (clamped + fac.lambda_safe);
    }
  } else {
    const double inv_lam = 1.0 / fac.lambda_safe;
    std::fill(fac.inv_eigs.begin(), fac.inv_eigs.end(), inv_lam);
    fac.eigvecs.set_zero();
    for (std::size_t i = 0; i < n; ++i) {
      fac.eigvecs(i, i) = 1.0;
    }
  }
}

SpdFactor factor_spd_system(core::ConstMatrixView G,
                            double damping,
                            SolverType solver,
                            core::Arena* scratch) {
  SpdFactor fac;
  factor_spd_system_into(G, damping, solver, fac, scratch);
  return fac;
}

void solve_from_factor(const SpdFactor& factor, const double* rhs, double* x) {
  const std::size_t n = factor.n;
  if (n == 0) return;

  if (factor.used_cholesky) {
    if (x != rhs) {
      std::memcpy(x, rhs, n * sizeof(double));
    }
    const char uplo = 'U';
    const int ni = static_cast<int>(n);
    const int nrhs = 1;
    int info = 0;
    dpotrs_(&uplo, &ni, &nrhs, factor.chol_lower.data(), &ni, x, &ni, &info);
    return;
  }

  // x = V * diag(inv_eigs) * V^T * rhs
  std::vector<double> vt_rhs(n, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, factor.eigvecs.matrix_view(),
                     rhs, vt_rhs.data(), 1.0, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    vt_rhs[i] *= factor.inv_eigs[i];
  }
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, factor.eigvecs.matrix_view(),
                     vt_rhs.data(), x, 1.0, 0.0);
}

void solve_multi_from_factor(const SpdFactor& factor,
                             core::ConstMatrixView rhs,
                             core::MatrixView<double> x) {
  const std::size_t n = factor.n;
  const std::size_t k = rhs.cols();
  if (n == 0 || k == 0) return;

  if (factor.used_cholesky) {
    if (x.data() != rhs.data() || x.ld() != rhs.ld()) {
      for (std::size_t r = 0; r < n; ++r) {
        std::memcpy(x.row_ptr(r), rhs.row_ptr(r), k * sizeof(double));
      }
    }
    const int ni = static_cast<int>(n);
    const int ki = static_cast<int>(k);
    const int ldx = static_cast<int>(x.ld());
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit,
                ni, ki, 1.0, factor.chol_lower.data(), ni, x.data(), ldx);
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
                ni, ki, 1.0, factor.chol_lower.data(), ni, x.data(), ldx);
    return;
  }

  std::vector<double> col_in(n), col_out(n);
  for (std::size_t c = 0; c < k; ++c) {
    for (std::size_t r = 0; r < n; ++r) col_in[r] = rhs(r, c);
    solve_from_factor(factor, col_in.data(), col_out.data());
    for (std::size_t r = 0; r < n; ++r) x(r, c) = col_out[r];
  }
}

double trace_inv_from_factor(const SpdFactor& factor) {
  const std::size_t n = factor.n;
  if (n == 0) return 0.0;
  if (factor.used_cholesky) {
    std::vector<double> X(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      X[i * n + i] = 1.0;
    }
    const int ni = static_cast<int>(n);
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit,
                ni, ni, 1.0, factor.chol_lower.data(), ni, X.data(), ni);
    double sum_sq = 0.0;
    for (std::size_t r = 0; r < n; ++r) {
      const double* row = X.data() + r * n;
      for (std::size_t c = 0; c <= r; ++c) {
        sum_sq += row[c] * row[c];
      }
    }
    return std::isfinite(sum_sq) ? sum_sq : 0.0;
  }
  double tr = 0.0;
  for (std::size_t i = 0; i < n && i < factor.inv_eigs.size(); ++i) {
    tr += factor.inv_eigs[i];
  }
  return std::isfinite(tr) ? tr : 0.0;
}

void build_gauge_lock_cache_from_projections_into(std::size_t m_rows,
                                                  std::size_t p_cols,
                                                  const double* d_inv_sqrt,
                                                  const double* mu_re,
                                                  const double* mu_im,
                                                  const double* u_re,
                                                  const double* u_im,
                                                  const double* ot_u_re,
                                                  const double* ot_u_im,
                                                  bool is_complex,
                                                  double damping,
                                                  double mean_score_weight,
                                                  GaugeLockCache& cache) {
  cache.m_rows = m_rows;
  cache.p_cols = p_cols;
  cache.damping = std::max(damping, 1.0e-30);
  cache.gamma = mean_score_weight;
  cache.is_complex = is_complex;
  if (mean_score_weight <= 0.0 || p_cols == 0 || m_rows == 0 || mu_re == nullptr) {
    cache.active = false;
    return;
  }
  cache.active = true;

  cache.mu_re.assign(mu_re, mu_re + p_cols);
  cache.u_re.assign(u_re, u_re + m_rows);
  cache.vg_re.resize(p_cols);

  double z_re_re = 0.0;
  double* vg_re_ptr = cache.vg_re.data();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : z_re_re) if (p_cols >= 32768)
#endif
  for (std::size_t j = 0; j < p_cols; ++j) {
    const double zj = d_inv_sqrt[j] * mu_re[j] - ot_u_re[j];
    z_re_re += zj * zj;
    vg_re_ptr[j] = d_inv_sqrt[j] * zj;
  }
  {
    core::linalg::ScopedBlasSingleThread guard;
    const double u_re_re = core::linalg::dot(m_rows, u_re, u_re);

    if (!is_complex) {
      cache.denom_real = std::max(cache.damping / cache.gamma +
                                      cache.damping * u_re_re + z_re_re,
                                  1.0e-30);
    } else {
      cache.mu_im.assign(mu_im, mu_im + p_cols);
      cache.u_im.assign(u_im, u_im + m_rows);
      cache.vg_im.resize(p_cols);

      double z_im_im = 0.0;
      double z_re_im = 0.0;
      double* vg_im_ptr = cache.vg_im.data();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) reduction(+ : z_im_im, z_re_im) if (p_cols >= 32768)
#endif
      for (std::size_t j = 0; j < p_cols; ++j) {
        const double z_r = d_inv_sqrt[j] * mu_re[j] - ot_u_re[j];
        const double z_i = d_inv_sqrt[j] * mu_im[j] - ot_u_im[j];
        z_im_im += z_i * z_i;
        z_re_im += z_r * z_i;
        vg_im_ptr[j] = d_inv_sqrt[j] * z_i;
      }
      const double u_im_im = core::linalg::dot(m_rows, u_im, u_im);
      const double u_re_im = core::linalg::dot(m_rows, u_re, u_im);
      const double ridge = cache.damping / cache.gamma;

      cache.c2x2[0] = ridge + cache.damping * u_re_re + z_re_re;
      cache.c2x2[1] = cache.damping * u_re_im + z_re_im;
      cache.c2x2[2] = cache.c2x2[1];
      cache.c2x2[3] = ridge + cache.damping * u_im_im + z_im_im;
    }
  }
}

GaugeLockCache build_gauge_lock_cache_from_projections(std::size_t m_rows,
                                                       std::size_t p_cols,
                                                       const double* d_inv_sqrt,
                                                       const double* mu_re,
                                                       const double* mu_im,
                                                       const double* u_re,
                                                       const double* u_im,
                                                       const double* ot_u_re,
                                                       const double* ot_u_im,
                                                       bool is_complex,
                                                       double damping,
                                                       double mean_score_weight) {
  GaugeLockCache cache;
  build_gauge_lock_cache_from_projections_into(
      m_rows, p_cols, d_inv_sqrt, mu_re, mu_im, u_re, u_im, ot_u_re, ot_u_im,
      is_complex, damping, mean_score_weight, cache);
  return cache;
}

GaugeLockCache build_gauge_lock_cache_dense(core::ConstMatrixView O_tilde,
                                            const double* d_inv_sqrt,
                                            const double* mu_re,
                                            const double* mu_im,
                                            bool is_complex,
                                            double damping,
                                            double mean_score_weight,
                                            const SpdFactor& spd_factor) {
  const std::size_t m = O_tilde.rows();
  const std::size_t p = O_tilde.cols();
  if (mean_score_weight <= 0.0 || m == 0 || p == 0 || mu_re == nullptr) {
    return GaugeLockCache{};
  }

  std::vector<double> m_tilde_re(p), h_re(m), u_re(m), ot_u_re(p);
  for (std::size_t j = 0; j < p; ++j) {
    m_tilde_re[j] = d_inv_sqrt[j] * mu_re[j];
  }
#ifdef FERMINET_HAS_OPENMP
  if (m * p >= 65536) {
#pragma omp parallel for schedule(dynamic, 4)
    for (std::size_t i = 0; i < m; ++i) {
      core::linalg::ScopedBlasSingleThread guard;
      h_re[i] = core::linalg::dot(p, O_tilde.row_ptr(i), m_tilde_re.data());
    }
    {
      core::linalg::ScopedBlasSingleThread guard;
      solve_from_factor(spd_factor, h_re.data(), u_re.data());
    }
    constexpr std::size_t kColTile = 1024;
    const std::size_t n_tiles = (p + kColTile - 1) / kColTile;
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t t = 0; t < n_tiles; ++t) {
      core::linalg::ScopedBlasSingleThread guard;
      const std::size_t c0 = t * kColTile;
      const std::size_t nc = std::min(kColTile, p - c0);
      core::linalg::gemv(core::linalg::Transpose::kTrans,
                         O_tilde.submatrix(0, c0, m, nc),
                         u_re.data(), ot_u_re.data() + c0, 1.0, 0.0);
    }
  } else
#endif
  {
    core::linalg::ScopedBlasSingleThread guard;
    core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_tilde,
                       m_tilde_re.data(), h_re.data(), 1.0, 0.0);
    solve_from_factor(spd_factor, h_re.data(), u_re.data());
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_tilde,
                       u_re.data(), ot_u_re.data(), 1.0, 0.0);
  }

  if (!is_complex) {
    return build_gauge_lock_cache_from_projections(
        m, p, d_inv_sqrt, mu_re, nullptr, u_re.data(), nullptr,
        ot_u_re.data(), nullptr, false, damping, mean_score_weight);
  }

  std::vector<double> m_tilde_im(p), h_im(m), u_im(m), ot_u_im(p);
  for (std::size_t j = 0; j < p; ++j) {
    m_tilde_im[j] = d_inv_sqrt[j] * mu_im[j];
  }
  core::linalg::gemv(core::linalg::Transpose::kNoTrans, O_tilde,
                     m_tilde_im.data(), h_im.data(), 1.0, 0.0);
  solve_from_factor(spd_factor, h_im.data(), u_im.data());
  core::linalg::gemv(core::linalg::Transpose::kTrans, O_tilde,
                     u_im.data(), ot_u_im.data(), 1.0, 0.0);

  return build_gauge_lock_cache_from_projections(
      m, p, d_inv_sqrt, mu_re, mu_im, u_re.data(), u_im.data(),
      ot_u_re.data(), ot_u_im.data(), true, damping, mean_score_weight);
}

GaugeLockResult apply_gauge_lock(const GaugeLockCache& cache,
                                 double* x_inout,
                                 double* o_bar_x_inout,
                                 double b_gauge_re,
                                 double b_gauge_im) noexcept {
  GaugeLockResult res;
  if (!cache.active || cache.p_cols == 0) {
    return res;
  }

  const std::size_t p = cache.p_cols;
  const std::size_t m = cache.m_rows;

  if (!cache.is_complex) {
    double rhs = b_gauge_re;
    const double* mr = cache.mu_re.data();
    const double* vr = cache.vg_re.data();
#ifdef FERMINET_HAS_OPENMP
    if (p >= 65536) {
      double dot_v = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : dot_v)
      for (std::size_t j = 0; j < p; ++j) dot_v += mr[j] * x_inout[j];
      rhs += dot_v;
      const double alpha = rhs / cache.denom_real;
#pragma omp parallel for schedule(static)
      for (std::size_t j = 0; j < p; ++j) x_inout[j] -= alpha * vr[j];
      const double lam_alpha = cache.damping * alpha;
      if (o_bar_x_inout != nullptr) {
        core::linalg::ScopedBlasSingleThread guard;
        core::linalg::axpy(m, -lam_alpha, cache.u_re.data(), o_bar_x_inout);
      }
      res.delta_o_scale_re = -lam_alpha;
      res.alpha_norm_sq = alpha * alpha;
      res.gamma_res_re = lam_alpha;
      return res;
    }
#endif
    core::linalg::ScopedBlasSingleThread guard;
    rhs += core::linalg::dot(p, mr, x_inout);
    const double alpha = rhs / cache.denom_real;
    core::linalg::axpy(p, -alpha, vr, x_inout);
    const double lam_alpha = cache.damping * alpha;
    if (o_bar_x_inout != nullptr) {
      core::linalg::axpy(m, -lam_alpha, cache.u_re.data(), o_bar_x_inout);
    }
    res.delta_o_scale_re = -lam_alpha;
    res.alpha_norm_sq = alpha * alpha;
    res.gamma_res_re = lam_alpha;
    return res;
  }

  core::linalg::ScopedBlasSingleThread guard;

  const double rhs0 = core::linalg::dot(p, cache.mu_re.data(), x_inout) + b_gauge_re;
  const double rhs1 = core::linalg::dot(p, cache.mu_im.data(), x_inout) + b_gauge_im;
  const double a00 = cache.c2x2[0];
  const double a01 = cache.c2x2[1];
  const double a11 = cache.c2x2[3];
  const double det = std::max(a00 * a11 - a01 * a01, 1.0e-60);
  const double alpha0 = (a11 * rhs0 - a01 * rhs1) / det;
  const double alpha1 = (-a01 * rhs0 + a00 * rhs1) / det;

  core::linalg::axpy(p, -alpha0, cache.vg_re.data(), x_inout);
  core::linalg::axpy(p, -alpha1, cache.vg_im.data(), x_inout);

  const double lam_a0 = cache.damping * alpha0;
  const double lam_a1 = cache.damping * alpha1;
  if (o_bar_x_inout != nullptr) {
    core::linalg::axpy(m, -lam_a0, cache.u_re.data(), o_bar_x_inout);
    core::linalg::axpy(m, -lam_a1, cache.u_im.data(), o_bar_x_inout);
  }
  res.delta_o_scale_re = -lam_a0;
  res.delta_o_scale_im = -lam_a1;
  res.alpha_norm_sq = alpha0 * alpha0 + alpha1 * alpha1;
  res.gamma_res_re = lam_a0;
  res.gamma_res_im = lam_a1;
  return res;
}

TrustRegionResult compute_trust_region_scale(double effective_lr,
                                             double norm_constraint,
                                             TrustRegionMetric metric,
                                             double fs_norm_sq,
                                             double precond_norm_sq,
                                             double param_norm_sq) noexcept {
  TrustRegionResult out;
  double metric_sq = 0.0;
  switch (metric) {
    case TrustRegionMetric::None:
      out.trust_scale = 1.0;
      out.metric_norm_sq = 0.0;
      out.step_norm = std::abs(effective_lr) * std::sqrt(std::max(fs_norm_sq, 0.0));
      return out;
    case TrustRegionMetric::FubiniStudy:
      metric_sq = std::max(fs_norm_sq, precond_norm_sq);
      break;
    case TrustRegionMetric::DampedFubiniStudy:
      metric_sq = fs_norm_sq + precond_norm_sq;
      break;
    case TrustRegionMetric::FubiniStudyPure:
    case TrustRegionMetric::SubspaceKl:
      metric_sq = fs_norm_sq;
      break;
    case TrustRegionMetric::Precond:
    case TrustRegionMetric::Feff:
    case TrustRegionMetric::HybridKl:
    case TrustRegionMetric::EkfacKl:
      metric_sq = precond_norm_sq;
      break;
    case TrustRegionMetric::Euclidean:
      metric_sq = param_norm_sq;
      break;
  }
  metric_sq = std::max(metric_sq, 0.0);
  out.metric_norm_sq = metric_sq;
  if (norm_constraint <= 0.0) {
    out.trust_scale = 1.0;
    out.step_norm = std::abs(effective_lr) * std::sqrt(metric_sq);
    return out;
  }

  const double prop_sq = effective_lr * effective_lr * metric_sq;
  out.trust_scale = std::min(1.0, std::sqrt(norm_constraint / std::max(prop_sq, 1.0e-30)));
  out.step_norm = std::abs(effective_lr) * out.trust_scale * std::sqrt(metric_sq);
  return out;
}

}  // namespace ferminet::opt
