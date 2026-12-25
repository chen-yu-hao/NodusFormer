#include "ferminet/opt/optimizers.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/vjp.hpp"

extern "C" {
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotri_(const char* uplo, const int* n, double* a, const int* lda, int* info);
}

namespace ferminet::opt {

namespace {

/// Compute exact `kfac_jax.utils.pi_adjusted_kronecker_factors(A, G, damping=tilde_gamma)`.
void compute_pi_adjusted_2d(core::ConstMatrixView A,
                            core::ConstMatrixView G,
                            double tilde_gamma,
                            core::Tensor<double>& A_hat,
                            core::Tensor<double>& G_hat) {
  const std::size_t d_a = A.rows();
  const std::size_t d_g = G.rows();
  A_hat.resize({d_a, d_a}, true);
  G_hat.resize({d_g, d_g}, true);
  if (d_a == 0 || d_g == 0)
    return;

  const double d_safe = std::max(tilde_gamma, 1.0e-30);

  double tr_a = 0.0;
  for (std::size_t i = 0; i < d_a; ++i)
    tr_a += A(i, i);
  const double n_a = tr_a / static_cast<double>(d_a);

  double tr_g = 0.0;
  for (std::size_t i = 0; i < d_g; ++i)
    tr_g += G(i, i);
  const double n_g = tr_g / static_cast<double>(d_g);

  // Zero-norm guard (`get_special_case_zero_inv` in `kfac_jax`):
  if (n_a <= 0.0 || n_g <= 0.0) {
    const double c_k = std::sqrt(d_safe);
    for (std::size_t i = 0; i < d_a; ++i)
      A_hat(i, i) = c_k;
    for (std::size_t i = 0; i < d_g; ++i)
      G_hat(i, i) = c_k;
    return;
  }

  const int num_non_scalars = (d_a > 1 ? 1 : 0) + (d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    // Both factors are 1x1 scalars:
    const double c_k = std::sqrt(n_a * n_g + d_safe);
    A_hat(0, 0) = c_k;
    G_hat(0, 0) = c_k;
    return;
  }

  const double c_k = std::exp(0.5 * (std::log(n_a) + std::log(n_g)));  // sqrt(n_a * n_g)
  double d_hat = std::sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) {
    // Distribute damping strictly into the single non-scalar factor (`kfac_jax` lines 80-86):
    const double c_non_scalar = c_k * c_k;  // n_a * n_g
    d_hat = d_safe / c_non_scalar;
  }

  if (d_a == 1) {
    A_hat(0, 0) = c_k;
  } else {
    const double scale_a = c_k / n_a;
    const double diag_add = c_k * d_hat;
    for (std::size_t i = 0; i < d_a; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double sym = 0.5 * (A(i, j) + A(j, i)) * scale_a;
        A_hat(i, j) = sym;
        A_hat(j, i) = sym;
      }
      A_hat(i, i) += diag_add;
    }
  }

  if (d_g == 1) {
    G_hat(0, 0) = c_k;
  } else {
    const double scale_g = c_k / n_g;
    const double diag_add = c_k * d_hat;
    for (std::size_t i = 0; i < d_g; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double sym = 0.5 * (G(i, j) + G(j, i)) * scale_g;
        G_hat(i, j) = sym;
        G_hat(j, i) = sym;
      }
      G_hat(i, i) += diag_add;
    }
  }
}

/// Invert SPD matrix `M` (`[n, n]`) and multiply by scalar `scale_out`, with PSD `eigh` fallback.
void invert_psd_scaled(const core::Tensor<double>& M,
                       double scale_out,
                       core::Tensor<double>& M_inv_out,
                       core::Tensor<double>& work_buf,
                       core::Arena* scratch) {
  const std::size_t n = M.dim(0);
  M_inv_out.resize({n, n}, false);
  if (n == 0)
    return;
  if (n == 1) {
    M_inv_out(0, 0) = scale_out / std::max(M(0, 0), 1.0e-30);
    return;
  }

  work_buf.resize({n, n}, false);
  std::memcpy(work_buf.data(), M.data(), n * n * sizeof(double));
  const char uplo = 'U';
  const int ni = static_cast<int>(n);
  int info = 0;
  dpotrf_(&uplo, &ni, work_buf.data(), &ni, &info);
  if (info == 0) {
    dpotri_(&uplo, &ni, work_buf.data(), &ni, &info);
  }
  bool ok = (info == 0);
  if (ok) {
    for (std::size_t i = 0; i < n && ok; ++i) {
      const double* row_i = work_buf.matrix_view().row_ptr(i);
      for (std::size_t j = 0; j <= i; ++j) {
        if (!std::isfinite(row_i[j])) {
          ok = false;
          break;
        }
      }
    }
  }
  if (ok) {
    for (std::size_t i = 0; i < n; ++i) {
      const double* w_row = work_buf.matrix_view().row_ptr(i);
      double* out_row = M_inv_out.matrix_view().row_ptr(i);
      for (std::size_t j = 0; j <= i; ++j) {
        const double v = scale_out * w_row[j];
        out_row[j] = v;
        M_inv_out(j, i) = v;
      }
    }
    return;
  }

  // Fallback: `eigh_symmetric`
  core::Tensor<double> V({n, n}, false);
  std::vector<double> eigs(n, 0.0);
  core::linalg::eigh_symmetric(M.matrix_view(), eigs.data(), V.matrix_view(), scratch);
  core::Tensor<double> V_scaled({n, n}, false);
  for (std::size_t r = 0; r < n; ++r) {
    for (std::size_t c = 0; c < n; ++c) {
      const double inv_e = scale_out / std::max(eigs[c], 1.0e-30);
      V_scaled(r, c) = V(r, c) * inv_e;
    }
  }
  core::linalg::gemm(V_scaled.matrix_view(), V.matrix_view(), M_inv_out.matrix_view(), 1.0, 0.0,
                     core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
}

void pack_dense_theta(const ParamBlockMeta& meta, const double* vec, core::MatrixView<double> Theta_out) {
  const std::size_t d_in = meta.in_dim;
  const std::size_t d_out = meta.out_dim;
  for (std::size_t r = 0; r < d_in; ++r) {
    std::memcpy(Theta_out.row_ptr(r), vec + meta.offset + r * d_out, d_out * sizeof(double));
  }
  if (meta.has_bias) {
    std::memcpy(Theta_out.row_ptr(d_in), vec + meta.bias_offset, d_out * sizeof(double));
  }
}

void unpack_dense_theta(const ParamBlockMeta& meta, core::ConstMatrixView Theta_in, double* vec_out) {
  const std::size_t d_in = meta.in_dim;
  const std::size_t d_out = meta.out_dim;
  for (std::size_t r = 0; r < d_in; ++r) {
    std::memcpy(vec_out + meta.offset + r * d_out, Theta_in.row_ptr(r), d_out * sizeof(double));
  }
  if (meta.has_bias) {
    std::memcpy(vec_out + meta.bias_offset, Theta_in.row_ptr(d_in), d_out * sizeof(double));
  }
}

/// Pack/unpack `QmcBlockedDense` `sigma` (`[k=3, m=3, j=N_atom, n=N_orb]`) for atom `j`
/// into `[3, 3 * N_orb]` (`row = k`, `col = m * N_orb + n`).
void pack_qmc_atom_theta(const ParamBlockMeta& meta,
                         std::size_t atom_j,
                         const double* vec,
                         core::MatrixView<double> S_out) {
  const std::size_t n_atoms = std::max<std::size_t>(meta.repeat_count, 1);
  const std::size_t d_g = meta.out_dim;  // 3 * N_orb
  const std::size_t n_orb = d_g / 3;
  const double* base = vec + meta.offset;
  for (std::size_t k = 0; k < 3; ++k) {
    double* dst_row = S_out.row_ptr(k);
    for (std::size_t m = 0; m < 3; ++m) {
      const double* src = base + ((k * 3 + m) * n_atoms + atom_j) * n_orb;
      std::memcpy(dst_row + m * n_orb, src, n_orb * sizeof(double));
    }
  }
}

void unpack_qmc_atom_theta(const ParamBlockMeta& meta,
                           std::size_t atom_j,
                           core::ConstMatrixView S_in,
                           double* vec_out) {
  const std::size_t n_atoms = std::max<std::size_t>(meta.repeat_count, 1);
  const std::size_t d_g = meta.out_dim;
  const std::size_t n_orb = d_g / 3;
  double* base = vec_out + meta.offset;
  for (std::size_t k = 0; k < 3; ++k) {
    const double* src_row = S_in.row_ptr(k);
    for (std::size_t m = 0; m < 3; ++m) {
      double* dst = base + ((k * 3 + m) * n_atoms + atom_j) * n_orb;
      std::memcpy(dst, src_row + m * n_orb, n_orb * sizeof(double));
    }
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// WeightedMovingAverage
// -----------------------------------------------------------------------------

void WeightedMovingAverage::update(const double* batch_stat, double ema_old, double ema_new) {
  const std::size_t sz = value.size();
  if (sz == 0)
    return;

  const double pos_new = ema_new > 0.0 ? ema_new : 0.0;
  weight = ema_old * weight + pos_new;
  const double safe_w = std::max(weight, 1.0e-30);
  const double eta_old = 1.0 - (pos_new / safe_w);
  const double eta_new = std::abs(ema_new) / safe_w;

  double* v = value.data();
  for (std::size_t i = 0; i < sz; ++i) {
    v[i] = eta_old * v[i] + eta_new * batch_stat[i];
  }
}

// -----------------------------------------------------------------------------
// KfacCurvatureEstimator
// -----------------------------------------------------------------------------

KfacCurvatureEstimator::KfacCurvatureEstimator(const std::vector<ParamBlockMeta>& blocks,
                                               std::size_t num_params,
                                               KfacGenericDiagMode generic_mode) {
  init(blocks, num_params, generic_mode);
}

void KfacCurvatureEstimator::init(const std::vector<ParamBlockMeta>& blocks,
                                  std::size_t num_params,
                                  KfacGenericDiagMode generic_mode) {
  num_params_ = num_params;
  generic_mode_ = generic_mode;
  blocks_ = blocks;
  states_.clear();
  states_.resize(blocks_.size());
  covered_mask_.assign(num_params, false);

  for (std::size_t bi = 0; bi < blocks_.size(); ++bi) {
    const ParamBlockMeta& m = blocks_[bi];
    BlockState& st = states_[bi];
    st.meta = m;

    auto mark_range = [&](std::size_t off, std::size_t len) {
      const std::size_t end = std::min(off + len, num_params);
      for (std::size_t idx = off; idx < end; ++idx)
        covered_mask_[idx] = true;
    };

    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const std::size_t d_a = m.in_dim + (m.has_bias ? 1 : 0);
      const std::size_t d_g = m.out_dim;
      st.kron.resize(1);
      SubKroneckerState& sk = st.kron[0];
      sk.d_a = d_a;
      sk.d_g = d_g;
      sk.ema_a.init_zeros({d_a, d_a});
      sk.ema_g.init_zeros({d_g, d_g});
      sk.batch_a.resize({d_a, d_a}, true);
      sk.batch_g.resize({d_g, d_g}, true);
      mark_range(m.offset, m.in_dim * m.out_dim);
      if (m.has_bias)
        mark_range(m.bias_offset, m.out_dim);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      const std::size_t n_atoms = std::max<std::size_t>(m.repeat_count, 1);
      const std::size_t d_a = 3;
      const std::size_t d_g = m.out_dim;  // 3 * N_orb
      st.kron.resize(n_atoms);
      for (std::size_t j = 0; j < n_atoms; ++j) {
        SubKroneckerState& sk = st.kron[j];
        sk.d_a = d_a;
        sk.d_g = d_g;
        sk.ema_a.init_zeros({d_a, d_a});
        sk.ema_g.init_zeros({d_g, d_g});
        sk.batch_a.resize({d_a, d_a}, true);
        sk.batch_g.resize({d_g, d_g}, true);
      }
      mark_range(m.offset, m.size);
    } else {
      st.ema_diag.init_zeros({m.size});
      st.batch_diag_sq.resize({m.size}, true);
      st.batch_sum_re.resize({m.size}, true);
      st.batch_sum_im.resize({m.size}, true);
      st.inv_diag.assign(m.size, 1.0);
      mark_range(m.offset, m.size);
    }
  }

  uncovered_ema_.init_zeros({num_params});
  uncovered_inv_.assign(num_params, 1.0);
  inverses_ready_ = false;
  eigenbases_ready_ = false;
  has_centered_diag_ = false;
}

void KfacCurvatureEstimator::begin_batch() {
  for (auto& st : states_) {
    for (auto& sk : st.kron) {
      sk.batch_a.set_zero();
      sk.batch_g.set_zero();
    }
    st.batch_diag_sq.set_zero();
    st.batch_sum_re.set_zero();
    st.batch_sum_im.set_zero();
  }
}

void KfacCurvatureEstimator::accumulate_dense(std::size_t block_idx,
                                              core::ConstMatrixView X,
                                              bool has_bias,
                                              core::ConstMatrixView dY_re,
                                              core::ConstMatrixView dY_im) {
  if (block_idx >= states_.size())
    return;
  BlockState& st = states_[block_idx];
  if (st.kron.empty())
    return;
  SubKroneckerState& sk = st.kron[0];
  core::vjp::accumulate_kronecker_stats(X, has_bias && st.meta.has_bias, dY_re, dY_im, sk.batch_a.matrix_view(),
                                        sk.batch_g.matrix_view(), 1.0, 2.0);
}

void KfacCurvatureEstimator::accumulate_qmc_blocked_dense(std::size_t block_idx,
                                                          std::size_t atom_idx,
                                                          core::ConstMatrixView ae_atom,
                                                          core::ConstMatrixView dY_re,
                                                          core::ConstMatrixView dY_im) {
  if (block_idx >= states_.size())
    return;
  BlockState& st = states_[block_idx];
  if (atom_idx >= st.kron.size())
    return;
  SubKroneckerState& sk = st.kron[atom_idx];
  core::vjp::accumulate_kronecker_stats(ae_atom, false, dY_re, dY_im, sk.batch_a.matrix_view(),
                                        sk.batch_g.matrix_view(), 1.0, 2.0);
}

void KfacCurvatureEstimator::accumulate_diagonal(std::size_t block_idx,
                                                 const double* dparam_re,
                                                 const double* dparam_im,
                                                 std::size_t n) {
  if (block_idx >= states_.size())
    return;
  BlockState& st = states_[block_idx];
  const std::size_t cnt = std::min(n, st.batch_diag_sq.size());
  double* sq = st.batch_diag_sq.data();
  double* s_re = st.batch_sum_re.data();
  double* s_im = st.batch_sum_im.data();

  for (std::size_t i = 0; i < cnt; ++i) {
    const double gr = dparam_re != nullptr ? dparam_re[i] : 0.0;
    const double gi = dparam_im != nullptr ? dparam_im[i] : 0.0;
    sq[i] += 2.0 * (gr * gr + gi * gi);
    s_re[i] += gr;
    s_im[i] += gi;
  }
}

void KfacCurvatureEstimator::merge_block_from(std::size_t bi, const KfacCurvatureEstimator& worker) {
  if (bi >= states_.size())
    return;
  BlockState& dst = states_[bi];
  const BlockState& src = worker.states_[bi];
  for (std::size_t sub = 0; sub < dst.kron.size(); ++sub) {
    core::linalg::axpy(dst.kron[sub].batch_a.size(), 1.0, src.kron[sub].batch_a.data(), dst.kron[sub].batch_a.data());
    core::linalg::axpy(dst.kron[sub].batch_g.size(), 1.0, src.kron[sub].batch_g.data(), dst.kron[sub].batch_g.data());
  }
  if (!dst.batch_diag_sq.empty()) {
    core::linalg::axpy(dst.batch_diag_sq.size(), 1.0, src.batch_diag_sq.data(), dst.batch_diag_sq.data());
    core::linalg::axpy(dst.batch_sum_re.size(), 1.0, src.batch_sum_re.data(), dst.batch_sum_re.data());
    core::linalg::axpy(dst.batch_sum_im.size(), 1.0, src.batch_sum_im.data(), dst.batch_sum_im.data());
  }
}

void KfacCurvatureEstimator::merge_batch_from(const KfacCurvatureEstimator& worker) {
  core::linalg::ScopedBlasSingleThread blas_guard;
  assert(worker.states_.size() == states_.size());
  for (std::size_t bi = 0; bi < states_.size(); ++bi) {
    merge_block_from(bi, worker);
  }
}

void KfacCurvatureEstimator::finalize_batch_and_update_ema(std::size_t num_walkers,
                                                           double cov_ema_decay,
                                                           bool center_diag) {
  if (num_walkers == 0)
    return;
  core::linalg::ScopedBlasSingleThread blas_guard;
  const double inv_b = 1.0 / static_cast<double>(num_walkers);

  for (auto& st : states_) {
    if (!st.kron.empty()) {
      for (auto& sk : st.kron) {
        core::linalg::scal(sk.batch_a.size(), inv_b, sk.batch_a.data());
        core::linalg::scal(sk.batch_g.size(), inv_b, sk.batch_g.data());
        sk.ema_a.update(sk.batch_a.data(), cov_ema_decay, 1.0);
        sk.ema_g.update(sk.batch_g.data(), cov_ema_decay, 1.0);
      }
    } else if (!st.batch_diag_sq.empty()) {
      const std::size_t sz = st.batch_diag_sq.size();
      std::vector<double> stat(sz, 0.0);
      if (st.meta.kfac_type == ParamBlockType::Diagonal && generic_mode_ == KfacGenericDiagMode::KfacJaxNaive) {
        // Exact `kfac_jax.NaiveDiagonal`: `(2 / B) * ((sum_b O_re)^2 + (sum_b O_im)^2)`
        const double* sr = st.batch_sum_re.data();
        const double* si = st.batch_sum_im.data();
        for (std::size_t i = 0; i < sz; ++i) {
          stat[i] = 2.0 * inv_b * (sr[i] * sr[i] + si[i] * si[i]);
        }
      } else {
        // Unbiased per-walker Fisher diagonal (`ScaleShiftDiagonal` & `PerWalkerExact`):
        const double* sq = st.batch_diag_sq.data();
        const double* sr = st.batch_sum_re.data();
        const double* si = st.batch_sum_im.data();
        if (center_diag && sz > 0) {
          has_centered_diag_ = true;
          for (std::size_t i = 0; i < sz; ++i) {
            const double mr = inv_b * sr[i];
            const double mi = inv_b * si[i];
            stat[i] = std::max(inv_b * sq[i] - 2.0 * (mr * mr + mi * mi), 0.0);
          }
        } else {
          for (std::size_t i = 0; i < sz; ++i) {
            stat[i] = inv_b * sq[i];
          }
        }
      }
      st.ema_diag.update(stat.data(), cov_ema_decay, 1.0);
    }
  }
}

void KfacCurvatureEstimator::update_ema_from_centered_scores(core::ConstMatrixView A_centered, double cov_ema_decay) {
  const std::size_t M = A_centered.rows();
  if (M == 0 || A_centered.cols() != num_params_)
    return;
  core::linalg::ScopedBlasSingleThread blas_guard;

  core::Tensor<double> theta_buf;
  core::Tensor<double> ca_buf;
  core::Tensor<double> cg_buf;

  for (auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      SubKroneckerState& sk = st.kron[0];
      theta_buf.resize({sk.d_a, sk.d_g}, false);
      ca_buf.resize({sk.d_a, sk.d_a}, true);
      cg_buf.resize({sk.d_g, sk.d_g}, true);
      for (std::size_t r = 0; r < M; ++r) {
        pack_dense_theta(m, A_centered.row_ptr(r), theta_buf.matrix_view());
        core::linalg::gemm(theta_buf.matrix_view(), theta_buf.matrix_view(), ca_buf.matrix_view(), 1.0, 1.0,
                           core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
        core::linalg::gemm(theta_buf.matrix_view(), theta_buf.matrix_view(), cg_buf.matrix_view(), 1.0, 1.0,
                           core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
      }
      sk.ema_a.update(ca_buf.data(), cov_ema_decay, 1.0);
      sk.ema_g.update(cg_buf.data(), cov_ema_decay, 1.0);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        SubKroneckerState& sk = st.kron[j];
        theta_buf.resize({sk.d_a, sk.d_g}, false);
        ca_buf.resize({sk.d_a, sk.d_a}, true);
        cg_buf.resize({sk.d_g, sk.d_g}, true);
        for (std::size_t r = 0; r < M; ++r) {
          pack_qmc_atom_theta(m, j, A_centered.row_ptr(r), theta_buf.matrix_view());
          core::linalg::gemm(theta_buf.matrix_view(), theta_buf.matrix_view(), ca_buf.matrix_view(), 1.0, 1.0,
                             core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
          core::linalg::gemm(theta_buf.matrix_view(), theta_buf.matrix_view(), cg_buf.matrix_view(), 1.0, 1.0,
                             core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
        }
        sk.ema_a.update(ca_buf.data(), cov_ema_decay, 1.0);
        sk.ema_g.update(cg_buf.data(), cov_ema_decay, 1.0);
      }
    } else if (!st.ema_diag.value.empty()) {
      const std::size_t sz = st.ema_diag.value.size();
      std::vector<double> stat(sz, 0.0);
      const std::size_t end = std::min(m.offset + sz, num_params_);
      for (std::size_t r = 0; r < M; ++r) {
        const double* row = A_centered.row_ptr(r);
        for (std::size_t idx = m.offset; idx < end; ++idx) {
          const double v = row[idx];
          stat[idx - m.offset] += v * v;
        }
      }
      st.ema_diag.update(stat.data(), cov_ema_decay, 1.0);
    }
  }
}

void KfacCurvatureEstimator::update_inverses(double identity_weight, core::Arena* scratch) {
  core::linalg::ScopedBlasSingleThread blas_guard;
  const double id_safe = std::max(identity_weight, 1.0e-30);
  core::Tensor<double> a_hat, g_hat, work_buf;
  for (auto& st : states_) {
    const double s = st.meta.fixed_scale();
    const double tilde_gamma = id_safe / s;
    const double inv_sqrt_s = 1.0 / std::sqrt(s);

    if (!st.kron.empty()) {
      for (auto& sk : st.kron) {
        compute_pi_adjusted_2d(sk.ema_a.value.matrix_view(), sk.ema_g.value.matrix_view(), tilde_gamma, a_hat, g_hat);
        invert_psd_scaled(a_hat, inv_sqrt_s, sk.inv_a_scaled, work_buf, scratch);
        invert_psd_scaled(g_hat, inv_sqrt_s, sk.inv_g_scaled, work_buf, scratch);
      }
    } else {
      const std::size_t sz = st.ema_diag.value.size();
      st.inv_diag.resize(sz);
      const double* d = st.ema_diag.value.data();
      for (std::size_t i = 0; i < sz; ++i) {
        st.inv_diag[i] = 1.0 / std::max(s * d[i] + id_safe, 1.0e-30);
      }
    }
  }

  const double inv_uncov = 1.0 / id_safe;
  std::fill(uncovered_inv_.begin(), uncovered_inv_.end(), inv_uncov);
  inverses_ready_ = true;
}

void KfacCurvatureEstimator::apply_inverse(const double* grad_in, double* precond_out) const {
  if (!inverses_ready_) {
    throw std::logic_error("KfacCurvatureEstimator::apply_inverse called before inverses_ready_");
  }
  if (num_params_ == 0)
    return;
  core::linalg::ScopedBlasSingleThread blas_guard;

  // Handle any uncovered indices with identity/damping fallback:
  for (std::size_t j = 0; j < num_params_; ++j) {
    if (!covered_mask_[j]) {
      precond_out[j] = uncovered_inv_[j] * grad_in[j];
    }
  }

  std::vector<double> buf_in, buf_tmp, buf_out;
  auto ensure_scratch = [&](std::size_t n) {
    if (buf_in.size() < n) {
      buf_in.resize(n);
      buf_tmp.resize(n);
      buf_out.resize(n);
    }
  };

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerState& sk = st.kron[0];
      ensure_scratch(sk.d_a * sk.d_g);
      core::MatrixView<double> G_theta(buf_in.data(), sk.d_a, sk.d_g);
      core::MatrixView<double> tmp(buf_tmp.data(), sk.d_a, sk.d_g);
      core::MatrixView<double> P_theta(buf_out.data(), sk.d_a, sk.d_g);
      pack_dense_theta(m, grad_in, G_theta);
      core::linalg::gemm(sk.inv_a_scaled.matrix_view(), G_theta, tmp, 1.0, 0.0);
      core::linalg::gemm(tmp, sk.inv_g_scaled.matrix_view(), P_theta, 1.0, 0.0, core::linalg::Transpose::kNoTrans,
                         core::linalg::Transpose::kTrans);
      unpack_dense_theta(m, P_theta, precond_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        const SubKroneckerState& sk = st.kron[j];
        ensure_scratch(sk.d_a * sk.d_g);
        core::MatrixView<double> S_in(buf_in.data(), sk.d_a, sk.d_g);
        core::MatrixView<double> tmp(buf_tmp.data(), sk.d_a, sk.d_g);
        core::MatrixView<double> S_out(buf_out.data(), sk.d_a, sk.d_g);
        pack_qmc_atom_theta(m, j, grad_in, S_in);
        core::linalg::gemm(sk.inv_a_scaled.matrix_view(), S_in, tmp, 1.0, 0.0);
        core::linalg::gemm(tmp, sk.inv_g_scaled.matrix_view(), S_out, 1.0, 0.0, core::linalg::Transpose::kNoTrans,
                           core::linalg::Transpose::kTrans);
        unpack_qmc_atom_theta(m, j, S_out, precond_out);
      }
    } else {
      const std::size_t end = std::min(m.offset + m.size, num_params_);
      for (std::size_t idx = m.offset; idx < end; ++idx) {
        precond_out[idx] = st.inv_diag[idx - m.offset] * grad_in[idx];
      }
    }
  }
}

void KfacCurvatureEstimator::apply_inverse_batch(core::ConstMatrixView O_in, core::MatrixView<double> Z_out) const {
  if (!inverses_ready_) {
    throw std::logic_error("KfacCurvatureEstimator::apply_inverse_batch called before inverses_ready_");
  }
  const std::size_t M = O_in.rows();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (M > 4)
#endif
  for (std::size_t i = 0; i < M; ++i) {
    core::linalg::ScopedBlasSingleThread guard;
    apply_inverse(O_in.row_ptr(i), Z_out.row_ptr(i));
  }
}

void KfacCurvatureEstimator::apply_damped_forward(const double* vec_in, double* fv_out, double identity_weight) const {
  if (num_params_ == 0)
    return;
  core::linalg::ScopedBlasSingleThread blas_guard;
  for (std::size_t j = 0; j < num_params_; ++j) {
    if (!covered_mask_[j]) {
      fv_out[j] = identity_weight * vec_in[j];
    }
  }

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    const double s = m.fixed_scale();

    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerState& sk = st.kron[0];
      core::Tensor<double> V({sk.d_a, sk.d_g}, false);
      core::Tensor<double> tmp({sk.d_a, sk.d_g}, false);
      pack_dense_theta(m, vec_in, V.matrix_view());
      // Exact `(s * (A kron G) + identity_weight * I) V = s * A * V * G^T + identity_weight * V`:
      core::linalg::gemm(sk.ema_a.value.matrix_view(), V.matrix_view(), tmp.matrix_view(), s, 0.0);
      core::Tensor<double> Out = V;
      core::linalg::gemm(tmp.matrix_view(), sk.ema_g.value.matrix_view(), Out.matrix_view(), 1.0, identity_weight,
                         core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
      unpack_dense_theta(m, Out.matrix_view(), fv_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        const SubKroneckerState& sk = st.kron[j];
        core::Tensor<double> V({sk.d_a, sk.d_g}, false);
        core::Tensor<double> tmp({sk.d_a, sk.d_g}, false);
        pack_qmc_atom_theta(m, j, vec_in, V.matrix_view());
        core::linalg::gemm(sk.ema_a.value.matrix_view(), V.matrix_view(), tmp.matrix_view(), s, 0.0);
        core::Tensor<double> Out = V;
        core::linalg::gemm(tmp.matrix_view(), sk.ema_g.value.matrix_view(), Out.matrix_view(), 1.0, identity_weight,
                           core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
        unpack_qmc_atom_theta(m, j, Out.matrix_view(), fv_out);
      }
    } else {
      const double* d = st.ema_diag.value.data();
      const std::size_t end = std::min(m.offset + m.size, num_params_);
      for (std::size_t idx = m.offset; idx < end; ++idx) {
        fv_out[idx] = (s * d[idx - m.offset] + identity_weight) * vec_in[idx];
      }
    }
  }
}

// -----------------------------------------------------------------------------
// EKFAC Kronecker Eigenbasis Operations (`P_k = diag(Q_A (x) Q_G)`)
// -----------------------------------------------------------------------------

void KfacCurvatureEstimator::update_eigenbases(core::Arena* scratch) {
  core::linalg::ScopedBlasSingleThread blas_guard;
  auto compute_eig = [&](const core::Tensor<double>& M, core::Tensor<double>& Q_out, std::vector<double>& s_out) {
    const std::size_t n = M.dim(0);
    Q_out.resize({n, n}, true);
    s_out.assign(n, 0.0);
    if (n == 0)
      return;
    if (n == 1) {
      Q_out(0, 0) = 1.0;
      s_out[0] = std::max(M(0, 0), 0.0);
      return;
    }
    core::Tensor<double> sym({n, n}, false);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double v = 0.5 * (M(i, j) + M(j, i));
        sym(i, j) = v;
        sym(j, i) = v;
      }
    }
    if (core::linalg::eigh_symmetric(sym.matrix_view(), s_out.data(), Q_out.matrix_view(), scratch) != 0) {
      Q_out.set_zero();
      for (std::size_t i = 0; i < n; ++i) {
        Q_out(i, i) = 1.0;
        s_out[i] = std::max(sym(i, i), 0.0);
      }
    } else {
      for (std::size_t i = 0; i < n; ++i) {
        s_out[i] = std::max(s_out[i], 0.0);
      }
    }
  };

  for (auto& st : states_) {
    for (auto& sk : st.kron) {
      compute_eig(sk.ema_a.value, sk.eig_q_a, sk.eig_s_a);
      compute_eig(sk.ema_g.value, sk.eig_q_g, sk.eig_s_g);
    }
  }
  eigenbases_ready_ = true;
}

namespace {

/// Exact 1D `kfac_jax.utils.pi_adjusted_kronecker_factors(s_a, s_g, damping=tilde_gamma)`.
void compute_pi_adjusted_1d(const std::vector<double>& s_a,
                            const std::vector<double>& s_g,
                            double tilde_gamma,
                            std::vector<double>& s_a_pi,
                            std::vector<double>& s_g_pi) {
  const std::size_t d_a = s_a.size();
  const std::size_t d_g = s_g.size();
  s_a_pi.assign(d_a, 0.0);
  s_g_pi.assign(d_g, 0.0);
  if (d_a == 0 || d_g == 0)
    return;

  const double d_safe = std::max(tilde_gamma, 1.0e-30);
  double tr_a = 0.0;
  for (double v : s_a)
    tr_a += std::max(v, 0.0);
  const double n_a = tr_a / static_cast<double>(d_a);

  double tr_g = 0.0;
  for (double v : s_g)
    tr_g += std::max(v, 0.0);
  const double n_g = tr_g / static_cast<double>(d_g);

  if (n_a <= 0.0 || n_g <= 0.0) {
    const double c_k = std::sqrt(d_safe);
    std::fill(s_a_pi.begin(), s_a_pi.end(), c_k);
    std::fill(s_g_pi.begin(), s_g_pi.end(), c_k);
    return;
  }

  const int num_non_scalars = (d_a > 1 ? 1 : 0) + (d_g > 1 ? 1 : 0);
  if (num_non_scalars == 0) {
    const double c_k = std::sqrt(n_a * n_g + d_safe);
    s_a_pi[0] = c_k;
    s_g_pi[0] = c_k;
    return;
  }

  const double c_k = std::exp(0.5 * (std::log(n_a) + std::log(n_g)));
  double d_hat = std::sqrt(d_safe) / c_k;
  if (num_non_scalars == 1) {
    d_hat = d_safe / (c_k * c_k);
  }

  if (d_a == 1) {
    s_a_pi[0] = c_k;
  } else {
    const double scale_a = c_k / n_a;
    const double add_a = c_k * d_hat;
    for (std::size_t i = 0; i < d_a; ++i) {
      s_a_pi[i] = std::max(s_a[i], 0.0) * scale_a + add_a;
    }
  }

  if (d_g == 1) {
    s_g_pi[0] = c_k;
  } else {
    const double scale_g = c_k / n_g;
    const double add_g = c_k * d_hat;
    for (std::size_t i = 0; i < d_g; ++i) {
      s_g_pi[i] = std::max(s_g[i], 0.0) * scale_g + add_g;
    }
  }
}

}  // namespace

void KfacCurvatureEstimator::extract_kfac_diag(double* kfac_diag_out) const {
  if (!eigenbases_ready_) {
    throw std::logic_error("KfacCurvatureEstimator::extract_kfac_diag called before update_eigenbases()");
  }
  if (num_params_ == 0)
    return;
  std::memset(kfac_diag_out, 0, num_params_ * sizeof(double));

  auto sub_trace_inv = [](const SubKroneckerState& sk) noexcept {
    double ta = 0.0, tg = 0.0;
    for (double v : sk.eig_s_a)
      ta += std::max(v, 0.0);
    for (double v : sk.eig_s_g)
      tg += std::max(v, 0.0);
    const double T = std::sqrt(ta * tg);
    return (T > 1.0e-30) ? (1.0 / T) : 0.0;
  };

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    const double s_fixed = centered_marginal_mode_ ? 1.0 : m.fixed_scale();
    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerState& sk = st.kron[0];
      const double s = centered_marginal_mode_ ? sub_trace_inv(sk) : s_fixed;
      core::Tensor<double> E({sk.d_a, sk.d_g}, false);
      for (std::size_t r = 0; r < sk.d_a; ++r) {
        const double sr = s * std::max(sk.eig_s_a[r], 0.0);
        double* row = E.matrix_view().row_ptr(r);
        for (std::size_t c = 0; c < sk.d_g; ++c) {
          row[c] = sr * std::max(sk.eig_s_g[c], 0.0);
        }
      }
      unpack_dense_theta(m, E.matrix_view(), kfac_diag_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        const SubKroneckerState& sk = st.kron[j];
        const double s = centered_marginal_mode_ ? sub_trace_inv(sk) : s_fixed;
        core::Tensor<double> E({sk.d_a, sk.d_g}, false);
        for (std::size_t r = 0; r < sk.d_a; ++r) {
          const double sr = s * std::max(sk.eig_s_a[r], 0.0);
          double* row = E.matrix_view().row_ptr(r);
          for (std::size_t c = 0; c < sk.d_g; ++c) {
            row[c] = sr * std::max(sk.eig_s_g[c], 0.0);
          }
        }
        unpack_qmc_atom_theta(m, j, E.matrix_view(), kfac_diag_out);
      }
    } else {
      const double* d = st.ema_diag.value.data();
      const std::size_t end = std::min(m.offset + m.size, num_params_);
      for (std::size_t idx = m.offset; idx < end; ++idx) {
        kfac_diag_out[idx] = s_fixed * std::max(d[idx - m.offset], 0.0);
      }
    }
  }
}

void KfacCurvatureEstimator::compute_pi_damping_cross(const double* kfac_diag,
                                                      double identity_weight,
                                                      double* m_cross_out,
                                                      bool use_centered_ratios) const {
  if (!eigenbases_ready_) {
    throw std::logic_error("KfacCurvatureEstimator::compute_pi_damping_cross called before update_eigenbases()");
  }
  if (num_params_ == 0)
    return;
  const double id_w = std::max(identity_weight, 1.0e-30);

  if (centered_marginal_mode_) {
    std::fill(m_cross_out, m_cross_out + num_params_, id_w);
    auto fill_centered_cross = [&](const SubKroneckerState& sk, core::MatrixView<double> E) {
      double ta = 0.0, tg = 0.0;
      for (double v : sk.eig_s_a)
        ta += std::max(v, 0.0);
      for (double v : sk.eig_s_g)
        tg += std::max(v, 0.0);
      const double T = std::sqrt(ta * tg);
      if (sk.d_a > 1 && sk.d_g > 1 && T > 1.0e-30) {
        const double root = std::sqrt(id_w / T);
        const double ca = root * std::sqrt(static_cast<double>(sk.d_a) / static_cast<double>(sk.d_g));
        const double cg = root * std::sqrt(static_cast<double>(sk.d_g) / static_cast<double>(sk.d_a));
        for (std::size_t r = 0; r < sk.d_a; ++r) {
          const double va = ca * std::max(sk.eig_s_a[r], 0.0) + id_w;
          double* row = E.row_ptr(r);
          for (std::size_t c = 0; c < sk.d_g; ++c) {
            row[c] = va + cg * std::max(sk.eig_s_g[c], 0.0);
          }
        }
      } else {
        for (std::size_t r = 0; r < sk.d_a; ++r) {
          double* row = E.row_ptr(r);
          for (std::size_t c = 0; c < sk.d_g; ++c)
            row[c] = id_w;
        }
      }
    };
    for (const auto& st : states_) {
      const ParamBlockMeta& m = st.meta;
      if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
        const SubKroneckerState& sk = st.kron[0];
        core::Tensor<double> E({sk.d_a, sk.d_g}, false);
        fill_centered_cross(sk, E.matrix_view());
        unpack_dense_theta(m, E.matrix_view(), m_cross_out);
      } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
        for (std::size_t j = 0; j < st.kron.size(); ++j) {
          const SubKroneckerState& sk = st.kron[j];
          core::Tensor<double> E({sk.d_a, sk.d_g}, false);
          fill_centered_cross(sk, E.matrix_view());
          unpack_qmc_atom_theta(m, j, E.matrix_view(), m_cross_out);
        }
      }
    }
    return;
  }

  std::vector<double> m_pi(num_params_, id_w);
  std::vector<double> pi_scale(num_params_, 1.0);

  std::vector<double> s_a_pi, s_g_pi;
  for (std::size_t bi = 0; bi < states_.size(); ++bi) {
    const auto& st = states_[bi];
    const ParamBlockMeta& m = st.meta;
    const double s = m.fixed_scale();
    const double safe_s = std::max(s, 1.0e-30);
    const double tilde_gamma = id_w / safe_s;
    const double inv_r = (use_centered_ratios && bi < last_centered_ratios_.size()) ? last_centered_ratios_[bi] : -1.0;
    const double sqrt_r = (inv_r >= 0.0) ? std::sqrt(inv_r) : 1.0;

    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerState& sk = st.kron[0];
      compute_pi_adjusted_1d(sk.eig_s_a, sk.eig_s_g, tilde_gamma, s_a_pi, s_g_pi);
      core::Tensor<double> E({sk.d_a, sk.d_g}, false);
      for (std::size_t r = 0; r < sk.d_a; ++r) {
        double* row = E.matrix_view().row_ptr(r);
        for (std::size_t c = 0; c < sk.d_g; ++c) {
          row[c] = (s > 1.0e-30) ? (s * s_a_pi[r] * s_g_pi[c]) : id_w;
        }
      }
      unpack_dense_theta(m, E.matrix_view(), m_pi.data());
      if (inv_r >= 0.0) {
        const std::size_t l1 = std::min(m.in_dim * m.out_dim, num_params_ > m.offset ? num_params_ - m.offset : 0);
        for (std::size_t i = 0; i < l1; ++i)
          pi_scale[m.offset + i] = sqrt_r;
        if (m.has_bias) {
          const std::size_t l2 = std::min(m.out_dim, num_params_ > m.bias_offset ? num_params_ - m.bias_offset : 0);
          for (std::size_t i = 0; i < l2; ++i)
            pi_scale[m.bias_offset + i] = sqrt_r;
        }
      }
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        const SubKroneckerState& sk = st.kron[j];
        compute_pi_adjusted_1d(sk.eig_s_a, sk.eig_s_g, tilde_gamma, s_a_pi, s_g_pi);
        core::Tensor<double> E({sk.d_a, sk.d_g}, false);
        for (std::size_t r = 0; r < sk.d_a; ++r) {
          double* row = E.matrix_view().row_ptr(r);
          for (std::size_t c = 0; c < sk.d_g; ++c) {
            row[c] = (s > 1.0e-30) ? (s * s_a_pi[r] * s_g_pi[c]) : id_w;
          }
        }
        unpack_qmc_atom_theta(m, j, E.matrix_view(), m_pi.data());
      }
      if (inv_r >= 0.0) {
        const std::size_t end = std::min(m.offset + m.size, num_params_);
        for (std::size_t idx = m.offset; idx < end; ++idx)
          pi_scale[idx] = sqrt_r;
      }
    } else {
      const double* d = st.ema_diag.value.data();
      const std::size_t end = std::min(m.offset + m.size, num_params_);
      for (std::size_t idx = m.offset; idx < end; ++idx) {
        m_pi[idx] = s * std::max(d[idx - m.offset], 0.0) + id_w;
      }
    }
  }

  for (std::size_t j = 0; j < num_params_; ++j) {
    const double raw = std::max(m_pi[j] - kfac_diag[j], id_w);
    m_cross_out[j] = pi_scale[j] * std::max(raw - id_w, 0.0) + id_w;
  }
}

void KfacCurvatureEstimator::calibrate_ekfac_diag(const double* ekfac_hat,
                                                  const double* kfac_diag,
                                                  EkfacMode mode,
                                                  double* calibrated_out,
                                                  double shrink_tau) const {
  if (num_params_ == 0)
    return;
  if (mode == EkfacMode::Raw) {
    if (calibrated_out != ekfac_hat) {
      std::memcpy(calibrated_out, ekfac_hat, num_params_ * sizeof(double));
    }
    return;
  }
  if (mode == EkfacMode::FloorKfac) {
    for (std::size_t j = 0; j < num_params_; ++j) {
      calibrated_out[j] = std::max(ekfac_hat[j], kfac_diag[j]);
    }
    return;
  }

  if (mode == EkfacMode::CenteredShrink) {
    const double tau = std::clamp(shrink_tau, 0.0, 1.0);
    if (calibrated_out != ekfac_hat) {
      std::memcpy(calibrated_out, ekfac_hat, num_params_ * sizeof(double));
    }
    last_centered_ratios_.assign(states_.size(), -1.0);
    constexpr double kEpsDiv = 1.0e-30;
    for (std::size_t bi = 0; bi < states_.size(); ++bi) {
      const ParamBlockMeta& m = states_[bi].meta;
      const bool is_kron =
          (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker ||
           m.kfac_type == ParamBlockType::QmcBlockedDense);
      if (!is_kron) {
        // Diagonal / ScaleShift / len<=1 blocks (e.g. simple_ee, norm_g):
        // blend subsample variance `ekfac_hat` with full-batch centered variance `0.5 * kfac_diag`
        // when centered diagonal Fisher is available, else keep centered `ekfac_hat`!
        if (has_centered_diag_) {
          const std::size_t o1 = m.offset;
          const std::size_t l1 = std::min(m.size, num_params_ > o1 ? num_params_ - o1 : 0);
          for (std::size_t i = 0; i < l1; ++i) {
            const double ek = ekfac_hat[o1 + i];
            const double kf = kfac_diag[o1 + i];
            calibrated_out[o1 + i] = (kf > 0.0) ? (0.5 * ek + 0.5 * (0.5 * kf)) : ek;
          }
        }
        continue;
      }
      const std::size_t o1 = m.offset;
      const std::size_t l1 = (m.kfac_type == ParamBlockType::QmcBlockedDense)
                                 ? std::min(m.size, num_params_ > o1 ? num_params_ - o1 : 0)
                                 : std::min(m.in_dim * m.out_dim, num_params_ > o1 ? num_params_ - o1 : 0);
      const std::size_t o2 = m.has_bias ? m.bias_offset : 0;
      const std::size_t l2 = (m.kfac_type != ParamBlockType::QmcBlockedDense && m.has_bias)
                                 ? std::min(m.out_dim, num_params_ > o2 ? num_params_ - o2 : 0)
                                 : 0;
      double tr_k = 0.0, tr_e = 0.0;
      for (std::size_t i = 0; i < l1; ++i) {
        tr_k += kfac_diag[o1 + i];
        tr_e += ekfac_hat[o1 + i];
      }
      for (std::size_t i = 0; i < l2; ++i) {
        tr_k += kfac_diag[o2 + i];
        tr_e += ekfac_hat[o2 + i];
      }
      if (tr_k > kEpsDiv && tr_e > 0.0) {
        const double inv_r = tr_e / tr_k;
        last_centered_ratios_[bi] = inv_r;
        for (std::size_t i = 0; i < l1; ++i) {
          calibrated_out[o1 + i] = (1.0 - tau) * ekfac_hat[o1 + i] + tau * (kfac_diag[o1 + i] * inv_r);
        }
        for (std::size_t i = 0; i < l2; ++i) {
          calibrated_out[o2 + i] = (1.0 - tau) * ekfac_hat[o2 + i] + tau * (kfac_diag[o2 + i] * inv_r);
        }
      }
    }
    return;
  }

  // `EkfacMode::TraceMatched`: match per-block trace `tr(ek_tm) == tr(kfac_diag)`,
  // falling back to `kfac_diag` on `dim <= 1` blocks (e.g. Jastrow) or zero-trace blocks.
  for (std::size_t j = 0; j < num_params_; ++j) {
    calibrated_out[j] = kfac_diag[j];
  }

  constexpr double kEpsTr = 1.0e-12;
  constexpr double kEpsDiv = 1.0e-30;
  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    auto calibrate_ranges = [&](std::size_t o1, std::size_t l1, std::size_t o2, std::size_t l2) {
      const std::size_t dim = l1 + l2;
      if (dim <= 1) {
        for (std::size_t i = 0; i < l1 && o1 + i < num_params_; ++i)
          calibrated_out[o1 + i] = kfac_diag[o1 + i];
        for (std::size_t i = 0; i < l2 && o2 + i < num_params_; ++i)
          calibrated_out[o2 + i] = kfac_diag[o2 + i];
        return;
      }
      double tr_k = 0.0;
      double tr_e = 0.0;
      for (std::size_t i = 0; i < l1 && o1 + i < num_params_; ++i) {
        tr_k += kfac_diag[o1 + i];
        tr_e += ekfac_hat[o1 + i];
      }
      for (std::size_t i = 0; i < l2 && o2 + i < num_params_; ++i) {
        tr_k += kfac_diag[o2 + i];
        tr_e += ekfac_hat[o2 + i];
      }
      const bool safe = (tr_e > kEpsTr * std::max(tr_k, 1.0));
      if (safe) {
        const double ratio = tr_k / std::max(tr_e, kEpsDiv);
        for (std::size_t i = 0; i < l1 && o1 + i < num_params_; ++i) {
          calibrated_out[o1 + i] = ekfac_hat[o1 + i] * ratio;
        }
        for (std::size_t i = 0; i < l2 && o2 + i < num_params_; ++i) {
          calibrated_out[o2 + i] = ekfac_hat[o2 + i] * ratio;
        }
      } else {
        for (std::size_t i = 0; i < l1 && o1 + i < num_params_; ++i)
          calibrated_out[o1 + i] = kfac_diag[o1 + i];
        for (std::size_t i = 0; i < l2 && o2 + i < num_params_; ++i)
          calibrated_out[o2 + i] = kfac_diag[o2 + i];
      }
    };

    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      calibrate_ranges(m.offset, m.in_dim * m.out_dim, m.has_bias ? m.bias_offset : 0, m.has_bias ? m.out_dim : 0);
    } else {
      calibrate_ranges(m.offset, m.size, 0, 0);
    }
  }
}

void KfacCurvatureEstimator::project_to_eigenbasis(const double* v_in, double* u_out) const {
  if (!eigenbases_ready_) {
    throw std::logic_error("KfacCurvatureEstimator::project_to_eigenbasis called before update_eigenbases()");
  }
  if (num_params_ == 0)
    return;
  core::linalg::ScopedBlasSingleThread blas_guard;
  if (u_out != v_in) {
    std::memcpy(u_out, v_in, num_params_ * sizeof(double));
  }

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerState& sk = st.kron[0];
      core::Tensor<double> V({sk.d_a, sk.d_g}, false);
      core::Tensor<double> tmp({sk.d_a, sk.d_g}, false);
      core::Tensor<double> U({sk.d_a, sk.d_g}, false);
      pack_dense_theta(m, v_in, V.matrix_view());
      // U = Q_A^T * V * Q_G:
      core::linalg::gemm(sk.eig_q_a.matrix_view(), V.matrix_view(), tmp.matrix_view(), 1.0, 0.0,
                         core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
      core::linalg::gemm(tmp.matrix_view(), sk.eig_q_g.matrix_view(), U.matrix_view(), 1.0, 0.0);
      unpack_dense_theta(m, U.matrix_view(), u_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        const SubKroneckerState& sk = st.kron[j];
        core::Tensor<double> V({sk.d_a, sk.d_g}, false);
        core::Tensor<double> tmp({sk.d_a, sk.d_g}, false);
        core::Tensor<double> U({sk.d_a, sk.d_g}, false);
        pack_qmc_atom_theta(m, j, v_in, V.matrix_view());
        core::linalg::gemm(sk.eig_q_a.matrix_view(), V.matrix_view(), tmp.matrix_view(), 1.0, 0.0,
                           core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
        core::linalg::gemm(tmp.matrix_view(), sk.eig_q_g.matrix_view(), U.matrix_view(), 1.0, 0.0);
        unpack_qmc_atom_theta(m, j, U.matrix_view(), u_out);
      }
    }
  }
}

void KfacCurvatureEstimator::project_batch_to_eigenbasis(core::ConstMatrixView O_in,
                                                         core::MatrixView<double> U_out) const {
  const std::size_t M = O_in.rows();
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel for schedule(static) if (M > 4)
#endif
  for (std::size_t i = 0; i < M; ++i) {
    core::linalg::ScopedBlasSingleThread guard;
    project_to_eigenbasis(O_in.row_ptr(i), U_out.row_ptr(i));
  }
}

void KfacCurvatureEstimator::lift_from_eigenbasis(const double* u_in, double* v_out) const {
  if (!eigenbases_ready_) {
    throw std::logic_error("KfacCurvatureEstimator::lift_from_eigenbasis called before update_eigenbases()");
  }
  if (num_params_ == 0)
    return;
  core::linalg::ScopedBlasSingleThread blas_guard;
  if (v_out != u_in) {
    std::memcpy(v_out, u_in, num_params_ * sizeof(double));
  }

  for (const auto& st : states_) {
    const ParamBlockMeta& m = st.meta;
    if (m.kfac_type == ParamBlockType::DenseKronecker || m.kfac_type == ParamBlockType::RepeatedDenseKronecker) {
      const SubKroneckerState& sk = st.kron[0];
      core::Tensor<double> U({sk.d_a, sk.d_g}, false);
      core::Tensor<double> tmp({sk.d_a, sk.d_g}, false);
      core::Tensor<double> V({sk.d_a, sk.d_g}, false);
      pack_dense_theta(m, u_in, U.matrix_view());
      // V = Q_A * U * Q_G^T:
      core::linalg::gemm(sk.eig_q_a.matrix_view(), U.matrix_view(), tmp.matrix_view(), 1.0, 0.0);
      core::linalg::gemm(tmp.matrix_view(), sk.eig_q_g.matrix_view(), V.matrix_view(), 1.0, 0.0,
                         core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
      unpack_dense_theta(m, V.matrix_view(), v_out);
    } else if (m.kfac_type == ParamBlockType::QmcBlockedDense) {
      for (std::size_t j = 0; j < st.kron.size(); ++j) {
        const SubKroneckerState& sk = st.kron[j];
        core::Tensor<double> U({sk.d_a, sk.d_g}, false);
        core::Tensor<double> tmp({sk.d_a, sk.d_g}, false);
        core::Tensor<double> V({sk.d_a, sk.d_g}, false);
        pack_qmc_atom_theta(m, j, u_in, U.matrix_view());
        core::linalg::gemm(sk.eig_q_a.matrix_view(), U.matrix_view(), tmp.matrix_view(), 1.0, 0.0);
        core::linalg::gemm(tmp.matrix_view(), sk.eig_q_g.matrix_view(), V.matrix_view(), 1.0, 0.0,
                           core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);
        unpack_qmc_atom_theta(m, j, V.matrix_view(), v_out);
      }
    }
  }
}

void KfacCurvatureEstimator::flip_eigenbasis_signs_for_test(std::size_t block_idx, std::uint64_t seed) {
  if (block_idx >= states_.size())
    return;
  core::PCG64 rng(seed);
  for (auto& sk : states_[block_idx].kron) {
    for (std::size_t c = 0; c < sk.d_a; ++c) {
      const double s = (rng.next_u64() & 1ULL) ? 1.0 : -1.0;
      for (std::size_t r = 0; r < sk.d_a; ++r)
        sk.eig_q_a(r, c) *= s;
    }
    for (std::size_t c = 0; c < sk.d_g; ++c) {
      const double s = (rng.next_u64() & 1ULL) ? 1.0 : -1.0;
      for (std::size_t r = 0; r < sk.d_g; ++r)
        sk.eig_q_g(r, c) *= s;
    }
  }
}

const core::Tensor<double>& KfacCurvatureEstimator::factor_A(std::size_t block_idx, std::size_t sub_idx) const {
  return states_.at(block_idx).kron.at(sub_idx).ema_a.value;
}

const core::Tensor<double>& KfacCurvatureEstimator::factor_G(std::size_t block_idx, std::size_t sub_idx) const {
  return states_.at(block_idx).kron.at(sub_idx).ema_g.value;
}

const core::Tensor<double>& KfacCurvatureEstimator::factor_diag(std::size_t block_idx) const {
  return states_.at(block_idx).ema_diag.value;
}

bool KfacCurvatureEstimator::has_curvature_stats() const noexcept {
  if (inverses_ready_ || eigenbases_ready_ || uncovered_ema_.weight > 0.0) {
    return true;
  }
  for (const auto& st : states_) {
    if (st.ema_diag.weight > 0.0) {
      return true;
    }
    for (const auto& sk : st.kron) {
      if (sk.ema_a.weight > 0.0 || sk.ema_g.weight > 0.0) {
        return true;
      }
    }
  }
  return false;
}

void KfacCurvatureEstimator::copy_diag_det_cols(std::size_t block_idx,
                                                std::size_t rows,
                                                std::size_t num_dets,
                                                std::size_t cols_per_det,
                                                std::size_t parent_det,
                                                std::size_t child_det) {
  if (block_idx >= states_.size() || rows == 0 || num_dets < 2 || cols_per_det == 0 || parent_det >= num_dets ||
      child_det >= num_dets || parent_det == child_det) {
    return;
  }
  BlockState& st = states_[block_idx];
  if (st.meta.kfac_type != ParamBlockType::Diagonal && st.meta.kfac_type != ParamBlockType::ScaleShiftDiagonal) {
    return;
  }
  const std::size_t stride = num_dets * cols_per_det;
  if (st.ema_diag.value.size() != rows * stride) {
    return;
  }
  double* d = st.ema_diag.value.data();
  for (std::size_t r = 0; r < rows; ++r) {
    double* row = d + r * stride;
    std::memcpy(row + child_det * cols_per_det, row + parent_det * cols_per_det, cols_per_det * sizeof(double));
  }
  inverses_ready_ = false;
}

void KfacCurvatureEstimator::clone_kron_g_det_cols(std::size_t block_idx,
                                                   std::size_t num_dets,
                                                   std::size_t cols_per_det,
                                                   std::size_t parent_det,
                                                   std::size_t child_det) {
  if (block_idx >= states_.size() || num_dets < 2 || cols_per_det == 0 || parent_det >= num_dets ||
      child_det >= num_dets || parent_det == child_det) {
    return;
  }
  BlockState& st = states_[block_idx];
  if (st.kron.empty()) {
    return;
  }
  const std::size_t group_stride = num_dets * cols_per_det;
  bool touched = false;
  for (auto& sk : st.kron) {
    if (sk.d_g == 0 || (sk.d_g % group_stride) != 0 || sk.ema_g.value.size() != sk.d_g * sk.d_g) {
      continue;
    }
    const std::size_t outer_groups = sk.d_g / group_stride;
    core::MatrixView<double> G = sk.ema_g.value.matrix_view();
    // Congruent PSD-preserving clone G' = T_{kp->kd} G T_{kp->kd}^T:
    // 1. Copy parent rows to child rows across all columns.
    for (std::size_t g = 0; g < outer_groups; ++g) {
      const std::size_t base_p = g * group_stride + parent_det * cols_per_det;
      const std::size_t base_d = g * group_stride + child_det * cols_per_det;
      for (std::size_t m = 0; m < cols_per_det; ++m) {
        std::memcpy(G.row_ptr(base_d + m), G.row_ptr(base_p + m), sk.d_g * sizeof(double));
      }
    }
    // 2. Copy parent cols to child cols across all rows (including updated child rows -> G'[kd,kd] = G[kp,kp]).
    for (std::size_t r = 0; r < sk.d_g; ++r) {
      double* row = G.row_ptr(r);
      for (std::size_t g = 0; g < outer_groups; ++g) {
        const std::size_t base_p = g * group_stride + parent_det * cols_per_det;
        const std::size_t base_d = g * group_stride + child_det * cols_per_det;
        std::memcpy(row + base_d, row + base_p, cols_per_det * sizeof(double));
      }
    }
    touched = true;
  }
  if (touched) {
    inverses_ready_ = false;
    eigenbases_ready_ = false;
    last_centered_ratios_.clear();
  }
}

void KfacCurvatureEstimator::copy_kron_block(std::size_t src_block_idx, std::size_t dst_block_idx) {
  if (src_block_idx >= states_.size() || dst_block_idx >= states_.size() || src_block_idx == dst_block_idx) {
    return;
  }
  const BlockState& src = states_[src_block_idx];
  BlockState& dst = states_[dst_block_idx];
  if (src.kron.empty() || src.kron.size() != dst.kron.size()) {
    return;
  }
  bool touched = false;
  for (std::size_t j = 0; j < src.kron.size(); ++j) {
    if (src.kron[j].d_a != dst.kron[j].d_a || src.kron[j].d_g != dst.kron[j].d_g) {
      continue;
    }
    dst.kron[j].ema_a = src.kron[j].ema_a;
    dst.kron[j].ema_g = src.kron[j].ema_g;
    touched = true;
  }
  if (touched) {
    inverses_ready_ = false;
    eigenbases_ready_ = false;
    last_centered_ratios_.clear();
  }
}

void KfacCurvatureEstimator::apply_det_mitosis(const DetCurvatureMitosisSpec& spec) {
  if (spec.num_dets < 2) {
    return;
  }
  const std::size_t n_pairs = std::min(spec.parents.size(), spec.children.size());
  for (std::size_t pi = 0; pi < n_pairs; ++pi) {
    const std::size_t kp = spec.parents[pi];
    const std::size_t kd = spec.children[pi];
    if (kp >= spec.num_dets || kd >= spec.num_dets || kp == kd) {
      continue;
    }
    for (const auto& db : spec.diag_blocks) {
      copy_diag_det_cols(db.block_idx, db.rows, spec.num_dets, db.cols_per_det, kp, kd);
    }
    for (const auto& jb : spec.joint_kron_blocks) {
      clone_kron_g_det_cols(jb.block_idx, spec.num_dets, jb.cols_per_det, kp, kd);
    }
    for (const auto& grp : spec.per_det_kron_groups) {
      if (grp.det_block_indices.size() == spec.num_dets) {
        copy_kron_block(grp.det_block_indices[kp], grp.det_block_indices[kd]);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// KfacOptimizer
// -----------------------------------------------------------------------------

KfacOptimizer::KfacOptimizer(KfacConfig cfg, const std::vector<ParamBlockMeta>& blocks, std::size_t num_params)
    : cfg_(cfg), estimator_(blocks, num_params, cfg.generic_diag_mode), velocities_(num_params, 0.0) {
  // Pre-warm NUMA-local thread arena pool & per-thread accumulators during optimizer construction
  // so `step 0` never pays one-time 448 MB page-fault initialization overhead!
  const int nthreads = core::max_threads();
  core::global_arena_pool().ensure_capacity(nthreads);
  const std::size_t nt = static_cast<std::size_t>(std::max(nthreads, 1));
  if (nt > 1 && num_params > 0) {
    thread_grads_.resize(nt);
    thread_accs_.resize(nt);
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
    {
      const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
      thread_grads_[tid].assign(num_params, 0.0);
      thread_accs_[tid].init(estimator_.blocks(), num_params, cfg_.generic_diag_mode);
    }
#else
    for (std::size_t t = 0; t < nt; ++t) {
      thread_grads_[t].assign(num_params, 0.0);
      thread_accs_[t].init(estimator_.blocks(), num_params, cfg_.generic_diag_mode);
    }
#endif
  }
}

OptimizerStepStats KfacOptimizer::step_from_grad(double* params_inout,
                                                 const double* grad,
                                                 std::size_t batch_walkers,
                                                 double loss_re,
                                                 double variance) {
  core::linalg::ScopedBlasSingleThread blas_guard;
  const std::size_t P = estimator_.num_params();
  const double lr_t = cfg_.lr.eval(step_);
  const double damp = cfg_.damping;
  const double id_weight = damp + cfg_.l2_reg;

  if (batch_walkers > 0 && (!estimator_.inverses_ready() || (step_ % std::max(cfg_.cov_update_every, 1) == 0))) {
    estimator_.finalize_batch_and_update_ema(batch_walkers, cfg_.cov_ema_decay, cfg_.center_diag);
  }
  if (!estimator_.inverses_ready() || step_ == 0 || (step_ % std::max(cfg_.invert_every, 1) == 0)) {
    estimator_.update_inverses(id_weight);
  }

  p_grad_buf_.assign(P, 0.0);
  estimator_.apply_inverse(grad, p_grad_buf_.data());

  // Exact `kfac_jax` `_maybe_apply_norm_constraint`:
  const double sq_norm_grads = std::max(core::linalg::dot(P, p_grad_buf_.data(), grad), 0.0);
  const double sq_norm_scaled = sq_norm_grads * lr_t * lr_t;
  double clip_coeff = 1.0;
  if (cfg_.norm_constraint > 0.0 && sq_norm_scaled > 0.0) {
    clip_coeff = std::min(1.0, std::sqrt(cfg_.norm_constraint / sq_norm_scaled));
  }
  if (clip_coeff < 1.0) {
    core::linalg::scal(P, clip_coeff, p_grad_buf_.data());
  }

  // `delta = -lr_t * precon_grad_clipped + momentum * velocities`
  double step_norm_sq = 0.0;
  for (std::size_t j = 0; j < P; ++j) {
    const double delta_j = -lr_t * p_grad_buf_[j] + cfg_.momentum * velocities_[j];
    params_inout[j] += delta_j;
    velocities_[j] = delta_j;
    step_norm_sq += delta_j * delta_j;
  }

  data_seen_ += batch_walkers;

  OptimizerStepStats stats;
  stats.step = step_;
  stats.loss_re = loss_re;
  stats.variance = variance;
  stats.learning_rate = lr_t;
  stats.damping = damp;
  stats.momentum = cfg_.momentum;
  stats.trust_scale = clip_coeff;
  stats.norm_constraint = cfg_.norm_constraint;
  stats.precond_norm_sq = sq_norm_grads;
  stats.step_norm = std::sqrt(step_norm_sq);

  ++step_;
  return stats;
}

OptimizerStepStats KfacOptimizer::step_wavefunction(Wavefunction& wf,
                                                    core::ConstMatrixView positions,
                                                    const double* local_energy_re,
                                                    const double* local_energy_im,
                                                    double clip_local_energy,
                                                    bool clip_from_median,
                                                    bool center_at_clipped_energy,
                                                    int num_threads,
                                                    const double* smc_weights) {
  const std::size_t B = positions.rows();
  const std::size_t P = wf.num_params();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(wf.system().ndim);
  const bool cmplx = wf.is_complex();

  // Clip local energies using exact `evaluate_loss` (`loss.py:125-141, 290-305`) convention:
  // Note: for complex wavefunctions with `clip_from_median == true`, `loss.py` sets `clip_center = median(Re(E_L)) +
  // 0j` and `evaluate_loss` multiplies complex gradients by `2 / B` with uncentered `Im(E_L_clip)`!
  LocalEnergyClipResult clip =
      clip_and_center_local_energies(local_energy_re, local_energy_im, B, cmplx, clip_local_energy, clip_from_median,
                                     center_at_clipped_energy, smc_weights);

  const bool update_cov = !estimator_.inverses_ready() || (step_ % std::max(cfg_.cov_update_every, 1) == 0);
  if (update_cov) {
    estimator_.begin_batch();
  }

  // Precompute scalar energy weights `w_re[w]` & `w_im[w]` (`O(B)`) so each walker's gradient
  // is accumulated directly in L2 cache without allocating a `[B, P]` (`258 MB`!) matrix!
  const double ref_re = center_at_clipped_energy ? clip.clipped_mean_re : clip.mean_re;
  std::vector<double> w_re(B, 0.0);
  for (std::size_t i = 0; i < B; ++i) {
    w_re[i] = (cmplx ? 2.0 : 1.0) * clip.weights[i] * (clip.clipped_re[i] - ref_re);
  }
  std::vector<double> w_im;
  if (cmplx) {
    w_im.resize(B, 0.0);
    for (std::size_t i = 0; i < B; ++i) {
      w_im[i] = 2.0 * clip.weights[i] * clip.clipped_im[i];
    }
  }

  const int nthreads = num_threads > 0 ? num_threads : core::max_threads();
  const std::size_t nt = static_cast<std::size_t>(std::max(nthreads, 1));
  const bool multi_thread = (nt > 1 && B > 1);

  if (multi_thread) {
    const bool grow_grads = (thread_grads_.size() < nt);
    const bool grow_accs = (update_cov && thread_accs_.size() < nt);
    if (grow_grads)
      thread_grads_.resize(nt);
    if (grow_accs)
      thread_accs_.resize(nt);
#ifdef FERMINET_HAS_OPENMP
#pragma omp parallel num_threads(nthreads)
    {
      const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
      thread_grads_[tid].assign(P, 0.0);
      if (update_cov) {
        if (thread_accs_[tid].num_blocks() != estimator_.num_blocks() || thread_accs_[tid].num_params() != P) {
          thread_accs_[tid].init(estimator_.blocks(), P, cfg_.generic_diag_mode);
        } else {
          thread_accs_[tid].begin_batch();
        }
      }
    }
#else
    for (std::size_t t = 0; t < nt; ++t) {
      thread_grads_[t].assign(P, 0.0);
      if (update_cov) {
        if (thread_accs_[t].num_blocks() != estimator_.num_blocks() || thread_accs_[t].num_params() != P) {
          thread_accs_[t].init(estimator_.blocks(), P, cfg_.generic_diag_mode);
        } else {
          thread_accs_[t].begin_batch();
        }
      }
    }
#endif
  }

  grad_buf_.resize(P);
  if (!multi_thread) {
    std::memset(grad_buf_.data(), 0, P * sizeof(double));
  }

  core::parallel_for_walkers(
      B, 0, static_cast<std::uint64_t>(step_),
      [&](std::size_t w, core::Arena& arena, core::PCG64& /*rng*/) {
        core::ConstMatrixView R_w(positions.row_ptr(w), ne, nd);
        const std::size_t tid = multi_thread ? static_cast<std::size_t>(core::thread_id()) : 0;
        KfacBlockAccumulator* sink = nullptr;
        if (update_cov) {
          sink = multi_thread ? static_cast<KfacBlockAccumulator*>(&thread_accs_[tid])
                              : static_cast<KfacBlockAccumulator*>(&estimator_);
        }
        double* g_re = arena.alloc<double>(P);
        double* g_im = cmplx ? arena.alloc<double>(P) : nullptr;
        wf.eval_param_grad(R_w, g_re, g_im, arena, sink);

        double* g_dst = multi_thread ? thread_grads_[tid].data() : grad_buf_.data();
        core::linalg::axpy(P, w_re[w], g_re, g_dst);
        if (cmplx) {
          core::linalg::axpy(P, w_im[w], g_im, g_dst);
        }
      },
      core::global_arena_pool(), nthreads, core::WalkerSchedule::kStatic);

  if (multi_thread) {
#ifdef FERMINET_HAS_OPENMP
    const std::size_t nblocks = estimator_.num_blocks();
#pragma omp parallel num_threads(nthreads)
    {
      core::linalg::ScopedBlasSingleThread blas_guard;
      // Parallel slice reduction of `thread_grads_[0..nt-1]` -> `grad_buf_` (bit-deterministic!):
      constexpr std::size_t kSlice = 512;
      const std::size_t n_slices = (P + kSlice - 1) / kSlice;
#pragma omp for schedule(static)
      for (std::size_t s = 0; s < n_slices; ++s) {
        const std::size_t j0 = s * kSlice;
        const std::size_t nj = std::min(kSlice, P - j0);
        double* dst = grad_buf_.data() + j0;
        std::memcpy(dst, thread_grads_[0].data() + j0, nj * sizeof(double));
        for (std::size_t t = 1; t < nt; ++t) {
          const double* src = thread_grads_[t].data() + j0;
#pragma omp simd
          for (std::size_t j = 0; j < nj; ++j) {
            dst[j] += src[j];
          }
        }
      }

      if (update_cov) {
#pragma omp for schedule(dynamic, 1)
        for (std::size_t bi = 0; bi < nblocks; ++bi) {
          for (std::size_t t = 0; t < nt; ++t) {
            estimator_.merge_block_from(bi, thread_accs_[t]);
          }
        }
      }
    }
#else
    std::memset(grad_buf_.data(), 0, P * sizeof(double));
    core::linalg::ScopedBlasSingleThread blas_guard;
    for (std::size_t t = 0; t < nt; ++t) {
      core::linalg::axpy(P, 1.0, thread_grads_[t].data(), grad_buf_.data());
      if (update_cov) {
        estimator_.merge_batch_from(thread_accs_[t]);
      }
    }
#endif
  }

  theta_buf_.resize(P);
  wf.get_params(theta_buf_.data());
  OptimizerStepStats st =
      step_from_grad(theta_buf_.data(), grad_buf_.data(), update_cov ? B : 0, clip.mean_re, clip.variance);
  st.loss_im = clip.mean_im;
  wf.set_params(theta_buf_.data());
  return st;
}

void KfacOptimizer::sync_after_det_mitosis(const DetCurvatureMitosisSpec& spec) {
  const bool was_inv_ready = estimator_.inverses_ready();
  const bool was_eig_ready = estimator_.eigenbases_ready();
  const bool has_stats = was_inv_ready || was_eig_ready || estimator_.has_curvature_stats();
  estimator_.apply_det_mitosis(spec);
  if (has_stats) {
    const double id_weight = std::max(cfg_.damping + cfg_.l2_reg, 1.0e-30);
    estimator_.update_inverses(id_weight);
    if (was_eig_ready) {
      estimator_.update_eigenbases();
    }
  }
}

}  // namespace ferminet::opt
