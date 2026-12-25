#include "ferminet/vmc/anchors.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/vmc/samplers.hpp"

namespace ferminet::vmc {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kPosInf = std::numeric_limits<double>::infinity();

bool matrix_all_finite(core::ConstMatrixView M) noexcept {
  for (std::size_t i = 0; i < M.rows(); ++i) {
    const double* row = M.row_ptr(i);
    for (std::size_t j = 0; j < M.cols(); ++j) {
      if (!std::isfinite(row[j]))
        return false;
    }
  }
  return true;
}

bool vec_all_finite(const std::vector<double>& v) noexcept {
  for (double x : v) {
    if (!std::isfinite(x))
      return false;
  }
  return true;
}

double logaddexp2(double a, double b) noexcept {
  if (a == kNegInf)
    return b;
  if (b == kNegInf)
    return a;
  if (a < b)
    std::swap(a, b);
  return a + std::log1p(std::exp(b - a));
}

double logsumexp3(double a, double b, double c) noexcept {
  const double m = std::max({a, b, c});
  if (!std::isfinite(m))
    return m;
  return m + std::log(std::exp(a - m) + std::exp(b - m) + std::exp(c - m));
}

/// Solve `A * X = B` (`A` is `N x N`, `B` and `X` are `N x K` row-major) via partial-pivoting LU.
bool solve_linear_system_lu(core::ConstMatrixView A, core::ConstMatrixView B, core::MatrixView<double> X) {
  const std::size_t N = A.rows();
  const std::size_t K = B.cols();
  assert(A.cols() == N && B.rows() == N && X.rows() == N && X.cols() == K);
  core::Tensor<double> lu({N, N}, false);
  core::Tensor<double> rhs({N, K}, false);
  for (std::size_t i = 0; i < N; ++i) {
    std::memcpy(lu.matrix_view().row_ptr(i), A.row_ptr(i), N * sizeof(double));
    std::memcpy(rhs.matrix_view().row_ptr(i), B.row_ptr(i), K * sizeof(double));
  }

  for (std::size_t k = 0; k < N; ++k) {
    std::size_t piv = k;
    double max_abs = std::abs(lu(k, k));
    for (std::size_t i = k + 1; i < N; ++i) {
      const double v = std::abs(lu(i, k));
      if (v > max_abs) {
        max_abs = v;
        piv = i;
      }
    }
    if (max_abs < 1.0e-15)
      return false;
    if (piv != k) {
      for (std::size_t j = k; j < N; ++j)
        std::swap(lu(k, j), lu(piv, j));
      for (std::size_t j = 0; j < K; ++j)
        std::swap(rhs(k, j), rhs(piv, j));
    }
    const double inv_diag = 1.0 / lu(k, k);
    for (std::size_t i = k + 1; i < N; ++i) {
      const double factor = lu(i, k) * inv_diag;
      lu(i, k) = factor;
      for (std::size_t j = k + 1; j < N; ++j) {
        lu(i, j) -= factor * lu(k, j);
      }
      for (std::size_t j = 0; j < K; ++j) {
        rhs(i, j) -= factor * rhs(k, j);
      }
    }
  }

  for (std::size_t ii = N; ii > 0; --ii) {
    const std::size_t i = ii - 1;
    const double inv_diag = 1.0 / lu(i, i);
    for (std::size_t j = 0; j < K; ++j) {
      double s = rhs(i, j);
      for (std::size_t m = i + 1; m < N; ++m) {
        s -= lu(i, m) * X(m, j);
      }
      X(i, j) = s * inv_diag;
    }
  }
  return true;
}

/// Spectral 2-norm `sigma_max(M)` via `core::linalg::svd_thin`.
double matrix_spectral_norm(core::ConstMatrixView M) {
  if (M.empty())
    return 0.0;
  const std::size_t r = M.rows();
  const std::size_t c = M.cols();
  const std::size_t k = std::min(r, c);
  core::Tensor<double> U({r, k}, false);
  core::Tensor<double> Vt({k, c}, false);
  std::vector<double> S(k, 0.0);
  if (!matrix_all_finite(M) || core::linalg::svd_thin(M, U.matrix_view(), S.data(), Vt.matrix_view()) != 0 ||
      !vec_all_finite(S)) {
    throw std::runtime_error("matrix_spectral_norm: svd_thin failed");
  }
  return S[0];
}

double matrix_fro_norm(core::ConstMatrixView M) noexcept {
  double sq = 0.0;
  for (std::size_t i = 0; i < M.rows(); ++i) {
    const double* row = M.row_ptr(i);
    for (std::size_t j = 0; j < M.cols(); ++j) {
      sq += row[j] * row[j];
    }
  }
  return std::sqrt(sq);
}

/// Orthonormal basis `B_perp` (`[N, N - r]`) for the orthogonal complement of `cols_n_x_r`
/// (`[N, r]` with orthonormal columns, `r < N`) via symmetric projector `P = C * C^T`.
core::Tensor<double> orthonormal_complement_basis(core::ConstMatrixView cols_n_x_r) {
  const std::size_t N = cols_n_x_r.rows();
  const std::size_t r = cols_n_x_r.cols();
  assert(r < N);
  core::Tensor<double> P({N, N}, true);
  if (r > 0) {
    core::linalg::gemm(cols_n_x_r, cols_n_x_r, P.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kNoTrans,
                       core::linalg::Transpose::kTrans);
  }
  std::vector<double> evals(N, 0.0);
  core::Tensor<double> evecs({N, N}, false);
  if (!matrix_all_finite(P.matrix_view()) ||
      core::linalg::eigh_symmetric(P.matrix_view(), evals.data(), evecs.matrix_view()) != 0 || !vec_all_finite(evals)) {
    throw std::runtime_error("orthonormal_complement_basis: eigh_symmetric failed");
  }
  const std::size_t null_dim = N - r;
  core::Tensor<double> out({N, null_dim}, false);
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < null_dim; ++j) {
      out(i, j) = evecs(i, j);
    }
  }
  return out;
}

/// Exact i.i.d. Hough-Krishnapur-Peres-Virag (HKPV) Projection DPP sampler for one spin sector
/// (`_sample_dpp_spin_sector` in `overlap_estimators.py`).
core::Tensor<double> sample_dpp_spin_sector(const AOBasisParams& ao_params,
                                            core::ConstMatrixView cart_to_mo_spin,
                                            int n_occ,
                                            std::size_t n_samples,
                                            std::uint64_t seed,
                                            core::ThreadArenaPool& pool) {
  core::Tensor<double> out({n_samples, static_cast<std::size_t>(n_occ), 3}, true);
  if (n_occ <= 0 || n_samples == 0)
    return out;

  const std::size_t n_atoms = ao_params.atom_coords.dim(0);
  const std::size_t n_cart = ao_params.n_ao_cart;
  const std::size_t n_occ_sz = static_cast<std::size_t>(n_occ);

  double alpha_min = ao_params.uprim_exp.empty() ? 0.1 : ao_params.uprim_exp[0];
  double alpha_max = ao_params.uprim_exp.empty() ? 10.0 : ao_params.uprim_exp[0];
  for (double a : ao_params.uprim_exp) {
    alpha_min = std::min(alpha_min, a);
    alpha_max = std::max(alpha_max, a);
  }
  const double sig_min = std::min(0.12, 1.0 / std::sqrt(4.0 * alpha_max));
  const double sig_max = std::max(2.2, 1.15 / std::sqrt(2.0 * alpha_min));
  constexpr std::size_t kNSig = 6;
  std::array<double, kNSig> sigmas{};
  std::array<double, kNSig> norm_consts{};
  for (std::size_t m = 0; m < kNSig; ++m) {
    const double frac = static_cast<double>(m) / static_cast<double>(kNSig - 1);
    sigmas[m] = sig_min * std::pow(sig_max / sig_min, frac);
    norm_consts[m] = std::pow(2.0 * kPi * sigmas[m] * sigmas[m], -1.5);
  }
  const std::size_t n_comp = n_atoms * kNSig;
  const double inv_n_comp = 1.0 / static_cast<double>(n_comp);

  const auto proposal_pdf = [&](const double r[3]) noexcept -> double {
    double q = 0.0;
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double dx = r[0] - ao_params.atom_coords(a, 0);
      const double dy = r[1] - ao_params.atom_coords(a, 1);
      const double dz = r[2] - ao_params.atom_coords(a, 2);
      const double r2 = dx * dx + dy * dy + dz * dz;
      for (std::size_t m = 0; m < kNSig; ++m) {
        const double inv_2s2 = 0.5 / (sigmas[m] * sigmas[m]);
        q += norm_consts[m] * std::exp(-r2 * inv_2s2);
      }
    }
    return std::max(q * inv_n_comp, 1.0e-300);
  };

  const auto eval_mo_1pt = [&](const double r[3], double* phi_out, double* cart_scratch) {
    core::ConstMatrixView r_mat(r, 1, 3);
    core::MatrixView<double> cart_mat(cart_scratch, 1, n_cart);
    eval_ao_raw_cart(ao_params, r_mat, cart_mat);
    core::linalg::gemv(core::linalg::Transpose::kTrans, n_cart, n_occ_sz, 1.0, cart_to_mo_spin.data(),
                       cart_to_mo_spin.ld(), cart_scratch, 0.0, phi_out);
  };

  // Pilot calibration of global rejection envelope `M_env`
  double max_ratio = 0.0;
  {
    core::PCG64 pilot_rng(seed, 0x517CC1B727220A95ULL);
    std::vector<double> cart_buf(n_cart, 0.0);
    std::vector<double> phi_buf(n_occ_sz, 0.0);
    constexpr std::size_t kNPilot = 8192;
    for (std::size_t p = 0; p < kNPilot; ++p) {
      const std::size_t comp = static_cast<std::size_t>(pilot_rng.bounded_u64(n_comp));
      const std::size_t ia = comp / kNSig;
      const double sig = sigmas[comp % kNSig];
      const double r[3] = {
          ao_params.atom_coords(ia, 0) + sig * pilot_rng.normal(),
          ao_params.atom_coords(ia, 1) + sig * pilot_rng.normal(),
          ao_params.atom_coords(ia, 2) + sig * pilot_rng.normal(),
      };
      eval_mo_1pt(r, phi_buf.data(), cart_buf.data());
      const double norm2 = core::linalg::dot(n_occ_sz, phi_buf.data(), phi_buf.data());
      max_ratio = std::max(max_ratio, norm2 / proposal_pdf(r));
    }
    for (std::size_t ia = 0; ia < n_atoms; ++ia) {
      for (int c = 0; c < 64; ++c) {
        const double eps = (c == 0) ? 0.0 : 1.0e-3 * sig_min;
        const double r[3] = {
            ao_params.atom_coords(ia, 0) + eps * pilot_rng.normal(),
            ao_params.atom_coords(ia, 1) + eps * pilot_rng.normal(),
            ao_params.atom_coords(ia, 2) + eps * pilot_rng.normal(),
        };
        eval_mo_1pt(r, phi_buf.data(), cart_buf.data());
        const double norm2 = core::linalg::dot(n_occ_sz, phi_buf.data(), phi_buf.data());
        max_ratio = std::max(max_ratio, norm2 / proposal_pdf(r));
      }
    }
  }
  const double base_m_env = std::max(1.35 * max_ratio, 1.0e-12);

  core::parallel_for_walkers(
      n_samples, seed, 0xD99ULL,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        double* cart_buf = arena.alloc<double>(n_cart);
        double* phi_buf = arena.alloc<double>(n_occ_sz);
        core::MatrixView<double> Q = core::make_arena_matrix<double>(arena, n_occ_sz, n_occ_sz, true);
        core::MatrixView<double> Q_next = core::make_arena_matrix<double>(arena, n_occ_sz, n_occ_sz, false);
        double* v = arena.alloc<double>(n_occ_sz);
        double* u = arena.alloc<double>(n_occ_sz);

        for (std::size_t i = 0; i < n_occ_sz; ++i)
          Q(i, i) = 1.0;
        double local_m = base_m_env;

        for (std::size_t k_rem = n_occ_sz; k_rem >= 1; --k_rem) {
          double r_acc[3] = {0.0, 0.0, 0.0};
          constexpr std::size_t kMaxDppIters = 1000000;
          bool accepted = false;
          for (std::size_t iter = 0; iter < kMaxDppIters; ++iter) {
            const std::size_t comp = static_cast<std::size_t>(rng.bounded_u64(n_comp));
            const std::size_t ia = comp / kNSig;
            const double sig = sigmas[comp % kNSig];
            const double r_prop[3] = {
                ao_params.atom_coords(ia, 0) + sig * rng.normal(),
                ao_params.atom_coords(ia, 1) + sig * rng.normal(),
                ao_params.atom_coords(ia, 2) + sig * rng.normal(),
            };
            eval_mo_1pt(r_prop, phi_buf, cart_buf);

            // v[j] = sum_i Q(i, j) * phi_buf[i] for j = 0 .. k_rem - 1
            double v_norm2 = 0.0;
            for (std::size_t j = 0; j < k_rem; ++j) {
              double s = 0.0;
              for (std::size_t i = 0; i < n_occ_sz; ++i) {
                s += Q(i, j) * phi_buf[i];
              }
              v[j] = s;
              v_norm2 += s * s;
            }

            const double q_val = proposal_pdf(r_prop);
            const double raw_ratio = v_norm2 / q_val;
            if (raw_ratio > local_m) {
              local_m = 1.2 * raw_ratio;
            }
            const double p_acc = raw_ratio / local_m;
            if (rng.uniform_01() < p_acc && v_norm2 > 1.0e-300) {
              r_acc[0] = r_prop[0];
              r_acc[1] = r_prop[1];
              r_acc[2] = r_prop[2];

              if (k_rem > 1) {
                // Exact Householder reflector mapping v_hat -> sigma * e_0:
                // columns 1 .. k_rem - 1 form an orthonormal basis V_perp of v^perp!
                const double inv_v = 1.0 / std::sqrt(v_norm2);
                for (std::size_t j = 0; j < k_rem; ++j)
                  v[j] *= inv_v;
                const double sigma = (v[0] >= 0.0) ? -1.0 : 1.0;
                u[0] = v[0] - sigma;
                for (std::size_t j = 1; j < k_rem; ++j)
                  u[j] = v[j];
                const double beta = 1.0 / (-sigma * u[0]);  // 2 / ||u||^2

                for (std::size_t i = 0; i < n_occ_sz; ++i) {
                  double q_dot_u = 0.0;
                  for (std::size_t m = 0; m < k_rem; ++m) {
                    q_dot_u += Q(i, m) * u[m];
                  }
                  for (std::size_t j = 1; j < k_rem; ++j) {
                    Q_next(i, j - 1) = Q(i, j) - beta * q_dot_u * u[j];
                  }
                }
                for (std::size_t i = 0; i < n_occ_sz; ++i) {
                  for (std::size_t j = 0; j < k_rem - 1; ++j) {
                    Q(i, j) = Q_next(i, j);
                  }
                }
              }
              accepted = true;
              break;
            }
          }
          if (!accepted) {
            throw std::runtime_error("sample_dpp_spin_sector: rejection sampler exceeded kMaxDppIters");
          }

          const std::size_t slot = n_occ_sz - k_rem;
          out(w, slot, 0) = r_acc[0];
          out(w, slot, 1) = r_acc[1];
          out(w, slot, 2) = r_acc[2];
        }

        // Uniform random permutation across the `n_occ` sampled electron slots
        for (std::size_t i = n_occ_sz - 1; i > 0; --i) {
          const std::size_t j = static_cast<std::size_t>(rng.bounded_u64(i + 1));
          if (i != j) {
            for (std::size_t d = 0; d < 3; ++d) {
              std::swap(out(w, i, d), out(w, j, d));
            }
          }
        }
      },
      pool, 0, core::WalkerSchedule::kGuided);

  return out;
}

}  // namespace

// =============================================================================
// 2. Log-Domain Overlap, Multiplier, DPP & Guiding Estimators (`overlap_estimators.py`)
// =============================================================================

EstimateWithError EstimateWithError::from_log_stats(double s, double la, double lse, int n_blk, int blk_sz) noexcept {
  EstimateWithError e;
  e.sign = s;
  e.log_abs = la;
  e.log_std_err = lse;
  e.n_blocks = n_blk;
  e.block_size = blk_sz;
  e.value = (s != 0.0 && std::isfinite(la) && la < 700.0) ? (s * std::exp(la)) : 0.0;
  e.std_err = (std::isfinite(lse) && lse < 700.0) ? std::exp(lse) : (lse == kNegInf ? 0.0 : kPosInf);
  return e;
}

std::pair<double, double> signed_logmeanexp(const double* signs, const double* log_abs, std::size_t n) noexcept {
  if (n == 0)
    return {0.0, kNegInf};
  double max_la = kNegInf;
  for (std::size_t i = 0; i < n; ++i) {
    if (signs[i] != 0.0 && std::isfinite(log_abs[i]) && log_abs[i] > max_la) {
      max_la = log_abs[i];
    }
  }
  if (!std::isfinite(max_la))
    return {0.0, kNegInf};

  double sum_u = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (signs[i] != 0.0 && std::isfinite(log_abs[i])) {
      sum_u += signs[i] * std::exp(log_abs[i] - max_la);
    }
  }
  const double mean_u = sum_u / static_cast<double>(n);
  if (mean_u == 0.0 || !std::isfinite(mean_u))
    return {0.0, kNegInf};
  return {mean_u > 0.0 ? 1.0 : -1.0, max_la + std::log(std::abs(mean_u))};
}

EstimateWithError blocking_estimate_log_domain(const double* signs,
                                               const double* log_abs,
                                               std::size_t n,
                                               int fixed_block_size,
                                               int min_blocks) {
  if (n < 2) {
    throw std::invalid_argument("blocking_estimate_log_domain requires at least 2 samples");
  }
  const auto [full_s, full_la] = signed_logmeanexp(signs, log_abs, n);

  const auto eval_for_bs = [&](int bs) -> std::tuple<double, int, int> {
    const int n_blk = static_cast<int>(n) / bs;
    std::vector<double> bs_s(static_cast<std::size_t>(n_blk));
    std::vector<double> bs_la(static_cast<std::size_t>(n_blk));
    double max_b = kNegInf;
    for (int k = 0; k < n_blk; ++k) {
      const auto [sk, lak] =
          signed_logmeanexp(signs + static_cast<std::size_t>(k * bs), log_abs + static_cast<std::size_t>(k * bs),
                            static_cast<std::size_t>(bs));
      bs_s[static_cast<std::size_t>(k)] = sk;
      bs_la[static_cast<std::size_t>(k)] = lak;
      if (sk != 0.0 && std::isfinite(lak) && lak > max_b)
        max_b = lak;
    }
    if (!std::isfinite(max_b))
      return {kNegInf, n_blk, bs};

    std::vector<double> u(static_cast<std::size_t>(n_blk), 0.0);
    double u_mean = 0.0;
    for (int k = 0; k < n_blk; ++k) {
      const std::size_t idx = static_cast<std::size_t>(k);
      if (bs_s[idx] != 0.0 && std::isfinite(bs_la[idx])) {
        u[idx] = bs_s[idx] * std::exp(bs_la[idx] - max_b);
        u_mean += u[idx];
      }
    }
    u_mean /= static_cast<double>(n_blk);
    double sum_sq = 0.0;
    for (double uk : u) {
      const double d = uk - u_mean;
      sum_sq += d * d;
    }
    const double u_var_mean = sum_sq / (static_cast<double>(n_blk) * static_cast<double>(n_blk - 1));
    if (u_var_mean <= 0.0)
      return {kNegInf, n_blk, bs};
    return {max_b + 0.5 * std::log(u_var_mean), n_blk, bs};
  };

  if (fixed_block_size > 0) {
    const int bs = std::min(fixed_block_size, static_cast<int>(n / 2));
    const auto [lse, n_blk, eff_bs] = eval_for_bs(std::max(bs, 1));
    return EstimateWithError::from_log_stats(full_s, full_la, lse, n_blk, eff_bs);
  }

  double best_lse = kNegInf;
  int best_nblk = static_cast<int>(n);
  int best_bs = 1;
  bool any = false;
  int bs = 1;
  const int eff_min_blk = std::max(2, min_blocks);
  while (static_cast<int>(n) / bs >= eff_min_blk) {
    const auto [lse, n_blk, eff_bs] = eval_for_bs(bs);
    if (!any || lse > best_lse) {
      best_lse = lse;
      best_nblk = n_blk;
      best_bs = eff_bs;
      any = true;
    }
    bs *= 2;
  }
  if (!any) {
    const auto [lse, n_blk, eff_bs] = eval_for_bs(1);
    best_lse = lse;
    best_nblk = n_blk;
    best_bs = eff_bs;
  }
  return EstimateWithError::from_log_stats(full_s, full_la, best_lse, best_nblk, best_bs);
}

EstimateWithError product_of_independent_estimates(const EstimateWithError& est_a,
                                                   const EstimateWithError& est_b) noexcept {
  const double s_ab = est_a.sign * est_b.sign;
  const double la_ab = (s_ab == 0.0) ? kNegInf : (est_a.log_abs + est_b.log_abs);

  const double t1 = 2.0 * est_a.log_abs + 2.0 * est_b.log_std_err;
  const double t2 = 2.0 * est_b.log_abs + 2.0 * est_a.log_std_err;
  const double t3 = 2.0 * est_a.log_std_err + 2.0 * est_b.log_std_err;
  const double lse_ab = 0.5 * logsumexp3(t1, t2, t3);

  return EstimateWithError::from_log_stats(s_ab, la_ab, lse_ab, std::min(est_a.n_blocks, est_b.n_blocks),
                                           std::max(est_a.block_size, est_b.block_size));
}

EstimateWithError blocking_ratio_log_domain(const double* num_signs,
                                            const double* num_log_abs,
                                            const double* den_log_abs,
                                            std::size_t n,
                                            int n_blocks) {
  const int eff_blocks = std::min(std::max(n_blocks, 2), static_cast<int>(n / 2));
  if (eff_blocks < 2) {
    throw std::invalid_argument("blocking_ratio_log_domain requires at least 4 samples");
  }
  const int bs = static_cast<int>(n) / eff_blocks;
  const std::size_t n_use = static_cast<std::size_t>(eff_blocks * bs);

  std::vector<double> ones(n_use, 1.0);
  const auto [s_num, la_num] = signed_logmeanexp(num_signs, num_log_abs, n_use);
  const auto [s_den, la_den] = signed_logmeanexp(ones.data(), den_log_abs, n_use);
  if (s_den <= 0.0 || !std::isfinite(la_den)) {
    return EstimateWithError::from_log_stats(0.0, kNegInf, kPosInf, eff_blocks, bs);
  }
  const double s_rat = s_num;
  const double la_rat = (s_num == 0.0) ? kNegInf : (la_num - la_den);

  std::vector<double> blk_ns(static_cast<std::size_t>(eff_blocks));
  std::vector<double> blk_nla(static_cast<std::size_t>(eff_blocks));
  std::vector<double> blk_dla(static_cast<std::size_t>(eff_blocks));
  double shift_num = kNegInf;
  double shift_den = kNegInf;

  for (int b = 0; b < eff_blocks; ++b) {
    const std::size_t idx = static_cast<std::size_t>(b);
    const std::size_t off = static_cast<std::size_t>(b * bs);
    const auto [ns, nla] = signed_logmeanexp(num_signs + off, num_log_abs + off, static_cast<std::size_t>(bs));
    const auto [ds, dla] = signed_logmeanexp(ones.data() + off, den_log_abs + off, static_cast<std::size_t>(bs));
    (void)ds;
    blk_ns[idx] = ns;
    blk_nla[idx] = nla;
    blk_dla[idx] = dla;
    if (ns != 0.0 && std::isfinite(nla) && nla > shift_num)
      shift_num = nla;
    if (std::isfinite(dla) && dla > shift_den)
      shift_den = dla;
  }
  if (!std::isfinite(shift_num))
    shift_num = 0.0;

  std::vector<double> y(static_cast<std::size_t>(eff_blocks), 0.0);
  std::vector<double> x(static_cast<std::size_t>(eff_blocks), 0.0);
  double y_bar = 0.0;
  double x_bar = 0.0;
  for (int b = 0; b < eff_blocks; ++b) {
    const std::size_t idx = static_cast<std::size_t>(b);
    if (blk_ns[idx] != 0.0 && std::isfinite(blk_nla[idx])) {
      y[idx] = blk_ns[idx] * std::exp(blk_nla[idx] - shift_num);
      y_bar += y[idx];
    }
    if (std::isfinite(blk_dla[idx])) {
      x[idx] = std::exp(blk_dla[idx] - shift_den);
      x_bar += x[idx];
    }
  }
  y_bar /= static_cast<double>(eff_blocks);
  x_bar /= static_cast<double>(eff_blocks);
  const double r_tilde = y_bar / x_bar;

  double sum_res2 = 0.0;
  for (int b = 0; b < eff_blocks; ++b) {
    const std::size_t idx = static_cast<std::size_t>(b);
    const double res = (y[idx] - r_tilde * x[idx]) / x_bar;
    sum_res2 += res * res;
  }
  const double var_r = sum_res2 / (static_cast<double>(eff_blocks) * static_cast<double>(eff_blocks - 1));
  const double lse = (var_r > 0.0) ? ((shift_num - shift_den) + 0.5 * std::log(var_r)) : kNegInf;
  return EstimateWithError::from_log_stats(s_rat, la_rat, lse, eff_blocks, bs);
}

std::pair<core::Tensor<double>, double> sample_wavefunction_chain(const Wavefunction& wf,
                                                                  std::size_t n_samples,
                                                                  core::ConstMatrixView init_walkers_w_x_d,
                                                                  std::uint64_t seed,
                                                                  int burn_in_steps,
                                                                  int thin_steps,
                                                                  double step_size,
                                                                  core::ThreadArenaPool& pool) {
  const std::size_t n_w = init_walkers_w_x_d.rows();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(wf.system().ndim);
  const std::size_t D = ne * ndim;
  if (n_w == 0 || init_walkers_w_x_d.cols() != D) {
    throw std::invalid_argument("sample_wavefunction_chain: invalid init_walkers shape");
  }

  core::Tensor<double> walkers({n_w, D}, false);
  for (std::size_t w = 0; w < n_w; ++w) {
    std::memcpy(walkers.matrix_view().row_ptr(w), init_walkers_w_x_d.row_ptr(w), D * sizeof(double));
  }

  std::uint64_t step_counter = 0;
  if (burn_in_steps > 0) {
    LegacyMcmcConfig bcfg;
    bcfg.steps = burn_in_steps;
    bcfg.blocks = 1;
    legacy_mcmc_step(wf, walkers.matrix_view(), step_size, bcfg, seed, step_counter++, pool);
  }

  const std::size_t n_batches = (n_samples + n_w - 1) / n_w;
  core::Tensor<double> collected({n_samples, ne, ndim}, false);
  LegacyMcmcConfig tcfg;
  tcfg.steps = std::max(thin_steps, 1);
  tcfg.blocks = 1;

  double acc_sum = 0.0;
  std::size_t cursor = 0;
  for (std::size_t b = 0; b < n_batches; ++b) {
    acc_sum += legacy_mcmc_step(wf, walkers.matrix_view(), step_size, tcfg, seed, step_counter++, pool);
    const std::size_t take = std::min(n_w, n_samples - cursor);
    for (std::size_t w = 0; w < take; ++w) {
      std::memcpy(collected.data() + (cursor + w) * D, walkers.matrix_view().row_ptr(w), D * sizeof(double));
    }
    cursor += take;
  }

  return {std::move(collected), n_batches > 0 ? (acc_sum / static_cast<double>(n_batches)) : 1.0};
}

AnchorCache sample_wavefunction_anchor_cache(const Wavefunction& wf,
                                             std::size_t n_cache,
                                             std::uint64_t seed,
                                             std::size_t n_walkers,
                                             int burn_in_steps,
                                             int thin_steps,
                                             double step_size,
                                             const std::string& method_label,
                                             core::ThreadArenaPool& pool) {
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(sys.ndim);
  const std::size_t D = ne * ndim;
  const std::size_t nw = std::min(std::max<std::size_t>(n_walkers, 1), std::max<std::size_t>(n_cache, 1));

  core::Tensor<double> init_pos({nw, D}, false);
  core::PCG64 init_rng(seed, 0xA11C0ULL);
  for (std::size_t w = 0; w < nw; ++w) {
    for (std::size_t i = 0; i < ne; ++i) {
      const std::size_t ia = sys.num_atoms() > 0 ? static_cast<std::size_t>(init_rng.bounded_u64(sys.num_atoms())) : 0;
      for (std::size_t d = 0; d < ndim; ++d) {
        const double c = (sys.num_atoms() > 0 && d < 3) ? sys.atoms[ia].coords[d] : 0.0;
        init_pos(w, i * ndim + d) = c + 0.5 * init_rng.normal();
      }
    }
  }

  auto [pos_3d, acc] = sample_wavefunction_chain(wf, n_cache, init_pos.matrix_view(), seed ^ 0x9E3779B9ULL,
                                                 burn_in_steps, thin_steps, step_size, pool);

  AnchorCache cache;
  cache.positions = std::move(pos_3d);
  cache.signs.resize(n_cache, 0.0);
  cache.log_abs_phi.resize(n_cache, kNegInf);
  cache.acceptance_rate = acc;
  cache.method = method_label;

  core::parallel_for_walkers(
      n_cache, seed, 0xCACULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView rm(cache.positions.data() + m * D, ne, ndim);
        const PsiVal pv = wf.eval_log_psi(rm, arena);
        cache.signs[m] = pv.sign_or_phase;
        cache.log_abs_phi[m] = pv.log_abs;
      },
      pool);

  if (n_cache >= 4) {
    core::ConstMatrixView s_view(cache.log_abs_phi.data(), n_cache, 1);
    cache.cached_tau_int = integrated_autocorrelation_time(s_view);
    cache.raw_tau_int = cache.cached_tau_int * std::max(1, thin_steps);
  }
  return cache;
}

AnchorCache sample_anchor_cache(const SystemSpec& sys,
                                const RefWavefunctionParams& ref_params,
                                std::size_t n_cache,
                                std::uint64_t seed,
                                const std::string& method,
                                std::size_t n_walkers,
                                int burn_in_steps,
                                int thin_steps,
                                double step_size,
                                core::ThreadArenaPool& pool) {
  std::string eff_method = method;
  if (eff_method == "auto") {
    eff_method = (ref_params.n_det == 1) ? "dpp" : "mcmc";
  }

  BasisAnchorWavefunction ref_wf(sys, ref_params);
  if (eff_method == "mcmc") {
    return sample_wavefunction_anchor_cache(ref_wf, n_cache, seed, n_walkers, burn_in_steps, thin_steps, step_size,
                                            "mcmc", pool);
  }
  if (eff_method != "dpp") {
    throw std::invalid_argument("sample_anchor_cache: method must be 'auto', 'dpp', or 'mcmc'");
  }
  if (ref_params.n_det != 1) {
    throw std::invalid_argument("sample_anchor_cache: exact 'dpp' requires single determinant (n_det == 1)");
  }

  const std::size_t na = static_cast<std::size_t>(ref_params.n_alpha);
  const std::size_t nb = static_cast<std::size_t>(ref_params.n_beta);
  const std::size_t ne = na + nb;

  const core::Tensor<double> pos_a =
      sample_dpp_spin_sector(ref_params.ao_params, ref_params.cart_to_mo_alpha.matrix_view(), ref_params.n_alpha,
                             n_cache, seed ^ 0xA1FAULL, pool);
  const core::Tensor<double> pos_b =
      sample_dpp_spin_sector(ref_params.ao_params, ref_params.cart_to_mo_beta.matrix_view(), ref_params.n_beta, n_cache,
                             seed ^ 0xBE7AULL, pool);

  AnchorCache cache;
  cache.positions.resize({n_cache, ne, 3}, false);
  for (std::size_t m = 0; m < n_cache; ++m) {
    if (na > 0) {
      std::memcpy(cache.positions.data() + m * ne * 3, pos_a.data() + m * na * 3, na * 3 * sizeof(double));
    }
    if (nb > 0) {
      std::memcpy(cache.positions.data() + m * ne * 3 + na * 3, pos_b.data() + m * nb * 3, nb * 3 * sizeof(double));
    }
  }

  cache.signs.resize(n_cache, 0.0);
  cache.log_abs_phi.resize(n_cache, kNegInf);
  cache.raw_tau_int = 1.0;
  cache.cached_tau_int = 1.0;
  cache.acceptance_rate = 1.0;
  cache.method = "dpp";

  core::parallel_for_walkers(
      n_cache, seed, 0xD77ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView rm(cache.positions.data() + m * ne * 3, ne, 3);
        const PsiVal pv = eval_ref_phi(ref_params, rm, arena);
        cache.signs[m] = pv.sign_or_phase;
        cache.log_abs_phi[m] = pv.log_abs;
      },
      pool);

  return cache;
}

GuidingWavefunction::GuidingWavefunction(const Wavefunction& psi_wf, const Wavefunction& phi_wf, double log_w)
    : psi_wf_(psi_wf), phi_wf_(phi_wf), log_w_(log_w), empty_blocks_() {}

PsiVal GuidingWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  const PsiVal p_psi = psi_wf_.eval_log_psi(R, arena);
  const PsiVal p_phi = phi_wf_.eval_log_psi(R, arena);
  const double t_psi = (p_psi.sign_or_phase != 0.0 && std::isfinite(p_psi.log_abs)) ? (2.0 * p_psi.log_abs) : kNegInf;
  const double t_phi =
      (p_phi.sign_or_phase != 0.0 && std::isfinite(p_phi.log_abs)) ? (log_w_ + 2.0 * p_phi.log_abs) : kNegInf;
  const double l_rho = logaddexp2(t_psi, t_phi);
  if (!std::isfinite(l_rho))
    return PsiVal{0.0, kNegInf, false};
  return PsiVal{1.0, 0.5 * l_rho, false};
}

JetEvalResult GuidingWavefunction::eval_jet(core::ConstMatrixView,
                                            double*,
                                            double*,
                                            core::Arena&,
                                            const double*) const {
  throw std::logic_error("GuidingWavefunction::eval_jet not implemented");
}

PsiVal GuidingWavefunction::eval_param_grad(core::ConstMatrixView,
                                            double*,
                                            double*,
                                            core::Arena&,
                                            KfacBlockAccumulator*) const {
  throw std::logic_error("GuidingWavefunction::eval_param_grad not implemented");
}

LinearCombinationWavefunction::LinearCombinationWavefunction(std::vector<const Wavefunction*> basis_wfs,
                                                             std::vector<double> coeffs)
    : basis_wfs_(std::move(basis_wfs)), coeffs_(std::move(coeffs)), empty_blocks_() {
  if (basis_wfs_.empty() || basis_wfs_.size() != coeffs_.size()) {
    throw std::invalid_argument("LinearCombinationWavefunction: basis/coeffs size mismatch");
  }
}

PsiVal LinearCombinationWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  const std::size_t P = basis_wfs_.size();
  core::ArenaScope scope(arena);
  double* s_arr = arena.alloc<double>(P);
  double* l_arr = arena.alloc<double>(P);
  double max_l = kNegInf;

  for (std::size_t p = 0; p < P; ++p) {
    const double c = coeffs_[p];
    if (std::abs(c) <= 1.0e-30) {
      s_arr[p] = 0.0;
      l_arr[p] = kNegInf;
      continue;
    }
    const PsiVal pv = basis_wfs_[p]->eval_log_psi(R, arena);
    if (pv.sign_or_phase == 0.0 || !std::isfinite(pv.log_abs)) {
      s_arr[p] = 0.0;
      l_arr[p] = kNegInf;
    } else {
      s_arr[p] = ((c >= 0.0) ? 1.0 : -1.0) * pv.sign_or_phase;
      l_arr[p] = std::log(std::abs(c)) + pv.log_abs;
      if (l_arr[p] > max_l)
        max_l = l_arr[p];
    }
  }
  if (!std::isfinite(max_l))
    return PsiVal{0.0, kNegInf, false};

  double sum_u = 0.0;
  for (std::size_t p = 0; p < P; ++p) {
    if (s_arr[p] != 0.0 && std::isfinite(l_arr[p])) {
      sum_u += s_arr[p] * std::exp(l_arr[p] - max_l);
    }
  }
  if (sum_u == 0.0 || !std::isfinite(sum_u))
    return PsiVal{0.0, kNegInf, false};
  return PsiVal{sum_u > 0.0 ? 1.0 : -1.0, max_l + std::log(std::abs(sum_u)), false};
}

JetEvalResult LinearCombinationWavefunction::eval_jet(core::ConstMatrixView,
                                                      double*,
                                                      double*,
                                                      core::Arena&,
                                                      const double*) const {
  throw std::logic_error("LinearCombinationWavefunction::eval_jet not implemented");
}

PsiVal LinearCombinationWavefunction::eval_param_grad(core::ConstMatrixView,
                                                      double*,
                                                      double*,
                                                      core::Arena&,
                                                      KfacBlockAccumulator*) const {
  throw std::logic_error("LinearCombinationWavefunction::eval_param_grad not implemented");
}

OverlapResult estimate_overlap_and_fidelity(const Wavefunction& psi_wf,
                                            const Wavefunction& phi_wf,
                                            core::ConstMatrixView samples_psi_n1_x_d,
                                            const AnchorCache& anchor_cache,
                                            int block_size_psi,
                                            int block_size_phi,
                                            core::ThreadArenaPool& pool) {
  const std::size_t n1 = samples_psi_n1_x_d.rows();
  const std::size_t n2 = anchor_cache.signs.size();
  const std::size_t ne = psi_wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(psi_wf.system().ndim);
  const std::size_t D = ne * ndim;

  std::vector<double> s_r1(n1, 0.0);
  std::vector<double> la_r1(n1, kNegInf);
  core::parallel_for_walkers(
      n1, 0ULL, 0x11ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(samples_psi_n1_x_d.row_ptr(m), ne, ndim);
        const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
        const PsiVal p_phi = phi_wf.eval_log_psi(r, arena);
        if (p_psi.sign_or_phase != 0.0 && p_phi.sign_or_phase != 0.0 && std::isfinite(p_psi.log_abs) &&
            std::isfinite(p_phi.log_abs)) {
          s_r1[m] = p_phi.sign_or_phase * p_psi.sign_or_phase;
          la_r1[m] = p_phi.log_abs - p_psi.log_abs;
        }
      },
      pool);

  std::vector<double> s_r2(n2, 0.0);
  std::vector<double> la_r2(n2, kNegInf);
  core::parallel_for_walkers(
      n2, 0ULL, 0x22ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(anchor_cache.positions.data() + m * D, ne, ndim);
        const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
        const double sphi = anchor_cache.signs[m];
        const double lphi = anchor_cache.log_abs_phi[m];
        if (p_psi.sign_or_phase != 0.0 && sphi != 0.0 && std::isfinite(p_psi.log_abs) && std::isfinite(lphi)) {
          s_r2[m] = p_psi.sign_or_phase * sphi;
          la_r2[m] = p_psi.log_abs - lphi;
        }
      },
      pool);

  const int eff_bs_phi = (block_size_phi > 0) ? block_size_phi : ((anchor_cache.method == "dpp") ? 1 : 0);
  OverlapResult res;
  res.ratio_psi_chain = blocking_estimate_log_domain(s_r1.data(), la_r1.data(), n1, block_size_psi);
  res.ratio_phi_chain = blocking_estimate_log_domain(s_r2.data(), la_r2.data(), n2, eff_bs_phi);
  res.fidelity = product_of_independent_estimates(res.ratio_psi_chain, res.ratio_phi_chain);
  res.signed_overlap_proxy = res.ratio_phi_chain.sign * std::sqrt(std::max(res.fidelity.value, 0.0));
  return res;
}

MultiplierResult estimate_multiplier_squared(const Wavefunction& psi_wf,
                                             const Wavefunction& phi_wf,
                                             const RealLocalEnergyFn& psi_local_energy_fn,
                                             core::ConstMatrixView samples_psi_n1_x_d,
                                             const AnchorCache& anchor_cache,
                                             double e_ref,
                                             std::uint64_t seed,
                                             int block_size_psi,
                                             int block_size_phi,
                                             core::ThreadArenaPool& pool) {
  const std::size_t n1 = samples_psi_n1_x_d.rows();
  const std::size_t n2 = anchor_cache.signs.size();
  const std::size_t ne = psi_wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(psi_wf.system().ndim);
  const std::size_t D = ne * ndim;

  std::vector<double> s_a(n1, 0.0);
  std::vector<double> la_a(n1, kNegInf);
  core::parallel_for_walkers(
      n1, seed, 0x33ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView r(samples_psi_n1_x_d.row_ptr(m), ne, ndim);
        const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
        const PsiVal p_phi = phi_wf.eval_log_psi(r, arena);
        const double de = psi_local_energy_fn(r, rng, arena) - e_ref;
        if (de != 0.0 && std::isfinite(de) && p_psi.sign_or_phase != 0.0 && p_phi.sign_or_phase != 0.0 &&
            std::isfinite(p_psi.log_abs) && std::isfinite(p_phi.log_abs)) {
          s_a[m] = p_phi.sign_or_phase * p_psi.sign_or_phase * (de > 0.0 ? 1.0 : -1.0);
          la_a[m] = p_phi.log_abs - p_psi.log_abs + std::log(std::abs(de));
        }
      },
      pool);

  std::vector<double> s_b(n2, 0.0);
  std::vector<double> la_b(n2, kNegInf);
  core::parallel_for_walkers(
      n2, seed, 0x44ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView r(anchor_cache.positions.data() + m * D, ne, ndim);
        const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
        const double sphi = anchor_cache.signs[m];
        const double lphi = anchor_cache.log_abs_phi[m];
        const double de = psi_local_energy_fn(r, rng, arena) - e_ref;
        if (de != 0.0 && std::isfinite(de) && p_psi.sign_or_phase != 0.0 && sphi != 0.0 &&
            std::isfinite(p_psi.log_abs) && std::isfinite(lphi)) {
          s_b[m] = p_psi.sign_or_phase * sphi * (de > 0.0 ? 1.0 : -1.0);
          la_b[m] = p_psi.log_abs - lphi + std::log(std::abs(de));
        }
      },
      pool);

  const int eff_bs_phi = (block_size_phi > 0) ? block_size_phi : ((anchor_cache.method == "dpp") ? 1 : 0);
  MultiplierResult res;
  res.factor_psi_chain = blocking_estimate_log_domain(s_a.data(), la_a.data(), n1, block_size_psi);
  res.factor_phi_chain = blocking_estimate_log_domain(s_b.data(), la_b.data(), n2, eff_bs_phi);
  res.mu_squared = product_of_independent_estimates(res.factor_psi_chain, res.factor_phi_chain);
  const double mu_abs = std::sqrt(std::max(res.mu_squared.value, 0.0));
  res.mu_estimate = res.factor_phi_chain.sign * mu_abs;
  res.mu_std_err =
      (mu_abs > 1.0e-12) ? (res.mu_squared.std_err / (2.0 * mu_abs)) : std::sqrt(std::max(res.mu_squared.std_err, 0.0));
  return res;
}

OverlapResult estimate_guided_overlap_and_fidelity(const Wavefunction& psi_wf,
                                                   const Wavefunction& phi_wf,
                                                   core::ConstMatrixView guide_samples_1_n_x_d,
                                                   core::ConstMatrixView guide_samples_2_n_x_d,
                                                   double log_w,
                                                   int n_blocks,
                                                   core::ThreadArenaPool& pool) {
  const std::size_t ne = psi_wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(psi_wf.system().ndim);

  const auto eval_chain = [&](core::ConstMatrixView samples, std::vector<double>& s_ov, std::vector<double>& la_ov,
                              std::vector<double>& lw_psi, std::vector<double>& lw_phi) {
    const std::size_t n = samples.rows();
    s_ov.assign(n, 0.0);
    la_ov.assign(n, kNegInf);
    lw_psi.assign(n, kNegInf);
    lw_phi.assign(n, kNegInf);

    core::parallel_for_walkers(
        n, 0ULL, 0x55ULL,
        [&](std::size_t m, core::Arena& arena, core::PCG64&) {
          core::ConstMatrixView r(samples.row_ptr(m), ne, ndim);
          const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
          const PsiVal p_phi = phi_wf.eval_log_psi(r, arena);
          const double t1 =
              (p_psi.sign_or_phase != 0.0 && std::isfinite(p_psi.log_abs)) ? (2.0 * p_psi.log_abs) : kNegInf;
          const double t2 =
              (p_phi.sign_or_phase != 0.0 && std::isfinite(p_phi.log_abs)) ? (log_w + 2.0 * p_phi.log_abs) : kNegInf;
          const double l_rho = logaddexp2(t1, t2);
          if (!std::isfinite(l_rho))
            return;
          if (std::isfinite(t1))
            lw_psi[m] = t1 - l_rho;
          if (p_phi.sign_or_phase != 0.0 && std::isfinite(p_phi.log_abs)) {
            lw_phi[m] = 2.0 * p_phi.log_abs - l_rho;
          }
          if (p_psi.sign_or_phase != 0.0 && p_phi.sign_or_phase != 0.0 && std::isfinite(p_psi.log_abs) &&
              std::isfinite(p_phi.log_abs)) {
            s_ov[m] = p_psi.sign_or_phase * p_phi.sign_or_phase;
            la_ov[m] = p_psi.log_abs + p_phi.log_abs - l_rho;
          }
        },
        pool);
  };

  std::vector<double> s1, la1, lw_psi1, lw_phi1;
  std::vector<double> s2, la2, lw_psi2, lw_phi2;
  eval_chain(guide_samples_1_n_x_d, s1, la1, lw_psi1, lw_phi1);
  eval_chain(guide_samples_2_n_x_d, s2, la2, lw_psi2, lw_phi2);

  OverlapResult res;
  res.ratio_psi_chain =
      blocking_ratio_log_domain(s1.data(), la1.data(), lw_psi1.data(), guide_samples_1_n_x_d.rows(), n_blocks);
  res.ratio_phi_chain =
      blocking_ratio_log_domain(s2.data(), la2.data(), lw_phi2.data(), guide_samples_2_n_x_d.rows(), n_blocks);
  res.fidelity = product_of_independent_estimates(res.ratio_psi_chain, res.ratio_phi_chain);
  res.signed_overlap_proxy = res.ratio_phi_chain.sign * std::sqrt(std::max(res.fidelity.value, 0.0));
  return res;
}

MultiplierResult estimate_guided_multiplier_squared(const Wavefunction& psi_wf,
                                                    const Wavefunction& phi_wf,
                                                    const RealLocalEnergyFn& psi_local_energy_fn,
                                                    core::ConstMatrixView guide_samples_1_n_x_d,
                                                    core::ConstMatrixView guide_samples_2_n_x_d,
                                                    double e_ref,
                                                    double log_w,
                                                    std::uint64_t seed,
                                                    int n_blocks,
                                                    core::ThreadArenaPool& pool) {
  const std::size_t ne = psi_wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(psi_wf.system().ndim);

  const auto eval_chain = [&](core::ConstMatrixView samples, std::uint64_t step_tag, std::vector<double>& s_hov,
                              std::vector<double>& la_hov, std::vector<double>& lw_psi, std::vector<double>& lw_phi) {
    const std::size_t n = samples.rows();
    s_hov.assign(n, 0.0);
    la_hov.assign(n, kNegInf);
    lw_psi.assign(n, kNegInf);
    lw_phi.assign(n, kNegInf);

    core::parallel_for_walkers(
        n, seed, step_tag,
        [&](std::size_t m, core::Arena& arena, core::PCG64& rng) {
          core::ConstMatrixView r(samples.row_ptr(m), ne, ndim);
          const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
          const PsiVal p_phi = phi_wf.eval_log_psi(r, arena);
          const double de = psi_local_energy_fn(r, rng, arena) - e_ref;
          const double t1 =
              (p_psi.sign_or_phase != 0.0 && std::isfinite(p_psi.log_abs)) ? (2.0 * p_psi.log_abs) : kNegInf;
          const double t2 =
              (p_phi.sign_or_phase != 0.0 && std::isfinite(p_phi.log_abs)) ? (log_w + 2.0 * p_phi.log_abs) : kNegInf;
          const double l_rho = logaddexp2(t1, t2);
          if (!std::isfinite(l_rho))
            return;
          if (std::isfinite(t1))
            lw_psi[m] = t1 - l_rho;
          if (p_phi.sign_or_phase != 0.0 && std::isfinite(p_phi.log_abs)) {
            lw_phi[m] = 2.0 * p_phi.log_abs - l_rho;
          }
          if (de != 0.0 && std::isfinite(de) && p_psi.sign_or_phase != 0.0 && p_phi.sign_or_phase != 0.0 &&
              std::isfinite(p_psi.log_abs) && std::isfinite(p_phi.log_abs)) {
            s_hov[m] = p_psi.sign_or_phase * p_phi.sign_or_phase * (de > 0.0 ? 1.0 : -1.0);
            la_hov[m] = p_psi.log_abs + p_phi.log_abs + std::log(std::abs(de)) - l_rho;
          }
        },
        pool);
  };

  std::vector<double> s1, la1, lw_psi1, lw_phi1;
  std::vector<double> s2, la2, lw_psi2, lw_phi2;
  eval_chain(guide_samples_1_n_x_d, 0x66ULL, s1, la1, lw_psi1, lw_phi1);
  eval_chain(guide_samples_2_n_x_d, 0x77ULL, s2, la2, lw_psi2, lw_phi2);

  MultiplierResult res;
  res.factor_psi_chain =
      blocking_ratio_log_domain(s1.data(), la1.data(), lw_psi1.data(), guide_samples_1_n_x_d.rows(), n_blocks);
  res.factor_phi_chain =
      blocking_ratio_log_domain(s2.data(), la2.data(), lw_phi2.data(), guide_samples_2_n_x_d.rows(), n_blocks);
  res.mu_squared = product_of_independent_estimates(res.factor_psi_chain, res.factor_phi_chain);
  const double mu_abs = std::sqrt(std::max(res.mu_squared.value, 0.0));
  res.mu_estimate = res.factor_phi_chain.sign * mu_abs;
  res.mu_std_err =
      (mu_abs > 1.0e-12) ? (res.mu_squared.std_err / (2.0 * mu_abs)) : std::sqrt(std::max(res.mu_squared.std_err, 0.0));
  return res;
}

// =============================================================================
// 4. Stiefel Max-Min Subspace Optimizer (`maxmin_anchor.py`)
// =============================================================================

core::Tensor<double> project_stiefel_tangent(core::ConstMatrixView U_p_x_k,
                                             core::ConstMatrixView G_p_x_k,
                                             StiefelMetric metric) {
  const std::size_t P = U_p_x_k.rows();
  const std::size_t k = U_p_x_k.cols();
  assert(G_p_x_k.rows() == P && G_p_x_k.cols() == k);

  core::Tensor<double> out({P, k}, false);
  for (std::size_t i = 0; i < P; ++i) {
    std::memcpy(out.matrix_view().row_ptr(i), G_p_x_k.row_ptr(i), k * sizeof(double));
  }

  if (metric == StiefelMetric::kCanonical) {
    // Delta = G - U * (G^T * U)
    core::Tensor<double> gtu({k, k}, true);
    core::linalg::gemm(G_p_x_k, U_p_x_k, gtu.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kTrans,
                       core::linalg::Transpose::kNoTrans);
    core::linalg::gemm(U_p_x_k, gtu.matrix_view(), out.matrix_view(), -1.0, 1.0);
  } else {
    // Delta = G - 0.5 * U * (U^T G + G^T U)
    core::Tensor<double> utg({k, k}, true);
    core::linalg::gemm(U_p_x_k, G_p_x_k, utg.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kTrans,
                       core::linalg::Transpose::kNoTrans);
    core::Tensor<double> sym({k, k}, false);
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        sym(i, j) = 0.5 * (utg(i, j) + utg(j, i));
      }
    }
    core::linalg::gemm(U_p_x_k, sym.matrix_view(), out.matrix_view(), -1.0, 1.0);
  }
  return out;
}

core::Tensor<double> stiefel_retract_polar(core::ConstMatrixView M_p_x_k) {
  const std::size_t P = M_p_x_k.rows();
  const std::size_t k = M_p_x_k.cols();
  if (P < k) {
    throw std::invalid_argument("stiefel_retract_polar requires P >= k");
  }
  core::Tensor<double> W({P, k}, false);
  core::Tensor<double> Vt({k, k}, false);
  std::vector<double> S(k, 0.0);
  if (!matrix_all_finite(M_p_x_k) ||
      core::linalg::svd_thin(M_p_x_k, W.matrix_view(), S.data(), Vt.matrix_view()) != 0 || !vec_all_finite(S) ||
      !matrix_all_finite(W.matrix_view()) || !matrix_all_finite(Vt.matrix_view())) {
    throw std::runtime_error("stiefel_retract_polar: svd_thin failed");
  }
  core::Tensor<double> out({P, k}, true);
  core::linalg::gemm(W.matrix_view(), Vt.matrix_view(), out.matrix_view());
  return out;
}

StiefelAscentResult stiefel_cayley_ascent(core::ConstMatrixView U_p_x_k,
                                          core::ConstMatrixView G_p_x_k,
                                          double lr,
                                          double max_step_angle) {
  const std::size_t P = U_p_x_k.rows();
  const std::size_t k = U_p_x_k.cols();
  if (P < k) {
    throw std::invalid_argument("stiefel_cayley_ascent requires P >= k");
  }

  // W = G * U^T - U * G^T, skew-symmetrized A = 0.5 * (W - W^T) in so(P)
  core::Tensor<double> gut({P, P}, true);
  core::linalg::gemm(G_p_x_k, U_p_x_k, gut.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kNoTrans,
                     core::linalg::Transpose::kTrans);
  core::Tensor<double> A({P, P}, false);
  for (std::size_t i = 0; i < P; ++i) {
    for (std::size_t j = 0; j < P; ++j) {
      A(i, j) = gut(i, j) - gut(j, i);
    }
  }

  core::Tensor<double> tangent({P, k}, true);
  core::linalg::gemm(A.matrix_view(), U_p_x_k, tangent.matrix_view());
  const double tan_fro = matrix_fro_norm(tangent.matrix_view());

  StiefelAscentResult res;
  res.tangent_fro_norm = tan_fro;
  if (tan_fro < 1.0e-15 || lr == 0.0) {
    res.u_new.resize({P, k}, false);
    for (std::size_t i = 0; i < P; ++i) {
      std::memcpy(res.u_new.matrix_view().row_ptr(i), U_p_x_k.row_ptr(i), k * sizeof(double));
    }
    res.effective_lr = 0.0;
    return res;
  }

  double eff_lr = lr;
  if (max_step_angle > 0.0) {
    const double spec_a = matrix_spectral_norm(A.matrix_view());
    const double spec_tan = matrix_spectral_norm(tangent.matrix_view());
    const double omega = std::max(spec_a, spec_tan);
    if (eff_lr * omega > max_step_angle) {
      eff_lr = max_step_angle / omega;
    }
  }
  res.effective_lr = eff_lr;

  // Solve (I_P - 0.5 * eff_lr * A) U_new = (I_P + 0.5 * eff_lr * A) U
  core::Tensor<double> lhs({P, P}, false);
  core::Tensor<double> rhs_op({P, P}, false);
  for (std::size_t i = 0; i < P; ++i) {
    for (std::size_t j = 0; j < P; ++j) {
      const double diag = (i == j) ? 1.0 : 0.0;
      lhs(i, j) = diag - 0.5 * eff_lr * A(i, j);
      rhs_op(i, j) = diag + 0.5 * eff_lr * A(i, j);
    }
  }
  core::Tensor<double> rhs({P, k}, true);
  core::linalg::gemm(rhs_op.matrix_view(), U_p_x_k, rhs.matrix_view());

  res.u_new.resize({P, k}, true);
  const bool ok = solve_linear_system_lu(lhs.matrix_view(), rhs.matrix_view(), res.u_new.matrix_view());

  // Check ||U_new^T U_new - I_k||_F <= 1e-12; polish via thin-SVD polar retraction if needed
  core::Tensor<double> utu({k, k}, true);
  core::linalg::gemm(res.u_new.matrix_view(), res.u_new.matrix_view(), utu.matrix_view(), 1.0, 0.0,
                     core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
  for (std::size_t i = 0; i < k; ++i)
    utu(i, i) -= 1.0;
  if (!ok || matrix_fro_norm(utu.matrix_view()) > 1.0e-12) {
    res.u_new = stiefel_retract_polar(res.u_new.matrix_view());
  }
  return res;
}

StiefelAscentResult stiefel_polar_ascent(core::ConstMatrixView U_p_x_k,
                                         core::ConstMatrixView G_p_x_k,
                                         double lr,
                                         double max_step_angle) {
  const std::size_t P = U_p_x_k.rows();
  const std::size_t k = U_p_x_k.cols();
  core::Tensor<double> tangent = project_stiefel_tangent(U_p_x_k, G_p_x_k, StiefelMetric::kEuclidean);
  const double tan_fro = matrix_fro_norm(tangent.matrix_view());

  StiefelAscentResult res;
  res.tangent_fro_norm = tan_fro;
  if (tan_fro < 1.0e-15 || lr == 0.0) {
    res.u_new.resize({P, k}, false);
    for (std::size_t i = 0; i < P; ++i) {
      std::memcpy(res.u_new.matrix_view().row_ptr(i), U_p_x_k.row_ptr(i), k * sizeof(double));
    }
    res.effective_lr = 0.0;
    return res;
  }

  double eff_lr = lr;
  if (max_step_angle > 0.0) {
    const double spec_tan = matrix_spectral_norm(tangent.matrix_view());
    if (eff_lr * spec_tan > max_step_angle) {
      eff_lr = max_step_angle / spec_tan;
    }
  }
  res.effective_lr = eff_lr;

  core::Tensor<double> step_mat({P, k}, false);
  for (std::size_t i = 0; i < P; ++i) {
    for (std::size_t j = 0; j < k; ++j) {
      step_mat(i, j) = U_p_x_k(i, j) + eff_lr * tangent(i, j);
    }
  }
  res.u_new = stiefel_retract_polar(step_mat.matrix_view());
  return res;
}

std::vector<double> subspace_principal_angles(core::ConstMatrixView U1_p_x_k, core::ConstMatrixView U2_p_x_k) {
  const std::size_t P = U1_p_x_k.rows();
  const std::size_t k1 = U1_p_x_k.cols();
  const std::size_t k2 = U2_p_x_k.cols();
  assert(U2_p_x_k.rows() == P);
  (void)P;
  const std::size_t km = std::min(k1, k2);
  core::Tensor<double> prod({k1, k2}, true);
  core::linalg::gemm(U1_p_x_k, U2_p_x_k, prod.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kTrans,
                     core::linalg::Transpose::kNoTrans);
  core::Tensor<double> W({k1, km}, false);
  core::Tensor<double> Vt({km, k2}, false);
  std::vector<double> S(km, 0.0);
  if (!matrix_all_finite(prod.matrix_view()) ||
      core::linalg::svd_thin(prod.matrix_view(), W.matrix_view(), S.data(), Vt.matrix_view()) != 0 ||
      !vec_all_finite(S)) {
    throw std::runtime_error("subspace_principal_angles: svd_thin failed");
  }

  std::vector<double> angles(km, 0.0);
  for (std::size_t j = 0; j < km; ++j) {
    angles[j] = std::acos(std::clamp(S[j], 0.0, 1.0));
  }
  return angles;
}

core::Tensor<double> compute_stiefel_u_gradient(core::ConstMatrixView U_p_x_k,
                                                core::ConstMatrixView overlap_matrix_p_x_p,
                                                const std::vector<double>& lambdas,
                                                core::ConstMatrixView hamiltonian_overlap_p_x_p,
                                                StiefelGradMode mode) {
  const std::size_t P = U_p_x_k.rows();
  const std::size_t k = U_p_x_k.cols();
  if (lambdas.size() != k) {
    throw std::invalid_argument("compute_stiefel_u_gradient: len(lambdas) != k");
  }

  core::Tensor<double> G({P, k}, true);
  if (mode == StiefelGradMode::kPenalty) {
    core::Tensor<double> m_sym({P, P}, false);
    for (std::size_t i = 0; i < P; ++i) {
      for (std::size_t j = 0; j < P; ++j) {
        m_sym(i, j) = 0.5 * (overlap_matrix_p_x_p(i, j) + overlap_matrix_p_x_p(j, i));
      }
    }
    core::linalg::gemm(m_sym.matrix_view(), U_p_x_k, G.matrix_view(), 2.0, 0.0);
    for (std::size_t i = 0; i < P; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        G(i, j) *= lambdas[j];
      }
    }
  } else {
    if (hamiltonian_overlap_p_x_p.empty()) {
      throw std::invalid_argument("compute_stiefel_u_gradient: hamiltonian_overlap_p_x_p required for kEulerLagrange");
    }
    core::linalg::gemm(hamiltonian_overlap_p_x_p, U_p_x_k, G.matrix_view(), -2.0, 0.0);
  }
  return G;
}

MatrixMaxMinResult solve_exact_matrix_maxmin(core::ConstMatrixView h_mat_n_x_n,
                                             const std::vector<double>& evals_n,
                                             core::ConstMatrixView psi_exact_n_x_n,
                                             core::ConstMatrixView phi_basis_n_x_p,
                                             std::size_t k_target,
                                             const std::vector<double>& lambdas,
                                             double penalty_factor,
                                             core::ConstMatrixView u_init_p_x_k,
                                             int n_steps,
                                             double lr_u,
                                             double max_step_angle,
                                             const std::string& inner_mode,
                                             StiefelRetraction retraction) {
  const std::size_t N = phi_basis_n_x_p.rows();
  const std::size_t P = phi_basis_n_x_p.cols();
  if (P <= k_target || k_target == 0) {
    throw std::invalid_argument("solve_exact_matrix_maxmin requires P > k_target >= 1");
  }

  std::vector<double> lam_arr = lambdas;
  if (lam_arr.empty()) {
    const double lam_val = penalty_factor * (evals_n[k_target] - evals_n[0]);
    lam_arr.assign(k_target, lam_val);
  }

  core::Tensor<double> u_cur({P, k_target}, true);
  if (u_init_p_x_k.empty()) {
    for (std::size_t j = 0; j < k_target; ++j)
      u_cur(j, j) = 1.0;
  } else {
    u_cur = stiefel_retract_polar(u_init_p_x_k);
  }

  MatrixMaxMinResult result;
  result.u_init = u_cur;
  result.exact_e_k = evals_n[k_target];

  // Optimal zero-leakage subspace inside B_P: orthogonal complement of `w_k = Phi_basis^T Psi_k`
  std::vector<double> psi_k_col(N, 0.0);
  for (std::size_t i = 0; i < N; ++i)
    psi_k_col[i] = psi_exact_n_x_n(i, k_target);
  std::vector<double> w_k(P, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, phi_basis_n_x_p, psi_k_col.data(), w_k.data());
  const double w_norm = core::linalg::nrm2(P, w_k.data());

  core::Tensor<double> null_w;
  if (w_norm > 1.0e-14) {
    core::Tensor<double> w_unit({P, 1}, false);
    for (std::size_t p = 0; p < P; ++p)
      w_unit(p, 0) = w_k[p] / w_norm;
    null_w = orthonormal_complement_basis(w_unit.matrix_view());  // [P, P - 1]
  } else {
    null_w.resize({P, P}, true);
    for (std::size_t p = 0; p < P; ++p)
      null_w(p, p) = 1.0;
  }

  // Pick the `k_target` directions inside `null_w` with largest overlap onto `Psi_0 .. Psi_{k-1}`
  const std::size_t null_dim = null_w.dim(1);
  core::Tensor<double> phi_null({N, null_dim}, true);
  core::linalg::gemm(phi_basis_n_x_p, null_w.matrix_view(), phi_null.matrix_view());
  core::ConstMatrixView psi_low = psi_exact_n_x_n.submatrix(0, 0, N, k_target);
  core::Tensor<double> c_null({null_dim, k_target}, true);
  core::linalg::gemm(phi_null.matrix_view(), psi_low, c_null.matrix_view(), 1.0, 0.0, core::linalg::Transpose::kTrans,
                     core::linalg::Transpose::kNoTrans);

  core::Tensor<double> u_low_svd({null_dim, k_target}, false);
  core::Tensor<double> vt_dummy({k_target, k_target}, false);
  std::vector<double> s_dummy(k_target, 0.0);
  if (!matrix_all_finite(c_null.matrix_view()) ||
      core::linalg::svd_thin(c_null.matrix_view(), u_low_svd.matrix_view(), s_dummy.data(), vt_dummy.matrix_view()) !=
          0 ||
      !vec_all_finite(s_dummy)) {
    throw std::runtime_error("solve_exact_matrix_maxmin: svd_thin failed");
  }
  result.u_zero_leak_opt.resize({P, k_target}, true);
  core::linalg::gemm(null_w.matrix_view(), u_low_svd.matrix_view(), result.u_zero_leak_opt.matrix_view());

  for (int step = 0; step <= n_steps; ++step) {
    core::Tensor<double> phi_u({N, k_target}, true);
    core::linalg::gemm(phi_basis_n_x_p, u_cur.matrix_view(), phi_u.matrix_view());

    std::vector<double> leak_vec(k_target, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kTrans, phi_u.matrix_view(), psi_k_col.data(), leak_vec.data());
    double max_leak = 0.0;
    for (double lv : leak_vec)
      max_leak = std::max(max_leak, std::abs(lv));

    core::Tensor<double> utu({k_target, k_target}, true);
    core::linalg::gemm(u_cur.matrix_view(), u_cur.matrix_view(), utu.matrix_view(), 1.0, 0.0,
                       core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
    for (std::size_t j = 0; j < k_target; ++j)
      utu(j, j) -= 1.0;
    const double orth_err = matrix_fro_norm(utu.matrix_view());

    const auto angs = subspace_principal_angles(u_cur.matrix_view(), result.u_zero_leak_opt.matrix_view());
    const double angle_opt = angs.empty() ? 0.0 : *std::max_element(angs.begin(), angs.end());

    double e_inner = 0.0;
    double e_pen = 0.0;
    std::vector<double> psi_star(N, 0.0);
    core::Tensor<double> grad_u({P, k_target}, true);
    std::vector<double> mu_vec(k_target, 0.0);

    if (inner_mode == "penalty") {
      core::Tensor<double> h_pen({N, N}, false);
      for (std::size_t i = 0; i < N; ++i) {
        std::memcpy(h_pen.matrix_view().row_ptr(i), h_mat_n_x_n.row_ptr(i), N * sizeof(double));
      }
      for (std::size_t j = 0; j < k_target; ++j) {
        for (std::size_t r = 0; r < N; ++r) {
          for (std::size_t c = 0; c < N; ++c) {
            h_pen(r, c) += lam_arr[j] * phi_u(r, j) * phi_u(c, j);
          }
        }
      }
      for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = r + 1; c < N; ++c) {
          const double avg = 0.5 * (h_pen(r, c) + h_pen(c, r));
          h_pen(r, c) = avg;
          h_pen(c, r) = avg;
        }
      }
      std::vector<double> w_ev(N, 0.0);
      core::Tensor<double> v_ev({N, N}, false);
      if (!matrix_all_finite(h_pen.matrix_view()) ||
          core::linalg::eigh_symmetric(h_pen.matrix_view(), w_ev.data(), v_ev.matrix_view()) != 0 ||
          !vec_all_finite(w_ev)) {
        throw std::runtime_error("solve_exact_matrix_maxmin: penalty eigh_symmetric failed");
      }
      e_pen = w_ev[0];
      for (std::size_t i = 0; i < N; ++i)
        psi_star[i] = v_ev(i, 0);

      std::vector<double> h_psi(N, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, h_mat_n_x_n, psi_star.data(), h_psi.data());
      e_inner = core::linalg::dot(N, psi_star.data(), h_psi.data());

      std::vector<double> s_vec(P, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kTrans, phi_basis_n_x_p, psi_star.data(), s_vec.data());

      std::vector<double> res_psi(N, 0.0);
      for (std::size_t i = 0; i < N; ++i)
        res_psi[i] = h_psi[i] - e_inner * psi_star[i];
      core::linalg::gemv(core::linalg::Transpose::kTrans, phi_u.matrix_view(), res_psi.data(), mu_vec.data());

      std::vector<double> stu(k_target, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kTrans, u_cur.matrix_view(), s_vec.data(), stu.data());
      for (std::size_t p = 0; p < P; ++p) {
        for (std::size_t j = 0; j < k_target; ++j) {
          grad_u(p, j) = 2.0 * s_vec[p] * stu[j] * lam_arr[j];
        }
      }
    } else if (inner_mode == "hard") {
      core::Tensor<double> b_perp = orthonormal_complement_basis(phi_u.matrix_view());
      const std::size_t m_perp = b_perp.dim(1);
      core::Tensor<double> hb({N, m_perp}, true);
      core::linalg::gemm(h_mat_n_x_n, b_perp.matrix_view(), hb.matrix_view());
      core::Tensor<double> h_perp({m_perp, m_perp}, true);
      core::linalg::gemm(b_perp.matrix_view(), hb.matrix_view(), h_perp.matrix_view(), 1.0, 0.0,
                         core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
      for (std::size_t r = 0; r < m_perp; ++r) {
        for (std::size_t c = r + 1; c < m_perp; ++c) {
          const double avg = 0.5 * (h_perp(r, c) + h_perp(c, r));
          h_perp(r, c) = avg;
          h_perp(c, r) = avg;
        }
      }
      std::vector<double> w_ev(m_perp, 0.0);
      core::Tensor<double> v_ev({m_perp, m_perp}, false);
      if (!matrix_all_finite(h_perp.matrix_view()) ||
          core::linalg::eigh_symmetric(h_perp.matrix_view(), w_ev.data(), v_ev.matrix_view()) != 0 ||
          !vec_all_finite(w_ev)) {
        throw std::runtime_error("solve_exact_matrix_maxmin: hard eigh_symmetric failed");
      }
      e_inner = w_ev[0];
      e_pen = e_inner;

      std::vector<double> v0(m_perp, 0.0);
      for (std::size_t i = 0; i < m_perp; ++i)
        v0[i] = v_ev(i, 0);
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, b_perp.matrix_view(), v0.data(), psi_star.data());

      std::vector<double> h_psi(N, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kNoTrans, h_mat_n_x_n, psi_star.data(), h_psi.data());
      std::vector<double> s_vec(P, 0.0);
      core::linalg::gemv(core::linalg::Transpose::kTrans, phi_basis_n_x_p, psi_star.data(), s_vec.data());

      std::vector<double> res_psi(N, 0.0);
      for (std::size_t i = 0; i < N; ++i)
        res_psi[i] = h_psi[i] - e_inner * psi_star[i];
      core::linalg::gemv(core::linalg::Transpose::kTrans, phi_u.matrix_view(), res_psi.data(), mu_vec.data());

      for (std::size_t p = 0; p < P; ++p) {
        for (std::size_t j = 0; j < k_target; ++j) {
          grad_u(p, j) = -2.0 * s_vec[p] * mu_vec[j];
        }
      }
    } else {
      throw std::invalid_argument("solve_exact_matrix_maxmin: inner_mode must be 'penalty' or 'hard'");
    }

    double g_norm = 0.0;
    core::Tensor<double> u_next = u_cur;
    if (step < n_steps) {
      const StiefelAscentResult asc =
          (retraction == StiefelRetraction::kCayley)
              ? stiefel_cayley_ascent(u_cur.matrix_view(), grad_u.matrix_view(), lr_u, max_step_angle)
              : stiefel_polar_ascent(u_cur.matrix_view(), grad_u.matrix_view(), lr_u, max_step_angle);
      u_next = asc.u_new;
      g_norm = asc.tangent_fro_norm;
    } else {
      const auto tan = project_stiefel_tangent(u_cur.matrix_view(), grad_u.matrix_view());
      g_norm = matrix_fro_norm(tan.matrix_view());
    }

    MatrixMaxMinStep rec;
    rec.step = step;
    rec.energy_inner = e_inner;
    rec.energy_penalized = e_pen;
    rec.delta_e = e_inner - result.exact_e_k;
    rec.max_leakage = max_leak;
    rec.leakage_vec = std::move(leak_vec);
    rec.mu_norm = core::linalg::nrm2(k_target, mu_vec.data());
    rec.orth_err = orth_err;
    rec.grad_norm = g_norm;
    rec.principal_angle_to_opt = angle_opt;
    result.history.push_back(std::move(rec));

    u_cur = std::move(u_next);
  }

  result.u_final = std::move(u_cur);
  return result;
}

MaxMinLossEvaluator::MaxMinLossEvaluator(RealLocalEnergyFn local_energy_fn,
                                         ReferenceSubspace subspace,
                                         std::vector<double> lambdas,
                                         MaxMinLossConfig cfg)
    : local_energy_fn_(std::move(local_energy_fn)),
      subspace_(std::move(subspace)),
      lambdas_(std::move(lambdas)),
      cfg_(cfg) {
  if (subspace_.dim() <= lambdas_.size() || lambdas_.empty()) {
    throw std::invalid_argument("MaxMinLossEvaluator requires P > k >= 1");
  }
}

MaxMinAuxData MaxMinLossEvaluator::evaluate(const Wavefunction& wf,
                                            core::ConstMatrixView walkers_b_x_d,
                                            core::ConstMatrixView u_rot_p_x_k,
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
  const std::size_t P_sub = subspace_.dim();
  const std::size_t k_dim = lambdas_.size();
  const std::size_t n_params = wf.num_params();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(wf.system().ndim);
  const std::size_t D = ne * ndim;

  if (u_rot_p_x_k.rows() != P_sub || u_rot_p_x_k.cols() != k_dim) {
    throw std::invalid_argument("MaxMinLossEvaluator: u_rot shape mismatch with (P, k)");
  }

  MaxMinAuxData aux;
  aux.fidelities.assign(k_dim, 0.0);
  aux.overlap_matrix.resize({P_sub, P_sub}, true);
  aux.overlap_matrix_raw.resize({P_sub, P_sub}, true);
  aux.hamiltonian_overlap_matrix.resize({P_sub, P_sub}, true);
  if (B == 0)
    return aux;
  aux.local_energy.resize({B}, true);
  aux.local_fidelities.resize({B, k_dim}, true);

  // 1. Evaluate `E_L`, `psi_theta(R_n)`, and `Phi_p(R_n)` (`p = 0 .. P-1`) on main walkers
  std::vector<double> s_psi_main(B, 0.0);
  std::vector<double> la_psi_main(B, kNegInf);
  core::Tensor<double> s_r_main({B, P_sub}, true);
  core::Tensor<double> la_r_main({B, P_sub}, false);
  la_r_main.fill(kNegInf);

  core::parallel_for_walkers(
      B, base_seed, step_idx,
      [&](std::size_t n, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView r(walkers_b_x_d.row_ptr(n), ne, ndim);
        aux.local_energy[n] = local_energy_fn_(r, rng, arena);
        const PsiVal pv = wf.eval_log_psi(r, arena);
        s_psi_main[n] = pv.sign_or_phase;
        la_psi_main[n] = pv.log_abs;
        for (std::size_t p = 0; p < P_sub; ++p) {
          const PsiVal ph = subspace_.phi_wfs[p]->eval_log_psi(r, arena);
          if (pv.sign_or_phase != 0.0 && ph.sign_or_phase != 0.0 && std::isfinite(pv.log_abs) &&
              std::isfinite(ph.log_abs)) {
            s_r_main(n, p) = ph.sign_or_phase * pv.sign_or_phase;
            la_r_main(n, p) = ph.log_abs - pv.log_abs;
          }
        }
      },
      pool);

  std::vector<double> p_norm;
  const bool has_smc = detail::prepare_normalized_smc_weights(smc_weights, B, p_norm);
  const double* w_ptr = has_smc ? p_norm.data() : nullptr;
  const double inv_b = 1.0 / static_cast<double>(B);

  double mean_e = 0.0;
  for (std::size_t n = 0; n < B; ++n) {
    mean_e += (has_smc ? p_norm[n] : inv_b) * aux.local_energy[n];
  }
  double var_e = 0.0;
  for (std::size_t n = 0; n < B; ++n) {
    const double d = aux.local_energy[n] - mean_e;
    var_e += (has_smc ? p_norm[n] : inv_b) * (d * d);
  }
  aux.energy = mean_e;
  aux.variance = var_e;

  // 2. Evaluate `a_p = E_{|Phi_p|^2}[psi_theta / Phi_p]` in log domain on mini-batches of `caches[p]`
  std::vector<double> sign_a(P_sub, 0.0);
  std::vector<double> la_a(P_sub, kNegInf);
  double l_a_max = kNegInf;

  for (std::size_t p = 0; p < P_sub; ++p) {
    const AnchorCache& cache = subspace_.caches[p];
    const std::size_t n_c = cache.signs.size();
    const std::size_t m_sub = std::min(cfg_.anchor_batch_size, n_c);
    std::vector<std::size_t> sub_idx(m_sub);
    if (m_sub < n_c) {
      core::PCG64 anc_rng = core::PCG64::for_walker(base_seed ^ 0xFA11ULL, step_idx, p);
      for (std::size_t m = 0; m < m_sub; ++m) {
        sub_idx[m] = static_cast<std::size_t>(anc_rng.bounded_u64(n_c));
      }
    } else {
      std::iota(sub_idx.begin(), sub_idx.end(), 0);
    }

    std::vector<double> s_r2(m_sub, 0.0);
    std::vector<double> la_r2(m_sub, kNegInf);
    core::parallel_for_walkers(
        m_sub, base_seed ^ 0xFB22ULL, step_idx * 37ULL + p,
        [&](std::size_t m, core::Arena& arena, core::PCG64&) {
          const std::size_t idx = sub_idx[m];
          core::ConstMatrixView r(cache.positions.data() + idx * D, ne, ndim);
          const PsiVal pv = wf.eval_log_psi(r, arena);
          if (pv.sign_or_phase != 0.0 && cache.signs[idx] != 0.0 && std::isfinite(pv.log_abs) &&
              std::isfinite(cache.log_abs_phi[idx])) {
            s_r2[m] = pv.sign_or_phase * cache.signs[idx];
            la_r2[m] = pv.log_abs - cache.log_abs_phi[idx];
          }
        },
        pool);

    const auto [sa_p, laa_p] =
        detail::clipped_signed_logmeanexp(s_r2.data(), la_r2.data(), m_sub, cfg_.clip_overlap, cfg_.clip_from_median);
    sign_a[p] = sa_p;
    la_a[p] = laa_p;
    if (sa_p != 0.0 && std::isfinite(laa_p) && laa_p > l_a_max) {
      l_a_max = laa_p;
    }
  }

  // 3. Common log-scale shift `L_a = max_p la_a[p]` cancels arbitrary `ln|psi| -> ln|psi| + C`!
  const double l_a_safe = std::isfinite(l_a_max) ? l_a_max : 0.0;
  constexpr double kExpCap = 300.0;

  std::vector<double> a_hat(P_sub, 0.0);
  for (std::size_t p = 0; p < P_sub; ++p) {
    if (sign_a[p] != 0.0 && std::isfinite(la_a[p])) {
      a_hat[p] = sign_a[p] * std::exp(std::clamp(la_a[p] - l_a_safe, -kExpCap, kExpCap));
    }
  }

  core::Tensor<double> r_hat({B, P_sub}, true);
  for (std::size_t n = 0; n < B; ++n) {
    for (std::size_t p = 0; p < P_sub; ++p) {
      const double lr_sh = la_r_main(n, p) + l_a_safe;
      if (s_r_main(n, p) != 0.0 && std::isfinite(lr_sh)) {
        r_hat(n, p) = s_r_main(n, p) * std::exp(std::clamp(lr_sh, -kExpCap, kExpCap));
      }
    }
  }

  // 4. Rotated local fidelities `P~_j(R_n; U) = (r_hat_n * U)_j * (U^T * a_hat)_j`
  std::vector<double> a_tilde(k_dim, 0.0);
  core::linalg::gemv(core::linalg::Transpose::kTrans, u_rot_p_x_k, a_hat.data(), a_tilde.data());

  core::Tensor<double> r_tilde({B, k_dim}, true);
  core::linalg::gemm(r_hat.matrix_view(), u_rot_p_x_k, r_tilde.matrix_view());

  double pen_loss = 0.0;
  for (std::size_t j = 0; j < k_dim; ++j) {
    double fj = 0.0;
    for (std::size_t n = 0; n < B; ++n) {
      const double pj = r_tilde(n, j) * a_tilde[j];
      aux.local_fidelities(n, j) = pj;
      fj += (has_smc ? p_norm[n] : inv_b) * pj;
    }
    aux.fidelities[j] = fj;
    pen_loss += lambdas_[j] * fj;
  }
  aux.penalty_loss = pen_loss;
  aux.loss = mean_e + pen_loss;

  // 5. Scale-invariant `P x P` overlap (`M_raw`, `M_clip`) & zero-variance `H_ov` matrices
  std::vector<double> b_raw(P_sub, 0.0);
  for (std::size_t n = 0; n < B; ++n) {
    const double wn = has_smc ? p_norm[n] : inv_b;
    for (std::size_t p = 0; p < P_sub; ++p) {
      b_raw[p] += wn * r_hat(n, p);
    }
  }
  for (std::size_t p = 0; p < P_sub; ++p) {
    for (std::size_t q = 0; q < P_sub; ++q) {
      aux.overlap_matrix_raw(p, q) = 0.5 * (b_raw[p] * a_hat[q] + a_hat[p] * b_raw[q]);
    }
  }

  std::vector<double> col_buf(B, 0.0);
  std::vector<double> diff_buf(B, 0.0);
  if (cfg_.clip_overlap > 0.0) {
    std::vector<double> b_clip(P_sub, 0.0);
    for (std::size_t p = 0; p < P_sub; ++p) {
      for (std::size_t n = 0; n < B; ++n)
        col_buf[n] = r_hat(n, p);
      b_clip[p] = clip_local_values(col_buf.data(), B, b_raw[p], cfg_.clip_overlap, cfg_.clip_from_median,
                                    /*center_at_clipped_value=*/true, diff_buf.data(), w_ptr, /*use_p95_cap=*/true);
    }
    for (std::size_t p = 0; p < P_sub; ++p) {
      for (std::size_t q = 0; q < P_sub; ++q) {
        aux.overlap_matrix(p, q) = 0.5 * (b_clip[p] * a_hat[q] + a_hat[p] * b_clip[q]);
      }
    }
  } else {
    aux.overlap_matrix = aux.overlap_matrix_raw;
  }

  std::vector<double> e_diff(B, 0.0);
  if (cfg_.clip_local_energy > 0.0) {
    aux.clipped_energy = clip_local_values(aux.local_energy.data(), B, mean_e, cfg_.clip_local_energy,
                                           cfg_.clip_from_median, cfg_.center_at_clipped_energy, e_diff.data(), w_ptr);
  } else {
    aux.clipped_energy = mean_e;
    for (std::size_t n = 0; n < B; ++n)
      e_diff[n] = aux.local_energy[n] - mean_e;
  }

  std::vector<double> h_vec(P_sub, 0.0);
  for (std::size_t p = 0; p < P_sub; ++p) {
    double hr_mean = 0.0;
    for (std::size_t n = 0; n < B; ++n) {
      col_buf[n] = r_hat(n, p) * e_diff[n];
      hr_mean += (has_smc ? p_norm[n] : inv_b) * col_buf[n];
    }
    if (cfg_.clip_overlap > 0.0) {
      h_vec[p] = clip_local_values(col_buf.data(), B, hr_mean, cfg_.clip_overlap, cfg_.clip_from_median,
                                   /*center_at_clipped_value=*/true, diff_buf.data(), w_ptr, /*use_p95_cap=*/true);
    } else {
      h_vec[p] = hr_mean;
    }
  }
  for (std::size_t p = 0; p < P_sub; ++p) {
    for (std::size_t q = 0; q < P_sub; ++q) {
      aux.hamiltonian_overlap_matrix(p, q) = a_hat[p] * h_vec[q];
    }
  }

  // 6. Merged custom-JVP parameter sensitivity on `|psi_theta|^2`
  std::vector<double> total_diff = e_diff;
  for (std::size_t j = 0; j < k_dim; ++j) {
    for (std::size_t n = 0; n < B; ++n)
      col_buf[n] = aux.local_fidelities(n, j);
    if (cfg_.clip_overlap > 0.0) {
      clip_local_values(col_buf.data(), B, aux.fidelities[j], cfg_.clip_overlap, cfg_.clip_from_median,
                        /*center_at_clipped_value=*/true, diff_buf.data(), w_ptr, /*use_p95_cap=*/true);
    } else {
      for (std::size_t n = 0; n < B; ++n)
        diff_buf[n] = col_buf[n] - aux.fidelities[j];
    }
    const double lam = lambdas_[j];
    for (std::size_t n = 0; n < B; ++n) {
      total_diff[n] += lam * diff_buf[n];
    }
  }

  const bool want_grad = (grad_params_out != nullptr);
  const bool want_kfac = (kfac_acc != nullptr);
  const bool want_spring = (!O_bar_out.empty() || eps_bar_out != nullptr || mu_O_out != nullptr);
  if (!want_grad && !want_kfac && !want_spring) {
    return aux;
  }

  core::Tensor<double> O_owned;
  core::MatrixView<double> O_mat = O_bar_out;
  if (O_mat.empty()) {
    O_owned.resize({B, n_params}, true);
    O_mat = O_owned.matrix_view();
  }
  std::mutex kfac_mtx;

  core::parallel_for_walkers(
      B, base_seed ^ 0x7EEULL, step_idx,
      [&](std::size_t n, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(walkers_b_x_d.row_ptr(n), ne, ndim);
        double* dtheta_row = (n_params > 0) ? O_mat.row_ptr(n) : nullptr;
        if (kfac_acc != nullptr) {
          std::lock_guard<std::mutex> lk(kfac_mtx);
          wf.eval_param_grad(r, dtheta_row, nullptr, arena, kfac_acc);
        } else {
          wf.eval_param_grad(r, dtheta_row, nullptr, arena, nullptr);
        }
      },
      pool);

  if (want_grad) {
    std::memset(grad_params_out, 0, n_params * sizeof(double));
    for (std::size_t n = 0; n < B; ++n) {
      const double wn = (has_smc ? p_norm[n] : inv_b) * total_diff[n];
      if (n_params > 0) {
        core::linalg::axpy(n_params, wn, O_mat.row_ptr(n), grad_params_out);
      }
    }
  }

  if (want_spring) {
    std::vector<double> mu_vec(n_params, 0.0);
    for (std::size_t n = 0; n < B; ++n) {
      const double pn = has_smc ? p_norm[n] : inv_b;
      if (n_params > 0)
        core::linalg::axpy(n_params, pn, O_mat.row_ptr(n), mu_vec.data());
    }
    if (mu_O_out != nullptr && n_params > 0) {
      std::memcpy(mu_O_out, mu_vec.data(), n_params * sizeof(double));
    }
    if (!O_bar_out.empty()) {
      for (std::size_t n = 0; n < B; ++n) {
        const double root_p = std::sqrt(has_smc ? p_norm[n] : inv_b);
        double* row = O_bar_out.row_ptr(n);
        for (std::size_t p = 0; p < n_params; ++p) {
          row[p] = root_p * (row[p] - mu_vec[p]);
        }
      }
    }
    if (eps_bar_out != nullptr) {
      for (std::size_t n = 0; n < B; ++n) {
        const double root_p = std::sqrt(has_smc ? p_norm[n] : inv_b);
        eps_bar_out[n] = root_p * total_diff[n];
      }
    }
  }

  return aux;
}

MaxMinAnchorOptimizer::MaxMinAnchorOptimizer(std::size_t p_dim,
                                             std::size_t k_dim,
                                             std::vector<double> lambdas,
                                             MaxMinScheduleConfig cfg,
                                             core::ConstMatrixView u_init_p_x_k)
    : p_dim_(p_dim), k_dim_(k_dim), lambdas_(std::move(lambdas)), cfg_(cfg) {
  if (p_dim_ <= k_dim_ || k_dim_ == 0 || lambdas_.size() != k_dim_) {
    throw std::invalid_argument("MaxMinAnchorOptimizer requires P > k >= 1 and len(lambdas) == k");
  }
  u_cur_.resize({p_dim_, k_dim_}, true);
  if (u_init_p_x_k.empty()) {
    for (std::size_t j = 0; j < k_dim_; ++j)
      u_cur_(j, j) = 1.0;
  } else {
    u_cur_ = stiefel_retract_polar(u_init_p_x_k);
  }
  u_init_ = u_cur_;
  m_block_sum_.resize({p_dim_, p_dim_}, true);
  h_block_sum_.resize({p_dim_, p_dim_}, true);
  m_ema_.resize({p_dim_, p_dim_}, true);
  h_ema_.resize({p_dim_, p_dim_}, true);
}

MaxMinOptimizerStepInfo MaxMinAnchorOptimizer::observe_and_maybe_step(int step, const MaxMinAuxData& aux) {
  MaxMinOptimizerStepInfo info;
  const int freeze_start = std::max(0, cfg_.total_iterations - cfg_.u_freeze_last_steps);
  const bool in_u_window = (cfg_.u_update_every > 0) && (step >= cfg_.u_warmup_steps) && (step < freeze_start);
  if (!in_u_window) {
    m_block_sum_.set_zero();
    h_block_sum_.set_zero();
    block_accum_count_ = 0;
    block_pos_ = 0;
    return info;
  }

  const int settle_steps = static_cast<int>(std::floor(std::clamp(cfg_.u_settle_frac, 0.0, 0.95) *
                                                       static_cast<double>(std::max(cfg_.u_update_every - 1, 0))));
  ++block_pos_;
  if (block_pos_ > settle_steps) {
    for (std::size_t i = 0; i < m_block_sum_.size(); ++i) {
      m_block_sum_[i] += aux.overlap_matrix[i];
      h_block_sum_[i] += aux.hamiltonian_overlap_matrix[i];
    }
    ++block_accum_count_;
  }

  if (block_pos_ >= cfg_.u_update_every && block_accum_count_ > 0) {
    const double inv_cnt = 1.0 / static_cast<double>(block_accum_count_);
    core::Tensor<double> m_mean({p_dim_, p_dim_}, false);
    core::Tensor<double> h_mean({p_dim_, p_dim_}, false);
    for (std::size_t i = 0; i < m_mean.size(); ++i) {
      m_mean[i] = m_block_sum_[i] * inv_cnt;
      h_mean[i] = h_block_sum_[i] * inv_cnt;
    }

    if (cfg_.u_ema_decay > 0.0) {
      if (!ema_initialized_) {
        m_ema_ = m_mean;
        h_ema_ = h_mean;
        ema_initialized_ = true;
      } else {
        const double b = cfg_.u_ema_decay;
        for (std::size_t i = 0; i < m_ema_.size(); ++i) {
          m_ema_[i] = b * m_ema_[i] + (1.0 - b) * m_mean[i];
          h_ema_[i] = b * h_ema_[i] + (1.0 - b) * h_mean[i];
        }
      }
      m_mean = m_ema_;
      h_mean = h_ema_;
    }

    const core::Tensor<double> grad_u = compute_stiefel_u_gradient(u_cur_.matrix_view(), m_mean.matrix_view(), lambdas_,
                                                                   h_mean.matrix_view(), cfg_.grad_mode);
    const double cur_lr = cfg_.u_lr / (1.0 + cfg_.u_lr_decay * static_cast<double>(u_updates_done_));

    core::Tensor<double> u_prev = u_cur_;
    const StiefelAscentResult asc =
        (cfg_.retraction == StiefelRetraction::kCayley)
            ? stiefel_cayley_ascent(u_cur_.matrix_view(), grad_u.matrix_view(), cur_lr, cfg_.u_max_step_angle)
            : stiefel_polar_ascent(u_cur_.matrix_view(), grad_u.matrix_view(), cur_lr, cfg_.u_max_step_angle);
    u_cur_ = asc.u_new;

    const auto angs = subspace_principal_angles(u_prev.matrix_view(), u_cur_.matrix_view());
    info.u_updated = true;
    info.u_grad_norm = asc.tangent_fro_norm;
    info.u_step_angle = angs.empty() ? 0.0 : *std::max_element(angs.begin(), angs.end());
    info.effective_lr = asc.effective_lr;
    ++u_updates_done_;

    m_block_sum_.set_zero();
    h_block_sum_.set_zero();
    block_accum_count_ = 0;
    block_pos_ = 0;
  }

  return info;
}

}  // namespace ferminet::vmc
