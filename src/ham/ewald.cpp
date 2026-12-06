#include "ferminet/ham/ewald.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#ifdef FERMINET_HAS_MKL_H
#include <mkl.h>
#endif

#include "ferminet/core/linalg.hpp"

namespace ferminet::ham {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;

inline void invert_3x3(const double A[9], double invA[9], double& det_out) {
  const double c00 = A[4] * A[8] - A[5] * A[7];
  const double c01 = -(A[3] * A[8] - A[5] * A[6]);
  const double c02 = A[3] * A[7] - A[4] * A[6];

  const double c10 = -(A[1] * A[8] - A[2] * A[7]);
  const double c11 = A[0] * A[8] - A[2] * A[6];
  const double c12 = -(A[0] * A[7] - A[1] * A[6]);

  const double c20 = A[1] * A[5] - A[2] * A[4];
  const double c21 = -(A[0] * A[5] - A[2] * A[3]);
  const double c22 = A[0] * A[4] - A[1] * A[3];

  det_out = A[0] * c00 + A[1] * c01 + A[2] * c02;
  if (!(std::abs(det_out) > 1e-30)) {
    throw std::invalid_argument("Singular 3x3 lattice matrix");
  }
  const double inv_det = 1.0 / det_out;
  invA[0] = c00 * inv_det; invA[1] = c10 * inv_det; invA[2] = c20 * inv_det;
  invA[3] = c01 * inv_det; invA[4] = c11 * inv_det; invA[5] = c21 * inv_det;
  invA[6] = c02 * inv_det; invA[7] = c12 * inv_det; invA[8] = c22 * inv_det;
}

/// Exact closed-form global minimum of `y^T G y` (`G = A^T A`) over `y in [n - 0.5, n + 0.5]^3`.
double box_qp_min_dist_sq_3d(const double G[9], int n0, int n1, int n2) noexcept {
  if (n0 == 0 && n1 == 0 && n2 == 0) {
    return 0.0;
  }
  const double lo[3] = {n0 - 0.5, n1 - 0.5, n2 - 0.5};
  const double hi[3] = {n0 + 0.5, n1 + 0.5, n2 + 0.5};
  double best = std::numeric_limits<double>::infinity();

  auto quad_val = [&](const double y[3]) noexcept -> double {
    return y[0] * (G[0] * y[0] + G[1] * y[1] + G[2] * y[2]) +
           y[1] * (G[3] * y[0] + G[4] * y[1] + G[5] * y[2]) +
           y[2] * (G[6] * y[0] + G[7] * y[1] + G[8] * y[2]);
  };

  // Six 2D faces: fix coordinate `i`, solve 2x2 SPD system for remaining two `(a, b)`
  for (int i = 0; i < 3; ++i) {
    const int a = (i == 0) ? 1 : 0;
    const int b = (i == 2) ? 1 : 2;
    const double g_aa = G[a * 3 + a];
    const double g_ab = G[a * 3 + b];
    const double g_bb = G[b * 3 + b];
    const double det2 = g_aa * g_bb - g_ab * g_ab;
    if (det2 > 1e-30) {
      const double g_ai = G[a * 3 + i];
      const double g_bi = G[b * 3 + i];
      const double su_a = -(g_bb * g_ai - g_ab * g_bi) / det2;
      const double su_b = -(-g_ab * g_ai + g_aa * g_bi) / det2;
      for (int side = 0; side < 2; ++side) {
        const double bnd = (side == 0) ? lo[i] : hi[i];
        double y[3];
        y[i] = bnd;
        y[a] = su_a * bnd;
        y[b] = su_b * bnd;
        if (y[a] >= lo[a] && y[a] <= hi[a] && y[b] >= lo[b] && y[b] <= hi[b]) {
          best = std::min(best, quad_val(y));
        }
      }
    }
  }

  // Twelve clamped 1D edges (covering all 8 box corners)
  for (int f = 0; f < 3; ++f) {
    const int a = (f == 0) ? 1 : 0;
    const int b = (f == 2) ? 1 : 2;
    const double g_ff = G[f * 3 + f];
    const double g_fa = G[f * 3 + a];
    const double g_fb = G[f * 3 + b];
    for (int sa = 0; sa < 2; ++sa) {
      const double ba = (sa == 0) ? lo[a] : hi[a];
      for (int sb = 0; sb < 2; ++sb) {
        const double bb = (sb == 0) ? lo[b] : hi[b];
        double y[3];
        y[a] = ba;
        y[b] = bb;
        y[f] = std::clamp(-(g_fa * ba + g_fb * bb) / g_ff, lo[f], hi[f]);
        best = std::min(best, quad_val(y));
      }
    }
  }

  return std::max(0.0, best);
}

struct ShiftWithOrdinal {
  std::array<int, 3> ord;
  std::array<double, 3> shift;
  double min_dist_sq = 0.0;
  double norm_sq = 0.0;
};

std::vector<ShiftWithOrdinal> enumerate_lattice_shifts_with_ordinals(const double A[9],
                                                                     double r_cut,
                                                                     bool include_origin) {
  std::vector<ShiftWithOrdinal> out;
  if (r_cut <= 0.0) {
    if (include_origin) {
      out.push_back(ShiftWithOrdinal{{0, 0, 0}, {0.0, 0.0, 0.0}, 0.0, 0.0});
    }
    return out;
  }

  double invA[9];
  double detA = 0.0;
  invert_3x3(A, invA, detA);

  int m_bound[3];
  for (int i = 0; i < 3; ++i) {
    const double row_norm = std::sqrt(invA[i * 3 + 0] * invA[i * 3 + 0] +
                                      invA[i * 3 + 1] * invA[i * 3 + 1] +
                                      invA[i * 3 + 2] * invA[i * 3 + 2]);
    const double d_perp = 1.0 / row_norm;
    m_bound[i] = static_cast<int>(std::floor(r_cut / d_perp + 0.5));
  }

  // Gram matrix G = A^T * A
  double G[9] = {0.0};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      G[i * 3 + j] = A[0 * 3 + i] * A[0 * 3 + j] +
                     A[1 * 3 + i] * A[1 * 3 + j] +
                     A[2 * 3 + i] * A[2 * 3 + j];
    }
  }

  const double r2_tol = (r_cut + 1e-12) * (r_cut + 1e-12);
  for (int n0 = -m_bound[0]; n0 <= m_bound[0]; ++n0) {
    for (int n1 = -m_bound[1]; n1 <= m_bound[1]; ++n1) {
      for (int n2 = -m_bound[2]; n2 <= m_bound[2]; ++n2) {
        if (!include_origin && n0 == 0 && n1 == 0 && n2 == 0) {
          continue;
        }
        const double d2_min = box_qp_min_dist_sq_3d(G, n0, n1, n2);
        if (d2_min <= r2_tol) {
          const double tx = A[0] * n0 + A[1] * n1 + A[2] * n2;
          const double ty = A[3] * n0 + A[4] * n1 + A[5] * n2;
          const double tz = A[6] * n0 + A[7] * n1 + A[8] * n2;
          out.push_back(ShiftWithOrdinal{
              {n0, n1, n2}, {tx, ty, tz}, d2_min, tx * tx + ty * ty + tz * tz});
        }
      }
    }
  }

  std::stable_sort(out.begin(), out.end(),
                   [](const ShiftWithOrdinal& a, const ShiftWithOrdinal& b) {
                     if (std::abs(a.min_dist_sq - b.min_dist_sq) > 1e-14) {
                       return a.min_dist_sq < b.min_dist_sq;
                     }
                     return a.norm_sq < b.norm_sq;
                   });
  return out;
}

/// Solve `erfc(gamma * r) / r == tol` for `r > 0` via Newton/bisection.
double solve_ewald_real_cutoff(double gamma, double tol) noexcept {
  double lo = 0.0;
  double hi = std::max(1.0, 10.0 / gamma);
  while (std::erfc(gamma * hi) / hi > tol) {
    hi *= 2.0;
  }
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (mid <= 0.0) break;
    const double val = std::erfc(gamma * mid) / mid;
    if (val > tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

}  // namespace

void lll_reduce_basis(const double A[9],
                      double A_lll[9],
                      std::int64_t U_out[9],
                      double inv_A_lll[9],
                      double delta) {
  if (!(delta > 0.25 && delta < 1.0)) {
    throw std::invalid_argument("LLL delta must lie in (0.25, 1.0)");
  }
  double B[3][3];
  std::int64_t U[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      B[r][c] = A[r * 3 + c];
    }
  }

  double Q[3][3] = {};
  double mu[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  double norm_sq[3] = {0.0, 0.0, 0.0};

  auto gram_schmidt = [&]() {
    for (int i = 0; i < 3; ++i) {
      double v[3] = {B[0][i], B[1][i], B[2][i]};
      for (int j = 0; j < i; ++j) {
        if (norm_sq[j] > 0.0) {
          const double dot = B[0][i] * Q[0][j] + B[1][i] * Q[1][j] + B[2][i] * Q[2][j];
          mu[i][j] = dot / norm_sq[j];
          v[0] -= mu[i][j] * Q[0][j];
          v[1] -= mu[i][j] * Q[1][j];
          v[2] -= mu[i][j] * Q[2][j];
        } else {
          mu[i][j] = 0.0;
        }
      }
      Q[0][i] = v[0];
      Q[1][i] = v[1];
      Q[2][i] = v[2];
      norm_sq[i] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    }
  };

  gram_schmidt();
  int k = 1;
  int iter = 0;
  while (k < 3 && iter < 512) {
    ++iter;
    for (int j = k - 1; j >= 0; --j) {
      if (std::abs(mu[k][j]) > 0.5 + 1e-13) {
        const auto q_int = static_cast<std::int64_t>(std::llround(mu[k][j]));
        if (q_int != 0) {
          for (int r = 0; r < 3; ++r) {
            B[r][k] -= static_cast<double>(q_int) * B[r][j];
            U[r][k] -= q_int * U[r][j];
          }
          gram_schmidt();
        }
      }
    }
    if (norm_sq[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * norm_sq[k - 1]) {
      ++k;
    } else {
      // Swap columns k and k-1; negate column k-1 to keep det(U) == +1!
      for (int r = 0; r < 3; ++r) {
        const double tmp_b = B[r][k];
        B[r][k] = B[r][k - 1];
        B[r][k - 1] = -tmp_b;

        const std::int64_t tmp_u = U[r][k];
        U[r][k] = U[r][k - 1];
        U[r][k - 1] = -tmp_u;
      }
      gram_schmidt();
      k = std::max(k - 1, 1);
    }
  }

  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      A_lll[r * 3 + c] = B[r][c];
      if (U_out != nullptr) {
        U_out[r * 3 + c] = U[r][c];
      }
    }
  }
  if (inv_A_lll != nullptr) {
    double det_unused = 0.0;
    invert_3x3(A_lll, inv_A_lll, det_unused);
  }
}

void lll_reduce_basis_2d(const double A[4],
                         double A_lll[4],
                         std::int64_t U_out[4],
                         double delta) {
  double A3[9] = {A[0], A[1], 0.0, A[2], A[3], 0.0, 0.0, 0.0, 1.0};
  double B3[9] = {};
  std::int64_t U3[9] = {};
  lll_reduce_basis(A3, B3, U3, nullptr, delta);
  A_lll[0] = B3[0]; A_lll[1] = B3[1];
  A_lll[2] = B3[3]; A_lll[3] = B3[4];
  if (U_out != nullptr) {
    U_out[0] = U3[0]; U_out[1] = U3[1];
    U_out[2] = U3[3]; U_out[3] = U3[4];
  }
}

std::vector<std::array<double, 3>> compute_pbc_lattice_shifts(const double A[9],
                                                              double r_cut,
                                                              bool include_origin) {
  const auto items = enumerate_lattice_shifts_with_ordinals(A, r_cut, include_origin);
  std::vector<std::array<double, 3>> shifts;
  shifts.reserve(items.size());
  for (const auto& it : items) {
    shifts.push_back(it.shift);
  }
  return shifts;
}

std::vector<std::array<double, 3>> compute_pbc_reciprocal_vectors(const double A[9],
                                                                  double g_cut,
                                                                  bool half_space) {
  std::vector<std::array<double, 3>> g_vecs;
  if (g_cut <= 0.0) return g_vecs;

  double invA[9];
  double detA = 0.0;
  invert_3x3(A, invA, detA);

  // Columns of G_basis = B^T = 2*pi * A^{-T} are reciprocal primitive vectors b_0, b_1, b_2!
  double G_basis[9];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      G_basis[r * 3 + c] = kTwoPi * invA[c * 3 + r];
    }
  }
  double G_lll[9];
  double inv_G_lll[9];
  lll_reduce_basis(G_basis, G_lll, nullptr, inv_G_lll, 0.75);

  int m_bound[3];
  for (int i = 0; i < 3; ++i) {
    const double rn = std::sqrt(inv_G_lll[i * 3 + 0] * inv_G_lll[i * 3 + 0] +
                                inv_G_lll[i * 3 + 1] * inv_G_lll[i * 3 + 1] +
                                inv_G_lll[i * 3 + 2] * inv_G_lll[i * 3 + 2]);
    const double d_perp = 1.0 / rn;
    m_bound[i] = static_cast<int>(std::floor(g_cut / d_perp + 1e-9));
  }

  const double g2_max = (g_cut + 1e-12) * (g_cut + 1e-12);
  struct GItem {
    std::array<double, 3> g;
    double g2;
  };
  std::vector<GItem> kept;
  for (int m0 = -m_bound[0]; m0 <= m_bound[0]; ++m0) {
    for (int m1 = -m_bound[1]; m1 <= m_bound[1]; ++m1) {
      for (int m2 = -m_bound[2]; m2 <= m_bound[2]; ++m2) {
        if (m0 == 0 && m1 == 0 && m2 == 0) continue;
        if (half_space) {
          const bool pos = (m0 > 0) || (m0 == 0 && m1 > 0) || (m0 == 0 && m1 == 0 && m2 > 0);
          if (!pos) continue;
        }
        const double gx = G_lll[0] * m0 + G_lll[1] * m1 + G_lll[2] * m2;
        const double gy = G_lll[3] * m0 + G_lll[4] * m1 + G_lll[5] * m2;
        const double gz = G_lll[6] * m0 + G_lll[7] * m1 + G_lll[8] * m2;
        const double g2 = gx * gx + gy * gy + gz * gz;
        if (g2 <= g2_max) {
          kept.push_back(GItem{{gx, gy, gz}, g2});
        }
      }
    }
  }

  std::stable_sort(kept.begin(), kept.end(),
                   [](const GItem& a, const GItem& b) { return a.g2 < b.g2; });
  g_vecs.reserve(kept.size());
  for (const auto& item : kept) {
    g_vecs.push_back(item.g);
  }
  return g_vecs;
}

EwaldEvaluator::EwaldEvaluator(const SystemSpec& sys,
                               const EwaldOptions& opts,
                               std::vector<CoreLocalEwaldHook> core_hooks)
    : enabled_(sys.pbc.enabled), sys_(sys), opts_(opts) {
  if (!enabled_) return;

  lll_reduce_basis(sys_.pbc.lattice.data(), A_lll_.data(), nullptr, inv_A_lll_.data(), 0.75);
  double detA = 0.0;
  double tmp_inv[9];
  invert_3x3(A_lll_.data(), tmp_inv, detA);
  volume_ = std::abs(detA);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.atoms.size();
  const std::size_t n_tot = ne + na;
  const double g_base = 2.8 / std::cbrt(volume_);
  const double tol_eff = std::max(1e-15, 1e-13 / static_cast<double>(std::max<std::size_t>(1, n_tot)));

  if (opts_.gamma_override > 0.0) {
    gamma_ = opts_.gamma_override;
    r_cut_ = (opts_.real_cut_factor > 0.0) ? solve_ewald_real_cutoff(gamma_, tol_eff)
                                           : (6.0 / gamma_);
    r_cut_ = std::max(r_cut_, opts_.real_cut_factor / gamma_);
    g_cut_ = std::max(opts_.rec_cut_factor * gamma_,
                      2.0 * gamma_ * std::sqrt(-std::log(tol_eff)));
  } else {
    // N-aware optimal splitting search matching ferminet/pbc/ewald.py
    const double p_real = 0.5 * static_cast<double>(n_tot) *
                          static_cast<double>(std::max<std::size_t>(n_tot > 0 ? n_tot - 1 : 1, 1));
    const double alpha_recip = 4.5;
    const double g_analytic =
        n_tot > 0
            ? g_base * std::max(1.0, std::pow(p_real / (alpha_recip * static_cast<double>(n_tot)),
                                              1.0 / 6.0))
            : g_base;
    const double g_lo = 0.70 * g_base;
    const double g_hi = std::min(3.5 * g_base, std::max(2.0 * g_base, 1.7 * g_analytic));

    double best_cost = std::numeric_limits<double>::infinity();
    double best_gamma = g_base;
    for (int c = 0; c <= 15; ++c) {
      const double g_cand = (c == 15)
                                ? g_base
                                : g_lo * std::pow(g_hi / g_lo, static_cast<double>(c) / 14.0);
      const double r_ew = std::max(solve_ewald_real_cutoff(g_cand, tol_eff),
                                   opts_.real_cut_factor / g_cand);
      const double g_ew = std::max(opts_.rec_cut_factor * g_cand,
                                   2.0 * g_cand * std::sqrt(-std::log(tol_eff)));
      const auto sh = compute_pbc_lattice_shifts(A_lll_.data(), r_ew, true);
      const auto gv = compute_pbc_reciprocal_vectors(A_lll_.data(), g_ew, true);
      const double cost = p_real * static_cast<double>(sh.size()) +
                          alpha_recip * static_cast<double>(std::max<std::size_t>(1, n_tot)) *
                              static_cast<double>(gv.size());
      if (cost < best_cost) {
        best_cost = cost;
        best_gamma = g_cand;
      }
    }
    gamma_ = best_gamma;
    r_cut_ = std::max(solve_ewald_real_cutoff(gamma_, tol_eff), opts_.real_cut_factor / gamma_);
    g_cut_ = std::max(opts_.rec_cut_factor * gamma_,
                      2.0 * gamma_ * std::sqrt(-std::log(tol_eff)));
  }

  const auto ew_items = enumerate_lattice_shifts_with_ordinals(A_lll_.data(), r_cut_, true);
  ew_shifts_.reserve(ew_items.size());
  for (const auto& it : ew_items) {
    ew_shifts_.push_back(it.shift);
    if (!(it.ord[0] == 0 && it.ord[1] == 0 && it.ord[2] == 0)) {
      ew_nonzero_shifts_.push_back(it.shift);
    }
  }

  const auto g_list = compute_pbc_reciprocal_vectors(A_lll_.data(), g_cut_, true);
  num_g_ = g_list.size();
  g_vecs_.resize({num_g_, 3}, false);
  g_weights_.resize(num_g_);
  s_ion_re_.assign(num_g_, 0.0);
  s_ion_im_.assign(num_g_, 0.0);

  const double inv_4g2 = 1.0 / (4.0 * gamma_ * gamma_);
  for (std::size_t m = 0; m < num_g_; ++m) {
    const double gx = g_list[m][0];
    const double gy = g_list[m][1];
    const double gz = g_list[m][2];
    g_vecs_(m, 0) = gx;
    g_vecs_(m, 1) = gy;
    g_vecs_(m, 2) = gz;
    const double g2 = gx * gx + gy * gy + gz * gz;
    // Half-space weight: 2 * (2*pi / (Omega * G^2)) * exp(-G^2 / (4*gamma^2))
    g_weights_[m] = (4.0 * kPi / (volume_ * g2)) * std::exp(-g2 * inv_4g2);

    double sre = 0.0;
    double sim = 0.0;
    for (const auto& atom : sys_.atoms) {
      const double phase = gx * atom.coords[0] + gy * atom.coords[1] + gz * atom.coords[2];
      sre += atom.charge * std::cos(phase);
      sim += atom.charge * std::sin(phase);
    }
    s_ion_re_[m] = sre;
    s_ion_im_[m] = sim;
  }

  // Partition shifts into disjoint (common, ew_only, loc_only) for core local hooks
  atom_handled_by_hook_.assign(na, false);
  for (auto& hk : core_hooks) {
    if (hk.atom_indices.empty()) continue;
    for (std::size_t idx : hk.atom_indices) {
      if (idx < na) atom_handled_by_hook_[idx] = true;
    }
    DisjointHookPlan dp;
    const auto loc_items =
        enumerate_lattice_shifts_with_ordinals(A_lll_.data(), hk.r_cut_max, true);
    auto has_ord = [](const std::vector<ShiftWithOrdinal>& vec, const std::array<int, 3>& o) {
      for (const auto& x : vec) {
        if (x.ord == o) return true;
      }
      return false;
    };
    for (const auto& e_it : ew_items) {
      if (has_ord(loc_items, e_it.ord)) {
        dp.common_shifts.push_back(e_it.shift);
      } else {
        dp.ew_only_shifts.push_back(e_it.shift);
      }
    }
    for (const auto& l_it : loc_items) {
      if (!has_ord(ew_items, l_it.ord)) {
        dp.loc_only_shifts.push_back(l_it.shift);
      }
    }
    dp.hook = std::move(hk);
    hook_plans_.push_back(std::move(dp));
  }

  // Precompute Madelung real self-interaction & static V_II / background constants:
  double madelung_real = -2.0 * gamma_ * kInvSqrtPi;
  for (const auto& sh : ew_nonzero_shifts_) {
    const double rn = std::sqrt(sh[0] * sh[0] + sh[1] * sh[1] + sh[2] * sh[2]);
    madelung_real += std::erfc(gamma_ * rn) / rn;
  }

  double z_sum = 0.0;
  double z2_sum = 0.0;
  for (const auto& atom : sys_.atoms) {
    z_sum += atom.charge;
    z2_sum += atom.charge * atom.charge;
  }

  double v_ii_real_pairs = 0.0;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = i + 1; j < na; ++j) {
      const double d_raw[3] = {
          sys_.atoms[i].coords[0] - sys_.atoms[j].coords[0],
          sys_.atoms[i].coords[1] - sys_.atoms[j].coords[1],
          sys_.atoms[i].coords[2] - sys_.atoms[j].coords[2],
      };
      const auto d_wrap = reduce_to_centered_cell(d_raw, A_lll_.data(), inv_A_lll_.data());
      double pair_sum = 0.0;
      for (const auto& sh : ew_shifts_) {
        const double dx = d_wrap[0] + sh[0];
        const double dy = d_wrap[1] + sh[1];
        const double dz = d_wrap[2] + sh[2];
        const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
        pair_sum += std::erfc(gamma_ * r) / r;
      }
      v_ii_real_pairs += sys_.atoms[i].charge * sys_.atoms[j].charge * pair_sum;
    }
  }

  double v_ii_recip = 0.0;
  for (std::size_t m = 0; m < num_g_; ++m) {
    v_ii_recip += g_weights_[m] * (s_ion_re_[m] * s_ion_re_[m] + s_ion_im_[m] * s_ion_im_[m]);
  }

  const double g0_term = opts_.include_background ? (kPi / (volume_ * gamma_ * gamma_)) : 0.0;
  v_ii_ = v_ii_real_pairs + 0.5 * z2_sum * madelung_real + v_ii_recip -
          0.5 * g0_term * z_sum * z_sum;
  v_ei_const_ = g0_term * z_sum * static_cast<double>(ne);
  v_ee_const_ = 0.5 * static_cast<double>(ne) * madelung_real -
                0.5 * g0_term * static_cast<double>(ne * ne);
  const_total_ = v_ii_ + v_ei_const_ + v_ee_const_;
}

EwaldBreakdown EwaldEvaluator::eval(core::ConstMatrixView R, core::Arena& arena) const {
  EwaldBreakdown out{};
  if (!enabled_) return out;

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.atoms.size();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);

  out.v_ii = v_ii_;
  double v_ei_acc = v_ei_const_;
  double v_ee_acc = v_ee_const_;

  // 1. Reciprocal-space structure factor via MKL GEMM + vectorized sincos:
  if (num_g_ > 0 && ne > 0) {
    core::ArenaScope scope(arena);
    core::MatrixView<double> phases = core::make_arena_matrix<double>(arena, ne, num_g_, false);
    core::linalg::gemm(R_ne_x_3, g_vecs_.matrix_view(), phases, 1.0, 0.0,
                       core::linalg::Transpose::kNoTrans, core::linalg::Transpose::kTrans);

    const std::size_t total_p = ne * num_g_;
    double* cos_buf = arena.alloc<double>(total_p);
    double* sin_buf = arena.alloc<double>(total_p);
#ifdef FERMINET_HAS_MKL_H
    vdSinCos(static_cast<MKL_INT>(total_p), phases.data(), sin_buf, cos_buf);
#else
    const double* p_ptr = phases.data();
    for (std::size_t k = 0; k < total_p; ++k) {
      sin_buf[k] = std::sin(p_ptr[k]);
      cos_buf[k] = std::cos(p_ptr[k]);
    }
#endif

    double* se_re = arena.alloc_zero<double>(num_g_);
    double* se_im = arena.alloc_zero<double>(num_g_);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* cr = cos_buf + i * num_g_;
      const double* sr = sin_buf + i * num_g_;
      for (std::size_t m = 0; m < num_g_; ++m) {
        se_re[m] += cr[m];
        se_im[m] += sr[m];
      }
    }

    double v_ee_recip = 0.0;
    double v_ei_recip = 0.0;
    for (std::size_t m = 0; m < num_g_; ++m) {
      const double w = g_weights_[m];
      v_ee_recip += w * (se_re[m] * se_re[m] + se_im[m] * se_im[m]);
      v_ei_recip -= 2.0 * w * (s_ion_re_[m] * se_re[m] + s_ion_im_[m] * se_im[m]);
    }
    v_ee_acc += v_ee_recip;
    v_ei_acc += v_ei_recip;
  }

  // 2. Real-space e-e upper triangle (i < j):
  if (ne > 1) {
    double e_ee_real = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double* ri = R_ne_x_3.row_ptr(i);
      for (std::size_t j = i + 1; j < ne; ++j) {
        const double* rj = R_ne_x_3.row_ptr(j);
        const double d_raw[3] = {ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]};
        const auto dw = reduce_to_centered_cell(d_raw, A_lll_.data(), inv_A_lll_.data());
        for (const auto& sh : ew_shifts_) {
          const double dx = dw[0] + sh[0];
          const double dy = dw[1] + sh[1];
          const double dz = dw[2] + sh[2];
          const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
          e_ee_real += std::erfc(gamma_ * r) / r;
        }
      }
    }
    v_ee_acc += e_ee_real;
  }

  // 3. Real-space e-I (standard all-electron atoms + disjoint 3-set core local hooks):
  if (ne > 0 && na > 0) {
    double e_ei_real = 0.0;
    for (std::size_t ia = 0; ia < na; ++ia) {
      if (atom_handled_by_hook_[ia]) continue;
      const double z_i = sys_.atoms[ia].charge;
      const auto& ac = sys_.atoms[ia].coords;
      double atom_sum = 0.0;
      for (std::size_t ie = 0; ie < ne; ++ie) {
        const double* re = R_ne_x_3.row_ptr(ie);
        const double d_raw[3] = {re[0] - ac[0], re[1] - ac[1], re[2] - ac[2]};
        const auto dw = reduce_to_centered_cell(d_raw, A_lll_.data(), inv_A_lll_.data());
        for (const auto& sh : ew_shifts_) {
          const double dx = dw[0] + sh[0];
          const double dy = dw[1] + sh[1];
          const double dz = dw[2] + sh[2];
          const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
          atom_sum += std::erfc(gamma_ * r) / r;
        }
      }
      e_ei_real -= z_i * atom_sum;
    }

    for (const auto& dp : hook_plans_) {
      for (std::size_t loc_i = 0; loc_i < dp.hook.atom_indices.size(); ++loc_i) {
        const std::size_t ia = dp.hook.atom_indices[loc_i];
        const double z_i = sys_.atoms[ia].charge;
        const auto& ac = sys_.atoms[ia].coords;
        for (std::size_t ie = 0; ie < ne; ++ie) {
          const double* re = R_ne_x_3.row_ptr(ie);
          const double d_raw[3] = {re[0] - ac[0], re[1] - ac[1], re[2] - ac[2]};
          const auto dw = reduce_to_centered_cell(d_raw, A_lll_.data(), inv_A_lll_.data());

          for (const auto& sh : dp.common_shifts) {
            const double dx = dw[0] + sh[0];
            const double dy = dw[1] + sh[1];
            const double dz = dw[2] + sh[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = std::sqrt(r2);
            e_ei_real += dp.hook.eval_common(loc_i, r, r2, gamma_);
          }
          for (const auto& sh : dp.ew_only_shifts) {
            const double dx = dw[0] + sh[0];
            const double dy = dw[1] + sh[1];
            const double dz = dw[2] + sh[2];
            const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
            e_ei_real -= z_i * (std::erfc(gamma_ * r) / r);
          }
          for (const auto& sh : dp.loc_only_shifts) {
            const double dx = dw[0] + sh[0];
            const double dy = dw[1] + sh[1];
            const double dz = dw[2] + sh[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double r = std::sqrt(r2);
            e_ei_real += dp.hook.eval_local_only(loc_i, r, r2);
          }
        }
      }
    }
    v_ei_acc += e_ei_real;
  }

  out.v_ei = v_ei_acc;
  out.v_ee = v_ee_acc;
  out.v_total = out.v_ii + out.v_ei + out.v_ee;
  return out;
}

}  // namespace ferminet::ham
