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

long double factorial_ld(int n) noexcept {
  long double res = 1.0L;
  for (int i = 2; i <= n; ++i) {
    res *= static_cast<long double>(i);
  }
  return res;
}

long double binom_ld(int n, int k) noexcept {
  if (k < 0 || k > n) return 0.0L;
  if (k == 0 || k == n) return 1.0L;
  if (k > n - k) k = n - k;
  long double res = 1.0L;
  for (int i = 1; i <= k; ++i) {
    res = res * static_cast<long double>(n - k + i) / static_cast<long double>(i);
  }
  return res;
}

/// Overflow-free `asinh(exp(d))` and its derivative wrt `d` (`1 / sqrt(1 + exp(-2d))`).
std::pair<double, double> asinh_exp_val_and_deriv(double d) noexcept {
  if (d >= 0.0) {
    const double em2d = std::exp(-2.0 * d);
    const double s = std::sqrt(1.0 + em2d);
    return {d + std::log1p(s), 1.0 / s};
  }
  const double ed = std::exp(d);
  const double s = std::sqrt(1.0 + ed * ed);
  return {std::asinh(ed), ed / s};
}

}  // namespace

namespace detail {

std::pair<double, double> clipped_signed_logmeanexp(const double* signs,
                                                    const double* log_abs,
                                                    std::size_t n,
                                                    double clip_scale,
                                                    bool clip_from_median) {
  if (n == 0) return {0.0, kNegInf};
  if (clip_scale <= 0.0) {
    return signed_logmeanexp(signs, log_abs, n);
  }
  std::vector<double> valid_la;
  valid_la.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (signs[i] != 0.0 && std::isfinite(log_abs[i])) {
      valid_la.push_back(log_abs[i]);
    }
  }
  if (valid_la.empty()) return {0.0, kNegInf};

  double med_la = exact_quantile(valid_la, 0.5);
  if (!std::isfinite(med_la)) med_la = 0.0;

  std::vector<double> u(n, 0.0);
  double sum_u = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (signs[i] != 0.0 && std::isfinite(log_abs[i])) {
      const double shifted = std::clamp(log_abs[i] - med_la, -80.0, 40.0);
      u[i] = signs[i] * std::exp(shifted);
      sum_u += u[i];
    }
  }
  const double mean_u = sum_u / static_cast<double>(n);
  std::vector<double> diff_dummy(n, 0.0);
  const double clipped_mean_u = clip_local_values(
      u.data(), n, mean_u, clip_scale, clip_from_median,
      /*center_at_clipped_value=*/true, diff_dummy.data(),
      /*normalized_weights=*/nullptr, /*use_p95_cap=*/true);

  if (clipped_mean_u == 0.0 || !std::isfinite(clipped_mean_u)) {
    return {0.0, kNegInf};
  }
  return {clipped_mean_u > 0.0 ? 1.0 : -1.0, med_la + std::log(std::abs(clipped_mean_u))};
}

bool prepare_normalized_smc_weights(const double* smc_weights,
                                    std::size_t B,
                                    std::vector<double>& p_norm_out) {
  if (smc_weights == nullptr || B == 0) return false;
  p_norm_out.resize(B, 0.0);
  double sum_w = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    const double w = (std::isfinite(smc_weights[b]) && smc_weights[b] > 0.0) ? smc_weights[b] : 0.0;
    p_norm_out[b] = w;
    sum_w += w;
  }
  if (sum_w > 0.0) {
    const double inv = 1.0 / sum_w;
    for (std::size_t b = 0; b < B; ++b) {
      p_norm_out[b] *= inv;
    }
  } else {
    const double u = 1.0 / static_cast<double>(B);
    std::fill(p_norm_out.begin(), p_norm_out.end(), u);
  }
  return true;
}

}  // namespace detail

// =============================================================================
// 1. Gaussian-Basis Multi-Determinant Reference Wavefunction (`basis_anchor.py`)
// =============================================================================

std::vector<std::array<int, 3>> cartesian_monomial_powers(int l) {
  if (l < 0) {
    throw std::invalid_argument("cartesian_monomial_powers: l must be >= 0");
  }
  std::vector<std::array<int, 3>> out;
  out.reserve(static_cast<std::size_t>((l + 1) * (l + 2) / 2));
  for (int ix = l; ix >= 0; --ix) {
    for (int iy = l - ix; iy >= 0; --iy) {
      out.push_back({ix, iy, l - ix - iy});
    }
  }
  return out;
}

core::Tensor<double> real_solid_harmonic_cart_coeffs(int l) {
  const auto powers = cartesian_monomial_powers(l);
  const std::size_t n_cart = powers.size();
  const std::size_t n_sph = static_cast<std::size_t>(2 * l + 1);
  core::Tensor<double> coeffs({n_cart, n_sph}, true);

  std::map<std::array<int, 3>, std::size_t> power_to_idx;
  for (std::size_t idx = 0; idx < n_cart; ++idx) {
    power_to_idx[powers[idx]] = idx;
  }

  std::vector<int> m_list;
  if (l == 0) {
    m_list = {0};
  } else if (l == 1) {
    m_list = {1, -1, 0};  // PySCF convention: [px, py, pz]
  } else {
    m_list.resize(n_sph);
    for (int m = -l; m <= l; ++m) {
      m_list[static_cast<std::size_t>(m + l)] = m;
    }
  }

  const long double pi_ld = 3.141592653589793238462643383279502884L;
  const long double denom_base = std::ldexp(factorial_ld(l), l);  // 2^l * l!

  for (std::size_t col = 0; col < n_sph; ++col) {
    const int m = m_list[col];
    const int am = std::abs(m);
    long double pref = std::sqrt(static_cast<long double>(2 * l + 1) / (4.0L * pi_ld) *
                                 factorial_ld(l - am) / factorial_ld(l + am));
    if (m != 0) {
      pref *= std::sqrt(2.0L);
    }
    pref /= denom_base;

    for (int k = 0; k <= (l - am) / 2; ++k) {
      const long double sign_k = (k % 2 == 0) ? 1.0L : -1.0L;
      const long double c_leg = sign_k * binom_ld(l, k) *
                                factorial_ld(2 * l - 2 * k) /
                                factorial_ld(l - am - 2 * k);

      for (int a = 0; a <= k; ++a) {
        for (int b = 0; b <= k - a; ++b) {
          const int c = k - a - b;
          const long double mult_r2 =
              factorial_ld(k) / (factorial_ld(a) * factorial_ld(b) * factorial_ld(c));

          for (int p = 0; p <= am; ++p) {
            if (m > 0 && (p % 2 != 0)) continue;
            if (m < 0 && (p % 2 != 1)) continue;
            if (m == 0 && p != 0) continue;

            const int half_exp = (m >= 0) ? (p / 2) : ((p - 1) / 2);
            const long double sign_xy = (half_exp % 2 == 0) ? 1.0L : -1.0L;
            const long double c_xy = binom_ld(am, p) * sign_xy;

            const int ix = 2 * a + am - p;
            const int iy = 2 * b + p;
            const int iz = 2 * c + (l - 2 * k - am);
            const std::size_t row = power_to_idx.at({ix, iy, iz});
            coeffs(row, col) += static_cast<double>(pref * c_leg * mult_r2 * c_xy);
          }
        }
      }
    }
  }
  return coeffs;
}

double gto_radial_norm(int l, double alpha) noexcept {
  const double s = static_cast<double>(l) + 1.5;
  return std::sqrt(2.0 * std::pow(2.0 * alpha, s) / std::tgamma(s));
}

BasisShellSpec BasisShellSpec::from_raw_contractions(int atom_idx,
                                                     int l,
                                                     std::vector<double> exponents,
                                                     core::ConstMatrixView raw_coeffs) {
  const std::size_t n_prim = exponents.size();
  const std::size_t n_ctr = raw_coeffs.cols();
  if (raw_coeffs.rows() != n_prim || n_prim == 0 || n_ctr == 0) {
    throw std::invalid_argument("BasisShellSpec::from_raw_contractions: shape mismatch");
  }
  BasisShellSpec spec;
  spec.atom_idx = atom_idx;
  spec.angular_momentum = l;
  spec.exponents = std::move(exponents);
  spec.contractions.resize({n_prim, n_ctr}, true);

  const double s = static_cast<double>(l) + 1.5;
  std::vector<double> prim_norm(n_prim, 0.0);
  for (std::size_t p = 0; p < n_prim; ++p) {
    prim_norm[p] = gto_radial_norm(l, spec.exponents[p]);
  }

  for (std::size_t ic = 0; ic < n_ctr; ++ic) {
    double self_ov = 0.0;
    for (std::size_t p = 0; p < n_prim; ++p) {
      for (std::size_t q = 0; q < n_prim; ++q) {
        const double ratio =
            2.0 * std::sqrt(spec.exponents[p] * spec.exponents[q]) /
            (spec.exponents[p] + spec.exponents[q]);
        self_ov += raw_coeffs(p, ic) * raw_coeffs(q, ic) * std::pow(ratio, s);
      }
    }
    const double inv_norm = (self_ov > 0.0) ? (1.0 / std::sqrt(self_ov)) : 1.0;
    for (std::size_t p = 0; p < n_prim; ++p) {
      spec.contractions(p, ic) = raw_coeffs(p, ic) * prim_norm[p] * inv_norm;
    }
  }
  return spec;
}

BasisShellSpec BasisShellSpec::single_primitive(int atom_idx, int l, double exponent) {
  const double one = 1.0;
  return from_raw_contractions(atom_idx, l, {exponent}, core::ConstMatrixView(&one, 1, 1));
}

AOBasisParams build_ao_params(const SystemSpec& sys,
                              const std::vector<BasisShellSpec>& shells,
                              bool is_cart) {
  if (shells.empty()) {
    throw std::invalid_argument("build_ao_params: shells must be non-empty");
  }
  AOBasisParams out;
  out.atom_coords = sys.atom_coords_tensor();
  out.is_cart = is_cart;

  int l_max = 0;
  for (const auto& sh : shells) {
    if (sh.atom_idx < 0 || static_cast<std::size_t>(sh.atom_idx) >= sys.num_atoms()) {
      throw std::out_of_range("build_ao_params: shell atom_idx out of range");
    }
    l_max = std::max(l_max, sh.angular_momentum);
  }
  out.l_max = l_max;

  std::vector<std::vector<int>> shell_mono_offsets(static_cast<std::size_t>(l_max + 1));
  for (int l = 0; l <= l_max; ++l) {
    const auto pws = cartesian_monomial_powers(l);
    const int start = static_cast<int>(out.ix_arr.size());
    for (std::size_t k = 0; k < pws.size(); ++k) {
      out.ix_arr.push_back(pws[k][0]);
      out.iy_arr.push_back(pws[k][1]);
      out.iz_arr.push_back(pws[k][2]);
      shell_mono_offsets[static_cast<std::size_t>(l)].push_back(start + static_cast<int>(k));
    }
  }

  struct CShellTmp {
    int ia = 0;
    int l = 0;
    core::Tensor<double> ctr;
    std::vector<int> p_indices;
  };
  std::map<std::pair<int, std::string>, int> uprim_map;
  std::vector<CShellTmp> cshell_specs;
  std::size_t n_cshell = 0;

  for (const auto& sh : shells) {
    const std::size_t n_prim = sh.exponents.size();
    const std::size_t n_ctr = sh.contractions.dim(1);
    CShellTmp tmp;
    tmp.ia = sh.atom_idx;
    tmp.l = sh.angular_momentum;
    tmp.ctr = sh.contractions;
    if (is_cart && sh.angular_momentum <= 1) {
      const double ang_norm =
          std::sqrt(static_cast<double>(2 * sh.angular_momentum + 1) / (4.0 * kPi));
      for (std::size_t i = 0; i < tmp.ctr.size(); ++i) {
        tmp.ctr[i] *= ang_norm;
      }
    }
    tmp.p_indices.reserve(n_prim);
    for (double alpha : sh.exponents) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.15e", alpha);
      std::pair<int, std::string> key{sh.atom_idx, std::string(buf)};
      auto it = uprim_map.find(key);
      if (it == uprim_map.end()) {
        const int idx = static_cast<int>(out.uprim_exp.size());
        uprim_map.emplace(std::move(key), idx);
        out.uprim_atom.push_back(sh.atom_idx);
        out.uprim_exp.push_back(alpha);
        tmp.p_indices.push_back(idx);
      } else {
        tmp.p_indices.push_back(it->second);
      }
    }
    n_cshell += n_ctr;
    cshell_specs.push_back(std::move(tmp));
  }

  const std::size_t n_uprim = out.uprim_exp.size();
  out.rad_contraction.resize({n_uprim, n_cshell}, true);

  std::vector<core::Tensor<double>> sph_blocks;
  std::size_t cshell_cursor = 0;
  std::size_t n_ao_out = 0;

  for (const auto& cs : cshell_specs) {
    const std::size_t n_ctr = cs.ctr.dim(1);
    const auto& mono_ids = shell_mono_offsets[static_cast<std::size_t>(cs.l)];
    core::Tensor<double> c2s_l;
    if (is_cart) {
      c2s_l.resize({mono_ids.size(), mono_ids.size()}, true);
      for (std::size_t d = 0; d < mono_ids.size(); ++d) c2s_l(d, d) = 1.0;
    } else {
      c2s_l = real_solid_harmonic_cart_coeffs(cs.l);
    }

    for (std::size_t ic = 0; ic < n_ctr; ++ic) {
      for (std::size_t lp = 0; lp < cs.p_indices.size(); ++lp) {
        const std::size_t up = static_cast<std::size_t>(cs.p_indices[lp]);
        out.rad_contraction(up, cshell_cursor) += cs.ctr(lp, ic);
      }
      for (int m_id : mono_ids) {
        out.ao_cshell.push_back(static_cast<int>(cshell_cursor));
        out.ao_atom.push_back(cs.ia);
        out.ao_mono.push_back(m_id);
      }
      n_ao_out += c2s_l.dim(1);
      sph_blocks.push_back(c2s_l);
      ++cshell_cursor;
    }
  }

  out.n_ao_cart = out.ao_cshell.size();
  out.nao = n_ao_out;
  out.cart2ao.resize({out.n_ao_cart, out.nao}, true);
  std::size_t r_cur = 0;
  std::size_t c_cur = 0;
  for (const auto& blk : sph_blocks) {
    const std::size_t nr = blk.dim(0);
    const std::size_t nc = blk.dim(1);
    for (std::size_t r = 0; r < nr; ++r) {
      for (std::size_t c = 0; c < nc; ++c) {
        out.cart2ao(r_cur + r, c_cur + c) = blk(r, c);
      }
    }
    r_cur += nr;
    c_cur += nc;
  }
  return out;
}

void eval_ao_raw_cart(const AOBasisParams& ao_params,
                      core::ConstMatrixView coords_n_x_3,
                      core::MatrixView<double> ao_cart_out) {
  const std::size_t n_pts = coords_n_x_3.rows();
  const std::size_t n_atoms = ao_params.atom_coords.dim(0);
  const std::size_t n_uprim = ao_params.uprim_exp.size();
  const std::size_t n_cshell = ao_params.rad_contraction.dim(1);
  const std::size_t n_ao_cart = ao_params.n_ao_cart;
  const int l_max = ao_params.l_max;
  assert(coords_n_x_3.cols() == 3);
  assert(ao_cart_out.rows() == n_pts && ao_cart_out.cols() == n_ao_cart);

  std::vector<double> dr(n_atoms * 3, 0.0);
  std::vector<double> r2(n_atoms, 0.0);
  std::vector<double> prim_vals(n_uprim, 0.0);
  std::vector<double> rad_shells(n_cshell, 0.0);
  const std::size_t pstride = static_cast<std::size_t>(l_max + 1);
  std::vector<double> xyz_pows(n_atoms * 3 * pstride, 1.0);

  for (std::size_t p = 0; p < n_pts; ++p) {
    const double* r_pt = coords_n_x_3.row_ptr(p);
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double dx = r_pt[0] - ao_params.atom_coords(a, 0);
      const double dy = r_pt[1] - ao_params.atom_coords(a, 1);
      const double dz = r_pt[2] - ao_params.atom_coords(a, 2);
      dr[3 * a + 0] = dx;
      dr[3 * a + 1] = dy;
      dr[3 * a + 2] = dz;
      r2[a] = dx * dx + dy * dy + dz * dz;

      for (std::size_t mu = 0; mu < 3; ++mu) {
        double* pw = xyz_pows.data() + (3 * a + mu) * pstride;
        pw[0] = 1.0;
        const double d_mu = dr[3 * a + mu];
        for (int k = 1; k <= l_max; ++k) {
          pw[k] = pw[k - 1] * d_mu;
        }
      }
    }

    for (std::size_t u = 0; u < n_uprim; ++u) {
      prim_vals[u] = std::exp(-r2[static_cast<std::size_t>(ao_params.uprim_atom[u])] *
                              ao_params.uprim_exp[u]);
    }

    core::linalg::gemv(core::linalg::Transpose::kTrans, n_uprim, n_cshell, 1.0,
                       ao_params.rad_contraction.data(), ao_params.rad_contraction.dim(1),
                       prim_vals.data(), 0.0, rad_shells.data());

    double* out_row = ao_cart_out.row_ptr(p);
    for (std::size_t c = 0; c < n_ao_cart; ++c) {
      const std::size_t cs = static_cast<std::size_t>(ao_params.ao_cshell[c]);
      const std::size_t ia = static_cast<std::size_t>(ao_params.ao_atom[c]);
      const std::size_t mono = static_cast<std::size_t>(ao_params.ao_mono[c]);
      const int ix = ao_params.ix_arr[mono];
      const int iy = ao_params.iy_arr[mono];
      const int iz = ao_params.iz_arr[mono];
      const double px = xyz_pows[(3 * ia + 0) * pstride + static_cast<std::size_t>(ix)];
      const double py = xyz_pows[(3 * ia + 1) * pstride + static_cast<std::size_t>(iy)];
      const double pz = xyz_pows[(3 * ia + 2) * pstride + static_cast<std::size_t>(iz)];
      out_row[c] = rad_shells[cs] * (px * py * pz);
    }
  }
}

void eval_ao(const AOBasisParams& ao_params,
             core::ConstMatrixView coords_n_x_3,
             core::MatrixView<double> ao_out,
             core::Arena* scratch) {
  const std::size_t n_pts = coords_n_x_3.rows();
  assert(ao_out.rows() == n_pts && ao_out.cols() == ao_params.nao);
  if (ao_params.is_cart) {
    eval_ao_raw_cart(ao_params, coords_n_x_3, ao_out);
    return;
  }
  if (scratch != nullptr) {
    core::ArenaScope scope(*scratch);
    core::MatrixView<double> cart =
        core::make_arena_matrix<double>(*scratch, n_pts, ao_params.n_ao_cart, false);
    eval_ao_raw_cart(ao_params, coords_n_x_3, cart);
    core::linalg::gemm(cart, ao_params.cart2ao.matrix_view(), ao_out);
  } else {
    core::Tensor<double> cart({n_pts, ao_params.n_ao_cart}, false);
    eval_ao_raw_cart(ao_params, coords_n_x_3, cart.matrix_view());
    core::linalg::gemm(cart.matrix_view(), ao_params.cart2ao.matrix_view(), ao_out);
  }
}

std::vector<std::uint64_t> make_fci_strings(int n_orb, int n_elec) {
  if (n_elec < 0 || n_elec > n_orb || n_orb > 62) {
    throw std::invalid_argument("make_fci_strings: invalid (n_orb, n_elec)");
  }
  if (n_elec == 0) return {0ULL};
  std::vector<std::uint64_t> out;
  std::uint64_t c = (1ULL << n_elec) - 1ULL;
  const std::uint64_t limit = 1ULL << n_orb;
  while (c < limit) {
    out.push_back(c);
    // Gosper's hack generates all n_elec-bit combinations in strictly ascending integer order!
    const std::uint64_t u = c & (~c + 1ULL);
    const std::uint64_t v = c + u;
    c = v + (((v ^ c) / u) >> 2U);
  }
  return out;
}

std::vector<int> bitstring_to_sorted_orbitals(std::uint64_t bitstr, int n_core, int n_cas) {
  std::vector<int> orbs;
  orbs.reserve(static_cast<std::size_t>(n_core + n_cas));
  for (int i = 0; i < n_core; ++i) {
    orbs.push_back(i);
  }
  for (int p = 0; p < n_cas; ++p) {
    if (((bitstr >> p) & 1ULL) != 0ULL) {
      orbs.push_back(n_core + p);
    }
  }
  return orbs;
}

CanonicalDeterminants canonicalize_determinants(const std::vector<double>& ci_coeffs,
                                                const std::vector<std::vector<int>>& occ_alpha_list,
                                                const std::vector<std::vector<int>>& occ_beta_list,
                                                int n_alpha,
                                                int n_beta,
                                                double prune_tol,
                                                bool normalize_ci) {
  if (ci_coeffs.size() != occ_alpha_list.size() || ci_coeffs.size() != occ_beta_list.size()) {
    throw std::invalid_argument("canonicalize_determinants: determinant list size mismatch");
  }

  const auto sort_with_parity = [](std::vector<int> occ, int expected_n) -> std::pair<std::vector<int>, int> {
    if (static_cast<int>(occ.size()) != expected_n) {
      throw std::invalid_argument("canonicalize_determinants: occupation count mismatch");
    }
    int inv = 0;
    for (int i = 0; i < expected_n; ++i) {
      for (int j = i + 1; j < expected_n; ++j) {
        if (occ[static_cast<std::size_t>(i)] == occ[static_cast<std::size_t>(j)]) {
          return {occ, 0};  // Pauli exclusion: duplicate orbital -> zero amplitude
        }
        if (occ[static_cast<std::size_t>(i)] > occ[static_cast<std::size_t>(j)]) {
          ++inv;
        }
      }
    }
    std::sort(occ.begin(), occ.end());
    return {std::move(occ), (inv % 2 == 0) ? 1 : -1};
  };

  using Key = std::pair<std::vector<int>, std::vector<int>>;
  std::map<Key, std::size_t> seen;
  std::vector<Key> keys;
  std::vector<double> merged_c;

  for (std::size_t d = 0; d < ci_coeffs.size(); ++d) {
    const double c = ci_coeffs[d];
    if (c == 0.0) continue;
    auto [sa, pa] = sort_with_parity(occ_alpha_list[d], n_alpha);
    auto [sb, pb] = sort_with_parity(occ_beta_list[d], n_beta);
    if (pa == 0 || pb == 0) continue;
    const double signed_c = c * static_cast<double>(pa * pb);
    Key key{std::move(sa), std::move(sb)};
    auto it = seen.find(key);
    if (it == seen.end()) {
      seen.emplace(key, keys.size());
      keys.push_back(std::move(key));
      merged_c.push_back(signed_c);
    } else {
      merged_c[it->second] += signed_c;
    }
  }

  std::vector<std::size_t> keep;
  double norm_sq = 0.0;
  for (std::size_t i = 0; i < merged_c.size(); ++i) {
    if (std::abs(merged_c[i]) > prune_tol) {
      keep.push_back(i);
      norm_sq += merged_c[i] * merged_c[i];
    }
  }
  if (keep.empty() && !merged_c.empty()) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < merged_c.size(); ++i) {
      if (std::abs(merged_c[i]) > std::abs(merged_c[best])) best = i;
    }
    keep.push_back(best);
    norm_sq = merged_c[best] * merged_c[best];
  }
  if (keep.empty() || norm_sq <= 0.0) {
    throw std::invalid_argument("canonicalize_determinants: zero CI vector");
  }

  const double inv_norm = normalize_ci ? (1.0 / std::sqrt(norm_sq)) : 1.0;
  const std::size_t n_keep = keep.size();
  CanonicalDeterminants res;
  res.ci_coeffs.resize(n_keep);
  res.occ_alpha.resize({n_keep, static_cast<std::size_t>(n_alpha)}, true);
  res.occ_beta.resize({n_keep, static_cast<std::size_t>(n_beta)}, true);

  for (std::size_t k = 0; k < n_keep; ++k) {
    const std::size_t src = keep[k];
    res.ci_coeffs[k] = merged_c[src] * inv_norm;
    for (int a = 0; a < n_alpha; ++a) {
      res.occ_alpha(k, static_cast<std::size_t>(a)) = keys[src].first[static_cast<std::size_t>(a)];
    }
    for (int b = 0; b < n_beta; ++b) {
      res.occ_beta(k, static_cast<std::size_t>(b)) = keys[src].second[static_cast<std::size_t>(b)];
    }
  }
  return res;
}

CanonicalDeterminants determinants_from_ci_matrix(core::ConstMatrixView ci_mat,
                                                  int n_cas,
                                                  int n_elec_cas_a,
                                                  int n_elec_cas_b,
                                                  int n_core,
                                                  double prune_tol,
                                                  bool normalize_ci) {
  const auto strings_a = make_fci_strings(n_cas, n_elec_cas_a);
  const auto strings_b = make_fci_strings(n_cas, n_elec_cas_b);
  if (ci_mat.rows() != strings_a.size() || ci_mat.cols() != strings_b.size()) {
    throw std::invalid_argument("determinants_from_ci_matrix: ci_mat shape mismatch");
  }

  std::vector<double> coeffs;
  std::vector<std::vector<int>> occ_a;
  std::vector<std::vector<int>> occ_b;
  for (std::size_t ia = 0; ia < strings_a.size(); ++ia) {
    for (std::size_t ib = 0; ib < strings_b.size(); ++ib) {
      const double c = ci_mat(ia, ib);
      if (std::abs(c) > prune_tol) {
        coeffs.push_back(c);
        occ_a.push_back(bitstring_to_sorted_orbitals(strings_a[ia], n_core, n_cas));
        occ_b.push_back(bitstring_to_sorted_orbitals(strings_b[ib], n_core, n_cas));
      }
    }
  }
  if (coeffs.empty()) {
    // Fallback to maximum-magnitude entry
    std::size_t best_a = 0;
    std::size_t best_b = 0;
    double best_abs = -1.0;
    for (std::size_t ia = 0; ia < strings_a.size(); ++ia) {
      for (std::size_t ib = 0; ib < strings_b.size(); ++ib) {
        if (std::abs(ci_mat(ia, ib)) > best_abs) {
          best_abs = std::abs(ci_mat(ia, ib));
          best_a = ia;
          best_b = ib;
        }
      }
    }
    coeffs.push_back(ci_mat(best_a, best_b));
    occ_a.push_back(bitstring_to_sorted_orbitals(strings_a[best_a], n_core, n_cas));
    occ_b.push_back(bitstring_to_sorted_orbitals(strings_b[best_b], n_core, n_cas));
  }
  return canonicalize_determinants(
      coeffs, occ_a, occ_b, n_core + n_elec_cas_a, n_core + n_elec_cas_b, prune_tol, normalize_ci);
}

RefWavefunctionParams build_ref_params(const AOBasisParams& ao_params,
                                       core::ConstMatrixView mo_coeff_alpha,
                                       core::ConstMatrixView mo_coeff_beta,
                                       const CanonicalDeterminants& dets) {
  RefWavefunctionParams ref;
  ref.ao_params = ao_params;
  ref.n_det = dets.ci_coeffs.size();
  ref.n_alpha = static_cast<int>(dets.occ_alpha.dim(1));
  ref.n_beta = static_cast<int>(dets.occ_beta.dim(1));
  const std::size_t n_cart = ao_params.n_ao_cart;
  const std::size_t nao = ao_params.nao;

  const auto build_spin_sector = [&](const core::Tensor<int>& occ,
                                     int n_spin,
                                     core::ConstMatrixView mo_c,
                                     core::Tensor<double>& cart_to_mo_out,
                                     core::Tensor<int>& uniq_occ_out,
                                     std::vector<int>& det_map_out) {
    det_map_out.assign(ref.n_det, 0);
    if (n_spin == 0) {
      cart_to_mo_out.resize({n_cart, 0}, true);
      uniq_occ_out.resize({1, 0}, true);
      return;
    }
    if (mo_c.rows() != nao) {
      throw std::invalid_argument("build_ref_params: mo_coeff row count != nao");
    }

    // Collect sorted unique active MO indices
    std::vector<int> used;
    for (std::size_t i = 0; i < occ.size(); ++i) {
      used.push_back(occ[i]);
    }
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    std::unordered_map<int, int> global_to_compact;
    for (std::size_t k = 0; k < used.size(); ++k) {
      global_to_compact[used[k]] = static_cast<int>(k);
    }

    // Slice `mo_c[:, used]` and pre-multiply `cart2ao * mo_used` -> `[n_cart, n_used]`
    const std::size_t n_used = used.size();
    core::Tensor<double> mo_used({nao, n_used}, false);
    for (std::size_t r = 0; r < nao; ++r) {
      for (std::size_t k = 0; k < n_used; ++k) {
        mo_used(r, k) = mo_c(r, static_cast<std::size_t>(used[k]));
      }
    }
    cart_to_mo_out.resize({n_cart, n_used}, true);
    core::linalg::gemm(ao_params.cart2ao.matrix_view(), mo_used.matrix_view(),
                       cart_to_mo_out.matrix_view());

    // Deduplicate unique occupation tuples across determinants
    std::map<std::vector<int>, int> tuple_to_uid;
    std::vector<std::vector<int>> uniq_tuples;
    const std::size_t ns = static_cast<std::size_t>(n_spin);
    for (std::size_t d = 0; d < ref.n_det; ++d) {
      std::vector<int> compact_row(ns);
      for (std::size_t j = 0; j < ns; ++j) {
        compact_row[j] = global_to_compact.at(occ(d, j));
      }
      auto it = tuple_to_uid.find(compact_row);
      if (it == tuple_to_uid.end()) {
        const int uid = static_cast<int>(uniq_tuples.size());
        tuple_to_uid.emplace(compact_row, uid);
        uniq_tuples.push_back(std::move(compact_row));
        det_map_out[d] = uid;
      } else {
        det_map_out[d] = it->second;
      }
    }
    uniq_occ_out.resize({uniq_tuples.size(), ns}, false);
    for (std::size_t u = 0; u < uniq_tuples.size(); ++u) {
      for (std::size_t j = 0; j < ns; ++j) {
        uniq_occ_out(u, j) = uniq_tuples[u][j];
      }
    }
  };

  core::ConstMatrixView mo_b = mo_coeff_beta.empty() ? mo_coeff_alpha : mo_coeff_beta;
  build_spin_sector(dets.occ_alpha, ref.n_alpha, mo_coeff_alpha, ref.cart_to_mo_alpha,
                    ref.uniq_occ_alpha, ref.det_alpha_map);
  build_spin_sector(dets.occ_beta, ref.n_beta, mo_b, ref.cart_to_mo_beta, ref.uniq_occ_beta,
                    ref.det_beta_map);

  ref.ci_signs.resize(ref.n_det);
  ref.log_abs_ci.resize(ref.n_det);
  ref.abs_ci.resize(ref.n_det);
  for (std::size_t d = 0; d < ref.n_det; ++d) {
    const double c = dets.ci_coeffs[d];
    ref.ci_signs[d] = (c >= 0.0) ? 1.0 : -1.0;
    ref.abs_ci[d] = std::abs(c);
    ref.log_abs_ci[d] = std::log(std::abs(c));
  }
  ref.log_norm_const = -0.5 * (std::lgamma(static_cast<double>(ref.n_alpha + 1)) +
                               std::lgamma(static_cast<double>(ref.n_beta + 1)));
  return ref;
}

PsiVal eval_ref_phi(const RefWavefunctionParams& ref,
                    core::ConstMatrixView R_ne_x_3,
                    core::Arena& arena) {
  const std::size_t na = static_cast<std::size_t>(ref.n_alpha);
  const std::size_t nb = static_cast<std::size_t>(ref.n_beta);
  const std::size_t ne = na + nb;
  assert(R_ne_x_3.size() == ne * 3);
  core::ConstMatrixView R_mat(R_ne_x_3.data(), ne, 3);

  core::ArenaScope scope(arena);
  core::MatrixView<double> ao_cart =
      core::make_arena_matrix<double>(arena, ne, ref.ao_params.n_ao_cart, false);
  eval_ao_raw_cart(ref.ao_params, R_mat, ao_cart);

  const auto eval_sector_dets = [&](std::size_t r0,
                                    std::size_t ns,
                                    const core::Tensor<double>& cart_to_mo,
                                    const core::Tensor<int>& uniq_occ,
                                    double* signs_out,
                                    double* logabs_out) {
    const std::size_t n_uniq = uniq_occ.dim(0);
    if (ns == 0) {
      for (std::size_t u = 0; u < n_uniq; ++u) {
        signs_out[u] = 1.0;
        logabs_out[u] = 0.0;
      }
      return;
    }
    const std::size_t n_used = cart_to_mo.dim(1);
    core::MatrixView<double> mo_vals = core::make_arena_matrix<double>(arena, ns, n_used, false);
    core::linalg::gemm(ao_cart.row_slice(r0, ns), cart_to_mo.matrix_view(), mo_vals);

    core::MatrixView<double> sub_mat = core::make_arena_matrix<double>(arena, ns, ns, false);
    for (std::size_t u = 0; u < n_uniq; ++u) {
      for (std::size_t i = 0; i < ns; ++i) {
        for (std::size_t j = 0; j < ns; ++j) {
          sub_mat(i, j) = mo_vals(i, static_cast<std::size_t>(uniq_occ(u, j)));
        }
      }
      const auto res = core::linalg::slogdet(sub_mat, &arena);
      signs_out[u] = res.sign;
      logabs_out[u] = res.logabsdet;
    }
  };

  const std::size_t n_ua = ref.uniq_occ_alpha.dim(0);
  const std::size_t n_ub = ref.uniq_occ_beta.dim(0);
  double* sa = arena.alloc<double>(n_ua);
  double* la = arena.alloc<double>(n_ua);
  double* sb = arena.alloc<double>(n_ub);
  double* lb = arena.alloc<double>(n_ub);

  eval_sector_dets(0, na, ref.cart_to_mo_alpha, ref.uniq_occ_alpha, sa, la);
  eval_sector_dets(na, nb, ref.cart_to_mo_beta, ref.uniq_occ_beta, sb, lb);

  double* det_s = arena.alloc<double>(ref.n_det);
  double* det_l = arena.alloc<double>(ref.n_det);
  double max_l = kNegInf;
  for (std::size_t d = 0; d < ref.n_det; ++d) {
    const std::size_t ua = static_cast<std::size_t>(ref.det_alpha_map[d]);
    const std::size_t ub = static_cast<std::size_t>(ref.det_beta_map[d]);
    det_s[d] = ref.ci_signs[d] * sa[ua] * sb[ub];
    det_l[d] = ref.log_abs_ci[d] + la[ua] + lb[ub];
    if (det_s[d] != 0.0 && std::isfinite(det_l[d]) && det_l[d] > max_l) {
      max_l = det_l[d];
    }
  }
  if (!std::isfinite(max_l)) {
    return PsiVal{0.0, kNegInf, false};
  }

  double sum_scaled = 0.0;
  for (std::size_t d = 0; d < ref.n_det; ++d) {
    if (det_s[d] != 0.0 && std::isfinite(det_l[d])) {
      sum_scaled += det_s[d] * std::exp(det_l[d] - max_l);
    }
  }
  if (sum_scaled == 0.0 || !std::isfinite(sum_scaled)) {
    return PsiVal{0.0, kNegInf, false};
  }
  return PsiVal{sum_scaled > 0.0 ? 1.0 : -1.0,
                max_l + std::log(std::abs(sum_scaled)) + ref.log_norm_const,
                false};
}

BasisAnchorWavefunction::BasisAnchorWavefunction(SystemSpec sys, RefWavefunctionParams ref_params)
    : sys_(std::move(sys)), ref_(std::move(ref_params)), empty_blocks_() {
  if (sys_.ndim != 3) {
    throw std::invalid_argument("BasisAnchorWavefunction requires 3D systems");
  }
  if (static_cast<int>(sys_.n_alpha()) != ref_.n_alpha ||
      static_cast<int>(sys_.n_beta()) != ref_.n_beta) {
    throw std::invalid_argument("BasisAnchorWavefunction: electron spin counts mismatch");
  }
}

PsiVal BasisAnchorWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  return eval_ref_phi(ref_, R, arena);
}

PsiVal BasisAnchorWavefunction::eval_param_grad(core::ConstMatrixView R,
                                                double*,
                                                double*,
                                                core::Arena& arena,
                                                KfacBlockAccumulator*) const {
  return eval_ref_phi(ref_, R, arena);
}

JetEvalResult BasisAnchorWavefunction::eval_jet(core::ConstMatrixView R,
                                                double* grad_log_abs_out,
                                                double* grad_phase_out,
                                                core::Arena& arena,
                                                const double* metric_chol_LT) const {
  const std::size_t na = static_cast<std::size_t>(ref_.n_alpha);
  const std::size_t nb = static_cast<std::size_t>(ref_.n_beta);
  const std::size_t ne = na + nb;
  const std::size_t D = 3 * ne;
  assert(R.size() == D);
  if (grad_phase_out != nullptr) {
    std::memset(grad_phase_out, 0, D * sizeof(double));
  }

  core::ConstMatrixView R_mat(R.data(), ne, 3);
  const auto& ao = ref_.ao_params;
  const std::size_t n_atoms = ao.atom_coords.dim(0);
  const std::size_t n_uprim = ao.uprim_exp.size();
  const std::size_t n_cshell = ao.rad_contraction.dim(1);
  const std::size_t n_cart = ao.n_ao_cart;
  const int l_max = ao.l_max;
  const std::size_t pstride = static_cast<std::size_t>(l_max + 1);

  core::ArenaScope scope(arena);

  // Build exact 2nd-order Forward-Laplacian Jet of Cartesian AOs `[D + 2, ne, n_cart]`
  core::jet::JetView<double> ao_cart_jet =
      core::jet::make_arena_jet<double>(arena, D, ne, n_cart, true);

  double* dr = arena.alloc<double>(n_atoms * 3);
  double* r2 = arena.alloc<double>(n_atoms);
  double* p_val = arena.alloc<double>(n_uprim);
  double* p_d1 = arena.alloc<double>(n_uprim);
  double* p_d2 = arena.alloc<double>(n_uprim);
  double* rad_f = arena.alloc<double>(n_cshell);
  double* rad_d1 = arena.alloc<double>(n_cshell);
  double* rad_d2 = arena.alloc<double>(n_cshell);
  double* pow_v = arena.alloc<double>(n_atoms * 3 * pstride);
  double* pow_d1 = arena.alloc<double>(n_atoms * 3 * pstride);
  double* pow_d2 = arena.alloc<double>(n_atoms * 3 * pstride);

  for (std::size_t i = 0; i < ne; ++i) {
    const double* ri = R_mat.row_ptr(i);
    for (std::size_t a = 0; a < n_atoms; ++a) {
      const double dx = ri[0] - ao.atom_coords(a, 0);
      const double dy = ri[1] - ao.atom_coords(a, 1);
      const double dz = ri[2] - ao.atom_coords(a, 2);
      dr[3 * a + 0] = dx;
      dr[3 * a + 1] = dy;
      dr[3 * a + 2] = dz;
      r2[a] = dx * dx + dy * dy + dz * dz;

      for (std::size_t mu = 0; mu < 3; ++mu) {
        const double x = dr[3 * a + mu];
        double* pv = pow_v + (3 * a + mu) * pstride;
        double* pd1 = pow_d1 + (3 * a + mu) * pstride;
        double* pd2 = pow_d2 + (3 * a + mu) * pstride;
        pv[0] = 1.0;
        pd1[0] = 0.0;
        pd2[0] = 0.0;
        for (int k = 1; k <= l_max; ++k) {
          pv[k] = pv[k - 1] * x;
          pd1[k] = static_cast<double>(k) * pv[k - 1];
          pd2[k] = (k >= 2) ? static_cast<double>(k * (k - 1)) * pv[k - 2] : 0.0;
        }
      }
    }

    for (std::size_t u = 0; u < n_uprim; ++u) {
      const double alpha = ao.uprim_exp[u];
      const double ev = std::exp(-r2[static_cast<std::size_t>(ao.uprim_atom[u])] * alpha);
      p_val[u] = ev;
      p_d1[u] = -alpha * ev;
      p_d2[u] = alpha * alpha * ev;
    }

    core::linalg::gemv(core::linalg::Transpose::kTrans, n_uprim, n_cshell, 1.0,
                       ao.rad_contraction.data(), n_cshell, p_val, 0.0, rad_f);
    core::linalg::gemv(core::linalg::Transpose::kTrans, n_uprim, n_cshell, 1.0,
                       ao.rad_contraction.data(), n_cshell, p_d1, 0.0, rad_d1);
    core::linalg::gemv(core::linalg::Transpose::kTrans, n_uprim, n_cshell, 1.0,
                       ao.rad_contraction.data(), n_cshell, p_d2, 0.0, rad_d2);

    double M_i[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const double* L_i = (metric_chol_LT != nullptr) ? (metric_chol_LT + 9 * i) : nullptr;
    if (L_i != nullptr) {
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          M_i[3 * r + c] = L_i[3 * r + 0] * L_i[3 * c + 0] +
                           L_i[3 * r + 1] * L_i[3 * c + 1] +
                           L_i[3 * r + 2] * L_i[3 * c + 2];
        }
      }
    }

    double* val_row = ao_cart_jet.val_matrix().row_ptr(i);
    double* gx_row = ao_cart_jet.grad_matrix(3 * i + 0).row_ptr(i);
    double* gy_row = ao_cart_jet.grad_matrix(3 * i + 1).row_ptr(i);
    double* gz_row = ao_cart_jet.grad_matrix(3 * i + 2).row_ptr(i);
    double* lap_row = ao_cart_jet.lap_matrix().row_ptr(i);

    for (std::size_t c = 0; c < n_cart; ++c) {
      const std::size_t cs = static_cast<std::size_t>(ao.ao_cshell[c]);
      const std::size_t ia = static_cast<std::size_t>(ao.ao_atom[c]);
      const std::size_t mono = static_cast<std::size_t>(ao.ao_mono[c]);
      const std::size_t ix = static_cast<std::size_t>(ao.ix_arr[mono]);
      const std::size_t iy = static_cast<std::size_t>(ao.iy_arr[mono]);
      const std::size_t iz = static_cast<std::size_t>(ao.iz_arr[mono]);

      const double dx = dr[3 * ia + 0];
      const double dy = dr[3 * ia + 1];
      const double dz = dr[3 * ia + 2];

      const double f = rad_f[cs];
      const double fd1 = rad_d1[cs];
      const double fd2 = rad_d2[cs];

      const double fx = 2.0 * dx * fd1;
      const double fy = 2.0 * dy * fd1;
      const double fz = 2.0 * dz * fd1;
      const double fxx = 2.0 * fd1 + 4.0 * dx * dx * fd2;
      const double fyy = 2.0 * fd1 + 4.0 * dy * dy * fd2;
      const double fzz = 2.0 * fd1 + 4.0 * dz * dz * fd2;

      const double X0 = pow_v[(3 * ia + 0) * pstride + ix];
      const double Y0 = pow_v[(3 * ia + 1) * pstride + iy];
      const double Z0 = pow_v[(3 * ia + 2) * pstride + iz];
      const double X1 = pow_d1[(3 * ia + 0) * pstride + ix];
      const double Y1 = pow_d1[(3 * ia + 1) * pstride + iy];
      const double Z1 = pow_d1[(3 * ia + 2) * pstride + iz];
      const double X2 = pow_d2[(3 * ia + 0) * pstride + ix];
      const double Y2 = pow_d2[(3 * ia + 1) * pstride + iy];
      const double Z2 = pow_d2[(3 * ia + 2) * pstride + iz];

      const double g = X0 * Y0 * Z0;
      const double gx = X1 * Y0 * Z0;
      const double gy = X0 * Y1 * Z0;
      const double gz = X0 * Y0 * Z1;
      const double gxx = X2 * Y0 * Z0;
      const double gyy = X0 * Y2 * Z0;
      const double gzz = X0 * Y0 * Z2;

      val_row[c] = f * g;
      const double cx = fx * g + f * gx;
      const double cy = fy * g + f * gy;
      const double cz = fz * g + f * gz;

      if (L_i == nullptr) {
        gx_row[c] = cx;
        gy_row[c] = cy;
        gz_row[c] = cz;
        const double hxx = fxx * g + 2.0 * fx * gx + f * gxx;
        const double hyy = fyy * g + 2.0 * fy * gy + f * gyy;
        const double hzz = fzz * g + 2.0 * fz * gz + f * gzz;
        lap_row[c] = hxx + hyy + hzz;
      } else {
        // Anisotropic pseudo-Hamiltonian coordinate seed `r_i + L_i * y_i`:
        // grad_y = L_i^T * nabla_r chi, lap_y = Tr(M_i * H_chi)
        gx_row[c] = L_i[0] * cx + L_i[3] * cy + L_i[6] * cz;
        gy_row[c] = L_i[1] * cx + L_i[4] * cy + L_i[7] * cz;
        gz_row[c] = L_i[2] * cx + L_i[5] * cy + L_i[8] * cz;

        const double fxy = 4.0 * dx * dy * fd2;
        const double fxz = 4.0 * dx * dz * fd2;
        const double fyz = 4.0 * dy * dz * fd2;
        const double gxy = X1 * Y1 * Z0;
        const double gxz = X1 * Y0 * Z1;
        const double gyz = X0 * Y1 * Z1;

        const double hxx = fxx * g + 2.0 * fx * gx + f * gxx;
        const double hyy = fyy * g + 2.0 * fy * gy + f * gyy;
        const double hzz = fzz * g + 2.0 * fz * gz + f * gzz;
        const double hxy = fxy * g + fx * gy + fy * gx + f * gxy;
        const double hxz = fxz * g + fx * gz + fz * gx + f * gxz;
        const double hyz = fyz * g + fy * gz + fz * gy + f * gyz;

        lap_row[c] = M_i[0] * hxx + M_i[4] * hyy + M_i[8] * hzz +
                     2.0 * (M_i[1] * hxy + M_i[2] * hxz + M_i[5] * hyz);
      }
    }
  }

  // Helper to evaluate unique spin-sector Slater determinant jets
  const auto eval_spin_jets = [&](std::size_t r0,
                                  std::size_t ns,
                                  const core::Tensor<double>& cart_to_mo,
                                  const core::Tensor<int>& uniq_occ,
                                  std::vector<core::jet::SlaterSlogdetJetOutput>& sector_outs) {
    const std::size_t n_uniq = uniq_occ.dim(0);
    sector_outs.resize(n_uniq);
    if (ns == 0) {
      for (std::size_t u = 0; u < n_uniq; ++u) {
        sector_outs[u].sign = 1.0;
        sector_outs[u].logabsdet = 0.0;
        sector_outs[u].lap = 0.0;
        sector_outs[u].grad.resize({D}, true);
      }
      return;
    }

    // Slice tokens `[r0 .. r0 + ns)` from `ao_cart_jet` into `sector_cart_jet`
    core::jet::JetView<double> sector_cart_jet =
        core::jet::make_arena_jet<double>(arena, D, ns, n_cart, false);
    for (std::size_t p = 0; p < D + 2; ++p) {
      const double* src = ao_cart_jet.data() + (p * ne + r0) * n_cart;
      double* dst = sector_cart_jet.data() + (p * ns) * n_cart;
      std::memcpy(dst, src, ns * n_cart * sizeof(double));
    }

    const std::size_t n_used = cart_to_mo.dim(1);
    core::jet::JetView<double> mo_jet =
        core::jet::make_arena_jet<double>(arena, D, ns, n_used, false);
    core::jet::linear_jet(sector_cart_jet, cart_to_mo.matrix_view(), nullptr, mo_jet);

    core::jet::JetView<double> det_jet =
        core::jet::make_arena_jet<double>(arena, D, ns, ns, false);
    for (std::size_t u = 0; u < n_uniq; ++u) {
      for (std::size_t p = 0; p < D + 2; ++p) {
        const double* src_plane = mo_jet.data() + p * ns * n_used;
        double* dst_plane = det_jet.data() + p * ns * ns;
        for (std::size_t i = 0; i < ns; ++i) {
          for (std::size_t j = 0; j < ns; ++j) {
            dst_plane[i * ns + j] =
                src_plane[i * n_used + static_cast<std::size_t>(uniq_occ(u, j))];
          }
        }
      }
      core::jet::slater_slogdet_jet(det_jet, ns, sector_outs[u], &arena);
    }
  };

  std::vector<core::jet::SlaterSlogdetJetOutput> dets_a;
  std::vector<core::jet::SlaterSlogdetJetOutput> dets_b;
  eval_spin_jets(0, na, ref_.cart_to_mo_alpha, ref_.uniq_occ_alpha, dets_a);
  eval_spin_jets(na, nb, ref_.cart_to_mo_beta, ref_.uniq_occ_beta, dets_b);

  std::vector<core::jet::SlaterSlogdetJetOutput> full_dets(ref_.n_det);
  for (std::size_t d = 0; d < ref_.n_det; ++d) {
    const auto& da = dets_a[static_cast<std::size_t>(ref_.det_alpha_map[d])];
    const auto& db = dets_b[static_cast<std::size_t>(ref_.det_beta_map[d])];
    full_dets[d].sign = ref_.ci_signs[d] * da.sign * db.sign;
    if (full_dets[d].sign == 0.0 || !std::isfinite(da.logabsdet) || !std::isfinite(db.logabsdet)) {
      full_dets[d].sign = 0.0;
      full_dets[d].logabsdet = kNegInf;
      full_dets[d].lap = 0.0;
      full_dets[d].grad.resize({D}, true);
    } else {
      full_dets[d].logabsdet = da.logabsdet + db.logabsdet;
      full_dets[d].lap = da.lap + db.lap;
      full_dets[d].grad.resize({D}, false);
      for (std::size_t k = 0; k < D; ++k) {
        full_dets[d].grad[k] = da.grad[k] + db.grad[k];
      }
    }
  }

  core::jet::SlaterSlogdetJetOutput combined;
  core::jet::logdet_matmul_jet(full_dets.data(), ref_.n_det, ref_.abs_ci.data(), combined);

  JetEvalResult out;
  if (combined.sign == 0.0 || !std::isfinite(combined.logabsdet)) {
    out.psi = PsiVal{0.0, kNegInf, false};
    out.lap_log_abs = 0.0;
    if (grad_log_abs_out != nullptr) {
      std::memset(grad_log_abs_out, 0, D * sizeof(double));
    }
    return out;
  }

  out.psi = PsiVal{combined.sign, combined.logabsdet + ref_.log_norm_const, false};
  out.lap_log_abs = combined.lap;
  if (grad_log_abs_out != nullptr) {
    std::memcpy(grad_log_abs_out, combined.grad.data(), D * sizeof(double));
  }
  return out;
}

// =============================================================================
// 3. Point-Group Symmetry Constraints & Basis-Anchored Excited-State VMC
// =============================================================================

namespace {

std::array<double, 3> normalize_vec3_pg(const std::array<double, 3>& v, const char* label) {
  const double nrm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  if (!std::isfinite(nrm) || nrm <= 1.0e-12) {
    throw std::invalid_argument(std::string(label) + ": axis vector must be finite and non-zero");
  }
  return {v[0] / nrm, v[1] / nrm, v[2] / nrm};
}

std::array<double, 9> mirror_mat3_pg(const std::array<double, 3>& axis_in) {
  const auto u = normalize_vec3_pg(axis_in, "PointGroupOpSpec::mirror");
  return {
      1.0 - 2.0 * u[0] * u[0], -2.0 * u[0] * u[1],      -2.0 * u[0] * u[2],
      -2.0 * u[1] * u[0],      1.0 - 2.0 * u[1] * u[1], -2.0 * u[1] * u[2],
      -2.0 * u[2] * u[0],      -2.0 * u[2] * u[1],      1.0 - 2.0 * u[2] * u[2],
  };
}

std::array<double, 9> rodrigues_mat3_pg(const std::array<double, 3>& axis_in, double theta) {
  if (!std::isfinite(theta)) {
    throw std::invalid_argument("PointGroupOpSpec::rotation: angle must be finite");
  }
  const auto u = normalize_vec3_pg(axis_in, "PointGroupOpSpec::rotation");
  const double c = std::cos(theta);
  const double s = std::sin(theta);
  const double omc = 1.0 - c;
  const double ux = u[0], uy = u[1], uz = u[2];
  return {
      c + omc * ux * ux,      omc * ux * uy - s * uz, omc * ux * uz + s * uy,
      omc * uy * ux + s * uz, c + omc * uy * uy,      omc * uy * uz - s * ux,
      omc * uz * ux - s * uy, omc * uz * uy + s * ux, c + omc * uz * uz,
  };
}

std::array<double, 9> matmul3_pg(const std::array<double, 9>& A, const std::array<double, 9>& B) noexcept {
  std::array<double, 9> C{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C[3 * i + j] = A[3 * i + 0] * B[0 * 3 + j] +
                     A[3 * i + 1] * B[1 * 3 + j] +
                     A[3 * i + 2] * B[2 * 3 + j];
    }
  }
  return C;
}

void transform_walker_coords_pg(const double* r_in,
                                std::size_t ne,
                                const std::array<double, 9>& R_mat,
                                const std::array<double, 3>& orig,
                                double* r_out) noexcept {
  for (std::size_t i = 0; i < ne; ++i) {
    const double dx = r_in[3 * i + 0] - orig[0];
    const double dy = r_in[3 * i + 1] - orig[1];
    const double dz = r_in[3 * i + 2] - orig[2];
    r_out[3 * i + 0] = orig[0] + R_mat[0] * dx + R_mat[1] * dy + R_mat[2] * dz;
    r_out[3 * i + 1] = orig[1] + R_mat[3] * dx + R_mat[4] * dy + R_mat[5] * dz;
    r_out[3 * i + 2] = orig[2] + R_mat[6] * dx + R_mat[7] * dy + R_mat[8] * dz;
  }
}

bool passes_nuclear_op_pg(const SystemSpec& sys,
                          const std::array<double, 9>& R_mat,
                          const std::array<double, 3>& orig,
                          double tol,
                          double* worst_err_out = nullptr) {
  const std::size_t na = sys.atoms.size();
  if (na == 0) {
    if (worst_err_out != nullptr) *worst_err_out = 0.0;
    return true;
  }
  const double q_tol = std::max(1.0e-6, tol);
  std::vector<bool> matched(na, false);
  double worst = 0.0;
  for (std::size_t i = 0; i < na; ++i) {
    const auto& ai = sys.atoms[i];
    const double dx = ai.coords[0] - orig[0];
    const double dy = ai.coords[1] - orig[1];
    const double dz = ai.coords[2] - orig[2];
    const double tx = orig[0] + R_mat[0] * dx + R_mat[1] * dy + R_mat[2] * dz;
    const double ty = orig[1] + R_mat[3] * dx + R_mat[4] * dy + R_mat[5] * dz;
    const double tz = orig[2] + R_mat[6] * dx + R_mat[7] * dy + R_mat[8] * dz;

    double best_d = kPosInf;
    std::size_t best_j = na;
    for (std::size_t j = 0; j < na; ++j) {
      if (std::abs(ai.charge - sys.atoms[j].charge) > q_tol) continue;
      const double ex = tx - sys.atoms[j].coords[0];
      const double ey = ty - sys.atoms[j].coords[1];
      const double ez = tz - sys.atoms[j].coords[2];
      const double d = std::sqrt(ex * ex + ey * ey + ez * ez);
      if (d < best_d) {
        best_d = d;
        best_j = j;
      }
    }
    if (best_j >= na || !std::isfinite(best_d) || best_d > tol || matched[best_j]) {
      if (worst_err_out != nullptr) *worst_err_out = best_d;
      return false;
    }
    matched[best_j] = true;
    worst = std::max(worst, best_d);
  }
  if (worst_err_out != nullptr) *worst_err_out = worst;
  return true;
}

std::vector<std::array<double, 3>> deduplicate_unit_dirs_pg(
    const std::vector<std::array<double, 3>>& cands, double tol = 1.0e-5) {
  std::vector<std::array<double, 3>> uniq;
  for (const auto& c : cands) {
    const double nrm = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
    if (!std::isfinite(nrm) || nrm <= 1.0e-10) continue;
    std::array<double, 3> u{c[0] / nrm, c[1] / nrm, c[2] / nrm};
    for (int a = 0; a < 3; ++a) {
      if (std::abs(u[a]) > 1.0e-6) {
        if (u[a] < 0.0) u = {-u[0], -u[1], -u[2]};
        break;
      }
    }
    bool dup = false;
    for (const auto& p : uniq) {
      const double dot = std::abs(u[0] * p[0] + u[1] * p[1] + u[2] * p[2]);
      if (dot > 1.0 - tol) {
        dup = true;
        break;
      }
    }
    if (!dup) uniq.push_back(u);
  }
  return uniq;
}

int cartesian_axis_index_pg(const std::array<double, 3>& u, double tol = 1.0e-6) noexcept {
  for (int a = 0; a < 3; ++a) {
    if (std::abs(std::abs(u[a]) - 1.0) < tol) return a;
  }
  return -1;
}

std::vector<std::array<double, 3>> collect_candidate_dirs_pg(const SystemSpec& sys,
                                                             const std::array<double, 3>& orig) {
  std::vector<std::array<double, 3>> cands = {
      {1.0, 0.0, 0.0},
      {0.0, 1.0, 0.0},
      {0.0, 0.0, 1.0},
  };
  const std::size_t na = sys.atoms.size();
  if (na > 0) {
    core::Tensor<double> cov({3, 3}, true);
    for (const auto& a : sys.atoms) {
      const double r[3] = {a.coords[0] - orig[0], a.coords[1] - orig[1], a.coords[2] - orig[2]};
      cands.push_back({r[0], r[1], r[2]});
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          cov(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) += a.charge * r[i] * r[j];
        }
      }
    }
    std::vector<double> evals(3, 0.0);
    core::Tensor<double> evecs({3, 3}, false);
    bool cov_finite = true;
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        if (!std::isfinite(cov(i, j))) cov_finite = false;
      }
    }
    if (!cov_finite ||
        core::linalg::eigh_symmetric(cov.matrix_view(), evals.data(), evecs.matrix_view()) != 0 ||
        !std::isfinite(evals[0]) || !std::isfinite(evals[1]) || !std::isfinite(evals[2])) {
      throw std::runtime_error("candidate_axes_pg: eigh_symmetric failed");
    }
    for (std::size_t k = 0; k < 3; ++k) {
      cands.push_back({evecs(0, k), evecs(1, k), evecs(2, k)});
    }
    for (std::size_t i = 0; i < na; ++i) {
      for (std::size_t j = i + 1; j < na; ++j) {
        const auto& ai = sys.atoms[i];
        const auto& aj = sys.atoms[j];
        cands.push_back({ai.coords[0] - aj.coords[0],
                         ai.coords[1] - aj.coords[1],
                         ai.coords[2] - aj.coords[2]});
        const double ri[3] = {ai.coords[0] - orig[0], ai.coords[1] - orig[1], ai.coords[2] - orig[2]};
        const double rj[3] = {aj.coords[0] - orig[0], aj.coords[1] - orig[1], aj.coords[2] - orig[2]};
        cands.push_back({ri[0] + rj[0], ri[1] + rj[1], ri[2] + rj[2]});
        cands.push_back({ri[1] * rj[2] - ri[2] * rj[1],
                         ri[2] * rj[0] - ri[0] * rj[2],
                         ri[0] * rj[1] - ri[1] * rj[0]});
      }
    }
  }
  return deduplicate_unit_dirs_pg(cands);
}

std::string strip_state_spin_prefix_pg(std::string s) {
  std::string up;
  for (char c : s) {
    if (!std::isspace(static_cast<unsigned char>(c)) && c != '_') {
      up.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
    }
  }
  // Strip optional spectroscopic prefixes like "S1", "X1", "A1", "B'1", "1", "2", "3":
  // e.g. "B1DG" -> if ends with DG/DU/SG+/SG-/SU+/SU-/PG/PU; or leading digits:
  for (const char* lin_sfx : {"SG+", "SG-", "SU+", "SU-", "DG", "DU", "PG", "PU"}) {
    const std::string sfx(lin_sfx);
    if (up.size() > sfx.size() && up.compare(up.size() - sfx.size(), sfx.size(), sfx) == 0) {
      return sfx;
    }
  }
  while (!up.empty() && std::isdigit(static_cast<unsigned char>(up.front()))) {
    up.erase(up.begin());
  }
  return up;
}

void robust_clip_symm_ratios_pg(std::vector<double>& o_eff,
                                const std::vector<std::uint8_t>& fin_mask,
                                double clip_scale,
                                bool clip_from_median) {
  if (clip_scale <= 0.0 || o_eff.empty()) return;
  const std::size_t n = o_eff.size();
  if (clip_from_median) {
    std::vector<double> safe(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) safe[i] = fin_mask[i] ? o_eff[i] : 0.0;
    const double center = exact_quantile(safe, 0.5);
    std::vector<double> abs_dev(n, 0.0);
    double tv = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      abs_dev[i] = std::abs(safe[i] - center);
      tv += abs_dev[i];
    }
    tv /= static_cast<double>(n);
    const double p95 = exact_quantile(abs_dev, 0.95);
    const double width = (p95 > 0.0) ? std::min(tv, 2.0 * p95) : tv;
    const double lo = center - clip_scale * width;
    const double hi = center + clip_scale * width;
    for (std::size_t i = 0; i < n; ++i) o_eff[i] = std::clamp(o_eff[i], lo, hi);
  } else {
    double sum = 0.0;
    std::size_t n_fin = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (fin_mask[i]) {
        sum += o_eff[i];
        ++n_fin;
      }
    }
    const double denom = static_cast<double>(std::max<std::size_t>(n_fin, 1));
    const double center = sum / denom;
    double width = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      if (fin_mask[i]) width += std::abs(o_eff[i] - center);
    }
    width /= denom;
    const double lo = center - clip_scale * width;
    const double hi = center + clip_scale * width;
    for (std::size_t i = 0; i < n; ++i) o_eff[i] = std::clamp(o_eff[i], lo, hi);
  }
}

void resolve_effective_symm_weights_pg(const std::vector<double>& symm_mean,
                                       const std::vector<double>& targets,
                                       const std::vector<double>& base_wm,
                                       const std::vector<double>& base_wv,
                                       bool equalize_residuals,
                                       std::vector<double>& wm_out,
                                       std::vector<double>& wv_out) {
  const std::size_t n_ops = symm_mean.size();
  wm_out = base_wm;
  wv_out = base_wv;
  if (!equalize_residuals || n_ops == 0) return;
  double max_res = 0.0;
  for (std::size_t g = 0; g < n_ops; ++g) {
    max_res = std::max(max_res, std::abs(symm_mean[g] - targets[g]));
  }
  if (max_res <= 1.0e-12) return;
  for (std::size_t g = 0; g < n_ops; ++g) {
    const double sc = std::abs(symm_mean[g] - targets[g]) / max_res;
    wm_out[g] *= sc;
    wv_out[g] *= sc;
  }
}

}  // namespace

std::array<double, 9> PointGroupOpSpec::orthogonal_matrix() const {
  switch (kind) {
    case PointGroupOpKind::kMirror:
      return mirror_mat3_pg(axis);
    case PointGroupOpKind::kInversion:
      return {-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0};
    case PointGroupOpKind::kRotation:
      return rodrigues_mat3_pg(axis, angle);
    case PointGroupOpKind::kImproperRotation:
      return matmul3_pg(mirror_mat3_pg(axis), rodrigues_mat3_pg(axis, angle));
    case PointGroupOpKind::kMatrix: {
      double err_sq = 0.0;
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          const double dot = matrix[3 * i + 0] * matrix[3 * j + 0] +
                             matrix[3 * i + 1] * matrix[3 * j + 1] +
                             matrix[3 * i + 2] * matrix[3 * j + 2];
          const double diff = dot - ((i == j) ? 1.0 : 0.0);
          err_sq += diff * diff;
        }
      }
      if (!std::isfinite(err_sq) || std::sqrt(err_sq) > 1.0e-4) {
        throw std::invalid_argument("PointGroupOpSpec::orthogonal_matrix: matrix is not orthogonal");
      }
      return matrix;
    }
  }
  return {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
}

std::array<double, 3> PointGroupOpSpec::resolved_origin(
    const std::array<double, 3>& default_origin) const noexcept {
  return origin.has_value() ? *origin : default_origin;
}

PointGroupOpSpec PointGroupOpSpec::mirror(int axis_idx,
                                          double target,
                                          std::string name,
                                          double weight,
                                          double var_weight) {
  if (axis_idx < 0 || axis_idx > 2) {
    throw std::invalid_argument("PointGroupOpSpec::mirror: axis_idx must be 0, 1, or 2");
  }
  std::array<double, 3> ax{0.0, 0.0, 0.0};
  ax[static_cast<std::size_t>(axis_idx)] = 1.0;
  constexpr const char* kNames[3] = {"mirror_x", "mirror_y", "mirror_z"};
  if (name.empty()) name = kNames[axis_idx];
  return mirror_vec(ax, target, std::move(name), weight, var_weight);
}

PointGroupOpSpec PointGroupOpSpec::mirror_vec(const std::array<double, 3>& axis_vec,
                                              double target,
                                              std::string name,
                                              double weight,
                                              double var_weight) {
  PointGroupOpSpec op;
  op.kind = PointGroupOpKind::kMirror;
  op.target = target;
  op.axis = normalize_vec3_pg(axis_vec, "PointGroupOpSpec::mirror_vec");
  op.name = name.empty() ? "mirror_vec" : std::move(name);
  op.weight = weight;
  op.var_weight = var_weight;
  return op;
}

PointGroupOpSpec PointGroupOpSpec::inversion(double target,
                                             std::string name,
                                             double weight,
                                             double var_weight) {
  PointGroupOpSpec op;
  op.kind = PointGroupOpKind::kInversion;
  op.target = target;
  op.name = name.empty() ? "inversion" : std::move(name);
  op.weight = weight;
  op.var_weight = var_weight;
  return op;
}

PointGroupOpSpec PointGroupOpSpec::rotation(int axis_idx,
                                            double angle_rad,
                                            double target,
                                            std::string name,
                                            double weight,
                                            double var_weight) {
  if (axis_idx < 0 || axis_idx > 2) {
    throw std::invalid_argument("PointGroupOpSpec::rotation: axis_idx must be 0, 1, or 2");
  }
  std::array<double, 3> ax{0.0, 0.0, 0.0};
  ax[static_cast<std::size_t>(axis_idx)] = 1.0;
  if (name.empty()) {
    constexpr const char* kAx[3] = {"x", "y", "z"};
    const int deg = static_cast<int>(std::llround(angle_rad * 180.0 / kPi));
    name = std::string("rot_") + kAx[axis_idx] + "_" + std::to_string(deg) + "deg";
  }
  return rotation_vec(ax, angle_rad, target, std::move(name), weight, var_weight);
}

PointGroupOpSpec PointGroupOpSpec::rotation_vec(const std::array<double, 3>& axis_vec,
                                                double angle_rad,
                                                double target,
                                                std::string name,
                                                double weight,
                                                double var_weight) {
  PointGroupOpSpec op;
  op.kind = PointGroupOpKind::kRotation;
  op.target = target;
  op.axis = normalize_vec3_pg(axis_vec, "PointGroupOpSpec::rotation_vec");
  op.angle = angle_rad;
  if (name.empty()) {
    const int deg = static_cast<int>(std::llround(angle_rad * 180.0 / kPi));
    name = "rot_vec_" + std::to_string(deg) + "deg";
  } else {
    op.name = std::move(name);
  }
  if (op.name.empty()) op.name = std::move(name);
  op.weight = weight;
  op.var_weight = var_weight;
  return op;
}

PointGroupOpSpec PointGroupOpSpec::improper_rotation_vec(const std::array<double, 3>& axis_vec,
                                                         double angle_rad,
                                                         double target,
                                                         std::string name,
                                                         double weight,
                                                         double var_weight) {
  PointGroupOpSpec op;
  op.kind = PointGroupOpKind::kImproperRotation;
  op.target = target;
  op.axis = normalize_vec3_pg(axis_vec, "PointGroupOpSpec::improper_rotation_vec");
  op.angle = angle_rad;
  op.name = name.empty() ? "srot_vec" : std::move(name);
  op.weight = weight;
  op.var_weight = var_weight;
  return op;
}

std::vector<double> PointGroupSymmetryConfig::resolved_mean_weights() const {
  const std::size_t n = ops.size();
  std::vector<double> out(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double base = (i < per_op_omega_symm.size()) ? per_op_omega_symm[i] : omega_symm;
    if (!std::isfinite(base) || base < 0.0 || !std::isfinite(ops[i].weight) || ops[i].weight < 0.0) {
      throw std::invalid_argument("PointGroupSymmetryConfig: negative or non-finite omega_symm weight");
    }
    out[i] = base * ops[i].weight;
  }
  return out;
}

std::vector<double> PointGroupSymmetryConfig::resolved_var_weights() const {
  const std::size_t n = ops.size();
  std::vector<double> out(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double base = (i < per_op_omega_symm_var.size()) ? per_op_omega_symm_var[i] : omega_symm_var;
    if (!std::isfinite(base) || base < 0.0 || !std::isfinite(ops[i].var_weight) ||
        ops[i].var_weight < 0.0) {
      throw std::invalid_argument("PointGroupSymmetryConfig: negative or non-finite omega_symm_var weight");
    }
    out[i] = base * ops[i].var_weight;
  }
  return out;
}

std::array<double, 3> nuclear_center_of_charge(const SystemSpec& sys) noexcept {
  if (sys.atoms.empty()) return {0.0, 0.0, 0.0};
  double sx = 0.0, sy = 0.0, sz = 0.0, sq = 0.0;
  for (const auto& a : sys.atoms) {
    const double w = (a.charge > 0.0) ? a.charge : 1.0;
    sx += w * a.coords[0];
    sy += w * a.coords[1];
    sz += w * a.coords[2];
    sq += w;
  }
  if (sq <= 0.0) return {0.0, 0.0, 0.0};
  return {sx / sq, sy / sq, sz / sq};
}

std::vector<double> verify_nuclear_invariance(const SystemSpec& sys,
                                              const PointGroupSymmetryConfig& cfg,
                                              double tol) {
  std::vector<double> errs(cfg.ops.size(), 0.0);
  for (std::size_t g = 0; g < cfg.ops.size(); ++g) {
    const auto& op = cfg.ops[g];
    const auto R_mat = op.orthogonal_matrix();
    const auto orig = op.resolved_origin(cfg.origin);
    double worst = 0.0;
    if (!passes_nuclear_op_pg(sys, R_mat, orig, tol, &worst)) {
      throw std::invalid_argument(
          "verify_nuclear_invariance FAILED for op '" + op.name + "' (max error = " +
          std::to_string(worst) + " Bohr)");
    }
    errs[g] = worst;
  }
  return errs;
}

PointGroupSymmetryConfig build_c2v_symmetry(const SystemSpec& sys,
                                            const std::string& irrep,
                                            double omega_symm,
                                            double omega_symm_var,
                                            bool equalize_residuals,
                                            double tol) {
  const std::string key = strip_state_spin_prefix_pg(irrep);
  double c_c2 = 1.0, c_s1 = 1.0, c_s2 = 1.0;
  if (key == "A1") {
    c_c2 = +1.0; c_s1 = +1.0; c_s2 = +1.0;
  } else if (key == "A2") {
    c_c2 = +1.0; c_s1 = -1.0; c_s2 = -1.0;
  } else if (key == "B1") {
    c_c2 = -1.0; c_s1 = +1.0; c_s2 = -1.0;
  } else if (key == "B2") {
    c_c2 = -1.0; c_s1 = -1.0; c_s2 = +1.0;
  } else {
    throw std::invalid_argument("build_c2v_symmetry: unknown C2v irrep '" + irrep + "'");
  }

  const auto orig = nuclear_center_of_charge(sys);
  const auto cands = collect_candidate_dirs_pg(sys, orig);

  std::vector<std::array<double, 3>> valid_c2;
  for (const auto& u : cands) {
    if (passes_nuclear_op_pg(sys, rodrigues_mat3_pg(u, kPi), orig, tol)) {
      valid_c2.push_back(u);
    }
  }
  std::sort(valid_c2.begin(), valid_c2.end(), [](const auto& a, const auto& b) {
    const int ca = cartesian_axis_index_pg(a);
    const int cb = cartesian_axis_index_pg(b);
    if ((ca >= 0) != (cb >= 0)) return ca >= 0;
    return ca > cb;  // Prefer z (2) over y (1) over x (0)
  });

  for (const auto& c2_u : valid_c2) {
    std::vector<std::array<double, 3>> perp_mirrors;
    for (const auto& n : cands) {
      const double dot = std::abs(n[0] * c2_u[0] + n[1] * c2_u[1] + n[2] * c2_u[2]);
      if (dot < 1.0e-4 && passes_nuclear_op_pg(sys, mirror_mat3_pg(n), orig, tol)) {
        perp_mirrors.push_back(n);
      }
    }
    for (std::size_t i = 0; i < perp_mirrors.size(); ++i) {
      for (std::size_t j = i + 1; j < perp_mirrors.size(); ++j) {
        const double d12 = std::abs(perp_mirrors[i][0] * perp_mirrors[j][0] +
                                    perp_mirrors[i][1] * perp_mirrors[j][1] +
                                    perp_mirrors[i][2] * perp_mirrors[j][2]);
        if (d12 < 1.0e-4) {
          // Order (n1, n2) consistently: for C2 along z, sigma_v(xz) has normal y (1) and sigma_v'(yz) has normal x (0);
          // in PySCF/Mulliken convention for planar C2v (e.g. H2O in yz plane, x perpendicular to molecular plane):
          // B1 is antisymmetric wrt molecular plane (normal along out-of-plane axis -> fewer atoms off plane -> sigma_v(xz) normal = y has atoms off plane, normal = x has all atoms in plane).
          // Specifically, in standard C2v Mulliken convention: sigma_v(xz) is perpendicular to y (normal = y) if molecule lies in yz!
          // Wait: in Mulliken convention for H2O in yz plane: x is perpendicular to molecular plane, so sigma_v(xz) has normal y, sigma_v(yz) [molecular plane] has normal x:
          //   B1 transforms like x: C2(z)=-1, sigma_v(xz)[y -> -y] = +1, sigma_v(yz)[x -> -x] = -1!
          // That means `n1` (`c_s1 = +1` for B1) is the IN-PLANE mirror normal (larger atomic spread `max|rel . n|`),
          // and `n2` (`c_s2 = -1` for B1) is the MOLECULAR-PLANE normal (smaller `max|rel . n|`, i.e., `x` when H2O is in `yz`)!
          auto spread = [&](const std::array<double, 3>& n) {
            double mx = 0.0;
            for (const auto& a : sys.atoms) {
              const double proj = (a.coords[0] - orig[0]) * n[0] +
                                  (a.coords[1] - orig[1]) * n[1] +
                                  (a.coords[2] - orig[2]) * n[2];
              mx = std::max(mx, std::abs(proj));
            }
            return mx;
          };
          auto n1 = perp_mirrors[i];
          auto n2 = perp_mirrors[j];
          if (spread(n1) + 1.0e-6 < spread(n2)) {
            std::swap(n1, n2);
          } else if (std::abs(spread(n1) - spread(n2)) <= 1.0e-6 &&
                     cartesian_axis_index_pg(n1) < cartesian_axis_index_pg(n2)) {
            std::swap(n1, n2);
          }

          PointGroupSymmetryConfig cfg;
          cfg.origin = orig;
          cfg.omega_symm = omega_symm;
          cfg.omega_symm_var = omega_symm_var;
          cfg.equalize_residuals = equalize_residuals;
          cfg.point_group = "C2v";
          cfg.irrep = key;
          cfg.ops = {
              PointGroupOpSpec::rotation_vec(c2_u, kPi, c_c2, "C2"),
              PointGroupOpSpec::mirror_vec(n1, c_s1, "sigma_v1"),
              PointGroupOpSpec::mirror_vec(n2, c_s2, "sigma_v2"),
          };
          verify_nuclear_invariance(sys, cfg, tol);
          return cfg;
        }
      }
    }
  }
  throw std::invalid_argument("build_c2v_symmetry: could not detect valid C2v frame for molecule");
}

PointGroupSymmetryConfig build_d2h_symmetry(const SystemSpec& sys,
                                            const std::string& irrep,
                                            double omega_symm,
                                            double omega_symm_var,
                                            bool equalize_residuals,
                                            double tol) {
  const std::string key = strip_state_spin_prefix_pg(irrep);
  const auto orig = nuclear_center_of_charge(sys);
  if (!passes_nuclear_op_pg(sys, PointGroupOpSpec::inversion(1.0).orthogonal_matrix(), orig, tol)) {
    throw std::invalid_argument("build_d2h_symmetry: molecule does not possess inversion symmetry");
  }
  const auto cands = collect_candidate_dirs_pg(sys, orig);

  // Detect linear cylindrical axis (`C4(pi/2)` invariance) if present (e.g. C2, N2):
  std::optional<std::array<double, 3>> cyl_axis;
  for (const auto& u : cands) {
    if (passes_nuclear_op_pg(sys, rodrigues_mat3_pg(u, 0.5 * kPi), orig, tol)) {
      cyl_axis = u;
      break;
    }
  }

  // Handle linear D_inf_h irreps (`SG+`, `SG-`, `SU+`, `SU-`, `DG`, `DU`, `PG`, `PU`):
  if (key == "SG+" || key == "SG-" || key == "SU+" || key == "SU-" ||
      key == "DG" || key == "DU" || key == "PG" || key == "PU") {
    if (!cyl_axis.has_value()) {
      throw std::invalid_argument("build_d2h_symmetry: linear irrep '" + irrep + "' requires cylindrical axis");
    }
    const auto ez = *cyl_axis;
    // Build orthonormal `(ex, ey)` perpendicular to `ez`
    std::array<double, 3> ref{1.0, 0.0, 0.0};
    if (std::abs(ez[0]) > 0.9) ref = {0.0, 1.0, 0.0};
    const double proj = ref[0] * ez[0] + ref[1] * ez[1] + ref[2] * ez[2];
    const auto ex = normalize_vec3_pg({ref[0] - proj * ez[0], ref[1] - proj * ez[1], ref[2] - proj * ez[2]}, "d_inf_h_ex");
    const std::array<double, 3> ey{
        ez[1] * ex[2] - ez[2] * ex[1],
        ez[2] * ex[0] - ez[0] * ex[2],
        ez[0] * ex[1] - ez[1] * ex[0],
    };

    const double c_inv = (key.find('G') != std::string::npos) ? +1.0 : -1.0;
    PointGroupSymmetryConfig cfg;
    cfg.origin = orig;
    cfg.omega_symm = omega_symm;
    cfg.omega_symm_var = omega_symm_var;
    cfg.equalize_residuals = equalize_residuals;
    cfg.point_group = "D_inf_h";
    cfg.irrep = key;
    cfg.ops.push_back(PointGroupOpSpec::inversion(c_inv, "inversion"));
    cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ez, c_inv * ((key == "PG" || key == "PU") ? -1.0 : +1.0), "sigma_h"));
    if (key == "SG+" || key == "SU+") {
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ex, +1.0, "sigma_v1"));
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ey, +1.0, "sigma_v2"));
      cfg.ops.push_back(PointGroupOpSpec::rotation_vec(ez, 0.5 * kPi, +1.0, "C4_z"));
    } else if (key == "SG-" || key == "SU-") {
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ex, -1.0, "sigma_v1"));
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ey, -1.0, "sigma_v2"));
      cfg.ops.push_back(PointGroupOpSpec::rotation_vec(ez, 0.5 * kPi, +1.0, "C4_z"));
    } else if (key == "DG" || key == "DU") {
      // Real `x^2 - y^2` component of Delta: even under sigma_xz/sigma_yz, ODD (-1) under C4(90 deg)!
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ex, +1.0, "sigma_v1"));
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ey, +1.0, "sigma_v2"));
      cfg.ops.push_back(PointGroupOpSpec::rotation_vec(ez, 0.5 * kPi, -1.0, "C4_z"));
      // Fix sigma_h character for Delta_u (-1 under inversion, +1 under C2_z => sigma_h = inv * C2_z = -1):
      cfg.ops[1] = PointGroupOpSpec::mirror_vec(ez, c_inv, "sigma_h");
    } else {
      // Real `Pi_x` component: C2_z = -1, sigma_xz (normal ey) = +1, sigma_yz (normal ex) = -1, sigma_h = -c_inv
      cfg.ops[1] = PointGroupOpSpec::mirror_vec(ez, -c_inv, "sigma_h");
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ey, +1.0, "sigma_xz"));
      cfg.ops.push_back(PointGroupOpSpec::mirror_vec(ex, -1.0, "sigma_yz"));
      cfg.ops.push_back(PointGroupOpSpec::rotation_vec(ez, kPi, -1.0, "C2_z"));
    }
    verify_nuclear_invariance(sys, cfg, tol);
    return cfg;
  }

  // Standard 3D `D2h` irreps (`AG, B1G, B2G, B3G, AU, B1U, B2U, B3U`) along Cartesian/principal axes `(x, y, z)`:
  struct D2hChars { double inv, sx, sy, sz; };
  std::map<std::string, D2hChars> table = {
      {"AG",  {+1.0, +1.0, +1.0, +1.0}},
      {"B1G", {+1.0, -1.0, -1.0, +1.0}},
      {"B2G", {+1.0, -1.0, +1.0, -1.0}},
      {"B3G", {+1.0, +1.0, -1.0, -1.0}},
      {"AU",  {-1.0, -1.0, -1.0, -1.0}},
      {"B1U", {-1.0, +1.0, +1.0, -1.0}},
      {"B2U", {-1.0, +1.0, -1.0, +1.0}},
      {"B3U", {-1.0, -1.0, +1.0, +1.0}},
  };
  auto it = table.find(key);
  if (it == table.end()) {
    throw std::invalid_argument("build_d2h_symmetry: unknown D2h/D_inf_h irrep '" + irrep + "'");
  }

  std::vector<std::array<double, 3>> mirrors;
  for (const auto& n : cands) {
    if (passes_nuclear_op_pg(sys, mirror_mat3_pg(n), orig, tol)) mirrors.push_back(n);
  }
  for (std::size_t i = 0; i < mirrors.size(); ++i) {
    for (std::size_t j = i + 1; j < mirrors.size(); ++j) {
      if (std::abs(mirrors[i][0] * mirrors[j][0] + mirrors[i][1] * mirrors[j][1] +
                   mirrors[i][2] * mirrors[j][2]) > 1.0e-4) continue;
      for (std::size_t k = j + 1; k < mirrors.size(); ++k) {
        if (std::abs(mirrors[i][0] * mirrors[k][0] + mirrors[i][1] * mirrors[k][1] +
                     mirrors[i][2] * mirrors[k][2]) > 1.0e-4) continue;
        if (std::abs(mirrors[j][0] * mirrors[k][0] + mirrors[j][1] * mirrors[k][1] +
                     mirrors[j][2] * mirrors[k][2]) > 1.0e-4) continue;
        std::array<std::array<double, 3>, 3> axes{mirrors[i], mirrors[j], mirrors[k]};
        std::sort(axes.begin(), axes.end(), [](const auto& a, const auto& b) {
          const int ca = cartesian_axis_index_pg(a);
          const int cb = cartesian_axis_index_pg(b);
          if (ca >= 0 && cb >= 0) return ca < cb;
          return ca > cb;
        });
        const auto ch = it->second;
        PointGroupSymmetryConfig cfg;
        cfg.origin = orig;
        cfg.omega_symm = omega_symm;
        cfg.omega_symm_var = omega_symm_var;
        cfg.equalize_residuals = equalize_residuals;
        cfg.point_group = "D2h";
        cfg.irrep = key;
        cfg.ops = {
            PointGroupOpSpec::inversion(ch.inv, "inversion"),
            PointGroupOpSpec::mirror_vec(axes[0], ch.sx, "sigma_yz"),
            PointGroupOpSpec::mirror_vec(axes[1], ch.sy, "sigma_xz"),
            PointGroupOpSpec::mirror_vec(axes[2], ch.sz, "sigma_xy"),
        };
        verify_nuclear_invariance(sys, cfg, tol);
        return cfg;
      }
    }
  }
  throw std::invalid_argument("build_d2h_symmetry: could not detect 3 orthogonal mirror planes");
}

PointGroupSymmetryConfig build_c3v_symmetry(const SystemSpec& sys,
                                            const std::string& irrep,
                                            double omega_symm,
                                            double omega_symm_var,
                                            bool equalize_residuals,
                                            double tol) {
  const std::string key = strip_state_spin_prefix_pg(irrep);
  double c_c3 = 1.0, c_sv = 1.0;
  if (key == "A1") {
    c_c3 = +1.0; c_sv = +1.0;
  } else if (key == "A2") {
    c_c3 = +1.0; c_sv = -1.0;
  } else {
    throw std::invalid_argument("build_c3v_symmetry: expected 1D C3v irrep 'A1' or 'A2', got '" + irrep + "'");
  }

  const auto orig = nuclear_center_of_charge(sys);
  auto cands = collect_candidate_dirs_pg(sys, orig);
  const std::size_t na = sys.atoms.size();
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t j = i + 1; j < na; ++j) {
      if (std::abs(sys.atoms[i].charge - sys.atoms[j].charge) > 1.0e-5) continue;
      for (std::size_t k = j + 1; k < na; ++k) {
        if (std::abs(sys.atoms[i].charge - sys.atoms[k].charge) > 1.0e-5) continue;
        const double u[3] = {sys.atoms[j].coords[0] - sys.atoms[i].coords[0],
                             sys.atoms[j].coords[1] - sys.atoms[i].coords[1],
                             sys.atoms[j].coords[2] - sys.atoms[i].coords[2]};
        const double v[3] = {sys.atoms[k].coords[0] - sys.atoms[i].coords[0],
                             sys.atoms[k].coords[1] - sys.atoms[i].coords[1],
                             sys.atoms[k].coords[2] - sys.atoms[i].coords[2]};
        cands.push_back({u[1] * v[2] - u[2] * v[1],
                         u[2] * v[0] - u[0] * v[2],
                         u[0] * v[1] - u[1] * v[0]});
      }
    }
  }
  cands = deduplicate_unit_dirs_pg(cands);

  for (const auto& c3_u : cands) {
    if (!passes_nuclear_op_pg(sys, rodrigues_mat3_pg(c3_u, 2.0 * kPi / 3.0), orig, tol)) continue;
    for (const auto& sv_n : cands) {
      const double dot = std::abs(sv_n[0] * c3_u[0] + sv_n[1] * c3_u[1] + sv_n[2] * c3_u[2]);
      if (dot < 1.0e-4 && passes_nuclear_op_pg(sys, mirror_mat3_pg(sv_n), orig, tol)) {
        PointGroupSymmetryConfig cfg;
        cfg.origin = orig;
        cfg.omega_symm = omega_symm;
        cfg.omega_symm_var = omega_symm_var;
        cfg.equalize_residuals = equalize_residuals;
        cfg.point_group = "C3v";
        cfg.irrep = key;
        cfg.ops = {
            PointGroupOpSpec::rotation_vec(c3_u, 2.0 * kPi / 3.0, c_c3, "C3"),
            PointGroupOpSpec::mirror_vec(sv_n, c_sv, "sigma_v"),
        };
        verify_nuclear_invariance(sys, cfg, tol);
        return cfg;
      }
    }
  }
  throw std::invalid_argument("build_c3v_symmetry: could not detect valid C3 axis and sigma_v plane");
}

PointGroupSymmetryConfig build_cs_symmetry(const SystemSpec& sys,
                                           const std::string& irrep,
                                           double omega_symm,
                                           double omega_symm_var,
                                           bool equalize_residuals,
                                           double tol) {
  std::string key = strip_state_spin_prefix_pg(irrep);
  double target = 1.0;
  if (key == "A'" || key == "AP") {
    target = +1.0;
    key = "A'";
  } else if (key == "A''" || key == "A\"" || key == "APP") {
    target = -1.0;
    key = "A''";
  } else {
    throw std::invalid_argument("build_cs_symmetry: expected \"A'\" or \"A''\", got '" + irrep + "'");
  }

  const auto orig = nuclear_center_of_charge(sys);
  const auto cands = collect_candidate_dirs_pg(sys, orig);
  std::vector<std::array<double, 3>> valid;
  for (const auto& n : cands) {
    if (passes_nuclear_op_pg(sys, mirror_mat3_pg(n), orig, tol)) valid.push_back(n);
  }
  if (valid.empty()) {
    throw std::invalid_argument("build_cs_symmetry: could not detect valid mirror plane");
  }
  auto spread = [&](const std::array<double, 3>& n) {
    double mx = 0.0;
    for (const auto& a : sys.atoms) {
      const double proj = (a.coords[0] - orig[0]) * n[0] +
                          (a.coords[1] - orig[1]) * n[1] +
                          (a.coords[2] - orig[2]) * n[2];
      mx = std::max(mx, std::abs(proj));
    }
    return mx;
  };
  std::sort(valid.begin(), valid.end(), [&](const auto& a, const auto& b) {
    const double sa = spread(a), sb = spread(b);
    if (std::abs(sa - sb) > 1.0e-6) return sa < sb;
    return (cartesian_axis_index_pg(a) >= 0) > (cartesian_axis_index_pg(b) >= 0);
  });

  PointGroupSymmetryConfig cfg;
  cfg.origin = orig;
  cfg.omega_symm = omega_symm;
  cfg.omega_symm_var = omega_symm_var;
  cfg.equalize_residuals = equalize_residuals;
  cfg.point_group = "Cs";
  cfg.irrep = key;
  cfg.ops = {PointGroupOpSpec::mirror_vec(valid.front(), target, "sigma_h")};
  verify_nuclear_invariance(sys, cfg, tol);
  return cfg;
}

PointGroupSymmetryReport evaluate_point_group_symmetry_diagnostics(
    const Wavefunction& wf,
    core::ConstMatrixView samples_n_x_d,
    const PointGroupSymmetryConfig& cfg,
    int n_blocks,
    core::ThreadArenaPool& pool) {
  PointGroupSymmetryReport rep;
  rep.point_group = cfg.point_group;
  rep.irrep = cfg.irrep;
  const std::size_t n = samples_n_x_d.rows();
  const std::size_t n_ops = cfg.n_ops();
  if (n == 0 || n_ops == 0) return rep;

  const std::size_t ne = wf.system().num_electrons();
  const std::size_t D = ne * 3;
  std::vector<double> s_base(n, 0.0);
  std::vector<double> la_base(n, kNegInf);

  core::parallel_for_walkers(
      n, 0ULL, 0x511ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(samples_n_x_d.row_ptr(m), ne, 3);
        const PsiVal pv = wf.eval_log_psi(r, arena);
        s_base[m] = pv.sign_or_phase;
        la_base[m] = pv.log_abs;
      },
      pool);

  const int blk_sz = std::max(1, static_cast<int>(n / static_cast<std::size_t>(std::max(n_blocks, 2))));
  for (std::size_t g = 0; g < n_ops; ++g) {
    const auto& op = cfg.ops[g];
    const auto R_mat = op.orthogonal_matrix();
    const auto orig = op.resolved_origin(cfg.origin);
    std::vector<double> o_vals(n, op.target);
    std::vector<double> s_o(n, (op.target >= 0.0) ? 1.0 : -1.0);
    std::vector<double> la_o(n, std::log(std::max(std::abs(op.target), 1.0e-30)));

    core::parallel_for_walkers(
        n, 0ULL, 0x522ULL + g,
        [&](std::size_t m, core::Arena& arena, core::PCG64&) {
          core::ArenaScope scope(arena);
          double* rg = arena.alloc<double>(D);
          transform_walker_coords_pg(samples_n_x_d.row_ptr(m), ne, R_mat, orig, rg);
          const PsiVal pg = wf.eval_log_psi(core::ConstMatrixView(rg, ne, 3), arena);
          const double lr = pg.log_abs - la_base[m];
          if (s_base[m] != 0.0 && pg.sign_or_phase != 0.0 && std::isfinite(lr)) {
            const double lr_c = (cfg.clip_log_ratio > 0.0)
                                    ? std::clamp(lr, -cfg.clip_log_ratio, cfg.clip_log_ratio)
                                    : std::clamp(lr, -80.0, 80.0);
            const double sgn = s_base[m] * pg.sign_or_phase;
            o_vals[m] = sgn * std::exp(lr_c);
            s_o[m] = sgn;
            la_o[m] = lr_c;
          }
        },
        pool);

    const EstimateWithError est = blocking_estimate_log_domain(s_o.data(), la_o.data(), n, blk_sz);
    double sum_o = 0.0;
    for (double v : o_vals) sum_o += v;
    const double mean_o = sum_o / static_cast<double>(n);
    double var_o = 0.0;
    double msd_o = 0.0;
    for (double v : o_vals) {
      const double dv = v - mean_o;
      const double dt = v - op.target;
      var_o += dv * dv;
      msd_o += dt * dt;
    }
    var_o /= static_cast<double>(n);
    msd_o /= static_cast<double>(n);

    PointGroupOpDiagnostic d;
    d.name = op.name;
    d.target = op.target;
    d.mean = mean_o;
    d.std_err = std::isfinite(est.std_err) ? est.std_err : std::sqrt(var_o / static_cast<double>(n));
    d.abs_err = std::abs(mean_o - op.target);
    d.variance = var_o;
    d.target_msd = msd_o;
    rep.max_abs_err = std::max(rep.max_abs_err, d.abs_err);
    rep.max_target_msd = std::max(rep.max_target_msd, d.target_msd);
    rep.ops.push_back(std::move(d));
  }
  return rep;
}

RydbergExtentStats evaluate_rydberg_extent_stats(const SystemSpec& sys,
                                                 core::ConstMatrixView samples_n_x_d) {
  RydbergExtentStats st;
  const std::size_t n = samples_n_x_d.rows();
  const std::size_t ne = sys.num_electrons();
  const std::size_t nd = static_cast<std::size_t>(sys.ndim);
  if (n == 0 || ne == 0 || samples_n_x_d.cols() < ne * nd) return st;

  const auto orig = nuclear_center_of_charge(sys);
  std::vector<double> sum_r2(n, 0.0);
  std::vector<double> r_max(n, 0.0);
  double mean_r2 = 0.0;
  double mean_rm = 0.0;

  for (std::size_t m = 0; m < n; ++m) {
    const double* row = samples_n_x_d.row_ptr(m);
    double sr2 = 0.0;
    double rmx = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      double d2 = 0.0;
      for (std::size_t a = 0; a < nd; ++a) {
        const double c = (a < 3) ? orig[a] : 0.0;
        const double diff = row[i * nd + a] - c;
        d2 += diff * diff;
      }
      sr2 += d2;
      rmx = std::max(rmx, std::sqrt(d2));
    }
    sum_r2[m] = sr2;
    r_max[m] = rmx;
    mean_r2 += sr2;
    mean_rm += rmx;
  }
  st.mean_sum_r2 = mean_r2 / static_cast<double>(n);
  st.mean_r_max = mean_rm / static_cast<double>(n);
  st.p95_r_max = exact_quantile(r_max, 0.95);

  // Blocking SE on `sum_r2` (positive observable):
  std::vector<double> s_pos(n, 1.0);
  std::vector<double> la_r2(n, kNegInf);
  for (std::size_t m = 0; m < n; ++m) {
    if (sum_r2[m] > 0.0) la_r2[m] = std::log(sum_r2[m]);
  }
  const EstimateWithError r2_est = blocking_estimate_log_domain(s_pos.data(), la_r2.data(), n);
  st.se_sum_r2 = std::isfinite(r2_est.std_err) ? r2_est.std_err : 0.0;
  return st;
}

void clamp_jastrow_params_host(Wavefunction& wf, double min_alpha) {
  const std::size_t np = wf.num_params();
  if (np == 0) return;
  bool any_jastrow = false;
  for (const auto& blk : wf.param_blocks()) {
    if (blk.name.rfind("jastrow", 0) == 0) {
      any_jastrow = true;
      break;
    }
  }
  if (!any_jastrow) return;
  std::vector<double> theta(np, 0.0);
  wf.get_params(theta.data());
  bool modified = false;
  for (const auto& blk : wf.param_blocks()) {
    if (blk.name.rfind("jastrow", 0) == 0) {
      for (std::size_t k = 0; k < blk.size; ++k) {
        double& v = theta[blk.offset + k];
        if (v < min_alpha) {
          v = min_alpha;
          modified = true;
        }
      }
    }
  }
  if (modified) wf.set_params(theta.data());
}

double pretrain_to_reference_wf(Wavefunction& wf,
                                const AnchorCache& target_cache,
                                std::uint64_t seed,
                                int iterations,
                                std::size_t batch_size,
                                double learning_rate,
                                core::ThreadArenaPool& pool,
                                double max_grad_norm) {
  const std::size_t n_cache = target_cache.signs.size();
  const std::size_t bsz = std::min(batch_size, n_cache);
  if (bsz == 0 || iterations <= 0) return 0.0;

  const std::size_t ne = wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(wf.system().ndim);
  const std::size_t D = ne * ndim;
  const std::size_t np = wf.num_params();

  // Initialize learnable `log_c` from initial median log-ratio on first `bsz` cached walkers
  std::vector<double> init_diffs;
  init_diffs.reserve(bsz);
  {
    core::Arena& a0 = pool.get(0);
    for (std::size_t m = 0; m < bsz; ++m) {
      core::ArenaScope scope(a0);
      core::ConstMatrixView r(target_cache.positions.data() + m * D, ne, ndim);
      const PsiVal pv = wf.eval_log_psi(r, a0);
      const double diff = pv.log_abs - target_cache.log_abs_phi[m];
      if (pv.sign_or_phase != 0.0 && std::isfinite(diff)) {
        init_diffs.push_back(diff);
      }
    }
  }
  double log_c = init_diffs.empty() ? 0.0 : exact_quantile(init_diffs, 0.5);
  if (!std::isfinite(log_c)) log_c = 0.0;

  std::vector<double> params(np, 0.0);
  if (np > 0) wf.get_params(params.data());

  // Adam state for `(params[0..np-1], log_c)`
  std::vector<double> adam_m(np + 1, 0.0);
  std::vector<double> adam_v(np + 1, 0.0);
  constexpr double kB1 = 0.9;
  constexpr double kB2 = 0.999;
  constexpr double kEps = 1.0e-8;
  const double asinh_1 = std::asinh(1.0);

  double b1_pow = 1.0;
  double b2_pow = 1.0;
  double last_fid = 0.0;
  core::PCG64 rng(seed, 0x9EFA11ULL);

  std::vector<std::size_t> batch_idx(bsz);
  std::vector<double> s_psi(bsz);
  std::vector<double> la_psi(bsz);
  core::Tensor<double> dtheta_mat({bsz, std::max<std::size_t>(np, 1)}, true);
  std::vector<double> grad_p(np, 0.0);

  for (int it = 0; it < iterations; ++it) {
    for (std::size_t m = 0; m < bsz; ++m) {
      batch_idx[m] = static_cast<std::size_t>(rng.bounded_u64(n_cache));
    }

    core::parallel_for_walkers(
        bsz, seed, static_cast<std::uint64_t>(it),
        [&](std::size_t m, core::Arena& arena, core::PCG64&) {
          const std::size_t idx = batch_idx[m];
          core::ConstMatrixView r(target_cache.positions.data() + idx * D, ne, ndim);
          double* dp = (np > 0) ? dtheta_mat.matrix_view().row_ptr(m) : nullptr;
          const PsiVal pv = wf.eval_param_grad(r, dp, nullptr, arena, nullptr);
          s_psi[m] = pv.sign_or_phase;
          la_psi[m] = pv.log_abs;
        },
        pool);

    std::size_t n_fin = 0;
    double shift = -1.0e30;
    std::vector<double> diff_la(bsz, 0.0);
    std::vector<bool> fin(bsz, false);
    for (std::size_t m = 0; m < bsz; ++m) {
      const std::size_t idx = batch_idx[m];
      const double d = la_psi[m] - target_cache.log_abs_phi[idx];
      if (s_psi[m] != 0.0 && target_cache.signs[idx] != 0.0 && std::isfinite(d)) {
        fin[m] = true;
        diff_la[m] = d;
        shift = std::max(shift, d);
        ++n_fin;
      }
    }

    std::vector<double> u(bsz, 0.0);
    double u_sum = 0.0;
    double u2_sum = 0.0;
    for (std::size_t m = 0; m < bsz; ++m) {
      if (fin[m]) {
        const double sm = s_psi[m] * target_cache.signs[batch_idx[m]];
        u[m] = sm * std::exp(std::clamp(diff_la[m] - shift, -80.0, 0.0));
        u_sum += u[m];
        u2_sum += u[m] * u[m];
      }
    }
    const double u_mean = u_sum / static_cast<double>(bsz);
    const double u2_mean = u2_sum / static_cast<double>(bsz);
    const double denom_cs = u2_mean + 1.0e-30;
    const double step_fid = (u_mean * u_mean) / denom_cs;

    const double inv_nfin = 1.0 / static_cast<double>(std::max<std::size_t>(n_fin, 1));
    std::vector<double> dl_dla(bsz, 0.0);
    double grad_log_c = 0.0;

    for (std::size_t m = 0; m < bsz; ++m) {
      if (!fin[m]) continue;
      const double sm = s_psi[m] * target_cache.signs[batch_idx[m]];
      const double d_sh = diff_la[m] - log_c;
      const auto [ae_val, ae_der] = asinh_exp_val_and_deriv(d_sh);
      const double ay = sm * ae_val;
      const double g_asinh = 2.0 * inv_nfin * (ay - asinh_1) * sm * ae_der;

      double g_fid = 0.0;
      const double z = diff_la[m] - shift;
      if (z > -80.0 && z <= 0.0) {
        const double dloss_du =
            -(u_mean / (static_cast<double>(bsz) * denom_cs * denom_cs)) *
            (denom_cs - u_mean * u[m]);
        g_fid = dloss_du * u[m];
      }
      dl_dla[m] = g_asinh + g_fid;
      grad_log_c -= g_asinh;
    }

    std::fill(grad_p.begin(), grad_p.end(), 0.0);
    if (np > 0) {
      for (std::size_t m = 0; m < bsz; ++m) {
        if (dl_dla[m] != 0.0) {
          core::linalg::axpy(np, dl_dla[m], dtheta_mat.matrix_view().row_ptr(m), grad_p.data());
        }
      }
    }

    bool all_fin = std::isfinite(step_fid) && std::isfinite(grad_log_c);
    double gnorm_sq = grad_log_c * grad_log_c;
    for (std::size_t i = 0; i < np; ++i) {
      if (!std::isfinite(grad_p[i])) {
        all_fin = false;
        break;
      }
      gnorm_sq += grad_p[i] * grad_p[i];
    }
    if (!all_fin) continue;  // NaN-safe rollback: skip corrupted batch

    if (max_grad_norm > 0.0) {
      const double gnorm = std::sqrt(gnorm_sq);
      if (gnorm > max_grad_norm) {
        const double sc = max_grad_norm / gnorm;
        for (double& g : grad_p) g *= sc;
        grad_log_c *= sc;
      }
    }

    last_fid = step_fid;
    b1_pow *= kB1;
    b2_pow *= kB2;
    const double inv_bc1 = 1.0 / (1.0 - b1_pow);
    const double inv_bc2 = 1.0 / (1.0 - b2_pow);
    for (std::size_t i = 0; i < np; ++i) {
      const double g = grad_p[i];
      adam_m[i] = kB1 * adam_m[i] + (1.0 - kB1) * g;
      adam_v[i] = kB2 * adam_v[i] + (1.0 - kB2) * (g * g);
      const double mh = adam_m[i] * inv_bc1;
      const double vh = adam_v[i] * inv_bc2;
      params[i] -= learning_rate * mh / (std::sqrt(vh) + kEps);
    }
    {
      adam_m[np] = kB1 * adam_m[np] + (1.0 - kB1) * grad_log_c;
      adam_v[np] = kB2 * adam_v[np] + (1.0 - kB2) * (grad_log_c * grad_log_c);
      const double mh = adam_m[np] * inv_bc1;
      const double vh = adam_v[np] * inv_bc2;
      log_c -= learning_rate * mh / (std::sqrt(vh) + kEps);
    }
    if (np > 0) {
      wf.set_params(params.data());
      clamp_jastrow_params_host(wf, 1.0e-2);
      wf.get_params(params.data());
    }
  }

  return last_fid;
}

BasisAnchorEvaluator::BasisAnchorEvaluator(RealLocalEnergyFn local_energy_fn,
                                           std::vector<AnchorSpec> anchors,
                                           BasisAnchoredLossConfig cfg)
    : local_energy_fn_(std::move(local_energy_fn)),
      anchors_(std::move(anchors)),
      cfg_(std::move(cfg)) {}

BasisAnchoredAuxData BasisAnchorEvaluator::evaluate(
    const Wavefunction& wf,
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
  const std::size_t k_anc = anchors_.size();
  const std::size_t n_symm = cfg_.symmetry_config.has_value() ? cfg_.symmetry_config->n_ops() : 0;
  const std::size_t P = wf.num_params();
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(wf.system().ndim);
  const std::size_t D = ne * ndim;

  BasisAnchoredAuxData aux;
  aux.fidelities.assign(k_anc, 0.0);
  aux.symm_mean.assign(n_symm, 0.0);
  aux.symm_err.assign(n_symm, 0.0);
  aux.symm_var.assign(n_symm, 0.0);
  aux.symm_target_msd.assign(n_symm, 0.0);
  if (B == 0) return aux;
  aux.local_energy.resize({B}, true);
  aux.local_fidelities.resize({B, k_anc}, true);
  aux.local_symm_ratios.resize({B, n_symm}, true);

  // 1. Evaluate `E_L` and `(s_psi, ln|psi|)` + `phi_j(R_n)` on main `|psi|^2` batch in parallel
  std::vector<double> s_psi_main(B, 0.0);
  std::vector<double> la_psi_main(B, kNegInf);
  core::Tensor<double> s_phi_main({B, std::max<std::size_t>(k_anc, 1)}, true);
  core::Tensor<double> la_phi_main({B, std::max<std::size_t>(k_anc, 1)}, true);

  core::parallel_for_walkers(
      B, base_seed, step_idx,
      [&](std::size_t n, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView r(walkers_b_x_d.row_ptr(n), ne, ndim);
        aux.local_energy[n] = local_energy_fn_(r, rng, arena);
        if (k_anc > 0 || n_symm > 0) {
          const PsiVal pv = wf.eval_log_psi(r, arena);
          s_psi_main[n] = pv.sign_or_phase;
          la_psi_main[n] = pv.log_abs;
        }
        for (std::size_t j = 0; j < k_anc; ++j) {
          const PsiVal ph = anchors_[j].phi_wf->eval_log_psi(r, arena);
          s_phi_main(n, j) = ph.sign_or_phase;
          la_phi_main(n, j) = ph.log_abs;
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

  // 2. Evaluate anchor factors `A_j = E_{|Phi_j|^2}[psi / Phi_j]` and scale-invariant `P_j(R_n)`
  double pen_loss = 0.0;
  for (std::size_t j = 0; j < k_anc; ++j) {
    const AnchorCache& cache = anchors_[j].cache;
    const std::size_t n_c = cache.signs.size();
    const std::size_t m_sub = std::min(cfg_.anchor_batch_size, n_c);
    std::vector<std::size_t> sub_idx(m_sub);
    if (m_sub < n_c) {
      core::PCG64 anc_rng = core::PCG64::for_walker(base_seed ^ 0xA2C0ULL, step_idx, j);
      for (std::size_t m = 0; m < m_sub; ++m) {
        sub_idx[m] = static_cast<std::size_t>(anc_rng.bounded_u64(n_c));
      }
    } else {
      std::iota(sub_idx.begin(), sub_idx.end(), 0);
    }

    std::vector<double> s_r2(m_sub, 0.0);
    std::vector<double> la_r2(m_sub, kNegInf);
    core::parallel_for_walkers(
        m_sub, base_seed ^ 0xB3D1ULL, step_idx * 31ULL + j,
        [&](std::size_t m, core::Arena& arena, core::PCG64&) {
          const std::size_t idx = sub_idx[m];
          core::ConstMatrixView r(cache.positions.data() + idx * D, ne, ndim);
          const PsiVal pv = wf.eval_log_psi(r, arena);
          if (pv.sign_or_phase != 0.0 && cache.signs[idx] != 0.0 &&
              std::isfinite(pv.log_abs) && std::isfinite(cache.log_abs_phi[idx])) {
            s_r2[m] = pv.sign_or_phase * cache.signs[idx];
            la_r2[m] = pv.log_abs - cache.log_abs_phi[idx];
          }
        },
        pool);

    const auto [s_aj, la_aj] = detail::clipped_signed_logmeanexp(
        s_r2.data(), la_r2.data(), m_sub, cfg_.clip_overlap, cfg_.clip_from_median);

    double fid_j = 0.0;
    for (std::size_t n = 0; n < B; ++n) {
      double pj = 0.0;
      if (s_aj != 0.0 && std::isfinite(la_aj) && s_phi_main(n, j) != 0.0 && s_psi_main[n] != 0.0 &&
          std::isfinite(la_phi_main(n, j)) && std::isfinite(la_psi_main[n])) {
        const double sp = s_aj * s_phi_main(n, j) * s_psi_main[n];
        const double lp = std::clamp(la_aj + la_phi_main(n, j) - la_psi_main[n], -300.0, 300.0);
        pj = sp * std::exp(lp);
      }
      aux.local_fidelities(n, j) = pj;
      fid_j += (has_smc ? p_norm[n] : inv_b) * pj;
    }
    aux.fidelities[j] = fid_j;
    pen_loss += anchors_[j].penalty_lambda * fid_j;
  }
  aux.penalty_loss = pen_loss;

  // 2b. Optional Point-Group Symmetry Constraints (`symmetry_constraints.py`)
  std::vector<std::array<double, 9>> symm_mats(n_symm);
  std::vector<std::array<double, 3>> symm_origs(n_symm);
  std::vector<double> symm_targets(n_symm, 0.0);
  std::vector<double> symm_w_mean_eff;
  std::vector<double> symm_w_var_eff;
  core::Tensor<double> symm_c_all;

  if (n_symm > 0) {
    if (ndim != 3) {
      throw std::invalid_argument("BasisAnchorEvaluator: point-group symmetry requires 3D systems");
    }
    const auto& scfg = *cfg_.symmetry_config;
    const auto base_wm = scfg.resolved_mean_weights();
    const auto base_wv = scfg.resolved_var_weights();

    for (std::size_t g = 0; g < n_symm; ++g) {
      symm_mats[g] = scfg.ops[g].orthogonal_matrix();
      symm_origs[g] = scfg.ops[g].resolved_origin(scfg.origin);
      symm_targets[g] = scfg.ops[g].target;

      std::vector<double> o_eff(B, 0.0);
      std::vector<std::uint8_t> fin_mask(B, 0);

      core::parallel_for_walkers(
          B, base_seed ^ 0x57AAULL, step_idx * 17ULL + g,
          [&](std::size_t n, core::Arena& arena, core::PCG64&) {
            core::ArenaScope scope(arena);
            double* rg = arena.alloc<double>(D);
            transform_walker_coords_pg(walkers_b_x_d.row_ptr(n), ne, symm_mats[g], symm_origs[g], rg);
            const PsiVal pg = wf.eval_log_psi(core::ConstMatrixView(rg, ne, 3), arena);
            const double lr = pg.log_abs - la_psi_main[n];
            if (s_psi_main[n] != 0.0 && pg.sign_or_phase != 0.0 && std::isfinite(lr)) {
              fin_mask[n] = 1;
              const double lr_s = (scfg.clip_log_ratio > 0.0)
                                      ? std::clamp(lr, -scfg.clip_log_ratio, scfg.clip_log_ratio)
                                      : std::clamp(lr, -80.0, 80.0);
              double val = s_psi_main[n] * pg.sign_or_phase * std::exp(lr_s);
              if (scfg.clip_symm_abs_max > 0.0) {
                val = std::clamp(val, -scfg.clip_symm_abs_max, scfg.clip_symm_abs_max);
              }
              o_eff[n] = val;
            }
          },
          pool);

      if (scfg.clip_symm_ratio > 0.0) {
        robust_clip_symm_ratios_pg(o_eff, fin_mask, scfg.clip_symm_ratio, scfg.clip_from_median);
      }

      const double c_g = symm_targets[g];
      double mean_g = 0.0;
      for (std::size_t n = 0; n < B; ++n) {
        if (!fin_mask[n]) o_eff[n] = c_g;
        aux.local_symm_ratios(n, g) = o_eff[n];
        mean_g += (has_smc ? p_norm[n] : inv_b) * o_eff[n];
      }
      double var_g = 0.0;
      double msd_g = 0.0;
      for (std::size_t n = 0; n < B; ++n) {
        const double wn = has_smc ? p_norm[n] : inv_b;
        const double dc = o_eff[n] - mean_g;
        const double dt = o_eff[n] - c_g;
        var_g += wn * (dc * dc);
        msd_g += wn * (dt * dt);
      }
      aux.symm_mean[g] = mean_g;
      aux.symm_err[g] = std::abs(mean_g - c_g);
      aux.symm_var[g] = std::max(var_g, 0.0);
      aux.symm_target_msd[g] = msd_g;
    }

    resolve_effective_symm_weights_pg(aux.symm_mean, symm_targets, base_wm, base_wv,
                                      scfg.equalize_residuals, symm_w_mean_eff, symm_w_var_eff);
    double sloss = 0.0;
    for (std::size_t g = 0; g < n_symm; ++g) {
      const double dm = aux.symm_mean[g] - symm_targets[g];
      sloss += 0.5 * (symm_w_mean_eff[g] * (dm * dm) + symm_w_var_eff[g] * aux.symm_target_msd[g]);
    }
    aux.symm_loss = sloss;
  }

  aux.loss = mean_e + pen_loss + aux.symm_loss;

  // 3. Clip `E_L` and each `P_j`, merge live symmetry `(d_all - c_all)`, and run ONE reverse-mode VJP on `|psi|^2`!
  std::vector<double> e_diff(B, 0.0);
  if (cfg_.clip_local_energy > 0.0) {
    aux.clipped_energy = clip_local_values(
        aux.local_energy.data(), B, mean_e, cfg_.clip_local_energy,
        cfg_.clip_from_median, cfg_.center_at_clipped_energy, e_diff.data(), w_ptr);
  } else {
    aux.clipped_energy = mean_e;
    for (std::size_t n = 0; n < B; ++n) e_diff[n] = aux.local_energy[n] - mean_e;
  }

  std::vector<double> total_diff = e_diff;
  std::vector<double> col_p(B, 0.0);
  std::vector<double> p_diff(B, 0.0);
  for (std::size_t j = 0; j < k_anc; ++j) {
    if (anchors_[j].penalty_lambda == 0.0) continue;
    for (std::size_t n = 0; n < B; ++n) col_p[n] = aux.local_fidelities(n, j);
    if (cfg_.clip_overlap > 0.0) {
      clip_local_values(col_p.data(), B, aux.fidelities[j], cfg_.clip_overlap,
                        cfg_.clip_from_median, /*center_at_clipped_value=*/true,
                        p_diff.data(), w_ptr, /*use_p95_cap=*/true);
    } else {
      for (std::size_t n = 0; n < B; ++n) p_diff[n] = col_p[n] - aux.fidelities[j];
    }
    const double lam = anchors_[j].penalty_lambda;
    for (std::size_t n = 0; n < B; ++n) {
      total_diff[n] += lam * p_diff[n];
    }
  }

  if (n_symm > 0) {
    symm_c_all.resize({B, n_symm}, true);
    for (std::size_t g = 0; g < n_symm; ++g) {
      const double wm = symm_w_mean_eff[g];
      const double wv = symm_w_var_eff[g];
      if (wm <= 0.0 && wv <= 0.0) continue;
      const double c_g = symm_targets[g];
      const double mean_g = aux.symm_mean[g];
      const double msd_g = aux.symm_target_msd[g];
      const double dm = mean_g - c_g;
      for (std::size_t n = 0; n < B; ++n) {
        const double o_ng = aux.local_symm_ratios(n, g);
        const double r_b = o_ng - c_g;
        const double o_cen = o_ng - mean_g;
        const double r2_cen = (r_b * r_b) - msd_g;
        const double c_ng = 0.5 * (wm * dm + wv * r_b) * o_ng;
        const double d_ng = wm * dm * o_cen + 0.5 * wv * r2_cen;
        symm_c_all(n, g) = c_ng;
        total_diff[n] += (d_ng - c_ng);
      }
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
    O_owned.resize({B, P}, true);
    O_mat = O_owned.matrix_view();
  }
  std::mutex kfac_mtx;

  core::parallel_for_walkers(
      B, base_seed ^ 0x5EEULL, step_idx,
      [&](std::size_t n, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(walkers_b_x_d.row_ptr(n), ne, ndim);
        double* dtheta_row = (P > 0) ? O_mat.row_ptr(n) : nullptr;
        if (kfac_acc != nullptr) {
          std::lock_guard<std::mutex> lk(kfac_mtx);
          wf.eval_param_grad(r, dtheta_row, nullptr, arena, kfac_acc);
        } else {
          wf.eval_param_grad(r, dtheta_row, nullptr, arena, nullptr);
        }
      },
      pool);

  if (want_grad) {
    std::memset(grad_params_out, 0, P * sizeof(double));
    for (std::size_t n = 0; n < B; ++n) {
      const double w_n = (has_smc ? p_norm[n] : inv_b) * total_diff[n];
      if (P > 0) {
        core::linalg::axpy(P, w_n, O_mat.row_ptr(n), grad_params_out);
      }
    }

    // Add rotated symmetry `c_all[:, g] * nabla_theta ln|psi(g R_n)|` WITHOUT polluting KFAC Fisher!
    if (n_symm > 0 && P > 0) {
      core::Tensor<double> O_rot({B, P}, false);
      for (std::size_t g = 0; g < n_symm; ++g) {
        if (symm_w_mean_eff[g] <= 0.0 && symm_w_var_eff[g] <= 0.0) continue;
        core::parallel_for_walkers(
            B, base_seed ^ 0x5EBULL, step_idx * 19ULL + g,
            [&](std::size_t n, core::Arena& arena, core::PCG64&) {
              core::ArenaScope scope(arena);
              double* rg = arena.alloc<double>(D);
              transform_walker_coords_pg(walkers_b_x_d.row_ptr(n), ne, symm_mats[g], symm_origs[g], rg);
              wf.eval_param_grad(core::ConstMatrixView(rg, ne, 3),
                                 O_rot.matrix_view().row_ptr(n), nullptr, arena, /*kfac_acc=*/nullptr);
            },
            pool);
        for (std::size_t n = 0; n < B; ++n) {
          const double w_rot = (has_smc ? p_norm[n] : inv_b) * symm_c_all(n, g);
          if (w_rot != 0.0) {
            core::linalg::axpy(P, w_rot, O_rot.matrix_view().row_ptr(n), grad_params_out);
          }
        }
      }
    }
  }

  if (want_spring) {
    std::vector<double> mu_vec(P, 0.0);
    for (std::size_t n = 0; n < B; ++n) {
      const double pn = has_smc ? p_norm[n] : inv_b;
      if (P > 0) core::linalg::axpy(P, pn, O_mat.row_ptr(n), mu_vec.data());
    }
    if (mu_O_out != nullptr && P > 0) {
      std::memcpy(mu_O_out, mu_vec.data(), P * sizeof(double));
    }
    if (!O_bar_out.empty()) {
      for (std::size_t n = 0; n < B; ++n) {
        const double root_p = std::sqrt(has_smc ? p_norm[n] : inv_b);
        double* row = O_bar_out.row_ptr(n);
        for (std::size_t p = 0; p < P; ++p) {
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

double calibrate_guiding_log_w(const Wavefunction& psi_wf,
                               const Wavefunction& phi_wf,
                               core::ConstMatrixView psi_walkers_b_x_d,
                               const AnchorCache& anchor_cache,
                               double relative_weight,
                               core::ThreadArenaPool& pool) {
  const std::size_t ne = psi_wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(psi_wf.system().ndim);
  const std::size_t D = ne * ndim;
  const std::size_t n_psi = std::min<std::size_t>(psi_walkers_b_x_d.rows(), 1024);
  const std::size_t n_phi = std::min<std::size_t>(anchor_cache.signs.size(), 1024);

  std::vector<double> diffs_1(n_psi, kNegInf);
  std::vector<double> diffs_2(n_phi, kNegInf);

  core::parallel_for_walkers(
      n_psi, 0ULL, 0x81ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(psi_walkers_b_x_d.row_ptr(m), ne, ndim);
        const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
        const PsiVal p_phi = phi_wf.eval_log_psi(r, arena);
        if (p_psi.sign_or_phase != 0.0 && p_phi.sign_or_phase != 0.0) {
          diffs_1[m] = p_psi.log_abs - p_phi.log_abs;
        }
      },
      pool);

  core::parallel_for_walkers(
      n_phi, 0ULL, 0x82ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r(anchor_cache.positions.data() + m * D, ne, ndim);
        const PsiVal p_psi = psi_wf.eval_log_psi(r, arena);
        if (p_psi.sign_or_phase != 0.0 && anchor_cache.signs[m] != 0.0) {
          diffs_2[m] = p_psi.log_abs - anchor_cache.log_abs_phi[m];
        }
      },
      pool);

  std::vector<double> pooled;
  pooled.reserve(n_psi + n_phi);
  for (double d : diffs_1) {
    if (std::isfinite(d)) pooled.push_back(d);
  }
  for (double d : diffs_2) {
    if (std::isfinite(d)) pooled.push_back(d);
  }
  const double med = pooled.empty() ? 0.0 : exact_quantile(pooled, 0.5);
  return std::log(std::max(relative_weight, 1.0e-12)) + 2.0 * med;
}

PostConvergenceReport evaluate_post_convergence_diagnostics(
    const Wavefunction& wf,
    const RealLocalEnergyFn& local_energy_fn,
    core::ConstMatrixView psi_walkers_b_x_d,
    const std::vector<AnchorSpec>& anchors,
    std::uint64_t seed,
    std::size_t n_energy_samples,
    std::size_t n_guide_samples,
    int burn_in_steps,
    int thin_steps,
    double step_size,
    core::ThreadArenaPool& pool,
    const std::optional<PointGroupSymmetryConfig>& symmetry_config) {
  const std::size_t ne = wf.system().num_electrons();
  const std::size_t ndim = static_cast<std::size_t>(wf.system().ndim);
  const std::size_t D = ne * ndim;

  auto [e_pos_3d, e_acc] = sample_wavefunction_chain(
      wf, n_energy_samples, psi_walkers_b_x_d, seed ^ 0xE11ULL,
      burn_in_steps / 2, thin_steps, step_size, pool);
  (void)e_acc;

  std::vector<double> el_s(n_energy_samples, 0.0);
  std::vector<double> el_la(n_energy_samples, kNegInf);
  core::parallel_for_walkers(
      n_energy_samples, seed, 0xE22ULL,
      [&](std::size_t m, core::Arena& arena, core::PCG64& rng) {
        core::ConstMatrixView r(e_pos_3d.data() + m * D, ne, ndim);
        const double el = local_energy_fn(r, rng, arena);
        if (el != 0.0 && std::isfinite(el)) {
          el_s[m] = (el > 0.0) ? 1.0 : -1.0;
          el_la[m] = std::log(std::abs(el));
        }
      },
      pool);

  PostConvergenceReport rep;
  rep.final_energy = blocking_estimate_log_domain(el_s.data(), el_la.data(), n_energy_samples);
  const core::ConstMatrixView e_flat(e_pos_3d.data(), n_energy_samples, D);
  rep.rydberg_extent = evaluate_rydberg_extent_stats(wf.system(), e_flat);
  if (symmetry_config.has_value() && symmetry_config->n_ops() > 0) {
    rep.symmetry_report =
        evaluate_point_group_symmetry_diagnostics(wf, e_flat, *symmetry_config, 32, pool);
  }
  const double e_star = rep.final_energy.value;

  bool all_have_delta = true;
  double total_shift = 0.0;
  double total_shift_var = 0.0;

  for (std::size_t j = 0; j < anchors.size(); ++j) {
    const AnchorSpec& anc = anchors[j];
    const double log_w =
        calibrate_guiding_log_w(wf, *anc.phi_wf, psi_walkers_b_x_d, anc.cache, 1.0, pool);
    GuidingWavefunction guide_wf(wf, *anc.phi_wf, log_w);

    // Build stratified 50/50 initial walkers from `|psi|^2` and `|Phi_j|^2`
    const std::size_t n_w1 = std::max<std::size_t>(psi_walkers_b_x_d.rows() / 2, 1);
    const std::size_t n_w2 = std::min<std::size_t>(n_w1, anc.cache.signs.size());
    core::Tensor<double> init_g({n_w1 + n_w2, D}, false);
    for (std::size_t w = 0; w < n_w1; ++w) {
      std::memcpy(init_g.matrix_view().row_ptr(w),
                  psi_walkers_b_x_d.row_ptr(w % psi_walkers_b_x_d.rows()), D * sizeof(double));
    }
    for (std::size_t w = 0; w < n_w2; ++w) {
      std::memcpy(init_g.matrix_view().row_ptr(n_w1 + w),
                  anc.cache.positions.data() + w * D, D * sizeof(double));
    }

    auto [g1_3d, acc1] = sample_wavefunction_chain(
        guide_wf, n_guide_samples, init_g.matrix_view(), seed ^ (0x901ULL + 2 * j),
        burn_in_steps, thin_steps, step_size, pool);
    auto [g2_3d, acc2] = sample_wavefunction_chain(
        guide_wf, n_guide_samples, init_g.matrix_view(), seed ^ (0x902ULL + 2 * j),
        burn_in_steps, thin_steps, step_size, pool);
    (void)acc1;
    (void)acc2;

    core::ConstMatrixView g1_flat(g1_3d.data(), n_guide_samples, D);
    core::ConstMatrixView g2_flat(g2_3d.data(), n_guide_samples, D);

    AnchorDiagnostic diag;
    diag.name = anc.name;
    diag.penalty_lambda = anc.penalty_lambda;
    diag.guiding_log_w = log_w;
    diag.overlap = estimate_guided_overlap_and_fidelity(wf, *anc.phi_wf, g1_flat, g2_flat, log_w, 32, pool);
    diag.multiplier = estimate_guided_multiplier_squared(
        wf, *anc.phi_wf, local_energy_fn, g1_flat, g2_flat, e_star, log_w,
        seed ^ (0x999ULL + j), 32, pool);

    if (anc.ref_energy.has_value()) {
      const double denom = e_star - *anc.ref_energy;
      if (std::abs(denom) > 1.0e-8) {
        const double mu2_pos = std::max(diag.multiplier.mu_squared.value, 0.0);
        const double f_anc = std::clamp(anc.anchor_fidelity_prior, 0.0, 1.0);
        const double dej = -f_anc * mu2_pos / denom;
        const double dej_se = f_anc * diag.multiplier.mu_squared.std_err / std::abs(denom);
        diag.delta_E_j = dej;
        diag.delta_E_j_se = dej_se;
        total_shift += dej;
        total_shift_var += dej_se * dej_se;
      } else {
        all_have_delta = false;
      }
    } else {
      all_have_delta = false;
    }
    rep.anchor_diagnostics.push_back(std::move(diag));
  }

  if (all_have_delta && !anchors.empty()) {
    rep.total_delta_E_shift = total_shift;
    rep.total_delta_E_shift_se = std::sqrt(total_shift_var);
    rep.bias_corrected_energy = e_star - total_shift;
  }
  return rep;
}

}  // namespace ferminet::vmc

