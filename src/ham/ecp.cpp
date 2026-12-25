#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/elements.hpp"
#include "ferminet/ham/units.hpp"
#include "tables_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace ferminet::ham {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kInvSqrtPi = 0.564189583547756286948079451560772586;

inline void two_sum_add(double& sum, double& comp, double x) noexcept {
  const double s = sum + x;
  const double v = s - sum;
  const double err = (sum - (s - v)) + (x - v);
  sum = s;
  comp += err;
}

inline double int_pow_pos(double r, double r2, int p) noexcept {
  if (p <= 0) return 1.0;
  if (p == 1) return r;
  if (p == 2) return r2;
  if (p == 3) return r2 * r;
  if (p == 4) return r2 * r2;
  double acc = 1.0;
  double base = r;
  int exp = p;
  while (exp > 0) {
    if (exp & 1) acc *= base;
    base *= base;
    exp >>= 1;
  }
  return acc;
}

/// Exact smooth `(exp(-b*r^2) - 1 + b*r^2) / r = O(r^3)`.
inline double psi1_over_r_with_e(double r, double r2, double b, double e) noexcept {
  const double x = b * r2;
  if (x < 0.25) {
    // sum_{k=0}^{11} (-1)^k / (k+2)! * x^k
    constexpr double c[12] = {
        1.0 / 2.0,
        -1.0 / 6.0,
        1.0 / 24.0,
        -1.0 / 120.0,
        1.0 / 720.0,
        -1.0 / 5040.0,
        1.0 / 40320.0,
        -1.0 / 362880.0,
        1.0 / 3628800.0,
        -1.0 / 39916800.0,
        1.0 / 479001600.0,
        -1.0 / 6227020800.0,
    };
    double poly = c[11];
    for (int k = 10; k >= 0; --k) {
      poly = std::fma(poly, x, c[k]);
    }
    return (b * b) * (r2 * r) * poly;
  }
  return (e - 1.0 + x) / r;
}

/// Exact smooth `r * (exp(-b*r^2) - 1) = O(r^3)`.
inline double r_expm1_negx_with_e(double r, double r2, double b, double e) noexcept {
  const double x = b * r2;
  if (x < 0.25) {
    // sum_{k=0}^{11} (-1)^k / (k+1)! * x^k
    constexpr double c[12] = {
        1.0,
        -1.0 / 2.0,
        1.0 / 6.0,
        -1.0 / 24.0,
        1.0 / 120.0,
        -1.0 / 720.0,
        1.0 / 5040.0,
        -1.0 / 40320.0,
        1.0 / 362880.0,
        -1.0 / 3628800.0,
        1.0 / 39916800.0,
        -1.0 / 479001600.0,
    };
    double poly = c[11];
    for (int k = 10; k >= 0; --k) {
      poly = std::fma(poly, x, c[k]);
    }
    return -b * (r2 * r) * poly;
  }
  return r * (e - 1.0);
}

double solve_primitive_cutoff(double a, double b, int power_n, double v_tol) noexcept {
  const double abs_a = std::abs(a);
  if (abs_a == 0.0 || v_tol <= 0.0 || b <= 0.0) {
    return 0.0;
  }
  const int p = power_n - 2;
  double lo = 1e-12;
  if (p > 0) {
    const double r_peak = std::sqrt(static_cast<double>(p) / (2.0 * b));
    const double peak_val = abs_a * std::pow(r_peak, p) * std::exp(-b * r_peak * r_peak);
    if (peak_val <= v_tol) return 0.0;
    lo = r_peak;
  } else if (p == 0 && abs_a * std::exp(-b * lo * lo) <= v_tol) {
    return 0.0;
  }
  double hi = std::max(lo * 2.0, 1.0);
  while (abs_a * std::pow(hi, p) * std::exp(-b * hi * hi) > v_tol && hi <= 1e6) {
    hi *= 2.0;
  }
  for (int it = 0; it < 56; ++it) {
    const double mid = 0.5 * (lo + hi);
    const double val = abs_a * std::pow(mid, p) * std::exp(-b * mid * mid);
    if (val > v_tol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return hi;
}

std::string normalize_rule_key(const std::string& raw) {
  std::string s;
  s.reserve(raw.size());
  for (unsigned char ch : raw) {
    if (!std::isspace(ch)) {
      s.push_back(static_cast<char>(std::tolower(ch)));
    }
  }
  static const std::unordered_map<std::string, std::string> kAliases = {
      {"antipodal", "antipodal-2"},
      {"anti-2", "antipodal-2"},
      {"2", "antipodal-2"},
      {"tetrahedron", "tetrahedron-4"},
      {"tetra-4", "tetrahedron-4"},
      {"octahedron", "lebedev-6"},
      {"octahedron-6", "lebedev-6"},
      {"6", "lebedev-6"},
      {"icosahedron", "icosahedron-12"},
      {"ico-12", "icosahedron-12"},
      {"icosahedral-12", "icosahedron-12"},
      {"12", "icosahedron-12"},
      {"4", "icosahedron-12"},
      {"14", "lebedev-14"},
      {"mitas-18", "octahedral-18"},
      {"lebedev-18", "octahedral-18"},
      {"octahedron-18", "octahedral-18"},
      {"18", "octahedral-18"},
      {"sph-24", "spherical-24"},
      {"snub-cube-24", "spherical-24"},
      {"mclaren-24", "spherical-24"},
      {"octahedron-24", "spherical-24"},
      {"24", "spherical-24"},
      {"octahedron-26", "lebedev-26"},
      {"26", "lebedev-26"},
      {"ico-32", "icosahedral-32"},
      {"icosahedron-32", "icosahedral-32"},
      {"32", "icosahedral-32"},
      {"octahedron-38", "lebedev-38"},
      {"38", "lebedev-38"},
      {"octahedron-50", "lebedev-50"},
      {"50", "lebedev-50"},
      {"ico-62", "icosahedral-62"},
      {"62", "icosahedral-62"},
      {"ico-72", "icosahedral-72"},
      {"mclaren-72", "icosahedral-72"},
      {"72", "icosahedral-72"},
      {"74", "lebedev-74"},
      {"86", "lebedev-86"},
      {"ico-92", "icosahedral-92"},
      {"92", "icosahedral-92"},
      {"110", "lebedev-110"},
      {"146", "lebedev-146"},
      {"170", "lebedev-170"},
      {"194", "lebedev-194"},
      {"230", "lebedev-230"},
      {"266", "lebedev-266"},
      {"302", "lebedev-302"},
  };
  auto it = kAliases.find(s);
  return (it != kAliases.end()) ? it->second : s;
}

ECPAtomSpec parse_nwchem_ecp_text(const std::string& text, const std::string& symbol) {
  const std::string target_sym = canonical_element_symbol(symbol);
  auto iequals = [](const std::string& a, const std::string& b) -> bool {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(a[i])) !=
          std::tolower(static_cast<unsigned char>(b[i]))) {
        return false;
      }
    }
    return true;
  };
  auto l_from_label = [](const std::string& tok) -> int {
    std::string u;
    for (unsigned char c : tok) u.push_back(static_cast<char>(std::toupper(c)));
    if (u == "UL") return -1;
    if (u == "S") return 0;
    if (u == "P") return 1;
    if (u == "D") return 2;
    if (u == "F") return 3;
    if (u == "G") return 4;
    if (u == "H") return 5;
    if (u == "I") return 6;
    return -99;
  };

  auto run_pass = [&](bool match_any_single_elem) -> std::pair<bool, ECPAtomSpec> {
    ECPAtomSpec spec;
    spec.symbol = symbol.empty() ? target_sym : symbol;
    int current_l = -99;
    bool found_any = false;
    std::string locked_elem;

    auto sym_matches = [&](const std::string& tok0) -> bool {
      if (iequals(tok0, symbol) || canonical_element_symbol(tok0) == target_sym) {
        return true;
      }
      if (match_any_single_elem) {
        if (locked_elem.empty()) {
          locked_elem = canonical_element_symbol(tok0);
          return !locked_elem.empty();
        }
        return canonical_element_symbol(tok0) == locked_elem || iequals(tok0, locked_elem);
      }
      return false;
    };

    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
      const auto hash_pos = line.find('#');
      if (hash_pos != std::string::npos) line.erase(hash_pos);
      std::istringstream ls(line);
      std::vector<std::string> toks;
      std::string tk;
      while (ls >> tk) toks.push_back(tk);
      if (toks.empty()) continue;

      std::string t0_up;
      for (unsigned char c : toks[0]) t0_up.push_back(static_cast<char>(std::toupper(c)));
      if (t0_up == "ECP" || t0_up == "END") continue;

      if (toks.size() >= 3) {
        std::string t1_up;
        for (unsigned char c : toks[1]) t1_up.push_back(static_cast<char>(std::toupper(c)));
        if (t1_up == "NELEC") {
          if (sym_matches(toks[0])) {
            spec.core_electrons = std::stoi(toks[2]);
            found_any = true;
          } else {
            current_l = -99;
          }
          continue;
        }
      }
      if (toks.size() == 2) {
        const int lv = l_from_label(toks[1]);
        if (lv >= -1) {
          if (sym_matches(toks[0])) {
            current_l = lv;
            found_any = true;
          } else {
            current_l = -99;
          }
          continue;
        }
      }
      if (toks.size() == 3 && current_l >= -1) {
        try {
          const int n_pow = std::stoi(toks[0]);
          const double alpha = std::stod(toks[1]);
          const double coeff = std::stod(toks[2]);
          spec.terms.push_back(ECPGaussianTerm{current_l, n_pow, alpha, coeff});
        } catch (...) {
        }
      }
    }
    return {found_any, std::move(spec)};
  };

  auto [ok, spec] = run_pass(/*match_any_single_elem=*/false);
  if (!ok) {
    auto [ok_any, spec_any] = run_pass(/*match_any_single_elem=*/true);
    if (ok_any) return spec_any;
    throw std::invalid_argument("Failed to parse NWChem ECP block for element " + symbol);
  }
  return spec;
}

/// Compute exact Rayleigh-Bessel phase control variate for one electron-atom pair:
///   `k_vec = clamp(||r * grad_phase_e||, 64) * unit(r * grad_phase_e)`
///   `exact_cv = exp(-i k . r_hat) * sum_{l=0}^{L-1} (2l+1) v_l i^l j_l(||k||) P_l(r_hat . k_hat)`
///   `cv_nodes[q] = exp(i k . (dirs[q] - r_hat)) - (1 if centered else 0)`
void compute_phase_cv_pair(double r,
                           const double r_hat[3],
                           const double* dirs_nq_x_3,
                           std::size_t n_q,
                           const double* v_channels,
                           int n_channels,
                           const double grad_phase_e[3],
                           bool centered,
                           std::complex<double>& exact_cv_out,
                           std::complex<double>* cv_nodes_out) noexcept {
  double kx = r * grad_phase_e[0];
  double ky = r * grad_phase_e[1];
  double kz = r * grad_phase_e[2];
  if (!std::isfinite(kx) || !std::isfinite(ky) || !std::isfinite(kz)) {
    kx = ky = kz = 0.0;
  }
  const double k_norm_raw = std::sqrt(kx * kx + ky * ky + kz * kz);
  constexpr double kMaxNorm = 64.0;
  if (k_norm_raw > kMaxNorm) {
    const double s = kMaxNorm / k_norm_raw;
    kx *= s;
    ky *= s;
    kz *= s;
  }
  const double k_norm = std::min(k_norm_raw, kMaxNorm);
  double k_hat[3] = {0.0, 0.0, 1.0};
  if (k_norm > 1e-12) {
    const double inv_k = 1.0 / k_norm;
    k_hat[0] = kx * inv_k;
    k_hat[1] = ky * inv_k;
    k_hat[2] = kz * inv_k;
  }

  const double k_dot_r = kx * r_hat[0] + ky * r_hat[1] + kz * r_hat[2];
  for (std::size_t q = 0; q < n_q; ++q) {
    const double* dq = dirs_nq_x_3 + 3 * q;
    const double pd = (kx * dq[0] + ky * dq[1] + kz * dq[2]) - k_dot_r;
    if (centered) {
      const double s_half = std::sin(0.5 * pd);
      cv_nodes_out[q] = std::complex<double>(-2.0 * s_half * s_half, std::sin(pd));
    } else {
      cv_nodes_out[q] = std::complex<double>(std::cos(pd), std::sin(pd));
    }
  }

  double jl[16];
  assert(n_channels <= 16);
  sph_bessel_j_real(k_norm, n_channels, jl);

  const double cos_rk = std::clamp(
      r_hat[0] * k_hat[0] + r_hat[1] * k_hat[1] + r_hat[2] * k_hat[2], -1.0, 1.0);
  double p_prev2 = 1.0;
  std::complex<double> acc(v_channels[0] * jl[0], 0.0);
  if (n_channels >= 2) {
    double p_prev1 = cos_rk;
    acc += std::complex<double>(0.0, 3.0 * v_channels[1] * jl[1] * p_prev1);
    for (int l = 2; l < n_channels; ++l) {
      const double p_curr =
          ((2.0 * l - 1.0) * cos_rk * p_prev1 - (l - 1.0) * p_prev2) / static_cast<double>(l);
      const double mag = (2.0 * l + 1.0) * v_channels[l] * jl[l] * p_curr;
      switch (l & 3) {
        case 0: acc += std::complex<double>(mag, 0.0); break;
        case 1: acc += std::complex<double>(0.0, mag); break;
        case 2: acc += std::complex<double>(-mag, 0.0); break;
        case 3: acc += std::complex<double>(0.0, -mag); break;
      }
      p_prev2 = p_prev1;
      p_prev1 = p_curr;
    }
  }
  const std::complex<double> phase_fac(std::cos(k_dot_r), -std::sin(k_dot_r));
  exact_cv_out = phase_fac * acc;
}

inline std::complex<double> ratio_term_from_psi_ratio(const PsiVal& ratio_val,
                                                      bool is_complex,
                                                      bool centered,
                                                      double log_ratio_clip) noexcept {
  if (!is_complex) {
    if (ratio_val.sign_or_phase == 0.0 || !std::isfinite(ratio_val.log_abs)) {
      return std::complex<double>(centered ? -1.0 : 0.0, 0.0);
    }
    const double dlog = std::min(ratio_val.log_abs, log_ratio_clip);
    if (centered) {
      if (ratio_val.sign_or_phase > 0.0) {
        return std::complex<double>(std::expm1(dlog), 0.0);
      }
      return std::complex<double>(-std::exp(dlog) - 1.0, 0.0);
    }
    return std::complex<double>(ratio_val.sign_or_phase * std::exp(dlog), 0.0);
  }

  if (!std::isfinite(ratio_val.log_abs)) {
    return std::complex<double>(centered ? -1.0 : 0.0, 0.0);
  }
  const double dlog = std::min(ratio_val.log_abs, log_ratio_clip);
  const double dphi = ratio_val.sign_or_phase;
  const double mag = std::exp(dlog);
  if (centered) {
    // exp(dlog) * (cos(dphi) + i sin(dphi)) - 1 = expm1(dlog)*cos(dphi) - 2*sin^2(dphi/2) + i*mag*sin(dphi)
    const double sh = std::sin(0.5 * dphi);
    const double re = std::expm1(dlog) * std::cos(dphi) - 2.0 * sh * sh;
    return std::complex<double>(re, mag * std::sin(dphi));
  }
  return std::complex<double>(mag * std::cos(dphi), mag * std::sin(dphi));
}

}  // namespace

double erf_over_r_exact(double r, double r2, double gamma) noexcept {
  const double u = (gamma * gamma) * r2;
  if (u < 0.25) {
    constexpr double c[12] = {
        1.0,
        -1.0 / 3.0,
        1.0 / 10.0,
        -1.0 / 42.0,
        1.0 / 216.0,
        -1.0 / 1320.0,
        1.0 / 9360.0,
        -1.0 / 75600.0,
        1.0 / 685440.0,
        -1.0 / 6894720.0,
        1.0 / 76204800.0,
        -1.0 / 918086400.0,
    };
    double poly = c[11];
    for (int k = 10; k >= 0; --k) {
      poly = std::fma(poly, u, c[k]);
    }
    return (2.0 * gamma * kInvSqrtPi) * poly;
  }
  return std::erf(gamma * r) / r;
}

QuadratureRule get_quadrature_rule(const std::string& name) {
  const std::string canon = normalize_rule_key(name);
  std::size_t count = 0;
  const detail::RawQuadRuleEntry* rules = detail::raw_quadrature_rules(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (canon == rules[i].name) {
      QuadratureRule out;
      out.name = rules[i].name;
      out.degree = rules[i].degree;
      out.antipodal = rules[i].antipodal;
      out.all_positive = rules[i].all_positive;
      out.points.resize({rules[i].n_points, 3}, false);
      std::memcpy(out.points.data(), rules[i].points_xyz, rules[i].n_points * 3 * sizeof(double));
      out.weights.assign(rules[i].weights, rules[i].weights + rules[i].n_points);
      return out;
    }
  }
  throw std::invalid_argument("Unknown spherical quadrature rule: " + name);
}

std::string select_core_quad_rule_name(int l_max) {
  if (l_max <= 2) return "icosahedron-12";
  if (l_max == 3) return "spherical-24";
  return "icosahedral-32";
}

void sample_so3_quaternion(core::PCG64& rng, double R_out[9]) noexcept {
  double q0 = rng.normal();
  double q1 = rng.normal();
  double q2 = rng.normal();
  double q3 = rng.normal();
  const double n2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
  if (n2 > 1e-24) {
    const double inv_n = 1.0 / std::sqrt(n2);
    q0 *= inv_n;
    q1 *= inv_n;
    q2 *= inv_n;
    q3 *= inv_n;
  } else {
    q0 = 1.0;
    q1 = q2 = q3 = 0.0;
  }
  R_out[0] = 1.0 - 2.0 * (q2 * q2 + q3 * q3);
  R_out[1] = 2.0 * (q1 * q2 - q0 * q3);
  R_out[2] = 2.0 * (q1 * q3 + q0 * q2);
  R_out[3] = 2.0 * (q1 * q2 + q0 * q3);
  R_out[4] = 1.0 - 2.0 * (q1 * q1 + q3 * q3);
  R_out[5] = 2.0 * (q2 * q3 - q0 * q1);
  R_out[6] = 2.0 * (q1 * q3 - q0 * q2);
  R_out[7] = 2.0 * (q2 * q3 + q0 * q1);
  R_out[8] = 1.0 - 2.0 * (q1 * q1 + q2 * q2);
}

void sph_bessel_j_real(double x, int n_channels, double* j_out) noexcept {
  if (n_channels <= 0) return;
  const double ax = std::abs(x);
  if (ax < 1e-8) {
    j_out[0] = 1.0 - (x * x) / 6.0;
    double x_pow = 1.0;
    double dfact = 1.0;
    for (int l = 1; l < n_channels; ++l) {
      x_pow *= x;
      dfact *= static_cast<double>(2 * l + 1);
      j_out[l] = (x_pow / dfact) * (1.0 - (x * x) / static_cast<double>(2 * (2 * l + 3)));
    }
    return;
  }

  // Exact analytic j_0 and j_1 for moderate/large |x|, plus Miller backward recurrence if l >= 2
  const double sin_x = std::sin(x);
  const double cos_x = std::cos(x);
  j_out[0] = sin_x / x;
  if (n_channels == 1) return;

  if (ax < 0.5) {
    // Convergent power series for all l = 1 .. n_channels - 1 (zero cancellation for small x!)
    const double neg_half_x2 = -0.5 * x * x;
    double x_pow = 1.0;
    double dfact = 1.0;
    for (int l = 1; l < n_channels; ++l) {
      x_pow *= x;
      dfact *= static_cast<double>(2 * l + 1);
      double term = x_pow / dfact;
      double sum = term;
      for (int m = 1; m <= 14; ++m) {
        term *= neg_half_x2 / static_cast<double>(m * (2 * l + 2 * m + 1));
        sum += term;
      }
      j_out[l] = sum;
    }
    return;
  }

  j_out[1] = (sin_x / x - cos_x) / x;
  if (n_channels == 2) return;

  if (ax > static_cast<double>(n_channels)) {
    for (int l = 1; l + 1 < n_channels; ++l) {
      j_out[l + 1] = (static_cast<double>(2 * l + 1) / x) * j_out[l] - j_out[l - 1];
    }
  } else {
    // Miller downward recurrence from L_start = n_channels + 24
    const int l_top = n_channels + 24;
    double f_next = 0.0;
    double f_curr = 1.0;
    double raw[64];
    assert(n_channels <= 64);
    for (int l = l_top; l >= 1; --l) {
      const double f_prev = (static_cast<double>(2 * l + 1) / x) * f_curr - f_next;
      if (l - 1 < n_channels) {
        raw[l - 1] = f_prev;
      }
      f_next = f_curr;
      f_curr = f_prev;
      // Rescale to prevent overflow
      if (std::abs(f_curr) > 1e100) {
        f_curr *= 1e-100;
        f_next *= 1e-100;
        for (int k = l - 1; k < n_channels; ++k) raw[k] *= 1e-100;
      }
    }
    const double scale = j_out[0] / raw[0];
    for (int l = 1; l < n_channels; ++l) {
      j_out[l] = raw[l] * scale;
    }
  }
}

void eval_legendre_fused_kernel(const double* cos_theta,
                                std::size_t n_q,
                                const double* v_channels,
                                int n_channels,
                                const double* weights,
                                double* k_out) noexcept {
  if (n_channels <= 0) {
    std::memset(k_out, 0, n_q * sizeof(double));
    return;
  }
  const double v0 = v_channels[0];
  if (n_channels == 1) {
    for (std::size_t q = 0; q < n_q; ++q) {
      k_out[q] = weights[q] * v0;
    }
    return;
  }
  const double v1_3 = 3.0 * v_channels[1];
  for (std::size_t q = 0; q < n_q; ++q) {
    const double x = cos_theta[q];
    double p_prev2 = 1.0;
    double p_prev1 = x;
    double acc = v0 + v1_3 * x;
    for (int l = 2; l < n_channels; ++l) {
      const double p_curr =
          ((2.0 * l - 1.0) * x * p_prev1 - (l - 1.0) * p_prev2) / static_cast<double>(l);
      acc = std::fma((2.0 * l + 1.0) * v_channels[l], p_curr, acc);
      p_prev2 = p_prev1;
      p_prev1 = p_curr;
    }
    k_out[q] = weights[q] * acc;
  }
}

ECPAtomSpec load_ecp_spec(const std::string& ecp_name_or_nwchem, const std::string& symbol) {
  if (ecp_name_or_nwchem.find('\n') != std::string::npos ||
      ecp_name_or_nwchem.find("NELEC") != std::string::npos ||
      ecp_name_or_nwchem.find("nelec") != std::string::npos) {
    return parse_nwchem_ecp_text(ecp_name_or_nwchem, symbol);
  }

  std::string key;
  for (unsigned char ch : ecp_name_or_nwchem) {
    if (!std::isspace(ch)) key.push_back(static_cast<char>(std::tolower(ch)));
  }
  const std::string canon_sym = canonical_element_symbol(symbol);

  std::size_t n_elems = 0;
  const detail::RawECPGaussianTerm* pool = nullptr;
  const detail::RawECPElementEntry* elems = nullptr;
  if (key == "ccecp" || key == "cc-ecp") {
    elems = detail::raw_ccecp_elements(n_elems, pool);
  } else if (key == "bfd") {
    elems = detail::raw_bfd_elements(n_elems, pool);
  } else {
    throw std::invalid_argument("Unsupported built-in ECP name: " + ecp_name_or_nwchem);
  }

  for (std::size_t i = 0; i < n_elems; ++i) {
    if (canon_sym == elems[i].symbol) {
      ECPAtomSpec out;
      out.symbol = canon_sym;
      out.core_electrons = elems[i].core_electrons;
      out.terms.reserve(elems[i].term_count);
      for (std::size_t k = 0; k < elems[i].term_count; ++k) {
        const auto& rt = pool[elems[i].term_offset + k];
        out.terms.push_back(ECPGaussianTerm{rt.l, rt.n, rt.alpha, rt.coeff});
      }
      return out;
    }
  }

  // Light elements (e.g. H, He under BFD where core_electrons == 0) may have no ECP entry:
  const Element& el = element_by_symbol(canon_sym);
  if (el.atomic_number <= 2) {
    ECPAtomSpec empty;
    empty.symbol = canon_sym;
    empty.core_electrons = 0;
    return empty;
  }
  throw std::invalid_argument("ECP '" + ecp_name_or_nwchem + "' not found for element " + symbol);
}

// =============================================================================
// LocalECPTable
// =============================================================================

LocalECPTable::LocalECPTable(const SystemSpec& sys,
                             const std::vector<const ECPAtomSpec*>& per_atom_specs,
                             double local_cutoff_tol) {
  const std::size_t na = sys.atoms.size();
  atom_to_entry_.assign(na, -1);
  if (per_atom_specs.size() != na) return;

  for (std::size_t ia = 0; ia < na; ++ia) {
    const ECPAtomSpec* sp = per_atom_specs[ia];
    if (!sp) continue;

    std::vector<ECPGaussianTerm> loc_terms;
    for (const auto& t : sp->terms) {
      if (t.l == -1 && t.coeff != 0.0) {
        loc_terms.push_back(t);
      }
    }
    if (loc_terms.empty()) continue;

    AtomEntry ae;
    ae.atom_idx = ia;
    ae.z_eff = sys.atoms[ia].charge;

    double sum_c1 = 0.0;
    double sum_c3 = 0.0;
    double sum_c1_b1 = 0.0;
    const double per_prim_tol =
        (local_cutoff_tol > 0.0) ? (local_cutoff_tol / static_cast<double>(loc_terms.size())) : 0.0;

    for (const auto& t : loc_terms) {
      ae.r_cut = std::max(ae.r_cut, solve_primitive_cutoff(t.coeff, t.alpha, t.n, per_prim_tol));
      if (t.n == 1) {
        sum_c1 += t.coeff;
        sum_c1_b1 += t.coeff * t.alpha;
      } else if (t.n == 3) {
        sum_c3 += t.coeff;
      }

      ExpTermGroup* found = nullptr;
      for (auto& g : ae.exp_groups) {
        if (std::abs(g.alpha - t.alpha) <= 1e-14 * std::max(1.0, std::abs(g.alpha))) {
          found = &g;
          break;
        }
      }
      if (!found) {
        ae.exp_groups.push_back(ExpTermGroup{t.alpha, 0.0, 0.0, 0.0, 0.0, {}});
        found = &ae.exp_groups.back();
      }
      switch (t.n) {
        case 0: found->c0 += t.coeff; break;
        case 1: found->c1 += t.coeff; break;
        case 2: found->c2 += t.coeff; break;
        case 3: found->c3 += t.coeff; break;
        default: found->higher_n.emplace_back(t.n, t.coeff); break;
      }
    }

    ae.z_res = (std::abs(ae.z_eff - sum_c1) <= 1e-13 * std::max(1.0, std::abs(ae.z_eff)))
                   ? 0.0
                   : (ae.z_eff - sum_c1);
    ae.delta_lin = (std::abs(sum_c3 - sum_c1_b1) <= 1e-13 * std::max(1.0, std::abs(sum_c3)))
                       ? 0.0
                       : (sum_c3 - sum_c1_b1);

    r_cut_max_ = std::max(r_cut_max_, ae.r_cut);
    atom_to_entry_[ia] = static_cast<int>(entries_.size());
    entries_.push_back(std::move(ae));
  }
}

double LocalECPTable::eval_u_loc_single(std::size_t entry_idx, double r, double r2) const noexcept {
  const AtomEntry& ae = entries_[entry_idx];
  const double r_safe = std::max(r, 1e-12);
  double acc = 0.0;
  for (const auto& g : ae.exp_groups) {
    const double e = std::exp(-g.alpha * r2);
    if (g.c2 != 0.0) acc += g.c2 * e;
    if (g.c1 != 0.0) acc += g.c1 * e / r_safe;
    if (g.c3 != 0.0) acc += g.c3 * r * e;
    if (g.c0 != 0.0) acc += g.c0 * e / (r_safe * r_safe);
    for (const auto& [n_p, cn] : g.higher_n) {
      acc += cn * int_pow_pos(r, r2, n_p - 2) * e;
    }
  }
  return acc;
}

double LocalECPTable::eval_coulomb_plus_local_single(std::size_t entry_idx,
                                                     double r,
                                                     double r2) const noexcept {
  const AtomEntry& ae = entries_[entry_idx];
  const double r_safe = std::max(r, 1e-12);
  double acc = 0.0;
  if (ae.z_res != 0.0) {
    acc -= ae.z_res / r_safe;
  }
  if (ae.delta_lin != 0.0) {
    acc += ae.delta_lin * r;
  }
  for (const auto& g : ae.exp_groups) {
    const double e = std::exp(-g.alpha * r2);
    if (g.c1 != 0.0) {
      acc += g.c1 * psi1_over_r_with_e(r, r2, g.alpha, e);
    }
    if (g.c2 != 0.0) {
      acc += g.c2 * e;
    }
    if (g.c3 != 0.0) {
      acc += g.c3 * r_expm1_negx_with_e(r, r2, g.alpha, e);
    }
    if (g.c0 != 0.0) {
      acc += g.c0 * e / (r_safe * r_safe);
    }
    for (const auto& [n_p, cn] : g.higher_n) {
      acc += cn * int_pow_pos(r, r2, n_p - 2) * e;
    }
  }
  return acc;
}

double LocalECPTable::eval_obc_total_with_coulomb(const SystemSpec& sys,
                                                  core::ConstMatrixView R) const noexcept {
  const std::size_t ne = sys.num_electrons();
  const std::size_t na = sys.atoms.size();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);

  double sum = 0.0;
  double comp = 0.0;
  for (std::size_t ia = 0; ia < na; ++ia) {
    const auto& ac = sys.atoms[ia].coords;
    const int e_idx = (ia < atom_to_entry_.size()) ? atom_to_entry_[ia] : -1;
    if (e_idx >= 0) {
      const auto uidx = static_cast<std::size_t>(e_idx);
      for (std::size_t ie = 0; ie < ne; ++ie) {
        const double* re = R_ne_x_3.row_ptr(ie);
        const double dx = re[0] - ac[0];
        const double dy = re[1] - ac[1];
        const double dz = re[2] - ac[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double r = std::sqrt(r2);
        two_sum_add(sum, comp, eval_coulomb_plus_local_single(uidx, r, r2));
      }
    } else {
      const double z_eff = sys.atoms[ia].charge;
      if (z_eff == 0.0) continue;
      for (std::size_t ie = 0; ie < ne; ++ie) {
        const double* re = R_ne_x_3.row_ptr(ie);
        const double dx = re[0] - ac[0];
        const double dy = re[1] - ac[1];
        const double dz = re[2] - ac[2];
        const double r = std::max(1e-12, std::sqrt(dx * dx + dy * dy + dz * dz));
        two_sum_add(sum, comp, -z_eff / r);
      }
    }
  }
  return sum + comp;
}

CoreLocalEwaldHook LocalECPTable::make_ewald_hook() const {
  CoreLocalEwaldHook hk;
  if (!active()) return hk;
  hk.r_cut_max = r_cut_max_;
  hk.atom_indices.reserve(entries_.size());
  for (const auto& ae : entries_) {
    hk.atom_indices.push_back(ae.atom_idx);
  }
  LocalECPTable copy_self = *this;
  hk.eval_common = [copy_self](std::size_t loc_i, double r, double r2, double gamma) -> double {
    // -Z_eff * erfc(gamma * r) / r + U_loc(r) = (-Z_eff / r + U_loc(r)) + Z_eff * erf(gamma * r) / r
    const double z_eff = copy_self.entries()[loc_i].z_eff;
    return copy_self.eval_coulomb_plus_local_single(loc_i, r, r2) +
           z_eff * erf_over_r_exact(r, r2, gamma);
  };
  hk.eval_local_only = [copy_self](std::size_t loc_i, double r, double r2) -> double {
    return copy_self.eval_u_loc_single(loc_i, r, r2);
  };
  return hk;
}

// =============================================================================
// NonlocalECPTable
// =============================================================================

NonlocalECPTable::NonlocalECPTable(const SystemSpec& sys,
                                   const std::vector<const ECPAtomSpec*>& per_atom_specs,
                                   const PPOptions& opts)
    : sys_(sys), opts_(opts) {
  const std::size_t na = sys_.atoms.size();
  if (per_atom_specs.size() != na) return;

  for (std::size_t ia = 0; ia < na; ++ia) {
    const ECPAtomSpec* sp = per_atom_specs[ia];
    if (!sp) continue;

    int l_max = -1;
    for (const auto& t : sp->terms) {
      if (t.l >= 0 && t.coeff != 0.0) {
        l_max = std::max(l_max, t.l);
      }
    }
    if (l_max < 0) continue;
    if (l_max >= 16) {
      throw std::invalid_argument(
          "NonlocalECPTable: l_max >= 16 exceeds fixed channel capacity");
    }

    AtomChannelEntry ace;
    ace.atom_idx = ia;
    ace.l_max = l_max;
    ace.n_channels = l_max + 1;
    ace.channel_terms.resize(static_cast<std::size_t>(ace.n_channels));

    for (const auto& t : sp->terms) {
      if (t.l >= 0 && t.coeff != 0.0) {
        ace.channel_terms[static_cast<std::size_t>(t.l)].push_back(t);
      }
    }

    // Exact per-channel cutoff using (2*l + 1) weight scale (matching ferminet/utils/pseudopotential.py)
    const double cut_tol = (opts_.cutoff_tol > 0.0) ? opts_.cutoff_tol : 1e-14;
    for (int l = 0; l < ace.n_channels; ++l) {
      const auto& ch = ace.channel_terms[static_cast<std::size_t>(l)];
      if (ch.empty()) continue;
      const double eff_tol =
          cut_tol / (static_cast<double>(2 * l + 1) * static_cast<double>(ch.size()));
      for (const auto& t : ch) {
        ace.r_cut = std::max(ace.r_cut, solve_primitive_cutoff(t.coeff, t.alpha, t.n, eff_tol));
      }
    }

    max_channels_ = std::max(max_channels_, ace.n_channels);
    atoms_.push_back(std::move(ace));
  }

  if (atoms_.empty()) return;

  // Build deduplicated quadrature rules
  std::string qspec = opts_.quad_rule;
  for (auto& ch : qspec) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  const bool is_auto = (qspec == "auto");

  auto get_or_add_rule = [&](const std::string& nm) -> std::size_t {
    QuadratureRule r = get_quadrature_rule(nm);
    for (std::size_t i = 0; i < rules_.size(); ++i) {
      if (rules_[i].name == r.name) return i;
    }
    rules_.push_back(std::move(r));
    return rules_.size() - 1;
  };

  atom_core_rule_idx_.resize(atoms_.size());
  for (std::size_t k = 0; k < atoms_.size(); ++k) {
    const std::string rname =
        is_auto ? select_core_quad_rule_name(atoms_[k].l_max) : opts_.quad_rule;
    atom_core_rule_idx_[k] = get_or_add_rule(rname);
  }
  if (opts_.adaptive_quad) {
    outer_rule_idx_ = get_or_add_rule(opts_.outer_quad_rule);
  }

  // Precompute LLL PBC image shifts if periodic
  pbc_enabled_ = sys_.pbc.enabled;
  if (pbc_enabled_) {
    lll_reduce_basis(sys_.pbc.lattice.data(), A_lll_.data(), nullptr, inv_A_lll_.data(), 0.75);
    double max_rc = 0.0;
    for (const auto& a : atoms_) max_rc = std::max(max_rc, a.r_cut);
    pbc_shifts_ = compute_pbc_lattice_shifts(A_lll_.data(), max_rc, true);
  } else {
    pbc_shifts_.push_back({0.0, 0.0, 0.0});
  }
}

void NonlocalECPTable::eval_radial_channels(std::size_t nl_atom_idx,
                                            double r,
                                            double r2,
                                            double* v_out) const noexcept {
  const AtomChannelEntry& ace = atoms_[nl_atom_idx];
  const double r_safe = std::max(r, 1e-12);
  for (int l = 0; l < ace.n_channels; ++l) {
    double sum = 0.0;
    for (const auto& t : ace.channel_terms[static_cast<std::size_t>(l)]) {
      const double e = std::exp(-t.alpha * r2);
      switch (t.n) {
        case 0: sum += t.coeff * e / (r_safe * r_safe); break;
        case 1: sum += t.coeff * e / r_safe; break;
        case 2: sum += t.coeff * e; break;
        case 3: sum += t.coeff * r * e; break;
        default: sum += t.coeff * int_pow_pos(r, r2, t.n - 2) * e; break;
      }
    }
    v_out[l] = sum;
  }
}

std::complex<double> NonlocalECPTable::eval_walker(const Wavefunction& wf,
                                                   core::ConstMatrixView R,
                                                   core::PCG64& rng,
                                                   core::Arena& arena,
                                                   const PsiVal* denom_psi,
                                                   const double* grad_phase,
                                                   const double* fixed_so3_rotations) const {
  if (!active()) return {0.0, 0.0};

  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);
  const bool is_complex = wf.is_complex();

  core::ArenaScope scope(arena);

  const bool use_se = wf.supports_single_electron() && (wf.num_states() == 1);
  std::unique_ptr<SingleElectronState> se_state;
  PsiVal denom{};
  if (use_se) {
    se_state = wf.init_single_electron(R_ne_x_3, arena);
    denom = (denom_psi != nullptr) ? *denom_psi : se_state->current_psi;
  } else {
    denom = (denom_psi != nullptr) ? *denom_psi : wf.eval_log_psi(R_ne_x_3, arena);
  }

  const bool valid_denom =
      is_complex ? std::isfinite(denom.log_abs)
                 : (std::isfinite(denom.log_abs) && denom.sign_or_phase != 0.0);
  if (!valid_denom) {
    return {0.0, 0.0};
  }

  // Enumerate & prescreen candidate (electron, nl_atom, image) pairs directly on Arena (zero padding!)
  struct ActivePair {
    std::size_t elec_idx;
    std::size_t nl_atom_idx;
    std::size_t orig_pair_id;
    std::size_t rule_idx;
    double dx, dy, dz;
    double r;
    double w_raw;
    double scale_rr;
  };

  const std::size_t n_nl = atoms_.size();
  const std::size_t n_img = pbc_shifts_.size();
  const std::size_t max_pairs = ne * n_nl * n_img;
  ActivePair* pairs = arena.alloc<ActivePair>(max_pairs);
  double* v_store = arena.alloc_zero<double>(max_pairs * static_cast<std::size_t>(max_channels_));

  std::size_t n_cand = 0;
  std::size_t orig_id = 0;
  for (std::size_t ie = 0; ie < ne; ++ie) {
    const double* re = R_ne_x_3.row_ptr(ie);
    for (std::size_t ia_nl = 0; ia_nl < n_nl; ++ia_nl) {
      const AtomChannelEntry& ace = atoms_[ia_nl];
      const auto& ac = sys_.atoms[ace.atom_idx].coords;
      double dx0 = re[0] - ac[0];
      double dy0 = re[1] - ac[1];
      double dz0 = re[2] - ac[2];
      if (pbc_enabled_) {
        const double d_in[3] = {dx0, dy0, dz0};
        const auto dw = reduce_to_centered_cell(d_in, A_lll_.data(), inv_A_lll_.data());
        dx0 = dw[0];
        dy0 = dw[1];
        dz0 = dw[2];
      }

      for (std::size_t im = 0; im < n_img; ++im, ++orig_id) {
        const double dx = dx0 + pbc_shifts_[im][0];
        const double dy = dy0 + pbc_shifts_[im][1];
        const double dz = dz0 + pbc_shifts_[im][2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (opts_.cutoff_tol > 0.0 && r2 > ace.r_cut * ace.r_cut) {
          continue;
        }
        const double r = std::sqrt(r2);
        double* v_ch = v_store + n_cand * static_cast<std::size_t>(max_channels_);
        eval_radial_channels(ia_nl, r, r2, v_ch);

        double w_pair = 0.0;
        for (int l = 0; l < ace.n_channels; ++l) {
          w_pair += static_cast<double>(2 * l + 1) * std::abs(v_ch[l]);
        }
        if (opts_.cutoff_tol > 0.0 && !(w_pair > opts_.cutoff_tol)) {
          continue;
        }

        std::size_t r_idx = atom_core_rule_idx_[ia_nl];
        if (opts_.adaptive_quad && w_pair <= std::max(opts_.adaptive_v_threshold, opts_.cutoff_tol)) {
          r_idx = outer_rule_idx_;
        }

        pairs[n_cand] = ActivePair{ie, ia_nl, orig_id, r_idx, dx, dy, dz, r, w_pair, 1.0};
        ++n_cand;
      }
    }
  }

  if (n_cand == 0) {
    return {0.0, 0.0};
  }

  // Optional systematic Russian Roulette on weak tail pairs (`w_raw < russian_roulette_tol`)
  if (opts_.russian_roulette_tol > 0.0 && fixed_so3_rotations == nullptr) {
    const double tau = opts_.russian_roulette_tol;
    const double u0 = rng.uniform_01();
    double cs = 0.0;
    std::size_t write_k = 0;
    for (std::size_t k = 0; k < n_cand; ++k) {
      if (pairs[k].w_raw >= tau) {
        if (write_k != k) {
          pairs[write_k] = pairs[k];
          std::memcpy(v_store + write_k * static_cast<std::size_t>(max_channels_),
                      v_store + k * static_cast<std::size_t>(max_channels_),
                      static_cast<std::size_t>(max_channels_) * sizeof(double));
        }
        ++write_k;
      } else if (pairs[k].w_raw > 0.0) {
        const double cs_prev = cs;
        cs += pairs[k].w_raw / tau;
        if (std::floor(cs + u0) > std::floor(cs_prev + u0)) {
          ActivePair survived = pairs[k];
          survived.scale_rr = tau / survived.w_raw;
          pairs[write_k] = survived;
          double* vd = v_store + write_k * static_cast<std::size_t>(max_channels_);
          const double* vs = v_store + k * static_cast<std::size_t>(max_channels_);
          for (int l = 0; l < max_channels_; ++l) {
            vd[l] = vs[l] * survived.scale_rr;
          }
          ++write_k;
        }
      }
    }
    n_cand = write_k;
  }

  // Evaluate compacted pairs grouped by electron `ie` so all quadrature points across multiple
  // active atoms for the same electron batch into ONE `ratios_single_electron_batch` call!
  std::size_t max_nq = 0;
  for (const auto& rl : rules_) max_nq = std::max(max_nq, rl.num_points());

  core::MatrixView<double> r_trial_fallback;
  if (!use_se) {
    r_trial_fallback = core::make_arena_matrix<double>(arena, ne, 3, false);
    std::memcpy(r_trial_fallback.data(), R_ne_x_3.data(), ne * 3 * sizeof(double));
  }

  const bool allow_phase_cv = opts_.phase_control_variate && is_complex && (grad_phase != nullptr);

  std::complex<double> total(0.0, 0.0);
  std::size_t k = 0;
  while (k < n_cand) {
    const std::size_t ie = pairs[k].elec_idx;
    std::size_t k_end = k + 1;
    std::size_t total_q_for_elec = rules_[pairs[k].rule_idx].num_points();
    while (k_end < n_cand && pairs[k_end].elec_idx == ie) {
      total_q_for_elec += rules_[pairs[k_end].rule_idx].num_points();
      ++k_end;
    }

    core::ArenaScope e_scope(arena);
    core::MatrixView<double> cand_pos =
        core::make_arena_matrix<double>(arena, total_q_for_elec, 3, false);
    double* all_dirs = arena.alloc<double>(total_q_for_elec * 3);
    PsiVal* all_ratios = arena.alloc<PsiVal>(total_q_for_elec);

    const double* orig_re = R_ne_x_3.row_ptr(ie);
    std::size_t q_off = 0;
    for (std::size_t p = k; p < k_end; ++p) {
      const ActivePair& ap = pairs[p];
      const QuadratureRule& rule = rules_[ap.rule_idx];
      const std::size_t nq = rule.num_points();

      double rot[9];
      if (fixed_so3_rotations != nullptr) {
        std::memcpy(rot, fixed_so3_rotations + 9 * ap.orig_pair_id, 9 * sizeof(double));
      } else {
        sample_so3_quaternion(rng, rot);
      }

      const double* u_pts = rule.points.data();
      for (std::size_t q = 0; q < nq; ++q) {
        const double ux = u_pts[3 * q + 0];
        const double uy = u_pts[3 * q + 1];
        const double uz = u_pts[3 * q + 2];
        // dirs = rot * u_nodes (matching jnp.einsum('cij,qj->cqi', rot_c, u_nodes))
        const double dir_x = rot[0] * ux + rot[1] * uy + rot[2] * uz;
        const double dir_y = rot[3] * ux + rot[4] * uy + rot[5] * uz;
        const double dir_z = rot[6] * ux + rot[7] * uy + rot[8] * uz;

        double* dq = all_dirs + 3 * (q_off + q);
        dq[0] = dir_x;
        dq[1] = dir_y;
        dq[2] = dir_z;

        double* np_q = cand_pos.row_ptr(q_off + q);
        np_q[0] = orig_re[0] + (ap.r * dir_x - ap.dx);
        np_q[1] = orig_re[1] + (ap.r * dir_y - ap.dy);
        np_q[2] = orig_re[2] + (ap.r * dir_z - ap.dz);
      }
      q_off += nq;
    }

    if (use_se) {
      wf.ratios_single_electron_batch(*se_state, ie, cand_pos, all_ratios, arena);
    } else {
      for (std::size_t q = 0; q < total_q_for_elec; ++q) {
        std::memcpy(r_trial_fallback.row_ptr(ie), cand_pos.row_ptr(q), 3 * sizeof(double));
        const PsiVal num = wf.eval_log_psi(r_trial_fallback, arena);
        all_ratios[q] = PsiVal::ratio(num, denom);
      }
      std::memcpy(r_trial_fallback.row_ptr(ie), orig_re, 3 * sizeof(double));
    }

    double* cos_th = arena.alloc<double>(max_nq);
    double* k_cq = arena.alloc<double>(max_nq);
    std::complex<double>* cv_nodes =
        allow_phase_cv ? arena.alloc<std::complex<double>>(max_nq) : nullptr;

    q_off = 0;
    for (std::size_t p = k; p < k_end; ++p) {
      const ActivePair& ap = pairs[p];
      const AtomChannelEntry& ace = atoms_[ap.nl_atom_idx];
      const QuadratureRule& rule = rules_[ap.rule_idx];
      const std::size_t nq = rule.num_points();
      const double* v_ch = v_store + p * static_cast<std::size_t>(max_channels_);
      const double* dirs_p = all_dirs + 3 * q_off;
      const PsiVal* ratios_p = all_ratios + q_off;

      double r_hat[3] = {0.0, 0.0, 1.0};
      if (ap.r > 1e-12) {
        const double inv_r = 1.0 / ap.r;
        r_hat[0] = ap.dx * inv_r;
        r_hat[1] = ap.dy * inv_r;
        r_hat[2] = ap.dz * inv_r;
      }

      for (std::size_t q = 0; q < nq; ++q) {
        const double* dq = dirs_p + 3 * q;
        cos_th[q] = std::clamp(r_hat[0] * dq[0] + r_hat[1] * dq[1] + r_hat[2] * dq[2], -1.0, 1.0);
      }

      eval_legendre_fused_kernel(
          cos_th, nq, v_ch, ace.n_channels, rule.weights.data(), k_cq);

      const bool centered =
          opts_.use_expm1_centering && (allow_phase_cv || rule.degree >= ace.n_channels - 1);

      if (allow_phase_cv) {
        std::complex<double> exact_cv(0.0, 0.0);
        compute_phase_cv_pair(ap.r, r_hat, dirs_p, nq, v_ch, ace.n_channels,
                              grad_phase + 3 * ie, centered, exact_cv, cv_nodes);
        std::complex<double> weighted(0.0, 0.0);
        for (std::size_t q = 0; q < nq; ++q) {
          const auto rt = ratio_term_from_psi_ratio(
              ratios_p[q], is_complex, centered, opts_.log_ratio_clip);
          weighted += k_cq[q] * (rt - cv_nodes[q]);
        }
        total += exact_cv + weighted;
      } else {
        std::complex<double> weighted(0.0, 0.0);
        for (std::size_t q = 0; q < nq; ++q) {
          const auto rt = ratio_term_from_psi_ratio(
              ratios_p[q], is_complex, centered, opts_.log_ratio_clip);
          weighted += k_cq[q] * rt;
        }
        if (centered) {
          weighted += std::complex<double>(v_ch[0], 0.0);
        }
        total += weighted;
      }

      q_off += nq;
    }

    k = k_end;
  }

  return total;
}

void NonlocalECPTable::eval_walker_states(const Wavefunction& wf,
                                          core::ConstMatrixView R,
                                          core::PCG64& rng,
                                          core::Arena& arena,
                                          const PsiVal* denom_states,
                                          const core::ConstMatrixView& grad_phase_s_x_d,
                                          std::complex<double>* vnl_per_state_out) const {
  const std::size_t S = wf.num_states();
  for (std::size_t s = 0; s < S; ++s) {
    vnl_per_state_out[s] = {0.0, 0.0};
  }
  if (!active() || S == 0) return;

  if (S == 1) {
    const double* gp = grad_phase_s_x_d.empty() ? nullptr : grad_phase_s_x_d.row_ptr(0);
    vnl_per_state_out[0] = eval_walker(wf, R, rng, arena, denom_states, gp, nullptr);
    return;
  }

  const std::size_t ne = sys_.num_electrons();
  assert(R.size() == ne * 3);
  const core::ConstMatrixView R_ne_x_3(R.data(), ne, 3);
  const bool is_complex = wf.is_complex();

  core::ArenaScope scope(arena);
  PsiVal* denoms = arena.alloc<PsiVal>(S);
  if (denom_states != nullptr) {
    std::memcpy(denoms, denom_states, S * sizeof(PsiVal));
  } else {
    wf.eval_states_log_psi(R_ne_x_3, denoms, arena);
  }

  core::MatrixView<double> r_trial = core::make_arena_matrix<double>(arena, ne, 3, false);
  std::memcpy(r_trial.data(), R_ne_x_3.data(), ne * 3 * sizeof(double));
  PsiVal* nums = arena.alloc<PsiVal>(S);

  const std::size_t n_nl = atoms_.size();
  const std::size_t n_img = pbc_shifts_.size();
  double v_ch[16];
  const bool allow_phase_cv = opts_.phase_control_variate && is_complex && !grad_phase_s_x_d.empty();

  for (std::size_t ie = 0; ie < ne; ++ie) {
    const double* re = R_ne_x_3.row_ptr(ie);
    for (std::size_t ia_nl = 0; ia_nl < n_nl; ++ia_nl) {
      const AtomChannelEntry& ace = atoms_[ia_nl];
      assert(ace.n_channels <= 16);
      const auto& ac = sys_.atoms[ace.atom_idx].coords;
      double dx0 = re[0] - ac[0];
      double dy0 = re[1] - ac[1];
      double dz0 = re[2] - ac[2];
      if (pbc_enabled_) {
        const double d_in[3] = {dx0, dy0, dz0};
        const auto dw = reduce_to_centered_cell(d_in, A_lll_.data(), inv_A_lll_.data());
        dx0 = dw[0];
        dy0 = dw[1];
        dz0 = dw[2];
      }

      for (std::size_t im = 0; im < n_img; ++im) {
        const double dx = dx0 + pbc_shifts_[im][0];
        const double dy = dy0 + pbc_shifts_[im][1];
        const double dz = dz0 + pbc_shifts_[im][2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (opts_.cutoff_tol > 0.0 && r2 > ace.r_cut * ace.r_cut) continue;

        const double r = std::sqrt(r2);
        eval_radial_channels(ia_nl, r, r2, v_ch);
        double w_pair = 0.0;
        for (int l = 0; l < ace.n_channels; ++l) {
          w_pair += static_cast<double>(2 * l + 1) * std::abs(v_ch[l]);
        }
        if (opts_.cutoff_tol > 0.0 && !(w_pair > opts_.cutoff_tol)) continue;

        std::size_t r_idx = atom_core_rule_idx_[ia_nl];
        if (opts_.adaptive_quad && w_pair <= std::max(opts_.adaptive_v_threshold, opts_.cutoff_tol)) {
          r_idx = outer_rule_idx_;
        }
        const QuadratureRule& rule = rules_[r_idx];
        const std::size_t nq = rule.num_points();

        double rot[9];
        sample_so3_quaternion(rng, rot);

        double r_hat[3] = {0.0, 0.0, 1.0};
        if (r > 1e-12) {
          r_hat[0] = dx / r;
          r_hat[1] = dy / r;
          r_hat[2] = dz / r;
        }

        core::ArenaScope p_scope(arena);
        double* dirs = arena.alloc<double>(nq * 3);
        double* cos_th = arena.alloc<double>(nq);
        double* k_cq = arena.alloc<double>(nq);
        PsiVal* ratios_s_x_nq = arena.alloc<PsiVal>(S * nq);

        const double* u_pts = rule.points.data();
        for (std::size_t q = 0; q < nq; ++q) {
          const double ux = u_pts[3 * q + 0];
          const double uy = u_pts[3 * q + 1];
          const double uz = u_pts[3 * q + 2];
          const double dir_x = rot[0] * ux + rot[1] * uy + rot[2] * uz;
          const double dir_y = rot[3] * ux + rot[4] * uy + rot[5] * uz;
          const double dir_z = rot[6] * ux + rot[7] * uy + rot[8] * uz;
          dirs[3 * q + 0] = dir_x;
          dirs[3 * q + 1] = dir_y;
          dirs[3 * q + 2] = dir_z;
          cos_th[q] = std::clamp(
              r_hat[0] * dir_x + r_hat[1] * dir_y + r_hat[2] * dir_z, -1.0, 1.0);

          double* tr = r_trial.row_ptr(ie);
          tr[0] = re[0] + (r * dir_x - dx);
          tr[1] = re[1] + (r * dir_y - dy);
          tr[2] = re[2] + (r * dir_z - dz);
          wf.eval_states_log_psi(r_trial, nums, arena);
          for (std::size_t s = 0; s < S; ++s) {
            ratios_s_x_nq[s * nq + q] = PsiVal::ratio(nums[s], denoms[s]);
          }
        }
        std::memcpy(r_trial.row_ptr(ie), re, 3 * sizeof(double));

        eval_legendre_fused_kernel(
            cos_th, nq, v_ch, ace.n_channels, rule.weights.data(), k_cq);
        const bool centered =
            opts_.use_expm1_centering && (allow_phase_cv || rule.degree >= ace.n_channels - 1);

        std::complex<double>* cv_nodes =
            allow_phase_cv ? arena.alloc<std::complex<double>>(nq) : nullptr;
        for (std::size_t s = 0; s < S; ++s) {
          const bool ok_s =
              is_complex ? std::isfinite(denoms[s].log_abs)
                         : (std::isfinite(denoms[s].log_abs) && denoms[s].sign_or_phase != 0.0);
          if (!ok_s) continue;
          if (allow_phase_cv) {
            std::complex<double> exact_cv(0.0, 0.0);
            compute_phase_cv_pair(r, r_hat, dirs, nq, v_ch, ace.n_channels,
                                  grad_phase_s_x_d.row_ptr(s) + 3 * ie, centered,
                                  exact_cv, cv_nodes);
            std::complex<double> weighted(0.0, 0.0);
            for (std::size_t q = 0; q < nq; ++q) {
              const auto rt = ratio_term_from_psi_ratio(
                  ratios_s_x_nq[s * nq + q], is_complex, centered, opts_.log_ratio_clip);
              weighted += k_cq[q] * (rt - cv_nodes[q]);
            }
            vnl_per_state_out[s] += exact_cv + weighted;
          } else {
            std::complex<double> weighted(0.0, 0.0);
            for (std::size_t q = 0; q < nq; ++q) {
              const auto rt = ratio_term_from_psi_ratio(
                  ratios_s_x_nq[s * nq + q], is_complex, centered, opts_.log_ratio_clip);
              weighted += k_cq[q] * rt;
            }
            if (centered) weighted += std::complex<double>(v_ch[0], 0.0);
            vnl_per_state_out[s] += weighted;
          }
        }
      }
    }
  }
}

}  // namespace ferminet::ham
