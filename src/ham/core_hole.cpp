#include "ferminet/ham/core_hole.hpp"
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/hf.hpp"
#include "tables_internal.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "ferminet/core/linalg.hpp"

namespace ferminet::ham {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;
constexpr double kSqrt2 = 1.414213562373095048801688724209698079;
constexpr double kSqrt2OverPi = 0.797884560802865355879892119868763737;

std::string lower_copy(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::vector<std::array<double, 3>> fibonacci_sphere(int n) {
  std::vector<std::array<double, 3>> dirs(static_cast<std::size_t>(n));
  const double golden_angle = kPi * (1.0 + std::sqrt(5.0));
  for (int i = 0; i < n; ++i) {
    const double fi = static_cast<double>(i) + 0.5;
    const double cos_phi = 1.0 - 2.0 * fi / static_cast<double>(n);
    const double sin_phi = std::sqrt(std::max(0.0, 1.0 - cos_phi * cos_phi));
    const double theta = golden_angle * fi;
    dirs[static_cast<std::size_t>(i)] = {
        std::cos(theta) * sin_phi,
        std::sin(theta) * sin_phi,
        cos_phi,
    };
  }
  return dirs;
}

std::vector<double> geomspace(double start, double stop, int count) {
  std::vector<double> out(static_cast<std::size_t>(count));
  const double ls = std::log(start);
  const double le = std::log(stop);
  if (count == 1) {
    out[0] = start;
    return out;
  }
  const double step = (le - ls) / static_cast<double>(count - 1);
  for (int i = 0; i < count; ++i) {
    out[static_cast<std::size_t>(i)] = std::exp(ls + step * static_cast<double>(i));
  }
  out.front() = start;
  out.back() = stop;
  return out;
}

double trapezoid(const std::vector<double>& y, const std::vector<double>& x) noexcept {
  if (x.size() < 2) return 0.0;
  double acc = 0.0;
  for (std::size_t i = 0; i + 1 < x.size(); ++i) {
    acc += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
  }
  return acc;
}

/// Exact NumPy `np.gradient(x)` for a 1D array `x` (central differences interior, 1-sided endpoints).
std::vector<double> gradient_1d(const std::vector<double>& x) {
  const std::size_t n = x.size();
  std::vector<double> g(n, 0.0);
  if (n < 2) return g;
  g[0] = x[1] - x[0];
  g[n - 1] = x[n - 1] - x[n - 2];
  for (std::size_t i = 1; i + 1 < n; ++i) {
    g[i] = 0.5 * (x[i + 1] - x[i - 1]);
  }
  return g;
}

/// Lawson-Hanson active-set non-negative least squares (`min_{w >= 0} ||A w - b||_2^2`)
/// for small dense systems (`A` is `M x K` row-major, `K <= 64`).
std::vector<double> solve_nnls(const std::vector<double>& A,
                               const std::vector<double>& b,
                               std::size_t M,
                               std::size_t K) {
  std::vector<double> w(K, 0.0);
  std::vector<bool> passive(K, false);
  std::vector<double> r(M, 0.0);
  std::vector<double> grad(K, 0.0);

  const int max_outer = static_cast<int>(10 * K + 30);
  for (int outer = 0; outer < max_outer; ++outer) {
    // Residual r = b - A w
    for (std::size_t m = 0; m < M; ++m) {
      double aw = 0.0;
      const double* row = A.data() + m * K;
      for (std::size_t k = 0; k < K; ++k) aw += row[k] * w[k];
      r[m] = b[m] - aw;
    }
    // Gradient g = A^T r
    double max_g = 0.0;
    std::size_t best_j = K;
    for (std::size_t k = 0; k < K; ++k) {
      double gk = 0.0;
      for (std::size_t m = 0; m < M; ++m) gk += A[m * K + k] * r[m];
      grad[k] = gk;
      if (!passive[k] && gk > max_g) {
        max_g = gk;
        best_j = k;
      }
    }
    if (best_j == K || max_g <= 1e-12) {
      break;
    }
    passive[best_j] = true;

    for (int inner = 0; inner < max_outer; ++inner) {
      std::vector<std::size_t> p_idx;
      for (std::size_t k = 0; k < K; ++k) {
        if (passive[k]) p_idx.push_back(k);
      }
      const std::size_t np = p_idx.size();
      if (np == 0) break;

      core::Tensor<double> G({np, np}, true);
      std::vector<double> rhs(np, 0.0);
      for (std::size_t a = 0; a < np; ++a) {
        const std::size_t ka = p_idx[a];
        double ra = 0.0;
        for (std::size_t m = 0; m < M; ++m) ra += A[m * K + ka] * b[m];
        rhs[a] = ra;
        for (std::size_t c = a; c < np; ++c) {
          const std::size_t kc = p_idx[c];
          double s = 0.0;
          for (std::size_t m = 0; m < M; ++m) s += A[m * K + ka] * A[m * K + kc];
          G(a, c) = s;
          G(c, a) = s;
        }
      }

      std::vector<double> sp(np, 0.0);
      int info = core::linalg::cholesky_solve_vec(G.matrix_view(), rhs.data(), sp.data(), 0.0);
      if (info != 0) {
        info = core::linalg::cholesky_solve_vec(G.matrix_view(), rhs.data(), sp.data(), 1e-12);
      }
      if (info != 0) {
        passive[best_j] = false;
        break;
      }

      std::vector<double> s_full(K, 0.0);
      double min_sp = std::numeric_limits<double>::infinity();
      for (std::size_t a = 0; a < np; ++a) {
        s_full[p_idx[a]] = sp[a];
        if (sp[a] < min_sp) min_sp = sp[a];
      }

      if (min_sp > 0.0) {
        w = std::move(s_full);
        break;
      }

      double alpha = 1.0;
      for (std::size_t a = 0; a < np; ++a) {
        const std::size_t k = p_idx[a];
        if (s_full[k] <= 0.0) {
          const double denom = w[k] - s_full[k];
          if (denom > 0.0) {
            alpha = std::min(alpha, w[k] / denom);
          }
        }
      }
      for (std::size_t k = 0; k < K; ++k) {
        w[k] += alpha * (s_full[k] - w[k]);
        if (passive[k] && w[k] <= 1e-15) {
          w[k] = 0.0;
          passive[k] = false;
        }
      }
    }
  }
  return w;
}

/// 1D McMurchie-Davidson Hermite expansion table `E[i][j][t]` for exact GTO overlap integrals.
struct Hermite1DOvlp {
  int i_max = 0;
  int j_max = 0;
  int t_stride = 1;
  std::vector<double> data;

  Hermite1DOvlp(int im, int jm, double a, double b, double Ax, double Bx)
      : i_max(im), j_max(jm), t_stride(im + jm + 1) {
    data.assign(static_cast<std::size_t>((im + 1) * (jm + 1) * t_stride), 0.0);
    const double p = a + b;
    const double inv_2p = 0.5 / p;
    const double mu = (a * b) / p;
    const double Px = (a * Ax + b * Bx) / p;
    const double XPA = Px - Ax;
    const double XPB = Px - Bx;
    const double XAB = Ax - Bx;

    at(0, 0, 0) = std::exp(-mu * XAB * XAB);
    for (int i = 0; i < im; ++i) {
      for (int t = 0; t <= i + 1; ++t) {
        const double tm1 = (t > 0) ? at(i, 0, t - 1) : 0.0;
        const double t0 = (t <= i) ? at(i, 0, t) : 0.0;
        const double tp1 = (t + 1 <= i) ? at(i, 0, t + 1) : 0.0;
        at(i + 1, 0, t) = inv_2p * tm1 + XPA * t0 + static_cast<double>(t + 1) * tp1;
      }
    }
    for (int i = 0; i <= im; ++i) {
      for (int j = 0; j < jm; ++j) {
        for (int t = 0; t <= i + j + 1; ++t) {
          const double tm1 = (t > 0) ? at(i, j, t - 1) : 0.0;
          const double t0 = (t <= i + j) ? at(i, j, t) : 0.0;
          const double tp1 = (t + 1 <= i + j) ? at(i, j, t + 1) : 0.0;
          at(i, j + 1, t) = inv_2p * tm1 + XPB * t0 + static_cast<double>(t + 1) * tp1;
        }
      }
    }
  }

  double& at(int i, int j, int t) noexcept {
    return data[static_cast<std::size_t>((i * (j_max + 1) + j) * t_stride + t)];
  }
  double at(int i, int j, int t) const noexcept {
    return data[static_cast<std::size_t>((i * (j_max + 1) + j) * t_stride + t)];
  }
};

struct CartTriplet {
  int lx = 0;
  int ly = 0;
  int lz = 0;
};

std::vector<CartTriplet> cart_triplets(int l) {
  std::vector<CartTriplet> out;
  out.reserve(static_cast<std::size_t>((l + 1) * (l + 2) / 2));
  for (int lx = l; lx >= 0; --lx) {
    for (int ly = l - lx; ly >= 0; --ly) {
      out.push_back(CartTriplet{lx, ly, l - lx - ly});
    }
  }
  return out;
}

inline std::complex<double> psi_ratio_to_complex(const PsiVal& ratio, double log_ratio_clip) noexcept {
  if (!ratio.is_complex) {
    if (!std::isfinite(ratio.sign_or_phase) || ratio.sign_or_phase == 0.0 ||
        !std::isfinite(ratio.log_abs)) {
      return {0.0, 0.0};
    }
    double dlog = ratio.log_abs;
    if (log_ratio_clip > 0.0) {
      dlog = std::min(dlog, log_ratio_clip);
    }
    return {ratio.sign_or_phase * std::exp(dlog), 0.0};
  }
  if (!std::isfinite(ratio.log_abs) || !std::isfinite(ratio.sign_or_phase)) {
    return {0.0, 0.0};
  }
  double dlog = ratio.log_abs;
  if (log_ratio_clip > 0.0) {
    dlog = std::min(dlog, log_ratio_clip);
  }
  const double mag = std::exp(dlog);
  return {mag * std::cos(ratio.sign_or_phase), mag * std::sin(ratio.sign_or_phase)};
}

}  // namespace

// =============================================================================
// Enum Parsing
// =============================================================================

CoreHoleEstimatorKind parse_core_hole_estimator(const std::string& name) {
  const std::string n = lower_copy(name);
  if (n == "quadrature") return CoreHoleEstimatorKind::kQuadrature;
  if (n == "importance") return CoreHoleEstimatorKind::kImportance;
  if (n == "stratified") return CoreHoleEstimatorKind::kStratified;
  throw std::invalid_argument(
      "Unknown core_hole.estimator '" + name + "' (expected quadrature, importance, or stratified)");
}

const char* core_hole_estimator_name(CoreHoleEstimatorKind kind) noexcept {
  switch (kind) {
    case CoreHoleEstimatorKind::kQuadrature: return "quadrature";
    case CoreHoleEstimatorKind::kImportance: return "importance";
    case CoreHoleEstimatorKind::kStratified: return "stratified";
  }
  return "quadrature";
}

// =============================================================================
// GaussianMixtureProposalSpec
// =============================================================================

void GaussianMixtureProposalSpec::validate() const {
  if (weights.empty() || weights.size() != sigmas.size()) {
    throw std::invalid_argument("GaussianMixtureProposalSpec: weights and sigmas must be non-empty and equal length");
  }
  double sum_w = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (!std::isfinite(weights[i]) || weights[i] <= 0.0) {
      throw std::invalid_argument("GaussianMixtureProposalSpec: weights must be finite and positive");
    }
    if (!std::isfinite(sigmas[i]) || sigmas[i] <= 0.0) {
      throw std::invalid_argument("GaussianMixtureProposalSpec: sigmas must be finite and positive");
    }
    sum_w += weights[i];
  }
  if (std::abs(sum_w - 1.0) > 1e-6) {
    throw std::invalid_argument("GaussianMixtureProposalSpec: weights must sum to 1");
  }
}

double GaussianMixtureProposalSpec::log_density(const double u[3]) const noexcept {
  const double r2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
  const std::size_t K = weights.size();
  double max_lc = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    const double s2 = sigmas[k] * sigmas[k];
    const double lc = std::log(weights[k]) - 1.5 * std::log(kTwoPi * s2) - r2 / (2.0 * s2);
    if (lc > max_lc) max_lc = lc;
  }
  double sum_exp = 0.0;
  for (std::size_t k = 0; k < K; ++k) {
    const double s2 = sigmas[k] * sigmas[k];
    const double lc = std::log(weights[k]) - 1.5 * std::log(kTwoPi * s2) - r2 / (2.0 * s2);
    sum_exp += std::exp(lc - max_lc);
  }
  return max_lc + std::log(sum_exp);
}

double GaussianMixtureProposalSpec::density_r(double r) const noexcept {
  const double r2 = r * r;
  double acc = 0.0;
  for (std::size_t k = 0; k < weights.size(); ++k) {
    const double s2 = sigmas[k] * sigmas[k];
    const double norm = std::pow(kTwoPi * s2, -1.5);
    acc += weights[k] * norm * std::exp(-r2 / (2.0 * s2));
  }
  return acc;
}

double GaussianMixtureProposalSpec::radial_cdf(double r) const noexcept {
  if (r <= 0.0) return 0.0;
  double acc = 0.0;
  for (std::size_t k = 0; k < weights.size(); ++k) {
    const double x = r / sigmas[k];
    const double cdf_k = std::erf(x / kSqrt2) - kSqrt2OverPi * x * std::exp(-0.5 * x * x);
    acc += weights[k] * cdf_k;
  }
  return acc;
}

double GaussianMixtureProposalSpec::radial_inverse_cdf(double u, int iterations) const noexcept {
  double max_sig = 0.0;
  for (double s : sigmas) {
    if (s > max_sig) max_sig = s;
  }
  double lo = 0.0;
  double hi = 12.0 * max_sig;
  for (int it = 0; it < iterations; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (radial_cdf(mid) < u) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

void GaussianMixtureProposalSpec::sample_u(core::PCG64& rng, double u_out[3]) const noexcept {
  const double u_cat = rng.uniform_01();
  std::size_t comp = weights.size() - 1;
  double cdf = 0.0;
  for (std::size_t k = 0; k < weights.size(); ++k) {
    cdf += weights[k];
    if (u_cat < cdf) {
      comp = k;
      break;
    }
  }
  const double sig = sigmas[comp];
  u_out[0] = sig * rng.normal();
  u_out[1] = sig * rng.normal();
  u_out[2] = sig * rng.normal();
}

// =============================================================================
// CoreOrbitalSpec
// =============================================================================

void CoreOrbitalSpec::validate(bool check_norm) const {
  if (basis.num_ao() == 0) {
    throw std::invalid_argument("CoreOrbitalSpec: AOBasis has 0 atomic orbitals");
  }
  if (coeff.size() != basis.num_ao()) {
    throw std::invalid_argument("CoreOrbitalSpec: coeff.size() must equal basis.num_ao()");
  }
  for (double c : coeff) {
    if (!std::isfinite(c)) {
      throw std::invalid_argument("CoreOrbitalSpec: non-finite AO coefficient");
    }
  }
  for (double x : center) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument("CoreOrbitalSpec: non-finite center coordinate");
    }
  }
  if (!proposal.empty()) {
    proposal.validate();
  }
  if (check_norm) {
    const double nrm = compute_orbital_norm(basis, coeff);
    if (std::abs(nrm - 1.0) > 1e-5) {
      throw std::invalid_argument("CoreOrbitalSpec: orbital is not normalized (c^T S c != 1)");
    }
  }
}

double CoreOrbitalSpec::eval_point(const double r[3]) const {
  const std::size_t nao = basis.num_ao();
  if (nao == 0 || coeff.size() != nao) return 0.0;
  double stack_buf[512];
  std::vector<double> heap_buf;
  double* ao = stack_buf;
  if (nao > 512) {
    heap_buf.resize(nao);
    ao = heap_buf.data();
  }
  basis.eval_ao(r, ao);
  double acc = 0.0;
  for (std::size_t mu = 0; mu < nao; ++mu) {
    acc += ao[mu] * coeff[mu];
  }
  return acc;
}

void CoreOrbitalSpec::eval_batch(core::ConstMatrixView pts_n_x_3, double* chi_out) const {
  const std::size_t n = pts_n_x_3.rows();
  const std::size_t nao = basis.num_ao();
  if (n == 0 || chi_out == nullptr) return;
  double stack_buf[512]{};
  std::vector<double> heap_buf;
  double* ao = stack_buf;
  if (nao > 512) {
    heap_buf.assign(nao, 0.0);
    ao = heap_buf.data();
  }
  for (std::size_t i = 0; i < n; ++i) {
    basis.eval_ao(pts_n_x_3.row_ptr(i), ao);
    double acc = 0.0;
    for (std::size_t mu = 0; mu < nao; ++mu) acc += ao[mu] * coeff[mu];
    chi_out[i] = acc;
  }
}

double CoreOrbitalSpec::min_exponent(double rel_threshold) const noexcept {
  double cmax = 0.0;
  for (double c : coeff) cmax = std::max(cmax, std::abs(c));
  const double thresh = rel_threshold * cmax;

  double alpha_min = std::numeric_limits<double>::infinity();
  std::size_t ao_off = 0;
  const bool is_cart = basis.is_cartesian();
  for (const auto& sh : basis.shells()) {
    const std::size_t n_ang = is_cart ? static_cast<std::size_t>((sh.l + 1) * (sh.l + 2) / 2)
                                      : static_cast<std::size_t>(2 * sh.l + 1);
    const std::size_t n_ao_sh = sh.n_ctr * n_ang;
    double c_shell = 0.0;
    for (std::size_t j = 0; j < n_ao_sh && ao_off + j < coeff.size(); ++j) {
      c_shell = std::max(c_shell, std::abs(coeff[ao_off + j]));
    }
    if (c_shell > thresh) {
      for (double a : sh.exponents) {
        if (a > 0.0 && a < alpha_min) alpha_min = a;
      }
    }
    ao_off += n_ao_sh;
  }
  if (!std::isfinite(alpha_min) || alpha_min <= 0.0) {
    for (const auto& sh : basis.shells()) {
      for (double a : sh.exponents) {
        if (a > 0.0 && a < alpha_min) alpha_min = a;
      }
    }
  }
  return std::isfinite(alpha_min) ? alpha_min : 1.0;
}

std::vector<double> CoreOrbitalSpec::radial_profile(double power,
                                                    const std::vector<double>& radii,
                                                    int num_directions) const {
  const auto dirs = fibonacci_sphere(num_directions);
  const std::size_t nr = radii.size();
  const std::size_t nd = dirs.size();
  std::vector<double> out(nr, 0.0);
  std::vector<double> ao(basis.num_ao(), 0.0);
  const std::size_t nao = basis.num_ao();

  for (std::size_t ir = 0; ir < nr; ++ir) {
    const double rad = radii[ir];
    double sum_val = 0.0;
    for (std::size_t id = 0; id < nd; ++id) {
      const double pt[3] = {
          center[0] + rad * dirs[id][0],
          center[1] + rad * dirs[id][1],
          center[2] + rad * dirs[id][2],
      };
      basis.eval_ao(pt, ao.data());
      double chi = 0.0;
      for (std::size_t mu = 0; mu < nao; ++mu) chi += ao[mu] * coeff[mu];
      const double achi = std::abs(chi);
      if (power == 2.0) {
        sum_val += achi * achi;
      } else if (power == 1.0) {
        sum_val += achi;
      } else {
        sum_val += std::pow(achi, power);
      }
    }
    out[ir] = sum_val / static_cast<double>(nd);
  }
  return out;
}

std::pair<double, double> CoreOrbitalSpec::compute_radial_moments() const {
  const auto radii = geomspace(1e-5, 40.0, 600);
  const auto rho = radial_profile(2.0, radii, 302);
  const std::size_t nr = radii.size();
  std::vector<double> w(nr), wr(nr), wr2(nr);
  for (std::size_t i = 0; i < nr; ++i) {
    const double r = radii[i];
    w[i] = 4.0 * kPi * r * r * rho[i];
    wr[i] = w[i] * r;
    wr2[i] = wr[i] * r;
  }
  const double norm = trapezoid(w, radii);
  if (!(norm > 0.0) || !std::isfinite(norm)) {
    throw std::runtime_error("CoreOrbitalSpec::compute_radial_moments: zero radial norm");
  }
  return {trapezoid(wr, radii) / norm, trapezoid(wr2, radii) / norm};
}

GaussianMixtureProposalSpec CoreOrbitalSpec::fit_proposal(double power,
                                                          int num_components,
                                                          double broad_weight) const {
  if (num_components < 1) {
    throw std::invalid_argument("CoreOrbitalSpec::fit_proposal: num_components must be >= 1");
  }
  if (broad_weight < 0.0 || broad_weight >= 1.0) {
    throw std::invalid_argument("CoreOrbitalSpec::fit_proposal: broad_weight must be in [0, 1)");
  }
  const auto radii = geomspace(1e-4, 30.0, 500);
  const std::size_t M = radii.size();
  auto f = radial_profile(power, radii, 302);

  std::vector<double> meas(M), mf(M), mfr2(M);
  for (std::size_t i = 0; i < M; ++i) {
    meas[i] = 4.0 * kPi * radii[i] * radii[i];
    mf[i] = meas[i] * f[i];
  }
  const double f_norm = trapezoid(mf, radii);
  if (!(f_norm > 0.0) || !std::isfinite(f_norm)) {
    throw std::runtime_error("CoreOrbitalSpec::fit_proposal: zero radial profile integral");
  }
  for (std::size_t i = 0; i < M; ++i) {
    f[i] /= f_norm;
    mfr2[i] = meas[i] * f[i] * radii[i] * radii[i];
  }
  const double sigma_ref = std::sqrt(std::max(1e-12, trapezoid(mfr2, radii) / 3.0));

  const std::size_t K = static_cast<std::size_t>(num_components);
  std::vector<double> sigmas_all(K);
  for (std::size_t k = 0; k < K; ++k) {
    const double t = (K > 1) ? (-3.0 + 4.5 * static_cast<double>(k) / static_cast<double>(K - 1)) : 0.0;
    sigmas_all[k] = sigma_ref * std::pow(2.0, t);
  }

  const auto dr = gradient_1d(radii);
  std::vector<double> A(M * K, 0.0);
  std::vector<double> b(M, 0.0);
  for (std::size_t i = 0; i < M; ++i) {
    const double sw = std::sqrt(std::max(0.0, meas[i] * dr[i]));
    b[i] = f[i] * sw;
    const double r2 = radii[i] * radii[i];
    for (std::size_t k = 0; k < K; ++k) {
      const double s2 = sigmas_all[k] * sigmas_all[k];
      const double q_ik = std::pow(kTwoPi * s2, -1.5) * std::exp(-r2 / (2.0 * s2));
      A[i * K + k] = q_ik * sw;
    }
  }

  std::vector<double> w = solve_nnls(A, b, M, K);
  double sum_w = 0.0;
  for (double wk : w) sum_w += wk;
  if (!(sum_w > 0.0)) {
    w.assign(K, 1.0);
    sum_w = static_cast<double>(K);
  }
  for (double& wk : w) wk /= sum_w;

  GaussianMixtureProposalSpec out;
  out.center = center;
  double kept_sum = 0.0;
  for (std::size_t k = 0; k < K; ++k) {
    if (w[k] > 1e-6) {
      out.weights.push_back(w[k]);
      out.sigmas.push_back(sigmas_all[k]);
      kept_sum += w[k];
    }
  }
  if (out.weights.empty()) {
    out.weights.push_back(1.0);
    out.sigmas.push_back(sigma_ref);
    kept_sum = 1.0;
  }
  for (double& wk : out.weights) {
    wk = (1.0 - broad_weight) * (wk / kept_sum);
  }
  if (broad_weight > 0.0) {
    const double sigma_broad = std::max(3.0 * sigma_ref, 1.0 / std::sqrt(min_exponent()));
    out.weights.push_back(broad_weight);
    out.sigmas.push_back(sigma_broad);
  }
  out.validate();
  return out;
}

// =============================================================================
// CoreHoleOptions
// =============================================================================

void CoreHoleOptions::validate() const {
  if (hole_spin != 0 && hole_spin != 1) {
    throw std::invalid_argument("CoreHoleOptions: hole_spin must be 0 or 1");
  }
  if (num_electrons < 1) {
    throw std::invalid_argument("CoreHoleOptions: num_electrons must be >= 1");
  }
  if (sample_electrons != 0 && sample_electrons != 1) {
    throw std::invalid_argument("CoreHoleOptions: sample_electrons must be 0 or 1");
  }
  if (!std::isfinite(ht_eps) || ht_eps < 0.0 || ht_eps > 1.0) {
    throw std::invalid_argument("CoreHoleOptions: ht_eps must be in [0, 1]");
  }
  if (estimator == CoreHoleEstimatorKind::kImportance) {
    if (num_samples < 1) {
      throw std::invalid_argument("CoreHoleOptions: num_samples must be >= 1");
    }
    if (antithetic && (num_samples % 2 != 0)) {
      throw std::invalid_argument("CoreHoleOptions: antithetic importance sampling requires even num_samples");
    }
  } else {
    if (num_radial < 1) {
      throw std::invalid_argument("CoreHoleOptions: num_radial must be >= 1");
    }
    if (num_angular != 6 && num_angular != 12) {
      throw std::invalid_argument("CoreHoleOptions: num_angular must be 6 or 12");
    }
    if (estimator == CoreHoleEstimatorKind::kQuadrature &&
        (!std::isfinite(quadrature_scale) || quadrature_scale <= 0.0)) {
      throw std::invalid_argument("CoreHoleOptions: quadrature_scale must be > 0");
    }
  }
}

// =============================================================================
// Mathematical Primitives
// =============================================================================

core::Tensor<double> compute_ao_overlap(const AOBasis& basis) {
  const std::size_t nao = basis.num_ao();
  core::Tensor<double> S({nao, nao}, true);
  if (nao == 0) return S;

  const auto& shells = basis.shells();
  const std::size_t n_sh = shells.size();
  const bool is_cart = basis.is_cartesian();

  std::vector<std::size_t> sh_ao_off(n_sh, 0);
  std::vector<std::size_t> sh_n_ang(n_sh, 0);
  std::vector<std::size_t> sh_n_cart(n_sh, 0);
  std::size_t cur = 0;
  for (std::size_t s = 0; s < n_sh; ++s) {
    const int l = shells[s].l;
    sh_n_cart[s] = static_cast<std::size_t>((l + 1) * (l + 2) / 2);
    sh_n_ang[s] = is_cart ? sh_n_cart[s] : static_cast<std::size_t>(2 * l + 1);
    sh_ao_off[s] = cur;
    cur += shells[s].n_ctr * sh_n_ang[s];
  }

  std::array<std::vector<CartTriplet>, 7> trips;
  for (int l = 0; l <= 6; ++l) trips[static_cast<std::size_t>(l)] = cart_triplets(l);

  for (std::size_t sa = 0; sa < n_sh; ++sa) {
    const auto& A = shells[sa];
    const int la = A.l;
    const std::size_t nca = sh_n_cart[sa];
    const std::size_t naa = sh_n_ang[sa];
    const auto& ta = trips[static_cast<std::size_t>(la)];
    std::size_t c2s_ra = 0, c2s_ca = 0;
    const double* c2s_a = is_cart ? nullptr : detail::raw_cart2sph_sp(la, c2s_ra, c2s_ca);

    for (std::size_t sb = sa; sb < n_sh; ++sb) {
      const auto& B = shells[sb];
      const int lb = B.l;
      const std::size_t ncb = sh_n_cart[sb];
      const std::size_t nab = sh_n_ang[sb];
      const auto& tb = trips[static_cast<std::size_t>(lb)];
      std::size_t c2s_rb = 0, c2s_cb = 0;
      const double* c2s_b = is_cart ? nullptr : detail::raw_cart2sph_sp(lb, c2s_rb, c2s_cb);

      // Contracted Cartesian overlap `[n_ctr_a * n_ctr_b, nca * ncb]`
      std::vector<double> scart(A.n_ctr * B.n_ctr * nca * ncb, 0.0);

      for (std::size_t pa = 0; pa < A.n_prim; ++pa) {
        const double alpha = A.exponents[pa];
        for (std::size_t pb = 0; pb < B.n_prim; ++pb) {
          const double beta = B.exponents[pb];
          const double p = alpha + beta;
          const double pref = std::pow(kPi / p, 1.5);

          const Hermite1DOvlp Ex(la, lb, alpha, beta, A.center[0], B.center[0]);
          const Hermite1DOvlp Ey(la, lb, alpha, beta, A.center[1], B.center[1]);
          const Hermite1DOvlp Ez(la, lb, alpha, beta, A.center[2], B.center[2]);

          std::vector<double> prim_blk(nca * ncb, 0.0);
          for (std::size_t ia = 0; ia < nca; ++ia) {
            for (std::size_t ib = 0; ib < ncb; ++ib) {
              prim_blk[ia * ncb + ib] = pref * Ex.at(ta[ia].lx, tb[ib].lx, 0) *
                                        Ey.at(ta[ia].ly, tb[ib].ly, 0) *
                                        Ez.at(ta[ia].lz, tb[ib].lz, 0);
            }
          }

          for (std::size_t ca = 0; ca < A.n_ctr; ++ca) {
            const double w_a = A.norm_coeffs[pa * A.n_ctr + ca];
            if (w_a == 0.0) continue;
            for (std::size_t cb = 0; cb < B.n_ctr; ++cb) {
              const double w_ab = w_a * B.norm_coeffs[pb * B.n_ctr + cb];
              if (w_ab == 0.0) continue;
              double* dst = scart.data() + (ca * B.n_ctr + cb) * (nca * ncb);
              for (std::size_t q = 0; q < nca * ncb; ++q) {
                dst[q] += w_ab * prim_blk[q];
              }
            }
          }
        }
      }

      // Transform Cartesian -> Spherical if needed and scatter symmetrically into `S`
      for (std::size_t ca = 0; ca < A.n_ctr; ++ca) {
        const std::size_t off_a = sh_ao_off[sa] + ca * naa;
        for (std::size_t cb = 0; cb < B.n_ctr; ++cb) {
          const std::size_t off_b = sh_ao_off[sb] + cb * nab;
          const double* blk = scart.data() + (ca * B.n_ctr + cb) * (nca * ncb);
          if (is_cart) {
            for (std::size_t ma = 0; ma < naa; ++ma) {
              for (std::size_t mb = 0; mb < nab; ++mb) {
                const double val = blk[ma * ncb + mb];
                S(off_a + ma, off_b + mb) = val;
                S(off_b + mb, off_a + ma) = val;
              }
            }
          } else {
            std::vector<double> tmp(naa * ncb, 0.0);
            for (std::size_t ma = 0; ma < naa; ++ma) {
              for (std::size_t ib = 0; ib < ncb; ++ib) {
                double acc = 0.0;
                for (std::size_t ia = 0; ia < nca; ++ia) {
                  acc += c2s_a[ia * naa + ma] * blk[ia * ncb + ib];
                }
                tmp[ma * ncb + ib] = acc;
              }
            }
            for (std::size_t ma = 0; ma < naa; ++ma) {
              for (std::size_t mb = 0; mb < nab; ++mb) {
                double acc = 0.0;
                for (std::size_t ib = 0; ib < ncb; ++ib) {
                  acc += tmp[ma * ncb + ib] * c2s_b[ib * nab + mb];
                }
                S(off_a + ma, off_b + mb) = acc;
                S(off_b + mb, off_a + ma) = acc;
              }
            }
          }
        }
      }
    }
  }
  return S;
}

double compute_orbital_norm(const AOBasis& basis, const std::vector<double>& coeff) {
  const std::size_t nao = basis.num_ao();
  if (coeff.size() != nao) {
    throw std::invalid_argument("compute_orbital_norm: coeff length mismatch");
  }
  const core::Tensor<double> S = compute_ao_overlap(basis);
  double acc = 0.0;
  for (std::size_t i = 0; i < nao; ++i) {
    double row_dot = 0.0;
    for (std::size_t j = 0; j < nao; ++j) {
      row_dot += S(i, j) * coeff[j];
    }
    acc += coeff[i] * row_dot;
  }
  return acc;
}

void gauss_laguerre_roots(int n, double alpha, std::vector<double>& x_out, std::vector<double>& w_out) {
  if (n < 1) {
    throw std::invalid_argument("gauss_laguerre_roots: n must be >= 1");
  }
  if (alpha <= -1.0) {
    throw std::invalid_argument("gauss_laguerre_roots: alpha must be > -1");
  }
  const double gamma_a1 = std::tgamma(alpha + 1.0);
  x_out.assign(static_cast<std::size_t>(n), 0.0);
  w_out.assign(static_cast<std::size_t>(n), 0.0);
  if (n == 1) {
    x_out[0] = alpha + 1.0;
    w_out[0] = gamma_a1;
    return;
  }

  const std::size_t N = static_cast<std::size_t>(n);
  core::Tensor<double> J({N, N}, true);
  for (std::size_t k = 0; k < N; ++k) {
    const double dk = static_cast<double>(k);
    J(k, k) = 2.0 * dk + alpha + 1.0;
    if (k + 1 < N) {
      const double off = std::sqrt((dk + 1.0) * (dk + alpha + 1.0));
      J(k, k + 1) = off;
      J(k + 1, k) = off;
    }
  }
  core::Tensor<double> eigvecs({N, N}, true);
  const int info = core::linalg::eigh_symmetric(J.matrix_view(), x_out.data(), eigvecs.matrix_view());
  if (info != 0) {
    throw std::runtime_error("gauss_laguerre_roots: Golub-Welsch eigensolve failed");
  }
  for (std::size_t i = 0; i < N; ++i) {
    const double v0 = eigvecs(0, i);
    w_out[i] = gamma_a1 * v0 * v0;
  }
}

void spherical_design_points(int num_angular, std::vector<double>& pts_xyz_out) {
  if (num_angular == 6) {
    pts_xyz_out = {
        +1.0,  0.0,  0.0,
        -1.0,  0.0,  0.0,
         0.0, +1.0,  0.0,
         0.0, -1.0,  0.0,
         0.0,  0.0, +1.0,
         0.0,  0.0, -1.0,
    };
    return;
  }
  if (num_angular == 12) {
    pts_xyz_out.clear();
    pts_xyz_out.reserve(36);
    const double th1 = std::atan(2.0);
    const double th2 = kPi - th1;
    auto push_tp = [&](double th, double ph) {
      const double sth = std::sin(th);
      pts_xyz_out.push_back(std::cos(ph) * sth);
      pts_xyz_out.push_back(std::sin(ph) * sth);
      pts_xyz_out.push_back(std::cos(th));
    };
    push_tp(0.0, 0.0);
    push_tp(kPi, 0.0);
    for (int i = 1; i <= 5; ++i) {
      push_tp(th1, kTwoPi * static_cast<double>(i) / 5.0);
    }
    for (int i = 6; i <= 10; ++i) {
      push_tp(th2, (kPi / 5.0) * static_cast<double>(2 * i - 11));
    }
    return;
  }
  throw std::invalid_argument(
      "spherical_design_points: num_angular must be 6 or 12, got " + std::to_string(num_angular));
}

void ht_electron_probs(const double* chi_sel,
                       int k,
                       double ht_eps,
                       double* probs_out,
                       double& z_sum_out) noexcept {
  double z = 0.0;
  for (int j = 0; j < k; ++j) {
    z += std::abs(chi_sel[j]);
  }
  z_sum_out = z;
  const double inv_k = 1.0 / static_cast<double>(k);
  if (z > 0.0) {
    const double inv_z = 1.0 / z;
    for (int j = 0; j < k; ++j) {
      const double base_p = std::abs(chi_sel[j]) * inv_z;
      probs_out[j] = (ht_eps > 0.0) ? ((1.0 - ht_eps) * base_p + ht_eps * inv_k) : base_p;
    }
  } else {
    for (int j = 0; j < k; ++j) {
      probs_out[j] = inv_k;
    }
  }
}

double ht_electron_weight(const double* chi_sel,
                          const double* probs,
                          double z_sum,
                          int j_idx,
                          double ht_eps) noexcept {
  const double chi_j = chi_sel[j_idx];
  if (ht_eps == 0.0) {
    if (chi_j > 0.0) return z_sum;
    if (chi_j < 0.0) return -z_sum;
    return 0.0;
  }
  const double p_j = probs[j_idx];
  return (p_j > 0.0) ? (chi_j / p_j) : 0.0;
}

CoreHoleBatchSummary summarize_core_hole_diagnostics(const double* e_h,
                                                     const double* n_chi,
                                                     const double* max_excl,
                                                     std::size_t n,
                                                     double lam) noexcept {
  CoreHoleBatchSummary out;
  out.lam = lam;
  if (n == 0) return out;

  double sum_e = 0.0, sum_n = 0.0, max_ex = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (e_h != nullptr) sum_e += e_h[i];
    if (n_chi != nullptr) sum_n += n_chi[i];
    if (max_excl != nullptr && max_excl[i] > max_ex) max_ex = max_excl[i];
  }
  const double inv_n = 1.0 / static_cast<double>(n);
  const double mean_e = sum_e * inv_n;
  const double mean_n = sum_n * inv_n;

  double var_e = 0.0, var_n = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (e_h != nullptr) {
      const double de = e_h[i] - mean_e;
      var_e += de * de;
    }
    if (n_chi != nullptr) {
      const double dn = n_chi[i] - mean_n;
      var_n += dn * dn;
    }
  }
  out.e_h = mean_e;
  out.n_chi = mean_n;
  out.var_e_h = var_e * inv_n;
  out.var_lam_n = lam * lam * (var_n * inv_n);
  out.max_chi_excl = max_ex;
  return out;
}

CoreOrbitalSpec build_sto3g_core_orbital(const SystemSpec& sys,
                                         std::size_t atom_index,
                                         int hole_spin) {
  if (atom_index >= sys.atoms.size()) {
    throw std::out_of_range("build_sto3g_core_orbital: atom_index out of range");
  }
  if (hole_spin != 0 && hole_spin != 1) {
    throw std::invalid_argument("build_sto3g_core_orbital: hole_spin must be 0 or 1");
  }

  // Build N-electron reference if sys is positively charged (sum(Z) > N_e):
  double sum_z = 0.0;
  for (const auto& a : sys.atoms) sum_z += a.charge;
  SystemSpec ref_sys = sys;
  const int net_charge = static_cast<int>(std::llround(sum_z)) - static_cast<int>(sys.num_electrons());
  if (net_charge > 0) {
    ref_sys.nspins[static_cast<std::size_t>(hole_spin)] += 1;
  }

  const AOBasis basis = AOBasis::sto3g(ref_sys, false);
  HartreeFockOptions hf_opts;
  hf_opts.restricted = false;
  hf_opts.max_iter = 200;
  hf_opts.conv_tol = 1e-10;
  const HartreeFockResult hf = run_hartree_fock(ref_sys, basis, hf_opts);
  const std::size_t nao = basis.num_ao();

  // Select spin channel MO coefficients & energies:
  const core::Tensor<double>& mo_c =
      (hole_spin == 0 || hf.spec.restricted || hf.spec.mo_coeff_beta.empty())
          ? hf.spec.mo_coeff_alpha
          : hf.spec.mo_coeff_beta;
  const std::vector<double>& mo_e =
      (hole_spin == 0 || hf.mo_energy_beta.empty()) ? hf.mo_energy_alpha : hf.mo_energy_beta;

  const std::size_t n_occ = static_cast<std::size_t>(ref_sys.nspins[static_cast<std::size_t>(hole_spin)]);
  std::size_t n_core = 0;
  for (const auto& a : ref_sys.atoms) {
    if (a.atomic_number > 2) ++n_core;
  }
  if (n_core < 1 || n_core > n_occ) {
    throw std::invalid_argument("build_sto3g_core_orbital: cannot identify 1s core subspace");
  }

  // Sort occupied MOs by ascending orbital energy and take the lowest n_core:
  std::vector<std::size_t> occ_idx(n_occ);
  std::iota(occ_idx.begin(), occ_idx.end(), 0);
  if (mo_e.size() >= n_occ) {
    std::stable_sort(occ_idx.begin(), occ_idx.end(), [&](std::size_t a, std::size_t b) {
      return mo_e[a] < mo_e[b];
    });
  }

  // Find the 1s AO index of `atom_index` in STO-3G (first l==0 shell on `atom_index`):
  std::size_t ref_1s_ao = nao;
  std::size_t ao_cursor = 0;
  for (const auto& sh : basis.shells()) {
    const std::size_t n_ang = static_cast<std::size_t>(2 * sh.l + 1);
    if (sh.atom_idx == atom_index && sh.l == 0) {
      ref_1s_ao = ao_cursor;
      break;
    }
    ao_cursor += sh.n_ctr * n_ang;
  }
  if (ref_1s_ao >= nao) {
    throw std::runtime_error("build_sto3g_core_orbital: failed to locate 1s shell on target atom");
  }

  // Exact overlap S and projection v_k = <phi_k | 1s_ref(A)> onto the n_core subspace:
  const core::Tensor<double> S = compute_ao_overlap(basis);
  std::vector<double> v(n_core, 0.0);
  double v_norm2 = 0.0;
  for (std::size_t k = 0; k < n_core; ++k) {
    const std::size_t col = occ_idx[k];
    double dot_k = 0.0;
    for (std::size_t mu = 0; mu < nao; ++mu) {
      dot_k += mo_c(mu, col) * S(mu, ref_1s_ao);
    }
    v[k] = dot_k;
    v_norm2 += dot_k * dot_k;
  }
  const double v_norm = std::sqrt(v_norm2);
  if (v_norm < 0.5) {
    throw std::runtime_error("build_sto3g_core_orbital: core subspace lacks 1s character on target atom");
  }
  for (double& vk : v) vk /= v_norm;

  std::vector<double> chi_coeff(nao, 0.0);
  for (std::size_t mu = 0; mu < nao; ++mu) {
    double acc = 0.0;
    for (std::size_t k = 0; k < n_core; ++k) {
      acc += mo_c(mu, occ_idx[k]) * v[k];
    }
    chi_coeff[mu] = acc;
  }
  // Ensure exact unit norm c^T S c = 1:
  const double c_norm = std::sqrt(compute_orbital_norm(basis, chi_coeff));
  if (c_norm > 0.0) {
    for (double& c : chi_coeff) c /= c_norm;
  }

  CoreOrbitalSpec spec;
  spec.basis = basis;
  spec.coeff = std::move(chi_coeff);
  spec.atom_index = atom_index;
  spec.center = sys.atoms[atom_index].coords;
  const auto [mr, mr2] = spec.compute_radial_moments();
  spec.mean_r = mr;
  spec.mean_r2 = mr2;
  return spec;
}

double eval_determinant_exact_n_local(const ScfSpec& scf,
                                      const CoreOrbitalSpec& chi,
                                      core::ConstMatrixView R,
                                      int hole_spin,
                                      const double* overlap_s_vec) {
  if (hole_spin != 0 && hole_spin != 1) {
    throw std::invalid_argument("eval_determinant_exact_n_local: hole_spin must be 0 or 1");
  }
  const std::size_t n_a = static_cast<std::size_t>(scf.system.nspins[0]);
  const std::size_t n_b = static_cast<std::size_t>(scf.system.nspins[1]);
  const std::size_t n_s = (hole_spin == 0) ? n_a : n_b;
  const std::size_t e_off = (hole_spin == 0) ? 0 : n_a;
  if (n_s == 0) return 0.0;

  const std::size_t nao = scf.basis.num_ao();
  const core::Tensor<double>& mo_c =
      (hole_spin == 0 || scf.restricted || scf.mo_coeff_beta.empty())
          ? scf.mo_coeff_alpha
          : scf.mo_coeff_beta;
  const std::vector<int>& occ = (hole_spin == 0) ? scf.occ_alpha : scf.occ_beta;

  auto occ_col = [&](std::size_t j) -> std::size_t {
    return occ.empty() ? j : static_cast<std::size_t>(occ[j]);
  };

  // Compute s_i = <chi | phi_i> for i = 0..n_s-1:
  std::vector<double> s_vec(n_s, 0.0);
  if (overlap_s_vec != nullptr) {
    std::copy(overlap_s_vec, overlap_s_vec + n_s, s_vec.begin());
  } else {
    if (chi.basis.num_ao() != nao || chi.coeff.size() != nao) {
      throw std::invalid_argument("eval_determinant_exact_n_local: scf.basis and chi AO count mismatch");
    }
    const core::Tensor<double> S = compute_ao_overlap(scf.basis);
    std::vector<double> S_chi(nao, 0.0);
    for (std::size_t mu = 0; mu < nao; ++mu) {
      double acc = 0.0;
      for (std::size_t nu = 0; nu < nao; ++nu) acc += S(mu, nu) * chi.coeff[nu];
      S_chi[mu] = acc;
    }
    for (std::size_t i = 0; i < n_s; ++i) {
      const std::size_t col = occ_col(i);
      double acc = 0.0;
      for (std::size_t mu = 0; mu < nao; ++mu) acc += mo_c(mu, col) * S_chi[mu];
      s_vec[i] = acc;
    }
  }

  // Evaluate AO matrix at spin-channel electron coordinates, Slater matrix A_{ji} = phi_i(r_j), and chi(r_j):
  core::Tensor<double> A({n_s, n_s}, false);
  core::Tensor<double> A_inv({n_s, n_s}, false);
  std::vector<double> chi_r(n_s, 0.0);
  std::vector<double> ao(nao, 0.0);

  for (std::size_t j = 0; j < n_s; ++j) {
    const double* rj = R.row_ptr(e_off + j);
    scf.basis.eval_ao(rj, ao.data());
    for (std::size_t i = 0; i < n_s; ++i) {
      const std::size_t col = occ_col(i);
      double acc = 0.0;
      for (std::size_t mu = 0; mu < nao; ++mu) acc += ao[mu] * mo_c(mu, col);
      A(j, i) = acc;
    }
    chi_r[j] = chi.eval_point(rj);
  }

  const auto det_res = core::linalg::slogdet_and_inv(A.matrix_view(), A_inv.matrix_view());
  if (det_res.info != 0 || det_res.sign == 0.0) {
    return 0.0;
  }

  // N_L = s^T A^{-1} chi(R)
  double n_l = 0.0;
  for (std::size_t i = 0; i < n_s; ++i) {
    double ainv_chi = 0.0;
    for (std::size_t j = 0; j < n_s; ++j) {
      ainv_chi += A_inv(i, j) * chi_r[j];
    }
    n_l += s_vec[i] * ainv_chi;
  }
  return n_l;
}

// =============================================================================
// CoreHoleProjector (CPU C++17)
// =============================================================================

CoreHoleProjector::CoreHoleProjector(const SystemSpec& sys,
                                     CoreOrbitalSpec orbital,
                                     CoreHoleOptions opts)
    : sys_(sys), orbital_(std::move(orbital)), opts_(opts) {
  opts_.validate();
  orbital_.validate(false);

  if (sys_.pbc.enabled) {
    throw std::invalid_argument("CoreHoleProjector: periodic systems are not supported");
  }
  if (sys_.ndim != 3) {
    throw std::invalid_argument("CoreHoleProjector: requires 3D coordinates");
  }
  if (!sys_.atoms.empty() && orbital_.atom_index < sys_.atoms.size()) {
    const auto& ac = sys_.atoms[orbital_.atom_index].coords;
    const double dx = ac[0] - orbital_.center[0];
    const double dy = ac[1] - orbital_.center[1];
    const double dz = ac[2] - orbital_.center[2];
    if (dx * dx + dy * dy + dz * dz > 1e-10) {
      throw std::invalid_argument("CoreHoleProjector: orbital.center does not match sys.atoms[atom_index]");
    }
  }

  spin_offset_ = (opts_.hole_spin == 0) ? 0 : sys_.nspins[0];
  n_spin_ = sys_.nspins[static_cast<std::size_t>(opts_.hole_spin)];
  if (n_spin_ < 1) {
    throw std::invalid_argument("CoreHoleProjector: no electrons in the hole spin channel");
  }
  k_ = std::min(opts_.num_electrons, n_spin_);
  n_eval_e_ = (opts_.sample_electrons == 1) ? 1 : k_;

  if (orbital_.mean_r <= 0.0) {
    const auto [mr, mr2] = orbital_.compute_radial_moments();
    orbital_.mean_r = mr;
    orbital_.mean_r2 = mr2;
  }

  if (opts_.estimator == CoreHoleEstimatorKind::kQuadrature) {
    quad_beta_ = opts_.quadrature_scale * 1.5 / orbital_.mean_r;
    std::vector<double> x, wx;
    gauss_laguerre_roots(opts_.num_radial, 2.0, x, wx);
    spherical_design_points(opts_.num_angular, ang_pts_);

    const double inv_beta = 1.0 / quad_beta_;
    const double inv_beta3 = inv_beta * inv_beta * inv_beta;
    const double ang_scale = (4.0 * kPi) / static_cast<double>(opts_.num_angular);

    rad_r_.resize(static_cast<std::size_t>(opts_.num_radial));
    rad_w_.resize(static_cast<std::size_t>(opts_.num_radial));
    for (int ir = 0; ir < opts_.num_radial; ++ir) {
      const std::size_t idx = static_cast<std::size_t>(ir);
      rad_r_[idx] = x[idx] * inv_beta;
      rad_w_[idx] = wx[idx] * std::exp(x[idx]) * inv_beta3 * ang_scale;
    }
    n_pts_ = opts_.num_radial * opts_.num_angular;
  } else if (opts_.estimator == CoreHoleEstimatorKind::kStratified) {
    proposal_ = orbital_.proposal.empty()
                    ? orbital_.fit_proposal(opts_.proposal_power, opts_.proposal_components,
                                            opts_.proposal_broad_weight)
                    : orbital_.proposal;
    proposal_.center = orbital_.center;
    proposal_.validate();
    spherical_design_points(opts_.num_angular, ang_pts_);
    n_pts_ = opts_.num_radial * opts_.num_angular;
  } else {
    proposal_ = orbital_.proposal.empty()
                    ? orbital_.fit_proposal(opts_.proposal_power, opts_.proposal_components,
                                            opts_.proposal_broad_weight)
                    : orbital_.proposal;
    proposal_.center = orbital_.center;
    proposal_.validate();
    n_pts_ = opts_.num_samples;
  }
}

CoreHoleWalkerResult CoreHoleProjector::eval_walker(const Wavefunction& wf,
                                                    core::ConstMatrixView R,
                                                    core::PCG64& rng,
                                                    core::Arena& arena,
                                                    const PsiVal* denom_psi,
                                                    const double* fixed_so3_rotations) const {
  const std::size_t ne = sys_.num_electrons();
  assert(R.rows() == ne && R.cols() == 3);

  // 1. Distances to center A & chi(r_m) for all hole-spin electrons:
  std::vector<double> dist2(static_cast<std::size_t>(n_spin_));
  std::vector<double> chi_r(static_cast<std::size_t>(n_spin_));
  std::vector<int> order(static_cast<std::size_t>(n_spin_));
  for (int m = 0; m < n_spin_; ++m) {
    const double* rm = R.row_ptr(static_cast<std::size_t>(spin_offset_ + m));
    const double dx = rm[0] - orbital_.center[0];
    const double dy = rm[1] - orbital_.center[1];
    const double dz = rm[2] - orbital_.center[2];
    dist2[static_cast<std::size_t>(m)] = dx * dx + dy * dy + dz * dz;
    chi_r[static_cast<std::size_t>(m)] = orbital_.eval_point(rm);
    order[static_cast<std::size_t>(m)] = m;
  }

  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return dist2[static_cast<std::size_t>(a)] < dist2[static_cast<std::size_t>(b)];
  });

  double max_excl = 0.0;
  for (int m = k_; m < n_spin_; ++m) {
    const double ac = std::abs(chi_r[static_cast<std::size_t>(order[static_cast<std::size_t>(m)])]);
    if (ac > max_excl) max_excl = ac;
  }

  // 2. Denominator Psi(R) (reuse if supplied):
  const PsiVal den = (denom_psi != nullptr) ? *denom_psi : wf.eval_log_psi(R, arena);
  const bool bad_den = !std::isfinite(den.sign_or_phase) ||
                       (!den.is_complex && den.sign_or_phase == 0.0) ||
                       !std::isfinite(den.log_abs);
  if (bad_den) {
    return CoreHoleWalkerResult{{0.0, 0.0}, max_excl};
  }

  // 3. Select evaluated electron indices & outer weights (all top-k or Horvitz-Thompson 1-electron):
  std::vector<int> eval_elecs(static_cast<std::size_t>(n_eval_e_));
  std::vector<double> eval_weights(static_cast<std::size_t>(n_eval_e_));
  if (opts_.sample_electrons == 1) {
    std::vector<double> chi_sel(static_cast<std::size_t>(k_));
    std::vector<double> probs(static_cast<std::size_t>(k_));
    for (int j = 0; j < k_; ++j) {
      chi_sel[static_cast<std::size_t>(j)] =
          chi_r[static_cast<std::size_t>(order[static_cast<std::size_t>(j)])];
    }
    double z_sum = 0.0;
    ht_electron_probs(chi_sel.data(), k_, opts_.ht_eps, probs.data(), z_sum);

    const double u_cat = rng.uniform_01();
    int j_idx = k_ - 1;
    double cdf = 0.0;
    for (int j = 0; j < k_; ++j) {
      cdf += probs[static_cast<std::size_t>(j)];
      if (u_cat < cdf) {
        j_idx = j;
        break;
      }
    }
    eval_elecs[0] = spin_offset_ + order[static_cast<std::size_t>(j_idx)];
    eval_weights[0] = ht_electron_weight(chi_sel.data(), probs.data(), z_sum, j_idx, opts_.ht_eps);
  } else {
    for (int j = 0; j < k_; ++j) {
      const int m = order[static_cast<std::size_t>(j)];
      eval_elecs[static_cast<std::size_t>(j)] = spin_offset_ + m;
      eval_weights[static_cast<std::size_t>(j)] = chi_r[static_cast<std::size_t>(m)];
    }
  }

  // 4. Optional single-electron fast state (e.g. ScfWavefunction O(K * N_s) ratios):
  core::ArenaScope scope(arena);
  std::unique_ptr<SingleElectronState> se_state;
  if (wf.supports_single_electron()) {
    se_state = wf.init_single_electron(R, arena);
  }

  double* pts_buf = arena.alloc<double>(static_cast<std::size_t>(n_pts_) * 3ULL);
  double* w_buf = arena.alloc<double>(static_cast<std::size_t>(n_pts_));
  PsiVal* ratio_buf = arena.alloc<PsiVal>(static_cast<std::size_t>(n_pts_));
  double* r_work = arena.alloc<double>(ne * 3ULL);

  std::complex<double> total_n{0.0, 0.0};

  for (int e_slot = 0; e_slot < n_eval_e_; ++e_slot) {
    const double e_w = eval_weights[static_cast<std::size_t>(e_slot)];
    if (e_w == 0.0) continue;

    // 4a. Generate displaced points `(pts_buf[p], w_buf[p])`:
    if (opts_.estimator == CoreHoleEstimatorKind::kQuadrature) {
      for (int ir = 0; ir < opts_.num_radial; ++ir) {
        double rot[9];
        if (fixed_so3_rotations != nullptr) {
          const std::size_t rot_idx = static_cast<std::size_t>(e_slot * opts_.num_radial + ir);
          std::memcpy(rot, fixed_so3_rotations + rot_idx * 9, 9 * sizeof(double));
        } else {
          sample_so3_quaternion(rng, rot);
        }
        const double r_rad = rad_r_[static_cast<std::size_t>(ir)];
        const double w_rad = rad_w_[static_cast<std::size_t>(ir)];
        for (int ia = 0; ia < opts_.num_angular; ++ia) {
          const int p = ir * opts_.num_angular + ia;
          const double ux = ang_pts_[static_cast<std::size_t>(3 * ia + 0)];
          const double uy = ang_pts_[static_cast<std::size_t>(3 * ia + 1)];
          const double uz = ang_pts_[static_cast<std::size_t>(3 * ia + 2)];
          const double dx = rot[0] * ux + rot[1] * uy + rot[2] * uz;
          const double dy = rot[3] * ux + rot[4] * uy + rot[5] * uz;
          const double dz = rot[6] * ux + rot[7] * uy + rot[8] * uz;
          pts_buf[3 * p + 0] = orbital_.center[0] + r_rad * dx;
          pts_buf[3 * p + 1] = orbital_.center[1] + r_rad * dy;
          pts_buf[3 * p + 2] = orbital_.center[2] + r_rad * dz;
          w_buf[p] = w_rad;
        }
      }
    } else if (opts_.estimator == CoreHoleEstimatorKind::kStratified) {
      const double inv_npts = 1.0 / static_cast<double>(n_pts_);
      for (int ir = 0; ir < opts_.num_radial; ++ir) {
        const double u_rad =
            (static_cast<double>(ir) + rng.uniform_01()) / static_cast<double>(opts_.num_radial);
        const double r_rad = proposal_.radial_inverse_cdf(u_rad);
        double rot[9];
        if (fixed_so3_rotations != nullptr) {
          const std::size_t rot_idx = static_cast<std::size_t>(e_slot * opts_.num_radial + ir);
          std::memcpy(rot, fixed_so3_rotations + rot_idx * 9, 9 * sizeof(double));
        } else {
          sample_so3_quaternion(rng, rot);
        }
        const double u_r[3] = {r_rad, 0.0, 0.0};
        const double w_shell = std::exp(-proposal_.log_density(u_r)) * inv_npts;
        for (int ia = 0; ia < opts_.num_angular; ++ia) {
          const int p = ir * opts_.num_angular + ia;
          const double ux = ang_pts_[static_cast<std::size_t>(3 * ia + 0)];
          const double uy = ang_pts_[static_cast<std::size_t>(3 * ia + 1)];
          const double uz = ang_pts_[static_cast<std::size_t>(3 * ia + 2)];
          const double dx = rot[0] * ux + rot[1] * uy + rot[2] * uz;
          const double dy = rot[3] * ux + rot[4] * uy + rot[5] * uz;
          const double dz = rot[6] * ux + rot[7] * uy + rot[8] * uz;
          pts_buf[3 * p + 0] = orbital_.center[0] + r_rad * dx;
          pts_buf[3 * p + 1] = orbital_.center[1] + r_rad * dy;
          pts_buf[3 * p + 2] = orbital_.center[2] + r_rad * dz;
          w_buf[p] = w_shell;
        }
      }
    } else {
      const double inv_m = 1.0 / static_cast<double>(opts_.num_samples);
      if (opts_.antithetic) {
        const int half_m = opts_.num_samples / 2;
        for (int m = 0; m < half_m; ++m) {
          double u[3];
          proposal_.sample_u(rng, u);
          const double w_m = std::exp(-proposal_.log_density(u)) * inv_m;
          const int p0 = m;
          const int p1 = half_m + m;
          pts_buf[3 * p0 + 0] = orbital_.center[0] + u[0];
          pts_buf[3 * p0 + 1] = orbital_.center[1] + u[1];
          pts_buf[3 * p0 + 2] = orbital_.center[2] + u[2];
          w_buf[p0] = w_m;
          pts_buf[3 * p1 + 0] = orbital_.center[0] - u[0];
          pts_buf[3 * p1 + 1] = orbital_.center[1] - u[1];
          pts_buf[3 * p1 + 2] = orbital_.center[2] - u[2];
          w_buf[p1] = w_m;
        }
      } else {
        for (int m = 0; m < opts_.num_samples; ++m) {
          double u[3];
          proposal_.sample_u(rng, u);
          const double w_m = std::exp(-proposal_.log_density(u)) * inv_m;
          pts_buf[3 * m + 0] = orbital_.center[0] + u[0];
          pts_buf[3 * m + 1] = orbital_.center[1] + u[1];
          pts_buf[3 * m + 2] = orbital_.center[2] + u[2];
          w_buf[m] = w_m;
        }
      }
    }

    // 4b. Evaluate Psi(R_{e -> r'_p}) / Psi(R):
    const std::size_t global_e = static_cast<std::size_t>(eval_elecs[static_cast<std::size_t>(e_slot)]);
    if (se_state) {
      core::ConstMatrixView new_pts(pts_buf, static_cast<std::size_t>(n_pts_), 3);
      wf.ratios_single_electron_batch(*se_state, global_e, new_pts, ratio_buf, arena);
    } else {
      for (std::size_t ie = 0; ie < ne; ++ie) {
        const double* src = R.row_ptr(ie);
        r_work[3 * ie + 0] = src[0];
        r_work[3 * ie + 1] = src[1];
        r_work[3 * ie + 2] = src[2];
      }
      core::ConstMatrixView R_new(r_work, ne, 3);
      for (int p = 0; p < n_pts_; ++p) {
        r_work[3 * global_e + 0] = pts_buf[3 * p + 0];
        r_work[3 * global_e + 1] = pts_buf[3 * p + 1];
        r_work[3 * global_e + 2] = pts_buf[3 * p + 2];
        const PsiVal num = wf.eval_log_psi(R_new, arena);
        ratio_buf[p] = PsiVal::ratio(num, den);
      }
    }

    // 4c. Accumulate integral `sum_p w_p * chi(r'_p) * ratio_p`:
    std::complex<double> integral{0.0, 0.0};
    for (int p = 0; p < n_pts_; ++p) {
      const double chi_p = orbital_.eval_point(pts_buf + 3 * p);
      const std::complex<double> rat = psi_ratio_to_complex(ratio_buf[p], opts_.log_ratio_clip);
      integral += (w_buf[p] * chi_p) * rat;
    }
    total_n += e_w * integral;
  }

  return CoreHoleWalkerResult{total_n, max_excl};
}

void CoreHoleProjector::eval_batch(const Wavefunction& wf,
                                   core::ConstMatrixView positions_b_x_d,
                                   std::uint64_t base_seed,
                                   std::uint64_t step,
                                   double* n_re_out,
                                   double* n_im_out,
                                   double* max_excl_out,
                                   const PsiVal* denom_psi,
                                   const double* fixed_so3_rotations,
                                   core::ThreadArenaPool& pool,
                                   int num_threads) const {
  const std::size_t B = positions_b_x_d.rows();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t rots_per_w = static_cast<std::size_t>(n_eval_e_ * opts_.num_radial) * 9ULL;

  core::parallel_for_walkers(
      B, base_seed ^ 0x0C0EULL, step,
      [&](std::size_t w, core::Arena& arena, core::PCG64& rng) {
        const core::ConstMatrixView R(positions_b_x_d.row_ptr(w), ne, 3);
        const PsiVal* den = (denom_psi != nullptr) ? (denom_psi + w) : nullptr;
        const double* rot = (fixed_so3_rotations != nullptr)
                                ? (fixed_so3_rotations + w * rots_per_w)
                                : nullptr;
        const CoreHoleWalkerResult res = eval_walker(wf, R, rng, arena, den, rot);
        if (n_re_out != nullptr) n_re_out[w] = res.n_local.real();
        if (n_im_out != nullptr) n_im_out[w] = res.n_local.imag();
        if (max_excl_out != nullptr) max_excl_out[w] = res.max_chi_excl;
      },
      pool, num_threads);
}

}  // namespace ferminet::ham
