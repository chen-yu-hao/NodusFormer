#include "ferminet/vmc/samplers.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"

namespace ferminet::vmc {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

inline double softplus_stable(double x) noexcept {
  if (x > 30.0)
    return x;
  if (x < -30.0)
    return std::exp(x);
  return std::log1p(std::exp(x));
}

inline double sigmoid_stable(double x) noexcept {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

double exact_median(std::vector<double>& vals) {
  if (vals.empty())
    return 0.0;
  const std::size_t n = vals.size();
  const std::size_t mid = n / 2;
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
  const double hi = vals[mid];
  if (n % 2 == 1) {
    return hi;
  }
  const double lo = *std::max_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid));
  return 0.5 * (lo + hi);
}

// Small complex LU slogdet + inverse for complex multi-state EnsembleWavefunction (S <= 32).
bool complex_slogdet_and_inv(const std::vector<std::complex<double>>& A,
                             std::size_t n,
                             double& phase_out,
                             double& logabs_out,
                             std::vector<std::complex<double>>* A_inv_out) {
  std::vector<std::complex<double>> lu = A;
  std::vector<std::size_t> piv(n);
  std::iota(piv.begin(), piv.end(), 0);
  int sign_perm = 1;

  for (std::size_t k = 0; k < n; ++k) {
    double max_abs = 0.0;
    std::size_t best = k;
    for (std::size_t i = k; i < n; ++i) {
      const double a = std::abs(lu[i * n + k]);
      if (a > max_abs) {
        max_abs = a;
        best = i;
      }
    }
    if (!(max_abs > 0.0) || !std::isfinite(max_abs)) {
      phase_out = 0.0;
      logabs_out = -std::numeric_limits<double>::infinity();
      return false;
    }
    if (best != k) {
      for (std::size_t j = 0; j < n; ++j) {
        std::swap(lu[k * n + j], lu[best * n + j]);
      }
      std::swap(piv[k], piv[best]);
      sign_perm = -sign_perm;
    }
    const std::complex<double> diag = lu[k * n + k];
    for (std::size_t i = k + 1; i < n; ++i) {
      lu[i * n + k] /= diag;
      const std::complex<double> mult = lu[i * n + k];
      for (std::size_t j = k + 1; j < n; ++j) {
        lu[i * n + j] -= mult * lu[k * n + j];
      }
    }
  }

  std::complex<double> unit_phase(static_cast<double>(sign_perm), 0.0);
  double logabs = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    const std::complex<double> d = lu[k * n + k];
    const double r = std::abs(d);
    logabs += std::log(r);
    unit_phase *= (d / r);
  }
  phase_out = std::atan2(unit_phase.imag(), unit_phase.real());
  logabs_out = logabs;

  if (A_inv_out != nullptr) {
    A_inv_out->assign(n * n, std::complex<double>(0.0, 0.0));
    for (std::size_t col = 0; col < n; ++col) {
      std::vector<std::complex<double>> x(n, std::complex<double>(0.0, 0.0));
      for (std::size_t i = 0; i < n; ++i) {
        if (piv[i] == col)
          x[i] = std::complex<double>(1.0, 0.0);
      }
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
          x[i] -= lu[i * n + j] * x[j];
        }
      }
      for (std::size_t ii = n; ii > 0; --ii) {
        const std::size_t i = ii - 1;
        for (std::size_t j = i + 1; j < n; ++j) {
          x[i] -= lu[i * n + j] * x[j];
        }
        x[i] /= lu[i * n + i];
        (*A_inv_out)[i * n + col] = x[i];
      }
    }
  }
  return true;
}

// Self-contained radix-2 Cooley-Tukey FFT in-place (`invert == false` forward, `true` inverse).
void fft_radix2(std::vector<std::complex<double>>& a, bool invert) {
  const std::size_t n = a.size();
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      std::swap(a[i], a[j]);
    }
  }

  for (std::size_t len = 2; len <= n; len <<= 1) {
    const double ang = 2.0 * kPi / static_cast<double>(len) * (invert ? 1.0 : -1.0);
    const std::complex<double> wlen(std::cos(ang), std::sin(ang));
    for (std::size_t i = 0; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      const std::size_t half = len >> 1;
      for (std::size_t j = 0; j < half; ++j) {
        const std::complex<double> u = a[i + j];
        const std::complex<double> v = a[i + j + half] * w;
        a[i + j] = u + v;
        a[i + j + half] = u - v;
        w *= wlen;
      }
    }
  }

  if (invert) {
    const double inv_n = 1.0 / static_cast<double>(n);
    for (auto& x : a) {
      x *= inv_n;
    }
  }
}

}  // namespace

// =============================================================================
// 1. PBC Geometry Helpers
// =============================================================================

void map_to_simulation_cell(double* pos, std::size_t n_points, int ndim, const LatticeSpec& pbc) noexcept {
  if (!pbc.enabled || n_points == 0)
    return;
  assert(ndim == 3);
  (void)ndim;
  const auto& inv = pbc.inv_lattice;
  const auto& lat = pbc.lattice;
  for (std::size_t p = 0; p < n_points; ++p) {
    double* r = pos + 3 * p;
    const double rx = r[0];
    const double ry = r[1];
    const double rz = r[2];
    double sx = inv[0] * rx + inv[1] * ry + inv[2] * rz;
    double sy = inv[3] * rx + inv[4] * ry + inv[5] * rz;
    double sz = inv[6] * rx + inv[7] * ry + inv[8] * rz;
    sx -= std::floor(sx);
    sy -= std::floor(sy);
    sz -= std::floor(sz);
    r[0] = lat[0] * sx + lat[1] * sy + lat[2] * sz;
    r[1] = lat[3] * sx + lat[4] * sy + lat[5] * sz;
    r[2] = lat[6] * sx + lat[7] * sy + lat[8] * sz;
  }
}

void minimum_image_displacement(const double* disp, int ndim, const LatticeSpec& pbc, double* out) noexcept {
  if (!pbc.enabled) {
    if (out != disp) {
      for (int k = 0; k < ndim; ++k)
        out[k] = disp[k];
    }
    return;
  }
  assert(ndim == 3);
  (void)ndim;
  const auto& inv = pbc.inv_lattice;
  const auto& lat = pbc.lattice;
  const double dx = disp[0];
  const double dy = disp[1];
  const double dz = disp[2];
  double sx = inv[0] * dx + inv[1] * dy + inv[2] * dz;
  double sy = inv[3] * dx + inv[4] * dy + inv[5] * dz;
  double sz = inv[6] * dx + inv[7] * dy + inv[8] * dz;
  sx -= std::round(sx);
  sy -= std::round(sy);
  sz -= std::round(sz);
  out[0] = lat[0] * sx + lat[1] * sy + lat[2] * sz;
  out[1] = lat[3] * sx + lat[4] * sy + lat[5] * sz;
  out[2] = lat[6] * sx + lat[7] * sy + lat[8] * sz;
}

// =============================================================================
// 2. Multi-State Wavefunction Adapters
// =============================================================================

EnsembleWavefunction::EnsembleWavefunction(const Wavefunction& base_wf)
    : base_wf_(base_wf), stacked_sys_(base_wf.system()) {
  const int S = static_cast<int>(base_wf_.num_states());
  stacked_sys_.nspins[0] *= S;
  stacked_sys_.nspins[1] *= S;
}

PsiVal EnsembleWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  const std::size_t S = base_wf_.num_states();
  if (S == 1) {
    return base_wf_.eval_log_psi(R, arena);
  }
  const std::size_t ne_base = base_wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(base_wf_.system().ndim);
  const std::size_t d_base = ne_base * nd;
  assert(R.size() == S * d_base);

  core::ArenaScope scope(arena);
  std::vector<PsiVal> mat_vals(S * S);
  const double* flat_r = R.data();
  for (std::size_t i = 0; i < S; ++i) {
    core::ConstMatrixView ri(flat_r + i * d_base, ne_base, nd);
    base_wf_.eval_states_log_psi(ri, mat_vals.data() + i * S, arena);
  }

  double max_l = -std::numeric_limits<double>::infinity();
  for (std::size_t idx = 0; idx < S * S; ++idx) {
    if (std::isfinite(mat_vals[idx].log_abs)) {
      max_l = std::max(max_l, mat_vals[idx].log_abs);
    }
  }
  if (!std::isfinite(max_l)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), base_wf_.is_complex()};
  }

  if (!base_wf_.is_complex()) {
    core::MatrixView<double> M_scaled = core::make_arena_matrix<double>(arena, S, S, true);
    for (std::size_t i = 0; i < S; ++i) {
      for (std::size_t j = 0; j < S; ++j) {
        const PsiVal& v = mat_vals[i * S + j];
        if (v.sign_or_phase != 0.0 && std::isfinite(v.log_abs)) {
          M_scaled(i, j) = v.sign_or_phase * std::exp(v.log_abs - max_l);
        }
      }
    }
    const auto det = core::linalg::slogdet(M_scaled, &arena);
    if (det.sign == 0.0 || !std::isfinite(det.logabsdet)) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
    return PsiVal{det.sign, det.logabsdet + static_cast<double>(S) * max_l, false};
  }

  std::vector<std::complex<double>> Mc(S * S, std::complex<double>(0.0, 0.0));
  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = 0; j < S; ++j) {
      const PsiVal& v = mat_vals[i * S + j];
      if (std::isfinite(v.log_abs)) {
        Mc[i * S + j] = std::polar(std::exp(v.log_abs - max_l), v.sign_or_phase);
      }
    }
  }
  double phase = 0.0;
  double logabs = 0.0;
  if (!complex_slogdet_and_inv(Mc, S, phase, logabs, nullptr)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  return PsiVal{phase, logabs + static_cast<double>(S) * max_l, true};
}

JetEvalResult EnsembleWavefunction::eval_jet(core::ConstMatrixView R,
                                             double* grad_log_abs_out,
                                             double* grad_phase_out,
                                             core::Arena& arena,
                                             const double* metric_chol_LT) const {
  const std::size_t S = base_wf_.num_states();
  if (S == 1) {
    return base_wf_.eval_jet(R, grad_log_abs_out, grad_phase_out, arena, metric_chol_LT);
  }
  if (base_wf_.is_complex()) {
    throw std::logic_error("Complex EnsembleWavefunction::eval_jet is not required for real multi-state VMC");
  }

  const std::size_t ne_base = base_wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(base_wf_.system().ndim);
  const std::size_t d_base = ne_base * nd;
  const std::size_t d_tot = S * d_base;
  assert(R.size() == d_tot);

  core::ArenaScope scope(arena);
  std::vector<JetEvalResult> jets(S * S);
  core::MatrixView<double> grads_all = core::make_arena_matrix<double>(arena, S * S, d_base, true);
  const double* flat_r = R.data();

  for (std::size_t i = 0; i < S; ++i) {
    core::ConstMatrixView ri(flat_r + i * d_base, ne_base, nd);
    const double* chol_i = (metric_chol_LT != nullptr) ? (metric_chol_LT + i * 9 * ne_base) : nullptr;
    base_wf_.eval_states_jet(ri, jets.data() + i * S, grads_all.row_slice(i * S, S), core::MatrixView<double>{}, arena,
                             chol_i);
  }

  double max_l = -std::numeric_limits<double>::infinity();
  for (std::size_t idx = 0; idx < S * S; ++idx) {
    if (std::isfinite(jets[idx].psi.log_abs)) {
      max_l = std::max(max_l, jets[idx].psi.log_abs);
    }
  }
  JetEvalResult res{};
  res.psi.is_complex = false;
  if (!std::isfinite(max_l)) {
    res.psi.sign_or_phase = 0.0;
    res.psi.log_abs = -std::numeric_limits<double>::infinity();
    if (grad_log_abs_out != nullptr)
      std::memset(grad_log_abs_out, 0, d_tot * sizeof(double));
    return res;
  }

  core::jet::JetView<double> M_jet = core::jet::make_arena_jet<double>(arena, d_tot, S * S, true);
  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = 0; j < S; ++j) {
      const std::size_t flat_ij = i * S + j;
      const JetEvalResult& jr = jets[flat_ij];
      if (jr.psi.sign_or_phase == 0.0 || !std::isfinite(jr.psi.log_abs))
        continue;
      const double m_val = jr.psi.sign_or_phase * std::exp(jr.psi.log_abs - max_l);
      M_jet.val_ptr()[flat_ij] = m_val;
      const double* g_ij = grads_all.row_ptr(flat_ij);
      double g_sq = 0.0;
      for (std::size_t c = 0; c < d_base; ++c) {
        M_jet.grad_ptr(i * d_base + c)[flat_ij] = m_val * g_ij[c];
        g_sq += g_ij[c] * g_ij[c];
      }
      M_jet.lap_ptr()[flat_ij] = m_val * (jr.lap_log_abs + g_sq);
    }
  }

  core::jet::SlaterSlogdetJetOutput sl_out;
  core::jet::slater_slogdet_jet(M_jet, S, sl_out, &arena);
  res.psi.sign_or_phase = sl_out.sign;
  res.psi.log_abs = sl_out.logabsdet + static_cast<double>(S) * max_l;
  res.lap_log_abs = sl_out.lap;
  if (grad_log_abs_out != nullptr) {
    std::memcpy(grad_log_abs_out, sl_out.grad.data(), d_tot * sizeof(double));
  }
  return res;
}

PsiVal EnsembleWavefunction::eval_param_grad(core::ConstMatrixView R,
                                             double* dtheta_log_abs_out,
                                             double* dtheta_phase_out,
                                             core::Arena& arena,
                                             KfacBlockAccumulator* kfac_acc) const {
  const std::size_t S = base_wf_.num_states();
  if (S == 1) {
    return base_wf_.eval_param_grad(R, dtheta_log_abs_out, dtheta_phase_out, arena, kfac_acc);
  }
  const std::size_t P = base_wf_.num_params();
  const std::size_t ne_base = base_wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(base_wf_.system().ndim);
  const std::size_t d_base = ne_base * nd;
  assert(R.size() == S * d_base);

  if (dtheta_log_abs_out != nullptr && P > 0) {
    std::memset(dtheta_log_abs_out, 0, P * sizeof(double));
  }
  if (dtheta_phase_out != nullptr && P > 0) {
    std::memset(dtheta_phase_out, 0, P * sizeof(double));
  }

  core::ArenaScope scope(arena);
  std::vector<PsiVal> mat_vals(S * S);
  core::MatrixView<double> dp_re = core::make_arena_matrix<double>(arena, S * S, P, true);
  core::MatrixView<double> dp_im =
      base_wf_.is_complex() ? core::make_arena_matrix<double>(arena, S * S, P, true) : core::MatrixView<double>{};
  const double* flat_r = R.data();

  for (std::size_t i = 0; i < S; ++i) {
    core::ConstMatrixView ri(flat_r + i * d_base, ne_base, nd);
    core::MatrixView<double> sub_im = base_wf_.is_complex() ? dp_im.row_slice(i * S, S) : core::MatrixView<double>{};
    base_wf_.eval_states_param_grad(ri, mat_vals.data() + i * S, dp_re.row_slice(i * S, S), sub_im, arena, kfac_acc);
  }

  double max_l = -std::numeric_limits<double>::infinity();
  for (std::size_t idx = 0; idx < S * S; ++idx) {
    if (std::isfinite(mat_vals[idx].log_abs))
      max_l = std::max(max_l, mat_vals[idx].log_abs);
  }
  if (!std::isfinite(max_l)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), base_wf_.is_complex()};
  }

  if (!base_wf_.is_complex()) {
    core::MatrixView<double> M_scaled = core::make_arena_matrix<double>(arena, S, S, true);
    core::MatrixView<double> M_inv = core::make_arena_matrix<double>(arena, S, S, true);
    for (std::size_t i = 0; i < S; ++i) {
      for (std::size_t j = 0; j < S; ++j) {
        const PsiVal& v = mat_vals[i * S + j];
        if (v.sign_or_phase != 0.0 && std::isfinite(v.log_abs)) {
          M_scaled(i, j) = v.sign_or_phase * std::exp(v.log_abs - max_l);
        }
      }
    }
    const auto det = core::linalg::slogdet_and_inv(M_scaled, M_inv, &arena);
    if (det.sign == 0.0 || !std::isfinite(det.logabsdet)) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
    if (dtheta_log_abs_out != nullptr && P > 0) {
      for (std::size_t i = 0; i < S; ++i) {
        for (std::size_t j = 0; j < S; ++j) {
          const double w_ij = M_inv(j, i) * M_scaled(i, j);
          if (w_ij != 0.0 && std::isfinite(w_ij)) {
            core::linalg::axpy(P, w_ij, dp_re.row_ptr(i * S + j), dtheta_log_abs_out);
          }
        }
      }
    }
    return PsiVal{det.sign, det.logabsdet + static_cast<double>(S) * max_l, false};
  }

  std::vector<std::complex<double>> Mc(S * S, std::complex<double>(0.0, 0.0));
  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = 0; j < S; ++j) {
      const PsiVal& v = mat_vals[i * S + j];
      if (std::isfinite(v.log_abs)) {
        Mc[i * S + j] = std::polar(std::exp(v.log_abs - max_l), v.sign_or_phase);
      }
    }
  }
  double phase = 0.0;
  double logabs = 0.0;
  std::vector<std::complex<double>> Mc_inv;
  if (!complex_slogdet_and_inv(Mc, S, phase, logabs, &Mc_inv)) {
    return PsiVal{0.0, -std::numeric_limits<double>::infinity(), true};
  }
  for (std::size_t i = 0; i < S; ++i) {
    for (std::size_t j = 0; j < S; ++j) {
      // d(ln det M) = sum_{i,j} (M^{-1})_{j,i} M_{i,j} (dl_{i,j} + i dphi_{i,j})
      const std::complex<double> w_ij = Mc_inv[j * S + i] * Mc[i * S + j];
      const double* g_l = dp_re.row_ptr(i * S + j);
      const double* g_p = dp_im.row_ptr(i * S + j);
      if (dtheta_log_abs_out != nullptr) {
        for (std::size_t p = 0; p < P; ++p) {
          dtheta_log_abs_out[p] += w_ij.real() * g_l[p] - w_ij.imag() * g_p[p];
        }
      }
      if (dtheta_phase_out != nullptr) {
        for (std::size_t p = 0; p < P; ++p) {
          dtheta_phase_out[p] += w_ij.imag() * g_l[p] + w_ij.real() * g_p[p];
        }
      }
    }
  }
  return PsiVal{phase, logabs + static_cast<double>(S) * max_l, true};
}

StateTraceWavefunction::StateTraceWavefunction(const Wavefunction& base_wf)
    : base_wf_(base_wf), stacked_sys_(base_wf.system()) {
  const int S = static_cast<int>(base_wf_.num_states());
  stacked_sys_.nspins[0] *= S;
  stacked_sys_.nspins[1] *= S;
}

PsiVal StateTraceWavefunction::eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const {
  const std::size_t S = base_wf_.num_states();
  if (S == 1)
    return base_wf_.eval_log_psi(R, arena);

  const std::size_t ne_base = base_wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(base_wf_.system().ndim);
  const std::size_t d_base = ne_base * nd;
  assert(R.size() == S * d_base);

  core::ArenaScope scope(arena);
  std::vector<PsiVal> row_vals(S);
  double sign_prod = 1.0;
  double log_sum = 0.0;
  for (std::size_t i = 0; i < S; ++i) {
    core::ConstMatrixView ri(R.data() + i * d_base, ne_base, nd);
    base_wf_.eval_states_log_psi(ri, row_vals.data(), arena);
    sign_prod *= row_vals[i].sign_or_phase;
    log_sum += row_vals[i].log_abs;
  }
  return PsiVal{sign_prod, log_sum, false};
}

JetEvalResult StateTraceWavefunction::eval_jet(core::ConstMatrixView R,
                                               double* grad_log_abs_out,
                                               double* grad_phase_out,
                                               core::Arena& arena,
                                               const double* metric_chol_LT) const {
  const std::size_t S = base_wf_.num_states();
  if (S == 1) {
    return base_wf_.eval_jet(R, grad_log_abs_out, grad_phase_out, arena, metric_chol_LT);
  }
  const std::size_t ne_base = base_wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(base_wf_.system().ndim);
  const std::size_t d_base = ne_base * nd;
  assert(R.size() == S * d_base);

  core::ArenaScope scope(arena);
  std::vector<JetEvalResult> row_jets(S);
  core::MatrixView<double> row_grads = core::make_arena_matrix<double>(arena, S, d_base, true);
  double sign_prod = 1.0;
  double log_sum = 0.0;
  double lap_sum = 0.0;

  for (std::size_t i = 0; i < S; ++i) {
    core::ConstMatrixView ri(R.data() + i * d_base, ne_base, nd);
    const double* chol_i = (metric_chol_LT != nullptr) ? (metric_chol_LT + i * 9 * ne_base) : nullptr;
    base_wf_.eval_states_jet(ri, row_jets.data(), row_grads, core::MatrixView<double>{}, arena, chol_i);
    sign_prod *= row_jets[i].psi.sign_or_phase;
    log_sum += row_jets[i].psi.log_abs;
    lap_sum += row_jets[i].lap_log_abs;
    if (grad_log_abs_out != nullptr) {
      std::memcpy(grad_log_abs_out + i * d_base, row_grads.row_ptr(i), d_base * sizeof(double));
    }
  }
  if (grad_phase_out != nullptr) {
    std::memset(grad_phase_out, 0, S * d_base * sizeof(double));
  }
  JetEvalResult out{};
  out.psi = PsiVal{sign_prod, log_sum, false};
  out.lap_log_abs = lap_sum;
  out.lap_phase = 0.0;
  return out;
}

PsiVal StateTraceWavefunction::eval_param_grad(core::ConstMatrixView R,
                                               double* dtheta_log_abs_out,
                                               double* dtheta_phase_out,
                                               core::Arena& arena,
                                               KfacBlockAccumulator* kfac_acc) const {
  const std::size_t S = base_wf_.num_states();
  if (S == 1) {
    return base_wf_.eval_param_grad(R, dtheta_log_abs_out, dtheta_phase_out, arena, kfac_acc);
  }
  const std::size_t P = base_wf_.num_params();
  const std::size_t ne_base = base_wf_.system().num_electrons();
  const std::size_t nd = static_cast<std::size_t>(base_wf_.system().ndim);
  const std::size_t d_base = ne_base * nd;
  if (dtheta_log_abs_out != nullptr && P > 0)
    std::memset(dtheta_log_abs_out, 0, P * sizeof(double));
  if (dtheta_phase_out != nullptr && P > 0)
    std::memset(dtheta_phase_out, 0, P * sizeof(double));

  core::ArenaScope scope(arena);
  std::vector<PsiVal> row_vals(S);
  core::MatrixView<double> dp_re = core::make_arena_matrix<double>(arena, S, P, true);
  double sign_prod = 1.0;
  double log_sum = 0.0;
  for (std::size_t i = 0; i < S; ++i) {
    core::ConstMatrixView ri(R.data() + i * d_base, ne_base, nd);
    base_wf_.eval_states_param_grad(ri, row_vals.data(), dp_re, core::MatrixView<double>{}, arena, kfac_acc);
    sign_prod *= row_vals[i].sign_or_phase;
    log_sum += row_vals[i].log_abs;
    if (dtheta_log_abs_out != nullptr && P > 0) {
      core::linalg::axpy(P, 1.0, dp_re.row_ptr(i), dtheta_log_abs_out);
    }
  }
  return PsiVal{sign_prod, log_sum, false};
}

// =============================================================================
// 3. Legacy Metropolis-Hastings MCMC (`mcmc.py`)
// =============================================================================

namespace {

void legacy_harmonic_mean(const double* x,
                          std::size_t nelec,
                          int ndim,
                          const SystemSpec& sys,
                          double* hmean_out) noexcept {
  const std::size_t natoms = sys.num_atoms();
  for (std::size_t i = 0; i < nelec; ++i) {
    const double* ri = x + i * static_cast<std::size_t>(ndim);
    double inv_sum = 0.0;
    for (std::size_t a = 0; a < natoms; ++a) {
      double d2 = 0.0;
      for (int k = 0; k < ndim; ++k) {
        const double diff = ri[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
        d2 += diff * diff;
      }
      const double dist = std::sqrt(std::max(d2, 1.0e-30));
      inv_sum += 1.0 / dist;
    }
    hmean_out[i] = static_cast<double>(natoms) / std::max(inv_sum, 1.0e-30);
  }
}

double legacy_log_prob_gaussian(const double* x,
                                const double* mu,
                                const double* sigma_ne,
                                std::size_t nelec,
                                int ndim) noexcept {
  double numer = 0.0;
  double denom = 0.0;
  for (std::size_t i = 0; i < nelec; ++i) {
    const double s = sigma_ne[i];
    const double inv_s2 = 1.0 / (s * s);
    double sq = 0.0;
    for (int k = 0; k < ndim; ++k) {
      const double diff = x[i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k)] -
                          mu[i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k)];
      sq += diff * diff;
    }
    numer += -0.5 * sq * inv_s2;
    denom += static_cast<double>(ndim) * std::log(s);
  }
  return numer - denom;
}

}  // namespace

double legacy_mcmc_step(const Wavefunction& wf,
                        core::MatrixView<double> walkers_b_x_d,
                        double width,
                        const LegacyMcmcConfig& cfg,
                        std::uint64_t base_seed,
                        std::uint64_t step_idx,
                        core::ThreadArenaPool& pool) {
  const std::size_t B = walkers_b_x_d.rows();
  if (B == 0 || cfg.steps <= 0)
    return 0.0;

  const SystemSpec& sys = wf.system();
  const int ndim = sys.ndim;
  const std::size_t nelec = sys.num_electrons();
  const std::size_t D = sys.coord_dim();
  assert(walkers_b_x_d.cols() == D);

  const int blocks = std::max(cfg.blocks, 1);
  const bool use_atoms = cfg.scale_by_nuclear_distance && sys.num_atoms() > 0;
  if (blocks > 1 && use_atoms) {
    throw std::invalid_argument("Legacy mh_block_update does not support asymmetric nuclear scaling.");
  }

  const int nsteps = cfg.steps * blocks;
  const std::size_t blk_u = static_cast<std::size_t>(blocks);
  const std::size_t pad_e = (blk_u - (nelec % blk_u)) % blk_u;
  const std::size_t nelec_padded = nelec + pad_e;
  const std::size_t blk_elems = (nelec_padded / blk_u) * static_cast<std::size_t>(ndim);

  std::vector<std::size_t> accepts_per_w(B, 0);
  core::parallel_for_walkers(
      B, base_seed, step_idx,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        double* x1 = walkers_b_x_d.row_ptr(b);
        double* x2 = arena.alloc<double>(D);
        double* h1 = use_atoms ? arena.alloc<double>(nelec) : nullptr;
        double* h2 = use_atoms ? arena.alloc<double>(nelec) : nullptr;
        double* sig1 = use_atoms ? arena.alloc<double>(nelec) : nullptr;
        double* sig2 = use_atoms ? arena.alloc<double>(nelec) : nullptr;

        double lp_1 = 2.0 * wf.eval_log_psi(core::ConstMatrixView(x1, nelec, ndim), arena).log_abs;
        std::size_t local_acc = 0;

        for (int sub = 0; sub < nsteps; ++sub) {
          core::ArenaScope sub_scope(arena);
          double ratio = 0.0;
          double lp_2 = 0.0;

          if (blocks == 1) {
            if (!use_atoms) {
              for (std::size_t d = 0; d < D; ++d) {
                x2[d] = x1[d] + width * rng.normal();
              }
              map_to_simulation_cell(x2, nelec, ndim, sys.pbc);
              lp_2 = 2.0 * wf.eval_log_psi(core::ConstMatrixView(x2, nelec, ndim), arena).log_abs;
              ratio = lp_2 - lp_1;
            } else {
              legacy_harmonic_mean(x1, nelec, ndim, sys, h1);
              for (std::size_t i = 0; i < nelec; ++i) {
                sig1[i] = width * h1[i];
                for (int k = 0; k < ndim; ++k) {
                  x2[i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k)] =
                      x1[i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k)] + sig1[i] * rng.normal();
                }
              }
              map_to_simulation_cell(x2, nelec, ndim, sys.pbc);
              lp_2 = 2.0 * wf.eval_log_psi(core::ConstMatrixView(x2, nelec, ndim), arena).log_abs;
              legacy_harmonic_mean(x2, nelec, ndim, sys, h2);
              for (std::size_t i = 0; i < nelec; ++i)
                sig2[i] = width * h2[i];
              const double lq_1 = legacy_log_prob_gaussian(x1, x2, sig1, nelec, ndim);
              const double lq_2 = legacy_log_prob_gaussian(x2, x1, sig2, nelec, ndim);
              ratio = lp_2 + lq_2 - lp_1 - lq_1;
            }
          } else {
            std::memcpy(x2, x1, D * sizeof(double));
            const std::size_t ii = static_cast<std::size_t>(sub % blocks);
            const std::size_t start_d = ii * blk_elems;
            for (std::size_t j = 0; j < blk_elems; ++j) {
              const double z = rng.normal();
              if (start_d + j < D) {
                x2[start_d + j] += width * z;
              }
            }
            map_to_simulation_cell(x2, nelec, ndim, sys.pbc);
            lp_2 = 2.0 * wf.eval_log_psi(core::ConstMatrixView(x2, nelec, ndim), arena).log_abs;
            ratio = lp_2 - lp_1;
          }

          const double rnd = std::log(rng.uniform_open_closed());
          const bool cond = std::isfinite(lp_2) && !std::isnan(ratio) && (ratio > rnd);
          if (cond) {
            std::memcpy(x1, x2, D * sizeof(double));
            lp_1 = lp_2;
            ++local_acc;
          }
        }
        accepts_per_w[b] = local_acc;
      },
      pool);

  std::size_t tot_acc = 0;
  for (std::size_t b = 0; b < B; ++b)
    tot_acc += accepts_per_w[b];
  return static_cast<double>(tot_acc) / (static_cast<double>(nsteps) * static_cast<double>(B));
}

void update_mcmc_width(int t,
                       double& width,
                       int adapt_frequency,
                       double pmove,
                       std::vector<double>& pmoves,
                       double pmove_max,
                       double pmove_min) {
  if (adapt_frequency <= 0)
    return;
  if (static_cast<int>(pmoves.size()) < adapt_frequency) {
    pmoves.resize(static_cast<std::size_t>(adapt_frequency), 0.0);
  }
  const int t_since = t % adapt_frequency;
  pmoves[static_cast<std::size_t>(t_since)] = pmove;
  if (t > 0 && t_since == 0) {
    double sum = 0.0;
    for (int i = 0; i < adapt_frequency; ++i)
      sum += pmoves[static_cast<std::size_t>(i)];
    const double mean_p = sum / static_cast<double>(adapt_frequency);
    if (mean_p > pmove_max) {
      width *= 1.1;
    } else if (mean_p < pmove_min) {
      width /= 1.1;
    }
  }
}

// =============================================================================
// 4. Nuclear-Adaptive Local Length Scales & Block Partitioning (`local_scale.py`)
// =============================================================================

double compute_single_electron_local_scale(const double* r_e,
                                           const SystemSpec& sys,
                                           const LocalScaleConfig& cfg) noexcept {
  if (!cfg.use_nuclear_scale || sys.num_atoms() == 0) {
    return 1.0;
  }
  const std::size_t natoms = sys.num_atoms();
  const int ndim = sys.ndim;
  constexpr double kEpsSq = 1.0e-12;

  if (cfg.scale_mode == ScaleMode::kMin) {
    double min_r = std::numeric_limits<double>::infinity();
    for (std::size_t a = 0; a < natoms; ++a) {
      double disp[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < ndim; ++k) {
        disp[k] = r_e[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
      }
      if (sys.pbc.enabled) {
        minimum_image_displacement(disp, ndim, sys.pbc, disp);
      }
      double r_sq = 0.0;
      for (int k = 0; k < ndim; ++k)
        r_sq += disp[k] * disp[k];
      const double z_safe = std::max(sys.atoms[a].charge, 1.0);
      const double core_r = cfg.c_core / z_safe;
      const double r_eff = std::sqrt(r_sq + core_r * core_r + kEpsSq);
      min_r = std::min(min_r, r_eff);
    }
    return std::clamp(min_r, cfg.s_min, cfg.s_max);
  }

  if (cfg.scale_mode == ScaleMode::kHarmonic) {
    double inv_sum = 0.0;
    for (std::size_t a = 0; a < natoms; ++a) {
      double disp[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < ndim; ++k) {
        disp[k] = r_e[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
      }
      if (sys.pbc.enabled) {
        minimum_image_displacement(disp, ndim, sys.pbc, disp);
      }
      double r_sq = 0.0;
      for (int k = 0; k < ndim; ++k)
        r_sq += disp[k] * disp[k];
      const double z_safe = std::max(sys.atoms[a].charge, 1.0);
      const double core_r = cfg.c_core / z_safe;
      const double r_eff = std::sqrt(r_sq + core_r * core_r + kEpsSq);
      inv_sum += 1.0 / r_eff;
    }
    const double raw = static_cast<double>(natoms) / inv_sum;
    return std::clamp(raw, cfg.s_min, cfg.s_max);
  }

  // Default: kSoftmin (`sum_a softmax(-beta * r_eff) * r_eff`) via single-pass online max-shift
  // (zero heap/stack arrays, 1 pass over natoms!).
  double max_logit = -std::numeric_limits<double>::infinity();
  double w_sum = 0.0;
  double wr_sum = 0.0;
  for (std::size_t a = 0; a < natoms; ++a) {
    double disp[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < ndim; ++k) {
      disp[k] = r_e[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
    }
    if (sys.pbc.enabled) {
      minimum_image_displacement(disp, ndim, sys.pbc, disp);
    }
    double r_sq = 0.0;
    for (int k = 0; k < ndim; ++k)
      r_sq += disp[k] * disp[k];
    const double z_safe = std::max(sys.atoms[a].charge, 1.0);
    const double core_r = cfg.c_core / z_safe;
    const double r_eff = std::sqrt(r_sq + core_r * core_r + kEpsSq);
    const double logit = -cfg.softmin_beta * r_eff;
    if (logit > max_logit) {
      const double scale_old = (w_sum > 0.0) ? std::exp(max_logit - logit) : 0.0;
      w_sum = w_sum * scale_old + 1.0;
      wr_sum = wr_sum * scale_old + r_eff;
      max_logit = logit;
    } else {
      const double w = std::exp(logit - max_logit);
      w_sum += w;
      wr_sum += w * r_eff;
    }
  }
  const double raw = wr_sum / std::max(w_sum, 1.0e-30);
  return std::clamp(raw, cfg.s_min, cfg.s_max);
}

void compute_local_scale(core::ConstMatrixView pos_ne_x_d,
                         const SystemSpec& sys,
                         const LocalScaleConfig& cfg,
                         double* scale_out) noexcept {
  const std::size_t ne = pos_ne_x_d.rows();
  if (!cfg.use_nuclear_scale || sys.num_atoms() == 0) {
    for (std::size_t i = 0; i < ne; ++i)
      scale_out[i] = 1.0;
    return;
  }
  for (std::size_t i = 0; i < ne; ++i) {
    scale_out[i] = compute_single_electron_local_scale(pos_ne_x_d.row_ptr(i), sys, cfg);
  }
}

void compute_local_scale_and_log_grad(core::ConstMatrixView pos_ne_x_d,
                                      const SystemSpec& sys,
                                      const LocalScaleConfig& cfg,
                                      double* scale_out,
                                      core::MatrixView<double> grad_log_s_out) noexcept {
  const std::size_t ne = pos_ne_x_d.rows();
  const int ndim = sys.ndim;
  const bool with_grad = !grad_log_s_out.empty();
  if (!cfg.use_nuclear_scale || sys.num_atoms() == 0) {
    for (std::size_t i = 0; i < ne; ++i) {
      scale_out[i] = 1.0;
      if (with_grad) {
        double* g = grad_log_s_out.row_ptr(i);
        for (int k = 0; k < ndim; ++k)
          g[k] = 0.0;
      }
    }
    return;
  }
  if (!with_grad) {
    compute_local_scale(pos_ne_x_d, sys, cfg, scale_out);
    return;
  }

  const std::size_t natoms = sys.num_atoms();
  constexpr double kEpsSq = 1.0e-12;

  for (std::size_t i = 0; i < ne; ++i) {
    const double* r_e = pos_ne_x_d.row_ptr(i);
    double* g_out = grad_log_s_out.row_ptr(i);
    for (int k = 0; k < ndim; ++k)
      g_out[k] = 0.0;

    double raw = 1.0;
    double grad_raw[3] = {0.0, 0.0, 0.0};
    if (cfg.scale_mode == ScaleMode::kMin) {
      double min_r = std::numeric_limits<double>::infinity();
      double best_disp[3] = {0.0, 0.0, 0.0};
      for (std::size_t a = 0; a < natoms; ++a) {
        double disp[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ndim; ++k) {
          disp[k] = r_e[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
        }
        if (sys.pbc.enabled)
          minimum_image_displacement(disp, ndim, sys.pbc, disp);
        double r_sq = 0.0;
        for (int k = 0; k < ndim; ++k)
          r_sq += disp[k] * disp[k];
        const double z_safe = std::max(sys.atoms[a].charge, 1.0);
        const double core_r = cfg.c_core / z_safe;
        const double r_eff = std::sqrt(r_sq + core_r * core_r + kEpsSq);
        if (r_eff < min_r) {
          min_r = r_eff;
          for (int k = 0; k < ndim; ++k)
            best_disp[k] = disp[k];
        }
      }
      raw = min_r;
      const double inv_r = 1.0 / std::max(raw, 1.0e-30);
      for (int k = 0; k < ndim; ++k)
        grad_raw[k] = best_disp[k] * inv_r;
    } else if (cfg.scale_mode == ScaleMode::kHarmonic) {
      double inv_sum = 0.0;
      double g_acc[3] = {0.0, 0.0, 0.0};
      for (std::size_t a = 0; a < natoms; ++a) {
        double disp[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ndim; ++k) {
          disp[k] = r_e[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
        }
        if (sys.pbc.enabled)
          minimum_image_displacement(disp, ndim, sys.pbc, disp);
        double r_sq = 0.0;
        for (int k = 0; k < ndim; ++k)
          r_sq += disp[k] * disp[k];
        const double z_safe = std::max(sys.atoms[a].charge, 1.0);
        const double core_r = cfg.c_core / z_safe;
        const double inv_r = 1.0 / std::sqrt(r_sq + core_r * core_r + kEpsSq);
        inv_sum += inv_r;
        const double inv_r3 = inv_r * inv_r * inv_r;
        for (int k = 0; k < ndim; ++k)
          g_acc[k] += inv_r3 * disp[k];
      }
      raw = static_cast<double>(natoms) / std::max(inv_sum, 1.0e-30);
      const double fac = (raw * raw) / static_cast<double>(natoms);
      for (int k = 0; k < ndim; ++k)
        grad_raw[k] = fac * g_acc[k];
    } else {
      // Exact single-pass online r_ref-shifted softmin + gradient factorization
      // (ZERO heap allocs, ZERO far-field cancellation!).
      // With delta_a = r_a - r_ref:
      //   raw = r_ref + W_d / W
      //   grad_raw = ((1 + beta * (W_d / W)) * G0 - beta * G_d) / W
      double max_logit = -std::numeric_limits<double>::infinity();
      double r_ref = 0.0;
      double w_sum = 0.0;
      double wd_sum = 0.0;
      double g0[3] = {0.0, 0.0, 0.0};
      double gd[3] = {0.0, 0.0, 0.0};
      for (std::size_t a = 0; a < natoms; ++a) {
        double disp[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ndim; ++k) {
          disp[k] = r_e[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
        }
        if (sys.pbc.enabled)
          minimum_image_displacement(disp, ndim, sys.pbc, disp);
        double r_sq = 0.0;
        for (int k = 0; k < ndim; ++k)
          r_sq += disp[k] * disp[k];
        const double z_safe = std::max(sys.atoms[a].charge, 1.0);
        const double core_r = cfg.c_core / z_safe;
        const double r_eff = std::sqrt(r_sq + core_r * core_r + kEpsSq);
        const double inv_r = 1.0 / r_eff;
        const double logit = -cfg.softmin_beta * r_eff;
        if (logit > max_logit) {
          if (w_sum > 0.0) {
            const double sc = std::exp(max_logit - logit);
            const double dr = r_eff - r_ref;
            wd_sum = (wd_sum - dr * w_sum) * sc;
            w_sum = w_sum * sc + 1.0;
            for (int k = 0; k < ndim; ++k) {
              gd[k] = (gd[k] - dr * g0[k]) * sc;
              g0[k] = g0[k] * sc + inv_r * disp[k];
            }
          } else {
            w_sum = 1.0;
            wd_sum = 0.0;
            for (int k = 0; k < ndim; ++k) {
              g0[k] = inv_r * disp[k];
              gd[k] = 0.0;
            }
          }
          max_logit = logit;
          r_ref = r_eff;
        } else {
          const double w = std::exp(logit - max_logit);
          const double delta = r_eff - r_ref;
          w_sum += w;
          wd_sum += w * delta;
          const double w_inv_r = w * inv_r;
          const double wd_inv_r = w_inv_r * delta;
          for (int k = 0; k < ndim; ++k) {
            g0[k] += w_inv_r * disp[k];
            gd[k] += wd_inv_r * disp[k];
          }
        }
      }
      const double inv_ws = 1.0 / std::max(w_sum, 1.0e-30);
      const double mean_d = wd_sum * inv_ws;
      raw = r_ref + mean_d;
      const double c0 = (1.0 + cfg.softmin_beta * mean_d) * inv_ws;
      const double c1 = cfg.softmin_beta * inv_ws;
      for (int k = 0; k < ndim; ++k) {
        grad_raw[k] = c0 * g0[k] - c1 * gd[k];
      }
    }

    const double s_clip = std::clamp(raw, cfg.s_min, cfg.s_max);
    scale_out[i] = s_clip;
    if (raw > cfg.s_min && raw < cfg.s_max) {
      const double inv_s = 1.0 / s_clip;
      for (int k = 0; k < ndim; ++k)
        g_out[k] = grad_raw[k] * inv_s;
    }
  }
}

double log_prob_gaussian_per_electron(const double* x_target,
                                      const double* mu,
                                      double sigma,
                                      int ndim,
                                      const LatticeSpec& pbc) noexcept {
  double diff[3] = {0.0, 0.0, 0.0};
  for (int k = 0; k < ndim; ++k) {
    diff[k] = x_target[k] - mu[k];
  }
  if (pbc.enabled) {
    minimum_image_displacement(diff, ndim, pbc, diff);
  }
  double sq = 0.0;
  for (int k = 0; k < ndim; ++k)
    sq += diff[k] * diff[k];
  return -0.5 * sq / (sigma * sigma) - static_cast<double>(ndim) * std::log(sigma);
}

double log_prob_gaussian_masked(core::ConstMatrixView x_target_ne_x_d,
                                core::ConstMatrixView mu_ne_x_d,
                                const double* sigma_ne,
                                const bool* active_mask_ne,
                                const LatticeSpec& pbc) noexcept {
  const std::size_t ne = x_target_ne_x_d.rows();
  const int ndim = static_cast<int>(x_target_ne_x_d.cols());
  double sum = 0.0;
  for (std::size_t i = 0; i < ne; ++i) {
    if (active_mask_ne == nullptr || active_mask_ne[i]) {
      sum += log_prob_gaussian_per_electron(x_target_ne_x_d.row_ptr(i), mu_ne_x_d.row_ptr(i), sigma_ne[i], ndim, pbc);
    }
  }
  return sum;
}

std::vector<std::vector<bool>> make_block_masks(std::size_t nelec, int blocks) {
  if (nelec < 1) {
    throw std::invalid_argument("make_block_masks: nelec must be >= 1");
  }
  const std::size_t eff_blocks =
      std::min(std::max<std::size_t>(static_cast<std::size_t>(std::max(blocks, 1)), 1), nelec);
  std::vector<std::vector<bool>> masks(eff_blocks, std::vector<bool>(nelec, false));
  const std::size_t base_sz = nelec / eff_blocks;
  const std::size_t rem = nelec % eff_blocks;
  std::size_t cursor = 0;
  for (std::size_t b = 0; b < eff_blocks; ++b) {
    const std::size_t cnt = base_sz + (b < rem ? 1 : 0);
    for (std::size_t k = 0; k < cnt; ++k) {
      masks[b][cursor++] = true;
    }
  }
  return masks;
}

// =============================================================================
// 5. SamplerState, Step-Size Adaptation & Diagnostics
// =============================================================================

SamplerState init_sampler_state(std::size_t batch_size,
                                double move_width,
                                double secondary_move_width,
                                double target_pmove,
                                std::size_t pos_dim,
                                bool with_momentum) {
  const double w = std::max(move_width, 1.0e-8);
  const double sw = (secondary_move_width > 0.0) ? secondary_move_width : w;
  SamplerState st;
  st.width = w;
  st.secondary_width = sw;
  st.log_width_avg = std::log(w);
  st.adapt_h = 0.0;
  st.adapt_step = 0;
  st.log_psi_prev.assign(batch_size, 0.0);
  st.has_prev_log_psi = false;
  st.pmove_ema = target_pmove;
  st.ess_ema = 1.0;
  if (with_momentum && pos_dim > 0) {
    st.momentum.assign(batch_size * pos_dim, 0.0);
    st.has_momentum = false;
  }
  return st;
}

void adapt_primary_width(double& width,
                         double& log_width_avg,
                         double& adapt_h,
                         int& adapt_step,
                         double pmove,
                         bool should_adapt,
                         AdaptMode adapt_mode,
                         double target_pmove,
                         double adapt_rate,
                         double min_width,
                         double max_width) noexcept {
  if (!should_adapt || adapt_mode == AdaptMode::kNone)
    return;

  const double log_min = std::log(std::max(min_width, 1.0e-8));
  const double log_max = std::log(std::max(max_width, min_width));
  const int t = adapt_step + 1;
  const double t_f = static_cast<double>(t);
  const double err = pmove - target_pmove;

  if (adapt_mode == AdaptMode::kDualAveraging) {
    const double eta = std::max(1.0 / (t_f + 4.0), 0.15);
    const double h_new = (1.0 - eta) * adapt_h + eta * err;
    const double gain = std::min(20.0 * adapt_rate * std::min(std::sqrt(t_f), 2.0), 2.5);
    const double delta_log = std::clamp(gain * h_new, -0.5, 0.5);
    const double log_w_new = std::clamp(log_width_avg + delta_log, log_min, log_max);
    const double beta = std::max(std::pow(t_f, -0.6), 0.15);
    const double log_w_avg_new = std::clamp((1.0 - beta) * log_width_avg + beta * log_w_new, log_min, log_max);
    width = std::exp(log_w_new);
    log_width_avg = log_w_avg_new;
    adapt_h = h_new;
    adapt_step = t;
  } else if (adapt_mode == AdaptMode::kRobbinsMonro) {
    const double step_gain = (4.0 * adapt_rate) / std::sqrt(1.0 + t_f / 50.0);
    const double delta_log = std::clamp(step_gain * err, -0.5, 0.5);
    const double log_w_new = std::clamp(std::log(width) + delta_log, log_min, log_max);
    width = std::exp(log_w_new);
    log_width_avg = 0.9 * log_width_avg + 0.1 * log_w_new;
    adapt_h = 0.9 * adapt_h + 0.1 * err;
    adapt_step = t;
  } else if (adapt_mode == AdaptMode::kLegacy) {
    constexpr double kTol = 0.025;
    const double factor = (err > kTol) ? 1.1 : ((err < -kTol) ? (1.0 / 1.1) : 1.0);
    width = std::clamp(width * factor, min_width, max_width);
    log_width_avg = std::log(width);
    adapt_step = t;
  }
}

double adapt_secondary_width(double secondary_width,
                             int adapt_step_before,
                             double pmove_sec,
                             bool should_adapt,
                             AdaptMode adapt_mode,
                             double target_pmove_sec,
                             double adapt_rate,
                             double min_width,
                             double max_width) noexcept {
  if (!should_adapt || adapt_mode == AdaptMode::kNone)
    return secondary_width;

  const double log_min = std::log(std::max(min_width, 1.0e-8));
  const double log_max = std::log(std::max(max_width, min_width));
  const double t_f = static_cast<double>(adapt_step_before + 1);
  const double err = pmove_sec - target_pmove_sec;

  if (adapt_mode == AdaptMode::kLegacy) {
    constexpr double kTol = 0.025;
    const double factor = (err > kTol) ? 1.1 : ((err < -kTol) ? (1.0 / 1.1) : 1.0);
    return std::clamp(secondary_width * factor, min_width, max_width);
  }
  const double step_gain = (4.0 * adapt_rate) / std::sqrt(1.0 + t_f / 50.0);
  const double delta_log = std::clamp(step_gain * err, -0.5, 0.5);
  return std::exp(std::clamp(std::log(secondary_width) + delta_log, log_min, log_max));
}

void compute_core_mask(core::ConstMatrixView walkers_b_x_d,
                       const SystemSpec& sys,
                       bool* core_mask_b_x_ne_out,
                       double core_radius_factor,
                       double min_heavy_z) noexcept {
  const std::size_t B = walkers_b_x_d.rows();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t natoms = sys.num_atoms();
  if (natoms == 0) {
    std::fill(core_mask_b_x_ne_out, core_mask_b_x_ne_out + B * ne, false);
    return;
  }

  bool has_heavy = false;
  for (std::size_t a = 0; a < natoms; ++a) {
    if (sys.atoms[a].charge >= min_heavy_z) {
      has_heavy = true;
      break;
    }
  }

  for (std::size_t b = 0; b < B; ++b) {
    const double* wb = walkers_b_x_d.row_ptr(b);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* ri = wb + i * static_cast<std::size_t>(ndim);
      bool is_core = false;
      for (std::size_t a = 0; a < natoms; ++a) {
        const double z = sys.atoms[a].charge;
        const double z_safe = std::max(z, 1.0);
        const double cutoff = has_heavy ? ((z >= min_heavy_z) ? (core_radius_factor / z_safe) : -1.0) : (1.0 / z_safe);
        if (cutoff <= 0.0)
          continue;
        double disp[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ndim; ++k) {
          disp[k] = ri[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
        }
        if (sys.pbc.enabled) {
          minimum_image_displacement(disp, ndim, sys.pbc, disp);
        }
        double d2 = 0.0;
        for (int k = 0; k < ndim; ++k)
          d2 += disp[k] * disp[k];
        if (std::sqrt(d2 + 1.0e-12) < cutoff) {
          is_core = true;
          break;
        }
      }
      core_mask_b_x_ne_out[b * ne + i] = is_core;
    }
  }
}

void compute_msjd(core::ConstMatrixView pos_before_b_x_d,
                  core::ConstMatrixView pos_after_b_x_d,
                  const SystemSpec& sys,
                  double& msjd_total_out,
                  double& msjd_core_out,
                  double& msjd_valence_out) {
  const std::size_t B = pos_before_b_x_d.rows();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  if (B == 0 || ne == 0) {
    msjd_total_out = msjd_core_out = msjd_valence_out = 0.0;
    return;
  }

  const std::size_t natoms = sys.num_atoms();
  bool has_heavy = false;
  for (std::size_t a = 0; a < natoms; ++a) {
    if (sys.atoms[a].charge >= 3.0) {
      has_heavy = true;
      break;
    }
  }

  double tot_sum = 0.0;
  double core_sum = 0.0;
  double val_sum = 0.0;
  std::size_t core_cnt = 0;
  std::size_t val_cnt = 0;

#if defined(FERMINET_HAS_OPENMP)
#pragma omp parallel for schedule(static) reduction(+ : tot_sum, core_sum, val_sum, core_cnt, val_cnt) if (B >= 64)
#endif
  for (std::size_t b = 0; b < B; ++b) {
    const double* bef = pos_before_b_x_d.row_ptr(b);
    const double* aft = pos_after_b_x_d.row_ptr(b);
    for (std::size_t i = 0; i < ne; ++i) {
      const double* ri = bef + i * static_cast<std::size_t>(ndim);
      bool is_core = false;
      for (std::size_t a = 0; a < natoms; ++a) {
        const double z = sys.atoms[a].charge;
        const double z_safe = std::max(z, 1.0);
        const double cutoff = has_heavy ? ((z >= 3.0) ? (2.0 / z_safe) : -1.0) : (1.0 / z_safe);
        if (cutoff <= 0.0)
          continue;
        double cdisp[3] = {0.0, 0.0, 0.0};
        for (int k = 0; k < ndim; ++k)
          cdisp[k] = ri[k] - sys.atoms[a].coords[static_cast<std::size_t>(k)];
        if (sys.pbc.enabled)
          minimum_image_displacement(cdisp, ndim, sys.pbc, cdisp);
        double d2 = 0.0;
        for (int k = 0; k < ndim; ++k)
          d2 += cdisp[k] * cdisp[k];
        if (std::sqrt(d2 + 1.0e-12) < cutoff) {
          is_core = true;
          break;
        }
      }
      double disp[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < ndim; ++k) {
        disp[k] = aft[i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k)] - ri[k];
      }
      if (sys.pbc.enabled) {
        minimum_image_displacement(disp, ndim, sys.pbc, disp);
      }
      double sq = 0.0;
      for (int k = 0; k < ndim; ++k)
        sq += disp[k] * disp[k];
      tot_sum += sq;
      if (is_core) {
        core_sum += sq;
        ++core_cnt;
      } else {
        val_sum += sq;
        ++val_cnt;
      }
    }
  }

  msjd_total_out = tot_sum / static_cast<double>(B * ne);
  msjd_core_out = (core_cnt > 0) ? (core_sum / static_cast<double>(core_cnt)) : 0.0;
  msjd_valence_out = (val_cnt > 0) ? (val_sum / static_cast<double>(val_cnt)) : 0.0;
}

double compute_lag1_autocorr(const double* obs_before, const double* obs_after, std::size_t batch_size) noexcept {
  double sx = 0.0;
  double sy = 0.0;
  std::size_t cnt = 0;
  for (std::size_t b = 0; b < batch_size; ++b) {
    if (std::isfinite(obs_before[b]) && std::isfinite(obs_after[b])) {
      sx += obs_before[b];
      sy += obs_after[b];
      ++cnt;
    }
  }
  if (cnt < 2)
    return 0.0;
  const double inv_n = 1.0 / static_cast<double>(cnt);
  const double mx = sx * inv_n;
  const double my = sy * inv_n;

  double cov = 0.0;
  double vx = 0.0;
  double vy = 0.0;
  for (std::size_t b = 0; b < batch_size; ++b) {
    if (std::isfinite(obs_before[b]) && std::isfinite(obs_after[b])) {
      const double dx = obs_before[b] - mx;
      const double dy = obs_after[b] - my;
      cov += dx * dy;
      vx += dx * dx;
      vy += dy * dy;
    }
  }
  cov *= inv_n;
  vx *= inv_n;
  vy *= inv_n;
  const double denom = std::sqrt(std::max(vx * vy, 0.0));
  if (denom <= 1.0e-12)
    return 0.0;
  return std::clamp(cov / denom, -1.0, 1.0);
}

double integrated_autocorrelation_time(core::ConstMatrixView series_t_x_b,
                                       double c_window,
                                       std::vector<double>* acf_out) {
  const std::size_t T = series_t_x_b.rows();
  const std::size_t B = series_t_x_b.cols();
  if (T < 2 || B == 0) {
    if (acf_out != nullptr)
      acf_out->assign(T, 1.0);
    return 1.0;
  }

  // Global mean across all walkers and time steps (matching `samplers/diagnostics.py`).
  double global_sum = 0.0;
  for (std::size_t t = 0; t < T; ++t) {
    const double* row = series_t_x_b.row_ptr(t);
    for (std::size_t b = 0; b < B; ++b)
      global_sum += row[b];
  }
  const double global_mean = global_sum / static_cast<double>(T * B);

  std::size_t n_fft = 1;
  while (n_fft < 2 * T - 1)
    n_fft <<= 1;

  std::vector<double> acov(T, 0.0);
  std::vector<std::complex<double>> buf(n_fft);

  for (std::size_t b = 0; b < B; ++b) {
    std::fill(buf.begin(), buf.end(), std::complex<double>(0.0, 0.0));
    for (std::size_t t = 0; t < T; ++t) {
      buf[t] = std::complex<double>(series_t_x_b(t, b) - global_mean, 0.0);
    }
    fft_radix2(buf, false);
    for (std::size_t k = 0; k < n_fft; ++k) {
      const double p = std::norm(buf[k]);
      buf[k] = std::complex<double>(p, 0.0);
    }
    fft_radix2(buf, true);
    for (std::size_t lag = 0; lag < T; ++lag) {
      acov[lag] += buf[lag].real() / static_cast<double>(T - lag);
    }
  }

  for (std::size_t lag = 0; lag < T; ++lag) {
    acov[lag] /= static_cast<double>(B);
  }
  if (acov[0] <= 1.0e-15) {
    if (acf_out != nullptr)
      acf_out->assign(T, 1.0);
    return 1.0;
  }

  std::vector<double> acf(T, 1.0);
  for (std::size_t lag = 1; lag < T; ++lag) {
    acf[lag] = acov[lag] / acov[0];
  }

  double tau = 1.0;
  for (std::size_t lag = 1; lag < T; ++lag) {
    if (acf[lag] <= 0.0 && static_cast<double>(lag) >= c_window * tau) {
      break;
    }
    tau += 2.0 * acf[lag];
    if (static_cast<double>(lag) >= c_window * tau) {
      break;
    }
  }
  if (acf_out != nullptr)
    *acf_out = std::move(acf);
  return std::max(tau, 1.0);
}

// =============================================================================
// 6. UNR Drift Damping, Barker Proposal & SMC Reweighting
// =============================================================================

void unr_damped_velocity(core::ConstMatrixView force_ne_x_d,
                         const double* tau_ne,
                         double unr_a,
                         double max_global_drift_norm,
                         core::MatrixView<double> vel_out) noexcept {
  const std::size_t ne = force_ne_x_d.rows();
  const std::size_t nd = force_ne_x_d.cols();
  assert(vel_out.rows() == ne && vel_out.cols() == nd);

  if (unr_a <= 0.0) {
    for (std::size_t i = 0; i < ne; ++i) {
      std::memcpy(vel_out.row_ptr(i), force_ne_x_d.row_ptr(i), nd * sizeof(double));
    }
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      const double* f = force_ne_x_d.row_ptr(i);
      double* v = vel_out.row_ptr(i);
      const double tau = std::max(tau_ne[i], 0.0);

      double f_max = 0.0;
      for (std::size_t k = 0; k < nd; ++k) {
        const double af = std::abs(f[k]);
        if (af > f_max)
          f_max = af;
      }
      if (!(f_max > 0.0)) {
        for (std::size_t k = 0; k < nd; ++k)
          v[k] = 0.0;
        continue;
      }

      double sq_scaled = 0.0;
      for (std::size_t k = 0; k < nd; ++k) {
        const double s = f[k] / f_max;
        sq_scaled += s * s;
      }
      const double scaled_norm = std::sqrt(sq_scaled);
      const double f_norm = f_max * scaled_norm;
      const double r = std::sqrt(2.0 * unr_a * tau) * f_norm;

      if (r < 1.0e4) {
        const double scale = 2.0 / (std::hypot(1.0, r) + 1.0);
        for (std::size_t k = 0; k < nd; ++k)
          v[k] = scale * f[k];
      } else {
        const double inv_r = (std::isfinite(r) && r > 1.0) ? (1.0 / r) : 0.0;
        const double sat_ratio = 1.0 / (std::hypot(inv_r, 1.0) + inv_r);
        const double tau_safe = std::max(tau, 1.0e-30);
        const double mag = std::sqrt(2.0 / (unr_a * tau_safe)) * sat_ratio / scaled_norm;
        for (std::size_t k = 0; k < nd; ++k)
          v[k] = mag * (f[k] / f_max);
      }
    }
  }

  if (max_global_drift_norm > 0.0) {
    double u2 = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double half_tau = std::max(0.5 * tau_ne[i], 0.0);
      const double* v = vel_out.row_ptr(i);
      for (std::size_t k = 0; k < nd; ++k) {
        u2 += half_tau * (v[k] * v[k]);
      }
    }
    const double u_norm = std::sqrt(u2);
    if (u_norm > max_global_drift_norm) {
      const double cap_scale = max_global_drift_norm / std::max(u_norm, 1.0e-30);
      for (std::size_t i = 0; i < ne; ++i) {
        double* v = vel_out.row_ptr(i);
        for (std::size_t k = 0; k < nd; ++k)
          v[k] *= cap_scale;
      }
    }
  }
}

void unr_damped_drift(core::ConstMatrixView force_ne_x_d,
                      const double* tau_ne,
                      double unr_a,
                      double max_global_drift_norm,
                      core::MatrixView<double> drift_out) noexcept {
  const std::size_t ne = force_ne_x_d.rows();
  const std::size_t nd = force_ne_x_d.cols();
  assert(drift_out.rows() == ne && drift_out.cols() == nd);

  if (unr_a <= 0.0) {
    for (std::size_t i = 0; i < ne; ++i) {
      const double* f = force_ne_x_d.row_ptr(i);
      double* d = drift_out.row_ptr(i);
      for (std::size_t k = 0; k < nd; ++k)
        d[k] = tau_ne[i] * f[k];
    }
  } else {
    for (std::size_t i = 0; i < ne; ++i) {
      const double* f = force_ne_x_d.row_ptr(i);
      double* d = drift_out.row_ptr(i);
      const double tau = std::max(tau_ne[i], 0.0);

      double f_max = 0.0;
      for (std::size_t k = 0; k < nd; ++k) {
        const double af = std::abs(f[k]);
        if (af > f_max)
          f_max = af;
      }
      if (!(f_max > 0.0)) {
        for (std::size_t k = 0; k < nd; ++k)
          d[k] = 0.0;
        continue;
      }

      double sq_scaled = 0.0;
      for (std::size_t k = 0; k < nd; ++k) {
        const double s = f[k] / f_max;
        sq_scaled += s * s;
      }
      const double scaled_norm = std::sqrt(sq_scaled);
      const double f_norm = f_max * scaled_norm;
      const double r = std::sqrt(2.0 * unr_a * tau) * f_norm;

      if (r < 1.0e4) {
        const double scale = (2.0 * tau) / (std::hypot(1.0, r) + 1.0);
        for (std::size_t k = 0; k < nd; ++k)
          d[k] = scale * f[k];
      } else {
        const double inv_r = (std::isfinite(r) && r > 1.0) ? (1.0 / r) : 0.0;
        const double sat_ratio = 1.0 / (std::hypot(inv_r, 1.0) + inv_r);
        const double mag = std::sqrt(2.0 * tau / unr_a) * sat_ratio / scaled_norm;
        for (std::size_t k = 0; k < nd; ++k)
          d[k] = mag * (f[k] / f_max);
      }
    }
  }

  if (max_global_drift_norm > 0.0) {
    double u2 = 0.0;
    for (std::size_t i = 0; i < ne; ++i) {
      const double two_tau = std::max(2.0 * tau_ne[i], 1.0e-30);
      const double* d = drift_out.row_ptr(i);
      for (std::size_t k = 0; k < nd; ++k) {
        u2 += (d[k] * d[k]) / two_tau;
      }
    }
    const double u_norm = std::sqrt(u2);
    if (u_norm > max_global_drift_norm) {
      const double cap_scale = max_global_drift_norm / std::max(u_norm, 1.0e-30);
      for (std::size_t i = 0; i < ne; ++i) {
        double* d = drift_out.row_ptr(i);
        for (std::size_t k = 0; k < nd; ++k)
          d[k] *= cap_scale;
      }
    }
  }
}

double barker_log_prob_masked(core::ConstMatrixView x_target_ne_x_d,
                              core::ConstMatrixView x_source_ne_x_d,
                              core::ConstMatrixView score_source_ne_x_d,
                              const double* sigma_source_ne,
                              const bool* active_mask_ne,
                              const LatticeSpec& pbc) noexcept {
  const std::size_t ne = x_target_ne_x_d.rows();
  const int ndim = static_cast<int>(x_target_ne_x_d.cols());
  double total = 0.0;

  for (std::size_t i = 0; i < ne; ++i) {
    if (active_mask_ne != nullptr && !active_mask_ne[i])
      continue;
    const double* xt = x_target_ne_x_d.row_ptr(i);
    const double* xs = x_source_ne_x_d.row_ptr(i);
    const double* sc = score_source_ne_x_d.row_ptr(i);
    double diff[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < ndim; ++k)
      diff[k] = xt[k] - xs[k];
    if (pbc.enabled) {
      minimum_image_displacement(diff, ndim, pbc, diff);
    }
    double sq = 0.0;
    double skew = 0.0;
    for (int k = 0; k < ndim; ++k) {
      sq += diff[k] * diff[k];
      skew -= softplus_stable(-sc[k] * diff[k]);
    }
    const double sig = sigma_source_ne[i];
    total += -0.5 * sq / (sig * sig) - static_cast<double>(ndim) * std::log(sig) + skew;
  }
  return total;
}

void compute_smc_weights_and_ess(const double* log_psi_curr,
                                 const double* log_psi_prev,
                                 std::size_t batch_size,
                                 bool has_prev_log_psi,
                                 double log_weight_clip,
                                 double* weights_mean1_out,
                                 double* unnorm_u_out,
                                 double& ess_ratio_out) {
  if (batch_size == 0) {
    ess_ratio_out = 1.0;
    return;
  }
  if (!has_prev_log_psi) {
    for (std::size_t b = 0; b < batch_size; ++b) {
      weights_mean1_out[b] = 1.0;
      unnorm_u_out[b] = 1.0;
    }
    ess_ratio_out = 1.0;
    return;
  }

  std::vector<uint8_t> valid(batch_size, 0);
  std::vector<double> raw_log_w(batch_size, 0.0);
  std::vector<double> finite_vals;
  finite_vals.reserve(batch_size);

  for (std::size_t b = 0; b < batch_size; ++b) {
    if (std::isfinite(log_psi_curr[b]) && std::isfinite(log_psi_prev[b])) {
      valid[b] = 1;
      raw_log_w[b] = 2.0 * (log_psi_curr[b] - log_psi_prev[b]);
      finite_vals.push_back(raw_log_w[b]);
    }
  }

  if (finite_vals.empty()) {
    for (std::size_t b = 0; b < batch_size; ++b) {
      weights_mean1_out[b] = 1.0;
      unnorm_u_out[b] = 1.0;
    }
    ess_ratio_out = 1.0;
    return;
  }

  double center_log_w = 0.0;
  if (log_weight_clip > 0.0) {
    center_log_w = exact_median(finite_vals);
  }

  std::vector<double> log_w(batch_size, -std::numeric_limits<double>::infinity());
  double max_log_w = -std::numeric_limits<double>::infinity();
  for (std::size_t b = 0; b < batch_size; ++b) {
    if (valid[b] != 0) {
      const double lw = (log_weight_clip > 0.0) ? std::min(raw_log_w[b] - center_log_w, log_weight_clip) : raw_log_w[b];
      log_w[b] = lw;
      max_log_w = std::max(max_log_w, lw);
    }
  }

  double s1 = 0.0;
  double s2 = 0.0;
  for (std::size_t b = 0; b < batch_size; ++b) {
    if (valid[b] != 0 && std::isfinite(max_log_w)) {
      const double u = std::exp(log_w[b] - max_log_w);
      unnorm_u_out[b] = u;
      s1 += u;
      s2 += u * u;
    } else {
      unnorm_u_out[b] = 0.0;
    }
  }

  if (!(s1 > 0.0) || !(s2 > 0.0)) {
    for (std::size_t b = 0; b < batch_size; ++b) {
      weights_mean1_out[b] = 1.0;
      unnorm_u_out[b] = 1.0;
    }
    ess_ratio_out = 1.0;
    return;
  }

  const double b_f = static_cast<double>(batch_size);
  const double scale = b_f / s1;
  for (std::size_t b = 0; b < batch_size; ++b) {
    weights_mean1_out[b] = unnorm_u_out[b] * scale;
  }
  const double ess_r = (s1 * s1) / (b_f * s2);
  ess_ratio_out = std::clamp(ess_r, 1.0 / b_f, 1.0);
}

void systematic_resample_indices(const double* unnorm_weights, std::size_t n, double u0, std::size_t* indices_out) {
  if (n == 0)
    return;
  double w_sum = 0.0;
  for (std::size_t i = 0; i < n; ++i)
    w_sum += unnorm_weights[i];

  std::vector<double> cdf(n, 0.0);
  if (w_sum > 0.0) {
    double acc = 0.0;
    const double inv = 1.0 / std::max(w_sum, 1.0e-30);
    for (std::size_t i = 0; i < n; ++i) {
      acc += unnorm_weights[i] * inv;
      cdf[i] = acc;
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      cdf[i] = static_cast<double>(i + 1) / static_cast<double>(n);
    }
  }
  cdf[n - 1] = 1.0;

  const double max_grid = std::nextafter(1.0, 0.0);
  const double inv_n = 1.0 / static_cast<double>(n);
  for (std::size_t m = 0; m < n; ++m) {
    const double g = std::min((static_cast<double>(m) + u0) * inv_n, max_grid);
    auto it = std::upper_bound(cdf.begin(), cdf.end(), g);
    const std::size_t idx = static_cast<std::size_t>(it - cdf.begin());
    indices_out[m] = std::min(idx, n - 1);
  }
}

int compute_adaptive_steps(double ess_ratio,
                           bool resampled,
                           int base_steps,
                           bool adaptive_steps,
                           int min_steps,
                           int max_steps,
                           double ess_threshold,
                           double high_ess_threshold) noexcept {
  if (!adaptive_steps)
    return base_steps;

  const int lo = std::max(min_steps, 0);
  const int hi = std::max(max_steps, lo);
  if (resampled)
    return hi;

  constexpr double kEps = 1.0e-7;
  const double lo_ess = std::clamp(ess_threshold, 1.0e-12, 1.0 - 2.0 * kEps);
  const double hi_ess = std::clamp(high_ess_threshold, 1.0e-12, 1.0 - kEps);

  double frac = 0.0;
  if (hi_ess <= lo_ess) {
    frac = (ess_ratio >= hi_ess) ? 1.0 : 0.0;
  } else {
    const double kl_hi = -std::log(lo_ess);
    const double kl_lo = -std::log(hi_ess);
    const double log_kl_hi = std::log(kl_hi);
    const double log_kl_lo = std::log(kl_lo);
    const double ess_c = std::clamp(ess_ratio, 1.0e-12, 1.0);
    const double kl = -std::log1p(ess_c - 1.0);
    const double log_kl = std::log(std::max(kl, kl_lo));
    frac = std::clamp((log_kl_hi - log_kl) / std::max(log_kl_hi - log_kl_lo, 1.0e-6), 0.0, 1.0);
  }

  const int interp = static_cast<int>(std::llround(static_cast<double>(hi) - frac * static_cast<double>(hi - lo)));
  return std::clamp(interp, lo, hi);
}

// =============================================================================
// 7. Inner Chain Runners & Unified `QmcSampler`
// =============================================================================

namespace {

constexpr double kMaxSafeAbsLp = 1.0e30;
constexpr double kMaxSafeAbsForce = 1.0e15;

inline double safe_lp_from_psi(const PsiVal& pv) noexcept {
  if ((!pv.is_complex && pv.sign_or_phase == 0.0) || !std::isfinite(pv.log_abs)) {
    return -std::numeric_limits<double>::infinity();
  }
  return 2.0 * pv.log_abs;
}

inline bool lp_is_safe(double lp) noexcept {
  return std::isfinite(lp) && (std::abs(lp) < kMaxSafeAbsLp);
}

inline bool force_elem_is_safe(double f) noexcept {
  return std::isfinite(f) && (std::abs(f) < kMaxSafeAbsForce);
}

double run_rwmh_chain_impl(const Wavefunction& wf,
                           core::MatrixView<double> walkers_b_x_d,
                           double* lp_in_out,
                           int num_steps,
                           double width,
                           int blocks,
                           const LocalScaleConfig& scale_cfg,
                           std::uint64_t base_seed,
                           std::uint64_t step_tag,
                           core::ThreadArenaPool& pool) {
  const std::size_t B = walkers_b_x_d.rows();
  if (B == 0 || num_steps <= 0)
    return 0.0;

  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t D = sys.coord_dim();
  const auto block_masks = make_block_masks(ne, blocks);
  const std::size_t eff_blocks = block_masks.size();
  const int total_substeps = num_steps * static_cast<int>(eff_blocks);
  const bool asymmetric = scale_cfg.use_nuclear_scale && sys.num_atoms() > 0;

  // Flatten bool masks into contiguous char arrays for fast pointer access.
  std::vector<std::unique_ptr<bool[]>> raw_masks(eff_blocks);
  for (std::size_t mb = 0; mb < eff_blocks; ++mb) {
    raw_masks[mb].reset(new bool[ne]);
    for (std::size_t i = 0; i < ne; ++i)
      raw_masks[mb][i] = block_masks[mb][i];
  }

  std::vector<std::size_t> accepts_per_w(B, 0);
  core::parallel_for_walkers(
      B, base_seed, step_tag,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        double* x1 = walkers_b_x_d.row_ptr(b);
        double* x2 = arena.alloc<double>(D);
        double* s1 = arena.alloc<double>(ne);
        double* s2 = arena.alloc<double>(ne);
        double* sig1 = arena.alloc<double>(ne);
        double* sig2 = arena.alloc<double>(ne);
        double lp_1 = lp_in_out[b];
        bool state_1_ok = lp_is_safe(lp_1);
        std::size_t local_acc = 0;

        if (asymmetric) {
          core::ConstMatrixView x1_init(x1, ne, static_cast<std::size_t>(ndim));
          compute_local_scale(x1_init, sys, scale_cfg, s1);
          for (std::size_t i = 0; i < ne; ++i)
            sig1[i] = width * s1[i];
        } else {
          for (std::size_t i = 0; i < ne; ++i)
            sig1[i] = width;
        }

        for (int sub = 0; sub < total_substeps; ++sub) {
          core::ArenaScope sub_scope(arena);
          const bool* active_mask =
              (eff_blocks > 1) ? raw_masks[static_cast<std::size_t>(sub) % eff_blocks].get() : nullptr;

          core::ConstMatrixView x1_mat(x1, ne, static_cast<std::size_t>(ndim));

          for (std::size_t i = 0; i < ne; ++i) {
            const bool active = (active_mask == nullptr) || active_mask[i];
            for (int k = 0; k < ndim; ++k) {
              const double eps = rng.normal();
              const std::size_t idx = i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k);
              x2[idx] = active ? (x1[idx] + sig1[i] * eps) : x1[idx];
            }
          }
          if (sys.pbc.enabled) {
            map_to_simulation_cell(x2, ne, ndim, sys.pbc);
          }

          core::ConstMatrixView x2_mat(x2, ne, static_cast<std::size_t>(ndim));
          const double lp_2 = safe_lp_from_psi(wf.eval_log_psi(x2_mat, arena));
          const bool state_2_ok = lp_is_safe(lp_2);

          double log_ratio = 0.0;
          bool q_valid = true;
          bool q_rev_finite = true;
          if (asymmetric) {
            if (active_mask == nullptr) {
              compute_local_scale(x2_mat, sys, scale_cfg, s2);
              for (std::size_t i = 0; i < ne; ++i)
                sig2[i] = width * s2[i];
            } else {
              for (std::size_t i = 0; i < ne; ++i) {
                sig2[i] = active_mask[i]
                              ? (width * compute_single_electron_local_scale(x2_mat.row_ptr(i), sys, scale_cfg))
                              : sig1[i];
              }
            }
            const double lq_fwd = log_prob_gaussian_masked(x2_mat, x1_mat, sig1, active_mask, sys.pbc);
            const double lq_rev = log_prob_gaussian_masked(x1_mat, x2_mat, sig2, active_mask, sys.pbc);
            log_ratio = lp_2 + lq_rev - lp_1 - lq_fwd;
            q_valid = std::isfinite(lq_fwd) && !std::isnan(lq_rev);
            q_rev_finite = std::isfinite(lq_rev);
          } else {
            log_ratio = lp_2 - lp_1;
          }

          const double log_u = std::log(rng.uniform_open_closed());
          const bool valid_2 = state_2_ok && q_valid;
          const bool cond =
              state_1_ok ? (valid_2 && !std::isnan(log_ratio) && (log_ratio > log_u)) : (valid_2 && q_rev_finite);
          if (cond) {
            std::memcpy(x1, x2, D * sizeof(double));
            if (asymmetric)
              std::memcpy(sig1, sig2, ne * sizeof(double));
            lp_1 = lp_2;
            state_1_ok = state_2_ok;
            ++local_acc;
          }
        }
        lp_in_out[b] = lp_1;
        accepts_per_w[b] = local_acc;
      },
      pool);

  std::size_t tot_acc = 0;
  for (std::size_t b = 0; b < B; ++b)
    tot_acc += accepts_per_w[b];
  return static_cast<double>(tot_acc) / (static_cast<double>(total_substeps) * static_cast<double>(B));
}

double run_unr_mala_chain_impl(const Wavefunction& wf,
                               const SpatialValueAndGradFn& custom_vg_fn,
                               core::MatrixView<double> walkers_b_x_d,
                               double* lp_in_out,
                               core::MatrixView<double> force_b_x_d,
                               int num_steps,
                               double width,
                               int blocks,
                               const LocalScaleConfig& scale_cfg,
                               double unr_a,
                               bool unr_use_barker,
                               double max_global_drift_norm,
                               bool unr_metric_drift,
                               double momentum_persistence,
                               double* momentum_b_x_d,
                               bool momentum_initialized,
                               std::uint64_t base_seed,
                               std::uint64_t step_tag,
                               core::ThreadArenaPool& pool) {
  const std::size_t B = walkers_b_x_d.rows();
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t D = sys.coord_dim();
  const bool use_ghmc = (momentum_persistence > 0.0) && (!unr_use_barker) && (momentum_b_x_d != nullptr);
  if (B == 0)
    return 0.0;
  if (num_steps <= 0) {
    if (use_ghmc && !momentum_initialized) {
      core::parallel_for_walkers(
          B, base_seed, step_tag,
          [&](std::size_t b, core::Arena&, core::PCG64& rng) {
            double* m = momentum_b_x_d + b * D;
            for (std::size_t d = 0; d < D; ++d)
              m[d] = rng.normal();
          },
          pool);
    }
    return 0.0;
  }

  const auto block_masks = make_block_masks(ne, blocks);
  const std::size_t eff_blocks = block_masks.size();
  const int total_substeps = num_steps * static_cast<int>(eff_blocks);
  const bool asymmetric = scale_cfg.use_nuclear_scale && sys.num_atoms() > 0;
  const bool use_fp_drift = asymmetric && unr_metric_drift && (!unr_use_barker);
  const double gamma = use_ghmc ? std::clamp(momentum_persistence, 0.0, 0.999) : 0.0;
  const double noise_scale = std::sqrt(std::max(1.0 - gamma * gamma, 0.0));

  std::vector<std::unique_ptr<bool[]>> raw_masks(eff_blocks);
  for (std::size_t mb = 0; mb < eff_blocks; ++mb) {
    raw_masks[mb].reset(new bool[ne]);
    for (std::size_t i = 0; i < ne; ++i)
      raw_masks[mb][i] = block_masks[mb][i];
  }

  std::vector<std::size_t> accepts_per_w(B, 0);
  core::parallel_for_walkers(
      B, base_seed, step_tag,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        double* x1 = walkers_b_x_d.row_ptr(b);
        double* force1 = force_b_x_d.row_ptr(b);
        double lp_1 = lp_in_out[b];
        bool f1_ok = true;
        for (std::size_t d = 0; d < D; ++d) {
          if (!force_elem_is_safe(force1[d])) {
            f1_ok = false;
            force1[d] = 0.0;
          }
        }
        bool state_1_ok = lp_is_safe(lp_1) && f1_ok;
        double* mom = use_ghmc ? (momentum_b_x_d + b * D) : nullptr;
        if (use_ghmc && !momentum_initialized) {
          for (std::size_t d = 0; d < D; ++d)
            mom[d] = rng.normal();
        }

        double* x2 = arena.alloc<double>(D);
        double* grad2_raw = arena.alloc<double>(D);
        double* force2 = arena.alloc<double>(D);
        double* f_eff_buf = arena.alloc<double>(D);
        double* g_log_s = use_fp_drift ? arena.alloc<double>(D) : nullptr;
        double* s1 = arena.alloc<double>(ne);
        double* s2 = arena.alloc<double>(ne);
        double* sig1 = arena.alloc<double>(ne);
        double* sig2 = arena.alloc<double>(ne);
        double* tau1 = arena.alloc<double>(ne);
        double* tau2 = arena.alloc<double>(ne);
        double* ds1 = arena.alloc<double>(D);
        double* ds2 = arena.alloc<double>(D);
        double* p_in = arena.alloc<double>(D);
        double* p_half = arena.alloc<double>(D);
        double* p_out = arena.alloc<double>(D);

        core::ConstMatrixView x0_mat(x1, ne, static_cast<std::size_t>(ndim));
        compute_local_scale_and_log_grad(x0_mat, sys, scale_cfg, s1,
                                         use_fp_drift
                                             ? core::MatrixView<double>(g_log_s, ne, static_cast<std::size_t>(ndim))
                                             : core::MatrixView<double>{});
        for (std::size_t i = 0; i < ne; ++i) {
          sig1[i] = width * s1[i];
          tau1[i] = 0.5 * sig1[i] * sig1[i];
        }
        if (unr_use_barker) {
          unr_damped_velocity(core::ConstMatrixView(force1, ne, static_cast<std::size_t>(ndim)), tau1, unr_a,
                              max_global_drift_norm, core::MatrixView<double>(ds1, ne, static_cast<std::size_t>(ndim)));
        } else {
          for (std::size_t d = 0; d < D; ++d) {
            f_eff_buf[d] = use_fp_drift ? (force1[d] + 2.0 * g_log_s[d]) : force1[d];
          }
          unr_damped_drift(core::ConstMatrixView(f_eff_buf, ne, static_cast<std::size_t>(ndim)), tau1, unr_a,
                           max_global_drift_norm, core::MatrixView<double>(ds1, ne, static_cast<std::size_t>(ndim)));
        }

        std::size_t local_acc = 0;

        for (int sub = 0; sub < total_substeps; ++sub) {
          core::ArenaScope sub_scope(arena);
          const bool* active_mask =
              (eff_blocks > 1) ? raw_masks[static_cast<std::size_t>(sub) % eff_blocks].get() : nullptr;

          if (unr_use_barker) {
            for (std::size_t i = 0; i < ne; ++i) {
              const bool active = (active_mask == nullptr) || active_mask[i];
              for (int k = 0; k < ndim; ++k) {
                const std::size_t idx = i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k);
                const double z = sig1[i] * rng.normal();
                const double u_flip = rng.uniform_01();
                const double p_pos = sigmoid_stable(ds1[idx] * z);
                const double sign = (u_flip < p_pos) ? 1.0 : -1.0;
                x2[idx] = active ? (x1[idx] + sign * z) : x1[idx];
              }
            }
          } else {
            // Exact cancellation-free telescoping involution for both UNR-MALA (gamma=0) & UNR-GHMC (gamma>0):
            for (std::size_t i = 0; i < ne; ++i) {
              const bool active = (active_mask == nullptr) || active_mask[i];
              const double inv_sig1 = 1.0 / std::max(sig1[i], 1.0e-30);
              for (int k = 0; k < ndim; ++k) {
                const std::size_t idx = i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k);
                const double eps = rng.normal();
                p_in[idx] = use_ghmc ? (gamma * mom[idx] + noise_scale * eps) : eps;
                const double u1 = ds1[idx] * inv_sig1;
                p_half[idx] = p_in[idx] + u1;
                x2[idx] = active ? (x1[idx] + sig1[i] * p_half[idx]) : x1[idx];
              }
            }
          }

          if (sys.pbc.enabled) {
            map_to_simulation_cell(x2, ne, ndim, sys.pbc);
          }

          core::ConstMatrixView x1_mat(x1, ne, static_cast<std::size_t>(ndim));
          core::ConstMatrixView x2_mat(x2, ne, static_cast<std::size_t>(ndim));
          PsiVal psi2{};
          if (custom_vg_fn) {
            psi2 = custom_vg_fn(x2_mat, grad2_raw, arena);
          } else {
            psi2 = wf.eval_jet(x2_mat, grad2_raw, nullptr, arena).psi;
          }
          const double lp_2 = safe_lp_from_psi(psi2);
          const bool lp_2_ok = lp_is_safe(lp_2);

          bool force2_finite = true;
          for (std::size_t d = 0; d < D; ++d) {
            const double fval = 2.0 * grad2_raw[d];
            if (!force_elem_is_safe(fval)) {
              force2_finite = false;
              force2[d] = 0.0;
            } else {
              force2[d] = fval;
            }
          }
          const bool state_2_ok = lp_2_ok && force2_finite;

          if (asymmetric) {
            compute_local_scale_and_log_grad(x2_mat, sys, scale_cfg, s2,
                                             use_fp_drift
                                                 ? core::MatrixView<double>(g_log_s, ne, static_cast<std::size_t>(ndim))
                                                 : core::MatrixView<double>{});
          } else {
            std::memcpy(s2, s1, ne * sizeof(double));
          }
          for (std::size_t i = 0; i < ne; ++i) {
            sig2[i] = width * s2[i];
            tau2[i] = 0.5 * sig2[i] * sig2[i];
          }

          double lq_fwd = 0.0;
          double lq_rev = 0.0;
          if (unr_use_barker) {
            unr_damped_velocity(core::ConstMatrixView(force2, ne, static_cast<std::size_t>(ndim)), tau2, unr_a,
                                max_global_drift_norm,
                                core::MatrixView<double>(ds2, ne, static_cast<std::size_t>(ndim)));
            lq_fwd =
                barker_log_prob_masked(x2_mat, x1_mat, core::ConstMatrixView(ds1, ne, static_cast<std::size_t>(ndim)),
                                       sig1, active_mask, sys.pbc);
            lq_rev =
                barker_log_prob_masked(x1_mat, x2_mat, core::ConstMatrixView(ds2, ne, static_cast<std::size_t>(ndim)),
                                       sig2, active_mask, sys.pbc);
          } else {
            for (std::size_t d = 0; d < D; ++d) {
              f_eff_buf[d] = use_fp_drift ? (force2[d] + 2.0 * g_log_s[d]) : force2[d];
            }
            unr_damped_drift(core::ConstMatrixView(f_eff_buf, ne, static_cast<std::size_t>(ndim)), tau2, unr_a,
                             max_global_drift_norm, core::MatrixView<double>(ds2, ne, static_cast<std::size_t>(ndim)));
            for (std::size_t i = 0; i < ne; ++i) {
              const bool active = (active_mask == nullptr) || active_mask[i];
              const double inv_sig2 = 1.0 / std::max(sig2[i], 1.0e-30);
              const double s_ratio = s1[i] / std::max(s2[i], 1.0e-30);
              double pin_sq = 0.0;
              double pout_sq = 0.0;
              for (int k = 0; k < ndim; ++k) {
                const std::size_t idx = i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k);
                const double u2 = ds2[idx] * inv_sig2;
                p_out[idx] = s_ratio * p_half[idx] + u2;
                pin_sq += p_in[idx] * p_in[idx];
                pout_sq += p_out[idx] * p_out[idx];
              }
              if (active) {
                lq_fwd += -0.5 * pin_sq - static_cast<double>(ndim) * std::log(sig1[i]);
                lq_rev += -0.5 * pout_sq - static_cast<double>(ndim) * std::log(sig2[i]);
              }
            }
          }

          const double log_ratio = lp_2 + lq_rev - lp_1 - lq_fwd;
          const double log_u = std::log(rng.uniform_open_closed());
          const bool valid_2 = state_2_ok && std::isfinite(lq_fwd) && !std::isnan(lq_rev);
          const bool accepted = state_1_ok ? (valid_2 && !std::isnan(log_ratio) && (log_ratio > log_u))
                                           : (valid_2 && std::isfinite(lq_rev));
          if (use_ghmc) {
            for (std::size_t i = 0; i < ne; ++i) {
              if (active_mask != nullptr && !active_mask[i])
                continue;
              for (int k = 0; k < ndim; ++k) {
                const std::size_t idx = i * static_cast<std::size_t>(ndim) + static_cast<std::size_t>(k);
                mom[idx] = accepted ? (state_1_ok ? p_out[idx] : p_in[idx]) : (-p_in[idx]);
              }
            }
          }
          if (accepted) {
            std::memcpy(x1, x2, D * sizeof(double));
            std::memcpy(force1, force2, D * sizeof(double));
            std::memcpy(s1, s2, ne * sizeof(double));
            std::memcpy(sig1, sig2, ne * sizeof(double));
            std::memcpy(tau1, tau2, ne * sizeof(double));
            std::memcpy(ds1, ds2, D * sizeof(double));
            lp_1 = lp_2;
            state_1_ok = state_2_ok;
            ++local_acc;
          }
        }
        lp_in_out[b] = lp_1;
        accepts_per_w[b] = local_acc;
      },
      pool);

  std::size_t tot_acc = 0;
  for (std::size_t b = 0; b < B; ++b)
    tot_acc += accepts_per_w[b];
  return static_cast<double>(tot_acc) / (static_cast<double>(total_substeps) * static_cast<double>(B));
}

double logsumexp_array(const double* x, std::size_t n) noexcept {
  double m = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(x[i]))
      m = std::max(m, x[i]);
  }
  if (!std::isfinite(m))
    return -std::numeric_limits<double>::infinity();
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (std::isfinite(x[i]))
      s += std::exp(x[i] - m);
  }
  return m + std::log(s);
}

std::size_t sample_categorical_logits(const double* logits, std::size_t K, core::PCG64& rng) {
  double m = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    if (std::isfinite(logits[k]))
      m = std::max(m, logits[k]);
  }
  if (!std::isfinite(m)) {
    return static_cast<std::size_t>(rng.bounded_u64(K));
  }
  double tot = 0.0;
  double probs[64];
  std::vector<double> heap_probs;
  double* p = (K <= 64) ? probs : (heap_probs.resize(K), heap_probs.data());
  for (std::size_t k = 0; k < K; ++k) {
    p[k] = std::isfinite(logits[k]) ? std::exp(logits[k] - m) : 0.0;
    tot += p[k];
  }
  if (!(tot > 0.0))
    return 0;
  const double u = rng.uniform_01() * tot;
  double cdf = 0.0;
  for (std::size_t k = 0; k + 1 < K; ++k) {
    cdf += p[k];
    if (u < cdf)
      return k;
  }
  return K - 1;
}

double run_single_electron_mtm_chain_impl(const Wavefunction& wf,
                                          core::MatrixView<double> walkers_b_x_d,
                                          double* lp_in_out,
                                          int num_sweeps,
                                          double width,
                                          int n_trials,
                                          bool use_mtm_without_se_fn,
                                          const LocalScaleConfig& scale_cfg,
                                          std::uint64_t base_seed,
                                          std::uint64_t step_tag,
                                          core::ThreadArenaPool& pool) {
  const std::size_t B = walkers_b_x_d.rows();
  if (B == 0 || num_sweeps <= 0)
    return 0.0;

  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;

  const bool use_incremental = wf.supports_single_electron() && (n_trials >= 2);
  const bool use_mtm = use_incremental || (use_mtm_without_se_fn && (n_trials >= 2));

  if (!use_mtm && !wf.supports_single_electron()) {
    return run_rwmh_chain_impl(wf, walkers_b_x_d, lp_in_out, num_sweeps, width, static_cast<int>(ne), scale_cfg,
                               base_seed, step_tag, pool);
  }

  const std::size_t K = static_cast<std::size_t>(std::max(n_trials, 1));
  const std::size_t total_moves = static_cast<std::size_t>(num_sweeps) * ne;
  std::vector<std::size_t> accepts_per_w(B, 0);

  core::parallel_for_walkers(
      B, base_seed, step_tag,
      [&](std::size_t b, core::Arena& arena, core::PCG64& rng) {
        double* x_flat = walkers_b_x_d.row_ptr(b);
        double lp_cur = lp_in_out[b];
        std::size_t local_acc = 0;

        auto state_x =
            wf.init_single_electron(core::ConstMatrixView(x_flat, ne, static_cast<std::size_t>(ndim)), arena);

        if (K == 1) {
          // Single-proposal incremental single-electron sweep (`accept_single_electron`).
          double y_prop[3] = {0.0, 0.0, 0.0};
          for (std::size_t mv = 0; mv < total_moves; ++mv) {
            core::ArenaScope mv_scope(arena);
            const std::size_t e_idx = mv % ne;
            const double* x_e = x_flat + e_idx * static_cast<std::size_t>(ndim);
            const double sig_x = width * compute_single_electron_local_scale(x_e, sys, scale_cfg);
            for (int k = 0; k < ndim; ++k)
              y_prop[k] = x_e[k] + sig_x * rng.normal();
            if (sys.pbc.enabled)
              map_to_simulation_cell(y_prop, 1, ndim, sys.pbc);

            const PsiVal rat = wf.ratio_single_electron(*state_x, e_idx, y_prop, arena);
            const double lp_y = lp_cur + 2.0 * rat.log_abs;
            double log_ratio = 2.0 * rat.log_abs;
            bool q_valid = true;
            if (scale_cfg.use_nuclear_scale && sys.num_atoms() > 0) {
              const double sig_y = width * compute_single_electron_local_scale(y_prop, sys, scale_cfg);
              const double lq_fwd = log_prob_gaussian_per_electron(y_prop, x_e, sig_x, ndim, sys.pbc);
              const double lq_rev = log_prob_gaussian_per_electron(x_e, y_prop, sig_y, ndim, sys.pbc);
              log_ratio += lq_rev - lq_fwd;
              q_valid = std::isfinite(lq_fwd) && !std::isnan(lq_rev);
            }
            const double log_u = std::log(rng.uniform_open_closed());
            if (std::isfinite(lp_y) && q_valid && !std::isnan(log_ratio) && log_ratio > log_u) {
              wf.accept_single_electron(*state_x, e_idx, y_prop, arena);
              std::memcpy(x_flat + e_idx * static_cast<std::size_t>(ndim), y_prop,
                          static_cast<std::size_t>(ndim) * sizeof(double));
              lp_cur = lp_y;
              ++local_acc;
            }
          }
          lp_in_out[b] = lp_cur;
          accepts_per_w[b] = local_acc;
          return;
        }

        // K >= 2 Multiple-Try Metropolis (Liu, Liang & Wong 2000).
        // Exact algebraic identity: since both y_sel and x*_j differ from x ONLY at electron e_idx,
        // log|Psi(x*_j)/Psi(y_sel)| + log|Psi(y_sel)/Psi(x)| == log|Psi(x*_j)/Psi(x)|!
        // Thus x*_j ratios are evaluated directly against `*state_x` with ZERO per-move
        // `init_single_electron(pos_y)` rebuild, calling `accept_single_electron` ONLY on accept!
        core::MatrixView<double> y_cand = core::make_arena_matrix<double>(arena, K, static_cast<std::size_t>(ndim));
        core::MatrixView<double> x_star = core::make_arena_matrix<double>(arena, K - 1, static_cast<std::size_t>(ndim));
        double* sig_y = arena.alloc<double>(K);
        double* log_w_y = arena.alloc<double>(K);
        double* log_w_rev = arena.alloc<double>(K);
        PsiVal* ratios_y = arena.alloc<PsiVal>(K);
        PsiVal* ratios_xstar = arena.alloc<PsiVal>(K - 1);

        for (std::size_t mv = 0; mv < total_moves; ++mv) {
          core::ArenaScope mv_scope(arena);
          const std::size_t e_idx = mv % ne;
          const double* x_e = x_flat + e_idx * static_cast<std::size_t>(ndim);
          const double sig_x = width * compute_single_electron_local_scale(x_e, sys, scale_cfg);

          for (std::size_t k = 0; k < K; ++k) {
            double* yk = y_cand.row_ptr(k);
            for (int c = 0; c < ndim; ++c)
              yk[c] = x_e[c] + sig_x * rng.normal();
          }
          if (sys.pbc.enabled) {
            map_to_simulation_cell(y_cand.data(), K, ndim, sys.pbc);
          }

          wf.ratios_single_electron_batch(*state_x, e_idx, y_cand, ratios_y, arena);

          bool any_finite_y = false;
          for (std::size_t k = 0; k < K; ++k) {
            const double dlog = ratios_y[k].log_abs;
            sig_y[k] = width * compute_single_electron_local_scale(y_cand.row_ptr(k), sys, scale_cfg);
            const double lq_x_given_y = log_prob_gaussian_per_electron(x_e, y_cand.row_ptr(k), sig_y[k], ndim, sys.pbc);
            const double lw_raw = 2.0 * dlog + lq_x_given_y;
            if (std::isfinite(dlog) && std::isfinite(lw_raw) && ratios_y[k].sign_or_phase != 0.0) {
              log_w_y[k] = lw_raw;
              any_finite_y = true;
            } else {
              log_w_y[k] = -std::numeric_limits<double>::infinity();
            }
          }
          if (!any_finite_y)
            continue;

          const std::size_t chosen_j = sample_categorical_logits(log_w_y, K, rng);
          const double* y_sel = y_cand.row_ptr(chosen_j);
          const double sig_ysel = sig_y[chosen_j];
          const double dlog_ysel = ratios_y[chosen_j].log_abs;
          const double lp_y = lp_cur + 2.0 * dlog_ysel;

          for (std::size_t j = 0; j < K - 1; ++j) {
            double* xs = x_star.row_ptr(j);
            for (int c = 0; c < ndim; ++c)
              xs[c] = y_sel[c] + sig_ysel * rng.normal();
          }
          if (sys.pbc.enabled) {
            map_to_simulation_cell(x_star.data(), K - 1, ndim, sys.pbc);
          }

          wf.ratios_single_electron_batch(*state_x, e_idx, x_star, ratios_xstar, arena);

          for (std::size_t j = 0; j < K - 1; ++j) {
            const double dlog_xs_from_x = ratios_xstar[j].log_abs;
            const double sig_xs = width * compute_single_electron_local_scale(x_star.row_ptr(j), sys, scale_cfg);
            const double lq_y_given_xs =
                log_prob_gaussian_per_electron(y_sel, x_star.row_ptr(j), sig_xs, ndim, sys.pbc);
            const double lw_rev = 2.0 * dlog_xs_from_x + lq_y_given_xs;
            if (std::isfinite(dlog_xs_from_x) && std::isfinite(lw_rev) && ratios_xstar[j].sign_or_phase != 0.0) {
              log_w_rev[j] = lw_rev;
            } else {
              log_w_rev[j] = -std::numeric_limits<double>::infinity();
            }
          }
          log_w_rev[K - 1] = log_prob_gaussian_per_electron(y_sel, x_e, sig_x, ndim, sys.pbc);

          const double log_num = logsumexp_array(log_w_y, K);
          const double log_den = logsumexp_array(log_w_rev, K);
          const double log_alpha = log_num - log_den;
          const double log_u = std::log(rng.uniform_open_closed());

          const bool valid = std::isfinite(dlog_ysel) && std::isfinite(lp_y) && std::isfinite(log_alpha);
          if (valid && log_alpha > log_u) {
            wf.accept_single_electron(*state_x, e_idx, y_sel, arena);
            std::memcpy(x_flat + e_idx * static_cast<std::size_t>(ndim), y_sel,
                        static_cast<std::size_t>(ndim) * sizeof(double));
            lp_cur = lp_y;
            ++local_acc;
          }
        }

        lp_in_out[b] = lp_cur;
        accepts_per_w[b] = local_acc;
      },
      pool);

  std::size_t tot_acc = 0;
  for (std::size_t b = 0; b < B; ++b)
    tot_acc += accepts_per_w[b];
  return static_cast<double>(tot_acc) / (static_cast<double>(total_moves) * static_cast<double>(B));
}

}  // namespace

QmcSampler::QmcSampler(SamplerConfig cfg, SpatialValueAndGradFn custom_vg_fn)
    : cfg_(cfg), eff_scale_(cfg.scale), custom_vg_fn_(std::move(custom_vg_fn)) {
  if (cfg_.kernel == SamplerKernel::kHybrid && cfg_.hybrid_secondary_kernel != SamplerKernel::kMultiscaleRwmh &&
      cfg_.hybrid_secondary_kernel != SamplerKernel::kSingleElectron) {
    throw std::invalid_argument("QmcSampler: hybrid_secondary_kernel must be kMultiscaleRwmh or kSingleElectron");
  }
  if (cfg_.scale.s_min <= 0.0 || cfg_.scale.s_max < cfg_.scale.s_min) {
    throw std::invalid_argument("QmcSampler: require 0 < s_min <= s_max");
  }
  if (cfg_.kernel == SamplerKernel::kRwmh) {
    eff_scale_.use_nuclear_scale = false;
  }

  const bool uses_grad = (cfg_.kernel == SamplerKernel::kUnrMala) || (cfg_.kernel == SamplerKernel::kUnrGhmc) ||
                         (cfg_.kernel == SamplerKernel::kHybrid);
  if (cfg_.unr_use_barker || !uses_grad) {
    eff_persistence_ = 0.0;
  } else if (cfg_.unr_momentum_persistence > 0.0) {
    eff_persistence_ = std::min(cfg_.unr_momentum_persistence, 0.999);
  } else if (cfg_.kernel == SamplerKernel::kUnrGhmc) {
    eff_persistence_ = 0.70;
  } else {
    eff_persistence_ = 0.0;
  }
  eff_metric_drift_ =
      cfg_.unr_metric_drift.has_value() ? *cfg_.unr_metric_drift : (cfg_.kernel == SamplerKernel::kUnrGhmc);

  if (cfg_.target_pmove > 0.0) {
    eff_target_pmove_ = cfg_.target_pmove;
  } else if (eff_persistence_ > 0.0) {
    eff_target_pmove_ = 0.68;
  } else if (cfg_.kernel == SamplerKernel::kUnrMala || cfg_.kernel == SamplerKernel::kHybrid) {
    eff_target_pmove_ = 0.574;
  } else if (cfg_.kernel == SamplerKernel::kMultiscaleRwmh) {
    eff_target_pmove_ = 0.42;
  } else {
    eff_target_pmove_ = 0.50;
  }
}

SamplerDiagnostics QmcSampler::step(const Wavefunction& wf,
                                    core::MatrixView<double> walkers_b_x_d,
                                    SamplerState& sampler_state,
                                    std::uint64_t base_seed,
                                    std::uint64_t step_idx,
                                    double* weights_out,
                                    core::ThreadArenaPool& pool) const {
  const std::size_t B = walkers_b_x_d.rows();
  const SystemSpec& sys = wf.system();
  const std::size_t ne = sys.num_electrons();
  const int ndim = sys.ndim;
  const std::size_t D = sys.coord_dim();
  assert(walkers_b_x_d.cols() == D);

  if (sampler_state.log_psi_prev.size() != B) {
    sampler_state.log_psi_prev.assign(B, 0.0);
    sampler_state.has_prev_log_psi = false;
  }
  const bool use_ghmc = (eff_persistence_ > 0.0);
  if (use_ghmc && sampler_state.momentum.size() != B * D) {
    sampler_state.momentum.assign(B * D, 0.0);
    sampler_state.has_momentum = false;
  }

  const bool uses_grad = (cfg_.kernel == SamplerKernel::kUnrMala) || (cfg_.kernel == SamplerKernel::kUnrGhmc) ||
                         (cfg_.kernel == SamplerKernel::kHybrid);

  // 1. Evaluate initial log|Psi| (and force if uses_grad) at CURRENT parameters.
  std::vector<double> log_psi_curr(B, 0.0);
  core::Tensor<double> force_curr;
  if (uses_grad) {
    force_curr.resize({B, D}, true);
  }

  core::parallel_for_walkers(
      B, base_seed, step_idx * 4ULL + 0ULL,
      [&](std::size_t b, core::Arena& arena, core::PCG64&) {
        core::ConstMatrixView r_mat(walkers_b_x_d.row_ptr(b), ne, static_cast<std::size_t>(ndim));
        if (uses_grad) {
          double* grad_buf = arena.alloc<double>(D);
          PsiVal pv{};
          if (custom_vg_fn_) {
            pv = custom_vg_fn_(r_mat, grad_buf, arena);
          } else {
            pv = wf.eval_jet(r_mat, grad_buf, nullptr, arena).psi;
          }
          log_psi_curr[b] = ((!pv.is_complex && pv.sign_or_phase == 0.0) || !std::isfinite(pv.log_abs))
                                ? -std::numeric_limits<double>::infinity()
                                : pv.log_abs;
          double* fb = force_curr.matrix_view().row_ptr(b);
          for (std::size_t d = 0; d < D; ++d)
            fb[d] = 2.0 * grad_buf[d];
        } else {
          const PsiVal pv = wf.eval_log_psi(r_mat, arena);
          log_psi_curr[b] = ((!pv.is_complex && pv.sign_or_phase == 0.0) || !std::isfinite(pv.log_abs))
                                ? -std::numeric_limits<double>::infinity()
                                : pv.log_abs;
        }
      },
      pool);

  // 1.5. Moving-node cross-step GHMC momentum shock absorber:
  //      Exact N(0, I)-preserving OU refresh `c_w = exp(-0.5 * ((dlp - mean)/0.25)^2)`.
  //      Bit-identical (`c_w == 1`) on fixed parameters.
  if (use_ghmc && sampler_state.has_momentum && B > 0) {
    std::vector<double> safe_dlp(B, 0.0);
    std::vector<std::uint8_t> fin_dlp(B, 0);
    double sum_dlp = 0.0;
    std::size_t valid_cnt = 0;
    for (std::size_t b = 0; b < B; ++b) {
      const double raw = log_psi_curr[b] - sampler_state.log_psi_prev[b];
      if (std::isfinite(raw)) {
        fin_dlp[b] = 1;
        safe_dlp[b] = raw;
        sum_dlp += raw;
        ++valid_cnt;
      }
    }
    const double mean_dlp = (valid_cnt > 0) ? (sum_dlp / static_cast<double>(valid_cnt)) : 0.0;
    core::parallel_for_walkers(
        B, base_seed ^ 0x51C0FFEEULL, step_idx * 4ULL + 0ULL,
        [&](std::size_t b, core::Arena&, core::PCG64& rng) {
          double c_w = 0.0;
          if (sampler_state.has_prev_log_psi && fin_dlp[b] != 0) {
            const double z = (safe_dlp[b] - mean_dlp) * 4.0;
            c_w = std::exp(-0.5 * z * z);
          }
          if (c_w == 1.0)
            return;
          const double noise = std::sqrt(std::max(1.0 - c_w * c_w, 0.0));
          double* m = sampler_state.momentum.data() + b * D;
          for (std::size_t d = 0; d < D; ++d) {
            m[d] = c_w * m[d] + noise * rng.normal();
          }
        },
        pool);
  }

  // 2. Optional SMC importance reweighting & ESS-triggered systematic resampling.
  std::vector<double> weights_mean1(B, 1.0);
  std::vector<double> unnorm_u(B, 1.0);
  double ess_ratio = 1.0;
  bool resampled = false;

  if (cfg_.smc_enabled) {
    compute_smc_weights_and_ess(log_psi_curr.data(), sampler_state.log_psi_prev.data(), B,
                                sampler_state.has_prev_log_psi, cfg_.smc_log_weight_clip, weights_mean1.data(),
                                unnorm_u.data(), ess_ratio);

    resampled = sampler_state.has_prev_log_psi && (ess_ratio < cfg_.smc_ess_threshold);
    if (resampled) {
      core::PCG64 smc_rng = core::PCG64::for_walker(base_seed, step_idx * 4ULL + 1ULL, 0ULL);
      const double u0 = smc_rng.uniform_01();
      std::vector<std::size_t> anc_idx(B, 0);
      systematic_resample_indices(unnorm_u.data(), B, u0, anc_idx.data());

      core::Tensor<double> old_walkers({B, D}, false);
      for (std::size_t b = 0; b < B; ++b) {
        std::memcpy(old_walkers.matrix_view().row_ptr(b), walkers_b_x_d.row_ptr(b), D * sizeof(double));
      }
      std::vector<double> old_lp = log_psi_curr;
      core::Tensor<double> old_force;
      if (uses_grad)
        old_force = force_curr;
      for (std::size_t b = 0; b < B; ++b) {
        const std::size_t src = anc_idx[b];
        std::memcpy(walkers_b_x_d.row_ptr(b), old_walkers.matrix_view().row_ptr(src), D * sizeof(double));
        log_psi_curr[b] = old_lp[src];
        if (uses_grad) {
          std::memcpy(force_curr.matrix_view().row_ptr(b), old_force.matrix_view().row_ptr(src), D * sizeof(double));
        }
      }
      if (use_ghmc) {
        // Give cloned walkers fresh independent N(0, I) velocities upon SMC resampling.
        core::parallel_for_walkers(
            B, base_seed ^ 0x5AC12345ULL, step_idx * 4ULL + 1ULL,
            [&](std::size_t b, core::Arena&, core::PCG64& rng) {
              double* m = sampler_state.momentum.data() + b * D;
              for (std::size_t d = 0; d < D; ++d)
                m[d] = rng.normal();
            },
            pool);
        sampler_state.has_momentum = true;
      }
    }
  } else if (cfg_.smc_adaptive_steps) {
    // SMC-free wavefunction-drift ESS estimation for dynamic step-count scheduling (zero resampling!).
    compute_smc_weights_and_ess(log_psi_curr.data(), sampler_state.log_psi_prev.data(), B,
                                sampler_state.has_prev_log_psi, cfg_.smc_log_weight_clip, weights_mean1.data(),
                                unnorm_u.data(), ess_ratio);
  }

  std::vector<double> lp_chain(B, 0.0);
  for (std::size_t b = 0; b < B; ++b)
    lp_chain[b] = 2.0 * log_psi_curr[b];

  core::Tensor<double> pos_pre_mcmc;
  if (cfg_.compute_diagnostics) {
    pos_pre_mcmc.resize({B, D}, false);
    for (std::size_t b = 0; b < B; ++b) {
      std::memcpy(pos_pre_mcmc.matrix_view().row_ptr(b), walkers_b_x_d.row_ptr(b), D * sizeof(double));
    }
  }

  // 3. Execute MCMC rejuvenation kernel.
  int steps_taken = 0;
  double pmove_primary = 0.0;
  double pmove_sec = 0.0;
  double pmove_report = 0.0;
  bool primary_ran = false;
  bool sec_ran = false;
  const bool do_adapt_steps = cfg_.smc_adaptive_steps;

  if (cfg_.kernel == SamplerKernel::kRwmh || cfg_.kernel == SamplerKernel::kMultiscaleRwmh) {
    const int n_steps = compute_adaptive_steps(ess_ratio, resampled, cfg_.steps, do_adapt_steps, cfg_.smc_min_steps,
                                               cfg_.smc_max_steps, cfg_.smc_ess_threshold, cfg_.smc_high_ess_threshold);
    pmove_primary = run_rwmh_chain_impl(wf, walkers_b_x_d, lp_chain.data(), n_steps, sampler_state.width, cfg_.blocks,
                                        eff_scale_, base_seed, step_idx * 4ULL + 2ULL, pool);
    steps_taken = n_steps;
    pmove_report = pmove_primary;
    primary_ran = (n_steps > 0);
  } else if (cfg_.kernel == SamplerKernel::kUnrMala || cfg_.kernel == SamplerKernel::kUnrGhmc) {
    const int n_steps = compute_adaptive_steps(ess_ratio, resampled, cfg_.steps, do_adapt_steps, cfg_.smc_min_steps,
                                               cfg_.smc_max_steps, cfg_.smc_ess_threshold, cfg_.smc_high_ess_threshold);
    pmove_primary = run_unr_mala_chain_impl(wf, custom_vg_fn_, walkers_b_x_d, lp_chain.data(), force_curr.matrix_view(),
                                            n_steps, sampler_state.width, cfg_.blocks, eff_scale_, cfg_.unr_a,
                                            cfg_.unr_use_barker, cfg_.unr_max_global_drift_norm, eff_metric_drift_,
                                            eff_persistence_, use_ghmc ? sampler_state.momentum.data() : nullptr,
                                            sampler_state.has_momentum, base_seed, step_idx * 4ULL + 2ULL, pool);
    if (use_ghmc)
      sampler_state.has_momentum = true;
    steps_taken = n_steps;
    pmove_report = pmove_primary;
    primary_ran = (n_steps > 0);
  } else if (cfg_.kernel == SamplerKernel::kSingleElectron) {
    const int n_sweeps =
        compute_adaptive_steps(ess_ratio, resampled, cfg_.single_electron_sweeps, do_adapt_steps, cfg_.smc_min_steps,
                               cfg_.smc_max_steps, cfg_.smc_ess_threshold, cfg_.smc_high_ess_threshold);
    pmove_primary = run_single_electron_mtm_chain_impl(
        wf, walkers_b_x_d, lp_chain.data(), n_sweeps, sampler_state.width, cfg_.single_electron_trials,
        cfg_.use_mtm_without_se_fn, eff_scale_, base_seed, step_idx * 4ULL + 2ULL, pool);
    steps_taken = n_sweeps;
    pmove_report = pmove_primary;
    primary_ran = (n_sweeps > 0);
  } else {
    // kHybrid
    int n_mala = cfg_.hybrid_mala_steps;
    int n_sec = cfg_.hybrid_secondary_steps;
    if (do_adapt_steps) {
      const int base_tot = std::max(cfg_.hybrid_mala_steps + cfg_.hybrid_secondary_steps, 1);
      const int tot_adapt =
          compute_adaptive_steps(ess_ratio, resampled, base_tot, true, cfg_.smc_min_steps, cfg_.smc_max_steps,
                                 cfg_.smc_ess_threshold, cfg_.smc_high_ess_threshold);
      const double mala_frac = static_cast<double>(cfg_.hybrid_mala_steps) / static_cast<double>(base_tot);
      n_mala = std::clamp(static_cast<int>(std::llround(tot_adapt * mala_frac)), 0, tot_adapt);
      n_sec = tot_adapt - n_mala;
    }

    pmove_primary = run_unr_mala_chain_impl(wf, custom_vg_fn_, walkers_b_x_d, lp_chain.data(), force_curr.matrix_view(),
                                            n_mala, sampler_state.width, cfg_.blocks, eff_scale_, cfg_.unr_a,
                                            cfg_.unr_use_barker, cfg_.unr_max_global_drift_norm, eff_metric_drift_,
                                            eff_persistence_, use_ghmc ? sampler_state.momentum.data() : nullptr,
                                            sampler_state.has_momentum, base_seed, step_idx * 4ULL + 2ULL, pool);
    if (use_ghmc)
      sampler_state.has_momentum = true;

    if (cfg_.hybrid_secondary_kernel == SamplerKernel::kSingleElectron) {
      pmove_sec = run_single_electron_mtm_chain_impl(
          wf, walkers_b_x_d, lp_chain.data(), n_sec, sampler_state.secondary_width, cfg_.single_electron_trials,
          cfg_.use_mtm_without_se_fn, eff_scale_, base_seed, step_idx * 4ULL + 3ULL, pool);
    } else {
      pmove_sec = run_rwmh_chain_impl(wf, walkers_b_x_d, lp_chain.data(), n_sec, sampler_state.secondary_width,
                                      cfg_.blocks, eff_scale_, base_seed, step_idx * 4ULL + 3ULL, pool);
    }
    steps_taken = n_mala + n_sec;
    primary_ran = (n_mala > 0);
    sec_ran = (n_sec > 0);
    if (steps_taken > 0) {
      pmove_report = (static_cast<double>(n_mala) * pmove_primary + static_cast<double>(n_sec) * pmove_sec) /
                     static_cast<double>(steps_taken);
    }
  }

  // 4. Adapt primary and secondary proposal widths.
  const int prev_adapt_step = sampler_state.adapt_step;
  adapt_primary_width(sampler_state.width, sampler_state.log_width_avg, sampler_state.adapt_h, sampler_state.adapt_step,
                      pmove_primary, primary_ran, cfg_.adapt_mode, eff_target_pmove_, cfg_.adapt_rate, cfg_.min_width,
                      cfg_.max_width);

  if (cfg_.kernel == SamplerKernel::kHybrid) {
    sampler_state.secondary_width =
        adapt_secondary_width(sampler_state.secondary_width, prev_adapt_step, pmove_sec, sec_ran, cfg_.adapt_mode, 0.50,
                              cfg_.adapt_rate, cfg_.min_width, cfg_.max_width);
  } else {
    sampler_state.secondary_width = sampler_state.width;
  }

  // 5. Update cached log_psi_prev preserving exact 0-step SMC Radon-Nikodym invariant.
  std::vector<double> log_psi_final(B, 0.0);
  bool final_all_finite = true;
  for (std::size_t b = 0; b < B; ++b) {
    log_psi_final[b] = 0.5 * lp_chain[b];
    if (!std::isfinite(log_psi_final[b]))
      final_all_finite = false;
  }

  const bool keep_prev = (steps_taken == 0) && (!resampled) && sampler_state.has_prev_log_psi;
  if (!keep_prev) {
    for (std::size_t b = 0; b < B; ++b) {
      sampler_state.log_psi_prev[b] = std::isfinite(log_psi_final[b]) ? log_psi_final[b] : 0.0;
    }
    sampler_state.has_prev_log_psi = final_all_finite;
  }

  constexpr double kEmaAlpha = 0.1;
  if (steps_taken > 0) {
    sampler_state.pmove_ema = (1.0 - kEmaAlpha) * sampler_state.pmove_ema + kEmaAlpha * pmove_report;
  }
  sampler_state.ess_ema = (1.0 - kEmaAlpha) * sampler_state.ess_ema + kEmaAlpha * ess_ratio;

  // 6. Optional importance weights for optimizer.
  if (cfg_.smc_pass_weights_to_optimizer && weights_out != nullptr) {
    if (resampled || steps_taken > 0) {
      std::fill(weights_out, weights_out + B, 1.0);
    } else {
      std::memcpy(weights_out, weights_mean1.data(), B * sizeof(double));
    }
  }

  // 7. Online diagnostics.
  SamplerDiagnostics diag{};
  diag.pmove = pmove_report;
  diag.width = sampler_state.width;
  diag.ess_ratio = ess_ratio;
  diag.smc_resampled = resampled ? 1.0 : 0.0;
  diag.steps_taken = static_cast<double>(steps_taken);

  if (cfg_.compute_diagnostics) {
    compute_msjd(pos_pre_mcmc.matrix_view(), walkers_b_x_d, sys, diag.msjd, diag.msjd_core, diag.msjd_valence);
    diag.lag1_autocorr = compute_lag1_autocorr(log_psi_curr.data(), log_psi_final.data(), B);
  }
  return diag;
}

}  // namespace ferminet::vmc
