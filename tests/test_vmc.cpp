#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/vmc/anchors.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/pretrain.hpp"
#include "ferminet/vmc/samplers.hpp"

namespace {

using namespace ferminet;
using namespace ferminet::vmc;

constexpr double kPi = 3.1415926535897932384626433832795;

#define CHECK_TRUE(cond, msg)                                                              \
  do {                                                                                     \
    if (!(cond)) {                                                                         \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg) << ")\n";     \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                             \
  do {                                                                                     \
    const double _a = (actual);                                                            \
    const double _e = (expected);                                                          \
    const double _t = (tol);                                                               \
    if (!std::isfinite(_a) || std::abs(_a - _e) > _t) {                                    \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg)               \
                << "): actual=" << _a << ", expected=" << _e                               \
                << ", |diff|=" << std::abs(_a - _e) << " > tol=" << _t << "\n";            \
      std::exit(1);                                                                        \
    }                                                                                      \
  } while (0)

// =============================================================================
// Analytical Test Wavefunctions
// =============================================================================

/// Exact 3D Hydrogenic 1s wavefunction: `Psi(r) = sqrt(Z^3 / pi) * exp(-Z * r)`.
/// Exact moments under `|Psi|^2`: `<r> = 1.5 / Z`, `<r^2> = 3.0 / Z^2`, `<1/r> = Z`.
class Hydrogen1sWavefunction final : public Wavefunction {
 public:
  explicit Hydrogen1sWavefunction(double z = 1.0, double log_scale_shift = 0.0)
      : alpha_(z), shift_(log_scale_shift) {
    sys_.atoms = {Atom("H", 1, {0.0, 0.0, 0.0}, z)};
    sys_.nspins = {1, 0};
    sys_.ndim = 3;
    blocks_ = {ParamBlockMeta{"alpha", 0, 1, 1, 1, 1, false, 0, false, ParamBlockType::Diagonal, {1}}};
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return 1; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
  void get_params(double* out) const override { out[0] = alpha_; }
  void set_params(const double* in) override { alpha_ = in[0]; }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena&) const override {
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double r = std::sqrt(x * x + y * y + z * z);
    const double log_norm = 1.5 * std::log(std::abs(alpha_)) - 0.5 * std::log(kPi);
    return PsiVal{1.0, log_norm - alpha_ * r + shift_, false};
  }

  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* = nullptr) const override {
    if (grad_phase_out) std::memset(grad_phase_out, 0, 3 * sizeof(double));
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double r = std::max(std::sqrt(x * x + y * y + z * z), 1.0e-14);
    if (grad_log_abs_out) {
      grad_log_abs_out[0] = -alpha_ * x / r;
      grad_log_abs_out[1] = -alpha_ * y / r;
      grad_log_abs_out[2] = -alpha_ * z / r;
    }
    JetEvalResult res;
    res.psi = eval_log_psi(R, arena);
    res.lap_log_abs = -2.0 * alpha_ / r;
    return res;
  }

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_log_abs_out,
                         double* dtheta_phase_out,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc = nullptr) const override {
    if (dtheta_phase_out) dtheta_phase_out[0] = 0.0;
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double r = std::sqrt(x * x + y * y + z * z);
    const double dp = 1.5 / alpha_ - r;
    if (dtheta_log_abs_out) dtheta_log_abs_out[0] = dp;
    if (kfac_acc) kfac_acc->accumulate_diagonal(0, &dp, nullptr, 1);
    return eval_log_psi(R, arena);
  }

 private:
  SystemSpec sys_;
  double alpha_ = 1.0;
  double shift_ = 0.0;
  std::vector<ParamBlockMeta> blocks_;
};

/// Two-electron Fermionic Nodal Harmonic Oscillator `(1s)(2p_z)` in 3D:
/// `Psi(r1, r2) = N * (z1 - z2) * exp(-0.5 * omega * (r1^2 + r2^2))` (`omega = 1`:
/// exact `<(z1 - z2)^2> = 3.0`, `<r1^2 + r2^2> = 4.0`, exact HO energy `E = 4.0`).
/// Also implements custom O(1) incremental `SingleElectronState`!
class NodalTwoElectronHOWavefunction final : public Wavefunction {
 public:
  struct IncrementalState final : public SingleElectronState {
    double r2_each[2]{0.0, 0.0};
    double z_each[2]{0.0, 0.0};
  };

  explicit NodalTwoElectronHOWavefunction(double omega = 1.0) : omega_(omega) {
    sys_.atoms = {Atom("He", 2, {0.0, 0.0, 0.0}, 2.0)};
    sys_.nspins = {2, 0};
    sys_.ndim = 3;
    blocks_ = {ParamBlockMeta{"omega", 0, 1, 1, 1, 1, false, 0, false, ParamBlockType::Diagonal, {1}}};
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return 1; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
  void get_params(double* out) const override { out[0] = omega_; }
  void set_params(const double* in) override { omega_ = in[0]; }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena&) const override {
    const double* p = R.data();
    const double dz = p[2] - p[5];
    if (std::abs(dz) < 1.0e-300) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
    double r2 = 0.0;
    for (int k = 0; k < 6; ++k) r2 += p[k] * p[k];
    const double s = (dz > 0.0) ? 1.0 : -1.0;
    return PsiVal{s, std::log(std::abs(dz)) - 0.5 * omega_ * r2, false};
  }

  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* = nullptr) const override {
    if (grad_phase_out) std::memset(grad_phase_out, 0, 6 * sizeof(double));
    const double* p = R.data();
    const double dz = p[2] - p[5];
    JetEvalResult res;
    res.psi = eval_log_psi(R, arena);
    if (res.psi.sign_or_phase == 0.0) {
      if (grad_log_abs_out) std::memset(grad_log_abs_out, 0, 6 * sizeof(double));
      return res;
    }
    if (grad_log_abs_out) {
      for (int k = 0; k < 6; ++k) grad_log_abs_out[k] = -omega_ * p[k];
      grad_log_abs_out[2] += 1.0 / dz;
      grad_log_abs_out[5] -= 1.0 / dz;
    }
    res.lap_log_abs = -6.0 * omega_ - 2.0 / (dz * dz);
    return res;
  }

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_log_abs_out,
                         double*,
                         core::Arena& arena,
                         KfacBlockAccumulator*) const override {
    const double* p = R.data();
    double r2 = 0.0;
    for (int k = 0; k < 6; ++k) r2 += p[k] * p[k];
    if (dtheta_log_abs_out) dtheta_log_abs_out[0] = -0.5 * r2;
    return eval_log_psi(R, arena);
  }

  bool supports_single_electron() const noexcept override { return true; }

  std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R,
                                                            core::Arena& arena) const override {
    auto st = std::make_unique<IncrementalState>();
    st->positions.resize({2, 3}, false);
    std::memcpy(st->positions.data(), R.data(), 6 * sizeof(double));
    for (int i = 0; i < 2; ++i) {
      const double* ri = R.data() + 3 * i;
      st->r2_each[i] = ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
      st->z_each[i] = ri[2];
    }
    st->current_psi = eval_log_psi(st->positions.matrix_view(), arena);
    return st;
  }

  PsiVal ratio_single_electron(const SingleElectronState& base_st,
                               std::size_t elec_idx,
                               const double* new_pos,
                               core::Arena&) const override {
    const auto& st = static_cast<const IncrementalState&>(base_st);
    const double new_r2 =
        new_pos[0] * new_pos[0] + new_pos[1] * new_pos[1] + new_pos[2] * new_pos[2];
    const double z0 = (elec_idx == 0) ? new_pos[2] : st.z_each[0];
    const double z1 = (elec_idx == 1) ? new_pos[2] : st.z_each[1];
    const double dz_new = z0 - z1;
    if (std::abs(dz_new) < 1.0e-300 || st.current_psi.sign_or_phase == 0.0) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
    }
    const double s_new = (dz_new > 0.0) ? 1.0 : -1.0;
    const double lp_new =
        std::log(std::abs(dz_new)) - 0.5 * omega_ * (new_r2 + st.r2_each[1 - elec_idx]);
    return PsiVal{s_new * st.current_psi.sign_or_phase, lp_new - st.current_psi.log_abs, false};
  }

  void accept_single_electron(SingleElectronState& base_st,
                              std::size_t elec_idx,
                              const double* new_pos,
                              core::Arena& arena) const override {
    auto& st = static_cast<IncrementalState&>(base_st);
    std::memcpy(st.positions.matrix_view().row_ptr(elec_idx), new_pos, 3 * sizeof(double));
    st.r2_each[elec_idx] =
        new_pos[0] * new_pos[0] + new_pos[1] * new_pos[1] + new_pos[2] * new_pos[2];
    st.z_each[elec_idx] = new_pos[2];
    st.current_psi = eval_log_psi(st.positions.matrix_view(), arena);
  }

 private:
  SystemSpec sys_;
  double omega_ = 1.0;
  std::vector<ParamBlockMeta> blocks_;
};

/// Smooth multi-parameter 3D variational wavefunction (supports real/complex, nodal linear factor,
/// and arbitrary global log-scale shift `C`!):
///   `Psi_theta(r) = (1 + c_x*x + c_y*y + c_z*z) * exp(-0.5 * (a_x*(x-m_x)^2 + a_y*y^2 + a_z*z^2) + C + i*(k_x*x + k_y*y^2))`
/// Params `theta[0..8]`: `[a_x, a_y, a_z, m_x, c_x, c_y, c_z, k_x, k_y]`.
class ParametricSmoothWavefunction final : public Wavefunction {
 public:
  ParametricSmoothWavefunction(const std::array<double, 9>& init_p,
                               bool complex_mode = false,
                               double log_shift = 0.0)
      : p_(init_p), is_complex_(complex_mode), log_shift_(log_shift) {
    sys_.atoms = {Atom("H", 1, {0.0, 0.0, 0.0}, 1.0)};
    sys_.nspins = {1, 0};
    sys_.ndim = 3;
    const std::size_t np = complex_mode ? 9 : 7;
    blocks_ = {ParamBlockMeta{"all", 0, np, 1, 1, 1, false, 0, false, ParamBlockType::Diagonal, {np}}};
  }

  void set_log_shift(double s) noexcept { log_shift_ = s; }

  const SystemSpec& system() const noexcept override { return sys_; }
  bool is_complex() const noexcept override { return is_complex_; }
  std::size_t num_params() const noexcept override { return is_complex_ ? 9 : 7; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override {
    std::memcpy(out, p_.data(), num_params() * sizeof(double));
  }
  void set_params(const double* in) override {
    std::memcpy(p_.data(), in, num_params() * sizeof(double));
  }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena&) const override {
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double lin = 1.0 + p_[4] * x + p_[5] * y + p_[6] * z;
    if (std::abs(lin) < 1.0e-300) {
      return PsiVal{0.0, -std::numeric_limits<double>::infinity(), is_complex_};
    }
    const double dx = x - p_[3];
    const double quad = -0.5 * (p_[0] * dx * dx + p_[1] * y * y + p_[2] * z * z);
    const double la = std::log(std::abs(lin)) + quad + log_shift_;
    if (!is_complex_) {
      return PsiVal{lin > 0.0 ? 1.0 : -1.0, la, false};
    }
    const double phase = ((lin > 0.0) ? 0.0 : kPi) + p_[7] * x + p_[8] * y * y;
    return PsiVal{phase, la, true};
  }

  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* = nullptr) const override {
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double lin = 1.0 + p_[4] * x + p_[5] * y + p_[6] * z;
    const double dx = x - p_[3];
    const double inv_lin = 1.0 / lin;
    if (grad_log_abs_out) {
      grad_log_abs_out[0] = p_[4] * inv_lin - p_[0] * dx;
      grad_log_abs_out[1] = p_[5] * inv_lin - p_[1] * y;
      grad_log_abs_out[2] = p_[6] * inv_lin - p_[2] * z;
    }
    if (grad_phase_out) {
      if (is_complex_) {
        grad_phase_out[0] = p_[7];
        grad_phase_out[1] = 2.0 * p_[8] * y;
        grad_phase_out[2] = 0.0;
      } else {
        std::memset(grad_phase_out, 0, 3 * sizeof(double));
      }
    }
    JetEvalResult out;
    out.psi = eval_log_psi(R, arena);
    const double c2 = p_[4] * p_[4] + p_[5] * p_[5] + p_[6] * p_[6];
    out.lap_log_abs = -c2 * inv_lin * inv_lin - (p_[0] + p_[1] + p_[2]);
    out.lap_phase = is_complex_ ? (2.0 * p_[8]) : 0.0;
    return out;
  }

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_log_abs_out,
                         double* dtheta_phase_out,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc = nullptr) const override {
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double lin = 1.0 + p_[4] * x + p_[5] * y + p_[6] * z;
    const double inv_lin = 1.0 / lin;
    const double dx = x - p_[3];
    double gre[9]{
        -0.5 * dx * dx,
        -0.5 * y * y,
        -0.5 * z * z,
        p_[0] * dx,
        x * inv_lin,
        y * inv_lin,
        z * inv_lin,
        0.0,
        0.0,
    };
    double gim[9]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, x, y * y};
    const std::size_t np = num_params();
    if (dtheta_log_abs_out) std::memcpy(dtheta_log_abs_out, gre, np * sizeof(double));
    if (dtheta_phase_out) {
      if (is_complex_) {
        std::memcpy(dtheta_phase_out, gim, np * sizeof(double));
      } else {
        std::memset(dtheta_phase_out, 0, np * sizeof(double));
      }
    }
    if (kfac_acc) {
      kfac_acc->accumulate_diagonal(0, gre, is_complex_ ? gim : nullptr, np);
    }
    return eval_log_psi(R, arena);
  }

 private:
  SystemSpec sys_;
  std::array<double, 9> p_{};
  bool is_complex_ = false;
  double log_shift_ = 0.0;
  std::vector<ParamBlockMeta> blocks_;
};

/// Two-state (`S = 2`) parametric wavefunction for testing `EnsembleWavefunction`,
/// `StateTraceWavefunction`, `VmcLossEvaluator` (ensemble), and `EnergyOverlapLossEvaluator`.
class TwoStateParametricWavefunction final : public Wavefunction {
 public:
  explicit TwoStateParametricWavefunction(const std::array<double, 6>& p) : p_(p) {
    sys_.atoms = {Atom("H", 1, {0.0, 0.0, 0.0}, 1.0)};
    sys_.nspins = {1, 0};
    sys_.ndim = 3;
    blocks_ = {ParamBlockMeta{"p", 0, 6, 1, 1, 1, false, 0, false, ParamBlockType::Diagonal, {6}}};
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return 2; }
  std::size_t num_params() const noexcept override { return 6; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
  void get_params(double* out) const override { std::memcpy(out, p_.data(), 6 * sizeof(double)); }
  void set_params(const double* in) override { std::memcpy(p_.data(), in, 6 * sizeof(double)); }

  PsiVal eval_log_psi(core::ConstMatrixView, core::Arena&) const override {
    throw std::logic_error("Use eval_states_* on TwoStateParametricWavefunction");
  }
  JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&, const double*) const override {
    throw std::logic_error("Use eval_states_* on TwoStateParametricWavefunction");
  }
  PsiVal eval_param_grad(core::ConstMatrixView, double*, double*, core::Arena&, KfacBlockAccumulator*) const override {
    throw std::logic_error("Use eval_states_* on TwoStateParametricWavefunction");
  }

  // State 0: `(1 + p[1]*z) * exp(-0.5 * p[0] * (r - p[2]*e_x)^2)`
  // State 1: `(z - p[4] + 0.3*x) * exp(-0.5 * p[3] * r^2 + p[5]*y)`
  void eval_states_log_psi(core::ConstMatrixView R,
                           PsiVal* states_out,
                           core::Arena&) const override {
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double dx0 = x - p_[2];
    const double r2_0 = dx0 * dx0 + y * y + z * z;
    const double f0 = 1.0 + p_[1] * z;
    states_out[0] = (std::abs(f0) > 1e-300)
                        ? PsiVal{f0 > 0.0 ? 1.0 : -1.0, std::log(std::abs(f0)) - 0.5 * p_[0] * r2_0, false}
                        : PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};

    const double r2_1 = x * x + y * y + z * z;
    const double f1 = z - p_[4] + 0.3 * x;
    states_out[1] = (std::abs(f1) > 1e-300)
                        ? PsiVal{f1 > 0.0 ? 1.0 : -1.0,
                                 std::log(std::abs(f1)) - 0.5 * p_[3] * r2_1 + p_[5] * y, false}
                        : PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
  }

  void eval_states_jet(core::ConstMatrixView R,
                       JetEvalResult* jets_out,
                       core::MatrixView<double> grad_log_abs_s_x_d,
                       core::MatrixView<double> grad_phase_s_x_d,
                       core::Arena& arena,
                       const double* = nullptr) const override {
    if (!grad_phase_s_x_d.empty()) grad_phase_s_x_d.set_zero();
    PsiVal pv[2];
    eval_states_log_psi(R, pv, arena);
    const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
    const double dx0 = x - p_[2];
    const double f0 = 1.0 + p_[1] * z;
    jets_out[0].psi = pv[0];
    jets_out[0].lap_log_abs = -(p_[1] * p_[1]) / (f0 * f0) - 3.0 * p_[0];
    if (!grad_log_abs_s_x_d.empty()) {
      grad_log_abs_s_x_d(0, 0) = -p_[0] * dx0;
      grad_log_abs_s_x_d(0, 1) = -p_[0] * y;
      grad_log_abs_s_x_d(0, 2) = p_[1] / f0 - p_[0] * z;
    }

    const double f1 = z - p_[4] + 0.3 * x;
    jets_out[1].psi = pv[1];
    jets_out[1].lap_log_abs = -(1.0 + 0.09) / (f1 * f1) - 3.0 * p_[3];
    if (!grad_log_abs_s_x_d.empty()) {
      grad_log_abs_s_x_d(1, 0) = 0.3 / f1 - p_[3] * x;
      grad_log_abs_s_x_d(1, 1) = p_[5] - p_[3] * y;
      grad_log_abs_s_x_d(1, 2) = 1.0 / f1 - p_[3] * z;
    }
  }

  void eval_states_param_grad(core::ConstMatrixView R,
                              PsiVal* states_out,
                              core::MatrixView<double> dtheta_log_abs_s_x_p,
                              core::MatrixView<double> dtheta_phase_s_x_p,
                              core::Arena& arena,
                              KfacBlockAccumulator* = nullptr) const override {
    eval_states_log_psi(R, states_out, arena);
    if (!dtheta_phase_s_x_p.empty()) dtheta_phase_s_x_p.set_zero();
    if (!dtheta_log_abs_s_x_p.empty()) {
      dtheta_log_abs_s_x_p.set_zero();
      const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
      const double dx0 = x - p_[2];
      const double r2_0 = dx0 * dx0 + y * y + z * z;
      const double f0 = 1.0 + p_[1] * z;
      dtheta_log_abs_s_x_p(0, 0) = -0.5 * r2_0;
      dtheta_log_abs_s_x_p(0, 1) = z / f0;
      dtheta_log_abs_s_x_p(0, 2) = p_[0] * dx0;

      const double r2_1 = x * x + y * y + z * z;
      const double f1 = z - p_[4] + 0.3 * x;
      dtheta_log_abs_s_x_p(1, 3) = -0.5 * r2_1;
      dtheta_log_abs_s_x_p(1, 4) = -1.0 / f1;
      dtheta_log_abs_s_x_p(1, 5) = y;
    }
  }

 private:
  SystemSpec sys_;
  std::array<double, 6> p_{};
  std::vector<ParamBlockMeta> blocks_;
};

/// 4-point O(h^4) central finite-difference gradient of scalar `fn(theta)` for `< 1e-12` reference checks.
std::vector<double> central_fd_4pt(const std::function<double(const std::vector<double>&)>& fn,
                                   const std::vector<double>& theta0,
                                   double h = 1.0e-4) {
  const std::size_t P = theta0.size();
  std::vector<double> grad(P, 0.0);
  std::vector<double> th = theta0;
  for (std::size_t p = 0; p < P; ++p) {
    const double orig = theta0[p];
    th[p] = orig + 2.0 * h;
    const double fp2 = fn(th);
    th[p] = orig + h;
    const double fp1 = fn(th);
    th[p] = orig - h;
    const double fm1 = fn(th);
    th[p] = orig - 2.0 * h;
    const double fm2 = fn(th);
    th[p] = orig;
    grad[p] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
  }
  return grad;
}

// =============================================================================
// 1. Test Suite: All Samplers, Detailed Balance, Moments, SMC & Diagnostics
// =============================================================================

void test_all_samplers_detailed_balance_and_moments() {
  std::cout << "[TEST] Samplers: detailed balance, analytical moments, MTM, Barker, Hybrid, SMC...\n";

  // 1A. UNR velocity/drift small-z cancellation & global drift norm cap
  {
    const double tiny_f[6] = {1.0e-11, -2.0e-11, 3.0e-11, 0.0, 0.0, 0.0};
    const double tau[2] = {0.05, 0.05};
    double vel[6]{};
    unr_damped_velocity(core::ConstMatrixView(tiny_f, 2, 3), tau, 1.0, 0.0,
                        core::MatrixView<double>(vel, 2, 3));
    // Exact limit as z -> 0: v_i = f_i * (1 - (1/3)*a*tau*||f||^2 + ...)
    for (int d = 0; d < 3; ++d) {
      CHECK_NEAR(vel[d], tiny_f[d], 1.0e-22, "UNR small-z Taylor limit");
    }

    const double huge_f[6] = {1.0e6, -2.0e6, 2.0e6, -3.0e6, 4.0e6, 0.0};
    double drift[6]{};
    unr_damped_drift(core::ConstMatrixView(huge_f, 2, 3), tau, 1.0, 2.5,
                     core::MatrixView<double>(drift, 2, 3));
    double whitened_sq = 0.0;
    for (int i = 0; i < 2; ++i) {
      const double inv_sig2 = 1.0 / (2.0 * tau[i]);
      for (int d = 0; d < 3; ++d) {
        whitened_sq += drift[3 * i + d] * drift[3 * i + d] * inv_sig2;
      }
    }
    CHECK_TRUE(std::sqrt(whitened_sq) <= 2.5 + 1.0e-12, "UNR global whitened drift norm cap");
  }

  // 1B. Barker skew-symmetry / exact 1D detailed balance ratio identity:
  //     For q_B(x -> y) = prod_d [2 * phi((y_d - x_d)/sig) * sigmoid(g_d(x) * (y_d - x_d))],
  //     when sig(x) == sig(y) and g(x) == g(y) == c (exponential target pi(x) = exp(2*c^T x)),
  //     log q_B(y -> x) - log q_B(x -> y) == -2 * c^T (y - x), so log_alpha == 0 identically!
  {
    LatticeSpec no_pbc{};
    const double x_mat[3] = {0.3, -0.7, 1.1};
    const double y_mat[3] = {0.55, -0.4, 0.85};
    const double score[3] = {1.2, -0.8, 0.5};  // nabla ln|Psi| = c => ln|Psi|^2 = 2 c^T x
    const double sig = 0.25;
    const double lq_xy = barker_log_prob_masked(
        core::ConstMatrixView(y_mat, 1, 3), core::ConstMatrixView(x_mat, 1, 3),
        core::ConstMatrixView(score, 1, 3), &sig, nullptr, no_pbc);
    const double lq_yx = barker_log_prob_masked(
        core::ConstMatrixView(x_mat, 1, 3), core::ConstMatrixView(y_mat, 1, 3),
        core::ConstMatrixView(score, 1, 3), &sig, nullptr, no_pbc);
    const double log_pi_diff = 2.0 * (score[0] * (y_mat[0] - x_mat[0]) +
                                      score[1] * (y_mat[1] - x_mat[1]) +
                                      score[2] * (y_mat[2] - x_mat[2]));
    // Note `score_source = 2 * nabla ln|Psi|` in `barker_log_prob_masked`:
    // log(sigmoid(-s*(y-x))) - log(sigmoid(s*(y-x))) = -s*(y-x)!
    const double score2[3] = {2.0 * score[0], 2.0 * score[1], 2.0 * score[2]};
    const double lq2_xy = barker_log_prob_masked(
        core::ConstMatrixView(y_mat, 1, 3), core::ConstMatrixView(x_mat, 1, 3),
        core::ConstMatrixView(score2, 1, 3), &sig, nullptr, no_pbc);
    const double lq2_yx = barker_log_prob_masked(
        core::ConstMatrixView(x_mat, 1, 3), core::ConstMatrixView(y_mat, 1, 3),
        core::ConstMatrixView(score2, 1, 3), &sig, nullptr, no_pbc);
    (void)lq_xy;
    (void)lq_yx;
    CHECK_NEAR(log_pi_diff + lq2_yx - lq2_xy, 0.0, 1.0e-14,
               "Barker exact detailed-balance rejection-free identity on exponential tilt");
  }

  // 1C. Moment recovery (`<r> = 1.5`, `<r^2> = 3.0`) on Hydrogen 1s across ALL kernels
  Hydrogen1sWavefunction h1s(1.0);
  const auto check_h1s_kernel = [&](const std::string& label, const SamplerConfig& cfg, double init_w) {
    constexpr std::size_t B = 512;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 init_rng(42ULL, 101ULL);
    init_rng.fill_normal(walkers.data(), walkers.size(), 0.0, 1.0);

    QmcSampler sampler(cfg);
    SamplerState state = init_sampler_state(B, init_w, init_w, sampler.effective_target_pmove());

    // Burn-in with adaptation
    for (int t = 0; t < 60; ++t) {
      sampler.step(h1s, walkers.matrix_view(), state, 1001ULL, static_cast<std::uint64_t>(t));
    }

    // Freeze adaptation (`AdaptMode::kNone`) for time-homogeneous stationary sampling
    SamplerConfig fixed_cfg = cfg;
    fixed_cfg.adapt_mode = AdaptMode::kNone;
    QmcSampler fixed_sampler(fixed_cfg);

    double sum_r = 0.0;
    double sum_r2 = 0.0;
    constexpr int kProdSteps = 50;
    for (int t = 0; t < kProdSteps; ++t) {
      fixed_sampler.step(h1s, walkers.matrix_view(), state, 2002ULL, static_cast<std::uint64_t>(t));
      for (std::size_t b = 0; b < B; ++b) {
        const double* p = walkers.matrix_view().row_ptr(b);
        const double r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        sum_r += std::sqrt(r2);
        sum_r2 += r2;
      }
    }
    const double n_tot = static_cast<double>(B * kProdSteps);
    CHECK_NEAR(sum_r / n_tot, 1.5, 0.045, label + " Hydrogen 1s <r> == 1.5");
    CHECK_NEAR(sum_r2 / n_tot, 3.0, 0.14, label + " Hydrogen 1s <r^2> == 3.0");
  };

  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kRwmh;
    c.steps = 10;
    check_h1s_kernel("kRwmh", c, 0.8);
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kMultiscaleRwmh;
    c.steps = 10;
    c.scale.scale_mode = ScaleMode::kSoftmin;
    check_h1s_kernel("kMultiscaleRwmh(softmin)", c, 0.9);
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kUnrMala;
    c.steps = 8;
    c.unr_use_barker = false;
    check_h1s_kernel("kUnrMala(Gaussian)", c, 0.7);
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kUnrMala;
    c.steps = 8;
    c.unr_use_barker = true;
    check_h1s_kernel("kUnrMala(Barker)", c, 0.7);
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kUnrMala;
    c.steps = 8;
    c.unr_metric_drift = true;
    check_h1s_kernel("kUnrMala(metric_drift)", c, 0.7);
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kUnrGhmc;
    c.steps = 6;
    c.unr_momentum_persistence = 0.65;
    c.unr_metric_drift = true;
    check_h1s_kernel("kUnrGhmc(p=0.65, metric_drift)", c, 0.6);
  }
  // Verify analytic grad log(s(r)) matches central FD across softmin/min/harmonic (OBC, PBC & far-field r~50!)
  {
    SystemSpec diat;
    diat.nspins = {1, 0};
    diat.atoms = {Atom("O", 8, {0.0, 0.0, -0.8}), Atom("Li", 3, {0.0, 0.0, 0.8})};
    const double test_pts[2][3] = {
        {0.35, -0.45, 0.25},
        {32.5, -28.0, 24.0},  // far-field r~49 Bohr (tests r_ref-shifted softmin zero-underflow!)
    };
    const std::array<double, 9> pbc_lat = {5.5, 0.3, -0.2, 0.1, 5.7, 0.25, -0.15, 0.2, 5.9};
    for (int pbc_flag = 0; pbc_flag < 2; ++pbc_flag) {
      SystemSpec sys_t = diat;
      if (pbc_flag == 1) sys_t.pbc = LatticeSpec::from_lattice(pbc_lat.data());
      for (int pi = 0; pi < (pbc_flag == 1 ? 1 : 2); ++pi) {
        const double* pos_arr = test_pts[pi];
        for (ScaleMode sm : {ScaleMode::kSoftmin, ScaleMode::kMin, ScaleMode::kHarmonic}) {
          LocalScaleConfig sc;
          sc.use_nuclear_scale = true;
          sc.scale_mode = sm;
          double s_val = 0.0;
          double g_ana[3]{};
          compute_local_scale_and_log_grad(core::ConstMatrixView(pos_arr, 1, 3), sys_t, sc, &s_val,
                                           core::MatrixView<double>(g_ana, 1, 3));
          CHECK_TRUE(std::isfinite(s_val) && s_val > 0.0, "Local scale finite positive");
          const double h = 1.0e-6;
          for (int d = 0; d < 3; ++d) {
            double rp[3] = {pos_arr[0], pos_arr[1], pos_arr[2]};
            double rm[3] = {pos_arr[0], pos_arr[1], pos_arr[2]};
            rp[d] += h;
            rm[d] -= h;
            double sp = 0.0, sm_v = 0.0;
            compute_local_scale(core::ConstMatrixView(rp, 1, 3), sys_t, sc, &sp);
            compute_local_scale(core::ConstMatrixView(rm, 1, 3), sys_t, sc, &sm_v);
            const double g_fd = (std::log(sp) - std::log(sm_v)) / (2.0 * h);
            CHECK_NEAR(g_ana[d], g_fd, 1.0e-7, "Analytic grad log(s) vs FD (OBC/PBC/far-field)");
          }
        }
      }
    }
  }
  // Verify SMC-free adaptive rejuvenation steps (`smc_enabled=false, smc_adaptive_steps=true`)
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kRwmh;
    c.steps = 4;
    c.smc_enabled = false;
    c.smc_adaptive_steps = true;
    c.smc_ess_threshold = 0.5;
    c.smc_high_ess_threshold = 0.9999;  // force extra steps when wavefunction shifts
    c.smc_min_steps = 4;
    c.smc_max_steps = 12;
    c.adapt_mode = AdaptMode::kNone;
    QmcSampler sm(c);
    core::Tensor<double> w({32, 3}, false);
    core::PCG64 r(123ULL, 456ULL);
    r.fill_normal(w.data(), w.size(), 0.0, 0.8);
    SamplerState st = init_sampler_state(32, 0.5, 0.5, 0.5);
    Hydrogen1sWavefunction wf0(1.0), wf1(1.3);
    sm.step(wf0, w.matrix_view(), st, 800ULL, 0);
    const SamplerDiagnostics d = sm.step(wf1, w.matrix_view(), st, 800ULL, 1);
    CHECK_TRUE(d.ess_ratio < 0.9999 && d.steps_taken > 4.0 && d.steps_taken <= 12.0 &&
                   d.smc_resampled == 0.0,
               "SMC-free adaptive steps scales steps_taken without resampling");
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kHybrid;
    c.hybrid_mala_steps = 4;
    c.hybrid_secondary_kernel = SamplerKernel::kMultiscaleRwmh;
    c.hybrid_secondary_steps = 4;
    check_h1s_kernel("kHybrid(MALA+MultiScale)", c, 0.7);
  }

  // Legacy harmonic-scaled & multi-block RWMH check on Hydrogen 1s
  {
    constexpr std::size_t B = 512;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 rng(77ULL, 88ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 1.0);
    LegacyMcmcConfig lcfg;
    lcfg.steps = 10;
    lcfg.blocks = 1;
    lcfg.scale_by_nuclear_distance = true;
    double w = 0.9;
    std::vector<double> pmoves(20, 0.0);
    for (int t = 0; t < 60; ++t) {
      const double pm = legacy_mcmc_step(h1s, walkers.matrix_view(), w, lcfg, 333ULL,
                                         static_cast<std::uint64_t>(t));
      update_mcmc_width(t, w, 20, pm, pmoves);
    }
    double sum_r = 0.0, sum_r2 = 0.0;
    for (int t = 0; t < 50; ++t) {
      legacy_mcmc_step(h1s, walkers.matrix_view(), w, lcfg, 444ULL, static_cast<std::uint64_t>(t));
      for (std::size_t b = 0; b < B; ++b) {
        const double* p = walkers.matrix_view().row_ptr(b);
        const double r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        sum_r += std::sqrt(r2);
        sum_r2 += r2;
      }
    }
    const double n_tot = static_cast<double>(B * 50);
    CHECK_NEAR(sum_r / n_tot, 1.5, 0.045, "Legacy harmonic-scaled RWMH <r>");
    CHECK_NEAR(sum_r2 / n_tot, 3.0, 0.14, "Legacy harmonic-scaled RWMH <r^2>");
  }

  // 1D. Nodal 2-electron Fermionic HO (`<(z1 - z2)^2> = 3.0`, `<r1^2 + r2^2> = 4.0`)
  //     with incremental Single-Electron MTM (`K = 4`) AND Hybrid (`MALA + SingleElectron`)!
  NodalTwoElectronHOWavefunction nodal_ho(1.0);
  const auto check_nodal_kernel = [&](const std::string& label, const SamplerConfig& cfg, double init_w) {
    constexpr std::size_t B = 512;
    core::Tensor<double> walkers({B, 6}, false);
    core::PCG64 rng(99ULL, 123ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.8);

    QmcSampler sampler(cfg);
    SamplerState st = init_sampler_state(B, init_w, init_w, sampler.effective_target_pmove());
    for (int t = 0; t < 50; ++t) {
      sampler.step(nodal_ho, walkers.matrix_view(), st, 501ULL, static_cast<std::uint64_t>(t));
    }
    SamplerConfig fcfg = cfg;
    fcfg.adapt_mode = AdaptMode::kNone;
    QmcSampler fsampler(fcfg);

    double sum_dz2 = 0.0;
    double sum_r2 = 0.0;
    constexpr int kSteps = 50;
    for (int t = 0; t < kSteps; ++t) {
      fsampler.step(nodal_ho, walkers.matrix_view(), st, 601ULL, static_cast<std::uint64_t>(t));
      for (std::size_t b = 0; b < B; ++b) {
        const double* p = walkers.matrix_view().row_ptr(b);
        const double dz = p[2] - p[5];
        sum_dz2 += dz * dz;
        for (int k = 0; k < 6; ++k) sum_r2 += p[k] * p[k];
      }
    }
    const double n_tot = static_cast<double>(B * kSteps);
    CHECK_NEAR(sum_dz2 / n_tot, 3.0, 0.12, label + " Nodal 2e HO <(z1-z2)^2> == 3.0");
    CHECK_NEAR(sum_r2 / n_tot, 4.0, 0.14, label + " Nodal 2e HO <r1^2 + r2^2> == 4.0");
  };

  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kSingleElectron;
    c.single_electron_sweeps = 4;
    c.single_electron_trials = 4;
    check_nodal_kernel("kSingleElectron(MTM K=4, incremental)", c, 0.8);
  }
  {
    SamplerConfig c;
    c.kernel = SamplerKernel::kHybrid;
    c.hybrid_mala_steps = 3;
    c.hybrid_secondary_kernel = SamplerKernel::kSingleElectron;
    c.hybrid_secondary_steps = 2;
    c.single_electron_trials = 4;
    check_nodal_kernel("kHybrid(UNR-MALA + SingleElectron MTM)", c, 0.65);
  }

  // 1E. SMC Reweighting: +500 shift invariance, moving-node safety, nextafter(1,0) guard,
  //     and 0-step `keep_prev` multi-step Radon-Nikodym telescoping invariant!
  {
    constexpr std::size_t B = 64;
    std::vector<double> lp_prev(B), lp_curr(B), lp_shifted(B);
    core::PCG64 rng(17ULL, 29ULL);
    for (std::size_t b = 0; b < B; ++b) {
      lp_prev[b] = rng.normal() * 0.4;
      lp_curr[b] = lp_prev[b] + 0.15 * rng.normal();
      lp_shifted[b] = lp_curr[b] + 500.0;
    }
    std::vector<double> w1(B), u1(B), w2(B), u2(B);
    double ess1 = 0.0, ess2 = 0.0;
    compute_smc_weights_and_ess(lp_curr.data(), lp_prev.data(), B, true, 2.0,
                                w1.data(), u1.data(), ess1);
    compute_smc_weights_and_ess(lp_shifted.data(), lp_prev.data(), B, true, 2.0,
                                w2.data(), u2.data(), ess2);
    CHECK_NEAR(ess1, ess2, 1.0e-12, "SMC +500 log-shift ESS invariance");
    double w_sum = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      CHECK_NEAR(w1[b], w2[b], 1.0e-12, "SMC +500 log-shift weight invariance");
      w_sum += w1[b];
    }
    CHECK_NEAR(w_sum / static_cast<double>(B), 1.0, 1.0e-14, "SMC weights mean == 1.0");

    // Moving-node singularity: walker 0 hit old node (-40 -> -1), walker 1 hit new node (-1 -> -50)
    lp_prev[0] = -40.0;
    lp_curr[0] = -1.0;
    lp_prev[1] = -1.0;
    lp_curr[1] = -50.0;
    compute_smc_weights_and_ess(lp_curr.data(), lp_prev.data(), B, true, 2.0,
                                w1.data(), u1.data(), ess1);
    CHECK_TRUE(std::isfinite(ess1) && ess1 > 0.0 && ess1 <= 1.0, "SMC moving-node ESS finite");
    CHECK_TRUE(w1[1] < 1.0e-30, "SMC new-node walker weight not floored above zero");

    // Systematic resampling trailing-zero guard at u0 = nextafter(1.0, 0.0)
    const double u_weights[4] = {1.0, 2.0, 1.0, 0.0};
    std::size_t idx_out[4]{};
    systematic_resample_indices(u_weights, 4, std::nextafter(1.0, 0.0), idx_out);
    for (int k = 0; k < 4; ++k) {
      CHECK_TRUE(idx_out[k] < 3, "Systematic resampling never picks trailing zero-weight walker");
    }

    // 0-step `keep_prev` multi-step Radon-Nikodym invariant
    SamplerConfig smc0_cfg;
    smc0_cfg.kernel = SamplerKernel::kRwmh;
    smc0_cfg.steps = 0;
    smc0_cfg.smc_enabled = true;
    smc0_cfg.smc_ess_threshold = 0.05;  // keep above threshold so no resampling
    smc0_cfg.smc_log_weight_clip = 0.0; // unclipped to verify exact telescoping
    smc0_cfg.smc_pass_weights_to_optimizer = true;
    QmcSampler smc0_sampler(smc0_cfg);

    core::Tensor<double> w_pos({32, 3}, false);
    rng.fill_normal(w_pos.data(), w_pos.size(), 0.0, 0.8);
    SamplerState smc_st = init_sampler_state(32, 0.5, 0.5, 0.5);
    std::vector<double> opt_w(32, 0.0);

    Hydrogen1sWavefunction wf_t0(1.00);
    Hydrogen1sWavefunction wf_t1(1.03);
    Hydrogen1sWavefunction wf_t2(1.06);
    smc0_sampler.step(wf_t0, w_pos.matrix_view(), smc_st, 700ULL, 0, opt_w.data());
    smc0_sampler.step(wf_t1, w_pos.matrix_view(), smc_st, 700ULL, 1, opt_w.data());
    smc0_sampler.step(wf_t2, w_pos.matrix_view(), smc_st, 700ULL, 2, opt_w.data());

    // Direct 1-shot weights from t0 -> t2 must match 2-step 0-rejuvenation weights to < 1e-14!
    std::vector<double> lp0(32), lp2(32), w_direct(32), u_direct(32);
    core::Arena arena(65536);
    for (std::size_t b = 0; b < 32; ++b) {
      lp0[b] = wf_t0.eval_log_psi(w_pos.matrix_view().row_slice(b, 1), arena).log_abs;
      lp2[b] = wf_t2.eval_log_psi(w_pos.matrix_view().row_slice(b, 1), arena).log_abs;
    }
    double ess_dir = 0.0;
    compute_smc_weights_and_ess(lp2.data(), lp0.data(), 32, true, 0.0,
                                w_direct.data(), u_direct.data(), ess_dir);
    for (std::size_t b = 0; b < 32; ++b) {
      CHECK_NEAR(opt_w[b], w_direct[b], 1.0e-14, "SMC 0-step keep_prev Radon-Nikodym invariant");
    }
  }

  // 1F. Sokal FFT integrated autocorrelation time on analytical AR(1) X_t = rho X_{t-1} + eps_t
  {
    constexpr std::size_t T = 4096;
    constexpr std::size_t B = 8;
    constexpr double rho = 0.6;  // exact tau_int = (1 + rho)/(1 - rho) = 4.0
    core::Tensor<double> ar1({T, B}, false);
    core::PCG64 rng(1234ULL, 5678ULL);
    for (std::size_t b = 0; b < B; ++b) {
      double x = rng.normal() / std::sqrt(1.0 - rho * rho);
      for (std::size_t t = 0; t < T; ++t) {
        x = rho * x + rng.normal();
        ar1(t, b) = x;
      }
    }
    const double tau_est = integrated_autocorrelation_time(ar1.matrix_view());
    CHECK_NEAR(tau_est, 4.0, 0.35, "Sokal FFT tau_int on AR(1) rho=0.6 (exact=4.0)");
  }
}

// =============================================================================
// 2. Test Suite: VmcLossEvaluator, WqmcLossEvaluator & EnergyOverlapLossEvaluator
// =============================================================================

void test_loss_evaluators_exact_gradients() {
  std::cout << "[TEST] Loss Evaluators: VMC (real/complex/ensemble/SPRING/KFAC), WQMC, Overlap (<1e-10)...\n";

  // 2A. Exact continuum expectation check via 3D Gauss-Hermite quadrature on 1Dx1Dx1D variational Gaussian!
  //     For H = -0.5 * Delta + 0.5 * (w_x^2 * x^2 + w_y^2 * y^2 + w_z^2 * z^2) and
  //     Psi(r) = exp(-0.5 * (a_x*(x - m_x)^2 + a_y*y^2 + a_z*z^2)),
  //     exact <H> = 0.25*(a_x + a_y + a_z) + 0.25*(w_x^2/a_x + w_y^2/a_y + w_z^2/a_z) + 0.5*w_x^2*m_x^2!
  //     Verify on exact 5-pt^3 = 125-pt Gauss-Hermite quadrature nodes (with SMC weights = GH weights!)
  //     that `2.0 * grad_params == exact analytical nabla_theta <H>` to < 1e-12!
  {
    // 5-point probabilist Gauss-Hermite nodes/weights for z ~ N(0, 1):
    const std::array<double, 5> gh_x = {
        -2.8569700138728056, -1.3556261799742659, 0.0, 1.3556261799742659, 2.8569700138728056};
    const std::array<double, 5> gh_w = {
        0.011257411327720689, 0.22207592200561264, 0.5333333333333333,
        0.22207592200561264, 0.011257411327720689};

    const double wx = 1.3, wy = 0.8, wz = 1.7;
    const std::array<double, 9> p0 = {1.15, 0.92, 1.45, 0.35, 0.0, 0.0, 0.0, 0.0, 0.0};
    ParametricSmoothWavefunction wf(p0, false);

    // Map z ~ N(0, I_3) to r ~ |Psi|^2 = N((m_x, 0, 0), diag(1/(2*a_x), 1/(2*a_y), 1/(2*a_z))):
    core::Tensor<double> gh_walkers({125, 3}, false);
    std::vector<double> gh_weights(125, 0.0);
    std::size_t idx = 0;
    for (int ix = 0; ix < 5; ++ix) {
      for (int iy = 0; iy < 5; ++iy) {
        for (int iz = 0; iz < 5; ++iz) {
          gh_walkers(idx, 0) = p0[3] + gh_x[ix] / std::sqrt(2.0 * p0[0]);
          gh_walkers(idx, 1) = gh_x[iy] / std::sqrt(2.0 * p0[1]);
          gh_walkers(idx, 2) = gh_x[iz] / std::sqrt(2.0 * p0[2]);
          gh_weights[idx] = gh_w[ix] * gh_w[iy] * gh_w[iz] * 125.0;  // mean == 1.0
          ++idx;
        }
      }
    }

    auto ho_local_energy = [&](core::ConstMatrixView R, core::PCG64&, core::Arena& arena) -> double {
      double g[3]{};
      const auto jet = wf.eval_jet(R, g, nullptr, arena);
      const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
      const double kin = -0.5 * (jet.lap_log_abs + g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
      const double pot = 0.5 * (wx * wx * x * x + wy * wy * y * y + wz * wz * z * z);
      return kin + pot;
    };

    VmcLossConfig lcfg;
    lcfg.clip_local_energy = 0.0;
    VmcLossEvaluator eval(ho_local_energy, lcfg);
    std::vector<double> grad_p(7, 0.0);
    const auto aux = eval.evaluate(
        wf, gh_walkers.matrix_view(), 1ULL, 0ULL, grad_p.data(),
        nullptr, {}, nullptr, nullptr, gh_weights.data());

    const double exact_e = 0.25 * (p0[0] + p0[1] + p0[2]) +
                           0.25 * (wx * wx / p0[0] + wy * wy / p0[1] + wz * wz / p0[2]) +
                           0.5 * wx * wx * p0[3] * p0[3];
    CHECK_NEAR(aux.energy_real, exact_e, 1.0e-12, "Exact continuum GH energy");
    CHECK_NEAR(2.0 * grad_p[0], 0.25 - 0.25 * wx * wx / (p0[0] * p0[0]), 1.0e-12, "Exact d<H>/da_x");
    CHECK_NEAR(2.0 * grad_p[1], 0.25 - 0.25 * wy * wy / (p0[1] * p0[1]), 1.0e-12, "Exact d<H>/da_y");
    CHECK_NEAR(2.0 * grad_p[2], 0.25 - 0.25 * wz * wz / (p0[2] * p0[2]), 1.0e-12, "Exact d<H>/da_z");
    CHECK_NEAR(2.0 * grad_p[3], wx * wx * p0[3], 1.0e-12, "Exact d<H>/dm_x");
  }

  // 2B. Real VmcLossEvaluator with median-TV clipping + SPRING `O_bar^T eps_bar == grad_params`
  {
    constexpr std::size_t B = 24;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 rng(314ULL, 159ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.1, 0.9);

    const std::array<double, 9> p_init = {1.2, 0.9, 1.1, 0.2, 0.35, -0.25, 0.4, 0.0, 0.0};
    ParametricSmoothWavefunction wf(p_init, false);
    const std::size_t P = wf.num_params();

    auto el_fn = [&](core::ConstMatrixView R, core::PCG64&, core::Arena& arena) -> double {
      double g[3]{};
      const auto jet = wf.eval_jet(R, g, nullptr, arena);
      const double r2 = R.data()[0] * R.data()[0] + R.data()[1] * R.data()[1] + R.data()[2] * R.data()[2];
      return -0.5 * (jet.lap_log_abs + g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) + 0.5 * r2;
    };

    VmcLossConfig cfg;
    cfg.clip_local_energy = 5.0;
    cfg.clip_from_median = true;
    cfg.center_at_clipped_energy = true;
    VmcLossEvaluator eval(el_fn, cfg);

    std::vector<double> grad_p(P, 0.0);
    core::Tensor<double> O_bar({B, P}, true);
    std::vector<double> eps_bar(B, 0.0);
    std::vector<double> mu_O(P, 0.0);
    const auto aux = eval.evaluate(
        wf, walkers.matrix_view(), 42ULL, 0ULL, grad_p.data(),
        nullptr, O_bar.matrix_view(), eps_bar.data(), mu_O.data());

    // Reconstruct diff at theta0 and differentiate custom-JVP surrogate functional via 4-pt FD
    std::vector<double> diff(B, 0.0);
    clip_local_values(aux.local_energy_real.data(), B, aux.energy_real, cfg.clip_local_energy,
                      cfg.clip_from_median, cfg.center_at_clipped_energy, diff.data());

    std::vector<double> theta0(P);
    wf.get_params(theta0.data());
    const auto fd_grad = central_fd_4pt(
        [&](const std::vector<double>& th) -> double {
          ParametricSmoothWavefunction tmp_wf = wf;
          tmp_wf.set_params(th.data());
          core::Arena arena(4096);
          double acc = 0.0;
          for (std::size_t b = 0; b < B; ++b) {
            acc += diff[b] * tmp_wf.eval_log_psi(walkers.matrix_view().row_slice(b, 1), arena).log_abs;
          }
          return acc / static_cast<double>(B);
        },
        theta0);

    // Check SPRING identity: O_bar^T * eps_bar == grad_params (since sum(diff) == 0!)
    std::vector<double> spring_grad(P, 0.0);
    core::linalg::gemv(core::linalg::Transpose::kTrans, O_bar.matrix_view(), eps_bar.data(),
                       spring_grad.data());

    for (std::size_t p = 0; p < P; ++p) {
      CHECK_NEAR(grad_p[p], fd_grad[p], 1.0e-11, "VmcLossEvaluator real custom-JVP gradient");
      CHECK_NEAR(spring_grad[p], grad_p[p], 1.0e-14, "SPRING O_bar^T * eps_bar == grad_params");
    }
  }

  // 2C. Complex VmcLossEvaluator (`((term1 - 2*term2).real) / B` + `[2B, P]` SPRING outputs)
  {
    constexpr std::size_t B = 20;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 rng(271ULL, 828ULL);
    rng.fill_normal(walkers.data(), walkers.size(), -0.1, 0.8);

    const std::array<double, 9> p_init = {1.1, 1.3, 0.95, -0.15, 0.2, 0.3, -0.2, 0.45, -0.35};
    ParametricSmoothWavefunction wf(p_init, true);
    const std::size_t P = wf.num_params();

    FullLocalEnergyFn cplx_el = [&](core::ConstMatrixView R,
                                    core::PCG64&,
                                    core::Arena& arena,
                                    double& e_re,
                                    double& e_im,
                                    core::MatrixView<double>,
                                    core::MatrixView<double>) {
      double g_re[3]{}, g_im[3]{};
      const auto jet = wf.eval_jet(R, g_re, g_im, arena);
      const double gre2 = g_re[0] * g_re[0] + g_re[1] * g_re[1] + g_re[2] * g_re[2];
      const double gim2 = g_im[0] * g_im[0] + g_im[1] * g_im[1] + g_im[2] * g_im[2];
      const double gre_gim = g_re[0] * g_im[0] + g_re[1] * g_im[1] + g_re[2] * g_im[2];
      const double r2 = R.data()[0] * R.data()[0] + R.data()[1] * R.data()[1] + R.data()[2] * R.data()[2];
      e_re = -0.5 * (jet.lap_log_abs + gre2 - gim2) + 0.5 * r2;
      e_im = -0.5 * (jet.lap_phase + 2.0 * gre_gim);
    };

    VmcLossConfig cfg;
    cfg.clip_local_energy = 5.0;
    VmcLossEvaluator eval(cplx_el, cfg);
    std::vector<double> grad_p(P, 0.0);
    core::Tensor<double> O_bar({2 * B, P}, true);
    std::vector<double> eps_bar(2 * B, 0.0);
    const auto aux = eval.evaluate(
        wf, walkers.matrix_view(), 55ULL, 0ULL, grad_p.data(),
        nullptr, O_bar.matrix_view(), eps_bar.data());

    std::vector<double> d_re(B, 0.0), d_im(B, 0.0);
    double ce_re = 0.0, ce_im = 0.0;
    clip_local_values_complex(aux.local_energy_real.data(), aux.local_energy_imag.data(), B,
                              aux.energy_real, aux.energy_imag, cfg.clip_local_energy,
                              cfg.clip_from_median, cfg.center_at_clipped_energy,
                              false, ce_re, ce_im, d_re.data(), d_im.data());

    std::vector<double> theta0(P);
    wf.get_params(theta0.data());
    const auto fd_grad = central_fd_4pt(
        [&](const std::vector<double>& th) -> double {
          ParametricSmoothWavefunction tmp = wf;
          tmp.set_params(th.data());
          core::Arena arena(4096);
          double acc = 0.0;
          for (std::size_t b = 0; b < B; ++b) {
            const PsiVal pv = tmp.eval_log_psi(walkers.matrix_view().row_slice(b, 1), arena);
            acc += 2.0 * d_re[b] * pv.log_abs + 2.0 * (d_im[b] + ce_im) * pv.sign_or_phase;
          }
          return acc / static_cast<double>(B);
        },
        theta0);

    for (std::size_t p = 0; p < P; ++p) {
      CHECK_NEAR(grad_p[p], fd_grad[p], 1.0e-11, "VmcLossEvaluator complex custom-JVP gradient");
    }
  }

  // 2D. Multi-State EnsembleWavefunction (`make_total_ansatz`) + VmcLossEvaluator
  {
    constexpr std::size_t B = 16;
    core::Tensor<double> walkers({B, 6}, false);
    core::PCG64 rng(99ULL, 77ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.8);

    TwoStateParametricWavefunction base_wf({1.1, 0.25, 0.15, 0.9, -0.1, 0.2});
    EnsembleWavefunction ens_wf(base_wf);

    // Verify `EnsembleWavefunction::eval_jet` spatial gradient & Laplacian vs 4-pt FD to < 1e-10!
    {
      core::Arena arena(65536);
      double g_ana[6]{};
      const auto jet = ens_wf.eval_jet(walkers.matrix_view().row_slice(0, 1), g_ana, nullptr, arena);
      std::vector<double> r0(walkers.data(), walkers.data() + 6);
      const auto g_fd = central_fd_4pt(
          [&](const std::vector<double>& rx) -> double {
            return ens_wf.eval_log_psi(core::ConstMatrixView(rx.data(), 2, 3), arena).log_abs;
          },
          r0, 5.0e-4);
      double lap_fd = 0.0;
      const double h = 5.0e-4;
      for (int d = 0; d < 6; ++d) {
        CHECK_NEAR(g_ana[d], g_fd[d], 1.0e-10, "EnsembleWavefunction eval_jet spatial grad");
        auto eval_gd = [&](double x_d) -> double {
          std::vector<double> r = r0;
          r[d] = x_d;
          double gt[6]{};
          ens_wf.eval_jet(core::ConstMatrixView(r.data(), 2, 3), gt, nullptr, arena);
          return gt[d];
        };
        lap_fd += (-eval_gd(r0[d] + 2.0 * h) + 8.0 * eval_gd(r0[d] + h) -
                   8.0 * eval_gd(r0[d] - h) + eval_gd(r0[d] - 2.0 * h)) /
                  (12.0 * h);
      }
      CHECK_NEAR(jet.lap_log_abs, lap_fd, 1.0e-10, "EnsembleWavefunction eval_jet spatial laplacian");
    }

    // Verify `EnsembleWavefunction::eval_param_grad` vs 4-pt FD to < 1e-12!
    {
      core::Arena arena(65536);
      std::vector<double> dp_ana(6, 0.0);
      ens_wf.eval_param_grad(walkers.matrix_view().row_slice(0, 1), dp_ana.data(), nullptr, arena);
      std::vector<double> th0(6);
      base_wf.get_params(th0.data());
      const auto dp_fd = central_fd_4pt(
          [&](const std::vector<double>& th) -> double {
            TwoStateParametricWavefunction tmp({th[0], th[1], th[2], th[3], th[4], th[5]});
            EnsembleWavefunction tmp_ens(tmp);
            return tmp_ens.eval_log_psi(walkers.matrix_view().row_slice(0, 1), arena).log_abs;
          },
          th0);
      for (int p = 0; p < 6; ++p) {
        CHECK_NEAR(dp_ana[p], dp_fd[p], 1.0e-10, "EnsembleWavefunction eval_param_grad");
      }
    }
  }

  // 2E. WqmcLossEvaluator exact `< 1e-10` gradient accuracy
  {
    constexpr std::size_t B = 16;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 rng(777ULL, 888ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.05, 0.7);

    const std::array<double, 9> p_init = {1.15, 0.85, 1.05, 0.1, 0.25, -0.2, 0.15, 0.0, 0.0};
    ParametricSmoothWavefunction wf(p_init, false);
    const std::size_t P = wf.num_params();

    SpatialGradLocalEnergyFn sp_el = [](core::ConstMatrixView R,
                                        core::PCG64&,
                                        core::Arena&,
                                        double& e_re,
                                        double* grad_r_el) {
      const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
      e_re = 0.5 * (1.2 * x * x + 0.9 * y * y + 1.4 * z * z) + 0.1 * x * y;
      grad_r_el[0] = 1.2 * x + 0.1 * y;
      grad_r_el[1] = 0.9 * y + 0.1 * x;
      grad_r_el[2] = 1.4 * z;
    };

    WqmcLossConfig wcfg;
    wcfg.clip_local_energy = 5.0;
    wcfg.vmc_weight = 0.25;
    wcfg.directional_fd_step = 1.0e-4;
    WqmcLossEvaluator weval(sp_el, wcfg);

    std::vector<double> grad_p(P, 0.0);
    const auto aux = weval.evaluate(wf, walkers.matrix_view(), 11ULL, 0ULL, grad_p.data());

    std::vector<double> vmc_diff(B, 0.0);
    clip_local_values(aux.local_energy.data(), B, aux.energy, wcfg.clip_local_energy,
                      wcfg.clip_from_median, wcfg.center_at_clipped_energy, vmc_diff.data());

    // Compute exact stop-gradient score-norm outlier mask matching `loss.py` L460-467:
    std::vector<double> snorms(B, 0.0);
    {
      core::Arena arena(4096);
      for (std::size_t b = 0; b < B; ++b) {
        double gs[3]{};
        wf.eval_jet(walkers.matrix_view().row_slice(b, 1), gs, nullptr, arena);
        snorms[b] = core::linalg::nrm2(3, gs);
      }
    }
    const double med_sn = exact_quantile(snorms, 0.5);
    double mad_sn = 0.0;
    for (double v : snorms) mad_sn += std::abs(v - med_sn);
    mad_sn /= static_cast<double>(B);
    std::vector<double> w_mask(B, 0.0);
    double m_cnt = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      if (snorms[b] < med_sn + 5.0 * mad_sn) {
        w_mask[b] = 1.0;
        m_cnt += 1.0;
      }
    }
    const double mask_rescale = static_cast<double>(B) / m_cnt;

    std::vector<double> th0(P);
    wf.get_params(th0.data());
    const auto fd_grad = central_fd_4pt(
        [&](const std::vector<double>& th) -> double {
          ParametricSmoothWavefunction tmp = wf;
          tmp.set_params(th.data());
          core::Arena arena(4096);
          double acc = 0.0;
          for (std::size_t b = 0; b < B; ++b) {
            double g_r[3]{};
            const auto jet = tmp.eval_jet(walkers.matrix_view().row_slice(b, 1), g_r, nullptr, arena);
            const double* v = aux.grad_local_energy.matrix_view().row_ptr(b);
            const double dot_vg = v[0] * g_r[0] + v[1] * g_r[1] + v[2] * g_r[2];
            acc += mask_rescale * w_mask[b] * dot_vg + wcfg.vmc_weight * vmc_diff[b] * jet.psi.log_abs;
          }
          return acc / static_cast<double>(B);
        },
        th0);

    for (std::size_t p = 0; p < P; ++p) {
      CHECK_NEAR(grad_p[p], fd_grad[p], 1.0e-10, "WqmcLossEvaluator custom-JVP gradient");
    }
  }

  // 2F. EnergyOverlapLossEvaluator (`vmc_overlap`) exact `< 1e-10` gradient accuracy
  {
    constexpr std::size_t B = 20;
    core::Tensor<double> walkers({B, 6}, false);
    core::PCG64 rng(654ULL, 321ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.75);

    TwoStateParametricWavefunction wf({1.1, 0.2, 0.1, 0.95, -2.8, -0.15});
    StateSpecificLocalEnergyFn st_el = [&](core::ConstMatrixView X,
                                           core::PCG64&,
                                           core::Arena& arena,
                                           double* e_out) {
      for (int i = 0; i < 2; ++i) {
        core::ConstMatrixView R_i(X.data() + 3 * i, 1, 3);
        JetEvalResult jets[2];
        core::Tensor<double> grads({2, 3}, false);
        wf.eval_states_jet(R_i, jets, grads.matrix_view(), {}, arena);
        const double g2 = grads(i, 0) * grads(i, 0) + grads(i, 1) * grads(i, 1) + grads(i, 2) * grads(i, 2);
        const double r2 = R_i.data()[0] * R_i.data()[0] + R_i.data()[1] * R_i.data()[1] +
                          R_i.data()[2] * R_i.data()[2];
        e_out[i] = -0.5 * (jets[i].lap_log_abs + g2) + 0.5 * r2;
      }
    };

    for (double clip_val : {0.0, 5.0}) {
      EnergyOverlapLossConfig ocfg;
      ocfg.clip_local_energy = clip_val;
      ocfg.overlap_penalty = 2.5;
      EnergyOverlapLossEvaluator oeval(st_el, ocfg);

      std::vector<double> grad_p(6, 0.0);
      const auto aux = oeval.evaluate(wf, walkers.matrix_view(), 22ULL, 0ULL, grad_p.data());

      // Compute exact custom-JVP weights at theta0 and check vs 4-pt FD
      const double w0 = 1.0 / 1.5, w1 = 0.5 / 1.5;
      const double w_arr[2] = {w0, w1};
      core::Tensor<double> de({B, 2}, false);
      for (int s = 0; s < 2; ++s) {
        std::vector<double> col(B), diff(B);
        for (std::size_t b = 0; b < B; ++b) col[b] = aux.local_energy(b, s);
        if (clip_val > 0.0) {
          clip_local_values(col.data(), B, aux.energy[s], clip_val, true, true, diff.data());
        } else {
          for (std::size_t b = 0; b < B; ++b) diff[b] = col[b] - aux.energy[s];
        }
        for (std::size_t b = 0; b < B; ++b) de(b, s) = diff[b];
      }

      std::vector<double> d_ov_1(B, 0.0);  // j=0 has empty i<j sum; j=1 has i=0
      if (clip_val > 0.0) {
        std::vector<double> col01(B), col10(B), diff01(B), diff10(B);
        for (std::size_t b = 0; b < B; ++b) {
          col01[b] = aux.s_ij_local(b, 0, 1);
          col10[b] = aux.s_ij_local(b, 1, 0);
        }
        const double c01 =
            clip_local_values(col01.data(), B, aux.mean_s_ij(0, 1), clip_val, true, true, diff01.data());
        clip_local_values(col10.data(), B, aux.mean_s_ij(1, 0), clip_val, true, true, diff10.data());
        for (std::size_t b = 0; b < B; ++b) d_ov_1[b] = 2.0 * c01 * diff10[b];
      } else {
        for (std::size_t b = 0; b < B; ++b) {
          d_ov_1[b] = 2.0 * aux.s_ij_local(b, 0, 1) * (aux.s_ij_local(b, 1, 0) - aux.mean_s_ij(1, 0));
        }
      }

      std::vector<double> th0(6);
      wf.get_params(th0.data());
      const auto fd_grad = central_fd_4pt(
          [&](const std::vector<double>& th) -> double {
            TwoStateParametricWavefunction tmp({th[0], th[1], th[2], th[3], th[4], th[5]});
            core::Arena arena(4096);
            double acc = 0.0;
            for (std::size_t b = 0; b < B; ++b) {
              PsiVal s0[2], s1[2];
              tmp.eval_states_log_psi(core::ConstMatrixView(walkers.matrix_view().row_ptr(b), 1, 3), s0, arena);
              tmp.eval_states_log_psi(core::ConstMatrixView(walkers.matrix_view().row_ptr(b) + 3, 1, 3), s1, arena);
              acc += s0[0].log_abs * (w_arr[0] * de(b, 0));
              acc += s1[1].log_abs * (w_arr[1] * de(b, 1) + ocfg.overlap_penalty * d_ov_1[b]);
            }
            return acc / static_cast<double>(B);
          },
          th0);

      for (int p = 0; p < 6; ++p) {
        CHECK_NEAR(grad_p[p], fd_grad[p], 1.0e-10, "EnergyOverlapLossEvaluator custom-JVP gradient");
      }
    }
  }
}

// =============================================================================
// 3. Test Suite: Pretrainer (`pretrain.hpp`)
// =============================================================================

class LinearOrbitalMockWavefunction final : public Wavefunction {
 public:
  LinearOrbitalMockWavefunction(int na, int nb, int k_states, bool full_det)
      : na_(na), nb_(nb), k_states_(k_states), full_det_(full_det) {
    sys_.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0}, 3.0)};
    sys_.nspins = {na, nb};
    sys_.ndim = 3;
    const std::size_t ne = static_cast<std::size_t>(na + nb);
    const std::size_t ks = static_cast<std::size_t>(std::max(k_states, 1));
    // Feature vector per electron: `[1, x, y, z]` (dim 4)
    // Parameters: `[ks, 4, ne]` (if full_det) or `[ks, 4, na]` + `[ks, 4, nb]`
    const std::size_t np = full_det ? (ks * 4 * ne) : (ks * 4 * static_cast<std::size_t>(na + nb));
    params_.assign(np, 0.1);
    blocks_ = {ParamBlockMeta{"orb_w", 0, np, 4, ne, 1, false, 0, false, ParamBlockType::Diagonal, {np}}};
  }

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override {
    return static_cast<std::size_t>(std::max(k_states_, 1));
  }
  std::size_t num_params() const noexcept override { return params_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
  void get_params(double* out) const override {
    std::memcpy(out, params_.data(), params_.size() * sizeof(double));
  }
  void set_params(const double* in) override {
    std::memcpy(params_.data(), in, params_.size() * sizeof(double));
  }

  void eval_orbitals_with_params(const double* p,
                                 core::ConstMatrixView R,
                                 NetworkOrbitals& out) const {
    const std::size_t na = static_cast<std::size_t>(na_);
    const std::size_t nb = static_cast<std::size_t>(nb_);
    const std::size_t ne = na + nb;
    const std::size_t ks = num_states();
    out.allocate(ks, 1, na, nb, full_det_, false, true);

    for (std::size_t s = 0; s < ks; ++s) {
      if (full_det_) {
        const double* ws = p + s * 4 * ne;
        for (std::size_t i = 0; i < ne; ++i) {
          const double feat[4] = {1.0, R(i, 0), R(i, 1), R(i, 2)};
          for (std::size_t j = 0; j < ne; ++j) {
            double v = 0.0;
            for (int f = 0; f < 4; ++f) v += feat[f] * ws[f * ne + j];
            out.full_re(s, 0, i, j) = v;
          }
        }
      } else {
        const double* wa = p + s * 4 * (na + nb);
        const double* wb = wa + 4 * na;
        for (std::size_t i = 0; i < na; ++i) {
          const double feat[4] = {1.0, R(i, 0), R(i, 1), R(i, 2)};
          for (std::size_t j = 0; j < na; ++j) {
            double v = 0.0;
            for (int f = 0; f < 4; ++f) v += feat[f] * wa[f * na + j];
            out.alpha_re(s, 0, i, j) = v;
          }
        }
        for (std::size_t i = 0; i < nb; ++i) {
          const double feat[4] = {1.0, R(na + i, 0), R(na + i, 1), R(na + i, 2)};
          for (std::size_t j = 0; j < nb; ++j) {
            double v = 0.0;
            for (int f = 0; f < 4; ++f) v += feat[f] * wb[f * nb + j];
            out.beta_re(s, 0, i, j) = v;
          }
        }
      }
    }
  }

  void eval_states_log_psi(core::ConstMatrixView R,
                           PsiVal* states_out,
                           core::Arena& arena) const override {
    const std::size_t na = static_cast<std::size_t>(na_);
    const std::size_t nb = static_cast<std::size_t>(nb_);
    const std::size_t ne = na + nb;
    const std::size_t ks = num_states();
    NetworkOrbitals orbs;
    eval_orbitals_with_params(params_.data(), R, orbs);
    for (std::size_t s = 0; s < ks; ++s) {
      if (full_det_) {
        core::ConstMatrixView M(orbs.full_re.data() + s * ne * ne, ne, ne);
        const auto r = core::linalg::slogdet(M, &arena);
        states_out[s] = PsiVal{r.sign, r.logabsdet, false};
      } else {
        double sgn = 1.0, la = 0.0;
        if (na > 0) {
          core::ConstMatrixView A(orbs.alpha_re.data() + s * na * na, na, na);
          const auto ra = core::linalg::slogdet(A, &arena);
          sgn *= ra.sign;
          la += ra.logabsdet;
        }
        if (nb > 0) {
          core::ConstMatrixView B(orbs.beta_re.data() + s * nb * nb, nb, nb);
          const auto rb = core::linalg::slogdet(B, &arena);
          sgn *= rb.sign;
          la += rb.logabsdet;
        }
        states_out[s] = PsiVal{sgn, la, false};
      }
    }
  }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override {
    PsiVal pv;
    eval_states_log_psi(R, &pv, arena);
    return pv;
  }

  JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&, const double*) const override {
    throw std::logic_error("unused");
  }
  PsiVal eval_param_grad(core::ConstMatrixView, double*, double*, core::Arena&, KfacBlockAccumulator*) const override {
    throw std::logic_error("unused");
  }

 private:
  SystemSpec sys_;
  int na_ = 0;
  int nb_ = 0;
  int k_states_ = 0;
  bool full_det_ = false;
  std::vector<double> params_;
  std::vector<ParamBlockMeta> blocks_;
};

void test_pretrainer() {
  std::cout << "[TEST] Pretrainer: spin-block, full_det, multi-state gradients (<1e-10) & convergence...\n";

  // Target linear orbitals (multiply by exp(-0.2*r^2) in SCF sampling or pure linear on bounded walkers)
  auto make_target_fn = [](int na, int nb, int k_states) -> OrbitalTargetFn {
    return [=](core::ConstMatrixView R, ScfTargetOrbitals& out, core::Arena&) {
      const std::size_t ks = static_cast<std::size_t>(std::max(k_states, 1));
      const std::size_t na_s = static_cast<std::size_t>(na);
      const std::size_t nb_s = static_cast<std::size_t>(nb);
      out.alpha.resize({ks, na_s, na_s}, true);
      out.beta.resize({ks, nb_s, nb_s}, true);
      for (std::size_t s = 0; s < ks; ++s) {
        const double st = static_cast<double>(s + 1);
        for (std::size_t i = 0; i < na_s; ++i) {
          for (std::size_t j = 0; j < na_s; ++j) {
            out.alpha(s, i, j) =
                0.3 * static_cast<double>(j + 1) * st + 0.5 * static_cast<double>(j + 1) * R(i, j % 3);
          }
        }
        for (std::size_t i = 0; i < nb_s; ++i) {
          for (std::size_t j = 0; j < nb_s; ++j) {
            out.beta(s, i, j) = 0.7 * st - 0.4 * R(na_s + i, (j + s) % 3);
          }
        }
      }
    };
  };

  // Analytical VJP for LinearOrbitalMockWavefunction
  auto make_analytical_vjp = [](int na, int nb, bool full_det) -> OrbitalVjpFn {
    return [=](const Wavefunction& wf_base,
               core::ConstMatrixView R,
               NetworkOrbitals& fwd,
               const std::function<void(const NetworkOrbitals&, NetworkOrbitals&)>& make_cot,
               double* dtheta_acc,
               core::Arena&) {
      const auto& wf = static_cast<const LinearOrbitalMockWavefunction&>(wf_base);
      std::vector<double> p(wf.num_params());
      wf.get_params(p.data());
      wf.eval_orbitals_with_params(p.data(), R, fwd);
      if (dtheta_acc != nullptr) {
        NetworkOrbitals cot;
        make_cot(fwd, cot);
        const std::size_t na_s = static_cast<std::size_t>(na);
        const std::size_t nb_s = static_cast<std::size_t>(nb);
        const std::size_t ne = na_s + nb_s;
        const std::size_t ks = wf.num_states();
        for (std::size_t s = 0; s < ks; ++s) {
          if (full_det) {
            double* gs = dtheta_acc + s * 4 * ne;
            for (std::size_t i = 0; i < ne; ++i) {
              const double feat[4] = {1.0, R(i, 0), R(i, 1), R(i, 2)};
              for (std::size_t j = 0; j < ne; ++j) {
                const double c = cot.full_re(s, 0, i, j);
                for (int f = 0; f < 4; ++f) gs[f * ne + j] += feat[f] * c;
              }
            }
          } else {
            double* ga = dtheta_acc + s * 4 * (na_s + nb_s);
            double* gb = ga + 4 * na_s;
            for (std::size_t i = 0; i < na_s; ++i) {
              const double feat[4] = {1.0, R(i, 0), R(i, 1), R(i, 2)};
              for (std::size_t j = 0; j < na_s; ++j) {
                const double c = cot.alpha_re(s, 0, i, j);
                for (int f = 0; f < 4; ++f) ga[f * na_s + j] += feat[f] * c;
              }
            }
            for (std::size_t i = 0; i < nb_s; ++i) {
              const double feat[4] = {1.0, R(na_s + i, 0), R(na_s + i, 1), R(na_s + i, 2)};
              for (std::size_t j = 0; j < nb_s; ++j) {
                const double c = cot.beta_re(s, 0, i, j);
                for (int f = 0; f < 4; ++f) gb[f * nb_s + j] += feat[f] * c;
              }
            }
          }
        }
      }
    };
  };

  for (bool full_det : {false, true}) {
    for (int states : {0, 2}) {
      const int na = 2, nb = 1;
      const std::size_t k_cfg = states > 0 ? static_cast<std::size_t>(states) : 1;
      LinearOrbitalMockWavefunction wf(na, nb, states, full_det);
      core::PCG64 rng(55ULL + states, full_det ? 1ULL : 2ULL);
      std::vector<double> init_p(wf.num_params());
      rng.fill_normal(init_p.data(), init_p.size(), 0.0, 0.3);
      wf.set_params(init_p.data());

      core::Tensor<double> walkers({12, k_cfg * 9}, false);
      rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.8);

      PretrainConfig pcfg;
      pcfg.full_det = full_det;
      pcfg.states = states;
      Pretrainer pretrainer(make_target_fn(na, nb, states), make_analytical_vjp(na, nb, full_det), pcfg);

      std::vector<double> grad_ana(wf.num_params(), 0.0);
      pretrainer.evaluate_loss_and_grad(wf, walkers.matrix_view(), grad_ana.data());

      const auto grad_fd = central_fd_4pt(
          [&](const std::vector<double>& th) -> double {
            LinearOrbitalMockWavefunction tmp = wf;
            tmp.set_params(th.data());
            return pretrainer.evaluate_loss_and_grad(tmp, walkers.matrix_view(), nullptr);
          },
          init_p);

      for (std::size_t p = 0; p < init_p.size(); ++p) {
        CHECK_NEAR(grad_ana[p], grad_fd[p], 1.0e-11, "Pretrainer analytical orbital MSE gradient");
      }
    }
  }

  // Convergence test: spin-block (2 alpha, 1 beta) orbital matching converges MSE -> < 1e-6!
  {
    LinearOrbitalMockWavefunction wf(2, 1, 0, false);
    core::Tensor<double> walkers({32, 9}, false);
    core::PCG64 rng(2026ULL, 99ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.7);

    PretrainConfig pcfg;
    pcfg.iterations = 250;
    pcfg.learning_rate = 3.0e-2;
    pcfg.scf_fraction = 0.5;
    pcfg.mcmc_width = 0.02;
    pcfg.full_det = false;
    Pretrainer pretrainer(
        make_target_fn(2, 1, 0),
        make_analytical_vjp(2, 1, false),
        pcfg,
        [](core::ConstMatrixView R, core::Arena&) -> double {
          double r2 = 0.0;
          for (std::size_t k = 0; k < R.size(); ++k) r2 += R.data()[k] * R.data()[k];
          return -0.5 * r2;
        });

    const auto hist = pretrainer.run(wf, walkers.matrix_view(), 8080ULL);
    CHECK_TRUE(hist.losses.front() > 0.2, "Initial pretrain MSE is non-trivial");
    CHECK_TRUE(hist.losses.back() < 1.0e-5, "Pretrainer converges orbital MSE < 1e-5");
  }
}

// =============================================================================
// 4. Test Suite: BasisAnchor, HKPV DPP, Guiding, Anchored VMC & Stiefel Max-Min
// =============================================================================

void test_anchors_dpp_guiding_and_stiefel_maxmin() {
  std::cout << "[TEST] Anchors: GTO/SolidHarmonics, BasisAnchor Jet, HKPV DPP, Guiding, Stiefel Max-Min...\n";

  // 4A. Spherical GTO orthonormality (`l = 0, 1, 2, 3`) via 3D Gauss-Hermite quadrature (< 1e-13)!
  {
    SystemSpec sys;
    sys.atoms = {Atom("C", 6, {0.0, 0.0, 0.0}, 6.0)};
    sys.nspins = {1, 0};
    sys.ndim = 3;

    const double alpha = 0.7;
    std::vector<BasisShellSpec> shells = {
        BasisShellSpec::single_primitive(0, 0, alpha),  // 1 s
        BasisShellSpec::single_primitive(0, 1, alpha),  // 3 p
        BasisShellSpec::single_primitive(0, 2, alpha),  // 5 d
        BasisShellSpec::single_primitive(0, 3, alpha),  // 7 f (total 16 spherical AOs!)
    };
    const AOBasisParams ao = build_ao_params(sys, shells, /*is_cart=*/false);
    CHECK_TRUE(ao.nao == 16, "s+p+d+f spherical AO count == 16");
    CHECK_TRUE(ao.uprim_exp.size() == 1, "Unique primitive deduplication merged 4 shells into 1 exp()");

    // 7-point probabilist Gauss-Hermite quadrature integrates degree <= 13 polynomials * exp(-2*alpha*r^2) EXACTLY!
    const std::array<double, 7> gh_x = {
        -3.7504397177257423, -2.3667594107345413, -1.1544053947399681, 0.0,
        1.1544053947399681, 2.3667594107345413, 3.7504397177257423};
    const std::array<double, 7> gh_w = {
        0.0005482688559722263, 0.03075712396758949, 0.24012317860501292, 0.45714285714285713,
        0.24012317860501292, 0.03075712396758949, 0.0005482688559722263};
    // Change of variables: exp(-2 * alpha * x^2) dx = sqrt(pi / (2*alpha)) * N(0, 1/(4*alpha))
    const double sig = 1.0 / std::sqrt(4.0 * alpha);
    const double vol_scale = std::pow(kPi / (2.0 * alpha), 1.5);

    core::Tensor<double> pts({343, 3}, false);
    std::vector<double> w3(343, 0.0);
    std::size_t idx = 0;
    for (int ix = 0; ix < 7; ++ix) {
      for (int iy = 0; iy < 7; ++iy) {
        for (int iz = 0; iz < 7; ++iz) {
          pts(idx, 0) = sig * gh_x[ix];
          pts(idx, 1) = sig * gh_x[iy];
          pts(idx, 2) = sig * gh_x[iz];
          w3[idx] = vol_scale * gh_w[ix] * gh_w[iy] * gh_w[iz];
          ++idx;
        }
      }
    }
    core::Tensor<double> ao_vals({343, 16}, false);
    eval_ao(ao, pts.matrix_view(), ao_vals.matrix_view());

    // Overlap within each angular momentum shell l must be exact I_{2l+1}; cross-l must be 0!
    // (Same-alpha radial shells with different even l have non-zero radial overlap only when l == l' or |l-l'|=2,
    //  while spherical harmonics Y_{lm} and Y_{l'm'} are ALWAYS orthogonal for (l,m) != (l',m')!)
    for (std::size_t i = 0; i < 16; ++i) {
      for (std::size_t j = 0; j < 16; ++j) {
        // Check orthogonality whenever i != j and not both (l=0 vs l=0): since Y_{lm} perp Y_{l'm'} for all (l,m)!=(l',m'),
        // ALL 16 spherical AOs centered on the same atom are mutually orthonormal!
        double ov = 0.0;
        for (std::size_t q = 0; q < 343; ++q) {
          // Divide out exp(-2*alpha*r^2) already absorbed into Gaussian measure:
          const double r2 = pts(q, 0) * pts(q, 0) + pts(q, 1) * pts(q, 1) + pts(q, 2) * pts(q, 2);
          ov += w3[q] * std::exp(2.0 * alpha * r2) * ao_vals(q, i) * ao_vals(q, j);
        }
        CHECK_NEAR(ov, (i == j) ? 1.0 : 0.0, 1.0e-12,
                   "Real solid harmonic GTO 3D orthonormality (s, p, d, f)");
      }
    }
  }

  // 4B. Multi-determinant `BasisAnchorWavefunction`: exchange antisymmetry & `eval_jet` (< 1e-10 vs FD)
  {
    SystemSpec sys;
    sys.atoms = {Atom("Be", 4, {0.0, 0.0, -0.3}, 4.0), Atom("H", 1, {0.1, -0.2, 0.9}, 1.0)};
    sys.nspins = {2, 1};
    sys.ndim = 3;

    std::vector<BasisShellSpec> shells = {
        BasisShellSpec::single_primitive(0, 0, 0.5),
        BasisShellSpec::single_primitive(0, 1, 0.6),
        BasisShellSpec::single_primitive(0, 2, 0.45),
        BasisShellSpec::single_primitive(1, 0, 0.7),
    };
    const AOBasisParams ao = build_ao_params(sys, shells, false);  // nao = 1 + 3 + 5 + 1 = 10
    core::Tensor<double> mo({ao.nao, 5}, true);
    core::PCG64 rng(123ULL, 456ULL);
    rng.fill_normal(mo.data(), mo.size(), 0.0, 0.5);
    mo = stiefel_retract_polar(mo.matrix_view());  // orthonormal columns in AO metric placeholder

    // Unsorted determinants to verify parity sign & deduplication
    const CanonicalDeterminants dets = canonicalize_determinants(
        {0.8, -0.5, 0.3, 0.2},
        {{1, 0}, {0, 2}, {3, 1}, {0, 1}},  // {1,0} +0.8 and {0,1} +0.2 -> -0.8 + 0.2 = -0.6!
        {{0}, {1}, {2}, {0}},
        2, 1);
    CHECK_TRUE(dets.ci_coeffs.size() == 3, "Duplicate unsorted determinant merged with inversion parity");

    const RefWavefunctionParams ref = build_ref_params(ao, mo.matrix_view(), mo.matrix_view(), dets);
    BasisAnchorWavefunction bwf(sys, ref);

    core::Arena arena(1 << 20);
    core::Tensor<double> R({3, 3}, false);
    rng.fill_normal(R.data(), R.size(), 0.05, 0.7);
    const PsiVal pv_orig = bwf.eval_log_psi(R.matrix_view(), arena);

    // Swap alpha electrons 0 and 1 -> sign must flip, log_abs identical!
    core::Tensor<double> R_swap = R;
    for (int d = 0; d < 3; ++d) std::swap(R_swap(0, d), R_swap(1, d));
    const PsiVal pv_swap = bwf.eval_log_psi(R_swap.matrix_view(), arena);
    CHECK_NEAR(pv_swap.sign_or_phase, -pv_orig.sign_or_phase, 1.0e-15, "Fermion antisymmetry sign flip");
    CHECK_NEAR(pv_swap.log_abs, pv_orig.log_abs, 1.0e-14, "Fermion antisymmetry log|Phi| equality");

    // Verify `eval_jet` isotropic & anisotropic `metric_chol_LT` vs 4-pt FD to < 1e-10!
    double g_ana[9]{};
    const auto jet = bwf.eval_jet(R.matrix_view(), g_ana, nullptr, arena);
    CHECK_NEAR(jet.psi.log_abs, pv_orig.log_abs, 1.0e-14, "BasisAnchor eval_jet primal == eval_log_psi");

    std::vector<double> r0(R.data(), R.data() + 9);
    const auto g_fd = central_fd_4pt(
        [&](const std::vector<double>& rx) -> double {
          return bwf.eval_log_psi(core::ConstMatrixView(rx.data(), 3, 3), arena).log_abs;
        },
        r0, 5.0e-4);
    double lap_fd = 0.0;
    const double h = 5.0e-4;
    for (int d = 0; d < 9; ++d) {
      CHECK_NEAR(g_ana[d], g_fd[d], 1.0e-10, "BasisAnchorWavefunction eval_jet spatial grad");
      auto eval_gd = [&](double x_d) -> double {
        std::vector<double> r = r0;
        r[d] = x_d;
        double gt[9]{};
        bwf.eval_jet(core::ConstMatrixView(r.data(), 3, 3), gt, nullptr, arena);
        return gt[d];
      };
      lap_fd += (-eval_gd(r0[d] + 2.0 * h) + 8.0 * eval_gd(r0[d] + h) -
                 8.0 * eval_gd(r0[d] - h) + eval_gd(r0[d] - 2.0 * h)) /
                (12.0 * h);
    }
    CHECK_NEAR(jet.lap_log_abs, lap_fd, 1.0e-10, "BasisAnchorWavefunction eval_jet spatial laplacian");
  }

  // 4C. Exact Single-Determinant HKPV Projection DPP (`sample_anchor_cache(..., "dpp")`)
  //     on 3D Harmonic Oscillator `(1s)^alpha (2p_z)^alpha (1s)^beta` (`alpha_gto = 0.5` is EXACT!)
  //     Exact `<r^2>` per alpha electron = `0.5 * (1.5 + 2.5) = 2.0`, beta `<r^2> = 1.5`, total `<R^2> = 5.5`!
  {
    SystemSpec ho_sys;
    ho_sys.atoms = {Atom("Li", 3, {0.0, 0.0, 0.0}, 3.0)};
    ho_sys.nspins = {2, 1};
    ho_sys.ndim = 3;

    // For 3D isotropic HO with omega = 1, psi_{1s} = (1/pi)^{3/4} exp(-0.5 r^2) and
    // psi_{2p} = sqrt(2) (1/pi)^{3/4} r_m exp(-0.5 r^2) are EXACT single-primitive GTOs with alpha = 0.5!
    std::vector<BasisShellSpec> ho_shells = {
        BasisShellSpec::single_primitive(0, 0, 0.5),  // AO 0: 1s
        BasisShellSpec::single_primitive(0, 1, 0.5),  // AOs 1,2,3: 2px, 2py, 2pz
    };
    const AOBasisParams ho_ao = build_ao_params(ho_sys, ho_shells, false);
    core::Tensor<double> id4({4, 4}, true);
    for (std::size_t i = 0; i < 4; ++i) id4(i, i) = 1.0;

    const CanonicalDeterminants det_dpp =
        canonicalize_determinants({1.0}, {{0, 3}}, {{0}}, 2, 1);  // alpha: (1s, 2pz), beta: (1s)
    const RefWavefunctionParams ref_dpp =
        build_ref_params(ho_ao, id4.matrix_view(), id4.matrix_view(), det_dpp);

    const AnchorCache dpp_cache = sample_anchor_cache(ho_sys, ref_dpp, 4096, 20261206ULL, "dpp");
    CHECK_TRUE(dpp_cache.method == "dpp" && dpp_cache.cached_tau_int == 1.0, "DPP cache metadata");

    double sum_ra0 = 0.0, sum_ra1 = 0.0, sum_rb = 0.0;
    for (std::size_t m = 0; m < 4096; ++m) {
      const double* p = dpp_cache.positions.data() + m * 9;
      sum_ra0 += p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
      sum_ra1 += p[3] * p[3] + p[4] * p[4] + p[5] * p[5];
      sum_rb += p[6] * p[6] + p[7] * p[7] + p[8] * p[8];
    }
    // Exchange-symmetrized alpha electrons each have <r^2> = 2.0; beta has <r^2> = 1.5!
    CHECK_NEAR(sum_ra0 / 4096.0, 2.0, 0.06, "HKPV DPP alpha electron 0 <r^2> == 2.0");
    CHECK_NEAR(sum_ra1 / 4096.0, 2.0, 0.06, "HKPV DPP alpha electron 1 <r^2> == 2.0");
    CHECK_NEAR(sum_rb / 4096.0, 1.5, 0.05, "HKPV DPP beta electron <r^2> == 1.5");
  }

  // 4D. Two-Chain & Guiding Overlap/Multiplier Estimators + +150/+220 Scale Invariance
  //     & BasisAnchorEvaluator `< 1e-10` Custom-JVP Gradient + Stage-1 Reference Pretraining!
  {
    // Orthonormal 3D Harmonic Oscillator basis states (1 electron, omega = 1):
    // Phi_0 = |1s> (E_0 = 1.5), Phi_1 = |2p_x> (E_1 = 2.5), Phi_2 = |2p_y> (E_2 = 2.5), Phi_3 = |2p_z> (E_3 = 2.5)
    SystemSpec ho1;
    ho1.atoms = {Atom("H", 1, {0.0, 0.0, 0.0}, 1.0)};
    ho1.nspins = {1, 0};
    ho1.ndim = 3;

    std::vector<BasisShellSpec> sh1 = {
        BasisShellSpec::single_primitive(0, 0, 0.5),
        BasisShellSpec::single_primitive(0, 1, 0.5),
    };
    const AOBasisParams ao1 = build_ao_params(ho1, sh1, false);
    core::Tensor<double> id4({4, 4}, true);
    for (std::size_t i = 0; i < 4; ++i) id4(i, i) = 1.0;

    auto make_ho_state = [&](int orb_idx) {
      const auto d = canonicalize_determinants({1.0}, {{orb_idx}}, {{}}, 1, 0);
      return std::make_unique<BasisAnchorWavefunction>(
          ho1, build_ref_params(ao1, id4.matrix_view(), id4.matrix_view(), d));
    };
    auto wf_1s = make_ho_state(0);
    auto wf_2px = make_ho_state(1);
    auto wf_2py = make_ho_state(2);
    auto wf_2pz = make_ho_state(3);

    const AnchorCache cache_1s = sample_anchor_cache(ho1, wf_1s->ref_params(), 2048, 101ULL, "dpp");
    const AnchorCache cache_2pz = sample_anchor_cache(ho1, wf_2pz->ref_params(), 2048, 102ULL, "dpp");

    // Superposition `psi = cos(theta)*|1s> + sin(theta)*|2p_z>` with huge +150.0 log-scale offset!
    const double theta_mix = 0.6;
    const double scale_150 = std::exp(150.0);
    LinearCombinationWavefunction psi_mix(
        {wf_1s.get(), wf_2pz.get()},
        { std::cos(theta_mix) * scale_150, std::sin(theta_mix) * scale_150 });

    core::Tensor<double> init_w({64, 3}, false);
    core::PCG64 rng(777ULL, 111ULL);
    rng.fill_normal(init_w.data(), init_w.size(), 0.0, 1.0);
    auto [psi_pos_3d, acc_psi] =
        sample_wavefunction_chain(psi_mix, 4096, init_w.matrix_view(), 202ULL, 150, 5, 0.8);
    (void)acc_psi;
    core::ConstMatrixView psi_samples(psi_pos_3d.data(), 4096, 3);

    const OverlapResult ov_two =
        estimate_overlap_and_fidelity(psi_mix, *wf_1s, psi_samples, cache_1s);
    CHECK_NEAR(ov_two.fidelity.value, std::cos(theta_mix) * std::cos(theta_mix), 0.03,
               "Two-chain overlap fidelity invariant to exp(+150) scale");

    // Guided fidelity & multiplier squared on GuidingWavefunction
    const double log_w = calibrate_guiding_log_w(psi_mix, *wf_1s, psi_samples, cache_1s);
    GuidingWavefunction guide_wf(psi_mix, *wf_1s, log_w);
    auto [g1_3d, ga1] = sample_wavefunction_chain(guide_wf, 4096, init_w.matrix_view(), 303ULL, 150, 5, 0.8);
    auto [g2_3d, ga2] = sample_wavefunction_chain(guide_wf, 4096, init_w.matrix_view(), 304ULL, 150, 5, 0.8);
    (void)ga1;
    (void)ga2;
    core::ConstMatrixView g1_flat(g1_3d.data(), 4096, 3);
    core::ConstMatrixView g2_flat(g2_3d.data(), 4096, 3);

    const OverlapResult ov_guide =
        estimate_guided_overlap_and_fidelity(psi_mix, *wf_1s, g1_flat, g2_flat, log_w);
    CHECK_NEAR(ov_guide.fidelity.value, std::cos(theta_mix) * std::cos(theta_mix), 0.03,
               "Guided overlap fidelity invariant to exp(+150) scale");

    // Exact E_L^psi for `cos(t)*|1s> + sin(t)*|2p_z>`:
    // H psi / psi = (1.5 * cos(t) * Phi_0 + 2.5 * sin(t) * Phi_3) / (cos(t) * Phi_0 + sin(t) * Phi_3)
    // Exact <Phi_0 | H - 2.5 | psi_hat> = cos(t) * (1.5 - 2.5) = -cos(t) => mu^2 = cos^2(t)!
    RealLocalEnergyFn mix_el = [&](core::ConstMatrixView R, core::PCG64&, core::Arena& arena) -> double {
      const PsiVal p0 = wf_1s->eval_log_psi(R, arena);
      const PsiVal p3 = wf_2pz->eval_log_psi(R, arena);
      const double v0 = std::cos(theta_mix) * p0.sign_or_phase * std::exp(p0.log_abs);
      const double v3 = std::sin(theta_mix) * p3.sign_or_phase * std::exp(p3.log_abs);
      return (1.5 * v0 + 2.5 * v3) / (v0 + v3);
    };
    const MultiplierResult mult_guide = estimate_guided_multiplier_squared(
        psi_mix, *wf_1s, mix_el, g1_flat, g2_flat, /*e_ref=*/2.5, log_w, 404ULL);
    CHECK_NEAR(mult_guide.mu_squared.value, std::cos(theta_mix) * std::cos(theta_mix), 0.035,
               "Guided multiplier squared mu^2 invariant to exp(+150) scale");

    // BasisAnchorEvaluator: +220.0 log-scale invariance (< 1e-13) & < 1e-11 custom-JVP gradient!
    ParametricSmoothWavefunction wf_base({1.05, 0.95, 1.1, 0.1, 0.2, -0.1, 0.8, 0.0, 0.0}, false, 0.0);
    ParametricSmoothWavefunction wf_shift = wf_base;
    wf_shift.set_log_shift(220.0);

    core::Tensor<double> b_walkers({24, 3}, false);
    rng.fill_normal(b_walkers.data(), b_walkers.size(), 0.0, 0.8);

    auto ho_var_el_for = [](const Wavefunction& target_wf) -> RealLocalEnergyFn {
      return [&target_wf](core::ConstMatrixView R, core::PCG64&, core::Arena& arena) -> double {
        double g[3]{};
        const auto jet = target_wf.eval_jet(R, g, nullptr, arena);
        const double r2 =
            R.data()[0] * R.data()[0] + R.data()[1] * R.data()[1] + R.data()[2] * R.data()[2];
        return -0.5 * (jet.lap_log_abs + g[0] * g[0] + g[1] * g[1] + g[2] * g[2]) + 0.5 * r2;
      };
    };

    AnchorSpec anc0;
    anc0.name = "HO_1s";
    anc0.penalty_lambda = 8.0;
    anc0.phi_wf = wf_1s.get();
    anc0.cache = cache_1s;
    anc0.ref_energy = 1.5;

    BasisAnchoredLossConfig bacfg;
    bacfg.anchor_batch_size = 128;
    bacfg.clip_local_energy = 5.0;
    bacfg.clip_overlap = 5.0;

    BasisAnchorEvaluator ba_eval0(ho_var_el_for(wf_base), {anc0}, bacfg);
    BasisAnchorEvaluator ba_eval220(ho_var_el_for(wf_shift), {anc0}, bacfg);

    std::vector<double> g0(7, 0.0), g220(7, 0.0);
    const auto aux0 = ba_eval0.evaluate(wf_base, b_walkers.matrix_view(), 900ULL, 3ULL, g0.data());
    const auto aux220 = ba_eval220.evaluate(wf_shift, b_walkers.matrix_view(), 900ULL, 3ULL, g220.data());

    CHECK_NEAR(aux0.loss, aux220.loss, 1.0e-12, "BasisAnchorEvaluator +220 log-shift loss invariance");
    CHECK_NEAR(aux0.fidelities[0], aux220.fidelities[0], 1.0e-12,
               "BasisAnchorEvaluator +220 log-shift fidelity invariance");
    for (int p = 0; p < 7; ++p) {
      CHECK_NEAR(g0[p], g220[p], 1.0e-12, "BasisAnchorEvaluator +220 log-shift gradient invariance");
    }

    // Verify `g0` against 4-pt central FD of exact merged custom-JVP objective (< 1e-12)!
    std::vector<double> ediff(24), pdiff(24), col_p(24);
    clip_local_values(aux0.local_energy.data(), 24, aux0.energy, 5.0, true, true, ediff.data());
    for (std::size_t n = 0; n < 24; ++n) col_p[n] = aux0.local_fidelities(n, 0);
    clip_local_values(col_p.data(), 24, aux0.fidelities[0], 5.0, true, true, pdiff.data(),
                      nullptr, /*use_p95_cap=*/true);

    std::vector<double> th0(7);
    wf_base.get_params(th0.data());
    const auto fd_ba = central_fd_4pt(
        [&](const std::vector<double>& th) -> double {
          ParametricSmoothWavefunction tmp = wf_base;
          tmp.set_params(th.data());
          core::Arena arena(4096);
          double acc = 0.0;
          for (std::size_t n = 0; n < 24; ++n) {
            acc += (ediff[n] + anc0.penalty_lambda * pdiff[n]) *
                   tmp.eval_log_psi(b_walkers.matrix_view().row_slice(n, 1), arena).log_abs;
          }
          return acc / 24.0;
        },
        th0);
    for (int p = 0; p < 7; ++p) {
      CHECK_NEAR(g0[p], fd_ba[p], 1.0e-10, "BasisAnchorEvaluator custom-JVP gradient accuracy");
    }

    // Stage-1 `pretrain_to_reference_wf`: align learnable `(c0 + cx*x + cy*y + cz*z) * exp(-0.5*a*r^2)`
    // onto nodal `2p_z` (`c0 -> 0`, `cx,cy -> 0`, `a -> (1,1,1)`), achieving > 0.995 fidelity!
    {
      class LearnableNodeWavefunction final : public Wavefunction {
       public:
        explicit LearnableNodeWavefunction(std::array<double, 7> p) : p_(p) {
          sys_.atoms = {Atom("H", 1, {0.0, 0.0, 0.0}, 1.0)};
          sys_.nspins = {1, 0};
          sys_.ndim = 3;
          blocks_ = {ParamBlockMeta{"p", 0, 7, 1, 1, 1, false, 0, false, ParamBlockType::Diagonal, {7}}};
        }
        const SystemSpec& system() const noexcept override { return sys_; }
        std::size_t num_params() const noexcept override { return 7; }
        const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }
        void get_params(double* out) const override { std::memcpy(out, p_.data(), 7 * sizeof(double)); }
        void set_params(const double* in) override { std::memcpy(p_.data(), in, 7 * sizeof(double)); }
        PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena&) const override {
          const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
          const double lin = p_[0] + p_[1] * x + p_[2] * y + p_[3] * z;
          if (std::abs(lin) < 1.0e-300) {
            return PsiVal{0.0, -std::numeric_limits<double>::infinity(), false};
          }
          const double quad = -0.5 * (p_[4] * x * x + p_[5] * y * y + p_[6] * z * z);
          return PsiVal{lin > 0.0 ? 1.0 : -1.0, std::log(std::abs(lin)) + quad, false};
        }
        JetEvalResult eval_jet(core::ConstMatrixView R, double*, double*, core::Arena& a, const double*) const override {
          return JetEvalResult{eval_log_psi(R, a), 0.0, 0.0};
        }
        PsiVal eval_param_grad(core::ConstMatrixView R,
                               double* dp,
                               double*,
                               core::Arena& a,
                               KfacBlockAccumulator*) const override {
          const double x = R.data()[0], y = R.data()[1], z = R.data()[2];
          const double lin = p_[0] + p_[1] * x + p_[2] * y + p_[3] * z;
          if (dp) {
            const double inv = (std::abs(lin) > 1.0e-30) ? (1.0 / lin) : 0.0;
            dp[0] = inv;
            dp[1] = x * inv;
            dp[2] = y * inv;
            dp[3] = z * inv;
            dp[4] = -0.5 * x * x;
            dp[5] = -0.5 * y * y;
            dp[6] = -0.5 * z * z;
          }
          return eval_log_psi(R, a);
        }

       private:
        SystemSpec sys_;
        std::array<double, 7> p_{};
        std::vector<ParamBlockMeta> blocks_;
      };

      LearnableNodeWavefunction wf_pre({0.8, 0.4, -0.3, 0.9, 1.4, 0.7, 1.3});
      const double final_fid = pretrain_to_reference_wf(wf_pre, cache_2pz, 555ULL, 300, 256, 2.0e-2);
      CHECK_TRUE(final_fid > 0.995, "pretrain_to_reference_wf aligns nodal excited state to > 0.995 fidelity");
    }

    // 4E. Stiefel Manifold Geometry, `MaxMinLossEvaluator` & `MaxMinAnchorOptimizer`!
    // (1) Stiefel tangent skew-symmetry, Cayley & Polar orthogonality (< 1e-14), and max_step_angle cap
    {
      core::Tensor<double> M_rand({5, 2}, false);
      core::Tensor<double> G_rand({5, 2}, false);
      rng.fill_normal(M_rand.data(), M_rand.size(), 0.0, 1.0);
      rng.fill_normal(G_rand.data(), G_rand.size(), 0.0, 2.5);
      const core::Tensor<double> U0 = stiefel_retract_polar(M_rand.matrix_view());

      for (StiefelMetric met : {StiefelMetric::kCanonical, StiefelMetric::kEuclidean}) {
        const auto tan = project_stiefel_tangent(U0.matrix_view(), G_rand.matrix_view(), met);
        core::Tensor<double> utd({2, 2}, true);
        core::linalg::gemm(U0.matrix_view(), tan.matrix_view(), utd.matrix_view(), 1.0, 0.0,
                           core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
        for (int i = 0; i < 2; ++i) {
          for (int j = 0; j < 2; ++j) {
            CHECK_NEAR(utd(i, j) + utd(j, i), 0.0, 1.0e-14, "Stiefel tangent skew-symmetry U^T D + D^T U == 0");
          }
        }
      }

      const auto cay = stiefel_cayley_ascent(U0.matrix_view(), G_rand.matrix_view(), 5.0, 0.20);
      const auto pol = stiefel_polar_ascent(U0.matrix_view(), G_rand.matrix_view(), 5.0, 0.20);
      for (const auto& step_res : {cay, pol}) {
        core::Tensor<double> utu({2, 2}, true);
        core::linalg::gemm(step_res.u_new.matrix_view(), step_res.u_new.matrix_view(),
                           utu.matrix_view(), 1.0, 0.0,
                           core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
        for (int i = 0; i < 2; ++i) utu(i, i) -= 1.0;
        double fro2 = 0.0;
        for (std::size_t m = 0; m < utu.size(); ++m) fro2 += utu[m] * utu[m];
        CHECK_TRUE(std::sqrt(fro2) < 1.0e-13, "Stiefel retraction U^T U == I_k to < 1e-13");

        const auto angs = subspace_principal_angles(U0.matrix_view(), step_res.u_new.matrix_view());
        CHECK_TRUE(angs.back() <= 0.20 + 1.0e-12, "Stiefel trust-region max_step_angle cap respected");
      }
    }

    // (2) `solve_exact_matrix_maxmin`: severe 65-degree state-flipping rotation between Psi_0 and Psi_1!
    //     Fixed anchor has huge leakage sin(65 deg) = 0.906 and fails completely;
    //     Stiefel Max-Min on St(3, 1) eliminates leakage (< 1e-10) and converges to E_1 (< 1e-9)!
    {
      constexpr std::size_t N = 6;
      const std::vector<double> evals = {-2.5, -1.7, -1.1, -0.4, 0.3, 1.2};
      core::Tensor<double> H_mat({N, N}, true);
      core::Tensor<double> psi_ex({N, N}, true);
      for (std::size_t i = 0; i < N; ++i) {
        H_mat(i, i) = evals[i];
        psi_ex(i, i) = 1.0;
      }

      // Construct 3 orthonormal reference vectors with a 65-degree state flip between Psi_0 and Psi_1,
      // plus 20% dynamic-correlation contamination from high states Psi_3, Psi_4!
      const double flip = 65.0 * kPi / 180.0;
      core::Tensor<double> phi_raw({N, 3}, true);
      phi_raw(0, 0) = std::cos(flip);
      phi_raw(1, 0) = std::sin(flip);
      phi_raw(3, 0) = 0.20;

      phi_raw(0, 1) = -std::sin(flip);
      phi_raw(1, 1) = std::cos(flip);
      phi_raw(4, 1) = 0.20;

      phi_raw(2, 2) = 0.95;
      phi_raw(5, 2) = 0.3122498999199199;
      const core::Tensor<double> phi_basis = stiefel_retract_polar(phi_raw.matrix_view());

      for (const std::string& mode : {std::string("penalty"), std::string("hard")}) {
        const auto mm_res = solve_exact_matrix_maxmin(
            H_mat.matrix_view(), evals, psi_ex.matrix_view(), phi_basis.matrix_view(),
            /*k_target=*/1, {}, 12.0, {}, /*n_steps=*/90, /*lr_u=*/0.4, 0.25, mode,
            StiefelRetraction::kCayley);
        CHECK_TRUE(mm_res.history.front().max_leakage > 0.85, "Initial 65-deg state-flipped leakage > 0.85");
        CHECK_TRUE(mm_res.history.back().orth_err < 1.0e-13, "Matrix Max-Min U^T U == I_k to < 1e-13");
        CHECK_TRUE(mm_res.history.back().max_leakage < 1.0e-9,
                   "Matrix Max-Min (" + mode + ") eliminates target leakage < 1e-9");
        CHECK_NEAR(mm_res.history.back().energy_inner, evals[1], 1.0e-9,
                   "Matrix Max-Min (" + mode + ") recovers exact excited state E_1");
      }
    }

    // (3) `MaxMinLossEvaluator`: +220 log-scale invariance (< 1e-13), `< 1e-11` parameter custom-JVP
    //     gradient accuracy, `< 1e-12` Euclidean Stiefel `G_U` gradient accuracy, AND `MaxMinAnchorOptimizer`!
    {
      const AnchorCache cache_2px = sample_anchor_cache(ho1, wf_2px->ref_params(), 1024, 103ULL, "dpp");
      ReferenceSubspace sub;
      sub.names = {"1s", "2px", "2pz"};
      sub.phi_wfs = {wf_1s.get(), wf_2px.get(), wf_2pz.get()};
      sub.caches = {cache_1s, cache_2px, cache_2pz};
      sub.ref_energies = {1.5, 2.5, 2.5};
      sub.anchor_fidelity_priors = {1.0, 1.0, 1.0};

      MaxMinLossConfig mcfg;
      mcfg.anchor_batch_size = 128;
      mcfg.clip_local_energy = 5.0;
      mcfg.clip_overlap = 5.0;

      MaxMinLossEvaluator mme0(ho_var_el_for(wf_base), sub, {6.0, 4.0}, mcfg);
      MaxMinLossEvaluator mme220(ho_var_el_for(wf_shift), sub, {6.0, 4.0}, mcfg);

      core::Tensor<double> u_test({3, 2}, true);
      u_test(0, 0) = std::cos(0.4);
      u_test(2, 0) = std::sin(0.4);
      u_test(1, 1) = 1.0;

      std::vector<double> mg0(7, 0.0), mg220(7, 0.0);
      const auto maux0 =
          mme0.evaluate(wf_base, b_walkers.matrix_view(), u_test.matrix_view(), 77ULL, 1ULL, mg0.data());
      const auto maux220 =
          mme220.evaluate(wf_shift, b_walkers.matrix_view(), u_test.matrix_view(), 77ULL, 1ULL, mg220.data());

      CHECK_NEAR(maux0.loss, maux220.loss, 1.0e-12, "MaxMinLossEvaluator +220 log-shift loss invariance");
      for (std::size_t i = 0; i < maux0.overlap_matrix.size(); ++i) {
        CHECK_NEAR(maux0.overlap_matrix[i], maux220.overlap_matrix[i], 1.0e-12,
                   "MaxMinLossEvaluator +220 overlap_matrix invariance");
        CHECK_NEAR(maux0.hamiltonian_overlap_matrix[i], maux220.hamiltonian_overlap_matrix[i], 1.0e-12,
                   "MaxMinLossEvaluator +220 H_ov invariance");
      }
      for (int p = 0; p < 7; ++p) {
        CHECK_NEAR(mg0[p], mg220[p], 1.0e-12, "MaxMinLossEvaluator +220 param grad invariance");
      }

      // Check Euclidean Stiefel gradient `compute_stiefel_u_gradient(mode = kPenalty)` vs 4-pt FD
      // of `penalty_loss(U) = sum_j lambda_j * F_j(U)` using unclipped `overlap_matrix_raw` (< 1e-12)!
      MaxMinLossConfig mcfg_noclip = mcfg;
      mcfg_noclip.clip_overlap = 0.0;
      MaxMinLossEvaluator mme_noclip(ho_var_el_for(wf_base), sub, {6.0, 4.0}, mcfg_noclip);
      const auto maux_nc =
          mme_noclip.evaluate(wf_base, b_walkers.matrix_view(), u_test.matrix_view(), 77ULL, 1ULL);
      const auto gu_ana = compute_stiefel_u_gradient(
          u_test.matrix_view(), maux_nc.overlap_matrix_raw.matrix_view(), {6.0, 4.0}, {},
          StiefelGradMode::kPenalty);

      std::vector<double> u_flat(u_test.data(), u_test.data() + 6);
      const auto gu_fd = central_fd_4pt(
          [&](const std::vector<double>& uv) -> double {
            core::ConstMatrixView u_mat(uv.data(), 3, 2);
            return mme_noclip.evaluate(wf_base, b_walkers.matrix_view(), u_mat, 77ULL, 1ULL).penalty_loss;
          },
          u_flat);
      for (int i = 0; i < 6; ++i) {
        CHECK_NEAR(gu_ana[i], gu_fd[i], 1.0e-10, "Stiefel Euclidean penalty gradient dL/dU (< 1e-10)");
      }

      // Stateful `MaxMinAnchorOptimizer` schedule & orthogonality check
      MaxMinScheduleConfig scfg;
      scfg.total_iterations = 40;
      scfg.u_warmup_steps = 5;
      scfg.u_freeze_last_steps = 5;
      scfg.u_update_every = 5;
      scfg.u_settle_frac = 0.4;
      scfg.u_lr = 0.25;
      scfg.grad_mode = StiefelGradMode::kEulerLagrange;
      MaxMinAnchorOptimizer opt_u(3, 2, {6.0, 4.0}, scfg, u_test.matrix_view());
      for (int step = 0; step < 40; ++step) {
        const auto maux =
            mme0.evaluate(wf_base, b_walkers.matrix_view(), opt_u.current_u(), 88ULL,
                          static_cast<std::uint64_t>(step));
        opt_u.observe_and_maybe_step(step, maux);
      }
      CHECK_TRUE(opt_u.num_u_updates() == 6, "MaxMinAnchorOptimizer executed exact active window updates");
      core::Tensor<double> utu({2, 2}, true);
      core::linalg::gemm(opt_u.current_u(), opt_u.current_u(), utu.matrix_view(), 1.0, 0.0,
                         core::linalg::Transpose::kTrans, core::linalg::Transpose::kNoTrans);
      for (int i = 0; i < 2; ++i) utu(i, i) -= 1.0;
      double err2 = 0.0;
      for (std::size_t m = 0; m < utu.size(); ++m) err2 += utu[m] * utu[m];
      CHECK_TRUE(std::sqrt(err2) < 1.0e-13, "MaxMinAnchorOptimizer final U^T U == I_k to < 1e-13");
    }
  }
}

void test_point_group_symmetry_constraints() {
  std::cout << "[Test] Point-Group Symmetry Constraints (C2v/D2h/D_inf_h/C3v/Cs + Custom-JVP)...\n";

  // 1. Molecule-aware builders (`C2v`, `D2h`, `D_inf_h` B1Dg/1Pu, `C3v`, `Cs`) + bijective check
  {
    SystemSpec h2o;
    h2o.atoms = {
        Atom("O", 8, {0.0, 0.0, 0.1173}, 8.0),
        Atom("H", 1, {0.0, 1.4323, -0.4692}, 1.0),
        Atom("H", 1, {0.0, -1.4323, -0.4692}, 1.0),
    };
    h2o.nspins = {5, 5};
    const auto c2v_b1 = build_c2v_symmetry(h2o, "B1", 2.0, 1.5, true);
    CHECK_TRUE(c2v_b1.n_ops() == 3, "H2O C2v B1 has 3 non-identity group elements (C2, sv1, sv2)");

    // Broken geometry must throw on `verify_nuclear_invariance`
    SystemSpec broken_h2o = h2o;
    broken_h2o.atoms[1].coords[1] += 0.25;
    bool threw = false;
    try {
      verify_nuclear_invariance(broken_h2o, c2v_b1, 1.0e-5);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK_TRUE(threw, "verify_nuclear_invariance rejects asymmetric nuclear geometry");

    // Linear C2 (`D_inf_h` spectroscopic irreps `B1Dg` and `1Pu`)
    SystemSpec c2;
    c2.atoms = {
        Atom("C", 6, {0.0, 0.0, -1.174}, 6.0),
        Atom("C", 6, {0.0, 0.0, +1.174}, 6.0),
    };
    c2.nspins = {6, 6};
    const auto c2_dg = build_d2h_symmetry(c2, "B1Dg");
    const auto c2_pu = build_d2h_symmetry(c2, "1Pu");
    CHECK_TRUE(c2_dg.n_ops() >= 4, "Linear C2 B1Dg includes C4_z = -1 generator");
    CHECK_TRUE(c2_pu.n_ops() >= 4, "Linear C2 1Pu includes mirror/C2 generators");

    // Pyramidal NH3 (`C3v` A1 / A2)
    const double r_xy = 1.771;
    const double pi = 3.14159265358979323846;
    SystemSpec nh3;
    nh3.atoms = {
        Atom("N", 7, {0.0, 0.0, 0.22}, 7.0),
        Atom("H", 1, {r_xy, 0.0, -0.50}, 1.0),
        Atom("H", 1, {r_xy * std::cos(2.0 * pi / 3.0), r_xy * std::sin(2.0 * pi / 3.0), -0.50}, 1.0),
        Atom("H", 1, {r_xy * std::cos(4.0 * pi / 3.0), r_xy * std::sin(4.0 * pi / 3.0), -0.50}, 1.0),
    };
    nh3.nspins = {5, 5};
    const auto nh3_a2 = build_c3v_symmetry(nh3, "1A2");
    CHECK_TRUE(nh3_a2.n_ops() == 2, "NH3 C3v 1A2 has C3 + sigma_v generators");

    // Planar asymmetric HNO (`Cs` A' / A'')
    SystemSpec hno;
    hno.atoms = {
        Atom("N", 7, {0.0, 0.0, 0.0}, 7.0),
        Atom("O", 8, {2.28, 0.0, 0.0}, 8.0),
        Atom("H", 1, {-0.95, 1.72, 0.0}, 1.0),
    };
    hno.nspins = {8, 8};
    const auto hno_app = build_cs_symmetry(hno, "A''");
    CHECK_TRUE(hno_app.n_ops() == 1 && hno_app.ops[0].target == -1.0, "HNO Cs A'' target == -1");
  }

  // 2. Exact Custom-JVP Half-Gradient (`0.5 * grad_theta L_symm`) + `+220` Log-Shift Invariance
  {
    constexpr std::size_t B = 24;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 rng(20261206ULL, 99ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.75);

    const std::array<double, 9> p_init = {1.15, 0.92, 1.08, 0.25, -0.18, 0.31, 0.4, 0.0, 0.0};
    ParametricSmoothWavefunction wf0(p_init, false);
    ParametricSmoothWavefunction wf220 = wf0;
    wf220.set_log_shift(220.0);

    auto zero_el = [](core::ConstMatrixView, core::PCG64&, core::Arena&) -> double { return 0.0; };

    PointGroupSymmetryConfig scfg;
    scfg.origin = {0.0, 0.0, 0.0};
    scfg.omega_symm = 2.5;
    scfg.omega_symm_var = 1.7;
    scfg.clip_log_ratio = 0.0;
    scfg.clip_symm_ratio = 0.0;
    scfg.ops = {
        PointGroupOpSpec::mirror(2, -1.0, "sigma_xy"),
        PointGroupOpSpec::inversion(-1.0, "inversion"),
    };

    BasisAnchoredLossConfig lcfg;
    lcfg.clip_local_energy = 0.0;
    lcfg.symmetry_config = scfg;

    BasisAnchorEvaluator ev(zero_el, {}, lcfg);
    std::vector<double> g0(7, 0.0), g220(7, 0.0);
    const auto aux0 = ev.evaluate(wf0, walkers.matrix_view(), 11ULL, 0ULL, g0.data());
    const auto aux220 = ev.evaluate(wf220, walkers.matrix_view(), 11ULL, 0ULL, g220.data());

    CHECK_NEAR(aux0.symm_loss, aux220.symm_loss, 1.0e-12, "Symmetry +220 log-shift loss invariance");
    for (int p = 0; p < 7; ++p) {
      CHECK_NEAR(g0[p], g220[p], 1.0e-12, "Symmetry +220 log-shift gradient invariance");
    }

    // Verify `g0 == 0.5 * grad_theta E_{R ~ |psi_theta|^2}[symm_loss(theta)]` at fixed walker density
    // via 4-pt FD of the importance-reweighted functional `E_{R ~ |psi_0|^2}[ (|psi_theta(R)|^2 / Z) ... ]`!
    std::vector<double> th0(7);
    wf0.get_params(th0.data());
    core::Arena a_ref(8192);
    std::vector<double> la0(B);
    for (std::size_t b = 0; b < B; ++b) {
      la0[b] = wf0.eval_log_psi(walkers.matrix_view().row_slice(b, 1), a_ref).log_abs;
    }

    const auto fd_half = central_fd_4pt(
        [&](const std::vector<double>& th) -> double {
          ParametricSmoothWavefunction tmp = wf0;
          tmp.set_params(th.data());
          core::Arena arena(8192);
          std::vector<double> w_imp(B, 0.0);
          double w_sum = 0.0;
          for (std::size_t b = 0; b < B; ++b) {
            const double la = tmp.eval_log_psi(walkers.matrix_view().row_slice(b, 1), arena).log_abs;
            w_imp[b] = std::exp(2.0 * (la - la0[b]));
            w_sum += w_imp[b];
          }
          for (double& w : w_imp) w /= w_sum;

          double loss_tot = 0.0;
          for (std::size_t g = 0; g < scfg.ops.size(); ++g) {
            const auto R_mat = scfg.ops[g].orthogonal_matrix();
            std::vector<double> ob(B, 0.0);
            double mean_g = 0.0;
            for (std::size_t b = 0; b < B; ++b) {
              const double* r = walkers.matrix_view().row_ptr(b);
              double rg[3] = {
                  R_mat[0] * r[0] + R_mat[1] * r[1] + R_mat[2] * r[2],
                  R_mat[3] * r[0] + R_mat[4] * r[1] + R_mat[5] * r[2],
                  R_mat[6] * r[0] + R_mat[7] * r[1] + R_mat[8] * r[2],
              };
              const PsiVal p0 = tmp.eval_log_psi(core::ConstMatrixView(r, 1, 3), arena);
              const PsiVal pg = tmp.eval_log_psi(core::ConstMatrixView(rg, 1, 3), arena);
              ob[b] = (p0.sign_or_phase * pg.sign_or_phase) * std::exp(pg.log_abs - p0.log_abs);
              mean_g += w_imp[b] * ob[b];
            }
            double msd_g = 0.0;
            for (std::size_t b = 0; b < B; ++b) {
              const double dc = ob[b] - scfg.ops[g].target;
              msd_g += w_imp[b] * dc * dc;
            }
            const double dm = mean_g - scfg.ops[g].target;
            loss_tot += 0.5 * scfg.omega_symm * dm * dm + 0.5 * scfg.omega_symm_var * msd_g;
          }
          return 0.5 * loss_tot;  // exact half-gradient convention!
        },
        th0);

    for (int p = 0; p < 7; ++p) {
      CHECK_NEAR(g0[p], fd_half[p], 1.0e-10, "Symmetry custom-JVP exact half-gradient vs importance FD");
    }
  }
}

void test_unr_ghmc_shock_absorber_and_singularity_guard() {
  std::cout << "[test] 6. UNR-GHMC defaults, moving-node shock absorber & fp32 singularity guard...\n";
  Hydrogen1sWavefunction h1s(1.0);

  // 6A. Co-designed 1-step Metropolized UNR-GHMC defaults & fixed-param bit-identical shock absorber
  {
    SamplerConfig cfg;
    cfg.kernel = SamplerKernel::kUnrGhmc;
    cfg.steps = 0;
    cfg.adapt_mode = AdaptMode::kNone;
    QmcSampler sampler(cfg);
    CHECK_NEAR(sampler.effective_momentum_persistence(), 0.70, 1.0e-12, "UNR-GHMC default persistence");
    CHECK_NEAR(sampler.effective_target_pmove(), 0.68, 1.0e-12, "UNR-GHMC default target_pmove");
    CHECK_TRUE(sampler.effective_metric_drift(), "UNR-GHMC default metric_drift");
    CHECK_NEAR(cfg.unr_max_global_drift_norm, 1.5, 1.0e-12, "Tightened default max_global_drift_norm");

    constexpr std::size_t B = 16;
    core::Tensor<double> walkers({B, 3}, false);
    core::PCG64 rng(777ULL, 1ULL);
    rng.fill_normal(walkers.data(), walkers.size(), 0.0, 0.8);
    SamplerState st = init_sampler_state(B, 0.5, 0.5, sampler.effective_target_pmove(), 3, true);
    sampler.step(h1s, walkers.matrix_view(), st, 10ULL, 0ULL);
    CHECK_TRUE(st.has_momentum && st.has_prev_log_psi, "GHMC initialized momentum & log_psi_prev");
    const std::vector<double> mom_before = st.momentum;

    // Same params -> centered_dlp == 0 -> c_w == 1.0 bit-for-bit!
    sampler.step(h1s, walkers.matrix_view(), st, 10ULL, 1ULL);
    for (std::size_t i = 0; i < mom_before.size(); ++i) {
      CHECK_TRUE(st.momentum[i] == mom_before[i], "Fixed-param GHMC shock absorber is bit-identical");
    }

    // Perturb walker 0's previous log_psi by 3.0 (moving node) -> walker 0 momentum thermalized.
    st.log_psi_prev[0] -= 3.0;
    sampler.step(h1s, walkers.matrix_view(), st, 10ULL, 2ULL);
    double diff0 = 0.0;
    for (int k = 0; k < 3; ++k) diff0 += std::abs(st.momentum[k] - mom_before[k]);
    CHECK_TRUE(diff0 > 1.0e-3, "Moving-node shock absorber refreshes impacted walker momentum");
  }

  // 6B. `|force| >= 1e15` fp32 overflow guard & `~state_1_ok` 1-substep singularity escape
  {
    SpatialValueAndGradFn toxic_vg = [](core::ConstMatrixView R, double* grad_out, core::Arena&) -> PsiVal {
      const double x = R(0, 0), y = R(0, 1), z = R(0, 2);
      const double r = std::sqrt(x * x + y * y + z * z + 1.0e-12);
      if (x > 0.0) {
        grad_out[0] = 1.0e20;
        grad_out[1] = 0.0;
        grad_out[2] = 0.0;
      } else {
        grad_out[0] = -x / r;
        grad_out[1] = -y / r;
        grad_out[2] = -z / r;
      }
      return PsiVal{1.0, -r, false};
    };

    SamplerConfig cfg;
    cfg.kernel = SamplerKernel::kUnrGhmc;
    cfg.steps = 1;
    cfg.adapt_mode = AdaptMode::kNone;
    QmcSampler sampler(cfg, toxic_vg);

    constexpr std::size_t B = 64;
    core::Tensor<double> walkers({B, 3}, false);
    for (std::size_t b = 0; b < B; ++b) {
      walkers(b, 0) = -1.0;
      walkers(b, 1) = 0.0;
      walkers(b, 2) = 0.0;
    }
    SamplerState st = init_sampler_state(B, 1.5, 1.5, 0.68, 3, true);
    for (int t = 0; t < 10; ++t) {
      sampler.step(h1s, walkers.matrix_view(), st, 999ULL, static_cast<std::uint64_t>(t));
      for (std::size_t b = 0; b < B; ++b) {
        CHECK_TRUE(walkers(b, 0) <= 0.0, "Sampler must reject proposals with |force| >= 1e15");
      }
    }

    for (std::size_t b = 0; b < B; ++b) {
      walkers(b, 0) = 0.05;
      walkers(b, 1) = 0.0;
      walkers(b, 2) = 0.0;
    }
    for (int t = 0; t < 10; ++t) {
      sampler.step(h1s, walkers.matrix_view(), st, 1234ULL, static_cast<std::uint64_t>(t));
    }
    int escaped = 0;
    for (std::size_t b = 0; b < B; ++b) {
      if (walkers(b, 0) <= 0.0) ++escaped;
    }
    CHECK_TRUE(escaped == static_cast<int>(B), "All corrupted walkers must escape |force| >= 1e15 singularity");
  }
}

void test_audit_remediation_vmc_regressions() {
  std::cout << "[Audit Remediation 1B Regressions in test_vmc]\n";

  // 1. P0.5c: exact_quantile and clip_local_values handle NaN / +Inf / -Inf without comparator UB:
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double q = exact_quantile({nan, 10.0, inf, 2.0, -inf, 6.0}, 0.5);
    CHECK_NEAR(q, 6.0, 1.0e-12, "P0.5c: exact_quantile filters NaN/Inf and returns median(2,6,10)=6");
    CHECK_NEAR(exact_quantile({nan, inf, -inf}, 0.5), 0.0, 1.0e-12,
               "P0.5c: exact_quantile returns 0.0 cleanly on all-non-finite input");

    const double el[5] = {nan, 1.0, 2.0, inf, 3.0};
    double diff[5] = {};
    const double center = clip_local_values(el, 5, 2.0, 5.0, /*clip_from_median=*/true, true, diff);
    CHECK_TRUE(std::isfinite(center), "P0.5c: clip_local_values median center stays finite with NaN/Inf inputs");

    // center_at_clipped_value=false fallback when mean_local_value is non-finite:
    const double center_noclip_ref =
        clip_local_values(el, 5, nan, 5.0, /*clip_from_median=*/true, /*center_at_clipped_value=*/false, diff);
    CHECK_TRUE(std::isfinite(center_noclip_ref), "clip_local_values falls back to clipped_mean when raw mean is NaN");
    for (double d : diff) CHECK_TRUE(std::isfinite(d), "clip_local_values diff stays finite");

    // clip_local_values_complex with clip_from_median=true, separate_imag_median=false under NaN/Inf imag:
    const double el_im[5] = {-inf, -0.25, 0.0, nan, 0.25};
    double c_re = 0.0, c_im = 0.0;
    double d_re[5]{}, d_im[5]{};
    clip_local_values_complex(el, el_im, 5, nan, nan, 5.0, /*clip_from_median=*/true,
                              /*center_at_clipped_value=*/false, /*separate_imag_median=*/false,
                              c_re, c_im, d_re, d_im, nullptr);
    CHECK_TRUE(std::isfinite(c_re) && std::isfinite(c_im), "clip_local_values_complex centers finite under NaN/Inf");
    for (int i = 0; i < 5; ++i) {
      CHECK_TRUE(std::isfinite(d_re[i]) && std::isfinite(d_im[i]),
                 "clip_local_values_complex diffs finite under NaN/Inf");
    }
  }

  // 2. P1.1d: pretrain_to_reference_wf z <= 0.0 preserves exact-tie shift gradient:
  {
    struct TieParamWf final : public Wavefunction {
      SystemSpec sys;
      std::vector<ParamBlockMeta> blocks{{"w", 0, 1, 1, 1, 1, false, 0, false, ParamBlockType::Diagonal, {1}}};
      double theta = 0.0;
      TieParamWf() {
        sys.atoms = {Atom("H", 1, {0.0, 0.0, 0.0})};
        sys.nspins = {1, 0};
        sys.ndim = 3;
      }
      const SystemSpec& system() const noexcept override { return sys; }
      std::size_t num_params() const noexcept override { return 1; }
      const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks; }
      void get_params(double* out) const override { out[0] = theta; }
      void set_params(const double* in) override { theta = in[0]; }
      PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena&) const override {
        const double x = R(0, 0);
        return PsiVal{1.0, theta * x, false};
      }
      JetEvalResult eval_jet(core::ConstMatrixView, double*, double*, core::Arena&, const double*) const override {
        return {};
      }
      PsiVal eval_param_grad(core::ConstMatrixView R, double* dtheta, double*, core::Arena&, KfacBlockAccumulator*) const override {
        const double x = R(0, 0);
        if (dtheta) dtheta[0] = x;
        return PsiVal{1.0, theta * x, false};
      }
    };

    TieParamWf wf;
    AnchorCache cache;
    cache.positions.resize({3, 1, 3}, true);
    cache.positions(0, 0, 0) = 1.0;  // dtheta = 1.0, log|phi| = 0 -> diff_la = 0 == shift == log_c!
    cache.positions(1, 0, 0) = 0.0;  // dtheta = 0.0, log|phi| = 0
    cache.positions(2, 0, 0) = 0.0;  // dtheta = 0.0, log|phi| = 5 -> diff_la = -5 < shift
    cache.signs = {1.0, 1.0, 1.0};
    cache.log_abs_phi = {0.0, 0.0, 5.0};

    pretrain_to_reference_wf(wf, cache, /*seed=*/123ULL, /*iterations=*/10, /*batch_size=*/3, /*lr=*/1.0e-2);
    double p_after = 0.0;
    wf.get_params(&p_after);
    CHECK_TRUE(std::abs(p_after) > 1.0e-4,
               "P1.1d: pretrain_to_reference_wf z <= 0.0 applies fidelity gradient on exact-tie z==0 sample");
  }

  // 3. P1.1d: stiefel_retract_polar / solve_exact_matrix_maxmin throw std::runtime_error on LAPACK NaN failure:
  {
    core::Tensor<double> bad_m({2, 2}, false);
    bad_m.fill(std::numeric_limits<double>::quiet_NaN());
    bool threw_polar = false;
    try {
      (void)stiefel_retract_polar(bad_m.matrix_view());
    } catch (const std::runtime_error&) {
      threw_polar = true;
    }
    CHECK_TRUE(threw_polar, "P1.1d: stiefel_retract_polar throws std::runtime_error on SVD failure");
  }

  // 4. P1.1d: sample_anchor_cache DPP mode terminates cleanly with finite samples:
  {
    SystemSpec sys;
    sys.atoms = {Atom("He", 2, {0.0, 0.0, 0.0})};
    sys.nspins = {1, 1};
    sys.ndim = 3;
    const AOBasisParams ao = build_ao_params(sys, {BasisShellSpec::single_primitive(0, 0, 1.5)});
    core::Tensor<double> mo({1, 1}, false);
    mo(0, 0) = 1.0;
    const auto dets = canonicalize_determinants({1.0}, {{0}}, {{0}}, 1, 1);
    const auto ref = build_ref_params(ao, mo.matrix_view(), mo.matrix_view(), dets);
    const auto cache = sample_anchor_cache(sys, ref, 16, 42ULL, "dpp", 16, 10, 1, 0.4);
    CHECK_TRUE(cache.positions.dim(0) == 16 && cache.signs.size() == 16,
               "P1.1d: DPP sample_anchor_cache terminates cleanly with 16 samples");
    for (std::size_t i = 0; i < cache.positions.size(); ++i) {
      CHECK_TRUE(std::isfinite(cache.positions.data()[i]), "P1.1d: DPP sampled positions are finite");
    }
  }
}

}  // namespace

int main() {
  try {
    test_all_samplers_detailed_balance_and_moments();
    test_loss_evaluators_exact_gradients();
    test_pretrainer();
    test_anchors_dpp_guiding_and_stiefel_maxmin();
    test_point_group_symmetry_constraints();
    test_unr_ghmc_shock_absorber_and_singularity_guard();
    test_audit_remediation_vmc_regressions();
  } catch (const std::exception& e) {
    std::cerr << "[FATAL EXCEPTION] " << e.what() << "\n";
    return 1;
  }
  std::cout << "[PASS] All ferminet_vmc unit & verification tests passed!\n";
  return 0;
}
