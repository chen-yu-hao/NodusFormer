#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

using Mat3 = std::array<double, 9>;  ///< Row-major 3x3 orthogonal matrix

enum class SymmetryOpKind {
  kInvolution,
  kRotation,
  kClassSum,
  kRandomSO3,
};

/// Specification of a Hermitian symmetry class-sum operator constraint (`ferminet/symmetry.py`).
struct SymmetryOp {
  std::string name;
  SymmetryOpKind kind = SymmetryOpKind::kInvolution;
  double target = 1.0;
  double weight = 1.0;
  std::vector<Mat3> matrices;
};

/// Linear symmetry projection term `(g_m, c_m)` in `Psi_proj(R) = sum_m c_m Psi(g_m R)`.
struct SymmetryTerm {
  Mat3 matrix{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double coeff = 1.0;
};

// -----------------------------------------------------------------------------
// 3x3 Orthogonal Group Builders & Frame Verification
// -----------------------------------------------------------------------------

Mat3 identity_matrix_3x3() noexcept;
Mat3 mirror_matrix(int axis);
Mat3 inversion_matrix() noexcept;
Mat3 rotation_matrix(int axis, double angle);
Mat3 rotation_matrix_vec(const std::array<double, 3>& axis_vec, double angle);

/// Haar-uniform random proper rotation matrix `Q in SO(3)` via normalized 4D Gaussian quaternion
/// (matching `ferminet/symmetry.py:random_so3_matrix`).
Mat3 random_so3_matrix(core::PCG64& rng) noexcept;

SymmetryOp make_mirror_op(int axis, double target, double weight = 1.0, std::string name = "");
SymmetryOp make_inversion_op(double target, double weight = 1.0, std::string name = "inv");
SymmetryOp make_rotation_op(int axis,
                            double angle,
                            double target,
                            double weight = 1.0,
                            std::string name = "");
SymmetryOp make_rotation_op_vec(const std::array<double, 3>& axis_vec,
                                double angle,
                                double target,
                                double weight = 1.0,
                                std::string name = "");
SymmetryOp make_class_sum_op(const std::vector<Mat3>& matrices,
                             double target,
                             double weight = 1.0,
                             std::string name = "class_sum");
SymmetryOp make_random_so3_op(double weight = 1.0, std::string name = "so3_s");

/// Expand `(K_C - lambda)^2 = c0 * I + sum_m alpha_m * U(g_m)` with duplicate-matrix merging.
std::pair<double, std::vector<SymmetryTerm>> expand_squared_class_op(const SymmetryOp& op,
                                                                     double tol = 1e-6);

/// Complete `D_{6h}` symmetry constraints for planar molecules (e.g. Benzene) in the xy plane.
/// Supports all 12 irreps (`A1g..E2u`, with optional spin prefix like `"1A2u"`, `"3E1u"`).
std::vector<SymmetryOp> benzene_d6h_ops(const std::string& irrep,
                                        char primary_axis = 'y',
                                        int component = 0,
                                        bool include_inversion = false,
                                        bool use_c3_only = true,
                                        double weight = 1.0);

/// 3-point `C_3` hard projection terms (`sector` in `'A'` or `'E'`).
std::vector<SymmetryTerm> c3_projection_terms(char sector, int axis = 2);

/// 2-point involution hard projection `(I + target * g) / 2` for `g^2 = I`, `target in {-1, +1}`.
std::vector<SymmetryTerm> involution_projection_terms(const Mat3& matrix, double target);

/// Full 24-element `D_{6h}` character projector `(d_Gamma / 24) sum_{g in D6h} chi^Gamma(g) g`.
std::vector<SymmetryTerm> d6h_projection_terms(const std::string& irrep, char primary_axis = 'y');

/// Returns true iff the rigid orthogonal transform `r' = o + M (r - o)` preserves atomic positions & charges.
bool verify_nuclear_symmetry(const SystemSpec& sys,
                             const Mat3& matrix,
                             const std::array<double, 3>& origin = {0.0, 0.0, 0.0},
                             double tol = 1e-4);

/// Apply `r'_e = origin + M * (r_e - origin)` to `[N, 3]` coordinates `R_in -> R_out`.
void transform_positions_3d(core::ConstMatrixView R_in,
                            const Mat3& matrix,
                            const std::array<double, 3>& origin,
                            core::MatrixView<double> R_out) noexcept;

// -----------------------------------------------------------------------------
// Hard Linear Symmetry Projector (`make_projected_network`)
// -----------------------------------------------------------------------------

/// Exact linear point-group symmetry-projected wavefunction:
///   `Psi_proj(R) = sum_m c_m * Psi_inner(g_m R)`
/// Evaluated in log-domain with stop-gradient max-shift and exact cumulant Forward-Laplacian Jet
/// (supporting real & complex inner wavefunctions, multi-state `num_states() >= 1`, and anisotropic
/// Cholesky `metric_chol_LT`!).
class SymmetryProjectedWavefunction final : public Wavefunction {
 public:
  SymmetryProjectedWavefunction(std::shared_ptr<Wavefunction> inner,
                                std::vector<SymmetryTerm> terms,
                                std::array<double, 3> origin = {0.0, 0.0, 0.0});

  const SystemSpec& system() const noexcept override { return inner_->system(); }
  std::size_t num_states() const noexcept override { return inner_->num_states(); }
  bool is_complex() const noexcept override { return inner_->is_complex(); }
  std::size_t num_params() const noexcept override { return inner_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return inner_->param_blocks();
  }

  void get_params(double* out) const override { inner_->get_params(out); }
  void set_params(const double* in) override { inner_->set_params(in); }

  PsiVal eval_log_psi(core::ConstMatrixView R, core::Arena& arena) const override;

  JetEvalResult eval_jet(core::ConstMatrixView R,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* metric_chol_LT = nullptr) const override;

  PsiVal eval_param_grad(core::ConstMatrixView R,
                         double* dtheta_log_abs_out,
                         double* dtheta_phase_out,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc = nullptr) const override;

  void eval_states_log_psi(core::ConstMatrixView R,
                           PsiVal* states_out,
                           core::Arena& arena) const override;

  void eval_states_jet(core::ConstMatrixView R,
                       JetEvalResult* jets_out,
                       core::MatrixView<double> grad_log_abs_s_x_d,
                       core::MatrixView<double> grad_phase_s_x_d,
                       core::Arena& arena,
                       const double* metric_chol_LT = nullptr) const override;

  void eval_states_param_grad(core::ConstMatrixView R,
                              PsiVal* states_out,
                              core::MatrixView<double> dtheta_log_abs_s_x_p,
                              core::MatrixView<double> dtheta_phase_s_x_p,
                              core::Arena& arena,
                              KfacBlockAccumulator* kfac_acc = nullptr) const override;

  const Wavefunction& inner() const noexcept { return *inner_; }
  Wavefunction& inner() noexcept { return *inner_; }
  const std::vector<SymmetryTerm>& terms() const noexcept { return terms_; }
  const std::array<double, 3>& origin() const noexcept { return origin_; }

 private:
  std::shared_ptr<Wavefunction> inner_;
  std::vector<SymmetryTerm> terms_;
  std::vector<bool> is_identity_;
  std::array<double, 3> origin_{0.0, 0.0, 0.0};
};

// -----------------------------------------------------------------------------
// Hermitian PSD Symmetry Penalty & Zero-Variance Diagnostics
// -----------------------------------------------------------------------------

class SymmetryPenaltyEvaluator {
 public:
  SymmetryPenaltyEvaluator(std::vector<SymmetryOp> ops,
                           std::array<double, 3> origin = {0.0, 0.0, 0.0},
                           double log_ratio_clip = 30.0);

  /// Single-state local penalty `sum_i w_i ((K_i - lambda_i)^2 Psi)(R) / Psi(R)`
  /// (returns complex value when `wf.is_complex()`, real part in `.real()` otherwise).
  std::complex<double> eval_single_state(const Wavefunction& wf,
                                         core::ConstMatrixView R,
                                         core::Arena& arena,
                                         core::PCG64* rng = nullptr) const;

  /// Multi-state (`S = wf.num_states()`) `[S, S]` local penalty matrix `Psi_0^{-1} * Acc`
  /// (`R_concat` has shape `[S * N_e, 3]`, `out_re_s_x_s` is `[S, S]`, optional `out_im_s_x_s`).
  void eval_multi_state(const Wavefunction& wf,
                        core::ConstMatrixView R_concat,
                        core::MatrixView<double> out_re_s_x_s,
                        core::MatrixView<double> out_im_s_x_s,
                        core::Arena& arena,
                        core::PCG64* rng = nullptr) const;

  double c0_total() const noexcept { return c0_total_; }
  const std::vector<SymmetryTerm>& unique_terms() const noexcept { return unique_terms_; }
  double so3_weight() const noexcept { return so3_weight_; }
  const std::array<double, 3>& origin() const noexcept { return origin_; }
  double log_ratio_clip() const noexcept { return log_ratio_clip_; }

 private:
  double c0_total_ = 0.0;
  std::vector<SymmetryTerm> unique_terms_;
  double so3_weight_ = 0.0;
  std::array<double, 3> origin_{0.0, 0.0, 0.0};
  double log_ratio_clip_ = 30.0;
};

struct SymmetryOpSummary {
  std::string name;
  double mean = 0.0;
  double target = 0.0;
  double err = 0.0;
  double var = 0.0;
};

struct SymmetryStatsReport {
  double max_err = 0.0;
  double max_var = 0.0;
  bool passed = true;
  std::vector<SymmetryOpSummary> ops;
};

class SymmetryObservableEvaluator {
 public:
  SymmetryObservableEvaluator(std::vector<SymmetryOp> ops,
                              std::array<double, 3> origin = {0.0, 0.0, 0.0},
                              double log_ratio_clip = 30.0);

  std::size_t num_static_ops() const noexcept { return static_ops_.size(); }
  const std::vector<SymmetryOp>& static_ops() const noexcept { return static_ops_; }
  const std::vector<Mat3>& unique_mats() const noexcept { return unique_mats_; }
  const std::vector<std::vector<std::size_t>>& op_mat_indices() const noexcept {
    return op_mat_indices_;
  }
  const std::array<double, 3>& origin() const noexcept { return origin_; }
  double log_ratio_clip() const noexcept { return log_ratio_clip_; }

  /// Evaluate `[num_static_ops(), 2]` matrix of `[Re(k_i), |k_i|^2]` for one walker `R`.
  void eval_walker(const Wavefunction& wf,
                   core::ConstMatrixView R,
                   core::MatrixView<double> k_and_k2_out,
                   core::Arena& arena) const;

  SymmetryStatsReport summarize(core::ConstMatrixView mean_k_and_k2,
                                double err_tol = 0.01,
                                double var_tol = 0.01) const;

 private:
  std::vector<SymmetryOp> static_ops_;
  std::vector<Mat3> unique_mats_;
  std::vector<std::vector<std::size_t>> op_mat_indices_;
  std::array<double, 3> origin_{0.0, 0.0, 0.0};
  double log_ratio_clip_ = 30.0;
};

// -----------------------------------------------------------------------------
// Excited-State Multi-State Wrappers (`networks.py`: `make_state_matrix`,
// `make_state_trace`, `make_total_ansatz`)
// -----------------------------------------------------------------------------

/// Evaluate the `[S, S]` matrix `M(j, i) = Psi_i(R^{(j)})` where `R_concat` stacks `S` electron
/// configurations `[S * N_e, ndim]` (`j = 0..S-1` indexes configuration row, `i = 0..S-1` indexes state col,
/// matching `jax.vmap(signed_network)` in `networks.py:make_state_matrix`).
void eval_state_matrix(const Wavefunction& inner,
                       core::ConstMatrixView R_concat,
                       core::MatrixView<double> sign_or_phase_s_x_s,
                       core::MatrixView<double> log_abs_s_x_s,
                       core::Arena& arena);

/// `make_state_trace`: diagonal trace `sum_{j=0}^{S-1} ln|Psi_j(R^{(j)})|` over `S` configurations
/// (`num_states() == 1` scalar output over `S * N_e` coordinates, used for excited-state MCMC sampling).
class StateTraceWavefunction final : public Wavefunction {
 public:
  explicit StateTraceWavefunction(std::shared_ptr<Wavefunction> inner);

  const SystemSpec& system() const noexcept override { return meta_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return inner_->is_complex(); }
  std::size_t num_params() const noexcept override { return inner_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return inner_->param_blocks();
  }

  void get_params(double* out) const override { inner_->get_params(out); }
  void set_params(const double* in) override { inner_->set_params(in); }

  PsiVal eval_log_psi(core::ConstMatrixView R_concat, core::Arena& arena) const override;

  JetEvalResult eval_jet(core::ConstMatrixView R_concat,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* metric_chol_LT = nullptr) const override;

  PsiVal eval_param_grad(core::ConstMatrixView R_concat,
                         double* dtheta_log_abs_out,
                         double* dtheta_phase_out,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc = nullptr) const override;

  std::size_t num_excited_states() const noexcept { return n_states_; }
  const Wavefunction& inner() const noexcept { return *inner_; }

 private:
  std::shared_ptr<Wavefunction> inner_;
  std::size_t n_states_ = 1;
  SystemSpec meta_sys_;
};

/// `make_total_ansatz`: meta-Slater determinant `det_{j, i}[Psi_i(R^{(j)})]` over `S` configurations
/// (`Pfau et al. 2024` natural-excited-states VMC ansatz), supporting real & complex modes,
/// exact Forward-Laplacian `eval_jet` (Euclidean & `metric_chol_LT`), and exact `eval_param_grad`.
class TotalAnsatzWavefunction final : public Wavefunction {
 public:
  explicit TotalAnsatzWavefunction(std::shared_ptr<Wavefunction> inner);

  const SystemSpec& system() const noexcept override { return meta_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return inner_->is_complex(); }
  std::size_t num_params() const noexcept override { return inner_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return inner_->param_blocks();
  }

  void get_params(double* out) const override { inner_->get_params(out); }
  void set_params(const double* in) override { inner_->set_params(in); }

  PsiVal eval_log_psi(core::ConstMatrixView R_concat, core::Arena& arena) const override;

  JetEvalResult eval_jet(core::ConstMatrixView R_concat,
                         double* grad_log_abs_out,
                         double* grad_phase_out,
                         core::Arena& arena,
                         const double* metric_chol_LT = nullptr) const override;

  PsiVal eval_param_grad(core::ConstMatrixView R_concat,
                         double* dtheta_log_abs_out,
                         double* dtheta_phase_out,
                         core::Arena& arena,
                         KfacBlockAccumulator* kfac_acc = nullptr) const override;

  std::size_t num_excited_states() const noexcept { return n_states_; }
  const Wavefunction& inner() const noexcept { return *inner_; }

 private:
  std::shared_ptr<Wavefunction> inner_;
  std::size_t n_states_ = 1;
  SystemSpec meta_sys_;
};

}  // namespace ferminet::net
