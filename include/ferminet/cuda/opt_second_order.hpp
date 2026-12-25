#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda::opt {

// =============================================================================
// Decoupled Device Evaluation Callbacks (Zero Circular Dependency on `net`/`ham`)
// =============================================================================

/// Batched forward `log|Psi|` evaluation on fixed walkers (`B` walkers) at `num_pts` candidate
/// parameter vectors `d_params_list[0..num_pts-1]` -> `d_log_abs_list[0..num_pts-1]`.
template <typename T>
using SecondOrderLogPsiMultiFn = GpuLogPsiMultiParamsFn<T>;

/// Batched local-energy evaluation on fixed walkers (`B` walkers) at `num_pts` candidate parameter
/// vectors `d_params_list[0..num_pts-1]` -> `d_E_L_list[0..num_pts-1]` (using the step's exact
/// common RNG seed so nonlocal ECP / penalty evaluations stay 100% correlated).
template <typename T>
using SecondOrderEnergyMultiFn = GpuLogPsiMultiParamsFn<T>;

/// Optional exact centered weighted tangent projection `Y [B, k] = O_bar * V^T` from an already
/// materialized score matrix (`d_V_k_x_p` is `[k, P]` row-major; `d_Y_b_x_k` is `[B, k]` row-major).
/// When empty, SLM falls back to 2-point centered FD of `log|Psi|` (zero `[B, P]` VRAM!).
template <typename T>
using SecondOrderApplyOBarBasisFn =
    std::function<void(CudaContext& ctx, ConstDeviceMatrixView<T> d_V_k_x_p, DeviceMatrixView<T> d_Y_b_x_k)>;

// =============================================================================
// Diagnostics & Persistent State Structs
// =============================================================================

struct CorrelatedCandidateEval {
  bool survived_stage1 = false;
  bool valid_stage2 = false;
  double ess = 0.0;                   ///< Normalized ESS = 1 / (B * sum_b w_b^2) in [1/B, 1]
  double ess_rel = 0.0;               ///< Relative ESS = min(1, ess / ess_base) in [0, 1]
  double delta_E = 0.0;               ///< Paired zero-variance correlated energy difference
  double se = 0.0;                    ///< Paired delta-method standard error of `delta_E`
  double ucb = 0.0;                   ///< Conservative score `delta_E + kappa * se`
  double rho = 0.0;                   ///< Gain ratio `(-delta_E) / (-pred_dE_lin)`
  double direct_reweighted_dE = 0.0;  ///< Direct `sum w_b E_b^(m) - sum p_b E_b` cross-check
};

struct CorrelatedBatchSummary {
  std::vector<CorrelatedCandidateEval> evals;
  std::size_t log_psi_evals = 0;
  std::size_t energy_evals = 0;
};

struct TangentOrthonormResult {
  std::size_t k_in = 0;
  std::size_t k_eff = 0;
  std::vector<double> Y_hat;            ///< `[B * k_eff]` row-major (`Y_hat^T Y_hat = I`, `sqrt(p)^T Y_hat = 0`)
  std::vector<double> T_orth;           ///< `[k_in * k_eff]` row-major (`V_hat = T_orth^T * V`)
  std::vector<double> singular_values;  ///< `[k_in]` descending singular values of centered `Y`
  double max_orth_err = 0.0;            ///< `max_{a,b} |(Y_hat^T Y_hat)_{ab} - delta_{ab}|`
};

struct SlmSubspaceSolveOut {
  bool valid = false;
  bool used_sym_fallback = false;
  double delta_eig = 0.0;
  double c0_overlap = 0.0;
  double raw_alpha_norm = 0.0;
  double eff_alpha_norm = 0.0;
  std::vector<double> alpha_eff;  ///< `[k_eff]` rescaled & capped subspace coefficients
};

struct CsTrDecision {
  bool accepted = false;
  int winner_idx = -1;  ///< `0` (aggressive), `1` (current), `2` (conservative), `-1` (rejected)
  double new_nc = 0.0;
  double new_lambda = 0.0;
  CorrelatedBatchSummary cs{};
};

struct SlmStepDecision {
  bool accepted = false;
  int winner_idx = -1;  ///< `0` (0.1*a_t), `1` (a_t), `2` (10*a_t), `-1` (fallback)
  std::size_t k_in = 0;
  std::size_t k_eff = 0;
  double max_orth_err = 0.0;
  double a_diag_used = 0.0;
  double new_a_diag = 0.0;
  double alpha_norm = 0.0;
  double delta_eig = 0.0;
  bool used_sym_fallback = false;
  std::vector<double> dH0;  ///< `[(k_eff+1)*(k_eff+1)]` unshifted strong-ZV Hamiltonian
  CorrelatedBatchSummary cs{};
};

struct SecondOrderState {
  bool initialized = false;

  // CS-LM-TR dynamic trust-region state:
  double nc_dyn = 1.0e-3;
  double lambda_dyn = 1.0e-3;
  std::int64_t cs_steps = 0;
  std::int64_t cs_accepts = 0;
  std::int64_t cs_rejects = 0;
  double last_cs_dE = 0.0;
  double last_cs_se = 0.0;
  double last_cs_ess = 1.0;
  double last_cs_rho = 0.0;
  int last_cs_winner = -1;

  // SLM dynamic diagonal-shift state:
  double slm_a_diag = 0.1;
  std::int64_t slm_steps = 0;
  std::int64_t slm_accepts = 0;
  std::int64_t slm_fallbacks = 0;
  double last_slm_dE = 0.0;
  double last_slm_se = 0.0;
  double last_slm_ess = 1.0;
  int last_slm_eff_dim = 0;
};

// =============================================================================
// Pure FP64 Math Helpers (Directly Unit-Testable)
// =============================================================================

/// Stage 1 importance-reweighting screen on host FP64 vectors: computes stabilized softmax weights
/// `w_b \propto p_b exp(2 (log_psi_cand_b - log_psi_0_b))` and `ESS = 1 / (B * sum_b w_b^2)`.
bool compute_correlated_stage1_host(std::size_t B,
                                    const double* log_psi_0,
                                    const double* log_psi_cand,
                                    const double* p_base,
                                    double ess_min,
                                    std::vector<double>& w_out,
                                    double& ess_out);

/// Stage 2 paired zero-variance correlated energy difference & delta-method standard error.
bool compute_correlated_stage2_host(std::size_t B,
                                    const double* E_L_0,
                                    const double* E_L_cand,
                                    const double* p_base,
                                    const double* w_cand,
                                    double pred_dE_lin,
                                    double ucb_kappa,
                                    CorrelatedCandidateEval& eval_inout);

/// Thin FP64 SVD orthonormalization of centered weighted tangent columns `Y [B, k]` so that
/// `Y_hat = Y * T_orth` satisfies `Y_hat^T Y_hat = I_{k'}` and `sqrt(p)^T Y_hat = 0` identically.
TangentOrthonormResult orthonormalize_tangent_basis_svd(std::size_t B,
                                                        std::size_t k,
                                                        const double* Y_b_x_k_rowmajor,
                                                        const double* p_base,
                                                        double svd_tol);

/// Assemble the exact strong-zero-variance non-symmetric shifted Hamiltonian `dH0 [(k'+1) x (k'+1)]`
/// (with `a_diag = 0`) using optional robust MAD outlier clipping on `E_L_0` and `dE_L_dot`.
std::vector<double> assemble_slm_hamiltonian_host(std::size_t B,
                                                  std::size_t k_eff,
                                                  const double* p_base,
                                                  const double* Y_hat_b_x_keff,
                                                  const double* E_L_0,
                                                  const double* dE_L_dot_keff_x_b,
                                                  double mad_clip);

/// Solve `(k'+1) x (k'+1)` real non-symmetric eigenproblem `(dH0 + a_diag * diag(0,1..1)) c = dE c`
/// via Fortran LAPACK `dgeev_` (with `0.5*(dH + dH^T)` + `dsyevd_` fallback if complex / low overlap),
/// then apply Toulouse-Umrigar nonlinear rescaling (`xi`) and Fubini-Study radius cap (`r_max`).
SlmSubspaceSolveOut solve_slm_eigenproblem_host(std::size_t k_eff,
                                                const double* dH0_rowmajor,
                                                double a_diag,
                                                double xi,
                                                double r_max);

// =============================================================================
// GPU Correlated Sampling Evaluator & Unified Second-Order Controller
// =============================================================================

/// Two-stage GPU correlated-sampling evaluation across `M` candidate parameter steps `d_deltas[0..M-1]`:
///   - Stage 1: cheap forward `log|Psi|` ESS screen (prunes candidates with `ESS < ess_min` BEFORE `E_L`!)
///   - Stage 2: paired zero-variance correlated energy difference on surviving candidates only!
template <typename T>
CorrelatedBatchSummary evaluate_correlated_candidates_gpu(CudaContext& ctx,
                                                          std::size_t B,
                                                          std::size_t P,
                                                          const T* d_params,
                                                          const T* d_log_abs_0,
                                                          const T* d_E_L_0,
                                                          const T* d_walker_weights,
                                                          std::size_t num_candidates,
                                                          const T* const* d_deltas,
                                                          const double* pred_dE_lin,
                                                          const std::uint8_t* valid_mask,
                                                          double ess_min,
                                                          double ucb_kappa,
                                                          const SecondOrderLogPsiMultiFn<T>& log_psi_multi_fn,
                                                          const SecondOrderEnergyMultiFn<T>& energy_multi_fn);

/// Stateful GPU controller for #6 CS-LM-TR and #5 Subspace-Projected Linear Method (SLM),
/// compatible with both `GpuSpringOptimizer<T>` and `GpuEkSpringOptimizer<T>`.
template <typename T>
class GpuSecondOrderController {
 public:
  explicit GpuSecondOrderController(ferminet::opt::SecondOrderConfig cfg = {});

  void initialize(double base_nc, double base_damping) noexcept;
  void reset_dynamic_state(double base_nc, double base_damping) noexcept;

  const ferminet::opt::SecondOrderConfig& config() const noexcept { return cfg_; }
  const SecondOrderState& state() const noexcept { return state_; }
  void set_state(const SecondOrderState& st) noexcept { state_ = st; }

  bool cs_tr_enabled() const noexcept { return cfg_.cs_tr; }
  bool slm_enabled() const noexcept { return cfg_.slm; }
  bool any_enabled() const noexcept { return cfg_.any_enabled(); }

  bool should_run_cs_tr(std::int64_t step) const noexcept;
  bool should_run_slm(std::int64_t step) const noexcept;

  /// Current adapted `(lambda_dyn, nc_dyn)` (valid when `cs_tr` is enabled and initialized).
  double current_nc(double fallback_nc) const noexcept {
    return (cfg_.cs_tr && state_.initialized) ? state_.nc_dyn : fallback_nc;
  }
  double current_lambda(double fallback_lambda) const noexcept {
    return (cfg_.cs_tr && state_.initialized) ? state_.lambda_dyn : fallback_lambda;
  }

  /// Build the 3 CS-LM-TR candidate specs: index 0 = aggressive, 1 = current, 2 = conservative.
  std::vector<SecondOrderCandidateSpec> build_cs_tr_specs(double base_lambda,
                                                          double base_nc,
                                                          bool force_scale_mode = false) const;

  /// Build the multi-damping SLM basis specs (pure `mu = 0` solves) + optional base fallback step
  /// at the final index.
  std::vector<SecondOrderCandidateSpec> build_slm_basis_specs(double ref_lambda,
                                                              double ref_nc,
                                                              bool include_base_fallback = true) const;

  /// Evaluate 3 CS-LM-TR candidates via 2-stage correlated sampling, select UCB winner, check
  /// conservative acceptance `dE < 0.5 * SE`, and adapt `(nc_dyn, lambda_dyn)`!
  CsTrDecision evaluate_and_decide_cs_tr(CudaContext& ctx,
                                         std::size_t B,
                                         std::size_t P,
                                         const T* d_params,
                                         const T* d_log_abs_0,
                                         const T* d_E_L_0,
                                         const T* d_walker_weights,
                                         const T* const* d_deltas,
                                         const std::vector<SecondOrderCandidateOut>& cand_outs,
                                         const SecondOrderLogPsiMultiFn<T>& log_psi_multi_fn,
                                         const SecondOrderEnergyMultiFn<T>& energy_multi_fn);

  /// Execute a full Subspace-Projected Linear Method (SLM) step from `d_basis_vecs` (up to `slm_dim`),
  /// orthonormalizing `S_sub = I`, assembling exact strong-ZV `dH`, testing 3 shifts via correlated
  /// sampling, and writing the winning step into `d_slm_delta_out` (`[P]`) on acceptance!
  SlmStepDecision run_slm_step(CudaContext& ctx,
                               std::size_t B,
                               std::size_t P,
                               const T* d_params,
                               const T* d_log_abs_0,
                               const T* d_E_L_0,
                               const T* d_walker_weights,
                               const std::vector<const T*>& d_basis_vecs,
                               const SecondOrderLogPsiMultiFn<T>& log_psi_multi_fn,
                               const SecondOrderEnergyMultiFn<T>& energy_multi_fn,
                               const SecondOrderApplyOBarBasisFn<T>& exact_o_bar_basis_fn,
                               T* d_slm_delta_out);

 private:
  ferminet::opt::SecondOrderConfig cfg_;
  SecondOrderState state_{};
};

}  // namespace ferminet::cuda::opt
