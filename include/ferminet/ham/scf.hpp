#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/ham/gto.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::ham {

/// Hartree-Fock / Post-HF (CISD/CAS) molecular orbital & determinant configuration (`ferminet/utils/scf.py`).
struct ScfSpec {
  SystemSpec system{};
  AOBasis basis{};
  bool restricted = true;
  core::Tensor<double> mo_coeff_alpha;  ///< `[N_AO, N_MO_a]` (`phi_j = sum_mu chi_mu * C_{mu, j}`)
  core::Tensor<double> mo_coeff_beta;   ///< `[N_AO, N_MO_b]` (optional if `restricted == true`)

  /// Multi-determinant configuration (`K >= 1`, `S >= 1` states):
  ///   - `occ_alpha`: `[K, N_alpha]` (if empty, defaults to ground-state `[1, N_alpha] = {0..N_alpha-1}`)
  ///   - `occ_beta`:  `[K, N_beta]`  (if empty, defaults to ground-state `[1, N_beta] = {0..N_beta-1}`)
  ///   - `ci_weights`: `[S, K]` or `[K]` (if empty, defaults to `[1, 1] = {1.0}`)
  std::size_t num_dets = 1;
  std::size_t num_states = 1;
  std::vector<int> occ_alpha;
  std::vector<int> occ_beta;
  std::vector<double> ci_weights;
};

/// Generate spin-preserving single/double excited orbital occupation lists (`ordered` by MO energy
/// sum or `random` spin-preserving excitations, matching `ferminet/utils/scf.py` §5.3).
void generate_scf_excitations(int n_alpha,
                              int n_beta,
                              int n_mo_alpha,
                              int n_mo_beta,
                              const std::vector<double>& mo_energy_alpha,
                              const std::vector<double>& mo_energy_beta,
                              std::size_t max_dets,
                              bool ordered,
                              core::PCG64& rng,
                              std::vector<int>& occ_alpha_out,
                              std::vector<int>& occ_beta_out);

/// Mapping from a multi-state SCF/CISD `ScfSpec` onto `(S, kdet_per_state)` neural orbital targets.
/// When `multi_det_per_state == true` (true multi-det CISD/CASCI with `net_dets >= 2`), each neural
/// determinant slot `k` of state `s` matches determinant `det_indices[s * kdet_per_state + k]` scaled
/// by `orb_scales[...]` with column-0 sign `col0_signs[...]` so `sum_k det(A_{s,k}) ~ sum_m c_{s,m} D_m`.
/// Otherwise (`kdet_per_state == 1`), each state `s` maps to a distinct dominant determinant
/// `det_indices[s]` with `orb_scales = 1.0`, `col0_signs = +1.0`.
struct MultiStatePretrainPlan {
  std::size_t num_states = 1;
  std::size_t kdet_per_state = 1;
  std::vector<std::size_t> det_indices;  ///< `[num_states * kdet_per_state]`
  std::vector<double> orb_scales;        ///< `[num_states * kdet_per_state]`
  std::vector<double> col0_signs;        ///< `[num_states * kdet_per_state]`
  bool multi_det_per_state = false;
};

/// Construct a linearly independent per-state (or per-state multi-det CISD) orbital pretraining plan.
MultiStatePretrainPlan build_multistate_pretrain_plan(const ScfSpec& spec,
                                                      std::size_t target_states,
                                                      std::size_t net_dets,
                                                      bool allow_multidet_per_state);

/// Ensure `spec` has multi-state determinants for `target_states >= 2`:
/// - If `spec.num_dets >= target_states`: preserves user determinants and promotes `num_states = target_states`
///   with diagonal identity CI weights if `spec.num_states < target_states`.
/// - If `spec.num_dets < target_states`: expands via ordered spin-preserving single/double excitations
///   from `mo_coeff_{alpha,beta}` (using `mo_energy_{alpha,beta}` if non-empty).
ScfSpec prepare_multistate_scf_spec(ScfSpec spec,
                                    std::size_t target_states,
                                    const std::vector<double>& mo_energy_alpha = {},
                                    const std::vector<double>& mo_energy_beta = {},
                                    std::uint64_t seed = 42);

/// Incremental single-electron Sherman-Morrison state for `ScfWavefunction` (`O(K * N_s)` ratios!).
class ScfSingleElectronState final : public SingleElectronState {
 public:
  std::vector<core::Tensor<double>> inv_alpha;  ///< `K` matrices of shape `[N_alpha, N_alpha]`
  std::vector<core::Tensor<double>> inv_beta;   ///< `K` matrices of shape `[N_beta, N_beta]`
  std::vector<double> sign_alpha;               ///< `[K]`
  std::vector<double> logabs_alpha;             ///< `[K]`
  std::vector<double> sign_beta;                ///< `[K]`
  std::vector<double> logabs_beta;              ///< `[K]`
};

/// Analytical Hartree-Fock / Multi-Determinant GTO `Wavefunction` implementation:
///   1. Evaluates MO matrices `[N_alpha, N_alpha]` & `[N_beta, N_beta]` for supervised pretraining,
///   2. Implements exact `eval_log_psi`, `eval_jet` (both Euclidean & 1-pass Cholesky `metric_chol_LT`),
///      and multi-state `eval_states_log_psi` / `eval_states_jet`,
///   3. Implements `O(K * N_s)` Sherman-Morrison `ratios_single_electron_batch` for fast ECP & MCMC!
class ScfWavefunction final : public Wavefunction {
 public:
  explicit ScfWavefunction(ScfSpec spec);

  const SystemSpec& system() const noexcept override { return spec_.system; }
  std::size_t num_states() const noexcept override { return spec_.num_states; }
  bool is_complex() const noexcept override { return false; }
  std::size_t num_params() const noexcept override { return 0; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return empty_blocks_; }
  void get_params(double* /*out*/) const override {}
  void set_params(const double* /*in*/) override {}

  const AOBasis& basis() const noexcept { return spec_.basis; }
  const ScfSpec& spec() const noexcept { return spec_; }
  std::size_t num_dets() const noexcept { return spec_.num_dets; }

  /// Evaluate molecular orbitals `[N_pts, N_MO]` for spin channel `spin` (`0 = alpha`, `1 = beta`).
  void eval_mos(core::ConstMatrixView R_pts_x_3,
                int spin,
                core::MatrixView<double> mos_out,
                core::Arena& arena) const;

  /// Evaluate `K` occupied Slater matrices `det_alpha[k]` (`[N_alpha, N_alpha]`) and `det_beta[k]`
  /// (`[N_beta, N_beta]`) for supervised neural-network pretraining (`scf_eval_orbitals` in Python).
  void eval_slater_matrices(core::ConstMatrixView R,
                            core::MatrixView<double>* det_alpha_k_out,
                            core::MatrixView<double>* det_beta_k_out,
                            core::Arena& arena) const;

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

  bool supports_single_electron() const noexcept override { return spec_.num_states == 1; }

  std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R,
                                                            core::Arena& arena) const override;

  PsiVal ratio_single_electron(const SingleElectronState& state,
                               std::size_t elec_idx,
                               const double* new_pos,
                               core::Arena& arena) const override;

  void ratios_single_electron_batch(const SingleElectronState& state,
                                    std::size_t elec_idx,
                                    core::ConstMatrixView new_positions,
                                    PsiVal* ratios_out,
                                    core::Arena& arena) const override;

  void accept_single_electron(SingleElectronState& state,
                              std::size_t elec_idx,
                              const double* new_pos,
                              core::Arena& arena) const override;

 private:
  core::ConstMatrixView mo_coeff_for_spin(int spin) const noexcept {
    if (spin == 0 || spec_.restricted || spec_.mo_coeff_beta.empty()) {
      return spec_.mo_coeff_alpha.matrix_view();
    }
    return spec_.mo_coeff_beta.matrix_view();
  }

  PsiVal combine_ci_dets(std::size_t state_idx,
                         const double* det_signs,
                         const double* det_logabs) const noexcept;

  ScfSpec spec_;
  std::vector<ParamBlockMeta> empty_blocks_;
};

}  // namespace ferminet::ham
