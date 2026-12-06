#pragma once

#include <cstddef>
#include <functional>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

struct LinearHeadMeta {
  std::size_t n_elec_ch = 0;
  std::size_t row_offset = 0;
  std::size_t in_dim = 0;
  std::size_t out_dim = 0;     ///< `D_lin_c = (complex ? 2 : 1) * K_tot * N_col_c`
  std::size_t m_orb = 0;       ///< `K_tot * N_col_c`
  std::size_t n_col = 0;       ///< `N_e` if `full_det` else `n_c`
  bool has_bias = false;
  std::size_t off_b = 0;
  std::size_t off_w = 0;
  std::size_t blk_idx = 0;
};

struct OrbitalDetSpec {
  std::size_t nelec = 0;
  std::size_t n_alpha = 0;
  std::size_t n_beta = 0;
  std::size_t determinants = 16;
  std::size_t num_states = 1;  ///< `max(options.states, 1)`
  std::size_t k_tot = 16;      ///< `num_states * determinants`
  std::size_t d_orb_in = 0;
  bool full_det = true;
  bool bias_orbitals = false;
  bool complex_output = false;

  std::vector<std::size_t> active_spin_counts;
  std::vector<std::size_t> active_spin_offsets;
  std::vector<LinearHeadMeta> heads;

  /// Append `orbital/{c}/{b, w}` blocks at the END of `theta` (matching JAX alphabetical PyTree order:
  /// `envelope` -> `jastrow` -> `layers` -> `orbital`).
  void append_orbital_params(std::size_t& cur_offset,
                             std::vector<ParamBlockMeta>& blocks,
                             std::vector<double>& init_theta,
                             core::PCG64& rng);
};

OrbitalDetSpec make_orbital_det_spec(const SystemSpec& sys,
                                     std::size_t d_orb_in,
                                     std::size_t determinants,
                                     std::size_t states,
                                     bool full_det,
                                     bool bias_orbitals,
                                     bool complex_output);

/// Evaluate exact JAX `network.orbitals(params, pos, spins, atoms, charges)` matrices (including
/// `exp(J / N_e)` Jastrow scaling) for pretraining & golden verification:
///   - `full_det == true`: 1 tensor of shape `[K_tot, N_e, N_e]` (real) or `[K_tot, N_e, N_e, 2]` (complex)
///   - `full_det == false`: `C_spin` tensors of shape `[K_tot, n_c, n_c]` (or `[..., 2]` if complex).
std::vector<core::Tensor<double>> eval_orbital_matrices(const OrbitalDetSpec& orb_spec,
                                                        const EnvelopeSpec& env_spec,
                                                        const JastrowSpec& jas_spec,
                                                        const double* theta,
                                                        core::ConstMatrixView h_to_orb,
                                                        const RawCoordFeatures& raw,
                                                        core::Arena& arena);

/// Forward orbitals (`orbitals_out`, same layout as `eval_orbital_matrices`) + reverse-mode VJP:
/// invokes `make_cotangent(orbitals_out, cot)` (`cot` pre-allocated & zeroed to match `orbitals_out`),
/// accumulates `dL / dtheta` into `dtheta_acc` (`+=`), and writes `dL / dh_to_orb` into `dh_to_orb_out`.
void eval_orbital_matrices_vjp(
    const OrbitalDetSpec& orb_spec,
    const EnvelopeSpec& env_spec,
    const JastrowSpec& jas_spec,
    const double* theta,
    core::ConstMatrixView h_to_orb,
    const RawCoordFeatures& raw,
    std::vector<core::Tensor<double>>& orbitals_out,
    const std::function<void(const std::vector<core::Tensor<double>>&,
                             std::vector<core::Tensor<double>>&)>& make_cotangent,
    core::MatrixView<double> dh_to_orb_out,
    double* dtheta_acc,
    core::Arena& arena);

/// Evaluate primal `PsiVal` for all `s = 0 .. num_states - 1` from `h_to_orb` (`[N_e, d_orb_in]`).
void eval_states_from_features_primal(const OrbitalDetSpec& orb_spec,
                                      const EnvelopeSpec& env_spec,
                                      const JastrowSpec& jas_spec,
                                      const double* theta,
                                      const double* state_scale,
                                      core::ConstMatrixView h_to_orb,
                                      const RawCoordFeatures& raw,
                                      PsiVal* states_out,
                                      core::Arena& arena);

/// Evaluate Jastrow-free primal `(denom_sign_or_phase, denom_log)` for all `s = 0 .. num_states - 1`
/// using precomputed `env_base` (`PRE_ORBITAL`: 1 matrix `[N_e, d_orb_in]`; `PRE_DETERMINANT`:
/// `C_spin` matrices `[n_c, M_orb_c]`). Used by `SingleElectronState`!
void eval_base_denom_from_features(const OrbitalDetSpec& orb_spec,
                                   const EnvelopeSpec& env_spec,
                                   const double* theta,
                                   core::ConstMatrixView h_to_orb,
                                   const std::vector<core::Tensor<double>>& env_base,
                                   PsiVal* denom_states_out,
                                   core::Arena& arena);

/// Zero-copy single-electron orbital projection + single-row envelope update + determinant + Jastrow ratio!
/// Evaluates `Psi(R') / Psi(R)` for state `0` (or `states_ratios_out[0..num_states-1]`).
void eval_single_electron_ratios_from_features(const OrbitalDetSpec& orb_spec,
                                               const EnvelopeSpec& env_spec,
                                               const JastrowSpec& jas_spec,
                                               const double* theta,
                                               core::ConstMatrixView h_to_orb_new,
                                               const std::vector<core::Tensor<double>>& env_base,
                                               std::size_t elec_idx,
                                               core::ConstMatrixView ae_e_new,
                                               const double* r_ae_e_new,
                                               const double* r_e_new,
                                               const double* r_e_old,
                                               core::ConstMatrixView R_base_ne3,
                                               const PsiVal* denom_states_base,
                                               PsiVal* state_ratios_out,
                                               core::Arena& arena);

/// Fused Analytical Forward-Laplacian Jet through `PRE_ORBITAL` envelope -> `orbital` linear heads ->
/// `PRE_DETERMINANT` envelopes -> multi-determinant `slogdet` + `logdet_matmul` + `Jastrow`!
void eval_states_from_features_jet(const OrbitalDetSpec& orb_spec,
                                   const EnvelopeSpec& env_spec,
                                   const JastrowSpec& jas_spec,
                                   const double* theta,
                                   const double* state_scale,
                                   core::jet::JetView<double> h_to_orb_jet,
                                   const core::jet::JetView<double>* ae_local_jets_5p,
                                   const core::jet::JetView<double>* rae_local_jets_5p,
                                   core::ConstMatrixView R_ne3,
                                   const double* metric_chol_LT,
                                   JetEvalResult* jets_out,
                                   core::MatrixView<double> grad_log_abs_s_x_d,
                                   core::MatrixView<double> grad_phase_s_x_d,
                                   core::Arena& arena);

/// Reverse-mode VJP for state `state_idx` from `Psi` down to `dh_to_orb_re` (and `dh_to_orb_im` if complex),
/// accumulating `orbital`, `envelope`, and `jastrow` parameter gradients & KFAC stats!
PsiVal eval_state_from_features_vjp(const OrbitalDetSpec& orb_spec,
                                    const EnvelopeSpec& env_spec,
                                    const JastrowSpec& jas_spec,
                                    std::size_t state_idx,
                                    const double* theta,
                                    const double* state_scale,
                                    core::ConstMatrixView h_to_orb,
                                    const RawCoordFeatures& raw,
                                    core::MatrixView<double> dh_to_orb_re_out,
                                    core::MatrixView<double> dh_to_orb_im_out,
                                    double* dtheta_re,
                                    double* dtheta_im,
                                    KfacBlockAccumulator* kfac_acc,
                                    core::Arena& arena);

}  // namespace ferminet::net
