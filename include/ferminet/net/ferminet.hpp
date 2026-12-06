#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/orbital_det.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

struct FermiNetConfig {
  std::size_t determinants = 16;
  std::size_t states = 0;  ///< `0` -> single ground state (`num_states() == 1`); `>0` -> excited states
  bool full_det = true;
  bool bias_orbitals = false;
  bool complex_output = false;

  FeatureLayerConfig feature_layer{};
  EnvelopeConfig envelope{};
  JastrowKind jastrow = JastrowKind::kNone;

  /// Pairs `(d1_out, d2_out)` per layer (default 4 layers of `(256, 32)`).
  std::vector<std::pair<std::size_t, std::size_t>> hidden_dims{
      {256, 32}, {256, 32}, {256, 32}, {256, 32}};
  bool use_last_layer = false;
  bool separate_spin_channels = false;

  // Optional SchNet-style convolutions (Gerard et al., arXiv:2205.09438):
  std::vector<std::size_t> schnet_electron_electron_convolutions{};
  std::size_t nuclear_embedding_dim = 0;
  std::vector<std::size_t> electron_nuclear_aux_dims{};
  std::vector<std::size_t> schnet_electron_nuclear_convolutions{};

  /// Optional inference-time per-state log shift (`params['state_scale']`).
  std::vector<double> state_scale{};
};

/// High-performance C++ FermiNet Wavefunction (`ferminet/networks.py::make_fermi_net`)
/// with 5-plane relative 2-electron Forward-Laplacian Jet, sparse 5-plane local envelope Jet,
/// single-pass KFAC-aware reverse-mode VJP, and exact `O(N_e)` incremental single-electron moves.
class FermiNetWavefunction final : public Wavefunction {
 public:
  FermiNetWavefunction(SystemSpec sys,
                       FermiNetConfig cfg = {},
                       std::uint64_t init_seed = 42ULL);

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return orb_spec_.num_states; }
  bool is_complex() const noexcept override { return cfg_.complex_output; }
  std::size_t num_params() const noexcept override { return theta_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override;
  void set_params(const double* in) override;
  const double* params_data() const noexcept { return theta_.data(); }

  void set_state_scale(std::vector<double> scale) { cfg_.state_scale = std::move(scale); }
  const FermiNetConfig& config() const noexcept { return cfg_; }

  /// Evaluate orbital matrices matching JAX `network.orbitals(params, pos, spins, atoms, charges)`.
  std::vector<core::Tensor<double>> eval_orbitals(core::ConstMatrixView R,
                                                  core::Arena& arena) const;

  /// Forward orbitals (same layout as `eval_orbitals`) + reverse VJP: `make_cotangent(orbs, cot)` fills
  /// `dL/dO` (same shapes as `orbs`, zero-init by caller); accumulates `dL/dtheta` into `dtheta_acc[0..P-1]` (`+=`).
  void eval_orbitals_vjp(
      core::ConstMatrixView R,
      std::vector<core::Tensor<double>>& orbitals_out,
      const std::function<void(const std::vector<core::Tensor<double>>&,
                               std::vector<core::Tensor<double>>&)>& make_cotangent,
      double* dtheta_acc,
      core::Arena& arena) const;

  // Single-state Wavefunction API (`states == 0` or `states == 1`):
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

  // Multi-state Wavefunction API (`num_states() >= 1`):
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

  // Exact `O(N_e)` Incremental Single-Electron API (`single_electron.py`):
  bool supports_single_electron() const noexcept override { return se_supported_; }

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

  /// Multi-state single-electron ratios (`ratios_s_x_nq` has shape `[num_states(), N_q]`).
  void ratios_states_single_electron_batch(const SingleElectronState& state,
                                           std::size_t elec_idx,
                                           core::ConstMatrixView new_positions,
                                           PsiVal* ratios_nq_x_s_out,
                                           core::Arena& arena) const;

  struct LinearLayerRef {
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    bool has_bias = false;
    std::size_t off_b = 0;
    std::size_t off_w = 0;
    std::size_t blk_idx = 0;
  };

  struct SchnetEELayerRef {
    bool enabled = false;
    std::size_t d1_in = 0;
    std::size_t d2_in = 0;
    std::size_t emb_dim = 0;
    std::vector<LinearLayerRef> double_proj;  ///< 1 (or 2 if `separate_spin_channels`) bias-free projections
    LinearLayerRef single_proj;
  };

  struct SchnetNucLayerRef {
    bool enabled = false;
    std::size_t ei_dim = 0;
    std::size_t nuc_dim = 0;
    std::size_t emb_dim = 0;
    LinearLayerRef ei_proj;
    LinearLayerRef ion_proj;
  };

  struct StreamLayerRef {
    bool has_single = false;
    bool has_double = false;
    bool has_electron_ion = false;
    std::size_t d1_in = 0;
    std::size_t d1_sym_in = 0;
    std::size_t d1_out = 0;
    std::size_t d2_in = 0;
    std::size_t d2_emb = 0;
    std::size_t d2_out = 0;
    std::size_t dei_in = 0;
    std::size_t dei_out = 0;
    std::size_t daux = 0;

    LinearLayerRef single;
    std::vector<LinearLayerRef> doubles;  ///< 1 (or 2 if `separate_spin_channels`)
    LinearLayerRef electron_ion;
    SchnetEELayerRef schnet_ee;
    SchnetNucLayerRef schnet_nuc;
  };

 private:
  void eval_equivariant_primal(const RawCoordFeatures& raw,
                               core::MatrixView<double> h_to_orb_out,
                               core::Arena& arena) const;

  void eval_equivariant_jet(core::ConstMatrixView R_ne3,
                            const double* metric_chol_LT,
                            core::jet::JetView<double> h_to_orb_jet_out,
                            core::jet::JetView<double>* ae_local_jets_out,
                            core::jet::JetView<double>* rae_local_jets_out,
                            core::Arena& arena) const;

  using BackpropStreamFn = std::function<void(core::ConstMatrixView dh_orb_re,
                                              core::ConstMatrixView dh_orb_im,
                                              bool dual_im,
                                              double* dp_re,
                                              double* dp_im,
                                              KfacBlockAccumulator* kfac_s)>;

  void run_stream_vjp_impl(
      core::ConstMatrixView R,
      core::Arena& arena,
      const std::function<void(core::ConstMatrixView h_to_orb,
                               const RawCoordFeatures& raw,
                               const BackpropStreamFn& backprop_fn)>& head_fn) const;

  SystemSpec sys_;
  FermiNetConfig cfg_;
  core::Tensor<double> atoms_tensor_;
  std::vector<double> charges_vec_;

  FeatureLayerSpec feat_spec_;
  EnvelopeSpec env_spec_;
  JastrowSpec jas_spec_;
  OrbitalDetSpec orb_spec_;

  bool has_nuclear_emb_ = false;
  LinearLayerRef nuclear_layer_;
  std::vector<StreamLayerRef> stream_layers_;  ///< Length `L` (or `L + 1` if `use_last_layer`)
  bool se_supported_ = true;

  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> theta_;
};

}  // namespace ferminet::net
