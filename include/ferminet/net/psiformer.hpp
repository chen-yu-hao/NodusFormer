#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/orbital_det.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

struct PsiformerConfig {
  std::size_t determinants = 16;
  std::size_t states = 0;  ///< `0` -> single ground state (`num_states() == 1`); `>0` -> excited states
  bool bias_orbitals = false;
  bool complex_output = false;

  FeatureLayerConfig feature_layer{};
  EnvelopeConfig envelope{};  ///< Default `Isotropic`
  JastrowKind jastrow = JastrowKind::kSimpleEE;  ///< Psiformer default (`'default' -> SIMPLE_EE`)

  std::size_t num_layers = 2;
  std::size_t num_heads = 4;
  std::size_t heads_dim = 64;
  std::vector<std::size_t> mlp_hidden_dims{256};
  bool use_layer_norm = false;
  std::string norm_type;             ///< `""` (use `use_layer_norm`), `"none"`, `"layer"`, or `"rms"`
  std::string norm_position = "post";///< `"post"` or `"pre"`
  bool final_norm = false;
  bool mlp_linear_out = false;
  double residual_init_scale = 1.0;
  bool zora_envelope_init = false;

  std::vector<double> state_scale{};
};

/// High-performance C++ Psiformer Self-Attention Wavefunction (`ferminet/psiformer.py`)
/// with analytical Forward-Laplacian `attention_jet` & `layernorm_jet`, sparse 5-plane local
/// envelope Jet, single-pass KFAC-aware VJP, and exact `O(N_e)` Layer-0 incremental single-electron moves.
class PsiformerWavefunction final : public Wavefunction {
 public:
  PsiformerWavefunction(SystemSpec sys,
                        PsiformerConfig cfg = {},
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
  /// Override electron spin scalars (defaults to `sys.canonical_spins()`: `+1` up, `-1` down).
  void set_spins(std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  const PsiformerConfig& config() const noexcept { return cfg_; }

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

  bool supports_single_electron() const noexcept override {
    return cfg_.num_layers >= 1 && norm_kind_ != 2 && !pre_norm_ && !use_final_norm_ &&
           !cfg_.mlp_linear_out;
  }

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

  void ratios_states_single_electron_batch(const SingleElectronState& state,
                                           std::size_t elec_idx,
                                           core::ConstMatrixView new_positions,
                                           PsiVal* ratios_nq_x_s_out,
                                           core::Arena& arena) const;

  struct LinearRef {
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    bool has_bias = false;
    std::size_t off_b = 0;
    std::size_t off_w = 0;
    std::size_t blk_idx = 0;
  };

  struct AttentionRef {
    LinearRef attn_output;
    LinearRef k_w;
    LinearRef q_w;
    LinearRef v_w;
  };

  struct LayerNormRef {
    bool has_offset = true;
    std::size_t off_offset = 0;
    std::size_t off_scale = 0;
    std::size_t blk_offset = 0;
    std::size_t blk_scale = 0;
  };

  int norm_kind() const noexcept { return norm_kind_; }
  bool pre_norm() const noexcept { return pre_norm_; }
  bool post_norm() const noexcept { return post_norm_; }
  bool use_final_norm() const noexcept { return use_final_norm_; }
  const LayerNormRef& final_ln_ref() const noexcept { return final_ln_ref_; }

 private:
  void eval_equivariant_primal(const RawCoordFeatures& raw,
                               core::MatrixView<double> h_to_orb_out,
                               core::Arena& arena) const;

  using BackpropStreamFn = std::function<void(core::ConstMatrixView dx_init_re,
                                              core::ConstMatrixView dx_init_im,
                                              bool dual_im,
                                              double* dp_re,
                                              double* dp_im,
                                              KfacBlockAccumulator* kfac_s)>;

  void run_stream_vjp_impl(
      core::ConstMatrixView R,
      core::Arena& arena,
      const std::function<void(core::ConstMatrixView x_final,
                               const RawCoordFeatures& raw,
                               const BackpropStreamFn& backprop_fn)>& head_fn) const;

  SystemSpec sys_;
  PsiformerConfig cfg_;
  core::Tensor<double> atoms_tensor_;
  std::vector<double> spins_;

  std::size_t d_attn_ = 0;
  FeatureLayerSpec feat_spec_;
  EnvelopeSpec env_spec_;
  JastrowSpec jas_spec_;
  OrbitalDetSpec orb_spec_;

  LinearRef embed_ref_;
  std::vector<AttentionRef> attn_refs_;
  std::vector<std::pair<LayerNormRef, LayerNormRef>> ln_refs_;
  LayerNormRef final_ln_ref_;
  std::vector<std::vector<LinearRef>> mlp_refs_;

  int norm_kind_ = 0;  ///< `0` = none, `1` = layer, `2` = rms
  bool pre_norm_ = false;
  bool post_norm_ = false;
  bool use_final_norm_ = false;

  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> theta_;
};

}  // namespace ferminet::net
