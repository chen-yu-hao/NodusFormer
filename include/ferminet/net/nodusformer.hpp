#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/orbital_det.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

/// Configuration for the sub-quartic O(N^3) NodusFormer neural wavefunction.
struct NodusFormerConfig {
  std::size_t determinants = 16;
  std::size_t states = 0;  ///< `0` -> single ground state (`num_states() == 1`); `>0` -> excited states
  bool bias_orbitals = false;

  FeatureLayerConfig feature_layer{FeatureLayerKind::kStandard, /*rescale_inputs=*/true, true};
  EnvelopeConfig envelope{};  ///< Default `Isotropic` (`PRE_DETERMINANT` only)
  JastrowKind jastrow = JastrowKind::kSimpleEE;  ///< Post-determinant analytic `simple_ee`

  std::size_t num_layers = 4;
  std::size_t embed_dim = 256;
  std::size_t num_heads = 4;
  std::size_t heads_dim = 64;   ///< Value dim per head (`many_body_dim = num_heads * heads_dim`)
  std::size_t qk_dim = 64;      ///< Query/key dim per head
  std::vector<std::size_t> mlp_hidden_dims{256};
  std::optional<std::vector<std::size_t>> dense_steps;  ///< Unset derives `{1, ..., num_layers - 1}` (`{1, 2, 3}` for `num_layers = 4`).
  bool use_layer_norm = true;   ///< Analytic RMSNorm on 1e and many-body streams

  std::size_t lowrank_rank = 32;

  bool use_neural_pair_jastrow = true;
  std::size_t pair_jastrow_ctx_dim = 16;
  std::size_t pair_jastrow_hidden_dim = 48;
  double pair_jastrow_scale = 0.2;
  double pair_jastrow_r0 = 3.5;
  double pair_jastrow_cutoff = 0.0;  ///< FiR P4 support in bohr; zero leaves damping unchanged.

  std::string attn_mode = "dense_v";  ///< `"dense_v"` (default), `"dense_q"`, or `"hybrid"`
  bool use_attn_out_proj = false;     ///< Cross-head output projection `o_w` on L0 and dense attention
  bool use_det_weights = false;       ///< Gauge-safe zero-mean centered `det_log_weights`
  double envelope_sigma_min = 0.0;    ///< Smooth positive floor (`beta = 10`) on isotropic/bottleneck envelope `sigma`
  std::string pair_rbf_profile = "legacy";  ///< `"legacy"` (c=0.30) or `"core_resolved"` (c=0.12, resolves 1s^2 core)
  bool use_l0_residual = false;             ///< Add 1e `g_0` residual skip into L0 many-body stream `a_0`
  bool use_mb_jastrow = false;              ///< Add O(N^2)-Jet permutation-invariant many-body Jastrow `sum_i MLP(a_i)`
  std::size_t mb_jastrow_hidden_dim = 48;   ///< Hidden width of many-body Jastrow MLP on `a_i`
  bool use_core_rbf() const noexcept { return pair_rbf_profile == "core_resolved"; }

  bool use_en_jastrow = false;        ///< Analytic 1e electron-nuclear Padé cusp Jastrow `J_eN`
  double en_jastrow_init_cusp_frac = 0.0;  ///< Initial `c_I = frac * Z_I` for `J_eN` (`0.0` = neutral)
  bool normalize_envelope_pi = false; ///< Per-column RMS normalization on isotropic/bottleneck envelope `pi`
  bool normalize_lowrank_heads = false;  ///< Per-det RMS normalization on `orbital_lr` and `lowrank_v`
  bool zora_envelope_init = false;    ///< Core-to-valence `[1.0, Z_I]` init on isotropic `envelope_1e`
  bool lowrank_v_kfac_kronecker = false;  ///< Split `lowrank_v` into `K` `[R, N]` Kronecker KFAC blocks


  std::vector<double> state_scale{};
};

/// High-performance C++17 NodusFormer Wavefunction (O(N^3) low-rank backflow determinant,
/// Fast-Slow Loop Transformer with 5-plane 1e-sparse backbone, 8-plane pair-sparse smooth RBF
/// & bounded short-range neural pair Jastrow, and single-pass KFAC-aware reverse-mode VJP).
class NodusFormerWavefunction final : public Wavefunction {
 public:
  NodusFormerWavefunction(SystemSpec sys,
                          NodusFormerConfig cfg = {},
                          std::uint64_t init_seed = 42ULL);

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return num_states_; }
  bool is_complex() const noexcept override { return false; }
  std::size_t num_params() const noexcept override { return theta_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override;
  void set_params(const double* in) override;
  const double* params_data() const noexcept { return theta_.data(); }

  void set_state_scale(std::vector<double> scale) {
    cfg_.state_scale = std::move(scale);
    ++param_version_;
  }
  void set_spins(std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  const NodusFormerConfig& config() const noexcept { return cfg_; }

  std::vector<core::Tensor<double>> eval_orbitals(core::ConstMatrixView R,
                                                  core::Arena& arena) const;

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

  bool supports_single_electron() const noexcept override { return num_states_ == 1; }

  std::unique_ptr<SingleElectronState> init_single_electron(core::ConstMatrixView R,
                                                            core::Arena& arena) const override;
  PsiVal ratio_single_electron(const SingleElectronState& state, std::size_t electron,
                               const double* position, core::Arena& arena) const override;
  void accept_single_electron(SingleElectronState& state, std::size_t electron,
                              const double* position, core::Arena& arena) const override;

  static constexpr double kEnvelopeSigmaSoftplusBeta = 10.0;
  static constexpr double kEnvelopePiNormEps = 1e-8;
  static constexpr double kLowrankHeadNormEps = 1e-10;
  static constexpr double kEnJastrowAlphaEps = 0.05;

  // Public parameter layout structs (shared with GpuNodusFormer<T>)
  struct LinearRef {
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    bool has_bias = false;
    std::size_t off_b = 0;
    std::size_t off_w = 0;
    std::size_t blk_idx = 0;
  };

  struct ScaleRef {
    std::size_t dim = 0;
    std::size_t off = 0;
    std::size_t blk_idx = 0;
  };

  struct AttnL0Ref {
    bool has_out_proj = false;
    bool has_res_proj = false;
    LinearRef k_w;
    LinearRef o_w;
    LinearRef pair_w;
    LinearRef q_w;
    LinearRef res_w;
    LinearRef v_w;
  };

  struct DenseAttnRef {
    bool is_dense_v = false;
    bool has_out_proj = false;
    LinearRef k_w;
    LinearRef o_w;
    LinearRef pair_w;
    LinearRef q_w;
    LinearRef q_w_a;
    LinearRef v_w;
    LinearRef v_w_a;
  };

  struct DenseMlpRef {
    std::size_t off_b_a = 0;
    LinearRef w_aa;
    LinearRef w_ga;  ///< `has_bias = true`, `off_b = off_b_a`
  };

  struct NeuralJastrowRef {
    bool enabled = false;
    std::size_t off_b1 = 0;
    LinearRef w1;   ///< `has_bias = true`, `off_b = off_b1`
    LinearRef w2;
    LinearRef w_u;
  };

  struct MbJastrowRef {
    bool enabled = false;
    std::size_t off_b1 = 0;
    LinearRef w1;   ///< `has_bias = true`, `off_b = off_b1`
    LinearRef w2;
  };

  struct Layout {
    FeatureLayerSpec feat_spec;
    EnvelopeSpec env_1e_spec;
    EnvelopeSpec env_lr_spec;
    JastrowSpec jas_spec;
    std::vector<std::size_t> active_spin_counts;
    std::vector<std::size_t> active_spin_offsets;
    std::size_t num_states = 1;
    std::size_t k_tot = 16;
    std::size_t many_body_dim = 256;
    std::vector<std::size_t> dense_steps;

    bool has_det_weights = false;
    std::size_t off_det_log_weights = 0;
    std::size_t blk_det_log_weights = 0;

    bool has_en_jastrow = false;
    std::size_t off_en_jastrow = 0;
    std::size_t blk_en_jastrow = 0;

    AttnL0Ref attn_l0;
    std::vector<DenseAttnRef> dense_attn;
    std::vector<DenseMlpRef> dense_mlp;
    std::vector<ScaleRef> dense_norm_a;
    LinearRef embed;
    std::vector<ScaleRef> g0_scale;
    std::vector<std::vector<LinearRef>> mlp;
    ScaleRef norm_a0;
    std::vector<ScaleRef> norm_g;

    std::size_t off_lowrank_v = 0;
    std::size_t blk_lowrank_v = 0;
    MbJastrowRef mbj;
    bool lowrank_v_kronecker = false;
    std::vector<std::size_t> blk_lowrank_v_kron;

    NeuralJastrowRef nj;
    std::vector<LinearRef> orbital_1e;
    std::vector<LinearRef> orbital_lr;
  };

  const Layout& layout() const noexcept { return lay_; }

  struct DetMitosisPlan {
    bool applied = false;
    std::vector<std::size_t> parents;   ///< Healthy active parent determinant indices `k_p`
    std::vector<std::size_t> children;  ///< Dead determinant indices `k_d` revived from `k_p`
    double noise_scale = 0.02;
    std::uint64_t rng_seed = 0;
  };

  /// Build a determinant mitosis plan pairing dead determinants (`p_k < min_prob`) with the
  /// highest-weight healthy active parents (`p_j >= max(2.5 * min_prob, 1 / (2*K))`).
  static DetMitosisPlan plan_det_mitosis(const std::vector<double>& det_mean_probs,
                                         double min_prob = 2.0e-3,
                                         double noise_scale = 0.02,
                                         int max_per_event = 2,
                                         std::uint64_t rng_seed = 0);

  /// Apply a `DetMitosisPlan` in-place to a host FP64 parameter / EMA / velocity / curvature buffer.
  /// `mode`: `0` = primary params (copy + per-column antithetic orthogonal noise + exact `alpha - ln(2)`
  ///               split with zero-mean centering; norm-preserving rotation when `normalize_lowrank_heads`),
  ///         `1` = EMA / anchor params (noiseless copy + exact `alpha - ln(2)` split + zero-mean centering),
  ///         `2` = optimizer velocity / 1st-moment buffer (symmetric parent->child copy `v_d <- v_p` on
  ///               orbital/LR/env blocks + zero parent/child `alpha`),
  ///         `3` = EKFAC eigenbasis diagonal EMA (`Diagonal`-only per-det copy; skips Kronecker blocks),
  ///         `4` = parameter-space diagonal Fisher / 2nd-moment EMA (noiseless copy on all per-det blocks
  ///               including `alpha_d <- alpha_p`, without zero-mean centering).
  static void apply_det_mitosis_f64(const SystemSpec& sys,
                                    const NodusFormerConfig& cfg,
                                    const Layout& lay,
                                    const std::vector<ParamBlockMeta>& blocks,
                                    double* buf,
                                    const DetMitosisPlan& plan,
                                    int mode = 0);

  static void apply_det_mitosis_f32(const SystemSpec& sys,
                                    const NodusFormerConfig& cfg,
                                    const Layout& lay,
                                    const std::vector<ParamBlockMeta>& blocks,
                                    float* buf,
                                    const DetMitosisPlan& plan,
                                    int mode = 0);

  /// Convenience wrapper applying `plan` (`mode=0`) directly to this CPU wavefunction's parameters.
  void apply_det_mitosis(const DetMitosisPlan& plan);

 private:
  struct ElectronState;
  struct StreamUpdate;
  PsiVal eval_trial(const ElectronState& state, std::size_t electron, const double* position,
                    ElectronState* commit, core::Arena& arena) const;
  void eval_states_primal(core::ConstMatrixView R, PsiVal* states_out, core::Arena& arena,
                          const StreamUpdate* update) const;
  void eval_backbone_primal(const RawCoordFeatures& raw,
                            core::MatrixView<double> g_out,
                            core::MatrixView<double> a_out,
                            core::Arena& arena, const StreamUpdate* update = nullptr) const;

  void eval_factors_primal(const RawCoordFeatures& raw,
                           core::MatrixView<double> g_out,
                           core::TensorView<double> a1e_k_n_n,
                           core::TensorView<double> plr_k_n_r,
                           core::Arena& arena, const StreamUpdate* update = nullptr,
                           double* j_mb_out = nullptr) const;

  double eval_neural_jastrow_primal(const RawCoordFeatures& raw,
                                    core::ConstMatrixView g, core::Arena& arena,
                                    const StreamUpdate* update) const;

  void run_vjp_impl(
      core::ConstMatrixView R,
      bool orbitals_mode,
      std::vector<core::Tensor<double>>* orbitals_out,
      const std::function<void(const std::vector<core::Tensor<double>>&,
                               std::vector<core::Tensor<double>>&)>& make_orb_cot,
      PsiVal* states_out,
      core::MatrixView<double> dtheta_s_x_p,
      double* dtheta_orb_acc,
      KfacBlockAccumulator* kfac_acc,
      core::Arena& arena) const;

  const double* eval_theta_data() const noexcept {
    return (use_sigma_floor_ || use_pi_norm_ || use_lr_head_norm_) ? theta_eval_.data()
                                                                   : theta_.data();
  }
  void refresh_theta_eval();

  SystemSpec sys_;
  NodusFormerConfig cfg_;
  core::Tensor<double> atoms_tensor_;
  std::vector<double> spins_;
  std::size_t num_states_ = 1;

  Layout lay_;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> theta_;
  bool use_sigma_floor_ = false;
  bool use_pi_norm_ = false;
  bool use_lr_head_norm_ = false;
  std::vector<double> theta_eval_;
  std::uint64_t param_version_ = 1;
};

}  // namespace ferminet::net
