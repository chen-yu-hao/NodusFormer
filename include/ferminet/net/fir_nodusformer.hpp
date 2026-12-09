#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/orbital_det.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

/// Deterministic fixed `repeat_count` (`M_rep`) for sparse pair KFAC blocks (`pair_w`,
/// `neural_jastrow/{w1, w2}`), matching CPU `KfacBlockAccumulator` and GPU `DeviceKfacStats`
/// bit-for-bit. Depends only on `(N_e, cutoff)` — never on runtime capacity hints.
inline std::size_t fir_sparse_pair_repeat_count(std::size_t ne, double cutoff) noexcept {
  if (ne <= 1) return 1;
  const double max_k = static_cast<double>(ne - 1);
  const double est = (cutoff > 0.0) ? std::ceil(0.25 * cutoff * cutoff * cutoff) : max_k;
  const std::size_t k_ref =
      (est >= max_k) ? (ne - 1) : std::max<std::size_t>(1, static_cast<std::size_t>(est));
  return ne * k_ref;
}

/// Smooth p=4 C^2 cutoff `g(u) = f_cut(sqrt(u) / c)` and division-free `u = r^2` derivatives
/// using the cancellation-free factored polynomial `t^3 (1 + 3x + 6x^2 + 10x^3)` (`t = 1 - x`).
/// Returns `true` iff `(u < c^2 && x < 1.0)` strictly (active edge with `g > 0`); otherwise zeros
/// `(g, dg_du, d2g_du2)` and returns `false`.
inline bool eval_p4_cutoff_u(double u,
                             double cutoff,
                             double& g,
                             double& dg_du,
                             double& d2g_du2) noexcept {
  const double c2 = cutoff * cutoff;
  if (!(u < c2)) {
    g = 0.0;
    dg_du = 0.0;
    d2g_du2 = 0.0;
    return false;
  }
  const double inv_c = 1.0 / cutoff;
  const double x = std::sqrt(u) * inv_c;
  if (!(x < 1.0)) {
    g = 0.0;
    dg_du = 0.0;
    d2g_du2 = 0.0;
    return false;
  }
  const double t = 1.0 - x;
  const double t2 = t * t;
  const double inv_c2 = inv_c * inv_c;
  g = (t2 * t) * (1.0 + x * (3.0 + x * (6.0 + 10.0 * x)));
  dg_du = (-30.0 * inv_c2) * (x * x) * t2;
  d2g_du2 = (-30.0 * inv_c2 * inv_c2) * t * (1.0 - 2.0 * x);
  return true;
}

/// Configuration for the Finite-Range FiR-NodusFormer (`fir_nodusformer`) neural wavefunction.
struct FirNodusFormerConfig {
  std::size_t determinants = 16;
  std::size_t states = 0;  ///< `0` -> single ground state (`num_states() == 1`); `>0` -> excited states
  bool bias_orbitals = false;

  FeatureLayerConfig feature_layer{FeatureLayerKind::kStandard, /*rescale_inputs=*/true, true};
  EnvelopeConfig envelope{};  ///< Default `Isotropic` (`PRE_DETERMINANT` only)
  JastrowKind jastrow = JastrowKind::kSimpleEE;  ///< Post-determinant analytic `simple_ee`

  std::size_t num_layers = 4;
  std::size_t embed_dim = 256;
  std::size_t num_heads = 4;
  std::size_t heads_dim = 16;   ///< Value dim per head (`many_body_dim = num_heads * heads_dim`)
  std::size_t qk_dim = 8;       ///< Query/key dim per head
  std::vector<std::size_t> mlp_hidden_dims{256};
  std::optional<std::vector<std::size_t>> dense_steps;  ///< Unset (`nullopt`) derives schedule; `{}` -> 0 dense steps
  bool use_layer_norm = true;   ///< Analytic RMSNorm on 1e and many-body streams

  std::size_t lowrank_rank = 16;

  bool use_neural_pair_jastrow = true;
  std::size_t pair_jastrow_ctx_dim = 16;
  std::size_t pair_jastrow_hidden_dim = 48;
  double pair_jastrow_scale = 0.2;
  double pair_jastrow_r0 = 3.5;

  // Finite-range smooth p=4 C^2 cutoffs & GPU graph neighbor-cap hints:
  double ee_cutoff = 5.0;              ///< Electron-electron cutoff (Bohr; must be > 0)
  double en_cutoff = 20.0;             ///< Electron-nuclear feature cutoff (Bohr; <= 0 disables)
  double envelope_cutoff = 0.0;        ///< Optional orbital envelope cutoff (Bohr; <= 0 disables = global envelopes)
  double jastrow_cutoff = 0.0;         ///< Optional neural pair Jastrow cutoff (Bohr; <= 0 inherits `ee_cutoff`)
  std::size_t max_ee_neighbors = 64;   ///< CUDA Graph per-electron e-e neighbor cap hint (`0` -> `N_e - 1`)
  std::size_t max_en_neighbors = 64;   ///< CUDA Graph per-electron e-n neighbor cap hint (`0` -> `N_a`)

  // FiRE O(N) spin-separated global register cross-attention Jastrow:
  bool use_register_jastrow = true;
  std::size_t num_registers = 16;
  std::size_t register_dim = 16;
  std::size_t register_mlp_dim = 128;

  std::vector<double> state_scale{};
};

/// High-performance C++17 FiR-NodusFormer Wavefunction:
/// - Smooth p=4 C^2 finite-range cutoffs (`en_cutoff`, `ee_cutoff`, optional `envelope_cutoff`, `jastrow_cutoff`),
/// - Strictly 1-hop cutoff-sparse self-anchored Fast-Slow Loop Attention (`attn_l0` + `dense_steps`)
///   preserving `dep(a_i) <= {i} U N_i` across any number of `dense_steps`,
/// - Sparse-row low-rank Slater determinant (`A = A_1e(g) + P(a) V`) with O(K N^3) LU+inv as sole O(N^3) term,
/// - Cutoff-sparse 8-plane neural pair Jastrow + O(N) spin-separated global register cross-attention Jastrow,
/// - Exact CPU single-electron Woodbury low-rank updates (`supports_single_electron() == true`).
class FirNodusFormerWavefunction final : public Wavefunction {
 public:
  FirNodusFormerWavefunction(SystemSpec sys,
                             FirNodusFormerConfig cfg = {},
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
    ++state_version_;
  }
  void set_spins(std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  const FirNodusFormerConfig& config() const noexcept { return cfg_; }
  const core::Tensor<double>& atoms_tensor() const noexcept { return atoms_tensor_; }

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

  // Exact CPU Single-Electron Woodbury Low-Rank Update API:
  bool supports_single_electron() const noexcept override { return true; }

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

  /// Multi-state single-electron ratios (`ratios_nq_x_s_out` has shape `[N_q, num_states()]`).
  void ratios_states_single_electron_batch(const SingleElectronState& state,
                                           std::size_t elec_idx,
                                           core::ConstMatrixView new_positions,
                                           PsiVal* ratios_nq_x_s_out,
                                           core::Arena& arena) const;

  // Public parameter layout structs (shared verbatim with `GpuFirNodusFormer<T>`)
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
    LinearRef k_w;
    LinearRef pair_w;  ///< `RepeatedDenseKronecker`, `has_bias = false`, `repeat_count = m_rep_ee`
    LinearRef q_w;
    LinearRef v_w;
  };

  struct DenseAttnRef {
    LinearRef k_w;
    LinearRef pair_w;  ///< `RepeatedDenseKronecker`, `has_bias = false`, `repeat_count = m_rep_ee`
    LinearRef q_w;
    LinearRef q_w_a;
    LinearRef v_w;
  };

  struct DenseMlpRef {
    std::size_t off_b_a = 0;
    LinearRef w_aa;
    LinearRef w_ga;  ///< `has_bias = true`, `off_b = off_b_a`
  };

  struct NeuralJastrowRef {
    bool enabled = false;
    ScaleRef b1;     ///< Separate `ScaleShiftDiagonal` block (`[d_h]`, init 0.0) for exact sparse KFAC parity
    LinearRef w1;    ///< `RepeatedDenseKronecker`, `has_bias = false`, `repeat_count = m_rep_jas`
    LinearRef w2;    ///< `RepeatedDenseKronecker`, `has_bias = false`, `repeat_count = m_rep_jas`
    LinearRef w_u;   ///< `RepeatedDenseKronecker`, `has_bias = false`, `repeat_count = N_e`
  };

  struct RegisterJastrowRef {
    bool enabled = false;
    std::size_t num_registers = 0;
    std::size_t register_dim = 0;
    std::size_t mlp_dim = 0;
    std::size_t off_k_reg = 0;   ///< `[num_registers, register_dim]`, init N(0, 1)
    std::size_t blk_k_reg = 0;   ///< `Diagonal`, `weight_decay = true`
    LinearRef mlp_w1;            ///< `DenseKronecker`, `has_bias = true` (`b1` precedes `w1`), `[2*N_reg*d_reg, d_mlp]`
    LinearRef mlp_w2;            ///< `DenseKronecker`, `has_bias = false`, `[d_mlp, 1]`
    ScaleRef reg_scale;          ///< `ScaleShiftDiagonal`, `dim = 1`, init 0.0
    LinearRef w_aq;              ///< `RepeatedDenseKronecker`, `repeat_count = N_e`, `[d_a, N_reg*d_reg]`
    LinearRef w_av;              ///< `RepeatedDenseKronecker`, `repeat_count = N_e`, `[d_a, N_reg*d_reg]`
    LinearRef w_gq;              ///< `RepeatedDenseKronecker`, `repeat_count = N_e`, `[d_g, N_reg*d_reg]`
    LinearRef w_gv;              ///< `RepeatedDenseKronecker`, `repeat_count = N_e`, `[d_g, N_reg*d_reg]`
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
    std::size_t many_body_dim = 64;
    std::vector<std::size_t> dense_steps;

    double effective_jastrow_cutoff = 5.0;
    bool share_ee_jastrow_graph = true;
    std::size_t m_rep_ee = 1;
    std::size_t m_rep_jas = 1;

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
    NeuralJastrowRef nj;
    std::vector<LinearRef> orbital_1e;
    std::vector<LinearRef> orbital_lr;
    RegisterJastrowRef reg;
  };

  const Layout& layout() const noexcept { return lay_; }

 private:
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

  SystemSpec sys_;
  FirNodusFormerConfig cfg_;
  core::Tensor<double> atoms_tensor_;
  std::vector<double> spins_;
  std::size_t num_states_ = 1;

  Layout lay_;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> theta_;

  // Monotone counter bumped by every mutator that invalidates cached `SingleElectronState`s
  // (`set_params`, `set_spins`, `set_state_scale`). Recorded at `init_single_electron` and validated
  // by the single-electron ratio/accept API. Plain integer: mutators are non-const and must not race
  // with const evaluation anyway (they also rewrite `theta_` / `spins_` / `cfg_`).
  std::uint64_t state_version_ = 0;
};

}  // namespace ferminet::net
