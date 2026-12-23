#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::net {

enum class SpinorNormKind {
  kNone = 0,
  kLayerNorm = 1,
  kRmsNorm = 2,
};

enum class SpinorNormPosition {
  kPost = 0,
  kPre = 1,
};

struct SpinorConfig {
  std::string backbone = "psiformer";           ///< `"psiformer"` or `"ferminet"`
  std::size_t determinants = 16;
  bool bias_orbitals = false;

  // Spin & 2-component relativistic orbital options:
  std::string spin_representation = "discrete"; ///< `"discrete"` (`+-1`) or `"continuous"` (`[0, 2*pi)`)
  int spin_in_backbone = -1;                    ///< `-1` = auto, `0` = false, `1` = true
  bool so_adapted_orbitals = true;              ///< `(sigma . rhat_A)` channels (`false` for `so_ecp`)
  bool thomson_cusp = true;                     ///< Hyperboloid `s_{1/2}` + Pade-Thomson `p_{1/2}` cusps
  bool nuclear_singularity = true;              ///< Outer `(r / (r + rho))^s` wrapper (`false` for `so_ecp`)
  double singularity_radius = 0.0;              ///< `<= 0` -> `max(0.5, 1 / Z_A)`
  int singularity_ell = 0;
  double speed_of_light = 137.035999084;
  bool zora_envelope_init = false;              ///< Geometric `[Z_A, sigma_outer]` envelope init

  // Features & Jastrow:
  bool zora_features = false;                   ///< Multi-scale `[log(1 + Z r), Z ae / (1 + Z r)]`
  bool rescale_inputs = false;
  JastrowKind jastrow = JastrowKind::kSimpleEE; ///< `kNone`, `kSimpleEE`, or `kSpatialEE`

  // Exact angular-momentum & parity symmetry projections:
  int parity = 0;                               ///< `0`, `+1`, or `-1` (`R -> 2c - R`)
  bool has_target_mj = false;
  double target_mj = 0.0;                       ///< Discrete `C_K` `J_z = M_J` projection
  int mj_projection_order = 4;                  ///< `K >= 2`
  std::string j0_projection;                    ///< `""`, `"T"` (12), `"O"` (24), `"D4_A2"` (8)
  std::array<double, 3> symmetry_center{0.0, 0.0, 0.0};

  // Psiformer backbone options:
  std::size_t num_layers = 4;
  std::size_t num_heads = 4;
  std::size_t heads_dim = 64;
  std::vector<std::size_t> mlp_hidden_dims{256};
  SpinorNormKind norm_type = SpinorNormKind::kLayerNorm;
  SpinorNormPosition norm_position = SpinorNormPosition::kPost;
  bool final_norm = false;
  bool mlp_linear_out = false;
  double residual_init_scale = 1.0;

  // FermiNet backbone options:
  std::vector<std::pair<std::size_t, std::size_t>> ferminet_hidden_dims{
      {256, 32}, {256, 32}, {256, 32}, {256, 32}};
};

/// Single group element `g in G` for `C_K` (`M_J`) or `SO(3) x SU(2)` (`T`, `O`, `D4_A2`) projection.
struct SpinorGroupElement {
  std::array<double, 9> R_T{1, 0, 0, 0, 1, 0, 0, 0, 1};  ///< Spatial `R_g^T` (`x' = R_g^T (x - c) + c`)
  std::complex<double> u00{1.0, 0.0};                     ///< Scaled `SU(2)` matrix `(u00, u01; u10, u11)`
  std::complex<double> u01{0.0, 0.0};
  std::complex<double> u10{0.0, 0.0};
  std::complex<double> u11{1.0, 0.0};
};

/// Generalized Two-Component Complex Spinor Neural Wavefunction (`Spinor-Psiformer` & `Spinor-FermiNet`)
/// matching `ferminet/spinor.py` and `ferminet/so_ecp.py`:
///   - `(sigma . rhat_A)` SO-adapted spinor channels,
///   - Hyperboloid `s_{1/2}` & 2nd-order Pade-Thomson `p_{1/2}` sub-core cusps + `(r/(r+rho))^s`,
///   - Dynamical-spin `SimpleEE` and `SO(3) x SU(2)`-invariant `SpatialEE` Jastrows (`|alpha|` guarded),
///   - Exact `C_K` `M_J`, finite-group `T`/`O`/`D4_A2` total-`J`, and inversion `parity` projections,
///   - Full analytical Forward-Laplacian (`Euclidean` & `metric_chol_LT`), complex VJP + KFAC Fisher,
///     and complex 2c-GHF orbital-MSE pretraining VJP.
class SpinorWavefunction final : public SpinorCapableWavefunction {
 public:
  SpinorWavefunction(SystemSpec sys, SpinorConfig cfg = {}, std::uint64_t init_seed = 42ULL);

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return true; }
  std::size_t num_params() const noexcept override { return theta_.size(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override;
  void set_params(const double* in) override;
  const double* params_data() const noexcept { return theta_.data(); }

  const SpinorConfig& config() const noexcept { return cfg_; }
  bool is_psiformer() const noexcept { return is_psiformer_; }
  bool eff_spin_in_backbone() const noexcept { return eff_spin_in_backbone_; }
  std::size_t base_determinants() const noexcept { return cfg_.determinants; }
  std::size_t num_channels() const noexcept { return n_channels_; }
  const std::vector<SpinorGroupElement>& group_elements() const noexcept { return group_elems_; }

  // SpinorCapableWavefunction interface:
  bool is_spinor() const noexcept override { return true; }
  bool is_continuous_spin() const noexcept override { return continuous_spin_; }
  bool has_spin_free_components() const noexcept override {
    return !eff_spin_in_backbone_ && (cfg_.parity == 0);
  }
  std::size_t effective_determinants() const noexcept override {
    return cfg_.determinants * group_elems_.size();
  }
  const std::vector<double>& current_spins() const noexcept override { return spins_; }
  void set_current_spins(const double* spins, std::size_t n) override;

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

  PsiVal eval_log_psi_with_spins(core::ConstMatrixView R,
                                 const double* spins,
                                 core::Arena& arena) const override;
  JetEvalResult eval_jet_with_spins(core::ConstMatrixView R,
                                    const double* spins,
                                    double* grad_log_abs_out,
                                    double* grad_phase_out,
                                    core::Arena& arena,
                                    const double* metric_chol_LT = nullptr) const override;
  PsiVal eval_param_grad_with_spins(core::ConstMatrixView R,
                                    const double* spins,
                                    double* dtheta_log_abs_out,
                                    double* dtheta_phase_out,
                                    core::Arena& arena,
                                    KfacBlockAccumulator* kfac_acc = nullptr) const override;

  void eval_spinor_components_primal(core::ConstMatrixView R,
                                     double* comp_4_k_n_n_out,
                                     core::Arena& arena) const override;

  void eval_spinor_components_jet(core::ConstMatrixView R,
                                  const double* metric_chol_LT,
                                  double* comp_4_k_n_n_out,
                                  double* jac_d_4_k_n_n_out,
                                  double* lap_4_k_n_n_out,
                                  core::Arena& arena) const override;

  double eval_spinor_jastrow(core::ConstMatrixView R,
                             const double* spins,
                             const double* metric_chol_LT,
                             double* grad_j_3n_out,
                             double* lap_j_out,
                             core::Arena& arena) const override;

  void eval_spin_flip_jastrow_deltas(core::ConstMatrixView R,
                                     const double* spins,
                                     double* delta_j_ne_out,
                                     double* grad_delta_j_ne_x_3n_out) const override;

  double eval_spinor_singularity(core::ConstMatrixView R,
                                 const double* metric_chol_LT,
                                 double* grad_s_3n_out,
                                 double* lap_s_out) const override;

  /// Evaluate complex 2c-GHF pretraining orbital MSE loss (`1/(2*K*N^2) sum |O_NN - O_GHF|^2`)
  /// (fitting Jastrow-free smooth spinor orbitals directly to GHF spinors, keeping `(r/(r+rho))^s` outside)
  /// and accumulate `dL_MSE / dtheta` into `dtheta_acc` (`+=`).
  /// `target_ghf_re` & `target_ghf_im` have shape `[N_e, N_e]` evaluated at `(R, spins)`.
  double eval_ghf_orbitals_mse_vjp(core::ConstMatrixView R,
                                   const double* spins,
                                   const double* target_ghf_re_n_x_n,
                                   const double* target_ghf_im_n_x_n,
                                   double* dtheta_acc,
                                   core::Arena& arena) const;

  // Exposed structural metadata for `GpuSpinorWavefunction<T>` 1-to-1 parameter sharing:
  struct LinearMeta {
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    bool has_bias = false;
    std::size_t off_b = 0;
    std::size_t off_w = 0;
    std::size_t blk_idx = 0;
  };
  struct NormMeta {
    bool has_offset = false;
    std::size_t off_offset = 0;
    std::size_t off_scale = 0;
    std::size_t blk_offset = 0;
    std::size_t blk_scale = 0;
  };
  struct AttentionMeta {
    LinearMeta attn_output;
    LinearMeta k_w;
    LinearMeta q_w;
    LinearMeta v_w;
  };
  struct FermiStreamMeta {
    bool has_single = false;
    bool has_double = false;
    std::size_t d1_in = 0, d1_sym_in = 0, d1_out = 0;
    std::size_t d2_in = 0, d2_out = 0;
    LinearMeta single;
    LinearMeta doubles;
  };
  struct EnvMeta {
    std::size_t n_orb = 0;        ///< `n_channels * K_base * N_e`
    std::size_t off_pi = 0;       ///< `[N_atom, n_orb]`
    std::size_t off_sigma = 0;    ///< `[N_atom, n_orb]`
    std::size_t blk_pi = 0;
    std::size_t blk_sigma = 0;
  };
  struct JasMeta {
    JastrowKind kind = JastrowKind::kNone;
    double spatial_cusp = 0.5;
    std::size_t off_ee_anti = 0;
    std::size_t off_ee_par = 0;
    std::size_t off_ee_iso = 0;
    std::size_t blk_ee_anti = 0;
    std::size_t blk_ee_par = 0;
    std::size_t blk_ee_iso = 0;
  };
  struct ThomsonAtom {
    double z_scale = 1.0;
    double eps_cusp = 1.0;
    double t1_s = 0.0;
    double b1_p = 0.0;
    double b2_p = 0.0;
    double d1_p = 1.0;
    double scale_p = 1.0;
    double r_sat_p = 4.0;
  };
  struct SingAtom {
    double s = 0.0;
    double rho = 0.5;
  };

  const FeatureLayerSpec& feature_spec() const noexcept { return feat_spec_; }
  const EnvMeta& env_meta() const noexcept { return env_meta_; }
  const JasMeta& jas_meta() const noexcept { return jas_meta_; }
  const LinearMeta& embed_meta() const noexcept { return embed_meta_; }
  const std::vector<AttentionMeta>& attn_metas() const noexcept { return attn_metas_; }
  const std::vector<std::pair<NormMeta, NormMeta>>& norm_metas() const noexcept { return norm_metas_; }
  const NormMeta& final_norm_meta() const noexcept { return final_norm_meta_; }
  const std::vector<std::vector<LinearMeta>>& mlp_metas() const noexcept { return mlp_metas_; }
  const std::vector<FermiStreamMeta>& fermi_metas() const noexcept { return fermi_metas_; }
  const LinearMeta& orbital_meta() const noexcept { return orbital_meta_; }
  const std::vector<ThomsonAtom>& thomson_atoms() const noexcept { return thomson_atoms_; }
  const std::vector<SingAtom>& sing_atoms() const noexcept { return sing_atoms_; }
  std::size_t d_orb_in() const noexcept { return d_orb_in_; }

 private:
  void eval_single_geom_components_primal(core::ConstMatrixView R_ne3,
                                          const double* spins_bb,
                                          double* comp_4_kb_n_n_out,
                                          core::Arena& arena) const;

  void eval_single_geom_components_jet(core::ConstMatrixView R_ne3,
                                       const double* spins_bb,
                                       const double* metric_chol_LT,
                                       double* comp_4_kb_n_n_out,
                                       double* jac_d_4_kb_n_n_out,
                                       double* lap_4_kb_n_n_out,
                                       core::Arena& arena) const;

  void eval_single_geom_components_vjp(core::ConstMatrixView R_ne3,
                                       const double* spins_bb,
                                       const double* cot_re_4_kb_n_n,
                                       const double* cot_im_4_kb_n_n,
                                       bool has_im_seed,
                                       double* dtheta_re,
                                       double* dtheta_im,
                                       KfacBlockAccumulator* kfac_acc,
                                       double kfac_scale,
                                       core::Arena& arena) const;

  PsiVal eval_unprojected_parity_branch_vjp(core::ConstMatrixView R_ne3,
                                            const double* spins,
                                            double branch_weight_re,
                                            double branch_weight_im,
                                            bool need_vjp,
                                            double* dtheta_re,
                                            double* dtheta_im,
                                            KfacBlockAccumulator* kfac_acc,
                                            core::Arena& arena) const;

  SystemSpec sys_;
  SpinorConfig cfg_;
  core::Tensor<double> atoms_tensor_;
  std::vector<double> spins_;

  bool is_psiformer_ = true;
  bool continuous_spin_ = false;
  bool eff_spin_in_backbone_ = false;
  bool use_thomson_ = false;
  bool use_singularity_ = false;
  std::size_t so_atoms_ = 0;
  std::size_t n_channels_ = 2;
  std::size_t d_orb_in_ = 0;

  FeatureLayerSpec feat_spec_;
  EnvMeta env_meta_;
  JasMeta jas_meta_;
  LinearMeta embed_meta_;
  std::vector<AttentionMeta> attn_metas_;
  std::vector<std::pair<NormMeta, NormMeta>> norm_metas_;
  NormMeta final_norm_meta_;
  std::vector<std::vector<LinearMeta>> mlp_metas_;
  std::vector<FermiStreamMeta> fermi_metas_;
  LinearMeta orbital_meta_;

  std::vector<ThomsonAtom> thomson_atoms_;
  std::vector<SingAtom> sing_atoms_;
  std::vector<SpinorGroupElement> group_elems_;

  std::vector<ParamBlockMeta> blocks_;
  std::vector<double> theta_;
};

// =============================================================================
// CPU Spinor MCMC Samplers: `2 x 2` Woodbury Spin Moves & `2^N` Marginalization
// =============================================================================

inline constexpr int kMaxMarginalSpinElectrons = 20;

struct SpinorMcmcConfig {
  int steps = 10;
  double move_width = 0.02;
  bool scale_by_nuclear_distance = true;
  bool spin_sampling = true;
  int spin_flips = 0;                   ///< `<= 0` -> 1 spin move per spatial step
  bool marginalize_spins = false;
  int marginal_spin_max_electrons = 8;
};

struct SpinorMcmcStats {
  double pmove = 0.0;
  double spin_pmove = 0.0;
};

/// Execute one OpenMP-parallel batch MCMC sweep across `B` walkers (`walkers_b_x_d [B, 3*N_e]`,
/// `spins_b_x_ne [B, N_e]`):
///   - When `marginalize_spins` is active (`1 <= N_e <= marginal_spin_max_electrons` & spin-free backbone):
///     samples spatial moves from exact `P(R) = sum_S |Psi(R, S)|^2` (`0` spin barriers!) and draws
///     exact categorical Block-Gibbs spins `S ~ |Psi(R, S)|^2 / P(R)`!
///   - Otherwise: interleaves spatial RWMH (with exact symmetric `scale_by_nuclear_distance` proposal
///     preserving pairwise detailed balance to `< 1e-14`) with `O(K N^2)` `2 x 2` Woodbury spin-flip /
///     spin-swap moves (`0` backbone evaluations during spin updates when `has_spin_free_components()`)!
SpinorMcmcStats run_spinor_mcmc_batch(const SpinorCapableWavefunction& wf,
                                      core::MatrixView<double> walkers_b_x_d,
                                      core::MatrixView<double> spins_b_x_ne,
                                      const SpinorMcmcConfig& cfg,
                                      std::uint64_t base_seed,
                                      std::uint64_t step_idx,
                                      core::ThreadArenaPool& pool,
                                      int num_threads = 0);

}  // namespace ferminet::net
