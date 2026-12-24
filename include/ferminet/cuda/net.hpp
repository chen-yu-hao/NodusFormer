#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/fir_nodusformer.hpp"
#include "ferminet/net/lapnet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"

namespace ferminet::cuda {

namespace detail {
struct NodusFormerAccess;
struct FirNodusFormerAccess;
}  // namespace detail

/// High-performance CUDA GPU FermiNet Wavefunction (`T = float` or `double`, targeting RTX 4090 `sm_89`):
/// - Exact 5-plane (`coord_dim = 3`) relative 2-electron Forward-Laplacian Jet across `B_c * N_e^2`
///   pairs via single-GEMM `cuda_linear_jet` + fused spin-channel reduction/scatter into `[B_c, 3N_e+2, N_e, d1]`.
/// - Sparse 5-plane local GPU envelopes (`Isotropic`, `Bottleneck`, `Diagonal`, `Full`, `Null`, `Sto`,
///   `StoPoly`, `PbcMultiwave`) + OBC/PBC `SimpleEE` Jastrow + optional SchNet e-e & e-nuclear convolutions.
/// - FP64-promoted Warp-Slater `slogdet` + `logdet_matmul` (`full_det = true` & `false`, `N_e <= 32`).
/// - Single-pass reverse-mode VJP populating weighted `d_grad_params`, VRAM-resident `d_spring_O` (`[B, P]`),
///   and `DeviceKfacStats<T>` (`RepeatedDenseKronecker`, `QmcBlockedDense`, `Diagonal`).
template <typename T>
class GpuFermiNet final : public GpuWavefunction<T> {
 public:
  /// Construct on GPU from an initialized CPU `FermiNetWavefunction` (matching exact parameters & block layout).
  GpuFermiNet(CudaContext& ctx, const net::FermiNetWavefunction& cpu_wf);

  /// Construct directly from `(SystemSpec, FermiNetConfig, init_seed)` with identical deterministic init to CPU.
  GpuFermiNet(CudaContext& ctx,
              SystemSpec sys,
              net::FermiNetConfig cfg = {},
              std::uint64_t init_seed = 42ULL);

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return orb_spec_.num_states; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return cfg_.full_det; }
  std::size_t determinants() const noexcept override { return cfg_.determinants; }

  std::size_t num_params() const noexcept override { return num_params_; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  T* d_params() noexcept override { return d_params_.data(); }
  const T* d_params() const noexcept override { return d_params_.data(); }

  void upload_params(CudaContext& ctx, const double* h_params) override;
  void download_params(CudaContext& ctx, double* h_params) const override;

  const net::FermiNetConfig& config() const noexcept { return cfg_; }
  void set_state_scale(std::vector<double> scale) { cfg_.state_scale = std::move(scale); }

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_target_alpha,
                                      const T* d_target_beta,
                                      T* d_grad_params_out) const override;

 private:
  void eval_log_psi_chunk(CudaContext& ctx,
                          std::size_t B_c,
                          const T* d_R_c,
                          T* d_sign_c,
                          T* d_log_abs_c) const;

  void eval_jet_chunk(CudaContext& ctx,
                      std::size_t B_c,
                      const T* d_R_c,
                      T* d_sign_c,
                      T* d_log_abs_c,
                      T* d_grad_c,
                      T* d_lap_c,
                      const T* d_metric_c) const;

  void eval_param_grad_chunk(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             const T* d_R_c,
                             const T* d_weights_c,
                             T* d_grad_params_acc,
                             bool first_chunk,
                             DeviceMatrixView<T> d_spring_O_c,
                             DeviceKfacStats<T>* kfac_stats,
                             T* d_sign_c,
                             T* d_log_abs_c) const;

  double eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t B_total,
                                      const T* d_R_c,
                                      const T* d_target_alpha_c,
                                      const T* d_target_beta_c,
                                      T* d_grad_params_acc) const;

  SystemSpec sys_;
  net::FermiNetConfig cfg_;
  net::FeatureLayerSpec feat_spec_;
  net::EnvelopeSpec env_spec_;
  net::JastrowSpec jas_spec_;
  net::OrbitalDetSpec orb_spec_;

  bool has_nuclear_emb_ = false;
  net::FermiNetWavefunction::LinearLayerRef nuclear_layer_;
  std::vector<net::FermiNetWavefunction::StreamLayerRef> stream_layers_;

  std::size_t num_params_ = 0;
  std::vector<ParamBlockMeta> blocks_;

  DeviceBuffer<T> d_params_;   ///< `[num_params_]`
  DeviceBuffer<T> d_atoms_;    ///< `[N_atom * 3]`
  DeviceBuffer<T> d_charges_;  ///< `[N_atom]`
  DeviceBuffer<T> d_kpoints_;  ///< `[N_k * 3]` (for `kPbcMultiwave`)
  DeviceBuffer<double> d_z_scales_;  ///< `[N_atom]` (ZORA scaling)
};

template <typename T>
class GpuLapNet final : public GpuWavefunction<T> {
 public:
  /// Construct on GPU from an initialized CPU `LapNetWavefunction` (matching exact parameters, spins & block layout).
  GpuLapNet(CudaContext& ctx, const net::LapNetWavefunction& cpu_wf);

  const SystemSpec& system() const noexcept override { return cpu_.sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return true; }
  std::size_t determinants() const noexcept override { return cpu_.cfg_.determinants; }

  std::size_t num_params() const noexcept override { return cpu_.num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return cpu_.blocks_; }

  T* d_params() noexcept override { return d_params_.data(); }
  const T* d_params() const noexcept override { return d_params_.data(); }

  void upload_params(CudaContext& ctx, const double* h_params) override;
  void download_params(CudaContext& ctx, double* h_params) const override;

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_target_alpha,
                                      const T* d_target_beta,
                                      T* d_grad_params_out) const override;

 private:
  struct Evaluation;
  const T* evaluation_params(CudaContext& ctx) const;
  net::LapNetWavefunction cpu_;
  DeviceBuffer<T> d_params_, atoms_, spins_;
  DeviceBuffer<double> d_z_scales_;
};

/// High-performance CUDA GPU Psiformer Self-Attention Wavefunction (`T = float` or `double`, `sm_89`):
/// - OBC/PBC 1-electron features + spin embedding -> `num_layers` of Multi-Head Self-Attention +
///   optional Post-LayerNorm (`eps = 1e-5`) + `tanh` MLP blocks + sparse 5-plane GPU envelopes +
///   OBC/PBC `SimpleEE` Jastrow + FP64-promoted `full_det = true` Warp-Slater (`N_e <= 32`).
/// - Full KFAC (`RepeatedDenseKronecker`, `QmcBlockedDense`, `ScaleShiftDiagonal`, `Diagonal`) and
///   full VRAM-resident `d_spring_O` (`[B, P]`) across all attention, LayerNorm, MLP, envelope, Jastrow,
///   and orbital parameters.
template <typename T>
class GpuPsiformer final : public GpuWavefunction<T> {
 public:
  /// Construct on GPU from an initialized CPU `PsiformerWavefunction` (matching exact parameters, spins & block layout).
  GpuPsiformer(CudaContext& ctx, const net::PsiformerWavefunction& cpu_wf);

  /// Construct directly from `(SystemSpec, PsiformerConfig, init_seed)` with identical deterministic init to CPU.
  GpuPsiformer(CudaContext& ctx,
               SystemSpec sys,
               net::PsiformerConfig cfg = {},
               std::uint64_t init_seed = 42ULL);

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return orb_spec_.num_states; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return true; }
  std::size_t determinants() const noexcept override { return cfg_.determinants; }

  std::size_t num_params() const noexcept override { return num_params_; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  T* d_params() noexcept override { return d_params_.data(); }
  const T* d_params() const noexcept override { return d_params_.data(); }

  void upload_params(CudaContext& ctx, const double* h_params) override;
  void download_params(CudaContext& ctx, double* h_params) const override;

  const net::PsiformerConfig& config() const noexcept { return cfg_; }
  void set_spins(CudaContext& ctx, std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  void set_state_scale(std::vector<double> scale) { cfg_.state_scale = std::move(scale); }

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_target_alpha,
                                      const T* d_target_beta,
                                      T* d_grad_params_out) const override;

 private:
  void eval_log_psi_chunk(CudaContext& ctx,
                          std::size_t B_c,
                          const T* d_R_c,
                          T* d_sign_c,
                          T* d_log_abs_c) const;

  void eval_jet_chunk(CudaContext& ctx,
                      std::size_t B_c,
                      const T* d_R_c,
                      T* d_sign_c,
                      T* d_log_abs_c,
                      T* d_grad_c,
                      T* d_lap_c,
                      const T* d_metric_c) const;

  void eval_param_grad_chunk(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             const T* d_R_c,
                             const T* d_weights_c,
                             T* d_grad_params_acc,
                             bool first_chunk,
                             DeviceMatrixView<T> d_spring_O_c,
                             DeviceKfacStats<T>* kfac_stats,
                             T* d_sign_c,
                             T* d_log_abs_c) const;

  double eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t B_total,
                                      const T* d_R_c,
                                      const T* d_target_alpha_c,
                                      const T* d_target_beta_c,
                                      T* d_grad_params_acc) const;

  SystemSpec sys_;
  net::PsiformerConfig cfg_;
  std::vector<double> spins_;
  std::size_t d_attn_ = 0;

  net::FeatureLayerSpec feat_spec_;
  net::EnvelopeSpec env_spec_;
  net::JastrowSpec jas_spec_;
  net::OrbitalDetSpec orb_spec_;

  net::PsiformerWavefunction::LinearRef embed_ref_;
  std::vector<net::PsiformerWavefunction::AttentionRef> attn_refs_;
  std::vector<std::pair<net::PsiformerWavefunction::LayerNormRef,
                        net::PsiformerWavefunction::LayerNormRef>> ln_refs_;
  net::PsiformerWavefunction::LayerNormRef final_ln_ref_;
  std::vector<std::vector<net::PsiformerWavefunction::LinearRef>> mlp_refs_;

  int norm_kind_ = 0;
  bool pre_norm_ = false;
  bool post_norm_ = false;
  bool use_final_norm_ = false;

  std::size_t num_params_ = 0;
  std::vector<ParamBlockMeta> blocks_;

  DeviceBuffer<T> d_params_;   ///< `[num_params_]`
  DeviceBuffer<T> d_atoms_;    ///< `[N_atom * 3]`
  DeviceBuffer<T> d_spins_;    ///< `[N_e]`
  DeviceBuffer<T> d_kpoints_;  ///< `[N_k * 3]` (for `kPbcMultiwave`)
  DeviceBuffer<double> d_z_scales_;  ///< `[N_atom]` (ZORA scaling)
};

struct GpuDetDiagnostics {
  std::size_t num_walkers = 0;
  std::size_t num_dets = 0;
  double k_eff_walker = 0.0;
  double k_eff_global = 0.0;
  std::size_t active_dets = 0;
  std::size_t dead_dets = 0;
  double min_delta_logdet = 0.0;
  double sign_cancellation = 0.0;
  std::vector<double> det_log_weights;
  std::vector<double> det_mean_probs;
  std::vector<double> det_median_logdets;
};

/// High-performance CUDA GPU NodusFormer Wavefunction (`T = float` or `double`, `sm_89`):
/// - True 5-plane 1e-sparse Loop Transformer + 8-plane pair-sparse smooth RBF & bounded short-range
///   neural pair Jastrow + factored O(H N^2 d) pair-biased attention + FP64-promoted O(N^3) low-rank
///   backflow determinant (`A = A_1e(g) + P(a) @ V`).
/// - Full KFAC (`RepeatedDenseKronecker`, `ScaleShiftDiagonal`, `Diagonal`), VRAM-resident
///   `d_spring_O` (`[B, P]`), and HF orbital-MSE pretraining VJP.
template <typename T>
class GpuNodusFormer final : public GpuWavefunction<T> {
 public:
  GpuNodusFormer(CudaContext& ctx, const net::NodusFormerWavefunction& cpu_wf);

  GpuNodusFormer(CudaContext& ctx,
                 SystemSpec sys,
                 net::NodusFormerConfig cfg = {},
                 std::uint64_t init_seed = 42ULL);

  ~GpuNodusFormer() override;

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return lay_.num_states; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return true; }
  std::size_t determinants() const noexcept override { return cfg_.determinants; }

  std::size_t num_params() const noexcept override { return num_params_; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  T* d_params() noexcept override { return d_params_.data(); }
  const T* d_params() const noexcept override { return d_params_.data(); }

  void upload_params(CudaContext& ctx, const double* h_params) override;
  void download_params(CudaContext& ctx, double* h_params) const override;
  void on_params_updated() noexcept override;

  const net::NodusFormerConfig& config() const noexcept { return cfg_; }
  void set_spins(CudaContext& ctx, std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  void set_state_scale(std::vector<double> scale) {
    tape_.batch = 0;
    cfg_.state_scale = std::move(scale);
  }

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_states_log_psi_batch(CudaContext& ctx,
                                 std::size_t B,
                                 const T* d_R,
                                 T* d_sign_s_x_b,
                                 T* d_log_abs_s_x_b) const override;

  bool supports_single_electron_batch() const noexcept override;

  void eval_single_electron_batch(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R_base,
                                  std::size_t num_groups,
                                  std::size_t total_moves,
                                  const int* d_group_walker,
                                  const int* d_group_elec,
                                  const int* d_group_q_offsets,
                                  const int* d_move_group,
                                  const T* d_move_pos_3,
                                  T* d_sign_out,
                                  T* d_log_abs_out) const override;

  void eval_val_grad_batch(CudaContext& ctx,
                           std::size_t B,
                           const T* d_R,
                           T* d_sign,
                           T* d_log_abs,
                           T* d_grad_r,
                           const T* d_metric_chol_LT = nullptr) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_states_jet_batch(CudaContext& ctx,
                             std::size_t B,
                             const T* d_R,
                             T* d_sign_s_x_b,
                             T* d_log_abs_s_x_b,
                             T* d_grad_r_s_x_bd,
                             T* d_lap_r_s_x_b,
                             const T* d_metric_chol_LT = nullptr) const override;

  bool supports_states_param_grad() const noexcept override { return lay_.num_states >= 2; }

  void eval_states_param_grad_batch_view(CudaContext& ctx,
                                         std::size_t B,
                                         const T* d_R,
                                         const T* d_state_coeffs_s_x_b,
                                         const T* d_walker_weights,
                                         T* d_grad_params_out,
                                         DeviceMatrixView<T> d_spring_O_out,
                                         DeviceKfacStats<T>* kfac_stats = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_target_alpha,
                                      const T* d_target_beta,
                                      T* d_grad_params_out) const override;

  /// Multi-reference SCF orbital-MSE pretraining (`kdet_scf >= 1` targets per walker,
  /// cyclically matched to `determinants` when `num_states() == 1`).
  double eval_orbitals_mse_grad_multidet_batch(CudaContext& ctx,
                                               std::size_t B,
                                               const T* d_R,
                                               std::size_t kdet_scf,
                                               const T* d_target_alpha,
                                               const T* d_target_beta,
                                               T* d_grad_params_out) const;

  using DetDiagnostics = GpuDetDiagnostics;

  const net::NodusFormerWavefunction::Layout& layout() const noexcept { return lay_; }

  struct GaugeTransformPlan {
    bool applied = false;
    bool scale_env_1e = false;
    bool scale_env_lr = false;
    bool scale_lr_heads = true;
    double alpha_max_shift = 0.0;
    double floor = 0.0;
    double pull = 0.0;
    bool hold_alpha_zero = false;
    std::vector<double> s_k;
    std::vector<double> sqrt_s_k;
    std::vector<double> cbrt_s_k;
    std::vector<double> delta_k;
    std::vector<double> alpha_new;
    std::vector<double> alpha_vel_scale;
    std::vector<std::uint8_t> live_mask;
  };

  DetDiagnostics det_diagnostics(CudaContext& ctx) const;

  void invalidate_eval_caches() noexcept;

  GaugeTransformPlan compute_det_gauge_plan(CudaContext& ctx,
                                            double floor = 0.0,
                                            bool hold_alpha_zero = false,
                                            double pull = 0.0) const;

  /// `mode`: `0`  = primary params (`* c_b`, set `alpha_new`),
  ///         `1`  = EMA / anchor params (`* c_b`, `alpha += delta - shift` with `mode=0` live-mean/max parity),
  ///         `2`  = contravariant velocity / step moment (`* c_b`, `alpha *= alpha_vel_scale`),
  ///         `-1` = covariant gradient 1-form (`* c_b^{-1}`, `alpha *= alpha_vel_scale`),
  ///         `-2` = covariant parameter-space 2nd moment / diagonal Fisher (`* c_b^{-2}`, `alpha *= alpha_vel_scale^2`),
  ///         `-3` = EKFAC eigenbasis diagonal EMA (`* c_b^{-2}` on per-det `Diagonal` / scalar-per-det blocks only).
  void apply_det_gauge_to_buffer(CudaContext& ctx,
                                 T* d_target_params,
                                 const GaugeTransformPlan& plan,
                                 int mode = 0) const;

  void apply_det_gauge_to_buffer_f64(CudaContext& ctx,
                                     double* d_target_params,
                                     const GaugeTransformPlan& plan,
                                     int mode = 1) const;

  GaugeTransformPlan recenter_det_gauge(CudaContext& ctx,
                                        double floor = 0.0,
                                        bool hold_alpha_zero = false,
                                        double pull = 0.0);

  using DetMitosisPlan = net::NodusFormerWavefunction::DetMitosisPlan;

  /// Apply a `DetMitosisPlan` to any device parameter / EMA / velocity buffer (`mode`: 0=params, 1=EMA, 2=vel).
  void apply_det_mitosis_to_buffer(CudaContext& ctx,
                                   T* d_target_params,
                                   const DetMitosisPlan& plan,
                                   int mode = 0) const;

  void apply_det_mitosis_to_buffer_f64(CudaContext& ctx,
                                       double* d_target_params,
                                       const DetMitosisPlan& plan,
                                       int mode = 1) const;

  /// Inspect `det_diagnostics(ctx)` and revive dead determinants (`p_k < min_prob`) by exact
  /// O(eps^2) antithetic parent splitting on `d_params_`.
  DetMitosisPlan mitosis_dead_dets(CudaContext& ctx,
                                   double min_prob = 2.0e-3,
                                   double noise_scale = 0.02,
                                   int max_per_event = 2,
                                   std::uint64_t rng_seed = 0);

  struct CheckpointStats {
    std::size_t reused_walkers = 0;
    std::size_t replayed_backbones = 0;
    std::size_t refactored_matrices = 0;
    std::size_t se_rebuilt_walkers = 0;
    std::size_t se_reused_walkers = 0;
    std::size_t se_updated_walkers = 0;
    std::size_t se_fallback_moves = 0;
  };
  CheckpointStats checkpoint_stats() const noexcept { return checkpoint_stats_; }

 private:
  struct LayerTape {
    DeviceBuffer<T> pre, post;
    std::vector<DeviceBuffer<T>> mlp;
  };
  struct AttentionTape {
    DeviceBuffer<T> q, k, v, probabilities, attn_out, attended, tanh, pre, post;
  };
  struct JetTape {
    std::size_t batch = 0, state = 0;
    cudaStream_t stream = nullptr;
    MatmulPrecision precision{};
    DeviceBuffer<T> positions, params, features, g0, inverse, slater_sign, slater_log;
    DeviceBuffer<T> plr, nj_u;
    std::vector<DeviceBuffer<T>> orbitals, lowrank;
    DeviceBuffer<double> weights;
    DeviceBuffer<int> mismatch;
    std::vector<LayerTape> layers;
    std::vector<AttentionTape> attention;

    template <typename U>
    static std::size_t cap_bytes(const DeviceBuffer<U>& buf) noexcept {
      return buf.capacity() * sizeof(U);
    }

    std::size_t reusable_bytes() const noexcept {
      std::size_t total = cap_bytes(positions) + cap_bytes(params) + cap_bytes(features) +
                          cap_bytes(g0) + cap_bytes(inverse) + cap_bytes(slater_sign) +
                          cap_bytes(slater_log) + cap_bytes(plr) + cap_bytes(nj_u) +
                          cap_bytes(weights) + cap_bytes(mismatch);
      for (const auto& buf : orbitals) total += cap_bytes(buf);
      for (const auto& buf : lowrank) total += cap_bytes(buf);
      for (const auto& layer : layers) {
        total += cap_bytes(layer.pre) + cap_bytes(layer.post);
        for (const auto& m : layer.mlp) total += cap_bytes(m);
      }
      for (const auto& att : attention) {
        total += cap_bytes(att.q) + cap_bytes(att.k) + cap_bytes(att.v) +
                 cap_bytes(att.probabilities) + cap_bytes(att.attn_out) +
                 cap_bytes(att.attended) + cap_bytes(att.tanh) +
                 cap_bytes(att.pre) + cap_bytes(att.post);
      }
      return total;
    }

    void release() noexcept {
      batch = 0;
      state = 0;
      stream = nullptr;
      positions = DeviceBuffer<T>{};
      params = DeviceBuffer<T>{};
      features = DeviceBuffer<T>{};
      g0 = DeviceBuffer<T>{};
      inverse = DeviceBuffer<T>{};
      slater_sign = DeviceBuffer<T>{};
      slater_log = DeviceBuffer<T>{};
      plr = DeviceBuffer<T>{};
      nj_u = DeviceBuffer<T>{};
      weights = DeviceBuffer<double>{};
      mismatch = DeviceBuffer<int>{};
      orbitals.clear();
      lowrank.clear();
      layers.clear();
      attention.clear();
    }
  };
  mutable JetTape tape_;
  mutable CheckpointStats checkpoint_stats_;
  bool prepare_tape(CudaContext& ctx, std::size_t batch, const T* R) const;
  bool matches_tape(CudaContext& ctx, std::size_t batch, const T* R) const;
  void invalidate_log_psi_graphs() const noexcept;

  void eval_log_psi_chunk_impl(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t B_c,
                               const T* d_R_c,
                               T* d_sign_c,
                               T* d_log_abs_c,
                               bool all_states = false,
                               std::size_t state_stride = 0) const;

  void eval_log_psi_chunk(CudaContext& ctx,
                          std::size_t B_c,
                          const T* d_R_c,
                          T* d_sign_c,
                          T* d_log_abs_c) const;

  void eval_val_grad_chunk_impl(CudaContext& ctx,
                                DeviceArena& arena,
                                std::size_t B_c,
                                const T* d_R_c,
                                T* d_sign_c,
                                T* d_log_abs_c,
                                T* d_grad_c,
                                const T* d_metric_c) const;

  void eval_val_grad_chunk(CudaContext& ctx,
                           std::size_t B_c,
                           const T* d_R_c,
                           T* d_sign_c,
                           T* d_log_abs_c,
                           T* d_grad_c,
                           const T* d_metric_c) const;

  void eval_jet_chunk(CudaContext& ctx,
                      std::size_t B_c,
                      const T* d_R_c,
                      T* d_sign_c,
                      T* d_log_abs_c,
                      T* d_grad_c,
                      T* d_lap_c,
                      const T* d_metric_c,
                      bool record = false,
                      std::size_t offset = 0,
                      bool all_states = false,
                      std::size_t state_stride = 0) const;

  void eval_jet_batch_impl(CudaContext& ctx,
                           std::size_t B,
                           const T* d_R,
                           T* d_sign,
                           T* d_log_abs,
                           T* d_grad_r,
                           T* d_lap_r,
                           const T* d_metric_chol_LT,
                           bool all_states) const;

  void eval_param_grad_chunk(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             const T* d_R_c,
                             const T* d_weights_c,
                             T* d_grad_params_acc,
                             bool first_chunk,
                             DeviceMatrixView<T> d_spring_O_c,
                             DeviceKfacStats<T>* kfac_stats,
                             T* d_sign_c,
                             T* d_log_abs_c,
                             bool reuse = false,
                             std::size_t offset = 0,
                             const T* d_state_coeffs_c = nullptr,
                             std::size_t state_coeff_stride = 0) const;

  void eval_param_grad_batch_view_impl(CudaContext& ctx,
                                       std::size_t B,
                                       const T* d_R,
                                       const T* d_state_coeffs_s_x_b,
                                       const T* d_walker_weights,
                                       T* d_grad_params_out,
                                       DeviceMatrixView<T> d_spring_O_out,
                                       DeviceKfacStats<T>* kfac_stats,
                                       T* d_sign_out,
                                       T* d_log_abs_out) const;

  double eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t B_total,
                                      const T* d_R_c,
                                      const T* d_target_alpha_c,
                                      const T* d_target_beta_c,
                                      T* d_grad_params_acc,
                                      std::size_t kdet_scf = 1) const;

  SystemSpec sys_;
  net::NodusFormerConfig cfg_;
  net::NodusFormerWavefunction::Layout lay_;
  std::vector<double> spins_;

  std::size_t num_params_ = 0;
  std::vector<ParamBlockMeta> blocks_;

  friend struct detail::NodusFormerAccess;
  int device_id_ = 0;
  DeviceBuffer<T> d_params_;
  DeviceBuffer<T> d_atoms_;
  DeviceBuffer<T> d_spins_;
  DeviceBuffer<T> d_kpoints_;
  DeviceBuffer<double> d_z_scales_;

  mutable DeviceBuffer<double> last_raw_logdets_;
  mutable DeviceBuffer<double> last_signs_k_;
  mutable std::size_t last_raw_logdets_batch_ = 0;

  // Persistent multi-bucket zero-copy CUDA Graph cache for `eval_log_psi_chunk` (MCMC + ECP quad):
  static constexpr int kNumLogPsiBuckets = 4;
  static constexpr int kNumDirectSlots = 17;
  struct DirectLogPsiSlot {
    cudaGraphExec_t exec = nullptr;
    const T* r_ptr = nullptr;
    T* s_ptr = nullptr;
    T* l_ptr = nullptr;
  };
  struct LogPsiGraphBucket {
    DirectLogPsiSlot direct_slots[kNumDirectSlots]{};
    cudaGraphExec_t staging_exec = nullptr;
    cudaStream_t stream = nullptr;
    MatmulPrecision prec = MatmulPrecision::kPedanticFp32;
    std::size_t bc = 0;
    std::size_t state = 0;
    double scale = 0.0;
    std::uint64_t last_use = 0;
    DeviceArena arena{64ULL << 20};
    DeviceBuffer<T> staging_R;
    DeviceBuffer<T> staging_sign;
    DeviceBuffer<T> staging_log;
  };
  mutable LogPsiGraphBucket log_psi_buckets_[kNumLogPsiBuckets];
  mutable std::uint64_t log_psi_lru_tick_ = 0;

  // Persistent multi-bucket zero-copy CUDA Graph cache for `eval_val_grad_chunk` (UNR-MALA / GHMC):
  static constexpr int kNumValGradBuckets = 2;
  struct DirectValGradSlot {
    cudaGraphExec_t exec = nullptr;
    const T* r_ptr = nullptr;
    T* s_ptr = nullptr;
    T* l_ptr = nullptr;
    T* g_ptr = nullptr;
  };
  struct ValGradGraphBucket {
    DirectValGradSlot direct_slots[kNumDirectSlots]{};
    cudaStream_t stream = nullptr;
    MatmulPrecision prec = MatmulPrecision::kPedanticFp32;
    std::size_t bc = 0;
    std::size_t state = 0;
    double scale = 0.0;
    std::uint64_t last_use = 0;
    DeviceArena arena;
  };
  mutable ValGradGraphBucket val_grad_buckets_[kNumValGradBuckets];
  mutable std::uint64_t val_grad_lru_tick_ = 0;
};

/// High-performance CUDA GPU FiR-NodusFormer Wavefunction (`T = float` or `double`):
/// - Smooth p=4 C^2 finite-range cutoffs (`en_cutoff`, `ee_cutoff`, optional `envelope_cutoff`, `jastrow_cutoff`),
/// - Strictly 1-hop cutoff-sparse self-anchored Fast-Slow Loop Attention (`attn_l0` + `dense_steps`)
///   with factored singularity-free quotient-rule Forward-Laplacian over active `(N_e + E)` Jacobian slots,
/// - Sparse-row low-rank Slater determinant (`A = A_1e(g) + P(a) V`, reusing `nf_slater` FP64-rescued LU+inv),
/// - Cutoff-sparse 8-plane neural pair Jastrow + FiRE O(N) spin-separated global register cross-attention Jastrow,
/// - Zero-D2H-sync fixed-cap CUDA Graph caching for `eval_log_psi`/`eval_val_grad` (with exact-CSR overflow fallback)
///   and exact compacted-edge cuBLAS GEMMs for `eval_jet`, `eval_param_grad`, and `eval_orbitals_mse_grad`.
template <typename T>
class GpuFirNodusFormer final : public GpuWavefunction<T> {
 public:
  GpuFirNodusFormer(CudaContext& ctx, const net::FirNodusFormerWavefunction& cpu_wf);

  GpuFirNodusFormer(CudaContext& ctx,
                    SystemSpec sys,
                    net::FirNodusFormerConfig cfg = {},
                    std::uint64_t init_seed = 42ULL);

  ~GpuFirNodusFormer() override;

  const SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_states() const noexcept override { return lay_.num_states; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return true; }
  std::size_t determinants() const noexcept override { return cfg_.determinants; }

  std::size_t num_params() const noexcept override { return num_params_; }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  T* d_params() noexcept override { return d_params_.data(); }
  const T* d_params() const noexcept override { return d_params_.data(); }

  void upload_params(CudaContext& ctx, const double* h_params) override;
  void download_params(CudaContext& ctx, double* h_params) const override;
  void on_params_updated() noexcept override;

  const net::FirNodusFormerConfig& config() const noexcept { return cfg_; }
  const net::FirNodusFormerWavefunction::Layout& layout() const noexcept { return lay_; }
  void set_spins(CudaContext& ctx, std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  void set_state_scale(std::vector<double> scale) {
    tape_.batch = 0;
    cfg_.state_scale = std::move(scale);
  }

  struct CheckpointStats {
    std::size_t reused_walkers = 0;
    std::size_t replayed_backbones = 0;
    std::size_t refactored_matrices = 0;
  };
  CheckpointStats checkpoint_stats() const noexcept { return checkpoint_stats_; }

  std::size_t ee_neighbor_cap() const noexcept { return ee_nbr_cap_; }
  std::size_t en_neighbor_cap() const noexcept { return en_nbr_cap_; }
  std::uint64_t overflow_fallback_count() const noexcept { return overflow_fallback_count_; }
  void reset_overflow_fallback_count() const noexcept { overflow_fallback_count_ = 0; }

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_val_grad_batch(CudaContext& ctx,
                           std::size_t B,
                           const T* d_R,
                           T* d_sign,
                           T* d_log_abs,
                           T* d_grad_r,
                           const T* d_metric_chol_LT = nullptr) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_target_alpha,
                                      const T* d_target_beta,
                                      T* d_grad_params_out) const override;

 private:
  enum class TapeLevel : std::uint8_t { kNone = 0, kSlater = 1, kBackbone = 2, kFull = 3 };
  struct FirLayerTape {
    DeviceBuffer<T> pre;   ///< `[B * ne * d_g]` (when `use_layer_norm`)
    DeviceBuffer<T> post;  ///< `[B * ne * d_g]`
  };
  struct FirCsrChunk {
    std::size_t b0 = 0;
    std::size_t B_c = 0;
    std::size_t E_dir_total = 0;
    std::size_t E_u_total = 0;
    std::size_t E_en_total = 0;
    std::size_t E_jas_dir_total = 0;
    std::size_t E_jas_u_total = 0;
    std::size_t ch0_n_el = 0;
    std::size_t n_nb_ch0 = SIZE_MAX;
    std::size_t n_nb_ch1 = SIZE_MAX;
    bool has_en_cutoff = false;
    bool has_sep_jas = false;
    std::size_t* ee_row_ptr = nullptr;
    int* ee_col_idx = nullptr;
    int* ee_edge_w = nullptr;
    int* ee_edge_src = nullptr;
    std::size_t* ee_rev_edge = nullptr;
    std::size_t* ee_edge_to_upair = nullptr;
    std::size_t* ee_u_row_ptr = nullptr;
    int* ee_upair_w = nullptr;
    std::uint32_t* ee_upair_ab = nullptr;
    std::size_t* ee_upair_to_fwd = nullptr;
    std::size_t* en_row_ptr = nullptr;
    int* en_col_idx = nullptr;
    int* en_edge_bi = nullptr;
    std::size_t* jas_row_ptr = nullptr;
    int* jas_col_idx = nullptr;
    std::size_t* jas_edge_to_upair = nullptr;
    std::size_t* jas_u_row_ptr = nullptr;
    int* jas_upair_w = nullptr;
    std::uint32_t* jas_upair_ab = nullptr;
  };
  struct FirJetTape {
    std::size_t batch = 0;
    std::size_t allocated_batch = 0;
    std::size_t state = 0;
    TapeLevel level = TapeLevel::kNone;
    bool inv_is_transposed = false;
    bool has_env1 = false;
    bool has_env_lr = false;
    bool has_csr = false;
    std::size_t csr_budget_bytes = 0;
    std::size_t csr_used_bytes = 0;
    cudaStream_t stream = nullptr;
    MatmulPrecision precision{};
    DeviceBuffer<T> positions;  ///< `[B * 3 * ne]`
    DeviceBuffer<T> params;     ///< `[num_params_]`
    DeviceBuffer<int> mismatch; ///< `[1]`
    // Backbone tier (hidden MLP activations recomputed on-the-fly in VJP -> 36% smaller!):
    DeviceBuffer<T> g0;                      ///< `[B * ne * d_g]`
    std::vector<FirLayerTape> layers;        ///< `[num_layers]`
    std::vector<DeviceBuffer<T>> a_post;     ///< `[1 + n_dense]` of `[B * ne * d_a]`
    std::vector<DeviceBuffer<T>> da_prenorm; ///< `[n_dense]` of `[B * ne * d_a]` (if `use_layer_norm`)
    // Slater tier:
    DeviceBuffer<T> plr;            ///< `[B * K_det * ne * rank]`
    DeviceBuffer<T> ainv;           ///< `[B * K_det * ne * ne]` (`(A^{-1})^T`)
    DeviceBuffer<double> signs_k;   ///< `[B * K_det]`
    DeviceBuffer<double> logdets_k; ///< `[B * K_det]`
    // Optional isotropic envelope value caches (skip `env_iso_cutoff_primal` in `eval_param_grad`):
    std::vector<DeviceBuffer<T>> env1;    ///< `[n_ch]` of `[B * ns * K_det * ne]` (`num_states==1`)
    std::vector<DeviceBuffer<T>> env_lr;  ///< `[n_ch]` of `[B * ns * k_tot * rank]`
    // Optional per-chunk ExactCsrGraphs cache (skips CSR rebuild & host syncs in `eval_param_grad`):
    std::unique_ptr<DeviceArena> csr_arena;
    std::vector<FirCsrChunk> csr_chunks;

    template <typename U>
    static std::size_t cap_bytes(const DeviceBuffer<U>& buf) noexcept {
      return buf.capacity() * sizeof(U);
    }

    std::size_t reusable_bytes() const noexcept {
      std::size_t total = cap_bytes(positions) + cap_bytes(params) + cap_bytes(mismatch) +
                          cap_bytes(g0) + cap_bytes(plr) + cap_bytes(ainv) +
                          cap_bytes(signs_k) + cap_bytes(logdets_k);
      for (const auto& layer : layers) {
        total += cap_bytes(layer.pre) + cap_bytes(layer.post);
      }
      for (const auto& a : a_post) total += cap_bytes(a);
      for (const auto& a : da_prenorm) total += cap_bytes(a);
      for (const auto& e : env1) total += cap_bytes(e);
      for (const auto& e : env_lr) total += cap_bytes(e);
      if (csr_arena) total += csr_arena->total_capacity_bytes();
      return total;
    }

    void release() noexcept {
      batch = 0;
      allocated_batch = 0;
      state = 0;
      level = TapeLevel::kNone;
      inv_is_transposed = false;
      has_env1 = false;
      has_env_lr = false;
      has_csr = false;
      csr_budget_bytes = 0;
      csr_used_bytes = 0;
      stream = nullptr;
      positions = DeviceBuffer<T>{};
      params = DeviceBuffer<T>{};
      mismatch = DeviceBuffer<int>{};
      g0 = DeviceBuffer<T>{};
      layers.clear();
      a_post.clear();
      da_prenorm.clear();
      plr = DeviceBuffer<T>{};
      ainv = DeviceBuffer<T>{};
      signs_k = DeviceBuffer<double>{};
      logdets_k = DeviceBuffer<double>{};
      env1.clear();
      env_lr.clear();
      csr_chunks.clear();
      csr_arena.reset();
    }
  };
  mutable FirJetTape tape_;
  mutable CheckpointStats checkpoint_stats_;

  TapeLevel prepare_tape(CudaContext& ctx, std::size_t batch, const T* d_R) const;
  TapeLevel matches_tape(CudaContext& ctx, std::size_t batch, const T* d_R) const;
  void maybe_release_idle_caches(CudaContext& ctx, std::size_t min_free_bytes) const;
  void invalidate_graphs(bool free_arenas = true) const noexcept;

  void eval_log_psi_chunk_impl(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t B_c,
                               const T* d_R_c,
                               T* d_sign_c,
                               T* d_log_abs_c) const;

  void eval_log_psi_chunk_exact_csr(CudaContext& ctx,
                                    DeviceArena& arena,
                                    std::size_t B_c,
                                    const T* d_R_c,
                                    T* d_sign_c,
                                    T* d_log_abs_c) const;

  void eval_log_psi_chunk(CudaContext& ctx,
                          std::size_t B_c,
                          const T* d_R_c,
                          T* d_sign_c,
                          T* d_log_abs_c) const;

  void eval_val_grad_chunk_impl(CudaContext& ctx,
                                DeviceArena& arena,
                                std::size_t B_c,
                                const T* d_R_c,
                                T* d_sign_c,
                                T* d_log_abs_c,
                                T* d_grad_c,
                                const T* d_metric_c) const;

  void eval_val_grad_chunk_exact_csr(CudaContext& ctx,
                                     DeviceArena& arena,
                                     std::size_t B_c,
                                     const T* d_R_c,
                                     T* d_sign_c,
                                     T* d_log_abs_c,
                                     T* d_grad_c,
                                     const T* d_metric_c) const;

  void eval_val_grad_chunk(CudaContext& ctx,
                           std::size_t B_c,
                           const T* d_R_c,
                           T* d_sign_c,
                           T* d_log_abs_c,
                           T* d_grad_c,
                           const T* d_metric_c) const;

  void eval_jet_chunk(CudaContext& ctx,
                      std::size_t B_c,
                      const T* d_R_c,
                      T* d_sign_c,
                      T* d_log_abs_c,
                      T* d_grad_c,
                      T* d_lap_c,
                      const T* d_metric_c,
                      TapeLevel record_level = TapeLevel::kNone,
                      std::size_t offset = 0) const;

  void eval_param_grad_chunk(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             const T* d_R_c,
                             const T* d_weights_c,
                             T* d_grad_params_acc,
                             bool first_chunk,
                             DeviceMatrixView<T> d_spring_O_c,
                             DeviceKfacStats<T>* kfac_stats,
                             T* d_sign_c,
                             T* d_log_abs_c,
                             TapeLevel reuse_level = TapeLevel::kNone,
                             std::size_t offset = 0,
                             const FirCsrChunk* cached_csr = nullptr) const;

  double eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t B_total,
                                      const T* d_R_c,
                                      const T* d_target_alpha_c,
                                      const T* d_target_beta_c,
                                      T* d_grad_params_acc) const;

  SystemSpec sys_;
  net::FirNodusFormerConfig cfg_;
  net::FirNodusFormerWavefunction::Layout lay_;
  std::vector<double> spins_;

  std::size_t num_params_ = 0;
  std::vector<ParamBlockMeta> blocks_;

  std::size_t ee_nbr_cap_ = 0;
  std::size_t en_nbr_cap_ = 0;
  std::size_t ee_upair_cap_ = 0;
  std::size_t jas_upair_cap_ = 0;
  bool graph_can_overflow_ = false;

  friend struct detail::FirNodusFormerAccess;
  DeviceBuffer<T> d_params_;
  DeviceBuffer<T> d_atoms_;
  DeviceBuffer<T> d_spins_;
  DeviceBuffer<T> d_z_scales_;
  DeviceBuffer<int> d_overflow_flag_;
  mutable DeviceBuffer<int> d_chunk_overflow_flags_;
  mutable PinnedHostBuffer<int> h_chunk_overflow_flags_;
  mutable std::uint64_t overflow_fallback_count_ = 0;

  // Persistent multi-bucket zero-copy CUDA Graph cache for fixed-cap `eval_log_psi_chunk`:
  static constexpr int kNumLogPsiBuckets = 4;
  static constexpr int kNumDirectSlots = 17;
  struct DirectLogPsiSlot {
    cudaGraphExec_t exec = nullptr;
    const T* r_ptr = nullptr;
    T* s_ptr = nullptr;
    T* l_ptr = nullptr;
  };
  struct LogPsiGraphBucket {
    DirectLogPsiSlot direct_slots[kNumDirectSlots]{};
    cudaGraphExec_t staging_exec = nullptr;
    cudaStream_t stream = nullptr;
    MatmulPrecision prec = MatmulPrecision::kPedanticFp32;
    std::size_t bc = 0;
    std::size_t state = 0;
    double scale = 0.0;
    std::uint64_t last_use = 0;
    std::unique_ptr<DeviceArena> arena;  ///< Lazily allocated & releasable on invalidation / VRAM pressure.
    DeviceBuffer<T> staging_R;
    DeviceBuffer<T> staging_sign;
    DeviceBuffer<T> staging_log;
  };
  mutable LogPsiGraphBucket log_psi_buckets_[kNumLogPsiBuckets];
  mutable std::uint64_t log_psi_lru_tick_ = 0;

  // Persistent zero-copy CUDA Graph cache for fixed-cap `eval_val_grad_chunk` (UNR-MALA / GHMC):
  struct DirectValGradSlot {
    cudaGraphExec_t exec = nullptr;
    const T* r_ptr = nullptr;
    T* s_ptr = nullptr;
    T* l_ptr = nullptr;
    T* g_ptr = nullptr;
  };
  mutable DirectValGradSlot val_grad_direct_slots_[kNumDirectSlots]{};
  mutable cudaStream_t val_grad_graph_stream_ = nullptr;
  mutable MatmulPrecision val_grad_graph_prec_ = MatmulPrecision::kPedanticFp32;
  mutable std::size_t val_grad_graph_bc_ = 0;
  mutable std::size_t val_grad_graph_state_ = 0;
  mutable double val_grad_graph_scale_ = 0.0;
  mutable std::unique_ptr<DeviceArena> val_grad_graph_arena_;
};

}  // namespace ferminet::cuda
