#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ferminet/cuda/wavefunction.hpp"
#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_SCOPED_EMPTY_EXTENSION 1
#define __extension__
#endif
#include "ferminet/net/ferminet.hpp"
#include "ferminet/net/lapnet.hpp"
#include "ferminet/net/nodusformer.hpp"
#include "ferminet/net/psiformer.hpp"
#ifdef FERMINET_CUDA_SCOPED_EMPTY_EXTENSION
#undef __extension__
#undef FERMINET_CUDA_SCOPED_EMPTY_EXTENSION
#endif

namespace ferminet::cuda {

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

  bool supports_single_electron() const noexcept override { return num_states() == 1; }
  std::unique_ptr<GpuElectronTrials<T>> begin_electron_trials(
      CudaContext& ctx, std::size_t batch, const T* positions) const override;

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

  const net::NodusFormerConfig& config() const noexcept { return cfg_; }
  void set_spins(CudaContext& ctx, std::vector<double> spins);
  const std::vector<double>& spins() const noexcept { return spins_; }
  void set_state_scale(std::vector<double> scale) { tape_.batch = 0; cfg_.state_scale = std::move(scale); }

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

  struct CheckpointStats {
    std::size_t reused_walkers = 0;
    std::size_t replayed_backbones = 0;
    std::size_t refactored_matrices = 0;
  };
  CheckpointStats checkpoint_stats() const noexcept { return checkpoint_stats_; }

 private:
  struct LayerTape {
    DeviceBuffer<T> pre, post;
    std::vector<DeviceBuffer<T>> mlp;
  };
  struct AttentionTape {
    DeviceBuffer<T> q, k, v, probabilities, input, attended, tanh, pre, post;
  };
  struct JetTape {
    std::size_t batch = 0, state = 0;
    cudaStream_t stream = nullptr;
    MatmulPrecision precision{};
    DeviceBuffer<T> positions, params, features, g0, inverse, slater_sign, slater_log;
    DeviceBuffer<T> pair_features, plr, nj_u, nj_input, nj_hidden, nj_dz;
    std::vector<DeviceBuffer<T>> orbitals, lowrank;
    DeviceBuffer<double> weights;
    DeviceBuffer<int> mismatch;
    std::vector<LayerTape> layers;
    std::vector<AttentionTape> attention;
  };
  mutable JetTape tape_;
  mutable CheckpointStats checkpoint_stats_;
  bool prepare_tape(CudaContext&, std::size_t, const T*) const;
  bool matches_tape(CudaContext&, std::size_t, const T*) const;
  void invalidate_log_psi_graphs() const noexcept;

  struct ElectronTrials;
  void eval_log_psi_chunk_impl(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t B_c,
                               const T* d_R_c,
                               T* d_sign_c,
                               T* d_log_abs_c, ElectronTrials* trials = nullptr,
                               std::size_t offset = 0, int electron = -1,
                               const int2* indices = nullptr) const;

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
                      const T* d_metric_c, bool record, std::size_t offset) const;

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
                             T* d_log_abs_c, bool reuse, std::size_t offset) const;

  double eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t B_total,
                                      const T* d_R_c,
                                      const T* d_target_alpha_c,
                                      const T* d_target_beta_c,
                                      T* d_grad_params_acc) const;

  SystemSpec sys_;
  net::NodusFormerConfig cfg_;
  net::NodusFormerWavefunction::Layout lay_;
  std::vector<double> spins_;

  std::size_t num_params_ = 0;
  std::vector<ParamBlockMeta> blocks_;

  DeviceBuffer<T> d_params_;
  DeviceBuffer<T> d_atoms_;
  DeviceBuffer<T> d_spins_;
  DeviceBuffer<T> d_kpoints_;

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

  // Persistent zero-copy CUDA Graph cache for fixed-shape `eval_val_grad_chunk` (UNR-MALA / GHMC):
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
  mutable DeviceArena val_grad_graph_arena_;
};

}  // namespace ferminet::cuda
