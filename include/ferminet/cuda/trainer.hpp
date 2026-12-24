#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/core_hole.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/opt_second_order.hpp"
#include "ferminet/cuda/relativistic.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/spinor.hpp"
#include "ferminet/cuda/symmetry.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#include "ferminet/opt/lifecycle_controller.hpp"

#if !defined(__CUDACC__)
#include "ferminet/cuda/comm.hpp"
#include "ferminet/cuda/excited.hpp"
#include "ferminet/train/trainer.hpp"
#endif

namespace ferminet::cuda {

enum class CudaPrecision {
  kFp32 = 0,          ///< Standard IEEE-754 FP32 (`CUBLAS_DEFAULT_MATH`) + FP64-promoted Slater/Gram/EMA
  kFp64 = 1,          ///< Full IEEE-754 FP64 throughout
  kTf32 = 2,          ///< TensorCore TF32 matmuls (`CUBLAS_TF32_TENSOR_OP_MATH`) + FP64-promoted Slater/Gram
  kPedanticFp32 = 3,  ///< Bit-strict unfused IEEE-754 FP32 (`CUBLAS_PEDANTIC_MATH`)
};

CudaPrecision parse_cuda_precision(const std::string& s);
const char* cuda_precision_name(CudaPrecision p) noexcept;

struct GpuTrainerOptions {
  std::uint64_t seed = 42;
  int device_id = 0;
  /// Optional list of CUDA device ordinals for single-node multi-GPU walker data parallelism.
  /// Empty defaults to `{device_id}` (100% backward-compatible single-GPU fast path).
  std::vector<int> device_ids{};
  CudaPrecision precision = CudaPrecision::kFp32;
  bool verbose = true;
  int print_every = 10;
  bool write_outputs = true;
  std::size_t workspace_bytes = 0;  ///< Optional per-chunk scratch target, zero uses available VRAM.
  std::size_t arena_bytes = 256ULL * 1024ULL * 1024ULL;
  /// Threshold above which `B * P * sizeof(T)` switches from persistent dense `[B, P]` VRAM reuse
  /// (`step_from_centered_energy_inplace`) to streaming `step_column_sharded` (`12 GiB` default).
  std::size_t spring_max_dense_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
};

struct LandscapeTelemetry {
  double current_alpha = 2.0;
  double last_mcmc_alpha = 2.0;
  double last_is_ess_norm = 1.0;
  double last_is_kl = 0.0;
  double last_vee_scale = 1.0;
  double last_vee_soft_eps = 0.0;
  int last_off_policy_steps_executed = 1;
  std::int64_t total_off_policy_rollbacks = 0;
  std::int64_t total_off_policy_early_stops = 0;
  std::int64_t total_adaptive_rejuv_triggers = 0;
  double last_ema_energy = 0.0;
  bool has_ema_energy = false;
  // Round-2 #R2 PT-Tempering telemetry:
  double pt_gamma = 1.0;
  double last_pt_swap_rate = 0.0;
  double pt_min_alpha = 2.0;
  std::int64_t pt_total_swaps_accepted = 0;
  std::int64_t pt_total_swaps_attempted = 0;
};

namespace detail {
/// Device helper blending `(1 - scf_frac) * ln|Psi_NN| + scf_frac * ln|Psi_SCF|` for HF pretraining.
template <typename T>
void blend_pretrain_log_psi_cuda(CudaContext& ctx,
                                 std::size_t B,
                                 double scf_fraction,
                                 const T* d_nn_sign,
                                 const T* d_nn_log,
                                 const T* d_scf_sign,
                                 const T* d_scf_log,
                                 T* d_out_sign,
                                 T* d_out_log);
/// Device helper gathering `r` walker rows (`[r, D]`) from `d_R_full` (`[B, D]`) using `d_indices[0..r-1]`.
template <typename T>
void gather_walker_rows_cuda(CudaContext& ctx,
                             std::size_t r,
                             std::size_t D,
                             const T* d_R_full,
                             const std::size_t* d_indices,
                             T* d_R_sub_out);

template <typename T>
void cast_f64_to_t_cuda(CudaContext& ctx,
                        std::size_t n,
                        const double* d_src_f64,
                        T* d_dst_t);

void mean_f64_columns_cuda(CudaContext& ctx,
                           std::size_t B,
                           std::size_t cols,
                           const double* d_mat_b_x_cols,
                           double* h_means_out);

/// Device-side FP64 EMA parameter update: `ema = init ? p : decay * ema + (1 - decay) * p`.
template <typename T>
void update_ema_params_f64_cuda(CudaContext& ctx,
                                std::size_t n,
                                double decay,
                                const T* d_params,
                                double* d_ema_f64_inout,
                                bool initialize);

/// Device-side exact linear combination `out = w_a * a + w_b * b` of two `DeviceKfacStats<T>`.
template <typename T>
void combine_kfac_stats_cuda(CudaContext& ctx,
                             double w_a,
                             const DeviceKfacStats<T>& a,
                             double w_b,
                             const DeviceKfacStats<T>& b,
                             DeviceKfacStats<T>& out);

/// Compute mean-1 normalized GPU SMC importance weights (`w_b = B * u_b / sum_k u_k`) from
/// `2 * (log|Psi_curr| - log|Psi_prev|)` with optional median-centered upper log-weight clip.
template <typename T>
void compute_smc_weights_mean1_cuda(CudaContext& ctx,
                                    std::size_t B,
                                    const T* d_sign,
                                    const T* d_log_abs,
                                    const double* d_log_psi_prev,
                                    double log_weight_clip,
                                    T* d_weights_out,
                                    double* d_weights_f64_out = nullptr);
}  // namespace detail

#if !defined(__CUDACC__)

/// 100% VRAM-resident end-to-end GPU VMC trainer (`T = float` for `fp32`/`tf32`, `T = double` for `fp64`):
///   - Zero per-step `[B, D]`, `[P]`, or `[B, P]` PCIe copies across pretraining, burn-in, and VMC steps.
///   - Host STO-3G Hartree-Fock (`< 5 ms`) -> GPU `GpuScfTarget<T>` + `eval_orbitals_mse_grad_batch` + `GpuAdamOptimizer`.
///   - Persistent `d_spring_O_ [B, P]` reuse for `GpuSpringOptimizer` (with automatic `step_column_sharded`
///     fallback when `B * P * sizeof(T) > spring_max_dense_bytes`, preventing OOM at `B = 4096, P = 1.7M`).
///   - Exact `.npz` checkpoint interchangeability with CPU `train::Trainer`.
template <typename T>
class GpuTrainer {
 public:
  explicit GpuTrainer(ferminet::opt::FermiNetConfig cfg, GpuTrainerOptions opts = {});
  ~GpuTrainer();

  GpuTrainer(const GpuTrainer&) = delete;
  GpuTrainer& operator=(const GpuTrainer&) = delete;

  void set_scf_spec(ham::ScfSpec spec);
  void set_fde_spec(const ham::FDEPotentialSpec& spec);
  void update_fde(const ham::FDEPotentialSpec& spec);
  void set_custom_ecp(const std::string& symbol, const ham::ECPAtomSpec& spec);
  void set_custom_ecps(std::unordered_map<std::string, ham::ECPAtomSpec> specs);
  void set_pp_per_element(std::unordered_map<std::string, std::string> pp_map);
  void set_core_hole_spec(ham::CoreOrbitalSpec spec);
  void set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs,
                             std::shared_ptr<const Wavefunction> pretrain_target_ref = nullptr);
  void set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg);
  void set_spinor_ghf_spec(ham::SpinorGhfSpec spec);
  void set_custom_so_ecp_specs(std::unordered_map<std::string, ham::SOECPAtomSpec> specs);

  void initialize();
  bool initialized() const noexcept { return initialized_; }

  vmc::PretrainHistory pretrain(int iterations = -1);
  void burn_in(int steps = -1);
  /// Frozen-parameter curvature EMA warmup (`steps` MCMC sweeps + Kronecker Fisher EMA accumulation).
  void warmup_curvature(int steps = 10);
  train::TrainStepStats step();
  std::vector<train::TrainStepStats> run(
      std::int64_t num_steps = -1,
      const std::function<bool(const train::TrainStepStats&)>& callback = {});

  train::BenchmarkReport benchmark(int iters = 5);
  std::pair<double, double> evaluate_energy();
  /// Evaluate exact Born energy & variance of `ema_params` (if initialized) via importance reweighting
  /// on current walkers without mutating live parameters or walkers; falls back to `evaluate_energy()`.
  std::pair<double, double> evaluate_ema_energy();
  const LandscapeTelemetry& landscape_telemetry() const noexcept { return landscape_telemetry_; }
  ham::CoreHoleBatchSummary evaluate_core_hole();
  GpuDetDiagnostics det_diagnostics();
  GpuPostConvergenceReport evaluate_excited_diagnostics(std::size_t n_energy_samples = 2048,
                                                        std::size_t n_guide_samples = 2048,
                                                        bool promote_fp64 = true);
  /// Evaluate full `S x S` NES-VMC local energy matrix `E[Psi^{-1} H Psi]` in VRAM and diagonalize
  /// (`dgeev`) with jackknife standard errors for individual state energies and excitation gaps.
  /// Preserves live parameters and walkers (zero side effects on training state).
  train::MultiStateEnergyMatrixReport evaluate_energy_matrix(int num_sweeps = 1,
                                                             int mcmc_steps_per_sweep = -1,
                                                             bool use_ema = false,
                                                             bool promote_fp64 = false);

  std::string save_checkpoint(const std::string& dir = "");
  bool restore_checkpoint(const std::string& npz_path);

  // Accessors & explicit host<->VRAM synchronization (only invoked on user/Python/checkpoint request):
  CudaContext& context() noexcept { return ctx_; }
  const CudaContext& context() const noexcept { return ctx_; }
  int num_devices() const noexcept { return static_cast<int>(device_ids_.size()); }
  const std::vector<int>& device_ids() const noexcept { return device_ids_; }
  const ferminet::opt::FermiNetConfig& config() const noexcept { return cfg_; }
  const SystemSpec& system() const noexcept { return sys_; }
  GpuWavefunction<T>& gpu_wavefunction() noexcept { return *wf_; }
  const GpuWavefunction<T>& gpu_wavefunction() const noexcept { return *wf_; }
  const GpuLocalEnergy<T>& gpu_hamiltonian() const noexcept { return *ham_; }

  std::size_t num_params() const noexcept { return wf_ ? wf_->num_params() : 0; }
  std::int64_t current_step() const noexcept { return t_; }
  int sgdr_restores_count() const noexcept { return sgdr_restores_count_; }
  bool sgdr_has_best() const noexcept { return sgdr_has_best_; }
  double sgdr_best_ema_energy() const noexcept { return sgdr_best_ema_energy_; }
  double mcmc_width() const noexcept;
  const std::string& save_dir() const noexcept { return save_dir_; }
  CudaPrecision precision() const noexcept { return opts_.precision; }
  bool is_spinor() const noexcept { return spinor_wf_ != nullptr; }
  bool has_core_hole() const noexcept { return core_hole_eval_ != nullptr; }
  const opt::SecondOrderState* second_order_state() const noexcept {
    return second_order_ ? &second_order_->state() : nullptr;
  }
  const opt::GpuEkSpringOptimizer<T>* ekspring_optimizer() const noexcept {
    return ekspring_.get();
  }
  const opt::GpuKSpringOptimizer<T>* kspring_optimizer() const noexcept {
    return kspring_.get();
  }
  const opt::GpuKfacOptimizer<T>* kfac_optimizer() const noexcept {
    return kfac_.get();
  }
  std::size_t symm_cache_hits() const noexcept;
  std::size_t symm_cache_misses() const noexcept;
  const ferminet::opt::LifecycleController& lifecycle_controller() const noexcept {
    return lifecycle_ctrl_;
  }
  std::string lifecycle_phase_name() const { return std::string(lifecycle_ctrl_.phase_name()); }
  const std::vector<ferminet::opt::LifecycleTransitionEvent>& lifecycle_transitions() const noexcept {
    return lifecycle_ctrl_.transitions();
  }

  core::Tensor<double> download_walkers();
  void upload_walkers(const double* h_walkers_b_x_d, std::size_t count);

  core::Tensor<double> download_spins();
  void upload_spins(const double* h_spins_b_x_ne, std::size_t count);

  std::vector<double> download_params();
  void upload_params(const double* h_params, std::size_t count);
  const std::vector<double>& ema_params() const noexcept;

  std::vector<double> download_local_energies();

 private:
  void build_system_and_hamiltonian();
  void build_wavefunction();
  void build_symmetry_and_observables();
  void build_sampler_and_loss();
  void build_excited_objectives();
  void build_optimizer();
  void init_walkers();
  bool has_local_penalties() const noexcept {
    return symm_penalty_ != nullptr || cfg_.optim.spin_energy != 0.0 || core_hole_eval_ != nullptr;
  }
  double run_mcmc_step(std::uint64_t step_idx,
                       bool should_adapt,
                       bool reuse_cached_psi,
                       double* spin_pmove_out = nullptr,
                       double sampling_alpha = 2.0,
                       const double* d_alpha_per_walker = nullptr,
                       vmc::SamplerDiagnostics* diag_out = nullptr);

  struct StepPhaseContext {
    std::chrono::steady_clock::time_point t_step0{};
    std::uint64_t step_idx = 0;
    std::size_t B = 0;
    std::size_t P = 0;
    std::size_t D = 0;
    bool allow_landscape = false;
    bool lifecycle_active = false;
    ferminet::opt::LifecycleStepControl lc_ctrl{};
    double alpha_t = 2.0;
    double ess_target_t = 1.0;
    bool in_anneal_window = false;
    bool tempered_active_this_step = false;
    int pt_L = 0;
    bool pt_in_ctrl_window = false;
    bool pt_active_this_step = false;
    double pt_gamma_t = 1.0;
    std::vector<double> h_pt_rung_alphas;
    double pmove = 0.0;
    double spin_pmove = 0.0;
    double ess_ratio = 1.0;
    bool smc_resampled = false;
    double steps_taken = 0.0;
    bool smc_weights_active = false;
    double mcmc_ms = 0.0;
    train::TrainStepStats st{};
    bool grad_cached = false;
    bool rolled_back = false;
    const T* ema_sampling_log_abs = nullptr;
  };

  void step_prepare_landscape_and_pt_phase(StepPhaseContext& sctx);
  void step_mcmc_and_pt_phase(StepPhaseContext& sctx);
  void step_spinor_phase(StepPhaseContext& sctx);
  bool step_excited_objectives_phase(StepPhaseContext& sctx);
  void step_standard_energy_clip_and_opt_phase(StepPhaseContext& sctx);
  void step_standard_optimizer_phase(
      StepPhaseContext& sctx,
      int inner_m,
      bool single_state,
      bool use_is_weights,
      bool use_ek_ps_clip_e,
      const T* d_opt_energy,
      const T* d_w_active,
      const double* d_w_f64_active,
      const GpuLossStats& lstats,
      double& ps_base_mean,
      bool& ran_second_order_step,
      double& max_step_fs,
      double& min_rnc_ess);
  void step_finalize_and_log_phase(StepPhaseContext& sctx);
  void run_burn_in_sweeps(int n, std::uint64_t seed_base, const char* label);
  void run_pending_restore_warmup();
  void reset_optimizer_velocity();
  void sgdr_set_horizon(std::int64_t horizon);
  void round2_set_horizon(std::int64_t horizon);
  bool homotopy_deformed_at_step(std::int64_t step_t) const noexcept;
  void sgdr_begin_step_check();
  void sgdr_end_step_update(const train::TrainStepStats& st,
                            bool rolled_back,
                            bool step_was_homotopy_deformed);
  void save_good_snapshot();
  void rollback_to_good_snapshot(const char* reason);
  void evaluate_relativistic_observables_gpu(std::uint64_t step_idx,
                                             bool grad_cached,
                                             train::TrainStepStats& st);
  ferminet::opt::CheckpointPayload make_checkpoint_payload();
  void log_step(const train::TrainStepStats& st);
  void sync_ema_params_to_host() const noexcept;
  std::pair<double, double> evaluate_ema_energy_impl(const T* d_sampling_log_abs);

  // Single-node multi-GPU walker data parallelism (`shards_` empty when `num_devices() == 1`):
  struct GpuShard;
  bool multi_gpu_active() const noexcept { return !shards_.empty(); }
  void validate_multi_gpu_config_pre_build() const;
  void build_multi_gpu_shards();
  void wire_multi_gpu_exec_hooks() noexcept;
  void clear_multi_gpu_exec_hooks() noexcept;
  void sync_all_shards() const;
  void broadcast_params_to_shards();
  void invalidate_all_sampler_caches(bool clear_momentum_and_prev = false) noexcept;
  void sync_sampler_state_to_shards() noexcept;
  void set_all_vee_homotopy(double vee_scale, double vee_soft_eps) noexcept;
  void eval_local_energy_parallel(std::uint64_t base_seed,
                                  std::uint64_t step_idx,
                                  T* d_E_L_out,
                                  T* d_log_abs_out = nullptr,
                                  T* d_sign_out = nullptr);
  void eval_param_grad_parallel(const T* d_grad_weights_global,
                                T* d_grad_out,
                                DeviceKfacStats<T>* kfac_stats_out);
  void eval_spring_scores_parallel(T* d_spring_O_global);
  void eval_subsample_vjp_parallel(std::size_t r,
                                   std::size_t r_oos,
                                   bool need_cov,
                                   bool use_is_weights,
                                   const std::vector<std::size_t>& sub_idx_in,
                                   const std::vector<std::size_t>& oos_idx_in,
                                   std::vector<std::size_t>& sub_counts_out,
                                   std::vector<std::size_t>& oos_counts_out,
                                   std::vector<const T*>& sub_R_ptrs_out,
                                   std::vector<const T*>& oos_R_ptrs_out);
  opt::GpuLogPsiMultiParamsFn<T> make_multi_log_psi_fn_mgpu(
      std::vector<const T*> d_R_per_rank,
      std::vector<std::size_t> counts_per_rank);
  CudaContext& rank_ctx(int rank) noexcept;
  GpuWavefunction<T>& rank_wf(int rank) noexcept;
  GpuWavefunction<T>& rank_raw_wf(int rank) noexcept;
  GpuLocalEnergy<T>& rank_ham(int rank) noexcept;
  GpuSampler<T>& rank_sampler(int rank) noexcept;
  GpuSamplerState<T>& rank_sampler_state(int rank) noexcept;
  T* rank_d_R(int rank) noexcept;

  ferminet::opt::FermiNetConfig cfg_;
  GpuTrainerOptions opts_;
  std::vector<int> device_ids_;
  CudaContext ctx_;
  bool initialized_ = false;
  bool init_warmup_done_ = false;

  SystemSpec sys_;
  std::size_t num_states_ = 1;
  std::size_t sample_coord_dim_ = 0;
  std::unique_ptr<ham::LocalEnergyEvaluator> cpu_ham_;
  std::unique_ptr<GpuLocalEnergy<T>> ham_;
  std::unique_ptr<GpuRelativisticEngine<T>> rel_engine_;

  std::shared_ptr<Wavefunction> cpu_wf_init_;
  std::shared_ptr<GpuWavefunction<T>> inner_gpu_wf_;
  std::shared_ptr<GpuWavefunction<T>> raw_wf_;
  std::shared_ptr<GpuWavefunction<T>> base_wf_;
  std::shared_ptr<GpuWavefunction<T>> wf_;
  GpuSpinorWavefunction<T>* spinor_wf_ = nullptr;
  GpuLogPsiBatchFn<T> log_psi_fn_;
  GpuJetBatchFn<T> jet_fn_;
  GpuValGradBatchFn<T> val_grad_fn_;
  GpuSingleElectronBatchFn<T> se_fn_;

  std::unique_ptr<GpuSymmetryPenalty<T>> symm_penalty_;
  std::unique_ptr<GpuSymmetryObservable<T>> symm_obs_;
  GpuSymmetryEvalCache<T> symm_cache_;
  std::unique_ptr<GpuS2Evaluator<T>> s2_eval_;
  std::optional<ham::CoreOrbitalSpec> core_hole_spec_;
  std::unique_ptr<GpuCoreHoleProjector<T>> core_hole_eval_;
  ham::LambdaSchedule core_hole_schedule_{};

  bool has_scf_spec_ = false;
  ham::ScfSpec scf_spec_;
  std::unique_ptr<GpuScfTarget<T>> scf_target_;
  std::optional<ham::FDEPotentialSpec> fde_spec_;
  std::unordered_map<std::string, ham::ECPAtomSpec> custom_ecp_specs_;
  std::unordered_map<std::string, std::string> pp_per_element_;
  bool has_ghf_spec_ = false;
  ham::SpinorGhfSpec ghf_spec_;
  std::unordered_map<std::string, ham::SOECPAtomSpec> custom_so_ecp_specs_;
  std::unique_ptr<GpuSpinorGhfTarget<T>> ghf_target_;

  std::vector<std::shared_ptr<const Wavefunction>> anchor_refs_;
  std::shared_ptr<const Wavefunction> pretrain_target_ref_;
  std::optional<vmc::PointGroupSymmetryConfig> explicit_symm_cfg_;
  std::optional<vmc::PointGroupSymmetryConfig> active_symm_cfg_;
  std::vector<std::shared_ptr<const void>> gpu_anchor_owners_;
  std::shared_ptr<GpuRefWavefunction<T>> gpu_pretrain_ref_;
  std::unique_ptr<GpuBasisAnchoredEvaluator<T>> anchor_eval_;
  std::unique_ptr<GpuMaxMinEvaluator<T>> maxmin_eval_;
  std::unique_ptr<vmc::MaxMinAnchorOptimizer> maxmin_opt_;
  std::unique_ptr<GpuEnergyOverlapEvaluator<T>> overlap_eval_;

  std::unique_ptr<GpuSampler<T>> sampler_;
  GpuSamplerState<T> sampler_state_;
  std::unique_ptr<GpuSpinorSampler<T>> spinor_sampler_;
  std::unique_ptr<GpuLossClipper<T>> clipper_;
  std::unique_ptr<GpuComplexLossClipper<T>> cplx_clipper_;

  std::string opt_type_ = "none";
  std::unique_ptr<opt::GpuAdamOptimizer<T>> adam_;
  std::unique_ptr<opt::GpuLambOptimizer<T>> lamb_;
  std::unique_ptr<opt::GpuKfacOptimizer<T>> kfac_;
  DeviceKfacStats<T> kfac_stats_;
  DeviceKfacStats<T> kfac_stats_sub_;
  DeviceKfacStats<T> kfac_stats_rem_;
  std::unique_ptr<opt::GpuSpringOptimizer<T>> spring_;
  std::unique_ptr<opt::GpuKSpringOptimizer<T>> kspring_;
  std::unique_ptr<opt::GpuEkSpringOptimizer<T>> ekspring_;
  std::unique_ptr<opt::GpuSecondOrderController<T>> second_order_;
  bool spring_use_sharded_ = false;

  // Persistent VRAM buffers (zero per-step cudaMalloc / PCIe copy):
  DeviceBuffer<T> d_R_;               ///< `[B * sample_coord_dim_]`
  DeviceBuffer<double> d_spins_f64_;  ///< `[B * ne]` dynamical spins (spinor mode)
  DeviceBuffer<T> d_E_L_;             ///< `[B]` bare physical local energy
  DeviceBuffer<T> d_E_eff_;           ///< `[B]` penalized local energy (when ST-VMC / spin penalty active)
  DeviceBuffer<T> d_sign_;            ///< `[B]` cached primal sign for penalties/observables
  DeviceBuffer<T> d_log_abs_;         ///< `[B]` cached primal `ln|Psi|` for penalties/observables
  DeviceBuffer<double> d_ch_n_f64_;   ///< `[B]` per-walker core-hole `N_L(R)` (FP64)
  DeviceBuffer<double> d_ch_excl_f64_;///< `[B]` per-walker `max_chi_excl` (FP64)
  DeviceBuffer<T> d_E_im_t_;          ///< `[B]` (complex SPRING)
  DeviceBuffer<double> d_E_re_f64_;   ///< `[B]` FP64 spinor local energy real
  DeviceBuffer<double> d_E_im_f64_;   ///< `[B]` FP64 spinor local energy imag
  DeviceBuffer<double> d_w_re_f64_;   ///< `[B]` FP64 complex Wirtinger cotangent real
  DeviceBuffer<double> d_w_im_f64_;   ///< `[B]` FP64 complex Wirtinger cotangent imag
  DeviceBuffer<double> d_grad_r_re_f64_; ///< `[B * D]` cached Euclidean spatial grad real
  DeviceBuffer<double> d_grad_r_im_f64_; ///< `[B * D]` cached Euclidean spatial grad imag
  DeviceBuffer<T> d_grad_r_scalar_;   ///< `[B * D]` cached Euclidean spatial grad (scalar ZORA)
  DeviceBuffer<T> d_grad_weights_;    ///< `[B]` `(E_clip - center) / B`
  DeviceBuffer<T> d_spring_eps_bar_;  ///< `[B]` `(E_clip - center) / sqrt(B)`
  DeviceBuffer<T> d_uniform_w_b_;     ///< `[B]` uniform `1.0` walker weights
  DeviceBuffer<T> d_smc_weights_;     ///< `[B]` SMC mean-1 importance weights in `T`
  DeviceBuffer<double> d_smc_weights_f64_; ///< `[B]` SMC mean-1 importance weights in FP64
  DeviceBuffer<T> d_grad_;            ///< `[P]` parameter gradient
  DeviceBuffer<T> d_spring_O_;        ///< `[B * P]` reused score matrix when `<= spring_max_dense_bytes`
  DeviceBuffer<T> d_spring_O_im_;     ///< `[B * P]` reused imag score matrix (spinor SPRING)
  DeviceBuffer<T> d_sub_R_;           ///< `[r * sample_coord_dim_]` subsample walkers for K-SPRING / EK-SPRING
  DeviceBuffer<T> d_oos_R_;           ///< `[r_oos * sample_coord_dim_]` disjoint OOS walkers for EK-SPRING v2 trust region
  DeviceBuffer<T> d_sub_O_;           ///< `[r * P]` compact subsample score matrix (ZERO `[B, P]` VRAM!)
  DeviceBuffer<std::size_t> d_sub_idx_; ///< `[r]` device subsample walker indices
  DeviceBuffer<std::size_t> d_oos_idx_; ///< `[r_oos]` device disjoint OOS walker indices
  DeviceBuffer<std::size_t> d_rem_idx_; ///< `[B - r]` device complement walker indices (split VJP)
  PinnedHostBuffer<std::size_t> h_idx_pinned_; ///< Dedicated pinned staging for async index uploads (never aliases ctx_.staging_ptr)
  DeviceBuffer<T> d_rem_R_;             ///< `[(B - r) * D]` complement walkers (split VJP)
  DeviceBuffer<T> d_sub_w_;             ///< `[r]` subsample walker weights (split VJP)
  DeviceBuffer<T> d_rem_w_;             ///< `[B - r]` complement walker weights (split VJP)
  DeviceBuffer<T> d_grad_rem_;          ///< `[P]` complement parameter gradient (split VJP)
  DeviceBuffer<T> d_last_good_params_;///< `[P]` NaN / symmetry rollback snapshot
  DeviceBuffer<T> d_last_good_R_;     ///< `[B * sample_coord_dim_]` NaN / symmetry rollback snapshot
  DeviceBuffer<double> d_last_good_ema_params_; ///< `[P]` NaN rollback snapshot of FP64 EMA
  DeviceBuffer<T> d_ps_energy_w_;     ///< `[B]` PS-Clip energy Huber weights (EK-SPRING)
  DeviceBuffer<T> d_sgdr_best_params_;///< `[P]` SGDR best-basin parameter snapshot
  DeviceBuffer<T> d_sgdr_best_R_;     ///< `[B * sample_coord_dim_]` SGDR best-basin walkers
  double sgdr_best_ema_energy_ = std::numeric_limits<double>::infinity();
  bool sgdr_has_best_ = false;
  double sgdr_cycle_ema_energy_ = 0.0;
  bool sgdr_cycle_ema_init_ = false;
  int sgdr_cycle_steps_ = 0;
  int sgdr_last_cycle_ = -1;
  int sgdr_restores_count_ = 0;
  std::int64_t sgdr_horizon_ = 0;
  bool has_good_snapshot_ = false;
  bool has_good_ema_snapshot_ = false;
  std::int64_t last_good_step_ = -1;
  double good_var_ema_ = 0.0;
  DeviceBuffer<double> d_ema_params_;   ///< `[P]` VRAM-resident FP64 parameter EMA
  mutable std::vector<double> ema_params_;
  bool ema_initialized_ = false;
  mutable bool ema_host_dirty_ = false;

  // Landscape-deforming & distribution-escaping (`optim.landscape.*`) persistent buffers & state:
  DeviceBuffer<T> d_is_weights_;                ///< `[B]` normalized importance weights `p_b` in `T`
  DeviceBuffer<double> d_is_weights_f64_;       ///< `[B]` normalized importance weights `p_b` in FP64
  DeviceBuffer<double> d_is_base_weights_f64_;  ///< `[B]` base tempered weights `p_b^(0)` (when combining #2 + #7)
  DeviceBuffer<T> d_op_log_abs0_;               ///< `[B]` saved `ln|Psi_{theta_0}(x_b)|` for OP-NP
  DeviceBuffer<T> d_op_prev_params_;            ///< `[P]` saved `theta^{(m-1)}` for OP-NP rollback
  LandscapeTelemetry landscape_telemetry_{};
  std::int64_t landscape_horizon_ = 0;
  std::int64_t round2_horizon_ = 0;
  int pending_extra_mcmc_steps_ = 0;
  bool prev_step_was_tempered_ = false;
  bool prev_step_was_homotopy_deformed_ = false;

  // Round-2 #R2 PT-Tempering persistent buffers & state:
  DeviceBuffer<double> d_pt_alphas_f64_;
  double pt_gamma_ = 1.0;
  bool prev_step_was_pt_ = false;
  bool last_pt_active_ = false;
  int last_pt_rungs_ = 0;
  std::vector<double> last_pt_rung_alphas_;

  // Full-Lifecycle Auto-Phase EK-SPRING controller (`optim.lifecycle.*` / `lifecycle_ekspring`):
  ferminet::opt::LifecycleController lifecycle_ctrl_{};
  bool lifecycle_restored_from_ckpt_ = false;

  std::int64_t t_ = 0;
  int pending_restore_burn_in_ = 0;
  int pending_restore_warmup_steps_ = 0;
  ferminet::opt::EwStats ew_{0.1};
  std::unique_ptr<ferminet::opt::CsvStatsWriter> csv_;
  std::unique_ptr<ferminet::opt::PeriodicCheckpointer> ckpt_;
  std::string save_dir_;

  // Multi-GPU walker data-parallelism state (empty / null when `num_devices() == 1`):
  WalkerPartition walker_partition_{};
  std::vector<double> walker_weights_;
  std::size_t local_batch_size_ = 0;
  std::unique_ptr<DeviceWorkerPool> worker_pool_;
  std::unique_ptr<DeviceComm> comm_;
  std::vector<std::unique_ptr<GpuShard>> shards_;  ///< Replicas for ranks `1 .. G-1`
  std::vector<CudaContext*> shard_ctxs_;           ///< `[&ctx_, shards_[0]->ctx, ...]`
};

/// Type-erased runtime wrapper dispatching `kFp32`/`kTf32` (`GpuTrainer<float>`) or
/// `kFp64` (`GpuTrainer<double>`) for `ferminet_cli` and Python `ferminet_cpp.GpuTrainer`.
class CudaTrainerRunner {
 public:
  explicit CudaTrainerRunner(ferminet::opt::FermiNetConfig cfg, GpuTrainerOptions opts = {});
  ~CudaTrainerRunner();

  CudaTrainerRunner(const CudaTrainerRunner&) = delete;
  CudaTrainerRunner& operator=(const CudaTrainerRunner&) = delete;

  void set_scf_spec(ham::ScfSpec spec);
  void set_fde_spec(const ham::FDEPotentialSpec& spec);
  void update_fde(const ham::FDEPotentialSpec& spec);
  void set_custom_ecp(const std::string& symbol, const ham::ECPAtomSpec& spec);
  void set_custom_ecps(std::unordered_map<std::string, ham::ECPAtomSpec> specs);
  void set_pp_per_element(std::unordered_map<std::string, std::string> pp_map);
  void set_core_hole_spec(ham::CoreOrbitalSpec spec);
  void set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs,
                             std::shared_ptr<const Wavefunction> pretrain_target_ref = nullptr);
  void set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg);
  void set_spinor_ghf_spec(ham::SpinorGhfSpec spec);
  void set_custom_so_ecp_specs(std::unordered_map<std::string, ham::SOECPAtomSpec> specs);
  void initialize();
  bool initialized() const noexcept;

  vmc::PretrainHistory pretrain(int iterations = -1);
  void burn_in(int steps = -1);
  /// Frozen-parameter curvature EMA warmup (`steps` MCMC sweeps + Kronecker Fisher EMA accumulation).
  void warmup_curvature(int steps = 10);
  train::TrainStepStats step();
  std::vector<train::TrainStepStats> run(
      std::int64_t num_steps = -1,
      const std::function<bool(const train::TrainStepStats&)>& callback = {});

  train::BenchmarkReport benchmark(int iters = 5);
  std::pair<double, double> evaluate_energy();
  std::pair<double, double> evaluate_ema_energy();
  const LandscapeTelemetry& landscape_telemetry() const noexcept;
  ham::CoreHoleBatchSummary evaluate_core_hole();
  GpuDetDiagnostics det_diagnostics();
  GpuPostConvergenceReport evaluate_excited_diagnostics(std::size_t n_energy_samples = 2048,
                                                        std::size_t n_guide_samples = 2048,
                                                        bool promote_fp64 = true);
  train::MultiStateEnergyMatrixReport evaluate_energy_matrix(int num_sweeps = 1,
                                                             int mcmc_steps_per_sweep = -1,
                                                             bool use_ema = false,
                                                             bool promote_fp64 = false);

  std::string save_checkpoint(const std::string& dir = "");
  bool restore_checkpoint(const std::string& npz_path);

  const ferminet::opt::FermiNetConfig& config() const noexcept;
  const SystemSpec& system() const noexcept;
  std::size_t num_params() const noexcept;
  std::int64_t current_step() const noexcept;
  double mcmc_width() const noexcept;
  const std::string& save_dir() const noexcept;
  std::string device_name() const;
  int num_devices() const noexcept;
  const std::vector<int>& device_ids() const noexcept;
  CudaPrecision precision() const noexcept { return precision_; }
  bool is_spinor() const noexcept;
  bool has_core_hole() const noexcept;
  std::string lifecycle_phase_name() const;
  const std::vector<ferminet::opt::LifecycleTransitionEvent>& lifecycle_transitions() const noexcept;

  core::Tensor<double> download_walkers();
  void upload_walkers(const double* h_walkers_b_x_d, std::size_t count);

  core::Tensor<double> download_spins();
  void upload_spins(const double* h_spins_b_x_ne, std::size_t count);

  std::vector<double> download_params();
  void upload_params(const double* h_params, std::size_t count);
  const std::vector<double>& ema_params() const noexcept;

  std::vector<double> download_local_energies();

 private:
  CudaPrecision precision_ = CudaPrecision::kFp32;
  std::unique_ptr<GpuTrainer<float>> f32_;
  std::unique_ptr<GpuTrainer<double>> f64_;
};

#endif  // !defined(__CUDACC__)

}  // namespace ferminet::cuda
