#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/symmetry.hpp"
#include "ferminet/cuda/wavefunction.hpp"

#if !defined(__CUDACC__)
#include "ferminet/cuda/excited.hpp"
#include "ferminet/train/trainer.hpp"
#endif

namespace ferminet::cuda {

enum class CudaPrecision {
  kFp32 = 0,  ///< Strict IEEE-754 FP32 (`CUBLAS_PEDANTIC_MATH`) + FP64-promoted Slater/Gram/EMA
  kFp64 = 1,  ///< Full IEEE-754 FP64 throughout
  kTf32 = 2,  ///< TensorCore TF32 matmuls (`CUBLAS_TF32_TENSOR_OP_MATH`) + FP64-promoted Slater/Gram
};

CudaPrecision parse_cuda_precision(const std::string& s);
const char* cuda_precision_name(CudaPrecision p) noexcept;

struct GpuTrainerOptions {
  std::uint64_t seed = 42;
  int device_id = 0;
  CudaPrecision precision = CudaPrecision::kFp32;
  bool verbose = true;
  int print_every = 10;
  bool write_outputs = true;
  std::size_t arena_bytes = 256ULL * 1024ULL * 1024ULL;
  /// Threshold above which `B * P * sizeof(T)` switches from persistent dense `[B, P]` VRAM reuse
  /// (`step_from_centered_energy_inplace`) to streaming `step_column_sharded` (`12 GiB` default).
  std::size_t spring_max_dense_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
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
  void set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs,
                             std::shared_ptr<const Wavefunction> pretrain_target_ref = nullptr);
  void set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg);

  void initialize();
  bool initialized() const noexcept { return initialized_; }

  vmc::PretrainHistory pretrain(int iterations = -1);
  void burn_in(int steps = -1);
  train::TrainStepStats step();
  std::vector<train::TrainStepStats> run(
      std::int64_t num_steps = -1,
      const std::function<bool(const train::TrainStepStats&)>& callback = {});

  train::BenchmarkReport benchmark(int iters = 5);
  std::pair<double, double> evaluate_energy();
  GpuPostConvergenceReport evaluate_excited_diagnostics(std::size_t n_energy_samples = 2048,
                                                        std::size_t n_guide_samples = 2048,
                                                        bool promote_fp64 = true);

  std::string save_checkpoint(const std::string& dir = "");
  bool restore_checkpoint(const std::string& npz_path);

  // Accessors & explicit host<->VRAM synchronization (only invoked on user/Python/checkpoint request):
  CudaContext& context() noexcept { return ctx_; }
  const CudaContext& context() const noexcept { return ctx_; }
  const ferminet::opt::FermiNetConfig& config() const noexcept { return cfg_; }
  const SystemSpec& system() const noexcept { return sys_; }
  GpuWavefunction<T>& gpu_wavefunction() noexcept { return *wf_; }
  const GpuWavefunction<T>& gpu_wavefunction() const noexcept { return *wf_; }
  const GpuLocalEnergy<T>& gpu_hamiltonian() const noexcept { return *ham_; }

  std::size_t num_params() const noexcept { return wf_ ? wf_->num_params() : 0; }
  std::int64_t current_step() const noexcept { return t_; }
  double mcmc_width() const noexcept;
  const std::string& save_dir() const noexcept { return save_dir_; }
  CudaPrecision precision() const noexcept { return opts_.precision; }

  core::Tensor<double> download_walkers();
  void upload_walkers(const double* h_walkers_b_x_d, std::size_t count);

  std::vector<double> download_params();
  void upload_params(const double* h_params, std::size_t count);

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
    return symm_penalty_ != nullptr || cfg_.optim.spin_energy != 0.0;
  }
  double run_mcmc_step(std::uint64_t step_idx, bool should_adapt, bool reuse_cached_psi);
  ferminet::opt::CheckpointPayload make_checkpoint_payload();
  void log_step(const train::TrainStepStats& st);

  ferminet::opt::FermiNetConfig cfg_;
  GpuTrainerOptions opts_;
  CudaContext ctx_;
  bool initialized_ = false;

  SystemSpec sys_;
  std::size_t num_states_ = 1;
  std::size_t sample_coord_dim_ = 0;
  std::unique_ptr<ham::LocalEnergyEvaluator> cpu_ham_;
  std::unique_ptr<GpuLocalEnergy<T>> ham_;

  std::shared_ptr<Wavefunction> cpu_wf_init_;
  std::shared_ptr<GpuWavefunction<T>> base_wf_;
  std::shared_ptr<GpuWavefunction<T>> wf_;
  GpuLogPsiBatchFn<T> log_psi_fn_;
  GpuJetBatchFn<T> jet_fn_;

  std::unique_ptr<GpuSymmetryPenalty<T>> symm_penalty_;
  std::unique_ptr<GpuSymmetryObservable<T>> symm_obs_;
  std::unique_ptr<GpuS2Evaluator<T>> s2_eval_;

  bool has_scf_spec_ = false;
  ham::ScfSpec scf_spec_;
  std::unique_ptr<GpuScfTarget<T>> scf_target_;
  std::optional<ham::FDEPotentialSpec> fde_spec_;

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
  std::unique_ptr<GpuLossClipper<T>> clipper_;

  std::string opt_type_ = "none";
  std::unique_ptr<opt::GpuAdamOptimizer<T>> adam_;
  std::unique_ptr<opt::GpuLambOptimizer<T>> lamb_;
  std::unique_ptr<opt::GpuKfacOptimizer<T>> kfac_;
  DeviceKfacStats<T> kfac_stats_;
  std::unique_ptr<opt::GpuSpringOptimizer<T>> spring_;
  std::unique_ptr<opt::GpuKSpringOptimizer<T>> kspring_;
  std::unique_ptr<opt::GpuEkSpringOptimizer<T>> ekspring_;
  bool spring_use_sharded_ = false;

  // Persistent VRAM buffers (zero per-step cudaMalloc / PCIe copy):
  DeviceBuffer<T> d_R_;               ///< `[B * sample_coord_dim_]`
  DeviceBuffer<T> d_E_L_;             ///< `[B]` bare physical local energy
  DeviceBuffer<T> d_E_eff_;           ///< `[B]` penalized local energy (when ST-VMC / spin penalty active)
  DeviceBuffer<T> d_sign_;            ///< `[B]` cached primal sign for penalties/observables
  DeviceBuffer<T> d_log_abs_;         ///< `[B]` cached primal `ln|Psi|` for penalties/observables
  DeviceBuffer<T> d_grad_weights_;    ///< `[B]` `(E_clip - center) / B`
  DeviceBuffer<T> d_spring_eps_bar_;  ///< `[B]` `(E_clip - center) / sqrt(B)`
  DeviceBuffer<T> d_uniform_w_b_;     ///< `[B]` uniform `1.0` walker weights
  DeviceBuffer<T> d_grad_;            ///< `[P]` parameter gradient
  DeviceBuffer<T> d_spring_O_;        ///< `[B * P]` reused score matrix when `<= spring_max_dense_bytes`
  DeviceBuffer<T> d_sub_R_;           ///< `[r * sample_coord_dim_]` subsample walkers for K-SPRING / EK-SPRING
  DeviceBuffer<T> d_oos_R_;           ///< `[r_oos * sample_coord_dim_]` disjoint OOS walkers for EK-SPRING v2 trust region
  DeviceBuffer<T> d_sub_O_;           ///< `[r * P]` compact subsample score matrix (ZERO `[B, P]` VRAM!)
  DeviceBuffer<std::size_t> d_sub_idx_; ///< `[r]` device subsample walker indices
  DeviceBuffer<std::size_t> d_oos_idx_; ///< `[r_oos]` device disjoint OOS walker indices
  DeviceBuffer<T> d_last_good_params_;///< `[P]` NaN / symmetry rollback snapshot
  DeviceBuffer<T> d_last_good_R_;     ///< `[B * sample_coord_dim_]` NaN / symmetry rollback snapshot
  bool has_good_snapshot_ = false;

  std::int64_t t_ = 0;
  ferminet::opt::EwStats ew_{0.1};
  std::unique_ptr<ferminet::opt::CsvStatsWriter> csv_;
  std::unique_ptr<ferminet::opt::PeriodicCheckpointer> ckpt_;
  std::string save_dir_;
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
  void set_anchor_references(std::vector<std::shared_ptr<const Wavefunction>> refs,
                             std::shared_ptr<const Wavefunction> pretrain_target_ref = nullptr);
  void set_point_group_symmetry(vmc::PointGroupSymmetryConfig symm_cfg);
  void initialize();
  bool initialized() const noexcept;

  vmc::PretrainHistory pretrain(int iterations = -1);
  void burn_in(int steps = -1);
  train::TrainStepStats step();
  std::vector<train::TrainStepStats> run(
      std::int64_t num_steps = -1,
      const std::function<bool(const train::TrainStepStats&)>& callback = {});

  train::BenchmarkReport benchmark(int iters = 5);
  std::pair<double, double> evaluate_energy();
  GpuPostConvergenceReport evaluate_excited_diagnostics(std::size_t n_energy_samples = 2048,
                                                        std::size_t n_guide_samples = 2048,
                                                        bool promote_fp64 = true);

  std::string save_checkpoint(const std::string& dir = "");
  bool restore_checkpoint(const std::string& npz_path);

  const ferminet::opt::FermiNetConfig& config() const noexcept;
  const SystemSpec& system() const noexcept;
  std::size_t num_params() const noexcept;
  std::int64_t current_step() const noexcept;
  double mcmc_width() const noexcept;
  const std::string& save_dir() const noexcept;
  std::string device_name() const;
  CudaPrecision precision() const noexcept { return precision_; }

  core::Tensor<double> download_walkers();
  void upload_walkers(const double* h_walkers_b_x_d, std::size_t count);

  std::vector<double> download_params();
  void upload_params(const double* h_params, std::size_t count);

  std::vector<double> download_local_energies();

 private:
  CudaPrecision precision_ = CudaPrecision::kFp32;
  std::unique_ptr<GpuTrainer<float>> f32_;
  std::unique_ptr<GpuTrainer<double>> f64_;
};

#endif  // !defined(__CUDACC__)

}  // namespace ferminet::cuda
