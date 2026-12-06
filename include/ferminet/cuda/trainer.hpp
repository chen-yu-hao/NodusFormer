#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ferminet/core/tensor.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/relativistic.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/spinor.hpp"
#include "ferminet/cuda/wavefunction.hpp"

#if !defined(__CUDACC__)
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
  void set_spinor_ghf_spec(ham::SpinorGhfSpec spec);
  void set_custom_so_ecp_specs(std::unordered_map<std::string, ham::SOECPAtomSpec> specs);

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
  bool is_spinor() const noexcept { return spinor_wf_ != nullptr; }

  core::Tensor<double> download_walkers();
  void upload_walkers(const double* h_walkers_b_x_d, std::size_t count);

  core::Tensor<double> download_spins();
  void upload_spins(const double* h_spins_b_x_ne, std::size_t count);

  std::vector<double> download_params();
  void upload_params(const double* h_params, std::size_t count);
  const std::vector<double>& ema_params() const noexcept { return ema_params_; }

  std::vector<double> download_local_energies();

 private:
  void build_system_and_hamiltonian();
  void build_wavefunction();
  void build_sampler_and_loss();
  void build_optimizer();
  void init_walkers();
  double run_mcmc_step(std::uint64_t step_idx,
                       bool should_adapt,
                       bool reuse_cached_psi,
                       double* spin_pmove_out = nullptr);
  void evaluate_relativistic_observables_gpu(std::uint64_t step_idx,
                                             bool grad_cached,
                                             train::TrainStepStats& st);
  ferminet::opt::CheckpointPayload make_checkpoint_payload();
  void log_step(const train::TrainStepStats& st);

  ferminet::opt::FermiNetConfig cfg_;
  GpuTrainerOptions opts_;
  CudaContext ctx_;
  bool initialized_ = false;

  SystemSpec sys_;
  std::unique_ptr<ham::LocalEnergyEvaluator> cpu_ham_;
  std::unique_ptr<GpuLocalEnergy<T>> ham_;
  std::unique_ptr<GpuRelativisticEngine<T>> rel_engine_;

  std::shared_ptr<Wavefunction> cpu_wf_init_;
  std::shared_ptr<GpuWavefunction<T>> inner_gpu_wf_;
  std::unique_ptr<GpuWavefunction<T>> wf_;
  GpuSpinorWavefunction<T>* spinor_wf_ = nullptr;
  GpuLogPsiBatchFn<T> log_psi_fn_;
  GpuJetBatchFn<T> jet_fn_;

  bool has_scf_spec_ = false;
  ham::ScfSpec scf_spec_;
  std::unique_ptr<GpuScfTarget<T>> scf_target_;
  bool has_ghf_spec_ = false;
  ham::SpinorGhfSpec ghf_spec_;
  std::unordered_map<std::string, ham::SOECPAtomSpec> custom_so_ecp_specs_;
  std::unique_ptr<GpuSpinorGhfTarget<T>> ghf_target_;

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
  std::unique_ptr<opt::GpuSpringOptimizer<T>> spring_;
  bool spring_use_sharded_ = false;

  // Persistent VRAM buffers (zero per-step cudaMalloc / PCIe copy):
  DeviceBuffer<T> d_R_;               ///< `[B * D]`
  DeviceBuffer<double> d_spins_f64_;  ///< `[B * ne]` dynamical spins (spinor mode)
  DeviceBuffer<T> d_E_L_;             ///< `[B]`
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
  DeviceBuffer<T> d_grad_;            ///< `[P]` parameter gradient
  DeviceBuffer<T> d_spring_O_;        ///< `[B * P]` reused real score matrix
  DeviceBuffer<T> d_spring_O_im_;     ///< `[B * P]` reused imag score matrix (spinor SPRING)
  std::vector<double> ema_params_;
  bool ema_initialized_ = false;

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
  void set_spinor_ghf_spec(ham::SpinorGhfSpec spec);
  void set_custom_so_ecp_specs(std::unordered_map<std::string, ham::SOECPAtomSpec> specs);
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
  bool is_spinor() const noexcept;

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
