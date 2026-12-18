#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/kernels.hpp"
#include "ferminet/cuda/runtime.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_HAM_UNDEF_EXT 1
#define __extension__
#endif
#include "ferminet/ham/ecp.hpp"
#include "ferminet/ham/ewald.hpp"
#include "ferminet/ham/fde.hpp"
#include "ferminet/ham/scf.hpp"
#include "ferminet/system.hpp"
#include "ferminet/vmc/loss.hpp"
#include "ferminet/vmc/samplers.hpp"
#if !defined(__CUDACC__)
#include "ferminet/ham/hamiltonian.hpp"
#else
namespace ferminet::ham {
struct HamiltonianOptions;
class LocalEnergyEvaluator;
}  // namespace ferminet::ham
#endif
#if defined(FERMINET_CUDA_HAM_UNDEF_EXT)
#undef __extension__
#undef FERMINET_CUDA_HAM_UNDEF_EXT
#endif

namespace ferminet::cuda {

// =============================================================================
// 1. Decoupled Device Wavefunction Batch Callbacks (`T = float` & `T = double`)
// =============================================================================

template <typename T>
using GpuLogPsiBatchFn = std::function<void(CudaContext& ctx,
                                            std::size_t batch_size,
                                            const T* d_R_b_x_d,
                                            T* d_sign_out,
                                            T* d_log_abs_out)>;

template <typename T>
using GpuJetBatchFn = std::function<void(CudaContext& ctx,
                                         std::size_t batch_size,
                                         const T* d_R_b_x_d,
                                         T* d_sign_out,
                                         T* d_log_abs_out,
                                         T* d_grad_r_out,
                                         T* d_lap_r_out,
                                         const T* d_metric_chol_LT_b_x_ne_x_9)>;

template <typename T>
using GpuValGradBatchFn = std::function<void(CudaContext& ctx,
                                             std::size_t batch_size,
                                             const T* d_R_b_x_d,
                                             T* d_sign_out,
                                             T* d_log_abs_out,
                                             T* d_grad_r_out)>;

template <typename T>
using GpuSingleElectronBatchFn = std::function<void(CudaContext& ctx,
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
                                                    T* d_log_abs_out)>;

// =============================================================================
// 2. `GpuLocalEnergy<T>`: OBC / PBC Ewald / Local & Batched Nonlocal ECP / PH & GenECP
// =============================================================================

template <typename T>
class GpuLocalEnergy {
 public:
  /// Construct all-electron OBC or 3D PBC Ewald GPU evaluator from `SystemSpec`.
  explicit GpuLocalEnergy(const SystemSpec& sys);

  /// Construct from `SystemSpec` and full `ham::HamiltonianOptions` (OBC/PBC, `ccecp`, `bfd`, `ph`, `gen_ecp`).
  GpuLocalEnergy(const SystemSpec& sys, const ham::HamiltonianOptions& opts);

  /// Convenience constructor from `SystemSpec`, `ham::PPOptions`, and optional global `pp_type` (`"ccecp"`, `"bfd"`, etc.).
  GpuLocalEnergy(const SystemSpec& sys,
                 const ham::PPOptions& pp_opts,
                 const std::string& pp_type = "",
                 const std::vector<std::string>& pp_symbols = {});

  /// Construct directly from an already-initialized CPU `ham::LocalEnergyEvaluator`.
  explicit GpuLocalEnergy(const ham::LocalEnergyEvaluator& cpu_eval);

  ~GpuLocalEnergy();

  GpuLocalEnergy(const GpuLocalEnergy&) = delete;
  GpuLocalEnergy& operator=(const GpuLocalEnergy&) = delete;
  GpuLocalEnergy(GpuLocalEnergy&&) noexcept;
  GpuLocalEnergy& operator=(GpuLocalEnergy&&) noexcept;

  const SystemSpec& effective_system() const noexcept;
  const ham::LocalEnergyEvaluator& cpu_evaluator() const noexcept;
  std::size_t num_electrons() const noexcept;
  std::size_t coord_dim() const noexcept;
  bool is_pbc() const noexcept;
  bool has_metric_mass() const noexcept;
  bool has_zora() const noexcept;
  bool has_nonlocal_ecp() const noexcept;
  bool has_fde() const noexcept;
  double nuclear_repulsion() const noexcept;

  void set_max_ecp_quad_batch(std::size_t max_quad_batch) noexcept {
    max_ecp_quad_batch_ = (max_quad_batch > 0) ? max_quad_batch : 65536;
  }
  std::size_t max_ecp_quad_batch() const noexcept { return max_ecp_quad_batch_; }

  /// Adiabatic Electronic Homotopy Continuation (`Homotopy-VMC`) runtime control for e-e repulsion:
  /// replaces `1 / r_{ij}` with `vee_scale / sqrt(r_{ij}^2 + vee_soft_eps^2)` while keeping `V_{en}`
  /// and kinetic energy 100% exact (`(1.0, 0.0)` is the exact physical Coulomb Hamiltonian).
  void set_vee_homotopy(double vee_scale, double vee_soft_eps = 0.0) noexcept {
    vee_scale_ = (std::isfinite(vee_scale) && vee_scale >= 0.0) ? vee_scale : 1.0;
    vee_soft_eps_ = (std::isfinite(vee_soft_eps) && vee_soft_eps >= 0.0) ? vee_soft_eps : 0.0;
  }
  double vee_scale() const noexcept { return vee_scale_; }
  double vee_soft_eps() const noexcept { return vee_soft_eps_; }

  void eval_local_potentials_batch(CudaContext& ctx,
                                   std::size_t batch_size,
                                   const T* d_R_b_x_d,
                                   T* d_v_local_total_out,
                                   T* d_v_ee_out = nullptr,
                                   T* d_v_ei_out = nullptr) const;

  void eval_fde_batch(CudaContext& ctx,
                      std::size_t batch_size,
                      const T* d_R_b_x_d,
                      T* d_v_fde_out,
                      bool include_const_energy = false,
                      int n_alpha_override = -1) const;

  /// Live hot-swap of Frozen Density Embedding potential in `< 1 ms` via `cudaMemcpyAsync`
  /// without resetting network weights, walkers, ECP tables, or optimizer state.
  void update_fde(CudaContext& ctx, const ham::FDEPotentialSpec& spec);
  void update_fde(const ham::FDEPotentialSpec& spec);

  void eval_metric_chol_and_drift_batch(CudaContext& ctx,
                                        std::size_t batch_size,
                                        const T* d_R_b_x_d,
                                        T* d_metric_chol_LT_out,
                                        T* d_drift_b_out = nullptr,
                                        double* d_u_vec_f64_out = nullptr) const;

  /// Evaluate ZORA `K(r_i)` (`[B, N_e]`), `nabla_i K(r_i)` (`[B, 3 * N_e]`), and spin-orbit field
  /// `w_i` (`[B, 3 * N_e]`, honoring `none` or `boettger` screening) in IEEE FP64 on GPU.
  void eval_zora_fields_batch(CudaContext& ctx,
                              std::size_t batch_size,
                              const T* d_R_b_x_d,
                              double* d_k_ne_f64_out,
                              double* d_grad_k_3ne_f64_out = nullptr,
                              double* d_w_so_3ne_f64_out = nullptr) const;

  /// Zero-extra-pass GPU Scaled ZORA `zora_d_ibp` (`[B]`) from Euclidean `grad_log_abs` (+ optional `grad_phase`).
  void eval_scaled_zora_d_ibp_batch(CudaContext& ctx,
                                    std::size_t batch_size,
                                    const T* d_R_b_x_d,
                                    const T* d_grad_re_b_x_d,
                                    const T* d_grad_im_b_x_d,
                                    T* d_d_ibp_out) const;

  /// 1-pass GPU Scaled ZORA Hermitian operator estimator `zora_d` (`[B]`) via `jet_fn`.
  void eval_scaled_zora_d_op_batch(CudaContext& ctx,
                                   std::size_t batch_size,
                                   const T* d_R_b_x_d,
                                   const GpuJetBatchFn<T>& jet_fn,
                                   T* d_d_op_out) const;

  void eval_nonlocal_ecp_batch(CudaContext& ctx,
                               std::size_t batch_size,
                               const T* d_R_b_x_d,
                               const T* d_denom_sign,
                               const T* d_denom_log_abs,
                               const GpuLogPsiBatchFn<T>& log_psi_fn,
                               std::uint64_t base_seed,
                               std::uint64_t step,
                               T* d_v_nl_out,
                               const double* d_fixed_so3_rotations_f64 = nullptr,
                               const GpuSingleElectronBatchFn<T>& se_fn = {}) const;

  void eval_batch(CudaContext& ctx,
                  std::size_t batch_size,
                  const T* d_R_b_x_d,
                  const GpuJetBatchFn<T>& jet_fn,
                  const GpuLogPsiBatchFn<T>& log_psi_fn,
                  std::uint64_t base_seed,
                  std::uint64_t step,
                  T* d_E_L_out,
                  T* d_sign_out = nullptr,
                  T* d_log_abs_out = nullptr,
                  T* d_grad_r_out = nullptr,
                  const double* d_fixed_so3_rotations_f64 = nullptr,
                  const GpuSingleElectronBatchFn<T>& se_fn = {}) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::size_t max_ecp_quad_batch_ = 65536;
  double vee_scale_ = 1.0;
  double vee_soft_eps_ = 0.0;

  void init_from_extracted(void* extracted_ptr);
};

/// Standalone batch CUDA evaluator for Frozen Density Embedding potential on `[B, 3 * N_A]` walkers.
/// Computes `sum_{i=1}^{N_A} v_emb(r_i)` (plus `spec.const_energy` if `include_const_energy == true`)
/// in IEEE `double` precision using 1 warp per walker and `__ldg` L2-cached trilinear interpolation.
template <typename T>
void eval_fde_electrons_batch_cuda(CudaContext& ctx,
                                   std::size_t batch_size,
                                   std::size_t num_electrons,
                                   const T* d_R_b_x_d,
                                   const ham::FDEPotentialSpec& spec,
                                   T* d_v_fde_out,
                                   bool include_const_energy = false,
                                   int n_alpha_override = -1);

// =============================================================================
// 3. `GpuSampler<T>`: 100% VRAM-Resident MCMC (`RWMH`, `Multiscale`, `UNR-MALA`, `Barker`)
// =============================================================================

template <typename T>
struct GpuSamplerState {
  vmc::SamplerState host{};
  double legacy_width = 0.02;
  std::vector<double> legacy_pmoves{};

  DeviceBuffer<T> d_sign;
  DeviceBuffer<T> d_log_abs;
  DeviceBuffer<T> d_grad_r;
  DeviceBuffer<double> d_momentum;      ///< `[B * D]` persistent GHMC momentum
  DeviceBuffer<double> d_log_psi_prev;  ///< `[B]` previous-step `log|Psi|` for cross-step shock absorber
  bool cache_valid = false;
  bool grad_cache_valid = false;
  bool momentum_valid = false;
  bool has_prev_log_psi = false;

  void init(std::size_t batch_size,
            std::size_t coord_dim,
            double move_width = 0.02,
            double secondary_move_width = 0.0,
            double target_pmove = 0.574) {
    host = vmc::init_sampler_state(batch_size, move_width, secondary_move_width, target_pmove);
    legacy_width = host.width;
    legacy_pmoves.clear();
    d_sign.resize(batch_size);
    d_log_abs.resize(batch_size);
    d_grad_r.resize(batch_size * coord_dim);
    d_momentum.resize(batch_size * coord_dim, true);
    d_log_psi_prev.resize(batch_size, true);
    cache_valid = false;
    grad_cache_valid = false;
    momentum_valid = false;
    has_prev_log_psi = false;
  }

  void invalidate_cache() noexcept {
    cache_valid = false;
    grad_cache_valid = false;
  }
};

struct GpuSamplerOptions {
  vmc::SamplerConfig sampler{};
  bool legacy_harmonic_scale = false;
  bool legacy_padded_blocks = false;
  int legacy_adapt_frequency = 0;
  double legacy_pmove_min = 0.50;
  double legacy_pmove_max = 0.55;
};

template <typename T>
class GpuSampler {
 public:
  GpuSampler(const SystemSpec& sys, const GpuSamplerOptions& opts = {});
  GpuSampler(const SystemSpec& sys, const vmc::SamplerConfig& cfg);
  ~GpuSampler();

  GpuSampler(const GpuSampler&) = delete;
  GpuSampler& operator=(const GpuSampler&) = delete;
  GpuSampler(GpuSampler&&) noexcept;
  GpuSampler& operator=(GpuSampler&&) noexcept;

  const SystemSpec& system() const noexcept { return sys_; }
  const GpuSamplerOptions& options() const noexcept { return opts_; }
  double effective_target_pmove() const noexcept { return eff_target_pmove_; }
  double effective_momentum_persistence() const noexcept { return eff_persistence_; }
  bool effective_metric_drift() const noexcept { return eff_metric_drift_; }

  void wrap_to_cell_batch(CudaContext& ctx, std::size_t batch_size, T* d_walkers_b_x_d) const;

  vmc::SamplerDiagnostics step(CudaContext& ctx,
                               std::size_t batch_size,
                               T* d_walkers_b_x_d,
                               GpuSamplerState<T>& state,
                               const GpuLogPsiBatchFn<T>& log_psi_fn,
                               const GpuJetBatchFn<T>& jet_fn,
                               std::uint64_t base_seed,
                               std::uint64_t step_idx,
                               bool should_adapt = true,
                               bool reuse_cached_psi = false,
                               const GpuValGradBatchFn<T>& custom_val_grad_fn = {},
                               const GpuSingleElectronBatchFn<T>& se_fn = {},
                               double sampling_alpha = 2.0,
                               const double* d_alpha_per_walker = nullptr) const;

 private:
  struct Impl;
  SystemSpec sys_;
  GpuSamplerOptions opts_;
  vmc::LocalScaleConfig eff_scale_;
  double eff_target_pmove_ = 0.50;
  double eff_persistence_ = 0.0;
  bool eff_metric_drift_ = false;
  std::unique_ptr<Impl> impl_;

  void upload_geometry();
};

// =============================================================================
// 4. `GpuLossClipper<T>`: On-Device Mean / Median Total-Variation Outlier Clipping
// =============================================================================

struct GpuLossStats {
  double energy_mean = 0.0;
  double energy_var = 0.0;
  double energy_std = 0.0;
  double clipped_energy_mean = 0.0;
  double clipped_energy_var = 0.0;
  double diff_center = 0.0;
};

struct GpuLossClipConfig {
  double clip_local_energy = 5.0;
  bool clip_from_median = true;
  bool center_at_clipped_energy = true;
  bool use_p95_cap = false;
};

template <typename T>
class GpuLossClipper {
 public:
  explicit GpuLossClipper(GpuLossClipConfig cfg = {}) : cfg_(cfg) {}
  explicit GpuLossClipper(const vmc::VmcLossConfig& vcfg) {
    cfg_.clip_local_energy = vcfg.clip_local_energy;
    cfg_.clip_from_median = vcfg.clip_from_median;
    cfg_.center_at_clipped_energy = vcfg.center_at_clipped_energy;
  }

  const GpuLossClipConfig& config() const noexcept { return cfg_; }

  GpuLossStats clip_and_weight(CudaContext& ctx,
                               std::size_t batch_size,
                               const T* d_E_L,
                               T* d_grad_weights_out = nullptr,
                               T* d_spring_eps_bar_out = nullptr,
                               T* d_E_clipped_out = nullptr,
                               const T* d_smc_weights = nullptr) const;

 private:
  GpuLossClipConfig cfg_{};
};

// =============================================================================
// 5. `GpuScfTarget<T>`: GPU GTO Basis, Pretraining Target MO Matrices & SCF Wavefunction
// =============================================================================

template <typename T>
class GpuScfTarget {
 public:
  explicit GpuScfTarget(ham::ScfSpec spec);
  ~GpuScfTarget();

  GpuScfTarget(const GpuScfTarget&) = delete;
  GpuScfTarget& operator=(const GpuScfTarget&) = delete;
  GpuScfTarget(GpuScfTarget&&) noexcept;
  GpuScfTarget& operator=(GpuScfTarget&&) noexcept;

  const ham::ScfSpec& spec() const noexcept { return spec_; }
  const SystemSpec& system() const noexcept { return spec_.system; }
  std::size_t num_ao() const noexcept { return spec_.basis.num_ao(); }
  std::size_t num_dets() const noexcept { return spec_.num_dets; }
  std::size_t num_states() const noexcept { return spec_.num_states; }
  std::size_t num_alpha() const noexcept { return static_cast<std::size_t>(spec_.system.nspins[0]); }
  std::size_t num_beta() const noexcept { return static_cast<std::size_t>(spec_.system.nspins[1]); }
  std::size_t num_electrons() const noexcept { return spec_.system.num_electrons(); }
  std::size_t coord_dim() const noexcept { return spec_.system.coord_dim(); }

  void eval_ao_batch(CudaContext& ctx,
                     std::size_t num_points,
                     const T* d_pts_x_3,
                     T* d_ao_out) const;

  void eval_target_matrices_batch(CudaContext& ctx,
                                  std::size_t batch_size,
                                  const T* d_R_b_x_d,
                                  T* d_target_alpha_out,
                                  T* d_target_beta_out) const;

  /// Evaluate planned multi-state / CISD orbital target matrices `[B, S * kdet_per_state, n_s, n_s]`
  /// directly in VRAM (applying `plan.det_indices`, `plan.orb_scales`, and column-0 `plan.col0_signs`).
  void eval_planned_target_matrices_batch(CudaContext& ctx,
                                          std::size_t batch_size,
                                          const T* d_R_b_x_d,
                                          const ham::MultiStatePretrainPlan& plan,
                                          T* d_target_alpha_out,
                                          T* d_target_beta_out) const;

  void eval_full_det_target_batch(CudaContext& ctx,
                                  std::size_t batch_size,
                                  const T* d_R_b_x_d,
                                  T* d_target_full_out) const;

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t batch_size,
                          const T* d_R_b_x_d,
                          T* d_sign_out,
                          T* d_log_abs_out) const;

  /// Evaluate `(sign, ln|Psi_s(R)|)` across `num_states_eval` states (`<= num_states()`) in `[S, B]` layout.
  void eval_states_log_psi_batch(CudaContext& ctx,
                                 std::size_t batch_size,
                                 std::size_t num_states_eval,
                                 const T* d_R_b_x_d,
                                 T* d_sign_s_x_b_out,
                                 T* d_log_abs_s_x_b_out) const;

  /// Evaluate `S x S` meta-Slater determinant `det_{j,i}[Psi^{SCF}_i(R^{(j)})]` on stacked `[B, S * D]`
  /// walkers directly in VRAM (for multi-state pretraining MCMC mixture sampling with `scf_fraction > 0`).
  void eval_total_ansatz_log_psi_batch(CudaContext& ctx,
                                       std::size_t batch_size,
                                       std::size_t num_states_eval,
                                       const T* d_R_b_x_sd,
                                       T* d_sign_out,
                                       T* d_log_abs_out) const;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t batch_size,
                      const T* d_R_b_x_d,
                      T* d_sign_out,
                      T* d_log_abs_out,
                      T* d_grad_r_out,
                      T* d_lap_r_out,
                      const T* d_metric_chol_LT_b_x_ne_x_9 = nullptr) const;

  GpuLogPsiBatchFn<T> make_log_psi_fn() const {
    return [this](CudaContext& ctx, std::size_t B, const T* d_R, T* d_s, T* d_la) {
      this->eval_log_psi_batch(ctx, B, d_R, d_s, d_la);
    };
  }

  GpuJetBatchFn<T> make_jet_fn() const {
    return [this](CudaContext& ctx, std::size_t B, const T* d_R, T* d_s, T* d_la, T* d_g, T* d_lap,
                  const T* d_chol) {
      this->eval_jet_batch(ctx, B, d_R, d_s, d_la, d_g, d_lap, d_chol);
    };
  }

 private:
  struct Impl;
  ham::ScfSpec spec_;
  std::unique_ptr<Impl> impl_;

  void upload_basis_and_mos();
};

}  // namespace ferminet::cuda
