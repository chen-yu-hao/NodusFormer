#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/net.hpp"
#include "ferminet/cuda/opt.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/wavefunction.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_EXCITED_UNDEF_EXT 1
#define __extension__
#endif
#include "ferminet/net/symmetry.hpp"
#include "ferminet/vmc/anchors.hpp"
#ifdef FERMINET_CUDA_EXCITED_UNDEF_EXT
#undef __extension__
#undef FERMINET_CUDA_EXCITED_UNDEF_EXT
#endif

namespace ferminet::cuda {

// =============================================================================
// 1. `GpuRefWavefunction<T>` & `GpuAnchorCache<T>`: 100% VRAM-Resident Gaussian
//    Multi-Determinant Reference & Frozen-NN Anchor Cache (`basis_anchor.py`)
// =============================================================================

/// VRAM-resident Gaussian-basis multi-determinant reference wavefunction (`RefWavefunctionParams`):
/// - Supports arbitrary Cartesian & spherical GTO angular momenta (`s, p, d, f, g, ...`), diffuse
///   Rydberg `aug/d-aug/t-aug` primitives, and arbitrary determinant counts `n_det` (`CASCI`,
///   `SA-CASSCF`, `CIS`, `EOM-CCSD`, `MRCI`) with deduplicated `(uniq_occ_alpha, uniq_occ_beta)`.
/// - Evaluates Cartesian GTOs and Slater determinant `slogdet` in strict IEEE `double` precision to
///   prevent `float32` exponent overflow/underflow on tight core & diffuse Rydberg shells.
/// - Also evaluates dominant Slater determinant MO matrices `[B, 1, n_a, n_a]` / `[B, 1, n_b, n_b]`
///   directly in VRAM for Stage-1a hybrid orbital-MSE pretraining (`pretrain_orbitals_from_ref_cuda`).
template <typename T>
class GpuRefWavefunction {
 public:
  GpuRefWavefunction(const SystemSpec& sys, vmc::RefWavefunctionParams ref_params);
  ~GpuRefWavefunction();

  GpuRefWavefunction(const GpuRefWavefunction&) = delete;
  GpuRefWavefunction& operator=(const GpuRefWavefunction&) = delete;
  GpuRefWavefunction(GpuRefWavefunction&&) noexcept;
  GpuRefWavefunction& operator=(GpuRefWavefunction&&) noexcept;

  const SystemSpec& system() const noexcept { return sys_; }
  const vmc::RefWavefunctionParams& ref_params() const noexcept { return ref_; }
  std::size_t num_dets() const noexcept { return ref_.n_det; }
  std::size_t num_alpha() const noexcept { return static_cast<std::size_t>(ref_.n_alpha); }
  std::size_t num_beta() const noexcept { return static_cast<std::size_t>(ref_.n_beta); }
  std::size_t num_electrons() const noexcept { return num_alpha() + num_beta(); }
  std::size_t coord_dim() const noexcept { return 3 * num_electrons(); }

  /// Evaluate raw Cartesian GTO basis `[num_points, n_ao_cart]` in VRAM.
  void eval_ao_raw_cart_batch(CudaContext& ctx,
                              std::size_t num_points,
                              const T* d_pts_x_3,
                              double* d_ao_cart_f64_out) const;

  /// Evaluate dominant Slater determinant target spin-orbital matrices `[B, 1, n_a, n_a]` and
  /// `[B, 1, n_b, n_b]` in VRAM for `GpuWavefunction::eval_orbitals_mse_grad_batch`.
  void eval_dominant_det_orbitals_batch(CudaContext& ctx,
                                        std::size_t batch_size,
                                        const T* d_R_b_x_d,
                                        T* d_target_alpha_out,
                                        T* d_target_beta_out) const;

  /// Evaluate normalized multi-determinant `(sign, ln|Phi(R)|)` across `batch_size` walkers in VRAM.
  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t batch_size,
                          const T* d_R_b_x_d,
                          T* d_sign_out,
                          T* d_log_abs_out) const;

  GpuLogPsiBatchFn<T> make_log_psi_fn() const {
    return [this](CudaContext& ctx, std::size_t B, const T* d_R, T* d_s, T* d_la) {
      this->eval_log_psi_batch(ctx, B, d_R, d_s, d_la);
    };
  }

 private:
  struct Impl;
  SystemSpec sys_;
  vmc::RefWavefunctionParams ref_;
  std::unique_ptr<Impl> impl_;

  void upload_tables();
};

/// VRAM-resident offline anchor configuration cache (`R_m ~ |Phi_j|^2`).
template <typename T>
struct GpuAnchorCache {
  DeviceBuffer<T> d_positions;    ///< `[n_cache * coord_dim]`
  DeviceBuffer<T> d_signs;        ///< `[n_cache]`
  DeviceBuffer<T> d_log_abs_phi;  ///< `[n_cache]`
  std::size_t n_cache = 0;
  std::size_t coord_dim = 0;
  double acceptance_rate = 1.0;
  std::string method = "gpu_mcmc";

  /// Upload from a CPU `vmc::AnchorCache` (`positions` `[n_cache, N_e, 3]`).
  static GpuAnchorCache<T> from_host(CudaContext& ctx, const vmc::AnchorCache& host_cache);

  /// Download into a CPU `vmc::AnchorCache` (`positions` `[n_cache, N_e, 3]`).
  vmc::AnchorCache to_host(CudaContext& ctx, std::size_t num_electrons) const;
};

/// Sample `n_cache` thinned configurations directly in VRAM from any `GpuLogPsiBatchFn<T>`
/// (e.g. `GpuRefWavefunction<T>`, `GpuScfTarget<T>`, or frozen `GpuWavefunction<T>`) using
/// harmonic nuclear-distance multi-scale RWMH for simultaneous core `1s` + diffuse Rydberg sampling.
template <typename T>
GpuAnchorCache<T> sample_gpu_anchor_cache(CudaContext& ctx,
                                          const SystemSpec& sys,
                                          const GpuLogPsiBatchFn<T>& phi_log_psi_fn,
                                          std::size_t n_cache,
                                          std::uint64_t seed,
                                          std::size_t n_walkers = 256,
                                          int burn_in_steps = 300,
                                          int thin_steps = 10,
                                          double step_size = 0.35,
                                          bool use_harmonic_nuclear_scale = true,
                                          const std::string& method_label = "gpu_mcmc");

// =============================================================================
// 2. Stage-1 Two-Stage GPU Excited-State Pretraining & Jastrow Positivity Clamp
// =============================================================================

/// Clamp `SimpleEE` Jastrow parameters (`alpha_par`, `alpha_anti`) in `wf.d_params()` to `>= min_alpha`
/// directly in VRAM so `alpha + r` never hits a singularity during excited-state pretraining.
template <typename T>
void clamp_jastrow_params_cuda(CudaContext& ctx,
                               GpuWavefunction<T>& wf,
                               double min_alpha = 1.0e-2);

/// Stage-1a: Hybrid GPU spin-orbital pretraining onto the dominant Slater determinant of `ref_wf`
/// on mini-batches drawn in VRAM from `target_cache`, with NaN-guarded updates & Jastrow clamping.
/// Returns final mini-batch orbital MSE.
template <typename T>
double pretrain_orbitals_from_ref_cuda(CudaContext& ctx,
                                       GpuWavefunction<T>& wf,
                                       const GpuRefWavefunction<T>& ref_wf,
                                       const GpuAnchorCache<T>& target_cache,
                                       std::uint64_t seed,
                                       int iterations = 500,
                                       std::size_t batch_size = 512,
                                       double learning_rate = 1.0e-3,
                                       double max_grad_norm = 0.0);

/// Stage-1b: GPU multi-determinant signed wavefunction pretraining (`pretrain_to_reference_wf`)
/// minimizing overflow-free `asinh(exp(d - log_c))` + Cauchy-Schwarz batch fidelity `0.5 * (1 - F)`
/// with learnable `log_c`, `GpuAdamOptimizer<T>`, NaN-guarded updates, and Jastrow clamping.
/// Returns final mini-batch Cauchy-Schwarz fidelity in `[0, 1]`.
template <typename T>
double pretrain_to_reference_wf_cuda(CudaContext& ctx,
                                     GpuWavefunction<T>& wf,
                                     const GpuAnchorCache<T>& target_cache,
                                     std::uint64_t seed,
                                     int iterations = 500,
                                     std::size_t batch_size = 512,
                                     double learning_rate = 1.0e-4,
                                     double max_grad_norm = 0.0);

// =============================================================================
// 3. GPU Hard Point-Group Symmetry Projector & GPU `<S^2>` / Rydberg Observables
// =============================================================================

/// Hard linear point-group character-projected GPU wavefunction:
///   `Psi_proj(R) = sum_m c_m * Psi_inner(g_m R)`
/// Evaluated 100% in VRAM with exact max-shifted log-sum-exp, cumulant Forward-Laplacian Jet,
/// and reverse-mode parameter VJP (forwarding `d_params()` directly to `inner`).
template <typename T>
class GpuSymmetryProjectedWavefunction final : public GpuWavefunction<T> {
 public:
  GpuSymmetryProjectedWavefunction(std::shared_ptr<GpuWavefunction<T>> inner,
                                   std::vector<net::SymmetryTerm> terms,
                                   std::array<double, 3> origin = {0.0, 0.0, 0.0});

  const SystemSpec& system() const noexcept override { return inner_->system(); }
  std::size_t num_states() const noexcept override { return inner_->num_states(); }
  bool is_complex() const noexcept override { return inner_->is_complex(); }
  bool full_det() const noexcept override { return inner_->full_det(); }
  std::size_t determinants() const noexcept override { return inner_->determinants(); }

  std::size_t num_params() const noexcept override { return inner_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return inner_->param_blocks();
  }

  T* d_params() noexcept override { return inner_->d_params(); }
  const T* d_params() const noexcept override { return inner_->d_params(); }
  void upload_params(CudaContext& ctx, const double* h_params) override {
    inner_->upload_params(ctx, h_params);
  }
  void download_params(CudaContext& ctx, double* h_params) const override {
    inner_->download_params(ctx, h_params);
  }

  GpuWavefunction<T>& inner() noexcept { return *inner_; }
  const GpuWavefunction<T>& inner() const noexcept { return *inner_; }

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
                                      T* d_grad_params_out) const override {
    return inner_->eval_orbitals_mse_grad_batch(ctx, B, d_R, d_target_alpha, d_target_beta,
                                                d_grad_params_out);
  }

 private:
  std::shared_ptr<GpuWavefunction<T>> inner_;
  std::vector<net::SymmetryTerm> terms_;
  std::array<double, 3> origin_{0.0, 0.0, 0.0};
  DeviceBuffer<double> d_mats_9m_;
  DeviceBuffer<double> d_coeffs_m_;
  DeviceBuffer<double> d_origin_3_;
};

/// Batched GPU Wang et al. `<S^2>` local estimator across `B` walkers in VRAM:
///   `S^2_loc(R_b) = M_s * (M_s + 1) + N_< - sum_{i in majority} sum_{j in minority} Psi(R_{i<->j}) / Psi(R)`
/// (`d_denom_sign` and `d_denom_log_abs` may be `nullptr`, in which case they are evaluated internally).
template <typename T>
double eval_s2_local_batch_cuda(CudaContext& ctx,
                                const SystemSpec& sys,
                                const GpuLogPsiBatchFn<T>& log_psi_fn,
                                std::size_t B,
                                const T* d_R_b_x_d,
                                const T* d_denom_sign,
                                const T* d_denom_log_abs,
                                T* d_s2_local_out = nullptr,
                                double log_ratio_clip = 30.0);

/// Evaluate Rydberg spatial extent statistics (`<sum r^2> +/- SE`, `P95(r_max)`) from `[B, D]` VRAM walkers.
template <typename T>
vmc::RydbergExtentStats eval_rydberg_extent_stats_cuda(CudaContext& ctx,
                                                       const SystemSpec& sys,
                                                       std::size_t B,
                                                       const T* d_R_b_x_d);

// =============================================================================
// 4. Stage-2 100% VRAM-Resident Basis-Anchored & Max-Min Excited-State Evaluators
// =============================================================================

/// Scale-invariant GPU clipped signed log-mean-exp `(sign, log|mean|)` matching
/// `basis_anchored_vmc._distributed_clipped_signed_logmeanexp` (`min(TV, 2 * P95)` cap).
template <typename T>
std::pair<double, double> clipped_signed_logmeanexp_cuda(CudaContext& ctx,
                                                         const T* d_signs,
                                                         const T* d_log_abs,
                                                         std::size_t n,
                                                         double clip_scale = 5.0,
                                                         bool clip_from_median = true);

template <typename T>
struct GpuAnchorSpec {
  std::string name = "Phi_0";
  double penalty_lambda = 10.0;
  GpuLogPsiBatchFn<T> phi_log_psi_fn;
  GpuAnchorCache<T> cache;
  std::optional<double> ref_energy = std::nullopt;
  double anchor_fidelity_prior = 1.0;

  static GpuAnchorSpec<T> from_ref_wf(CudaContext& ctx,
                                      std::shared_ptr<const GpuRefWavefunction<T>> ref_wf,
                                      double penalty_lambda,
                                      GpuAnchorCache<T> cache,
                                      std::string name = "Phi_gauss",
                                      std::optional<double> ref_energy = std::nullopt,
                                      double fidelity_prior = 1.0);

  static GpuAnchorSpec<T> from_frozen_nn(CudaContext& ctx,
                                         std::shared_ptr<const GpuWavefunction<T>> frozen_wf,
                                         double penalty_lambda,
                                         GpuAnchorCache<T> cache,
                                         std::string name = "FrozenNN",
                                         std::optional<double> ref_energy = std::nullopt,
                                         double fidelity_prior = 1.0);
};

struct GpuBasisAnchoredLossConfig {
  std::size_t anchor_batch_size = 256;
  double clip_local_energy = 5.0;
  double clip_overlap = 5.0;
  bool clip_from_median = true;
  bool center_at_clipped_energy = true;
  double spin_energy = 0.0;  ///< `> 0` adds `spin_energy * S^2_loc(R)` to local energy
  std::optional<vmc::PointGroupSymmetryConfig> symmetry_config = std::nullopt;
};

struct GpuBasisAnchoredAuxData {
  double loss = 0.0;          ///< `energy + penalty_loss + symm_loss`
  double energy = 0.0;
  double variance = 0.0;
  double clipped_energy = 0.0;
  double penalty_loss = 0.0;
  double s2 = 0.0;
  std::vector<double> fidelities;      ///< `[k]`
  double symm_loss = 0.0;
  std::vector<double> symm_mean;       ///< `[n_symm]`
  std::vector<double> symm_err;        ///< `[n_symm]`
  std::vector<double> symm_var;        ///< `[n_symm]`
  std::vector<double> symm_target_msd; ///< `[n_symm]`
};

/// 100% VRAM-resident Basis-Anchored + Point-Group Symmetry VMC loss & custom-JVP evaluator:
/// - Invariant to arbitrary global shifts `ln|psi| -> ln|psi| + C` (`C = +220` tested to `< 1e-12`).
/// - Supports pure basis-anchoring (`k >= 1, n_symm = 0`), pure point-group symmetry (`k = 0, n_symm >= 1`),
///   and combined symmetry + intra-sector basis anchoring (`k >= 1, n_symm >= 1`).
/// - Accumulates `DeviceKfacStats<T>` EXCLUSIVELY on the live `|psi_theta|^2` walker batch `d_R_b_x_d`,
///   adding rotated symmetry `c_all[:, g] * nabla_theta ln|psi(g R)|` without polluting Fisher curvature.
template <typename T>
class GpuBasisAnchoredEvaluator {
 public:
  GpuBasisAnchoredEvaluator(std::vector<GpuAnchorSpec<T>> anchors,
                            GpuBasisAnchoredLossConfig cfg = {});

  const std::vector<GpuAnchorSpec<T>>& anchors() const noexcept { return anchors_; }
  const GpuBasisAnchoredLossConfig& config() const noexcept { return cfg_; }

  GpuBasisAnchoredAuxData evaluate(CudaContext& ctx,
                                   const GpuWavefunction<T>& wf,
                                   const GpuLocalEnergy<T>& ham,
                                   std::size_t B,
                                   const T* d_R_b_x_d,
                                   std::uint64_t base_seed,
                                   std::uint64_t step_idx,
                                   T* d_E_L_out = nullptr,
                                   T* d_grad_params_out = nullptr,
                                   DeviceKfacStats<T>* kfac_stats = nullptr) const;

 private:
  std::vector<GpuAnchorSpec<T>> anchors_;
  GpuBasisAnchoredLossConfig cfg_;
  DeviceBuffer<double> d_symm_mats_9g_;
  DeviceBuffer<double> d_symm_origs_3g_;
};

/// 100% VRAM-resident Stiefel `St(P, k)` Max-Min Subspace VMC evaluator (`maxmin_anchor.py`).
template <typename T>
class GpuMaxMinEvaluator {
 public:
  GpuMaxMinEvaluator(std::vector<GpuAnchorSpec<T>> subspace_refs,
                     std::vector<double> lambdas,
                     vmc::MaxMinLossConfig cfg = {});

  std::size_t subspace_dim() const noexcept { return refs_.size(); }
  const std::vector<double>& lambdas() const noexcept { return lambdas_; }

  vmc::MaxMinAuxData evaluate(CudaContext& ctx,
                              const GpuWavefunction<T>& wf,
                              const GpuLocalEnergy<T>& ham,
                              std::size_t B,
                              const T* d_R_b_x_d,
                              core::ConstMatrixView u_rot_p_x_k,
                              std::uint64_t base_seed,
                              std::uint64_t step_idx,
                              T* d_E_L_out = nullptr,
                              T* d_grad_params_out = nullptr,
                              DeviceKfacStats<T>* kfac_stats = nullptr) const;

 private:
  std::vector<GpuAnchorSpec<T>> refs_;
  std::vector<double> lambdas_;
  vmc::MaxMinLossConfig cfg_;
};

// =============================================================================
// 5. Multi-State GPU Excited-State Wrappers (`NES-VMC` & `vmc_overlap`)
// =============================================================================

/// `make_total_ansatz` on GPU: `S x S` meta-Slater determinant `det_{j,i}[Psi_i(R^{(j)})]` over
/// stacked `[B, S * D]` walkers (`Pfau et al., Science 2024` Natural-Excited-States VMC), with
/// IEEE FP64 `S x S` LU `slogdet`, exact Jacobi Forward-Laplacian Jet, and exact `M^{-T}` cofactor VJP.
template <typename T>
class GpuTotalAnsatzWavefunction final : public GpuWavefunction<T> {
 public:
  explicit GpuTotalAnsatzWavefunction(std::shared_ptr<GpuWavefunction<T>> inner);

  const SystemSpec& system() const noexcept override { return meta_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return inner_->full_det(); }
  std::size_t determinants() const noexcept override { return inner_->determinants(); }

  std::size_t num_params() const noexcept override { return inner_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return inner_->param_blocks();
  }

  T* d_params() noexcept override { return inner_->d_params(); }
  const T* d_params() const noexcept override { return inner_->d_params(); }
  void upload_params(CudaContext& ctx, const double* h_params) override {
    inner_->upload_params(ctx, h_params);
  }
  void download_params(CudaContext& ctx, double* h_params) const override {
    inner_->download_params(ctx, h_params);
  }

  std::size_t num_excited_states() const noexcept { return n_states_; }
  GpuWavefunction<T>& inner() noexcept { return *inner_; }
  const GpuWavefunction<T>& inner() const noexcept { return *inner_; }

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R_concat,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R_concat,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R_concat,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext&,
                                      std::size_t,
                                      const T*,
                                      const T*,
                                      const T*,
                                      T*) const override {
    return 0.0;
  }

 private:
  std::shared_ptr<GpuWavefunction<T>> inner_;
  std::size_t n_states_ = 1;
  SystemSpec meta_sys_;
};

/// `make_state_trace` on GPU: diagonal trace `sum_{j=0}^{S-1} ln|Psi_j(R^{(j)})|` over `[B, S * D]`
/// walkers for excited-state `vmc_overlap` MCMC sampling.
template <typename T>
class GpuStateTraceWavefunction final : public GpuWavefunction<T> {
 public:
  explicit GpuStateTraceWavefunction(std::shared_ptr<GpuWavefunction<T>> inner);

  const SystemSpec& system() const noexcept override { return meta_sys_; }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return false; }
  bool full_det() const noexcept override { return inner_->full_det(); }
  std::size_t determinants() const noexcept override { return inner_->determinants(); }

  std::size_t num_params() const noexcept override { return inner_->num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return inner_->param_blocks();
  }

  T* d_params() noexcept override { return inner_->d_params(); }
  const T* d_params() const noexcept override { return inner_->d_params(); }
  void upload_params(CudaContext& ctx, const double* h_params) override {
    inner_->upload_params(ctx, h_params);
  }
  void download_params(CudaContext& ctx, double* h_params) const override {
    inner_->download_params(ctx, h_params);
  }

  std::size_t num_excited_states() const noexcept { return n_states_; }
  GpuWavefunction<T>& inner() noexcept { return *inner_; }
  const GpuWavefunction<T>& inner() const noexcept { return *inner_; }

  void eval_log_psi_batch(CudaContext& ctx,
                          std::size_t B,
                          const T* d_R_concat,
                          T* d_sign,
                          T* d_log_abs) const override;

  void eval_jet_batch(CudaContext& ctx,
                      std::size_t B,
                      const T* d_R_concat,
                      T* d_sign,
                      T* d_log_abs,
                      T* d_grad_r,
                      T* d_lap_r,
                      const T* d_metric_chol_LT = nullptr) const override;

  void eval_param_grad_batch_view(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R_concat,
                                  const T* d_walker_weights,
                                  T* d_grad_params_out,
                                  DeviceMatrixView<T> d_spring_O_out,
                                  DeviceKfacStats<T>* kfac_stats = nullptr,
                                  T* d_sign_out = nullptr,
                                  T* d_log_abs_out = nullptr) const override;

  double eval_orbitals_mse_grad_batch(CudaContext&,
                                      std::size_t,
                                      const T*,
                                      const T*,
                                      const T*,
                                      T*) const override {
    return 0.0;
  }

 private:
  std::shared_ptr<GpuWavefunction<T>> inner_;
  std::size_t n_states_ = 1;
  SystemSpec meta_sys_;
};

struct GpuMultiStateEnergyStats {
  double trace_mean = 0.0;
  std::vector<double> state_energies;  ///< `[S]` batch-averaged diagonal `(Psi^{-1} H Psi)_{s,s}`
};

/// Evaluate NES-VMC `[B, S, S]` local energy matrix `E_mat(b) = M(b)^{-1} * (H Psi)(b)` in VRAM,
/// writing `d_trace_E_L_out[b] = Tr(E_mat(b))` (`[B]`) and returning diagonal `state_energies`.
template <typename T>
GpuMultiStateEnergyStats eval_multistate_local_energy_cuda(CudaContext& ctx,
                                                           const GpuWavefunction<T>& base_wf,
                                                           const GpuLocalEnergy<T>& single_state_ham,
                                                           std::size_t B,
                                                           const T* d_R_b_x_sd,
                                                           std::uint64_t base_seed,
                                                           std::uint64_t step_idx,
                                                           T* d_trace_E_L_out,
                                                           T* d_E_mat_b_x_s_x_s_out = nullptr);

struct GpuEnergyOverlapAuxData {
  double loss = 0.0;
  double weighted_clipped_energy = 0.0;
  double penalty_loss = 0.0;
  std::vector<double> state_energies;   ///< `[S]`
  std::vector<double> state_variances;  ///< `[S]`
  core::Tensor<double> mean_s_ij;       ///< `[S, S]`
};

/// GPU Orthogonal-Penalty Excited-State Evaluator (`objective = "vmc_overlap"`).
template <typename T>
class GpuEnergyOverlapEvaluator {
 public:
  explicit GpuEnergyOverlapEvaluator(vmc::EnergyOverlapLossConfig cfg = {}) : cfg_(std::move(cfg)) {}

  GpuEnergyOverlapAuxData evaluate(CudaContext& ctx,
                                   const GpuWavefunction<T>& base_wf,
                                   const GpuLocalEnergy<T>& single_state_ham,
                                   std::size_t B,
                                   const T* d_R_b_x_sd,
                                   std::uint64_t base_seed,
                                   std::uint64_t step_idx,
                                   T* d_trace_E_L_out = nullptr,
                                   T* d_grad_params_out = nullptr,
                                   DeviceKfacStats<T>* kfac_stats = nullptr) const;

 private:
  vmc::EnergyOverlapLossConfig cfg_;
};

// =============================================================================
// 6. Stage-3 GPU Post-Convergence Guiding, `<S^2>` & Rydberg Diagnostics
// =============================================================================

struct GpuPostConvergenceReport {
  vmc::PostConvergenceReport report;
  double s2_mean = 0.0;
};

/// Run Stage-3 post-convergence Guiding overlap, multiplier `mu_j^2`, `<S^2>`, Rydberg extent
/// (`<sum r^2>`, `P95(r_max)`), point-group symmetry blocking, and `delta_E_shift` diagnostics on GPU.
template <typename T>
GpuPostConvergenceReport evaluate_post_convergence_diagnostics_cuda(
    CudaContext& ctx,
    const GpuWavefunction<T>& wf,
    const GpuLocalEnergy<T>& ham,
    std::size_t init_batch_size,
    const T* d_init_walkers_b_x_d,
    const std::vector<GpuAnchorSpec<T>>& anchors,
    std::uint64_t seed,
    std::size_t n_energy_samples = 2048,
    std::size_t n_guide_samples = 2048,
    int burn_in_steps = 200,
    int thin_steps = 5,
    double step_size = 0.35,
    const std::optional<vmc::PointGroupSymmetryConfig>& symmetry_config = std::nullopt);

}  // namespace ferminet::cuda
