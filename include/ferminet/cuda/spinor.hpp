#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#include "ferminet/net/spinor.hpp"
#include "ferminet/system.hpp"

namespace ferminet::cuda {

// =============================================================================
// 1. `GpuNuclearSingularityWavefunction<T>`: GPU `(r / (r + rho))^s` Wrapper
// =============================================================================

/// Wraps any scalar `GpuWavefunction<T>` (`GpuFermiNet<T>` or `GpuPsiformer<T>`) with the exact
/// parameter-free relativistic Dirac/ZORA nuclear singularity factor
///   `ln S(R) = sum_{i, A: Z_A > 0} s_{A, ell} * ln(r_{iA} / (r_{iA} + rho_A))`,
/// matching CPU `ham::NuclearSingularityWavefunction` in both Euclidean and `d_metric_chol_LT`
/// Forward-Laplacian metrics while forwarding `d_params()`, VJP/KFAC/SPRING, and SCF orbital-MSE
/// pretraining directly to the inner smooth GPU wavefunction.
template <typename T>
class GpuNuclearSingularityWavefunction final : public GpuWavefunction<T> {
 public:
  struct AtomSingularityDev {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
    double s = 0.0;
    double rho = 0.5;
  };

  GpuNuclearSingularityWavefunction(CudaContext& ctx,
                                    std::shared_ptr<GpuWavefunction<T>> inner,
                                    const SystemSpec& sys,
                                    double singularity_radius = 0.0,
                                    int ell = 0,
                                    double speed_of_light = 137.035999084);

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
    return inner_->eval_orbitals_mse_grad_batch(
        ctx, B, d_R, d_target_alpha, d_target_beta, d_grad_params_out);
  }

 private:
  std::shared_ptr<GpuWavefunction<T>> inner_;
  std::size_t nelec_ = 0;
  std::size_t natoms_ = 0;
  DeviceBuffer<AtomSingularityDev> d_sing_atoms_;
};

// =============================================================================
// 2. `GpuSpinorWavefunction<T>`: CUDA GPU Two-Component Complex Spinor Network
// =============================================================================

/// Walker-batched CUDA GPU implementation of `net::SpinorWavefunction` (`T = float` & `T = double`):
///   - Supports both `SpinorPsiformer` (`LayerNorm`/`RMSNorm`, `Post`/`Pre`, `final_norm`,
///     `mlp_linear_out`, `residual_init_scale`) and `SpinorFermiNet` (`3*d1 + 2*d2` streams).
///   - Exact `(sigma . rhat_A)` SO-adapted spinor channels, hyperboloid `s_{1/2}` + 2nd-order
///     Pade-Thomson `p_{1/2}` sub-core cusps, `(r/(r+rho))^s` nuclear singularity, and dynamical-spin
///     `SimpleEE` / `SpatialEE` Jastrows (`|alpha|` positivity-guarded).
///   - Evaluates all `B_c * |G|` symmetry-projected geometries (`C_K` `target_mj`, `T`/`O`/`D4_A2`
///     `j0_projection`) in a SINGLE fused cuBLAS batch!
///   - Promotes all complex Slater `slogdet`, Gauss-Jordan inverses, Forward-Laplacians, Jastrows,
///     and nuclear singularities to **IEEE FP64** on device!
///   - Computes complex Wirtinger VJP, complex `DeviceKfacStats<T>` (`A` once + `G_re + G_im` and
///     `2*(O_re^2 + O_im^2)` diagonals), complex SPRING `(O_re, O_im)`, and complex 2c-GHF
///     orbital-MSE pretraining entirely in VRAM!
template <typename T>
class GpuSpinorWavefunction final : public GpuWavefunction<T> {
 public:
  struct GroupElemDev {
    double R_T[9];
    double u00_re, u00_im;
    double u01_re, u01_im;
    double u10_re, u10_im;
    double u11_re, u11_im;
  };

  GpuSpinorWavefunction(CudaContext& ctx, const net::SpinorWavefunction& cpu_wf);

  GpuSpinorWavefunction(CudaContext& ctx,
                        const SystemSpec& sys,
                        const net::SpinorConfig& cfg = {},
                        std::uint64_t init_seed = 42ULL);

  const SystemSpec& system() const noexcept override { return ref_wf_.system(); }
  std::size_t num_states() const noexcept override { return 1; }
  bool is_complex() const noexcept override { return true; }
  bool full_det() const noexcept override { return true; }
  std::size_t determinants() const noexcept override { return ref_wf_.effective_determinants(); }

  std::size_t num_params() const noexcept override { return ref_wf_.num_params(); }
  const std::vector<ParamBlockMeta>& param_blocks() const noexcept override {
    return ref_wf_.param_blocks();
  }

  T* d_params() noexcept override { return d_params_.data(); }
  const T* d_params() const noexcept override { return d_params_.data(); }

  void upload_params(CudaContext& ctx, const double* h_params) override;
  void download_params(CudaContext& ctx, double* h_params) const override;

  const net::SpinorWavefunction& ref_cpu_wavefunction() const noexcept { return ref_wf_; }
  const net::SpinorConfig& config() const noexcept { return ref_wf_.config(); }
  bool is_continuous_spin() const noexcept { return ref_wf_.is_continuous_spin(); }
  bool has_spin_free_components() const noexcept { return ref_wf_.has_spin_free_components(); }
  std::size_t base_determinants() const noexcept { return ref_wf_.base_determinants(); }
  std::size_t effective_determinants() const noexcept { return ref_wf_.effective_determinants(); }
  std::size_t group_size() const noexcept { return ref_wf_.group_elements().size(); }

  // ---------------------------------------------------------------------------
  // VRAM Per-Walker Spin Buffer (`[B, N_e]` in IEEE FP64)
  // ---------------------------------------------------------------------------
  void ensure_default_spins(CudaContext& ctx, std::size_t B) const;
  void upload_spins(CudaContext& ctx, std::size_t B, const double* h_spins_b_x_ne);
  void download_spins(CudaContext& ctx, std::size_t B, double* h_spins_b_x_ne_out) const;
  double* d_spins() noexcept { return d_spins_.data(); }
  const double* d_spins() const noexcept { return d_spins_.data(); }
  std::size_t spins_batch_capacity() const noexcept {
    const std::size_t ne = system().num_electrons();
    return (ne > 0) ? (d_spins_.size() / ne) : 0;
  }

  // ---------------------------------------------------------------------------
  // Spinor Component, Jastrow & Singularity Batch Primitives (FP64 Outputs)
  // ---------------------------------------------------------------------------

  /// Evaluate `[B, 4, K_eff, N_e, N_e]` spinor orbital components `(up_re, up_im, dn_re, dn_im)`
  /// in IEEE FP64 (`d_spins_f64` may be `nullptr` when `!eff_spin_in_backbone()`).
  void eval_spinor_components_batch(CudaContext& ctx,
                                    std::size_t B,
                                    const T* d_R_b_x_3ne,
                                    const double* d_spins_f64,
                                    double* d_comp_b_4_keff_n_n_out) const;

  /// Evaluate `[B_c, 4, K_eff, N_e, N_e]` primal components, `[B_c, D, 4, K_eff, N_e, N_e]` spatial
  /// Jacobians, and `[B_c, 4, K_eff, N_e, N_e]` Laplacians in IEEE FP64 (`d_metric_chol_LT` optional).
  void eval_spinor_components_jet_batch(CudaContext& ctx,
                                        std::size_t B_c,
                                        const T* d_R_b_x_3ne,
                                        const double* d_spins_f64,
                                        const T* d_metric_chol_LT,
                                        double* d_comp_out,
                                        double* d_jac_out,
                                        double* d_lap_out) const;

  /// Evaluate real Jastrow `J(R, S)` (`d_j_val_out [B]`), optional `d_grad_j_out [B, 3*N_e]`,
  /// and optional `d_lap_j_out [B]` in IEEE FP64.
  void eval_spinor_jastrow_batch(CudaContext& ctx,
                                 std::size_t B,
                                 const T* d_R_b_x_3ne,
                                 const double* d_spins_f64,
                                 const T* d_metric_chol_LT,
                                 double* d_j_val_out,
                                 double* d_grad_j_out = nullptr,
                                 double* d_lap_j_out = nullptr) const;

  /// Evaluate single-electron spin-flip Jastrow differences `delta_J[b, i] = J(S^{(i)}) - J(S)`
  /// (`[B, N_e]`) and optional Euclidean spatial gradients `grad_delta_J [B, N_e, 3*N_e]` in FP64.
  void eval_spin_flip_jastrow_deltas_batch(CudaContext& ctx,
                                           std::size_t B,
                                           const T* d_R_b_x_3ne,
                                           const double* d_spins_f64,
                                           double* d_delta_j_b_ne_out,
                                           double* d_grad_delta_j_b_ne_3n_out = nullptr) const;

  /// Evaluate nuclear singularity `S(R)` (`d_s_val_out [B]`), optional `d_grad_s_out [B, 3*N_e]`,
  /// and optional `d_lap_s_out [B]` in IEEE FP64.
  void eval_spinor_singularity_batch(CudaContext& ctx,
                                     std::size_t B,
                                     const T* d_R_b_x_3ne,
                                     const T* d_metric_chol_LT,
                                     double* d_s_val_out,
                                     double* d_grad_s_out = nullptr,
                                     double* d_lap_s_out = nullptr) const;

  // ---------------------------------------------------------------------------
  // Full Complex Wavefunction Evaluation (`FP64` & `GpuWavefunction<T>` Overrides)
  // ---------------------------------------------------------------------------

  void eval_log_psi_with_spins_fp64_batch(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_R_b_x_3ne,
                                          const double* d_spins_f64,
                                          double* d_phase_out,
                                          double* d_log_abs_out) const;

  void eval_jet_with_spins_fp64_batch(CudaContext& ctx,
                                      std::size_t B,
                                      const T* d_R_b_x_3ne,
                                      const double* d_spins_f64,
                                      double* d_phase_out,
                                      double* d_log_abs_out,
                                      double* d_grad_log_abs_out,
                                      double* d_grad_phase_out,
                                      double* d_lap_log_abs_out,
                                      double* d_lap_phase_out,
                                      const T* d_metric_chol_LT = nullptr) const;

  /// Batched complex reverse-mode VJP + complex SPRING `(O_re, O_im)` + complex KFAC curvature:
  ///   - `d_w_re_f64` / `d_w_im_f64`: `[B]` per-walker cotangent weights (`nullptr` -> `w_re = 1, w_im = 0`).
  ///   - `d_grad_params_out`: `[P]` overwritten (`=`) with `sum_b (w_re[b] * O_re[b] + w_im[b] * O_im[b])`.
  ///   - `d_O_re_out` / `d_O_im_out`: optional `[B, P]` unweighted sensitivities `d(ln|Psi|)/dtheta`
  ///     and `d(arg Psi)/dtheta` for `GpuSpringOptimizer<T>::step_complex_inplace`.
  ///   - `kfac_stats`: optional `DeviceKfacStats<T>*` receiving complex predictive Fisher `(A, G_re + G_im)`
  ///     and `2 * (O_re^2 + O_im^2)` diagonals.
  void eval_param_grad_complex_batch(CudaContext& ctx,
                                     std::size_t B,
                                     const T* d_R_b_x_3ne,
                                     const double* d_spins_f64,
                                     const double* d_w_re_f64,
                                     const double* d_w_im_f64,
                                     T* d_grad_params_out,
                                     DeviceMatrixView<T> d_O_re_out = {},
                                     DeviceMatrixView<T> d_O_im_out = {},
                                     DeviceKfacStats<T>* kfac_stats = nullptr,
                                     double* d_phase_out = nullptr,
                                     double* d_log_abs_out = nullptr) const;

  /// Batched complex 2c-GHF orbital-MSE pretraining loss & gradient (`1/(B*K*N^2) sum |O_NN - O_GHF|^2`):
  /// `d_target_ghf_re` & `d_target_ghf_im` have shape `[B, N_e, N_e]` in IEEE FP64.
  double eval_ghf_orbitals_mse_grad_batch(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_R_b_x_3ne,
                                          const double* d_spins_f64,
                                          const double* d_target_ghf_re_b_n_n,
                                          const double* d_target_ghf_im_b_n_n,
                                          T* d_grad_params_out) const;

  // `GpuWavefunction<T>` base interface (uses internal `d_spins_`):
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
  void init_device_tables(CudaContext& ctx);

  void eval_expanded_geoms_primal(CudaContext& ctx,
                                  std::size_t B_eff,
                                  const T* d_R_eff,
                                  const double* d_spins_eff_f64,
                                  double* d_comp_eff_4_kb_n_n_out) const;

  void eval_expanded_geoms_jet(CudaContext& ctx,
                               std::size_t B_eff,
                               const T* d_R_eff,
                               const double* d_spins_eff_f64,
                               const T* d_L_eff,
                               double* d_comp_eff_out,
                               double* d_jac_eff_out,
                               double* d_lap_eff_out) const;

  void eval_branch_vjp_chunk(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             const T* d_R_br,
                             const double* d_spins_c_f64,
                             double* d_phase_c_out,
                             double* d_log_abs_c_out,
                             bool need_vjp,
                             DeviceMatrixView<T> O_re_c_out,
                             DeviceMatrixView<T> O_im_c_out,
                             DeviceKfacStats<T>* kfac_stats) const;

  net::SpinorWavefunction ref_wf_;
  DeviceBuffer<T> d_params_;
  DeviceBuffer<T> d_atoms_;
  DeviceBuffer<double> d_atoms_f64_;
  DeviceBuffer<net::SpinorWavefunction::ThomsonAtom> d_thomson_atoms_;
  DeviceBuffer<net::SpinorWavefunction::SingAtom> d_sing_atoms_;
  DeviceBuffer<GroupElemDev> d_group_elems_;
  DeviceBuffer<double> d_z_scales_;
  mutable DeviceBuffer<double> d_spins_;
};

}  // namespace ferminet::cuda
