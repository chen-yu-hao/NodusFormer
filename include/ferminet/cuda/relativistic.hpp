#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/spinor.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_REL_UNDEF_EXT 1
#define __extension__
#endif
#include "ferminet/ham/hamiltonian.hpp"
#include "ferminet/ham/relativistic.hpp"
#if defined(FERMINET_CUDA_REL_UNDEF_EXT)
#undef __extension__
#undef FERMINET_CUDA_REL_UNDEF_EXT
#endif

namespace ferminet::cuda {

// =============================================================================
// 1. `GpuComplexLossClipper<T>`: Complex VMC Local Energy Clipping & Cotangents
// =============================================================================

struct GpuComplexLossStats {
  double energy_mean_re = 0.0;
  double energy_mean_im = 0.0;
  double energy_var = 0.0;
  double energy_std = 0.0;
  double clipped_mean_re = 0.0;
  double clipped_mean_im = 0.0;
};

/// Complex local energy clipper matching `vmc::LossEvaluator` (`loss.py` lines 291-299):
///   - Clips `(d_E_re_f64, d_E_im_f64)` (`[B]`) with `separate_imag_median = false`,
///   - Writes `d_w_re_out[b] = 2 * p_b * diff_re[b]` and `d_w_im_out[b] = 2 * p_b * clipped_im[b]`
///     directly into VRAM for `GpuSpinorWavefunction<T>::eval_param_grad_complex_batch`.
template <typename T>
class GpuComplexLossClipper {
 public:
  explicit GpuComplexLossClipper(GpuLossClipConfig cfg = {}) : cfg_(cfg) {}
  explicit GpuComplexLossClipper(const vmc::VmcLossConfig& vcfg) {
    cfg_.clip_local_energy = vcfg.clip_local_energy;
    cfg_.clip_from_median = vcfg.clip_from_median;
    cfg_.center_at_clipped_energy = vcfg.center_at_clipped_energy;
  }

  const GpuLossClipConfig& config() const noexcept { return cfg_; }

  GpuComplexLossStats clip_and_weight(CudaContext& ctx,
                                      std::size_t B,
                                      const double* d_E_re_f64,
                                      const double* d_E_im_f64,
                                      double* d_w_re_f64_out = nullptr,
                                      double* d_w_im_f64_out = nullptr,
                                      const double* d_walker_weights_f64 = nullptr) const;

 private:
  GpuLossClipConfig cfg_{};
};

// =============================================================================
// 2. `GpuSpinorGhfTarget<T>`: VRAM 2-Component Complex GHF Pretraining Target
// =============================================================================

template <typename T>
class GpuSpinorGhfTarget {
 public:
  GpuSpinorGhfTarget(CudaContext& ctx, ham::SpinorGhfSpec spec);

  const ham::SpinorGhfSpec& spec() const noexcept { return spec_; }
  bool valid() const noexcept { return spec_.valid(); }
  std::size_t num_ao() const noexcept { return spec_.basis.num_ao(); }
  std::size_t num_electrons() const noexcept { return spec_.system.num_electrons(); }

  /// Evaluate `[B, N_e, N_e]` complex GHF Slater matrices `(d_target_re_out, d_target_im_out)`
  /// and optional `[B]` GHF `slogdet` `(d_phase_out, d_log_abs_out)` in IEEE FP64!
  void eval_target_and_slogdet_batch(CudaContext& ctx,
                                     std::size_t B,
                                     const T* d_R_b_x_3ne,
                                     const double* d_spins_b_x_ne,
                                     bool continuous_spin,
                                     double* d_target_re_b_nn_out,
                                     double* d_target_im_b_nn_out,
                                     double* d_phase_b_out = nullptr,
                                     double* d_log_abs_b_out = nullptr) const;

 private:
  ham::SpinorGhfSpec spec_;
  std::unique_ptr<GpuScfTarget<double>> ao_eval_;
  DeviceBuffer<double> d_cr_up_;
  DeviceBuffer<double> d_cr_dn_;
  DeviceBuffer<double> d_ci_up_;
  DeviceBuffer<double> d_ci_dn_;
  bool has_im_ = false;
};

// =============================================================================
// 3. `GpuSpinorSampler<T>`: 100% VRAM Spinor MCMC (`2x2` Woodbury & `2^N` Marg)
// =============================================================================

struct GpuSpinorSamplerStats {
  double pmove = 0.0;
  double spin_pmove = 0.0;
  double move_width = 0.02;
};

template <typename T>
class GpuSpinorSampler {
 public:
  GpuSpinorSampler(CudaContext& ctx,
                   const SystemSpec& sys,
                   const net::SpinorMcmcConfig& cfg,
                   double adapt_frequency = 100.0,
                   double target_pmove = 0.50);

  double move_width() const noexcept { return move_width_; }
  void set_move_width(double w) noexcept { move_width_ = w; }
  const net::SpinorMcmcConfig& config() const noexcept { return cfg_; }

  /// Execute one full MCMC sweep in VRAM on `d_R_inout [B, 3*N_e]` and `d_spins_inout [B, N_e]`.
  GpuSpinorSamplerStats step_spinor(CudaContext& ctx,
                                    const GpuSpinorWavefunction<T>& wf,
                                    std::size_t B,
                                    T* d_R_inout,
                                    double* d_spins_inout,
                                    std::uint64_t base_seed,
                                    std::uint64_t step_idx,
                                    bool allow_width_adapt = true);

  /// Execute one full MCMC sweep sampling from 2c-GHF reference `ghf_target` (for `scf_fraction > 0` pretraining).
  GpuSpinorSamplerStats step_ghf_reference(CudaContext& ctx,
                                           const GpuSpinorGhfTarget<T>& ghf_target,
                                           bool continuous_spin,
                                           std::size_t B,
                                           T* d_R_inout,
                                           double* d_spins_inout,
                                           std::uint64_t base_seed,
                                           std::uint64_t step_idx);

 private:
  SystemSpec sys_;
  net::SpinorMcmcConfig cfg_;
  double move_width_ = 0.02;
  double adapt_freq_ = 100.0;
  double target_pmove_ = 0.50;
  double pmove_sum_ = 0.0;
  int pmove_cnt_ = 0;
  DeviceBuffer<double> d_atoms_f64_;
};

// =============================================================================
// 4. `GpuRelativisticEngine<T>`: GPU ZORA-SOC, `SO-ECP`, `BP-SO-2e` & Observables
// =============================================================================

template <typename T>
class GpuRelativisticEngine {
 public:
  struct SoEcpPrimDev {
    int n = 2;
    double alpha = 1.0;
    double coeff = 0.0;
  };

  struct SoEcpEntryDev {
    std::size_t atom_idx = 0;
    double ax = 0.0, ay = 0.0, az = 0.0;
    int l_max = 0;
    double r_cut = 12.0;
    int arep_off[8]{};
    int arep_cnt[8]{};
    int sorep_off[8]{};
    int sorep_cnt[8]{};
  };

  GpuRelativisticEngine(CudaContext& ctx,
                        const SystemSpec& eff_sys,
                        const ham::ZoraOptions& zora_opts = {},
                        const std::vector<const ham::SOECPAtomSpec*>& so_ecp_specs = {},
                        const ham::SOECPOptions& so_ecp_opts = {},
                        const ham::HamiltonianOptions& scalar_ham_opts = {});

  GpuRelativisticEngine(CudaContext& ctx, const ham::LocalEnergyEvaluator& cpu_eval);

  const SystemSpec& effective_system() const noexcept { return eff_sys_; }
  const GpuLocalEnergy<T>& local_hamiltonian() const noexcept { return local_ham_; }
  bool has_so_ecp() const noexcept { return !h_so_entries_.empty(); }
  const ham::ZoraOptions& zora_options() const noexcept { return zora_opts_; }
  const ham::SOECPOptions& so_ecp_options() const noexcept { return so_ecp_opts_; }

  /// Evaluate full ZORA + ZORA-SOC local energy `(d_E_re_f64 [B], d_E_im_f64 [B])` in IEEE FP64
  /// (plus optional Euclidean `d_grad_re_f64 [B, 3*N_e]` & `d_grad_im_f64 [B, 3*N_e]` for `zora_d_ibp`).
  void eval_zora_so_energy_batch(CudaContext& ctx,
                                 const GpuSpinorWavefunction<T>& wf,
                                 std::size_t B,
                                 const T* d_R_b_x_3ne,
                                 const double* d_spins_b_x_ne,
                                 double* d_E_re_f64_out,
                                 double* d_E_im_f64_out,
                                 double* d_grad_re_f64_out = nullptr,
                                 double* d_grad_im_f64_out = nullptr) const;

  /// Evaluate full 2-component `SO-ECP` (`T + V_ee + V_ei + V_ii + V_loc + V_AREP + V_SOREP`)
  /// local energy `(d_E_re_f64 [B], d_E_im_f64 [B])` in IEEE FP64!
  void eval_so_ecp_energy_batch(CudaContext& ctx,
                                const GpuSpinorWavefunction<T>& wf,
                                std::size_t B,
                                const T* d_R_b_x_3ne,
                                const double* d_spins_b_x_ne,
                                std::uint64_t seed,
                                std::uint64_t step,
                                double* d_E_re_f64_out,
                                double* d_E_im_f64_out,
                                const double* d_fixed_so3_rot_b_ne_na_9 = nullptr) const;

  /// Evaluate nonlocal `V_AREP + V_SOREP` (`sorep_only = true` for `e_so` observable) in IEEE FP64.
  void eval_so_ecp_nonlocal_batch(CudaContext& ctx,
                                  const GpuSpinorWavefunction<T>& wf,
                                  std::size_t B,
                                  const T* d_R_b_x_3ne,
                                  const double* d_spins_b_x_ne,
                                  std::uint64_t seed,
                                  std::uint64_t step,
                                  bool sorep_only,
                                  bool use_obs_grid,
                                  double* d_vnl_re_f64_out,
                                  double* d_vnl_im_f64_out,
                                  const double* d_fixed_so3_rot_b_ne_na_9 = nullptr) const;

  // ---------------------------------------------------------------------------
  // Relativistic Observables (IEEE FP64 Outputs)
  // ---------------------------------------------------------------------------

  /// Evaluate complex Scaled ZORA `zora_d_ibp` (`[B]`) from Euclidean `(d_grad_re_f64, d_grad_im_f64)`.
  void eval_scaled_zora_d_ibp_complex_batch(CudaContext& ctx,
                                            std::size_t B,
                                            const T* d_R_b_x_3ne,
                                            const double* d_grad_re_f64,
                                            const double* d_grad_im_f64,
                                            double* d_d_ibp_f64_out) const;

  /// Evaluate Hermitian operator `zora_d` (`[B]`) for `GpuSpinorWavefunction<T>` in 1 Jet pass.
  void eval_scaled_zora_d_op_spinor_batch(CudaContext& ctx,
                                          const GpuSpinorWavefunction<T>& wf,
                                          std::size_t B,
                                          const T* d_R_b_x_3ne,
                                          const double* d_spins_b_x_ne,
                                          double* d_d_op_f64_out) const;

  /// Evaluate `[B, 4]` `(e_so, sz, lz, jz)` about `center` (both `zora_so` and `so_ecp` supported).
  void eval_spin_orbit_observable_batch(CudaContext& ctx,
                                        const GpuSpinorWavefunction<T>& wf,
                                        std::size_t B,
                                        const T* d_R_b_x_3ne,
                                        const double* d_spins_b_x_ne,
                                        const std::array<double, 3>& center,
                                        bool is_so_ecp,
                                        double* d_obs_b_x_4_out) const;

  /// Evaluate `[B, 3]` `(bp_sso, bp_soo, bp_so_2e)` explicit 2e Breit-Pauli spin-orbit observable.
  void eval_bp_so_2e_observable_batch(CudaContext& ctx,
                                      const GpuSpinorWavefunction<T>& wf,
                                      std::size_t B,
                                      const T* d_R_b_x_3ne,
                                      const double* d_spins_b_x_ne,
                                      double switch_width,
                                      bool marginalize_spins,
                                      double* d_obs_b_x_3_out) const;

  /// Evaluate `[B]` exact `2^N`-marginalized `<S^2>` observable on GPU.
  void eval_marginalized_s2_batch(CudaContext& ctx,
                                  const GpuSpinorWavefunction<T>& wf,
                                  std::size_t B,
                                  const T* d_R_b_x_3ne,
                                  double* d_s2_b_out) const;

  /// Evaluate `[B, 6]` `(mv, d1, d2, ssc, oo, total)` scalar Breit-Pauli observable on GPU.
  void eval_breit_pauli_scalar_batch(CudaContext& ctx,
                                     const GpuWavefunction<T>& wf,
                                     std::size_t B,
                                     const T* d_R_b_x_3ne,
                                     double contact_width,
                                     double* d_obs_b_x_6_out) const;

 private:
  void eval_zora_so_energy_impl(CudaContext& ctx,
                                const GpuSpinorWavefunction<T>& wf,
                                std::size_t B,
                                const T* d_R_b_x_3ne,
                                const double* d_spins_b_x_ne,
                                bool spin_orbit_flag,
                                double* d_E_re_f64_out,
                                double* d_E_im_f64_out,
                                double* d_grad_re_f64_out,
                                double* d_grad_im_f64_out) const;

  SystemSpec eff_sys_;
  ham::ZoraOptions zora_opts_;
  ham::SOECPOptions so_ecp_opts_;
  GpuLocalEnergy<T> local_ham_;

  std::vector<SoEcpEntryDev> h_so_entries_;
  DeviceBuffer<SoEcpEntryDev> d_so_entries_;
  DeviceBuffer<SoEcpPrimDev> d_so_prims_;
  std::size_t nq_train_ = 0;
  std::size_t nq_obs_ = 0;
  DeviceBuffer<double> d_quad_pts_train_;
  DeviceBuffer<double> d_quad_wts_train_;
  DeviceBuffer<double> d_quad_pts_obs_;
  DeviceBuffer<double> d_quad_wts_obs_;
  DeviceBuffer<double> d_atoms_f64_;
  DeviceBuffer<double> d_charges_f64_;
};

}  // namespace ferminet::cuda
