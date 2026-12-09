#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/ham_vmc.hpp"
#include "ferminet/cuda/runtime.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_CH_UNDEF_EXT 1
#define __extension__
#endif
#include "ferminet/ham/core_hole.hpp"
#if defined(FERMINET_CUDA_CH_UNDEF_EXT)
#undef __extension__
#undef FERMINET_CUDA_CH_UNDEF_EXT
#endif

namespace ferminet::cuda {

/// 100% VRAM-resident native CUDA Core-Hole Projector Evaluator (`T = float` & `T = double`):
///   `N_L(R) = \sum_{j \in top-k(\sigma)} \chi(r_j) \int \chi(r') [\Psi(R_{j \to r'}) / \Psi(R)] d^3r'`
///
/// Design highlights:
///   - Zero intermediate host synchronizations inside `eval_batch` (fixed displaced-point count per
///     walker eliminates dynamic prefix scans).
///   - Register-resident IEEE FP64 GTO evaluation of `\chi(r)` (skips zero-weight shells, avoids
///     allocating `[N_pts, N_AO]` global buffers).
///   - Stateless Philox4x32-10 RNG + Shoemake unit-quaternion SO(3) rotations on device.
///   - Supports `quadrature` (6-pt octahedral & 12-pt icosahedral), unbiased Horvitz-Thompson
///     single-electron sampling (`sample_electrons = 1`, `HT 4x6`), unbiased `importance`
///     (antithetic Gaussian mixture), and unbiased `stratified` estimators.
///   - Reuses cached `(d_denom_sign, d_denom_log_abs)` from `GpuLocalEnergy::eval_batch` with zero
///     redundant forward wavefunction evaluations.
///   - IEEE FP64 internal accumulation and 2-pass variance reduction (40-byte D2H summary transfer).
template <typename T>
class GpuCoreHoleProjector {
 public:
  GpuCoreHoleProjector(const SystemSpec& sys,
                       ham::CoreOrbitalSpec orbital,
                       ham::CoreHoleOptions opts = {},
                       std::size_t max_quad_batch = 131072);
  ~GpuCoreHoleProjector();

  GpuCoreHoleProjector(const GpuCoreHoleProjector&) = delete;
  GpuCoreHoleProjector& operator=(const GpuCoreHoleProjector&) = delete;
  GpuCoreHoleProjector(GpuCoreHoleProjector&&) noexcept;
  GpuCoreHoleProjector& operator=(GpuCoreHoleProjector&&) noexcept;

  const SystemSpec& system() const noexcept;
  const ham::CoreHoleProjector& cpu_projector() const noexcept;
  const ham::CoreHoleOptions& options() const noexcept;
  int k_electrons() const noexcept;
  int n_eval_electrons() const noexcept;
  int n_points_per_electron() const noexcept;

  void set_max_quad_batch(std::size_t max_quad_batch) noexcept {
    max_quad_batch_ = (max_quad_batch > 0) ? max_quad_batch : 131072;
  }
  std::size_t max_quad_batch() const noexcept { return max_quad_batch_; }

  /// Evaluate `N_L(R_b)` and `max_chi_excl(R_b)` across `batch_size` walkers in VRAM:
  ///   - `d_denom_sign` / `d_denom_log_abs`: optional cached primal wavefunction at `d_R_b_x_d`
  ///     (if either is nullptr, computed once via `log_psi_fn`).
  ///   - `lam`: current penalty strength `\lambda(t)`. If `d_add_to_energy != nullptr && lam != 0.0`,
  ///     adds `lam * N_L(R_b)` directly into `d_add_to_energy[b]`; when `lam == 0.0`,
  ///     `d_add_to_energy` is untouched (bitwise identity to unpenalized local energy).
  ///   - `d_n_local_f64_out` / `d_n_local_t_out` / `d_max_excl_f64_out`: optional per-walker outputs.
  ///   - `d_fixed_so3_rotations_f64`: optional `[B * n_eval_e * num_radial * 9]` deterministic SO(3)
  ///     matrices for exact CPU-vs-GPU numerical equivalence verification.
  void eval_batch(CudaContext& ctx,
                  std::size_t batch_size,
                  const T* d_R_b_x_d,
                  const T* d_denom_sign,
                  const T* d_denom_log_abs,
                  const GpuLogPsiBatchFn<T>& log_psi_fn,
                  std::uint64_t base_seed,
                  std::uint64_t step,
                  double lam = 0.0,
                  double* d_n_local_f64_out = nullptr,
                  T* d_n_local_t_out = nullptr,
                  double* d_max_excl_f64_out = nullptr,
                  T* d_add_to_energy = nullptr,
                  const double* d_fixed_so3_rotations_f64 = nullptr,
                  const GpuSingleElectronBatchFn<T>& se_fn = {}) const;

  /// Compute 2-pass IEEE FP64 batch summary (`e_h`, `n_chi`, `var_e_h`, `var_lam_n`,
  /// `max_chi_excl`, `lam`) on device with a single 40-byte D2H copy.
  static ham::CoreHoleBatchSummary summarize_batch_device(CudaContext& ctx,
                                                          std::size_t batch_size,
                                                          const T* d_e_h,
                                                          const double* d_n_chi_f64,
                                                          const double* d_max_excl_f64,
                                                          double lam);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::size_t max_quad_batch_ = 131072;

  void upload_tables();
};

}  // namespace ferminet::cuda
