#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/wavefunction.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_CUDA_SYMM_SCOPED_EXT 1
#define __extension__
#endif
#include "ferminet/net/symmetry.hpp"
#ifdef FERMINET_CUDA_SYMM_SCOPED_EXT
#undef __extension__
#undef FERMINET_CUDA_SYMM_SCOPED_EXT
#endif

namespace ferminet::cuda {

// =============================================================================
// 1. `GpuSymmetryProjectedWavefunction<T>`: Exact VRAM-Resident Hard Projector
//    `Psi_proj(R) = sum_{m=0}^{M-1} c_m * Psi_inner(o + g_m (R - o))`
// =============================================================================

/// Exact linear point-group symmetry-projected GPU wavefunction (`T = float` or `double`).
/// - 100% VRAM-resident across `eval_log_psi_batch`, analytical Forward-Laplacian `eval_jet_batch`
///   (supporting both Euclidean and anisotropic Cholesky `d_metric_chol_LT`), and reverse-mode
///   `eval_param_grad_batch_view` (`d_grad_params_out`, `d_spring_O_out`, and `DeviceKfacStats<T>`).
/// - All log-sum-exp shifts, normalized projection weights `alpha_m(R_b)`, and cumulant Laplacian
///   corrections execute in FP64 internal arithmetic to avoid cancellation in FP32/TF32 mode.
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

  const GpuWavefunction<T>& inner() const noexcept { return *inner_; }
  GpuWavefunction<T>& inner() noexcept { return *inner_; }
  const std::vector<net::SymmetryTerm>& terms() const noexcept { return terms_; }
  const std::array<double, 3>& origin() const noexcept { return origin_; }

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
  std::vector<bool> is_identity_;
  std::array<double, 3> origin_{0.0, 0.0, 0.0};

  DeviceBuffer<double> d_matrices_;  ///< `[M * 9]` row-major orthogonal matrices in FP64
  DeviceBuffer<double> d_coeffs_;    ///< `[M]` linear projection coefficients in FP64
};

// =============================================================================
// 2. `GpuSymmetryPenalty<T>`: VRAM-Resident Hermitian PSD Class-Sum + Random SO(3) Penalty
// =============================================================================

/// Evaluates `V_symm(R_b) = sum_i w_i ((K_i - lambda_i)^2 Psi)(R_b) / Psi(R_b)` (+ optional
/// Haar-uniform random `SO(3)` rotation pair `w_so3 * (2 - Psi(Q R)/Psi(R) - Psi(Q^T R)/Psi(R))`)
/// entirely in VRAM with deduplicated operator algebra shared with `net::SymmetryPenaltyEvaluator`.
template <typename T>
class GpuSymmetryPenalty {
 public:
  explicit GpuSymmetryPenalty(std::vector<net::SymmetryOp> ops,
                              std::array<double, 3> origin = {0.0, 0.0, 0.0},
                              double log_ratio_clip = 30.0);

  double c0_total() const noexcept { return c0_total_; }
  double so3_weight() const noexcept { return so3_weight_; }
  std::size_t num_unique_terms() const noexcept { return unique_terms_.size(); }
  const std::vector<net::SymmetryTerm>& unique_terms() const noexcept { return unique_terms_; }

  /// Evaluate per-walker penalty `d_penalty_out` (`[B]`, optional), optionally add directly into
  /// `d_add_to_energy` (`[B]`), and return the batch mean penalty.
  /// If `d_base_sign` and `d_base_log_abs` are non-null, reuses them without an extra forward pass.
  double eval_batch(CudaContext& ctx,
                    const GpuWavefunction<T>& wf,
                    std::size_t B,
                    const T* d_R,
                    const T* d_base_sign,
                    const T* d_base_log_abs,
                    std::uint64_t seed,
                    std::uint64_t step_idx,
                    T* d_penalty_out = nullptr,
                    T* d_add_to_energy = nullptr) const;

 private:
  double c0_total_ = 0.0;
  std::vector<net::SymmetryTerm> unique_terms_;
  double so3_weight_ = 0.0;
  std::array<double, 3> origin_{0.0, 0.0, 0.0};
  double log_ratio_clip_ = 30.0;

  DeviceBuffer<double> d_matrices_;  ///< `[M * 9]`
  DeviceBuffer<double> d_coeffs_;    ///< `[M]`
};

// =============================================================================
// 3. `GpuSymmetryObservable<T>`: VRAM-Resident Zero-Variance Class-Sum Diagnostics
// =============================================================================

/// Evaluates per-operator `<K_i>` and `Var(K_i) = <K_i^2> - <K_i>^2` on GPU and transfers only
/// `2 * num_static_ops()` FP64 scalars to host for `net::SymmetryStatsReport`.
template <typename T>
class GpuSymmetryObservable {
 public:
  explicit GpuSymmetryObservable(std::vector<net::SymmetryOp> ops,
                                 std::array<double, 3> origin = {0.0, 0.0, 0.0},
                                 double log_ratio_clip = 30.0);

  std::size_t num_static_ops() const noexcept { return cpu_obs_.num_static_ops(); }
  const std::vector<net::SymmetryOp>& static_ops() const noexcept { return cpu_obs_.static_ops(); }

  net::SymmetryStatsReport eval_batch(CudaContext& ctx,
                                      const GpuWavefunction<T>& wf,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_base_sign = nullptr,
                                      const T* d_base_log_abs = nullptr,
                                      double err_tol = 0.01,
                                      double var_tol = 0.01) const;

 private:
  net::SymmetryObservableEvaluator cpu_obs_;
  DeviceBuffer<double> d_unique_mats_;   ///< `[U * 9]`
  DeviceBuffer<int> d_op_offsets_;       ///< `[n_ops + 1]` CSR offsets
  DeviceBuffer<int> d_op_mat_indices_;   ///< `[nnz]` indices into `d_unique_mats_`
};

// =============================================================================
// 4. `GpuS2Evaluator<T>`: VRAM-Resident Spin-Squared `<S^2>` Penalty & Observable
// =============================================================================

/// Evaluates `S^2_loc(R_b) = M_s(M_s + 1) + N_min - sum_{i in alpha, j in beta} Psi(R_{i<->j}) / Psi(R)`
/// entirely in VRAM (auto-chunking electron swap pairs for bounded VRAM on large molecules).
template <typename T>
class GpuS2Evaluator {
 public:
  explicit GpuS2Evaluator(const SystemSpec& sys,
                          double log_ratio_clip = 30.0,
                          std::size_t max_swap_batch = 16384);

  /// Evaluate `S^2_loc` (`[B]`, optional `d_s2_out`), optionally add `spin_energy_weight * S^2_loc`
  /// into `d_add_to_energy` (`[B]`), and return batch mean `<S^2>`.
  double eval_batch(CudaContext& ctx,
                    const GpuWavefunction<T>& wf,
                    std::size_t B,
                    const T* d_R,
                    const T* d_base_sign = nullptr,
                    const T* d_base_log_abs = nullptr,
                    T* d_s2_out = nullptr,
                    double spin_energy_weight = 0.0,
                    T* d_add_to_energy = nullptr) const;

 private:
  std::size_t n_up_ = 0;
  std::size_t n_dn_ = 0;
  std::size_t ne_ = 0;
  double c0_ = 0.0;
  double log_ratio_clip_ = 30.0;
  std::size_t max_swap_batch_ = 16384;
};

}  // namespace ferminet::cuda
