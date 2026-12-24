#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/wavefunction.hpp"

#include "ferminet/net/symmetry.hpp"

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
// 1B. `GpuSymmetryEvalCache<T>`: Per-Shard Reusable Static Symmetry Eval Cache
// =============================================================================

/// Per-context / per-shard reusable device cache storing evaluated transformed-walker outputs
/// `(d_sign [B], d_log_abs [B])` for static symmetry operators (e.g., inversion `Psi(-R)`,
/// reflections, rotations) shared between `GpuSymmetryPenalty` and `GpuSymmetryObservable`.
///
/// - Keys are exact and collision-free: canonicalized IEEE-754 bit patterns of the 3x3 matrix
///   and 3D origin, transform flags, `(d_R_ptr, B)`, wavefunction identity `wf_ptr`, and CUDA
///   `device_id`.
/// - `begin_step(d_R_ptr, B)` and `invalidate()` mark all entries stale while retaining every
///   slot's `DeviceBuffer<T>` capacity (zero per-step `cudaMalloc`/`cudaFree`).
template <typename T>
class GpuSymmetryEvalCache {
 public:
  struct Key {
    std::array<std::uint64_t, 9> mat_bits{};
    std::array<std::uint64_t, 3> origin_bits{};
    std::uint64_t flags = 0;  ///< `0`: transformed `o + M(R - o)`; `1`: raw untransformed `R`
    const T* d_R_ptr = nullptr;
    std::size_t B = 0;
    const void* wf_ptr = nullptr;
    int device_id = -1;

    bool operator==(const Key& other) const noexcept;
    bool operator!=(const Key& other) const noexcept { return !(*this == other); }
  };

  struct View {
    const T* d_sign = nullptr;
    const T* d_log_abs = nullptr;
    explicit operator bool() const noexcept { return d_sign != nullptr && d_log_abs != nullptr; }
  };

  struct MutableSlot {
    std::size_t index = static_cast<std::size_t>(-1);
    T* d_sign = nullptr;
    T* d_log_abs = nullptr;
  };

  GpuSymmetryEvalCache() noexcept = default;
  ~GpuSymmetryEvalCache() = default;

  GpuSymmetryEvalCache(const GpuSymmetryEvalCache&) = delete;
  GpuSymmetryEvalCache& operator=(const GpuSymmetryEvalCache&) = delete;
  GpuSymmetryEvalCache(GpuSymmetryEvalCache&&) noexcept = default;
  GpuSymmetryEvalCache& operator=(GpuSymmetryEvalCache&&) noexcept = default;

  static Key make_key(const net::Mat3& matrix,
                      const std::array<double, 3>& origin,
                      const T* d_R_ptr,
                      std::size_t B,
                      const void* wf_ptr,
                      int device_id,
                      std::uint64_t flags = 0) noexcept;

  /// Mark all entries stale for the new walker batch `(d_R_ptr, B)` while retaining underlying
  /// `DeviceBuffer<T>` capacities (zero per-step `cudaMalloc`/`cudaFree`).
  void begin_step(const T* d_R_ptr, std::size_t B) noexcept;

  /// Mark all cached entries stale while retaining underlying `DeviceBuffer<T>` capacities.
  void invalidate() noexcept;

  /// Lookup cached `(d_sign, d_log_abs)` for `key`, incrementing `hits()` on hit or `misses()` on
  /// miss.
  View lookup(const Key& key) noexcept;

  /// Acquire a reusable device slot (growing `DeviceBuffer<T>` only if `B > capacity`) bound to
  /// `ctx.device_id()`. The slot remains invalid until `commit_slot(slot.index)` is called.
  MutableSlot acquire_slot(CudaContext& ctx, const Key& key);

  /// Publish a previously acquired slot as valid after `wf.eval_log_psi_batch(...)` succeeds.
  void commit_slot(std::size_t slot_index) noexcept;

  std::size_t hits() const noexcept { return hits_; }
  std::size_t misses() const noexcept { return misses_; }
  void reset_counters() noexcept {
    hits_ = 0;
    misses_ = 0;
  }

  std::size_t num_valid() const noexcept;
  std::size_t capacity_entries() const noexcept { return entries_.size(); }

 private:
  struct Entry {
    Key key{};
    int alloc_device_id = -1;
    bool valid = false;
    DeviceBuffer<T> d_sign;
    DeviceBuffer<T> d_log_abs;
  };

  std::vector<Entry> entries_;
  const T* step_R_ptr_ = nullptr;
  std::size_t step_B_ = 0;
  std::size_t hits_ = 0;
  std::size_t misses_ = 0;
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
  const std::array<double, 3>& origin() const noexcept { return origin_; }
  double log_ratio_clip() const noexcept { return log_ratio_clip_; }

  /// Evaluate per-walker penalty `d_penalty_out` (`[B]`, optional), optionally add directly into
  /// `d_add_to_energy` (`[B]`), and return the batch mean penalty.
  /// If `d_base_sign` and `d_base_log_abs` are non-null, reuses them without an extra forward pass.
  /// If `eval_cache` is non-null, reuses/populates cached `(d_sign, d_log_abs)` for static ops.
  double eval_batch(CudaContext& ctx,
                    const GpuWavefunction<T>& wf,
                    std::size_t B,
                    const T* d_R,
                    const T* d_base_sign,
                    const T* d_base_log_abs,
                    std::uint64_t seed,
                    std::uint64_t step_idx,
                    T* d_penalty_out = nullptr,
                    T* d_add_to_energy = nullptr,
                    GpuSymmetryEvalCache<T>* eval_cache = nullptr) const;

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
  const std::array<double, 3>& origin() const noexcept { return cpu_obs_.origin(); }
  double log_ratio_clip() const noexcept { return cpu_obs_.log_ratio_clip(); }

  /// Evaluate per-operator `<K_i>` and `Var(K_i)` on GPU. If `eval_cache` is non-null, checks
  /// cached `(d_sign, d_log_abs)` first and skips `wf.eval_log_psi_batch` completely on hit.
  net::SymmetryStatsReport eval_batch(CudaContext& ctx,
                                      const GpuWavefunction<T>& wf,
                                      std::size_t B,
                                      const T* d_R,
                                      const T* d_base_sign = nullptr,
                                      const T* d_base_log_abs = nullptr,
                                      double err_tol = 0.01,
                                      double var_tol = 0.01,
                                      GpuSymmetryEvalCache<T>* eval_cache = nullptr) const;

  /// Merge per-shard `SymmetryStatsReport`s across multi-GPU walker partitions using the exact
  /// parallel mean and variance formula:
  ///   `mean = (sum_g n_g * mean_g) / N`
  ///   `var  = (sum_g (n_g * var_g + n_g * (mean_g - mean)^2)) / N`
  static net::SymmetryStatsReport merge_shard_reports(
      const std::vector<net::SymmetryStatsReport>& shard_reports,
      const std::vector<std::size_t>& shard_counts,
      double err_tol = 0.01,
      double var_tol = 0.01);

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
