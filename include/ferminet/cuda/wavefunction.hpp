#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

namespace ferminet::cuda {

/// Single Kronecker factor pair `(A, G)` in VRAM following the `variance = 0.5` predictive Fisher
/// convention (`docs/spec_opt_train.md` §4.1–4.3: **factor 1 on `A`, factor 2 on `G`**, averaged
/// over all `B * M_rep` walker-token instances in the batch).
template <typename T>
struct DeviceKfacKroneckerPair {
  std::size_t d_a = 0;
  std::size_t d_g = 0;
  DeviceBuffer<T> d_A;  ///< `[d_a, d_a]` row-major (`in_dim + (has_bias ? 1 : 0)`)
  DeviceBuffer<T> d_G;  ///< `[d_g, d_g]` row-major (`out_dim`)

  DeviceMatrixView<T> A_view() noexcept { return DeviceMatrixView<T>(d_A.data(), d_a, d_a); }
  ConstDeviceMatrixView<T> A_view() const noexcept {
    return ConstDeviceMatrixView<T>(d_A.data(), d_a, d_a);
  }
  DeviceMatrixView<T> G_view() noexcept { return DeviceMatrixView<T>(d_G.data(), d_g, d_g); }
  ConstDeviceMatrixView<T> G_view() const noexcept {
    return ConstDeviceMatrixView<T>(d_G.data(), d_g, d_g);
  }
};

/// Per-parameter-block KFAC batch curvature statistics in VRAM (`blocks[i]` corresponds 1-to-1
/// with `GpuWavefunction::param_blocks()[i]`).
template <typename T>
struct DeviceKfacBlockStats {
  ParamBlockMeta meta{};

  /// - `DenseKronecker` / `RepeatedDenseKronecker`: `kron.size() == 1` (`d_a = in_dim + has_bias`, `d_g = out_dim`).
  /// - `QmcBlockedDense` (`Full` / `Sto` / `StoPoly` `sigma`): `kron.size() == N_atom` (`d_a = 3`, `d_g = 3 * N_orb`).
  /// - `ScaleShiftDiagonal` / `Diagonal` / `Unfactored`: `kron.empty()`.
  std::vector<DeviceKfacKroneckerPair<T>> kron;

  /// Non-empty (`[meta.size]`) for `ScaleShiftDiagonal`, `Diagonal`, and `Unfactored`:
  /// - `d_diag`: unbiased per-walker Fisher diagonal `(2 / B) * sum_{b=0}^{B-1} (O_{b, i})^2`.
  /// - `d_diag_sum`: batch mean sensitivity `(1 / B) * sum_{b=0}^{B-1} O_{b, i}`
  ///   (so KFAC-JAX `NaiveDiagonal` is `2 * B * (d_diag_sum[i])^2`).
  DeviceBuffer<T> d_diag;
  DeviceBuffer<T> d_diag_sum;

  bool has_kronecker() const noexcept { return !kron.empty(); }
  bool has_diagonal() const noexcept { return !d_diag.empty(); }

  T* d_A_ptr(std::size_t sub_idx = 0) noexcept { return kron[sub_idx].d_A.data(); }
  const T* d_A_ptr(std::size_t sub_idx = 0) const noexcept { return kron[sub_idx].d_A.data(); }
  T* d_G_ptr(std::size_t sub_idx = 0) noexcept { return kron[sub_idx].d_G.data(); }
  const T* d_G_ptr(std::size_t sub_idx = 0) const noexcept { return kron[sub_idx].d_G.data(); }
};

/// Batch-averaged KFAC curvature statistics container in VRAM (`T = float` or `double`).
template <typename T>
class DeviceKfacStats {
 public:
  DeviceKfacStats() = default;
  explicit DeviceKfacStats(const std::vector<ParamBlockMeta>& blocks) { init(blocks); }

  /// Allocate device buffers matching `blocks` (idempotent if already initialized with same layout).
  void init(const std::vector<ParamBlockMeta>& blocks);

  /// Asynchronously zero all `d_A`, `d_G`, `d_diag`, and `d_diag_sum` buffers on `ctx.stream()`.
  void zero_async(CudaContext& ctx);

  bool empty() const noexcept { return blocks_.empty(); }
  std::size_t num_blocks() const noexcept { return blocks_.size(); }

  std::vector<DeviceKfacBlockStats<T>>& blocks() noexcept { return blocks_; }
  const std::vector<DeviceKfacBlockStats<T>>& blocks() const noexcept { return blocks_; }

  DeviceKfacBlockStats<T>& operator[](std::size_t idx) noexcept { return blocks_[idx]; }
  const DeviceKfacBlockStats<T>& operator[](std::size_t idx) const noexcept { return blocks_[idx]; }

 private:
  std::vector<DeviceKfacBlockStats<T>> blocks_;
};

/// Abstract Walker-Batched GPU Wavefunction Interface (`T = float` or `double`).
///
/// Design invariants:
/// - Parameters live in a single contiguous VRAM buffer `d_params()` (`[num_params()]`) whose flat
///   offsets match `param_blocks()` (`ParamBlockMeta`) 100% identically to CPU `Wavefunction`,
///   allowing GPU optimizers (`GpuKfacOptimizer`, `GpuSpringOptimizer`, `GpuAdamOptimizer`) to
///   update `d_params()` in-place in VRAM with zero host-device copies.
/// - All batch methods auto-chunk internally over `DeviceArenaScope` (`ctx.arena()`) so arbitrary
///   walker counts (`B = 4096` for `eval_jet_batch`/`eval_param_grad_batch`, `B = 65536+` for
///   nonlocal ECP quadrature `eval_log_psi_batch`) execute in bounded VRAM on a 24 GB RTX 4090.
template <typename T>
class GpuWavefunction {
 public:
  virtual ~GpuWavefunction() = default;

  // ---------------------------------------------------------------------------
  // System & Parameter Introspection / VRAM Access
  // ---------------------------------------------------------------------------
  virtual const SystemSpec& system() const noexcept = 0;
  virtual std::size_t num_states() const noexcept { return 1; }
  virtual bool is_complex() const noexcept { return false; }
  virtual bool full_det() const noexcept { return true; }
  virtual std::size_t determinants() const noexcept { return 16; }

  virtual std::size_t num_params() const noexcept = 0;
  virtual const std::vector<ParamBlockMeta>& param_blocks() const noexcept = 0;

  virtual T* d_params() noexcept = 0;
  virtual const T* d_params() const noexcept = 0;

  /// Upload FP64 host parameters `h_params[0..num_params()-1]` into `d_params()` (converting on-the-fly if `T = float`).
  virtual void upload_params(CudaContext& ctx, const double* h_params) = 0;

  /// Download `d_params()` into FP64 host buffer `h_params[0..num_params()-1]` (synchronizing `ctx`).
  virtual void download_params(CudaContext& ctx, double* h_params) const = 0;

  /// Notify the wavefunction that `d_params()` was updated in-place externally (e.g., via
  /// multi-GPU `cudaMemcpyPeerAsync` broadcast or direct VRAM write, without calling
  /// `upload_params`). Invalidates parameter-dependent activation/single-electron caches while
  /// preserving parameter-pointer-stable CUDA Graphs (which read `d_params()` directly on GPU).
  virtual void on_params_updated() noexcept {}

  /// Typed host upload/download helpers (`T*`).
  void upload_params_typed(CudaContext& ctx, const T* h_params) {
    ctx.bind_device();
    if (num_params() > 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_params(), h_params, num_params() * sizeof(T),
                                          cudaMemcpyHostToDevice, ctx.stream()));
      ctx.synchronize();
    }
    on_params_updated();
  }

  void download_params_typed(CudaContext& ctx, T* h_params) const {
    ctx.bind_device();
    if (num_params() == 0) return;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_params, d_params(), num_params() * sizeof(T),
                                        cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
  }

  // ---------------------------------------------------------------------------
  // Auto-Chunking Configuration (Bounded Peak VRAM)
  // ---------------------------------------------------------------------------
  std::size_t log_psi_chunk_size() const noexcept { return log_psi_chunk_size_; }
  std::size_t jet_chunk_size() const noexcept { return jet_chunk_size_; }
  std::size_t vjp_chunk_size() const noexcept { return vjp_chunk_size_; }
  std::size_t coordinate_chunk_size() const noexcept { return coordinate_chunk_size_; }

  void set_workspace_budget(std::size_t bytes) noexcept { workspace_budget_ = bytes; }
  const std::array<std::size_t, 4>& last_chunk_sizes() const noexcept { return last_chunks_; }

  void set_chunk_sizes(std::size_t log_psi_chunk,
                       std::size_t jet_chunk,
                       std::size_t vjp_chunk,
                       std::size_t coordinate_chunk = 0) noexcept {
    if (log_psi_chunk > 0) log_psi_chunk_size_ = log_psi_chunk;
    if (jet_chunk > 0) jet_chunk_size_ = jet_chunk;
    if (vjp_chunk > 0) {
      vjp_chunk_size_ = vjp_chunk;
      coordinate_chunk_size_ = vjp_chunk;
    }
    if (coordinate_chunk > 0) coordinate_chunk_size_ = coordinate_chunk;
  }

  // ---------------------------------------------------------------------------
  // 1. Batched Primal Log-Wavefunction (`B` up to `65536+`)
  // ---------------------------------------------------------------------------
  /// Evaluate `(sign, ln|Psi|)` for `B` walkers at `d_R` (`[B, 3 * N_e]` contiguous in VRAM).
  /// `d_sign` (`[B]`, may be `nullptr` if caller only needs `ln|Psi|`) and `d_log_abs` (`[B]`).
  virtual void eval_log_psi_batch(CudaContext& ctx,
                                  std::size_t B,
                                  const T* d_R,
                                  T* d_sign,
                                  T* d_log_abs) const = 0;

  /// Whether this wavefunction provides an exact fast batched single-electron evaluator
  /// (`eval_single_electron_batch`) for nonlocal ECP quadrature points.
  virtual bool supports_single_electron_batch() const noexcept { return false; }

  /// Evaluate exact `(sign(Psi(R')), ln|Psi(R')|)` for `total_moves` single-electron moves from
  /// base walker batch `d_R_base` (`[B, 3 * N_e]`):
  ///   - Moves are grouped into `num_groups` contiguous `(walker, electron)` ranges sorted by
  ///     walker index: group `g in [0, num_groups)` owns moves `q in [d_group_q_offsets[g],
  ///     d_group_q_offsets[g+1])` moving electron `d_group_elec[g]` of walker `d_group_walker[g]`.
  ///   - Move `q in [0, total_moves)` belongs to group `d_move_group[q]` and places that electron
  ///     at `d_move_pos_3[3 * q + 0..2]`.
  ///   - Writes exact `(sign, ln|Psi|)` to `d_sign_out[0..total_moves-1]` and
  ///     `d_log_abs_out[0..total_moves-1]`.
  virtual void eval_single_electron_batch(CudaContext& ctx,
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
                                          T* d_log_abs_out) const {
    (void)ctx;
    (void)B;
    (void)d_R_base;
    (void)num_groups;
    (void)total_moves;
    (void)d_group_walker;
    (void)d_group_elec;
    (void)d_group_q_offsets;
    (void)d_move_group;
    (void)d_move_pos_3;
    (void)d_sign_out;
    (void)d_log_abs_out;
    throw std::logic_error("GpuWavefunction::eval_single_electron_batch: not supported");
  }

  // ---------------------------------------------------------------------------
  // 2. Batched Analytical Forward-Laplacian Jet (`Euclidean` & `metric_chol_LT`)
  //    & Fast 1st-Order Value+Gradient (`eval_val_grad_batch`) for MALA/GHMC
  // ---------------------------------------------------------------------------
  /// Evaluate `(sign, ln|Psi|, nabla_R ln|Psi|)` (1st-order coordinate value + gradient without
  /// Laplacian) for `B` walkers at `d_R` (`[B, 3 * N_e]`). Supports optional `d_metric_chol_LT`
  /// (`[B, N_e, 9]` -> `L_i^T nabla_{r_i} ln|Psi|`). Defaults to `eval_jet_batch(..., nullptr)`.
  virtual void eval_val_grad_batch(CudaContext& ctx,
                                   std::size_t B,
                                   const T* d_R,
                                   T* d_sign,
                                   T* d_log_abs,
                                   T* d_grad_r,
                                   const T* d_metric_chol_LT = nullptr) const {
    eval_jet_batch(ctx, B, d_R, d_sign, d_log_abs, d_grad_r, /*d_lap_r=*/nullptr, d_metric_chol_LT);
  }
  /// Evaluate `(sign, ln|Psi|, nabla_R ln|Psi|, Delta_R ln|Psi|)` for `B` walkers at `d_R` (`[B, 3 * N_e]`):
  ///   - `d_sign`: `[B]` (may be `nullptr`)
  ///   - `d_log_abs`: `[B]`
  ///   - `d_grad_r`: `[B, 3 * N_e]` (`L_i^T nabla_{r_i} ln|Psi|` when `d_metric_chol_LT != nullptr`; may be `nullptr`)
  ///   - `d_lap_r`: `[B]` (`sum_i Tr(M_i H_{r, i})` when `d_metric_chol_LT != nullptr`; may be `nullptr`)
  ///   - `d_metric_chol_LT`: optional `[B, N_e, 9]` per-walker per-electron `3 x 3` Cholesky blocks `L_i`.
  virtual void eval_jet_batch(CudaContext& ctx,
                              std::size_t B,
                              const T* d_R,
                              T* d_sign,
                              T* d_log_abs,
                              T* d_grad_r,
                              T* d_lap_r,
                              const T* d_metric_chol_LT = nullptr) const = 0;

  // ---------------------------------------------------------------------------
  // 3. Batched Reverse-Mode Parameter VJP + Optional GPU P-SPRING `O` + Optional GPU KFAC Stats
  // ---------------------------------------------------------------------------
  /// Evaluate parameter gradients across `B` walkers at `d_R` (`[B, 3 * N_e]`):
  ///   - `d_walker_weights`: `[B]` per-walker cotangent weights `w_b` (e.g. `2 * (E_clip[b] - mean) / B`;
  ///     if `nullptr`, defaults to unit weight `1.0` per walker).
  ///   - `d_grad_params_out`: `[num_params()]` overwritten (`=`) with `sum_{b=0}^{B-1} w_b * nabla_theta ln|Psi(R_b)|`
  ///     (may be `nullptr` if caller only wants `d_spring_O_out` or `kfac_stats`).
  ///   - `d_spring_O_out`: optional `[B, num_params()]` matrix in VRAM receiving UNWEIGHTED (unit-seed)
  ///     per-walker sensitivities `O(b, p) = d(ln|Psi(R_b)|) / d(theta_p)` for `GpuSpringOptimizer`.
  ///   - `kfac_stats`: optional `DeviceKfacStats<T>*` overwritten with batch-averaged unit-seed KFAC
  ///     curvature factors `(A, G, diag)` across all `B` walkers (`variance = 0.5` `(1, 2)` convention).
  ///   - `d_sign_out` / `d_log_abs_out`: optional `[B]` primal wavefunction outputs from the same forward pass.
  virtual void eval_param_grad_batch_view(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_R,
                                          const T* d_walker_weights,
                                          T* d_grad_params_out,
                                          DeviceMatrixView<T> d_spring_O_out,
                                          DeviceKfacStats<T>* kfac_stats = nullptr,
                                          T* d_sign_out = nullptr,
                                          T* d_log_abs_out = nullptr) const = 0;

  void eval_param_grad_batch(CudaContext& ctx,
                             std::size_t B,
                             const T* d_R,
                             const T* d_walker_weights,
                             T* d_grad_params_out,
                             T* d_spring_O_out = nullptr,
                             DeviceKfacStats<T>* kfac_stats = nullptr,
                             T* d_sign_out = nullptr,
                             T* d_log_abs_out = nullptr) const {
    DeviceMatrixView<T> o_view =
        (d_spring_O_out != nullptr) ? DeviceMatrixView<T>(d_spring_O_out, B, num_params())
                                    : DeviceMatrixView<T>{};
    eval_param_grad_batch_view(ctx, B, d_R, d_walker_weights, d_grad_params_out, o_view,
                               kfac_stats, d_sign_out, d_log_abs_out);
  }

  void eval_param_grad_batch(CudaContext& ctx,
                             std::size_t B,
                             const T* d_R,
                             const T* d_walker_weights,
                             T* d_grad_params_out,
                             DeviceMatrixView<T> d_spring_O_out,
                             DeviceKfacStats<T>* kfac_stats = nullptr,
                             T* d_sign_out = nullptr,
                             T* d_log_abs_out = nullptr) const {
    eval_param_grad_batch_view(ctx, B, d_R, d_walker_weights, d_grad_params_out, d_spring_O_out,
                               kfac_stats, d_sign_out, d_log_abs_out);
  }

  // ---------------------------------------------------------------------------
  // 4. Batched On-GPU Hartree-Fock Orbital-MSE Pretraining Loss & Parameter Gradient
  // ---------------------------------------------------------------------------
  /// Evaluate exact JAX `pretrain.py` / `Pretrainer::evaluate_loss_and_grad` orbital MSE loss and
  /// parameter gradient across `B` walkers entirely in VRAM:
  ///   - `d_R`: `[B, 3 * N_e]`
  ///   - `d_target_alpha`: `[B, num_states(), N_alpha, N_alpha]` (`nullptr` if `N_alpha == 0`)
  ///   - `d_target_beta`: `[B, num_states(), N_beta, N_beta]` (`nullptr` if `N_beta == 0`)
  ///   - `d_grad_params_out`: `[num_params()]` overwritten (`=`) with `nabla_theta L_MSE` (if non-null)
  /// Returns scalar batch MSE loss `L_MSE`.
  virtual double eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                              std::size_t B,
                                              const T* d_R,
                                              const T* d_target_alpha,
                                              const T* d_target_beta,
                                              T* d_grad_params_out) const = 0;

  // ---------------------------------------------------------------------------
  // 5. Multi-State Selection & Batched Excited-State Evaluation (`S = num_states()`)
  // ---------------------------------------------------------------------------
  std::size_t active_state() const noexcept { return active_state_idx_; }
  void set_active_state(std::size_t s) const noexcept {
    active_state_idx_ = (s < num_states()) ? s : 0;
  }

  class ScopedActiveState {
   public:
    ScopedActiveState(const GpuWavefunction<T>& wf, std::size_t s) noexcept
        : wf_(wf), prev_(wf.active_state()) {
      wf_.set_active_state(s);
    }
    ~ScopedActiveState() { wf_.set_active_state(prev_); }
    ScopedActiveState(const ScopedActiveState&) = delete;
    ScopedActiveState& operator=(const ScopedActiveState&) = delete;

   private:
    const GpuWavefunction<T>& wf_;
    std::size_t prev_;
  };

  /// Evaluate `(sign, ln|Psi_s|)` across all `S = num_states()` states in `[S, B]` contiguous layout.
  virtual void eval_states_log_psi_batch(CudaContext& ctx,
                                         std::size_t B,
                                         const T* d_R,
                                         T* d_sign_s_x_b,
                                         T* d_log_abs_s_x_b) const {
    const std::size_t S = num_states();
    for (std::size_t s = 0; s < S; ++s) {
      ScopedActiveState guard(*this, s);
      eval_log_psi_batch(ctx, B, d_R,
                         (d_sign_s_x_b != nullptr) ? (d_sign_s_x_b + s * B) : nullptr,
                         (d_log_abs_s_x_b != nullptr) ? (d_log_abs_s_x_b + s * B) : nullptr);
    }
  }

  /// Evaluate Forward-Laplacian Jet across all `S = num_states()` states in `[S, B]` / `[S, B * D]` layout.
  virtual void eval_states_jet_batch(CudaContext& ctx,
                                     std::size_t B,
                                     const T* d_R,
                                     T* d_sign_s_x_b,
                                     T* d_log_abs_s_x_b,
                                     T* d_grad_r_s_x_bd,
                                     T* d_lap_r_s_x_b,
                                     const T* d_metric_chol_LT = nullptr) const {
    const std::size_t S = num_states();
    const std::size_t D = system().coord_dim();
    for (std::size_t s = 0; s < S; ++s) {
      ScopedActiveState guard(*this, s);
      eval_jet_batch(ctx, B, d_R,
                     (d_sign_s_x_b != nullptr) ? (d_sign_s_x_b + s * B) : nullptr,
                     (d_log_abs_s_x_b != nullptr) ? (d_log_abs_s_x_b + s * B) : nullptr,
                     (d_grad_r_s_x_bd != nullptr) ? (d_grad_r_s_x_bd + s * B * D) : nullptr,
                     (d_lap_r_s_x_b != nullptr) ? (d_lap_r_s_x_b + s * B) : nullptr,
                     d_metric_chol_LT);
    }
  }

  /// Whether this wavefunction implements a shared-backbone weighted multi-state VJP via
  /// `eval_states_param_grad_batch_view` (eliminating Sx redundant backbone passes in NES-VMC).
  virtual bool supports_states_param_grad() const noexcept { return false; }

  /// Shared-backbone weighted multi-state VJP across all `S = num_states()` states on `d_R` `[B, D]`:
  ///   `O_b = sum_{s=0}^{S-1} c_{s,b} * d ln|psi_s(R_b)| / d theta`,
  ///   `grad = sum_{b=0}^{B-1} w_b * O_b`,
  /// where `d_state_coeffs_s_x_b` has contiguous `[S, B]` layout (`c_{s,b}` at `s * B + b`).
  virtual void eval_states_param_grad_batch_view(CudaContext& /*ctx*/,
                                                 std::size_t /*B*/,
                                                 const T* /*d_R*/,
                                                 const T* /*d_state_coeffs_s_x_b*/,
                                                 const T* /*d_walker_weights*/,
                                                 T* /*d_grad_params_out*/,
                                                 DeviceMatrixView<T> /*d_spring_O_out*/,
                                                 DeviceKfacStats<T>* /*kfac_stats*/ = nullptr) const {
    throw std::logic_error("eval_states_param_grad_batch_view not implemented for this wavefunction");
  }

 protected:
  enum Phase : std::size_t { Forward, Jet, Vjp, Pretrain };
  static unsigned vjp_mode(const DeviceKfacStats<T>* stats,
                           DeviceMatrixView<T> scores,
                           const T* gradient,
                           bool reuse = false) {
    return (reuse ? 8u : 0u) | (stats ? 4u : 0u) | (scores.empty() ? 0u : 2u) |
           (gradient ? 1u : 0u);
  }
  // Learn from a real walker, with the exact model, precision and derivative outputs in use.
  // The singleton contributes to the answer once. All later chunks retain global walker indices.
  template <class F>
  void walker_chunks(CudaContext& ctx, std::size_t batch, std::size_t cap, Phase phase,
                     unsigned mode, F&& evaluate,
                     std::optional<std::size_t> graph_reusable = std::nullopt,
                     bool uniform_power_of_two = false) const {
    if (batch == 0) return;
    ctx.bind_device();
    auto& arena = ctx.arena();
    auto& bytes = walker_bytes_[phase][mode];
    cudaStreamCaptureStatus capture;
    FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      // A capturing stream must reuse a warmed shape without a runtime memory query.
      const auto size = std::max<std::size_t>(1, std::min(cap, capture_chunks_[phase][mode]));
      for (std::size_t i = 0; i < batch; i += size) evaluate(i, std::min(size, batch - i));
      return;
    }
    // The graph and eager arenas have independent slabs but share the same free VRAM.
    const auto free_bytes = ctx.free_and_total_vram().first;
    if (bytes && graph_reusable) {
      const auto graph_budget = (free_bytes + *graph_reusable) / 2;
      cap = std::min(cap, std::max<std::size_t>(1, graph_budget / bytes));
      if (uniform_power_of_two && cap < batch && (batch & (batch - 1)) == 0 && batch % cap) {
        std::size_t size = 1;
        while (size <= cap / 2) size *= 2;
        cap = size;
      }
    }
    const auto available = free_bytes + arena.reusable_bytes();
    const auto budget = workspace_budget_ ? std::min(workspace_budget_, available / 2) : available / 2;
    auto& largest = last_chunks_[phase];
    largest = 0;
    for (std::size_t offset = 0; offset < batch;) {
      const auto fit = bytes ? std::max<std::size_t>(1, budget / bytes) : 1;
      const auto count = std::min({batch - offset, cap, fit});
      DeviceArena::Peak peak(arena);
      evaluate(offset, count);
      bytes = std::max(bytes, (peak.bytes() + count - 1) / count);
      largest = std::max(largest, count);
      offset += count;
    }
    capture_chunks_[phase][mode] = largest;
  }
  std::size_t workspace_budget_ = 0;
  mutable std::array<std::array<std::size_t, 16>, 4> walker_bytes_{};
  mutable std::array<std::array<std::size_t, 16>, 4> capture_chunks_{};
  mutable std::array<std::size_t, 4> last_chunks_{};
  std::size_t log_psi_chunk_size_ = 4096;
  std::size_t jet_chunk_size_ = 256;
  std::size_t vjp_chunk_size_ = 256;
  std::size_t coordinate_chunk_size_ = 256;
  mutable std::size_t active_state_idx_ = 0;
};

}  // namespace ferminet::cuda
