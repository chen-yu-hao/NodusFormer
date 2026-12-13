#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"

#if defined(__CUDACC__) && !defined(__extension__)
#define FERMINET_OPT_UNDEF_EXT 1
#define __extension__
#endif
#include "ferminet/opt/config.hpp"
#include "ferminet/opt/optimizers.hpp"
#if defined(FERMINET_OPT_UNDEF_EXT)
#undef __extension__
#undef FERMINET_OPT_UNDEF_EXT
#endif

namespace ferminet::cuda::opt {

struct GpuLeafSpan {
  std::size_t offset = 0;
  std::size_t length = 0;
};

// =============================================================================
// 1. VRAM-Resident GPU Adam & LAMB Optimizers (`T = float` & `double`)
// =============================================================================

/// 100% VRAM-resident Optax-exact Adam / AdamW optimizer (`T = float` or `double`).
/// Internal first/second moments `(mu, nu)` are stored in IEEE FP64 so `b2 = 0.999` never
/// underflows or stagnates in FP32 while mutating `d_params` (`[P]`) in-place with zero PCIe copy.
template <typename T = float>
class GpuAdamOptimizer {
 public:
  explicit GpuAdamOptimizer(ferminet::opt::AdamConfig cfg = {},
                            std::size_t num_params = 0,
                            double max_grad_norm = 0.0);
  explicit GpuAdamOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                            std::size_t num_params = 0,
                            double max_grad_norm = 0.0);

  void init(CudaContext& ctx, std::size_t num_params);

  ferminet::opt::OptimizerStepStats step(CudaContext& ctx,
                                         T* d_params_inout,
                                         const T* d_grad,
                                         std::size_t num_params,
                                         double loss_re = 0.0,
                                         double variance = 0.0);

  std::int64_t step_count() const noexcept { return step_; }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }
  const ferminet::opt::AdamConfig& config() const noexcept { return cfg_; }

  void upload_state(CudaContext& ctx, const ferminet::opt::AdamState& state);
  ferminet::opt::AdamState download_state(CudaContext& ctx) const;

 private:
  ferminet::opt::AdamConfig cfg_;
  double max_grad_norm_ = 0.0;
  std::int64_t step_ = 0;
  std::size_t num_params_ = 0;
  DeviceBuffer<double> d_mu_;
  DeviceBuffer<double> d_nu_;
  DeviceBuffer<double> d_scalars_;
};

/// 100% VRAM-resident Optax-exact LAMB optimizer (`clip_by_global_norm` -> `scale_by_adam` ->
/// per-leaf `scale_by_trust_ratio` -> `-lr(t)`), used for Psiformer training (`T = float` & `double`).
template <typename T = float>
class GpuLambOptimizer {
 public:
  explicit GpuLambOptimizer(ferminet::opt::LambConfig cfg = {},
                            std::vector<ParamBlockMeta> blocks = {},
                            std::size_t num_params = 0);
  GpuLambOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                   std::vector<ParamBlockMeta> blocks,
                   std::size_t num_params = 0);

  void init(CudaContext& ctx, std::size_t num_params);

  ferminet::opt::OptimizerStepStats step(CudaContext& ctx,
                                         T* d_params_inout,
                                         const T* d_grad,
                                         std::size_t num_params,
                                         double loss_re = 0.0,
                                         double variance = 0.0);

  std::int64_t step_count() const noexcept { return step_; }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }
  const ferminet::opt::LambConfig& config() const noexcept { return cfg_; }

  void upload_state(CudaContext& ctx, const ferminet::opt::AdamState& state);
  ferminet::opt::AdamState download_state(CudaContext& ctx) const;

 private:
  void rebuild_leaves(std::size_t num_params);

  ferminet::opt::LambConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  std::int64_t step_ = 0;
  std::size_t num_params_ = 0;
  std::vector<GpuLeafSpan> host_leaves_;
  DeviceBuffer<GpuLeafSpan> d_leaves_;
  DeviceBuffer<int> d_param_leaf_idx_;
  DeviceBuffer<double> d_mu_;
  DeviceBuffer<double> d_nu_;
  DeviceBuffer<double> d_u_;
  DeviceBuffer<double> d_leaf_ratios_;
  DeviceBuffer<double> d_scalars_;
};

// =============================================================================
// 2. VRAM-Resident GPU KFAC Optimizer (`T = float` & `double`, FP64 Inverses)
// =============================================================================

/// Non-owning view of per-block device batch statistics passed into `GpuKfacOptimizer<T>::step`:
///   - `DenseKronecker` / `RepeatedDenseKronecker`: `d_A` (`[d_a, d_a]`) and `d_G` (`[d_g, d_g]`).
///   - `QmcBlockedDense`: either `sub_A[0..n_atoms-1]` (`[3, 3]`) + `sub_G[0..n_atoms-1]` (`[d_g, d_g]`),
///     or contiguous `d_A` (`[n_atoms * 3 * 3]`) + `d_G` (`[n_atoms * d_g * d_g]`).
///   - `ScaleShiftDiagonal` / `Diagonal`: `d_diag` (`[block.size]`, `E[2 * |dw|^2]`).
///   - `batch_scale`: multiplier applied to `(d_A, d_G, d_diag)` before EMA update (`1.0` when already
///     normalized by `B` as in `cuda_linear_vjp_batched` on 1 chunk; `1.0 / num_chunks` if summed over
///     `num_chunks` chunks; `1.0 / B` if raw unnormalized walker sums).
template <typename T = float>
struct GpuKfacBlockInput {
  const T* d_A = nullptr;
  const T* d_G = nullptr;
  const T* d_diag = nullptr;
  std::vector<const T*> sub_A;
  std::vector<const T*> sub_G;
  double batch_scale = 1.0;
};

/// Owning container of per-block device KFAC batch buffers matching `ParamBlockMeta` layout
/// (convenient for standalone VJP passes and Phase 4C `Trainer` integration).
template <typename T = float>
class GpuKfacStats {
 public:
  GpuKfacStats() = default;
  GpuKfacStats(CudaContext& ctx,
               const std::vector<ParamBlockMeta>& blocks,
               std::size_t num_params);

  void init(CudaContext& ctx,
            const std::vector<ParamBlockMeta>& blocks,
            std::size_t num_params);

  /// Zero all batch `(d_A, d_G, d_diag)` buffers asynchronously on `ctx.stream()`.
  void zero_batch(CudaContext& ctx);

  std::size_t num_blocks() const noexcept { return blocks_.size(); }
  const ParamBlockMeta& block_meta(std::size_t bi) const { return blocks_.at(bi); }

  DeviceMatrixView<T> dense_A_view(std::size_t bi);
  DeviceMatrixView<T> dense_G_view(std::size_t bi);
  DeviceMatrixView<T> qmc_atom_A_view(std::size_t bi, std::size_t atom_j);
  DeviceMatrixView<T> qmc_atom_G_view(std::size_t bi, std::size_t atom_j);
  T* diag_ptr(std::size_t bi);

  /// Accumulate unbiased per-walker diagonal Fisher `E_b[2 * dO(b, j)^2]` into `diag_ptr(bi)`
  /// from a `[B, block.size]` or strided `[B, P]` per-walker score slice!
  void accumulate_diagonal_from_scores(CudaContext& ctx,
                                       std::size_t bi,
                                       ConstDeviceMatrixView<T> d_scores_b_x_sz,
                                       bool normalize_by_batch = true);

  /// Export non-owning `GpuKfacBlockInput<T>` descriptors (`batch_scale = scale`).
  std::vector<GpuKfacBlockInput<T>> views(double scale = 1.0) const;

 private:
  struct BlockBuffers {
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    std::size_t n_sub = 0;
    DeviceBuffer<T> buf_a;
    DeviceBuffer<T> buf_g;
    DeviceBuffer<T> buf_diag;
  };

  std::vector<ParamBlockMeta> blocks_;
  std::vector<BlockBuffers> bufs_;
};

/// 100% VRAM-resident native KFAC optimizer (`T = float` & `double`):
///   - Maintains FP64 `WeightedMovingAverage` curvature factors `(A, G, diag)` on GPU.
///   - Computes exact `kfac_jax` pi-adjusted damped Kronecker factor inverses in **pure IEEE FP64**
///     (`cusolverDnDpotrf` + `cublasDtrsm` with automatic `syevd_device<double>` fallback) so even
///     ill-conditioned FP32 runs never break down.
///   - Applies Kronecker preconditioning via `cuda::blas::gemm<T>`, enforces exact Fisher norm
///     constraint `lr^2 * g^T F^{-1} g <= C`, and updates `(d_params, d_velocities)` in-place!
template <typename T = float>
class GpuKfacOptimizer {
 public:
  GpuKfacOptimizer(ferminet::opt::KfacConfig cfg,
                   const std::vector<ParamBlockMeta>& blocks,
                   std::size_t num_params,
                   CudaContext* init_ctx = nullptr);

  GpuKfacOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                   const std::vector<ParamBlockMeta>& blocks,
                   std::size_t num_params,
                   CudaContext* init_ctx = nullptr);

  void init(CudaContext& ctx,
            const std::vector<ParamBlockMeta>& blocks,
            std::size_t num_params);

  /// Update EMA curvature from `block_inputs` (when `!block_inputs.empty()` and `cov_update_every`
  /// triggers), refresh damped Kronecker inverses when `invert_every` triggers, precondition `d_grad`,
  /// enforce norm constraint, and update `d_params_inout[0..P-1]` in-place in VRAM!
  ferminet::opt::OptimizerStepStats step(CudaContext& ctx,
                                         T* d_params_inout,
                                         const T* d_grad,
                                         const std::vector<GpuKfacBlockInput<T>>& block_inputs,
                                         std::size_t batch_walkers = 1,
                                         double loss_re = 0.0,
                                         double variance = 0.0);

  /// Update curvature EMA from `block_inputs` (`ema_old = cov_ema_decay, ema_new = 1.0`).
  void update_ema(CudaContext& ctx,
                  const std::vector<GpuKfacBlockInput<T>>& block_inputs,
                  double cov_ema_decay);

  /// Update curvature inverses explicitly (useful for inspection / testing).
  void update_inverses(CudaContext& ctx, double identity_weight);

  /// Apply cached `(F_KFAC + id_weight * I)^{-1}` on GPU: `d_grad_in[0..P-1] -> d_precond_out[0..P-1]`.
  void apply_inverse(CudaContext& ctx, const T* d_grad_in, T* d_precond_out);

  /// Batched inverse apply across `M` rows on GPU: `d_Z_out[i] = K_t^{-1} d_O_in[i]` (`[M, P]`).
  void apply_inverse_batch(CudaContext& ctx,
                           ConstDeviceMatrixView<T> d_O_in,
                           DeviceMatrixView<T> d_Z_out);

  /// Exact damped forward operator `(F_KFAC + identity_weight * I) * d_vec_in -> d_fv_out` (`[P]`).
  void apply_damped_forward(CudaContext& ctx,
                            const T* d_vec_in,
                            T* d_fv_out,
                            double identity_weight) const;

  // --- EKFAC Kronecker Eigenbasis Operations on GPU (`EK-SPRING v2` Traps A & B) ---

  struct EigenbasisStats {
    std::size_t plan_uploads = 0;
    std::size_t refreshes = 0;
    std::size_t batched_matrices = 0;
    std::size_t fallback_matrices = 0;
    std::size_t status_downloads = 0;
  };
  const EigenbasisStats& eigenbasis_stats() const noexcept { return eigenbasis_stats_; }

  /// Refresh Kronecker eigenvectors and eigenvalues in FP64 (batched on CUDA 12.6+).
  void update_eigenbases(CudaContext& ctx);

  /// Extract flat `[P]` FP64 KFAC eigenbasis diagonal (`scale * (s_A kron s_G)` / `scale * diag`).
  void extract_kfac_diag(CudaContext& ctx, double* d_kfac_diag_out) const;

  /// Compute exact 1D pi-adjusted Kronecker cross-damping `m_cross = max(m_pi - kfac_diag, id_w)` in FP64.
  void compute_pi_damping_cross(CudaContext& ctx,
                                const double* d_kfac_diag,
                                double identity_weight,
                                double* d_m_cross_out) const;

  /// Calibrate raw EKFAC diagonal `d_ekfac_hat` against `d_kfac_diag` (`TraceMatched` | `FloorKfac` | `Raw`).
  void calibrate_ekfac_diag(CudaContext& ctx,
                            const double* d_ekfac_hat,
                            const double* d_kfac_diag,
                            ferminet::opt::EkfacMode mode,
                            double* d_calibrated_out) const;

  /// Project parameter vector into Kronecker eigenbasis: `d_u_out = P_k^T * d_v_in` (`[P]`).
  void project_to_eigenbasis(CudaContext& ctx, const T* d_v_in, T* d_u_out) const;

  /// Batched 1-or-2 vector eigenbasis projection (`d_u1 = P_k^T * d_v1`, optional `d_u2 = P_k^T * d_v2`).
  void project_2vecs_to_eigenbasis(CudaContext& ctx,
                                   const T* d_v1_in,
                                   const T* d_v2_in,
                                   T* d_u1_out,
                                   T* d_u2_out) const;

  /// Project batch of `M` rows into Kronecker eigenbasis: `d_U_out = d_O_in * P_k` (`[M, P]`).
  void project_batch_to_eigenbasis(CudaContext& ctx,
                                   ConstDeviceMatrixView<T> d_O_in,
                                   DeviceMatrixView<T> d_U_out) const;

  /// Lift vector from Kronecker eigenbasis back to parameter space: `d_v_out = P_k * d_u_in` (`[P]`).
  void lift_from_eigenbasis(CudaContext& ctx, const T* d_u_in, T* d_v_out) const;

  /// Randomly flip signs of eigenvectors of `block_idx` on GPU (for exact sign-flip invariance unit tests).
  void flip_eigenbasis_signs_for_test(CudaContext& ctx, std::size_t block_idx, std::uint64_t seed);

  bool eigenbases_ready() const noexcept { return eigenbases_ready_; }
  bool inverses_ready() const noexcept { return inverses_ready_; }

  std::int64_t step_count() const noexcept { return step_; }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }
  std::size_t num_params() const noexcept { return num_params_; }
  const ferminet::opt::KfacConfig& config() const noexcept { return cfg_; }
  const std::vector<ParamBlockMeta>& blocks() const noexcept { return blocks_; }

  GpuKfacOptimizer clone(CudaContext& ctx) const;
  void download_velocities(CudaContext& ctx, double* host_vel_out) const;
  void upload_velocities(CudaContext& ctx, const double* host_vel_in);
  void reset_velocity(CudaContext& ctx);

  // Internal flat POD device descriptors (public for NVCC `__global__` template instantiation):
  struct EigTask {
    const double* d_ema;
    std::size_t n;
    T* d_q_out;
    double* d_s_out;
    double* d_mean_out;
  };

  struct KronSubDesc {
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    std::size_t w_off = 0;
    std::size_t b_off = 0;
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    std::size_t n_atoms = 0;
    std::size_t atom_j = 0;
    std::size_t n_orb = 0;
    std::size_t packed_off = 0;   ///< Offset in packed `[P_kron]` vector/slab layout
    std::size_t block_idx = 0;    ///< Parent block index in `states_`
    double scale = 1.0;
    const T* d_eig_q_a = nullptr;
    const T* d_eig_q_g = nullptr;
    const double* d_eig_s_a = nullptr;
    const double* d_eig_s_g = nullptr;
    std::uint8_t has_bias = 0;
    std::uint8_t is_qmc = 0;
  };

  struct DiagBlockDesc {
    std::size_t offset = 0;
    std::size_t len = 0;
    std::size_t block_idx = 0;
    double scale = 1.0;
    const double* d_ema_diag = nullptr;
  };

  struct CalBlockDesc {
    std::size_t o1 = 0;
    std::size_t l1 = 0;
    std::size_t o2 = 0;
    std::size_t l2 = 0;
  };

  struct BlockTileDesc {
    std::uint32_t item_idx = 0;
    std::uint32_t elem_off = 0;
    std::uint32_t elem_cnt = 0;
    std::uint32_t kind = 0;  ///< `0` = Kronecker sub, `1` = Diag block
  };

 private:
  template <typename U>
  friend class GpuEkSpringOptimizer;

  struct SubKroneckerGpu {
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    double weight_a = 0.0;
    double weight_g = 0.0;
    DeviceBuffer<double> d_ema_a;      ///< `[d_a, d_a]` FP64 EMA
    DeviceBuffer<double> d_ema_g;      ///< `[d_g, d_g]` FP64 EMA
    DeviceBuffer<T> d_inv_a_scaled;    ///< `[d_a, d_a]` `s^{-1/2} * A_hat^{-1}`
    DeviceBuffer<T> d_inv_g_scaled;    ///< `[d_g, d_g]` `s^{-1/2} * G_hat^{-1}`
    DeviceBuffer<T> d_eig_q_a;         ///< `[d_a, d_a]` orthonormal columns
    DeviceBuffer<T> d_eig_q_g;         ///< `[d_g, d_g]` orthonormal columns
    DeviceBuffer<double> d_eig_s_a;    ///< `[d_a]` non-negative FP64 factor eigenvalues
    DeviceBuffer<double> d_eig_s_g;    ///< `[d_g]` non-negative FP64 factor eigenvalues
  };

  struct BlockStateGpu {
    ParamBlockMeta meta;
    std::vector<SubKroneckerGpu> kron;
    double weight_diag = 0.0;
    DeviceBuffer<double> d_ema_diag;   ///< `[meta.size]` FP64 EMA
    DeviceBuffer<T> d_inv_diag;        ///< `[meta.size]` `1 / (s * D + id_weight)`
  };

  /// Pre-grouped Kronecker sub-blocks sharing identical `(d_a, d_g)` for batched cuBLAS GEMMs.
  struct KronShapeGroup {
    std::size_t d_a = 0;
    std::size_t d_g = 0;
    std::vector<std::size_t> sub_indices;
  };

  struct EigGroup {
    std::size_t start, count, n_pad;
  };

  void rebuild_cached_descriptors(CudaContext& ctx);
  void refresh_kron_eig_ptrs(CudaContext& ctx);
  void update_kron_pi_coeffs(CudaContext& ctx, double id_w) const;
  void project_2vecs_to_packed_eigenbasis(CudaContext& ctx,
                                          const T* d_v1_in,
                                          const T* d_v2_in,
                                          T* d_u1_packed_out,
                                          T* d_u2_packed_out) const;
  void lift_from_packed_eigenbasis(CudaContext& ctx,
                                   const T* d_u_kron_packed,
                                   T* d_v_global_out) const;

  ferminet::opt::KfacConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  std::size_t num_params_ = 0;
  std::int64_t step_ = 0;
  std::size_t data_seen_ = 0;
  bool initialized_ = false;
  bool inverses_ready_ = false;
  bool eigenbases_ready_ = false;
  double last_identity_weight_ = 1.0e-3;

  std::vector<BlockStateGpu> states_;
  DeviceBuffer<std::uint8_t> d_covered_mask_;
  DeviceBuffer<T> d_velocities_;
  DeviceBuffer<T> d_pgrad_;
  DeviceBuffer<double> d_scalars_;
  DeviceBuffer<int> d_info_;

  // Persistent cached metadata & scratch for fast batched EKFAC / eigenbasis operations:
  std::vector<KronSubDesc> host_kron_descs_;
  std::vector<DiagBlockDesc> host_diag_descs_;
  std::vector<CalBlockDesc> host_cal_blocks_;
  std::vector<KronShapeGroup> kron_shape_groups_;
  std::vector<std::uint32_t> host_nonkron_indices_;
  std::size_t total_kron_elems_ = 0;
  bool blocks_disjoint_ = false;
  bool kron_eig_ptrs_dirty_ = true;
  EigenbasisStats eigenbasis_stats_;
  std::vector<EigTask> eig_tasks_;
  std::vector<EigGroup> eig_groups_;
  DeviceBuffer<EigTask> d_eig_tasks_;
  DeviceBuffer<std::size_t> d_projection_offsets_;

  DeviceBuffer<KronSubDesc> d_kron_descs_;
  DeviceBuffer<DiagBlockDesc> d_diag_descs_;
  DeviceBuffer<CalBlockDesc> d_cal_blocks_;
  DeviceBuffer<BlockTileDesc> d_param_tiles_;
  DeviceBuffer<BlockTileDesc> d_cal_tiles_;
  DeviceBuffer<std::uint32_t> d_nonkron_indices_;
  DeviceBuffer<double> d_kron_eig_means_;       ///< `[2 * num_kron]` precomputed `(n_a, n_g)`
  mutable DeviceBuffer<double> d_kron_pi_coeffs_; ///< `[4 * num_kron]` `(scale_a, add_a, scale_g, add_g)`
  mutable DeviceBuffer<double> d_cal_traces_;   ///< `[2 * num_cal_blocks]` `(tr_k, tr_e)`
  mutable DeviceBuffer<double> d_cal_ratios_;   ///< `[num_cal_blocks]` trace ratios (`< 0` = fallback)
  mutable DeviceBuffer<T*> d_batched_qa_ptrs_;  ///< Persistent pointer arrays for `cublasGemmBatched`
  mutable DeviceBuffer<T*> d_batched_qg_ptrs_;
};

// =============================================================================
// 3. VRAM-Resident GPU Preconditioned SPRING / minSR (`GpuSpringOptimizer<T>`)
// =============================================================================

/// Callback supplying a contiguous column shard `[0..B, c0..c0+nc)` of uncentered per-walker
/// scores into `d_shard_out` (`[B, nc]` in VRAM), enabling out-of-core GPU P-SPRING when full
/// `[B, P]` exceeds 24 GB VRAM (e.g. `B = 4096, P = 1.70M` where `4096 * 1.70M * 4 = 27.9 GB`)!
template <typename T = float>
using GpuScoreColumnShardFn =
    std::function<void(CudaContext& ctx, std::size_t col_offset, std::size_t num_cols,
                       DeviceMatrixView<T> d_shard_out)>;

/// 100% VRAM-resident GPU Preconditioned SPRING / minSR optimizer (`T = float` & `double`):
///   - Fused coalesced CUDA kernels for Welford walker-centering, FP64 diagonal Fisher EMA `d_D`,
///     preconditioned `O_tilde = O_bar * D^{-1/2}`, `o_prev = O_bar * phi_prev`, and SMW gauge lock.
///   - `cuda::blas::syrk<T>` forming `[B, B]` Gram matrix `d_G` on GPU (`40+ TFLOP/s` in FP32!).
///   - **FP64-Stabilized `[B, B]` Dual Gram Solve**: promotes `[B, B]` `d_G` to IEEE `double` on
///     device and solves `(G_c + lambda_t I) [c, u_gauge] = [rhs, h_gauge]` via `cusolverDnDpotrf` +
///     Schur pivot check + automatic `syevd_device<double>` fallback so small damping `1e-3` NEVER
///     suffers FP32 Cholesky breakdown!
///   - Supports `max(FS, D)` dual trust region, all 4 nullspace weight-decay modes (including GPU
///     cubic Newton-Schulz `NullspaceSpherical`!), and NaN rollback guard with zero `[P]` PCIe copy!
template <typename T = float>
class GpuSpringOptimizer {
 public:
  explicit GpuSpringOptimizer(ferminet::opt::SpringConfig cfg = {},
                              std::vector<ParamBlockMeta> blocks = {});

  GpuSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                     std::vector<ParamBlockMeta> blocks = {});

  /// Initialize persistent VRAM state `(d_phi, d_diag_fisher_ema, d_wd_mask, d_anchor_params)`.
  /// `d_init_params` (`[P]` on device) is copied to `d_anchor_params` when `NullspaceAnchor` is used.
  void init(CudaContext& ctx, std::size_t num_params, const T* d_init_params = nullptr);

  /// Zero-extra-`[B, P]`-VRAM in-place step: overwrites `d_O_inout` (`[B, P]`) with `O_tilde` in-place
  /// (allows `B = 4096, P = 664k` = `10.1 GiB` to run comfortably inside 24 GiB VRAM!) and clips/centers
  /// raw device local energies `d_local_energy` (`[B]`) on device!
  ferminet::opt::OptimizerStepStats step_inplace(CudaContext& ctx,
                                                 T* d_params_inout,
                                                 DeviceMatrixView<T> d_O_inout,
                                                 const T* d_local_energy,
                                                 const T* d_walker_weights = nullptr);

  /// In-place step from already-clipped/centered `d_eps_bar` (`[B]`, `sqrt(p_i) * (E_clip_i - E_ref)`),
  /// scalar `(loss_re, variance)` (e.g. from `GpuLossClipper<T>`), and optional `d_walker_weights` (`[B]`).
  ferminet::opt::OptimizerStepStats step_from_centered_energy_inplace(
      CudaContext& ctx,
      T* d_params_inout,
      DeviceMatrixView<T> d_O_inout,
      const T* d_eps_bar,
      double loss_re,
      double variance,
      const T* d_walker_weights = nullptr,
      const T* d_raw_local_energy = nullptr);

  /// Non-destructive step preserving `d_O` (`[B, P]`): uses a scratch `[B, P]` buffer when
  /// `B * P * sizeof(T) <= max_dense_scratch_bytes` (`4 GiB` default), or automatically tiles over
  /// column slabs (`[B, K_slab]`) so `d_O` is never modified and VRAM never overflows!
  ferminet::opt::OptimizerStepStats step(CudaContext& ctx,
                                         T* d_params_inout,
                                         ConstDeviceMatrixView<T> d_O,
                                         const T* d_local_energy,
                                         const T* d_walker_weights = nullptr);

  /// Complex-wavefunction in-place SPRING step (`SpinorWavefunction` / complex `Psiformer`) matching
  /// CPU `SpringOptimizer` (`gram.cpp` `is_complex = true`, `spring.py`):
  ///   - Clips `d_local_energy_re` & `d_local_energy_im` (`[B]`) with independent real/imag medians,
  ///   - Centers `d_O_re_inout` (`[B, P]`) around `mu_re` and `d_O_im_inout` (`[B, P]`) around `mu_im`
  ///     independently and accumulates `batch_diag = m2_re + m2_im` into FP64 diagonal Fisher EMA,
  ///   - Forms `[2*B, 2*B]` Gram `G_c = O_tilde * O_tilde^T` and solves `(G_c + lambda_t I)` in IEEE FP64
  ///     (including the `2 x 2` complex SMW gauge lock when `mean_score_weight > 0`, nullspace/spherical WD,
  ///     and NaN rollback guard), updating `d_params_inout` in-place!
  ferminet::opt::OptimizerStepStats step_complex_inplace(CudaContext& ctx,
                                                         T* d_params_inout,
                                                         DeviceMatrixView<T> d_O_re_inout,
                                                         DeviceMatrixView<T> d_O_im_inout,
                                                         const T* d_local_energy_re,
                                                         const T* d_local_energy_im,
                                                         const T* d_walker_weights = nullptr);

  ferminet::opt::OptimizerStepStats step_complex(CudaContext& ctx,
                                                 T* d_params_inout,
                                                 ConstDeviceMatrixView<T> d_O_re,
                                                 ConstDeviceMatrixView<T> d_O_im,
                                                 const T* d_local_energy_re,
                                                 const T* d_local_energy_im,
                                                 const T* d_walker_weights = nullptr);

  /// Column-sharded VRAM step for extreme `(B, P)` where `[B, P]` itself exceeds 24 GiB VRAM
  /// (e.g. `B = 4096, P = 1.70M` = `27.9 GB`): streams `[B, shard_cols]` tiles through a single
  /// reusable VRAM slab (`<= 2 GiB`) while still running 100% of `syrk` + FP64 Cholesky on GPU!
  ferminet::opt::OptimizerStepStats step_column_sharded(CudaContext& ctx,
                                                        T* d_params_inout,
                                                        std::size_t num_walkers,
                                                        std::size_t num_params,
                                                        const GpuScoreColumnShardFn<T>& shard_fn,
                                                        const T* d_local_energy,
                                                        const T* d_walker_weights = nullptr,
                                                        std::size_t shard_cols = 262144);

  std::int64_t step_count() const noexcept { return step_; }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }
  void set_total_iterations(std::int64_t total_iters) noexcept {
    cfg_.robust.total_iterations = total_iters;
  }
  void set_rng_seed(std::uint64_t seed) noexcept { rng_seed_ = seed; }
  std::size_t num_params() const noexcept { return num_params_; }
  const ferminet::opt::SpringConfig& config() const noexcept { return cfg_; }

  void upload_state(CudaContext& ctx, const ferminet::opt::SpringState& host_state);
  ferminet::opt::SpringState download_state(CudaContext& ctx) const;
  void reset_velocity(CudaContext& ctx);

 private:
  void clip_local_energy_on_device(CudaContext& ctx,
                                   const T* d_local_energy,
                                   const T* d_walker_weights,
                                   std::size_t B,
                                   double& mean_re_out,
                                   double& variance_out);

  ferminet::opt::OptimizerStepStats finish_gram_and_update(
      CudaContext& ctx,
      T* d_params_inout,
      std::size_t B,
      std::size_t P,
      double loss_re,
      double variance,
      double eff_lr,
      double mu_t,
      double gram_trace,
      bool need_o_prev,
      bool use_gauge,
      std::function<void(const T* d_vec_p, T* d_out_b)> multiply_o_bar_fn,
      std::function<void(ConstDeviceMatrixView<T> d_vecs_b_x_k, DeviceMatrixView<T> d_out_p_x_k)>
          multiply_o_tilde_T_fn,
      const T* d_raw_local_energy = nullptr,
      ConstDeviceMatrixView<T> d_O_tilde_opt = {},
      std::function<void(const double* d_ps_q, const double* d_ps_wshift)> recompute_ema_fn = {});

  ferminet::opt::SpringConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  std::vector<GpuLeafSpan> precond_leaves_;
  std::int64_t step_ = 0;
  std::size_t num_params_ = 0;
  bool initialized_ = false;
  ferminet::opt::AdaptiveVarState adaptive_var_{};
  double prime_mu_ = -1.0;
  double last_ms_lambda_ = 0.0;
  std::uint64_t rng_seed_ = 0;

  // Persistent `[P]` state & scratch in VRAM:
  DeviceBuffer<T> d_phi_;                  ///< `[P]` carried Kaczmarz velocity `phi_{t-1}`
  DeviceBuffer<double> d_diag_ema_;        ///< `[P]` running FP64 diagonal Fisher EMA
  DeviceBuffer<double> d_ema_backup_;      ///< `[P]` NaN rollback backup
  DeviceBuffer<T> d_wd_mask_;              ///< `[P]` `{0, 1}` structural WD mask
  DeviceBuffer<T> d_anchor_params_;        ///< `[P]` initial `theta_0` (`NullspaceAnchor`)
  DeviceBuffer<GpuLeafSpan> d_precond_leaves_;

  DeviceBuffer<T> d_mu_;                   ///< `[P]` weighted mean score
  DeviceBuffer<double> d_batch_diag_;      ///< `[P]` batch diagonal Fisher `m2`
  DeviceBuffer<double> d_f_eff_;           ///< `[P]` bias-corrected Fisher
  DeviceBuffer<T> d_D_;                    ///< `[P]` diagonal preconditioner `D_t`
  DeviceBuffer<T> d_D_inv_sqrt_;           ///< `[P]` `D_t^{-1/2}`
  DeviceBuffer<T> d_work_p1_;              ///< `[P]` scratch (`d_sqrt_prev` / `phi_new` / `w_wd`)
  DeviceBuffer<T> d_work_p2_;              ///< `[P]` scratch (`m_tilde` / `vg_re` / `v_wd`)
  DeviceBuffer<T> d_backproj_pk_;          ///< `[P, 2]` `[ot_c, ot_u]`

  // Persistent `[B]` & `[B, B]` Gram buffers in VRAM (`B <= 4096` -> `[B, B]` FP64 is `<= 134 MB`):
  DeviceBuffer<T> d_weights_b_;            ///< `[B]` normalized walker weights `p_i`
  DeviceBuffer<T> d_sqrt_weights_b_;       ///< `[B]` precomputed `sqrt(p_i)` (zero `B*P` `dsqrt`!)
  DeviceBuffer<double> d_w_ratio_b_;       ///< `[B]` precomputed `p_i / sum_{k<=i} p_k` (zero `B*P` `ddiv`!)
  DeviceBuffer<T> d_eps_bar_b_;            ///< `[B]` centered/clipped `sqrt(p_i)*(E_clip - E_ref)`
  DeviceBuffer<T> d_proj_bk_;              ///< `[B, 2]` `[o_prev, h_re]`
  DeviceBuffer<T> d_dual_bk_;              ///< `[B, 2]` `[dual_c, u_re]` in `T`
  DeviceBuffer<T> d_G_t_;                  ///< `[B, B]` `O_tilde * O_tilde^T` in `T`
  DeviceBuffer<double> d_G_f64_;           ///< `[B, B]` exact symmetrized FP64 Gram
  DeviceBuffer<double> d_G_chol_f64_;      ///< `[B, B]` FP64 Cholesky factor `L` (or `eigvecs`)
  DeviceBuffer<double> d_eigvals_f64_;     ///< `[B]` FP64 fallback eigenvalues
  DeviceBuffer<double> d_rhs_f64_;         ///< `[B, 2]` FP64 dual RHS / solution
  DeviceBuffer<double> d_o_bar_phi_f64_;   ///< `[B]` exact FP64 `O_bar * phi`
  DeviceBuffer<double> d_scalars_;         ///< Small reduction buffer (`<= 16` doubles)
  DeviceBuffer<int> d_info_;               ///< cuSolver `devInfo` + pivot check flag

  // Optional non-destructive `[B, P]` scratch (only allocated when `step(const d_O)` is called):
  DeviceBuffer<T> d_O_tilde_scratch_;
};

/// GPU 1-step cubic Newton-Schulz constant-Frobenius-norm sphere-tangent isotropy target
/// `d_g_sph_out[0..P-1]` (`<g_sph(W), W>_F == 0` identically on every active 2D weight matrix).
template <typename T>
void build_spherical_isotropy_target_gpu(CudaContext& ctx,
                                         const T* d_params,
                                         const std::vector<ParamBlockMeta>& blocks,
                                         std::size_t num_params,
                                         T* d_g_sph_out);

// =============================================================================
// 4. VRAM-Resident GPU K-SPRING (`GpuKSpringOptimizer<T>`)
// =============================================================================

/// 100% VRAM-resident Convex Woodbury Kronecker-Preconditioned SPRING (`K-SPRING`) optimizer:
///   - Maintains FP64 Kronecker curvature EMA & pi-adjusted inverses via `GpuKfacOptimizer<T>`.
///   - Forms compact `[r, r]` (`r = 128`) FP64 Gram `G_K = O_bar_r Z_r^T`, solves via FP64 Cholesky
///     with automatic `syevd_device<double>` fallback, optional rank-1 SMW gauge lock, heavy-ball
///     velocity, `F_eff` / `FS` trust region, and NaN rollback — zero `[B, P]` VRAM allocation!
template <typename T = float>
class GpuKSpringOptimizer {
 public:
  GpuKSpringOptimizer(ferminet::opt::KSpringConfig cfg,
                      const std::vector<ParamBlockMeta>& blocks,
                      std::size_t num_params,
                      CudaContext* init_ctx = nullptr,
                      const T* d_init_params = nullptr);

  GpuKSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                      const std::vector<ParamBlockMeta>& blocks,
                      std::size_t num_params,
                      CudaContext* init_ctx = nullptr,
                      const T* d_init_params = nullptr);

  void init(CudaContext& ctx, std::size_t num_params, const T* d_init_params = nullptr);

  ferminet::opt::OptimizerStepStats step_from_subsample(
      CudaContext& ctx,
      T* d_params_inout,
      const T* d_grad_all,
      ConstDeviceMatrixView<T> d_O_sub_r_x_p,
      const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
      std::size_t full_batch_walkers,
      double loss_re = 0.0,
      double variance = 0.0);

  std::int64_t step_count() const noexcept { return step_; }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }
  std::size_t num_params() const noexcept { return num_params_; }
  const ferminet::opt::KSpringConfig& config() const noexcept { return cfg_; }
  GpuKfacOptimizer<T>& curvature() noexcept { return curv_; }
  const GpuKfacOptimizer<T>& curvature() const noexcept { return curv_; }

  void upload_state(CudaContext& ctx, const ferminet::opt::KSpringState& host_state);
  ferminet::opt::KSpringState download_state(CudaContext& ctx) const;
  void reset_velocity(CudaContext& ctx);

 private:
  ferminet::opt::KSpringConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  std::size_t num_params_ = 0;
  std::int64_t step_ = 0;
  bool initialized_ = false;

  GpuKfacOptimizer<T> curv_;
  DeviceBuffer<T> d_velocity_;
  DeviceBuffer<T> d_wd_mask_;
  DeviceBuffer<T> d_anchor_params_;
  DeviceBuffer<double> d_scalars_;
  DeviceBuffer<int> d_info_;
};

// =============================================================================
// 5. VRAM-Resident GPU Whitened Predictive-Residual EK-SPRING v2 (`GpuEkSpringOptimizer<T>`)
// =============================================================================

/// Optional device callback evaluating `log|psi|` on a compact walker set (`r_eval` walkers)
/// at temporary parameters `d_params_eval[0..P-1]` -> `d_log_abs_out[0..r_eval-1]`.
/// Used by `GpuEkSpringOptimizer<T>` for zero-`[B,P]`-VRAM out-of-sample FS trust region and
/// cross-step polarized bilinear geodesic guard!
template <typename T = float>
using GpuLogPsiAtParamsFn =
    std::function<void(CudaContext& ctx, const T* d_params_eval, T* d_log_abs_out)>;

/// Optional batched perturbed-parameter callback evaluating `log|psi|` at `num_pts` parameter
/// vectors `d_params_list[0..num_pts-1]` -> `d_log_abs_list[0..num_pts-1]` with a single
/// wavefunction parameter save/restore (eliminates repeated full-P D2D copies in `GpuTrainer`).
template <typename T = float>
using GpuLogPsiMultiParamsFn = std::function<void(
    CudaContext& ctx, std::size_t num_pts, const T* const* d_params_list, T* const* d_log_abs_list)>;

/// Optional performance hooks for `GpuEkSpringOptimizer<T>::step_from_subsample` (all optional;
/// default-constructed struct reproduces exact standard behavior).
template <typename T = float>
struct EkSpringStepHooks {
  DeviceMatrixView<T> reusable_subsample_scores{};
  const T* d_log_abs_sub0 = nullptr;        ///< Precomputed `log|psi|(theta_t)` on `r` subsample walkers
  const T* d_sub_local_energy = nullptr;    ///< Optional raw local energies `[r]` for subsample PS-Clip
  GpuLogPsiMultiParamsFn<T> oos_multi_fn{}; ///< Optional 2-pt batched OOS FD callback
  GpuLogPsiMultiParamsFn<T> sub_multi_fn{}; ///< Optional 4-pt batched geodesic FD callback
};

/// 100% VRAM-resident Whitened Predictive-Residual `EK-SPRING v2` optimizer (`T = float` & `double`):
///   - Trace-matched EKFAC eigenbasis diagonal (`EK_tm`) + exact 1D pi-adjusted Kronecker cross-damping
///     (`m_cross = max(m_pi - kfac_diag, id_w)`), lazily refreshed every `eig_update_every` (`T_eig = 25`).
///   - Primal parameter-space momentum with paired step-k `P_k^T` / `P_k` projection (`0.0` invariance to
///     arbitrary +/-1 `eigh` eigenvector sign flips).
///   - Compact FP64 `r x r` (`r = 128`) whitened predictive-residual Woodbury Cholesky solve.
///   - Out-of-sample empirical Fubini-Study trust region (`oos_fs_scale = 2.2`, via either explicit
///     `d_O_oos` or 2 cheap `r_oos`-walker forward evaluations), cosine-annealed `nc_t`, decoupled
///     anti-windup write-back (`gamma_aw = 2.5`), and optional cross-step polarized bilinear geodesic guard.
template <typename T = float>
class GpuEkSpringOptimizer {
 public:
  GpuEkSpringOptimizer(ferminet::opt::EkSpringConfig cfg,
                       const std::vector<ParamBlockMeta>& blocks,
                       std::size_t num_params,
                       CudaContext* init_ctx = nullptr,
                       const T* d_init_params = nullptr);

  GpuEkSpringOptimizer(const ferminet::opt::FermiNetConfig& full_cfg,
                       const std::vector<ParamBlockMeta>& blocks,
                       std::size_t num_params,
                       CudaContext* init_ctx = nullptr,
                       const T* d_init_params = nullptr);

  void init(CudaContext& ctx, std::size_t num_params, const T* d_init_params = nullptr);

  ferminet::opt::OptimizerStepStats step_from_subsample(
      CudaContext& ctx,
      T* d_params_inout,
      const T* d_grad_all,
      ConstDeviceMatrixView<T> d_O_sub_r_x_p,
      const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
      std::size_t full_batch_walkers,
      double loss_re = 0.0,
      double clipped_variance = 0.0,
      bool skip_eigen_refresh = false,
      ConstDeviceMatrixView<T> d_O_oos_r_x_p = {},
      std::size_t oos_eval_walkers = 0,
      const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn = {},
      const GpuLogPsiAtParamsFn<T>& sub_log_psi_fn = {});

  /// Passing the same packed, writable subsample view allows centering and whitening in place.
  /// An explicit OOS score matrix or strided inputs retain the out-of-place path.
  ferminet::opt::OptimizerStepStats step_from_subsample(
      CudaContext& ctx,
      T* d_params_inout,
      const T* d_grad_all,
      ConstDeviceMatrixView<T> d_O_sub_r_x_p,
      const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
      std::size_t full_batch_walkers,
      double loss_re,
      double clipped_variance,
      bool skip_eigen_refresh,
      ConstDeviceMatrixView<T> d_O_oos_r_x_p,
      std::size_t oos_eval_walkers,
      const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
      const GpuLogPsiAtParamsFn<T>& sub_log_psi_fn,
      DeviceMatrixView<T> reusable_subsample_scores);

  /// Full overload supporting optional trainer integration hooks (precomputed `d_log_abs_sub0`,
  /// batched perturbed-parameter `log|psi|` evaluation, and reusable subsample score buffer).
  ferminet::opt::OptimizerStepStats step_from_subsample(
      CudaContext& ctx,
      T* d_params_inout,
      const T* d_grad_all,
      ConstDeviceMatrixView<T> d_O_sub_r_x_p,
      const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
      std::size_t full_batch_walkers,
      double loss_re,
      double clipped_variance,
      bool skip_eigen_refresh,
      ConstDeviceMatrixView<T> d_O_oos_r_x_p,
      std::size_t oos_eval_walkers,
      const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn,
      const GpuLogPsiAtParamsFn<T>& sub_log_psi_fn,
      const EkSpringStepHooks<T>& hooks);

  std::int64_t step_count() const noexcept { return step_; }
  void set_step_count(std::int64_t s) noexcept { step_ = s; }
  void set_total_iterations(std::int64_t total_iters) noexcept {
    cfg_.robust.total_iterations = total_iters;
  }
  void set_rng_seed(std::uint64_t seed) noexcept { rng_seed_ = seed; }
  std::size_t num_params() const noexcept { return num_params_; }
  const ferminet::opt::EkSpringConfig& config() const noexcept { return cfg_; }
  GpuKfacOptimizer<T>& curvature() noexcept { return curv_; }
  const GpuKfacOptimizer<T>& curvature() const noexcept { return curv_; }

  void upload_state(CudaContext& ctx, const ferminet::opt::EkSpringState& host_state);
  ferminet::opt::EkSpringState download_state(CudaContext& ctx) const;
  void reset_velocity(CudaContext& ctx);

  /// Frozen-parameter curvature EMA warmup (updates Kronecker stats & optionally refreshes eigenbases
  /// without touching parameters or advancing `step_`).
  void warmup_curvature(CudaContext& ctx,
                        const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
                        bool refresh_eigenbases);

  /// Universal Progressive Fubini-Study-Matched `Adam-EK-SPRING` step (`optim.optimizer = "adam_ekspring"`):
  /// automatically blends from exact EK-SPRING v2 Kaczmarz natural gradient in early high-SNR descent
  /// (`w_t -> 0`) to scale-invariant, FS-radius-matched Adam-EK-SPRING in mid/late plateaus (`w_t -> 1`).
  ferminet::opt::OptimizerStepStats step_progressive_adam(
      CudaContext& ctx,
      T* d_params_inout,
      const T* d_grad_all,
      ConstDeviceMatrixView<T> d_O_sub_r_x_p,
      const std::vector<GpuKfacBlockInput<T>>& kfac_inputs,
      std::size_t full_batch_walkers,
      double loss_re,
      double clipped_variance,
      const ferminet::opt::AdamEkSpringConfig& adam_cfg,
      bool skip_eigen_refresh = false,
      std::size_t oos_eval_walkers = 0,
      const GpuLogPsiAtParamsFn<T>& oos_log_psi_fn = {},
      const EkSpringStepHooks<T>& hooks = {});

  void reset_progressive_adam(CudaContext& ctx);
  void upload_progressive_adam_state(CudaContext& ctx, const ferminet::opt::AdamEkSpringState& st);
  ferminet::opt::AdamEkSpringState download_progressive_adam_state(CudaContext& ctx) const;

 private:
  ferminet::opt::EkSpringConfig cfg_;
  std::vector<ParamBlockMeta> blocks_;
  std::size_t num_params_ = 0;
  std::int64_t step_ = 0;
  std::int64_t ekfac_step_ = 0;
  ferminet::opt::AdaptiveVarState adaptive_var_{};
  bool initialized_ = false;

  GpuKfacOptimizer<T> curv_;
  DeviceBuffer<T> d_velocity_;
  DeviceBuffer<double> d_kfac_diag_;
  DeviceBuffer<double> d_ekfac_diag_ema_;
  DeviceBuffer<double> d_ekfac_ema_backup_;  ///< Ping-pong next-EMA buffer (zero backup/rollback copy!)
  DeviceBuffer<T> d_wd_mask_;
  DeviceBuffer<T> d_anchor_params_;
  DeviceBuffer<double> d_scalars_;
  DeviceBuffer<int> d_info_;

  // Persistent `[r, r]` FP64 SPD factorization buffers (zero per-step `cudaMalloc`/`cudaFree`!):
  DeviceBuffer<double> d_gw_sym_;
  DeviceBuffer<double> d_gw_factor_;
  DeviceBuffer<double> d_gw_eigs_;

  // Universal Progressive FS-Matched Adam-EK-SPRING state (`optim.optimizer = "adam_ekspring"`):
  std::int64_t prog_adam_step_ = 0;
  double nat_fs_ratio_ema_ = -1.0;
  double last_prog_w_ = 0.0;
  double prime_mu_ = -1.0;
  double last_ms_lambda_ = 0.0;
  std::uint64_t rng_seed_ = 0;
  DeviceBuffer<double> d_prog_adam_mu_;
  DeviceBuffer<double> d_prog_adam_nu_;
};

/// Compute `B`-walker energy Huber-IRLS weights `w_b^E` on device (for EK-SPRING full-batch
/// `GpuLossClipper` gradient weighting when `optim.robust.ps_clip = true`). Returns `ESS(w)/B`,
/// and optionally writes exact unweighted Born `(mean, var)` in FP64 with zero extra PCIe copies.
template <typename T>
double compute_ps_clip_energy_weights_gpu(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_local_energy,
                                          double c_e,
                                          T* d_weights_out,
                                          double* unweighted_mean_out = nullptr,
                                          double* unweighted_var_out = nullptr);

}  // namespace ferminet::cuda::opt
