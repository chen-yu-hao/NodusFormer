#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ferminet/core/rng.hpp"
#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/kernels.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "ferminet/cuda/wavefunction.hpp"
#include "ferminet/net/envelopes.hpp"
#include "ferminet/net/features.hpp"
#include "ferminet/net/jastrow.hpp"
#include "ferminet/net/orbital_det.hpp"

namespace ferminet::cuda::detail {

/// Device-passable POD summary of `FeatureLayerSpec` (stored in constant kernel argument memory).
struct GpuFeatureParams {
  int kind = 0;            // 0 = kStandard, 1 = kPbc
  int rescale_inputs = 0;  // 0 or 1
  int include_r_ae = 1;    // 0 or 1
  int zora_features = 0;   // 0 or 1
  int natoms = 0;
  int nelec = 0;
  int d1_in = 0;
  int d2_in = 0;
  double inv_lattice[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
  double metric[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
  const double* d_z_scale = nullptr;
  int z_scale_len = 0;

  static GpuFeatureParams from_spec(const net::FeatureLayerSpec& s, const double* d_z_scale_ptr = nullptr) noexcept {
    GpuFeatureParams p;
    p.kind = (s.cfg.kind == net::FeatureLayerKind::kPbc) ? 1 : 0;
    p.rescale_inputs = s.cfg.rescale_inputs ? 1 : 0;
    p.include_r_ae = s.cfg.include_r_ae ? 1 : 0;
    p.zora_features = s.cfg.zora_features ? 1 : 0;
    p.natoms = static_cast<int>(s.natoms);
    p.nelec = static_cast<int>(s.nelec);
    p.d1_in = static_cast<int>(s.d1_in);
    p.d2_in = static_cast<int>(s.d2_in);
    for (int i = 0; i < 9; ++i) {
      p.inv_lattice[i] = s.inv_lattice[static_cast<std::size_t>(i)];
      p.metric[i] = s.metric[static_cast<std::size_t>(i)];
    }
    p.d_z_scale = d_z_scale_ptr;
    p.z_scale_len = (d_z_scale_ptr != nullptr) ? static_cast<int>(s.z_scale.size()) : 0;
    return p;
  }
};

/// Device-passable POD summary of `JastrowSpec`.
struct GpuJastrowParams {
  int enabled = 0;  // 0 = kNone, 1 = kSimpleEE, 2 = kSpatialEE
  int pbc_enabled = 0;
  int n_alpha = 0;
  int nelec = 0;
  double spatial_cusp = 0.5;
  std::size_t off_ee_anti = 0;
  std::size_t off_ee_par = 0;
  std::size_t off_ee_iso = 0;
  std::size_t blk_ee_anti = 0;
  std::size_t blk_ee_par = 0;
  double inv_lattice[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
  double metric[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};

  static GpuJastrowParams from_spec(const net::JastrowSpec& s) noexcept {
    GpuJastrowParams p;
    if (s.nelec >= 2) {
      if (s.kind == net::JastrowKind::kSimpleEE)
        p.enabled = 1;
      else if (s.kind == net::JastrowKind::kSpatialEE)
        p.enabled = 2;
    }
    p.pbc_enabled = s.pbc_enabled ? 1 : 0;
    p.n_alpha = static_cast<int>(s.n_alpha);
    p.nelec = static_cast<int>(s.nelec);
    p.spatial_cusp = s.spatial_cusp;
    p.off_ee_anti = s.off_ee_anti;
    p.off_ee_par = s.off_ee_par;
    p.off_ee_iso = s.off_ee_iso;
    p.blk_ee_anti = s.block_idx_ee_anti;
    p.blk_ee_par = s.block_idx_ee_par;
    for (int i = 0; i < 9; ++i) {
      p.inv_lattice[i] = s.inv_lattice[static_cast<std::size_t>(i)];
      p.metric[i] = s.metric[static_cast<std::size_t>(i)];
    }
    return p;
  }
};

/// Per-walker-pair `(b, i, j)` Cholesky relative metric mapping (`M_{ij} = L_i L_i^T + L_j L_j^T = C_{ij} C_{ij}^T`).
struct GpuPairMetricMap {
  int fallback_zero = 0;
  double C_inv_T[9];
  double Li_T[9];
  double Lj_T[9];
};

// =============================================================================
// 1. Parameter Upload/Download & KFAC Chunk-Averaging Helpers
// =============================================================================

template <typename T>
void upload_fp64_array(CudaContext& ctx, const double* h_src, T* d_dst, std::size_t n);

template <typename T>
void download_fp64_array(CudaContext& ctx, const T* d_src, double* h_dst, std::size_t n);

template <typename T>
void add_constant_scalar_batch(CudaContext& ctx, T delta, T* d_vec, std::size_t n);

/// Wrapper around `cuda_linear_vjp_batched` that accurately weights KFAC `(A, G)` contributions by
/// `B_c / B_total` across arbitrary walker chunk sizes.
// Fixed reduction order for LapNet FP32 orbital and backbone projections across walker chunk sizes.
template <typename T>
void lapnet_linear_jet(CudaContext& ctx,
                       ConstDeviceJetView<T> x,
                       ConstDeviceMatrixView<T> weights,
                       const T* bias,
                       DeviceJetView<T> y);

template <typename T>
void layernorm_vjp_walkers(CudaContext& ctx,
                           std::size_t B_c,
                           std::size_t ne,
                           ConstDeviceMatrixView<T> ln_in,
                           ConstDeviceMatrixView<T> dY,
                           DeviceMatrixView<T> dX_out,
                           const T* P_params,
                           std::size_t offset,
                           std::size_t scale,
                           double eps,
                           T* d_grad_params_acc,
                           DeviceMatrixView<T> spring_dO,
                           bool accumulate);

template <typename T>
void linear_vjp_chunked(CudaContext& ctx,
                        std::size_t B_c,
                        std::size_t B_total,
                        std::size_t num_tokens,
                        ConstDeviceMatrixView<T> X,
                        ConstDeviceMatrixView<T> W,
                        ConstDeviceMatrixView<T> dY,
                        DeviceMatrixView<T> dX,
                        DeviceMatrixView<T> dW,
                        T* d_db,
                        bool accumulate_params,
                        bool accumulate_dx,
                        DeviceKfacStats<T>* kfac_stats,
                        std::size_t blk_idx,
                        bool has_bias,
                        DeviceMatrixView<T> spring_dO,
                        std::size_t off_w,
                        std::size_t off_b,
                        const T* d_walker_weights = nullptr);

/// Accumulate exact per-walker diagonal Fisher (`(2 / B_total) * sum_b O_{b, i}^2`) and mean gradient
/// (`(1 / B_total) * sum_b O_{b, i}`) for all `Diagonal` / `ScaleShiftDiagonal` blocks in `kfac_stats`
/// directly from unit-seed `spring_O_c` (`[B_c, P]`).
template <typename T>
void accumulate_kfac_diagonals_from_spring_O(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t B_total,
                                             ConstDeviceMatrixView<T> spring_O_c,
                                             DeviceKfacStats<T>& kfac_stats);

/// Accumulate a single `[B_c, param_size]` unit-seed (or weighted when `d_walker_weights == nullptr`)
/// per-walker block sensitivity matrix into `spring_dO`, diagonal `kfac_stats[blk_idx]`, and `d_grad_params_acc`.
template <typename T>
void commit_per_walker_param_block(CudaContext& ctx,
                                   std::size_t B_c,
                                   std::size_t B_total,
                                   const T* d_per_w,
                                   std::size_t param_offset,
                                   std::size_t param_size,
                                   const T* d_walker_weights,
                                   T* d_grad_params_acc,
                                   DeviceMatrixView<T> spring_dO,
                                   DeviceKfacStats<T>* kfac_stats,
                                   std::size_t blk_idx);

// =============================================================================
// 2. GPU Raw Coordinate & Input Feature Kernels (OBC & PBC, Primal & 5-Plane Jet)
// =============================================================================

template <typename T>
void cuda_build_raw_coords_batch(CudaContext& ctx,
                                 std::size_t B_c,
                                 std::size_t nelec,
                                 std::size_t natoms,
                                 const T* d_R_b_x_3ne,
                                 const T* d_atoms_na_x_3,
                                 T* d_ae_out,
                                 T* d_r_ae_out,
                                 T* d_ee_out,
                                 T* d_r_ee_out);

template <typename T>
void cuda_eval_input_features_primal_batch(CudaContext& ctx,
                                           std::size_t B_c,
                                           const GpuFeatureParams& fp,
                                           const T* d_ae,
                                           const T* d_r_ae,
                                           const T* d_ee,
                                           const T* d_r_ee,
                                           T* d_h1_bt_out,
                                           T* d_h2_bpair_out);

template <typename T>
void cuda_append_spins_primal_batch(CudaContext& ctx,
                                    std::size_t B_c,
                                    std::size_t nelec,
                                    std::size_t d1_in,
                                    const T* d_ae_feat_bt,
                                    const T* d_spins_ne,
                                    T* d_feat_bt_out);

/// Build `(3*N_e + 2)`-plane `h1_jet_out` (`[B_c, 3*N_e + 2, N_e, d1_in]`) plus per-walker-electron
/// 5-plane (`coord_dim = 3`) local `ae_loc_5p_out` (`[B_c * N_e, 5, N_a, 3]`) and `rae_loc_5p_out`
/// (`[B_c * N_e, 5, N_a, 1]`).
template <typename T>
void cuda_build_one_electron_feature_jet_batch(CudaContext& ctx,
                                               std::size_t B_c,
                                               const GpuFeatureParams& fp,
                                               const T* d_R_b_x_3ne,
                                               const T* d_atoms_na_x_3,
                                               const T* d_metric_chol_LT,
                                               DeviceJetView<T> h1_jet_out,
                                               DeviceJetView<T> ae_loc_5p_out,
                                               DeviceJetView<T> rae_loc_5p_out);

template <typename T>
void cuda_append_spins_jet_batch(CudaContext& ctx,
                                 ConstDeviceJetView<T> ae_feat_jet,
                                 const T* d_spins_ne,
                                 DeviceJetView<T> feat_jet_out);

/// Build **5-plane (`coord_dim = 3`)** relative 2-electron feature Jet `[B_c * N_e * N_e, 5, 1, d2_in]`.
/// Populates `d_pair_maps_out` (`[B_c * N_e * N_e]`) when `d_metric_chol_LT != nullptr`.
template <typename T>
void cuda_build_two_electron_rel_feature_jet_batch(CudaContext& ctx,
                                                   std::size_t B_c,
                                                   const GpuFeatureParams& fp,
                                                   const T* d_R_b_x_3ne,
                                                   const T* d_metric_chol_LT,
                                                   DeviceJetView<T> ee_rel_5p_out,
                                                   GpuPairMetricMap* d_pair_maps_out);

/// Build full `(3*N_e + 2)`-plane 2-electron feature Jet `[B_c, 3*N_e + 2, N_e * N_e, d2_in]` (SchNet e-e path).
template <typename T>
void cuda_build_two_electron_full_feature_jet_batch(CudaContext& ctx,
                                                    std::size_t B_c,
                                                    const GpuFeatureParams& fp,
                                                    const T* d_R_b_x_3ne,
                                                    const T* d_metric_chol_LT,
                                                    DeviceJetView<T> ee_full_jet_out);

// =============================================================================
// 3. GPU Jastrow Kernels (`SimpleEE`, OBC & PBC)
// =============================================================================

template <typename T>
void cuda_eval_jastrow_primal_batch(CudaContext& ctx,
                                    std::size_t B_c,
                                    const GpuJastrowParams& jp,
                                    const T* d_params,
                                    const T* d_ee,
                                    const T* d_r_ee,
                                    T* d_j_val_out);

template <typename T>
void cuda_eval_jastrow_jet_accum_batch(CudaContext& ctx,
                                       std::size_t B_c,
                                       const GpuJastrowParams& jp,
                                       const T* d_params,
                                       const T* d_R_b_x_3ne,
                                       const T* d_metric_chol_LT,
                                       T* d_log_abs_inout,
                                       T* d_grad_r_inout,
                                       T* d_lap_r_inout);

template <typename T>
void cuda_eval_jastrow_vjp_batch(CudaContext& ctx,
                                 std::size_t B_c,
                                 const GpuJastrowParams& jp,
                                 const T* d_params,
                                 const T* d_ee,
                                 const T* d_r_ee,
                                 const T* d_upstream_dlog,
                                 T* d_grad_params_acc,
                                 DeviceMatrixView<T> spring_dO,
                                 std::size_t B_total = 0,
                                 DeviceKfacStats<T>* kfac_stats = nullptr);

// =============================================================================
// 4. GPU Envelope Kernels (Primal, Sparse 5-Plane Jet Fusion, Batched VJP + KFAC)
// =============================================================================

/// Evaluate primal envelope `[B_c * n_elec_ch, D_out]` for channel `ch_idx` (`row_offset` in `[0, N_e)`).
template <typename T>
void cuda_eval_envelope_channel_primal_batch(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t nelec_tot,
                                             std::size_t row_offset,
                                             const net::EnvelopeSpec& spec,
                                             std::size_t ch_idx,
                                             const T* d_params,
                                             const T* d_kpoints,
                                             const T* d_ae_all,
                                             const T* d_r_ae_all,
                                             DeviceMatrixView<T> env_out);

/// Sparse 5-plane local envelope Jet evaluation & in-place product fusion into `target_jet`
/// (`[B_c, 3*N_e + 2, n_elec_ch, D_out]`, where `row_offset` gives each electron's global index `i_global`).
template <typename T>
void cuda_fuse_envelope_jet_sparse_batch(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t nelec_tot,
                                         std::size_t row_offset,
                                         const net::EnvelopeSpec& spec,
                                         std::size_t ch_idx,
                                         const T* d_params,
                                         const T* d_kpoints,
                                         ConstDeviceJetView<T> ae_loc_5p_all,
                                         ConstDeviceJetView<T> rae_loc_5p_all,
                                         DeviceJetView<T> target_jet);

/// Accumulate 1st-order coordinate VJP (`d_grad_r_acc[b, 3 * (row_offset + i_loc) + 0..2] += sum_m dEnv * d(env)/dr`)
/// for envelope channel `ch_idx` using local 5-plane `ae_loc_5p_all` / `rae_loc_5p_all`.
template <typename T>
void cuda_accum_envelope_coord_vjp_batch(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t nelec_tot,
                                         std::size_t row_offset,
                                         const net::EnvelopeSpec& spec,
                                         std::size_t ch_idx,
                                         const T* d_params,
                                         const T* d_kpoints,
                                         ConstDeviceJetView<T> ae_loc_5p_all,
                                         ConstDeviceJetView<T> rae_loc_5p_all,
                                         ConstDeviceMatrixView<T> dEnv,
                                         T* d_grad_r_acc);

/// Batched reverse-mode VJP of `Y = X * env` across `B_c` walkers, accumulating `d_grad_params_acc` (`+=` if
/// `accum_params`), optional `spring_dO` (`[B_c, P]`), and optional `kfac_stats` (`QmcBlockedDense` / `RepeatedDense`).
template <typename T>
void cuda_eval_envelope_channel_vjp_batch(CudaContext& ctx,
                                          std::size_t B_c,
                                          std::size_t B_total,
                                          std::size_t nelec_tot,
                                          std::size_t row_offset,
                                          const net::EnvelopeSpec& spec,
                                          std::size_t ch_idx,
                                          const T* d_params,
                                          const T* d_kpoints,
                                          const T* d_ae_all,
                                          const T* d_r_ae_all,
                                          ConstDeviceMatrixView<T> X_pre_env,
                                          ConstDeviceMatrixView<T> dY,
                                          DeviceMatrixView<T> dX_out,
                                          T* d_grad_params_acc,
                                          DeviceMatrixView<T> spring_dO,
                                          DeviceKfacStats<T>* kfac_stats,
                                          const T* d_walker_weights = nullptr);

// =============================================================================
// 5. Shared GPU Orbital Head + Warp-Slater + Orbital-MSE Pretraining Pipelines
// =============================================================================

template <typename T>
void cuda_eval_orbitals_and_slater_primal_batch(CudaContext& ctx,
                                                std::size_t B_c,
                                                const net::OrbitalDetSpec& orb_spec,
                                                const net::EnvelopeSpec& env_spec,
                                                const net::JastrowSpec& jas_spec,
                                                const T* d_params,
                                                const T* d_kpoints,
                                                double state0_scale,
                                                ConstDeviceMatrixView<T> h_to_orb_bt,
                                                const T* d_ae,
                                                const T* d_r_ae,
                                                const T* d_ee,
                                                const T* d_r_ee,
                                                T* d_sign_out,
                                                T* d_log_abs_out,
                                                std::size_t state_idx = 0);

template <typename T>
void cuda_eval_orbitals_and_slater_jet_batch(CudaContext& ctx,
                                             std::size_t B_c,
                                             const net::OrbitalDetSpec& orb_spec,
                                             const net::EnvelopeSpec& env_spec,
                                             const net::JastrowSpec& jas_spec,
                                             const T* d_params,
                                             const T* d_kpoints,
                                             double state0_scale,
                                             DeviceJetView<T> h_to_orb_jet,
                                             ConstDeviceJetView<T> ae_loc_5p,
                                             ConstDeviceJetView<T> rae_loc_5p,
                                             const T* d_R_b_x_3ne,
                                             const T* d_metric_chol_LT,
                                             T* d_sign_out,
                                             T* d_log_abs_out,
                                             T* d_grad_r_out,
                                             T* d_lap_r_out,
                                             std::size_t state_idx = 0,
                                             bool plane_gemm = false);

/// Evaluate orbital heads + Warp-Slater + Jastrow VJP for `state_idx` down to `dh_to_orb_out` (`[B_c * N_e,
/// d_orb_in]`), accumulating `orbital`, `envelope`, and `jastrow` parameter gradients (`+=` into `d_grad_params_acc`),
/// `spring_dO` (`[B_c, P]`), and `kfac_stats`!
template <typename T>
void cuda_eval_orbitals_and_slater_vjp_batch(CudaContext& ctx,
                                             std::size_t B_c,
                                             std::size_t B_total,
                                             const net::OrbitalDetSpec& orb_spec,
                                             const net::EnvelopeSpec& env_spec,
                                             const net::JastrowSpec& jas_spec,
                                             const T* d_params,
                                             const T* d_kpoints,
                                             double state0_scale,
                                             ConstDeviceMatrixView<T> h_to_orb_bt,
                                             const T* d_ae,
                                             const T* d_r_ae,
                                             const T* d_ee,
                                             const T* d_r_ee,
                                             const T* d_upstream_dlog,
                                             DeviceMatrixView<T> dh_to_orb_out,
                                             T* d_grad_params_acc,
                                             DeviceMatrixView<T> spring_dO,
                                             DeviceKfacStats<T>* kfac_stats,
                                             T* d_sign_out,
                                             T* d_log_abs_out,
                                             std::size_t state_idx = 0,
                                             const T* d_walker_weights = nullptr);

/// Evaluate batched HF orbital-MSE loss + VJP down to `dh_to_orb_out` (`[B_c * N_e, d_orb_in]`),
/// accumulating `orbital`, `envelope`, and `jastrow` parameter gradients (`+=` into `d_grad_params_acc`),
/// and returning this chunk's contribution to total MSE loss (`sum_{b in chunk} loss_b`, already normalized by
/// `B_total`).
template <typename T>
double cuda_eval_orbitals_mse_vjp_batch(CudaContext& ctx,
                                        std::size_t B_c,
                                        std::size_t B_total,
                                        const net::OrbitalDetSpec& orb_spec,
                                        const net::EnvelopeSpec& env_spec,
                                        const net::JastrowSpec& jas_spec,
                                        const T* d_params,
                                        const T* d_kpoints,
                                        ConstDeviceMatrixView<T> h_to_orb_bt,
                                        const T* d_ae,
                                        const T* d_r_ae,
                                        const T* d_ee,
                                        const T* d_r_ee,
                                        const T* d_target_alpha_c,
                                        const T* d_target_beta_c,
                                        DeviceMatrixView<T> dh_to_orb_out,
                                        T* d_grad_params_acc);

}  // namespace ferminet::cuda::detail
