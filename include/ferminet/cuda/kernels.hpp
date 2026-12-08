#pragma once

#include <cstddef>
#include <cstdint>

#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda {

// =============================================================================
// 1. Stateless Philox4x32-10 GPU Random Number Generation (`float` & `double`)
// =============================================================================

/// Fill `d_out[0..n-1]` with deterministic uniform variates in `(0, 1)`.
template <typename T>
void cuda_rng_uniform(CudaContext& ctx,
                      T* d_out,
                      std::size_t n,
                      std::uint64_t seed,
                      std::uint64_t step,
                      std::uint64_t subsequence = 0);

/// Fill `d_out[0..n-1]` with deterministic normal variates `N(mean, stddev^2)`.
template <typename T>
void cuda_rng_normal(CudaContext& ctx,
                     T* d_out,
                     std::size_t n,
                     std::uint64_t seed,
                     std::uint64_t step,
                     std::uint64_t subsequence = 0,
                     T mean = T(0),
                     T stddev = T(1));

// =============================================================================
// 2. Walker-Batched Coordinate Seeding & Structural Jet Kernels (`[B, D+2, T, C]`)
// =============================================================================

/// Initialize `out` (`[B, D + 2, T_tok, C]` with `T_tok * C == D`) from walker coordinates
/// `d_positions_b_x_d` (`[B, D]`):
///   - When `d_metric_chol_LT == nullptr`: Euclidean identity Jacobian (`grad[b, d][d] = 1`).
///   - When `d_metric_chol_LT != nullptr`: per-walker per-electron `3 x 3` Cholesky blocks
///     `[B, N_e, 9]` (`r_i + L_i * y_i`) for 1-pass Pseudo-Hamiltonian / GenECP kinetic energy!
template <typename T>
void cuda_seed_coordinates_jet(CudaContext& ctx,
                               const T* d_positions_b_x_d,
                               DeviceJetView<T> out,
                               const T* d_metric_chol_LT_b_x_ne_x_9 = nullptr);

template <typename T>
void cuda_copy_jet(CudaContext& ctx, ConstDeviceJetView<T> src, DeviceJetView<T> dst);

/// `out = a + b` (`out` may alias `a` or `b`).
template <typename T>
void cuda_add_jet(CudaContext& ctx,
                  ConstDeviceJetView<T> a,
                  ConstDeviceJetView<T> b,
                  DeviceJetView<T> out);

/// `y += alpha * x` (residual connection).
template <typename T>
void cuda_axpy_jet(CudaContext& ctx, T alpha, ConstDeviceJetView<T> x, DeviceJetView<T> y);

/// `x *= alpha`
template <typename T>
void cuda_scale_jet(CudaContext& ctx, T alpha, DeviceJetView<T> x);

/// Add constant `d_bias[0..C-1]` to plane `0` (`val`) across all `B * T_tok` rows (`grad`/`lap` unchanged).
template <typename T>
void cuda_add_bias_jet(CudaContext& ctx, const T* d_bias, DeviceJetView<T> x);

// =============================================================================
// 3. Single-GEMM Linear Layer Jet & Batched Bilinear Matmul Jet (`float` & `double`)
// =============================================================================

/// Exact walker-batched Forward-Laplacian of `Y = X * W + b`:
/// `in` (`[B, D+2, T_tok, C_in]`) x `W` (`[C_in, C_out]`) -> `out` (`[B, D+2, T_tok, C_out]`).
/// Executes across ALL `B` walkers & `T_tok` tokens in ONE SINGLE `cublasSgemm`/`cublasDgemm`!
template <typename T>
void cuda_linear_jet(CudaContext& ctx,
                     ConstDeviceJetView<T> in,
                     ConstDeviceMatrixView<T> W,
                     const T* d_bias,
                     DeviceJetView<T> out);

/// Zero-copy walker-strided Forward-Laplacian of `Y[b] = X[b] * W + bias`:
/// Executes all `B = in.batch_size()` walkers in ONE `cublas<S|D>gemmStridedBatched` launch with
/// `strideW = 0` (`[planes * T_tok, C_in] x [C_in, C_out]` per walker), keeping per-walker `(M, N, K)`
/// reduction shapes fixed regardless of chunk size `B` and 100% compatible with CUDA Stream Capture.
template <typename T>
void cuda_linear_jet_strided_walkers(CudaContext& ctx,
                                     ConstDeviceJetView<T> in,
                                     ConstDeviceMatrixView<T> W,
                                     const T* d_bias,
                                     DeviceJetView<T> out);

/// Exact O(1)-launch strided-batched Forward-Laplacian of `C[b] = alpha * A[b] * op(B[b])`
/// across `B_eff = A.batch_size()` independent matrix-jet pairs (`A`: `[B_eff, D+2, M, K]`,
/// `B`: `[B_eff, D+2, K, N]` or `[B_eff, D+2, N, K]` when `trans_b == kTrans`,
/// `C`: `[B_eff, D+2, M, N]`).
template <typename T>
void cuda_matmul_jet_batched(CudaContext& ctx,
                             ConstDeviceJetView<T> A,
                             ConstDeviceJetView<T> B,
                             blas::Transpose trans_b,
                             T alpha,
                             DeviceJetView<T> C);

/// Batched Linear Reverse-Mode VJP with optional single-pass KFAC `(A, G)` accumulation AND
/// optional VRAM-resident GPU P-SPRING per-walker Jacobian `spring_dO` (`[B, P]`)!
template <typename T>
void cuda_linear_vjp_batched(CudaContext& ctx,
                             ConstDeviceMatrixView<T> X_bt_x_cin,
                             std::size_t batch_walkers,
                             std::size_t num_tokens,
                             ConstDeviceMatrixView<T> W,
                             ConstDeviceMatrixView<T> dY_bt_x_cout,
                             DeviceMatrixView<T> dX_bt_x_cin,
                             DeviceMatrixView<T> dW,
                             T* d_db = nullptr,
                             bool accumulate_params = true,
                             bool accumulate_dx = false,
                             DeviceMatrixView<T> kfac_A = {},
                             DeviceMatrixView<T> kfac_G = {},
                             bool kfac_has_bias = false,
                             DeviceMatrixView<T> spring_dO = {},
                             std::size_t spring_w_offset = 0,
                             bool spring_has_bias = false,
                             std::size_t spring_b_offset = 0,
                             T kfac_scale = T(1),
                             const T* d_walker_weights = nullptr);

// =============================================================================
// 4. Register-Fused Elementwise Nonlinearity Jet & VJP Kernels (`float` & `double`)
// =============================================================================

template <typename T>
void cuda_tanh_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out);
template <typename T>
void cuda_tanh_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n,
                   bool accumulate_dx = false);
template <typename T>
void cuda_tanh_vjp_from_output(CudaContext& ctx, const T* d_y, const T* d_dy, T* d_dx,
                               std::size_t n, bool accumulate_dx = false);

template <typename T>
void cuda_silu_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out);
template <typename T>
void cuda_silu_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n,
                   bool accumulate_dx = false);

template <typename T>
void cuda_gelu_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out);
template <typename T>
void cuda_gelu_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n,
                   bool accumulate_dx = false);

template <typename T>
void cuda_softplus_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out);
template <typename T>
void cuda_softplus_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n,
                       bool accumulate_dx = false);

template <typename T>
void cuda_exp_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out);
template <typename T>
void cuda_exp_vjp(CudaContext& ctx, const T* d_x, const T* d_dy, T* d_dx, std::size_t n,
                  bool accumulate_dx = false);

template <typename T>
void cuda_mul_jet(CudaContext& ctx,
                  ConstDeviceJetView<T> a,
                  ConstDeviceJetView<T> b,
                  DeviceJetView<T> out);
template <typename T>
void cuda_mul_vjp(CudaContext& ctx,
                  const T* d_a,
                  const T* d_b,
                  const T* d_dout,
                  T* d_da,
                  T* d_db,
                  std::size_t n,
                  bool accumulate = false);

// =============================================================================
// 5. Warp-Reduced LayerNorm, Softmax & Multi-Head Self-Attention (Psiformer)
// =============================================================================

template <typename T>
void cuda_layernorm_jet(CudaContext& ctx,
                        ConstDeviceJetView<T> in,
                        const T* d_gamma,
                        const T* d_beta,
                        double eps,
                        DeviceJetView<T> out);

template <typename T>
void cuda_layernorm_vjp(CudaContext& ctx,
                        ConstDeviceMatrixView<T> X_rows_x_c,
                        const T* d_gamma,
                        double eps,
                        ConstDeviceMatrixView<T> dY_rows_x_c,
                        DeviceMatrixView<T> dX_rows_x_c,
                        T* d_dgamma = nullptr,
                        T* d_dbeta = nullptr,
                        bool accumulate_params = true,
                        bool accumulate_dx = false);

template <typename T>
void cuda_rmsnorm_jet(CudaContext& ctx,
                      ConstDeviceJetView<T> in,
                      const T* d_gamma,
                      double eps,
                      DeviceJetView<T> out);

template <typename T>
void cuda_rmsnorm_vjp(CudaContext& ctx,
                      ConstDeviceMatrixView<T> X_rows_x_c,
                      const T* d_gamma,
                      double eps,
                      ConstDeviceMatrixView<T> dY_rows_x_c,
                      DeviceMatrixView<T> dX_rows_x_c,
                      T* d_dgamma = nullptr,
                      bool accumulate_params = true,
                      bool accumulate_dx = false);

template <typename T>
void cuda_softmax_jet(CudaContext& ctx, ConstDeviceJetView<T> in, DeviceJetView<T> out);

template <typename T>
void cuda_softmax_vjp(CudaContext& ctx,
                      ConstDeviceMatrixView<T> S_rows_x_k,
                      ConstDeviceMatrixView<T> dP_rows_x_k,
                      DeviceMatrixView<T> dS_rows_x_k,
                      bool accumulate_ds = false);

/// Walker-batched Multi-Head Self/Cross Attention Forward-Laplacian (`make_multi_head_attention`):
/// `query`, `key`, `value` have shape `[B, D+2, T, C_in]`; `out` has shape `[B, D+2, T_q, C_out]`.
template <typename T>
void cuda_attention_jet(CudaContext& ctx,
                        ConstDeviceJetView<T> query,
                        ConstDeviceJetView<T> key,
                        ConstDeviceJetView<T> value,
                        ConstDeviceMatrixView<T> W_q,
                        ConstDeviceMatrixView<T> W_k,
                        ConstDeviceMatrixView<T> W_v,
                        ConstDeviceMatrixView<T> W_out,
                        std::size_t num_heads,
                        std::size_t head_dim,
                        DeviceJetView<T> out);

/// Add the projected self-attention output to the residual, which may alias input.
template <typename T>
void cuda_self_attention_add_jet(CudaContext& ctx,
                                 ConstDeviceJetView<T> input,
                                 ConstDeviceMatrixView<T> W_q,
                                 ConstDeviceMatrixView<T> W_k,
                                 ConstDeviceMatrixView<T> W_v,
                                 ConstDeviceMatrixView<T> W_out,
                                 std::size_t num_heads, std::size_t head_dim, DeviceJetView<T> out);

/// Walker-batched Multi-Head Attention Reverse-Mode VJP (`[B * T, C]`), safely supporting
/// aliased self-attention `d_query == d_key == d_value == dX`!
template <typename T>
void cuda_attention_vjp(CudaContext& ctx,
                        ConstDeviceMatrixView<T> query_bt_x_c,
                        ConstDeviceMatrixView<T> key_bt_x_c,
                        ConstDeviceMatrixView<T> value_bt_x_c,
                        std::size_t batch_walkers,
                        std::size_t t_q,
                        std::size_t t_kv,
                        ConstDeviceMatrixView<T> W_q,
                        ConstDeviceMatrixView<T> W_k,
                        ConstDeviceMatrixView<T> W_v,
                        ConstDeviceMatrixView<T> W_out,
                        ConstDeviceMatrixView<T> dOut_bt_x_cout,
                        std::size_t num_heads,
                        std::size_t head_dim,
                        DeviceMatrixView<T> d_query,
                        DeviceMatrixView<T> d_key,
                        DeviceMatrixView<T> d_value,
                        DeviceMatrixView<T> dW_q,
                        DeviceMatrixView<T> dW_k,
                        DeviceMatrixView<T> dW_v,
                        DeviceMatrixView<T> dW_out,
                        bool accumulate_params = true,
                        bool accumulate_dx = false);

// =============================================================================
// 6. Warp-Fused FP64-Promoted Slater `slogdet` + `logdet_matmul` Jet & VJP (`N = 1..32`)
//    & Batched Sherman-Morrison Single-Electron Rank-1 Kernels
// =============================================================================

/// Combine independently evaluated determinant jets in walker-major order.
template <typename T>
void cuda_combine_slater_matrices(CudaContext& ctx, std::size_t walkers, std::size_t determinants,
                                  std::size_t dims, const double* signs, const double* logs,
                                  const double* grads, const double* laps, T* sign, T* log,
                                  T* grad, T* lap);

/// Per-matrix FP64-promoted warp-fused Gauss-Jordan LU + inverse + Forward-Laplacian kernel
/// across `M_mats` orbital matrices (`A_mats` has `batch_size = M_mats`, `num_tokens = 1`,
/// `channels = N * N`, `1 <= N <= 32`):
/// Writes FP64 `d_signs[M_mats]`, `d_logabs[M_mats]`, optional `d_grads[M_mats * D]`,
/// optional `d_laps[M_mats]`, and optional `d_A_inv_T[M_mats * N * N]` (`(A^{-1})^T` in row-major).
template <typename T>
void cuda_slater_per_matrix_fp64(CudaContext& ctx,
                                 ConstDeviceJetView<T> A_mats,
                                 std::size_t N,
                                 double* d_signs_out,
                                 double* d_logabs_out,
                                 double* d_grads_out,
                                 double* d_laps_out,
                                 double* d_A_inv_T_out);

/// Full walker-batched multi-determinant Slater Forward-Laplacian + VJP (`1 <= N <= 32`):
///   - `A_jet` has shape `[B, D + 2, K_det, N * N]` (`num_tokens == K_det`, `channels == N * N`).
///   - Internal pivot/logdet/inverse/logsumexp runs in strict **IEEE FP64** even when `T = float`!
///   - Optional `d_det_weights` (`[K_det]`; `nullptr` -> uniform `1.0`).
///   - Optional `d_upstream_dlog` (`[B]`; `nullptr` -> unit seed `1.0` per walker).
///   - Outputs `d_sign_out[B]`, `d_logabs_out[B]`, optional `d_grad_out[B * D]`,
///     optional `d_lap_out[B]`, and optional reverse sensitivity `d_A_bar_out[B * K_det * N * N]`
///     (`= upstream[b] * alpha[b, k] * A[b, k]^{-T}`)!
template <typename T>
void cuda_slater_slogdet_jet_vjp(CudaContext& ctx,
                                 ConstDeviceJetView<T> A_jet,
                                 std::size_t N,
                                 const T* d_det_weights,
                                 const T* d_upstream_dlog,
                                 T* d_sign_out,
                                 T* d_logabs_out,
                                 T* d_grad_out,
                                 T* d_lap_out,
                                 T* d_A_bar_out = nullptr);

/// Spin-factored (`full_det = false`) multi-determinant Slater Forward-Laplacian + VJP (`0 <= N_a, N_b <= 32`):
/// Combines `A_alpha_jet` (`[B, D+2, K_det, N_a * N_a]`) and `A_beta_jet` (`[B, D+2, K_det, N_b * N_b]`).
template <typename T>
void cuda_slater_spin_block_slogdet_jet_vjp(CudaContext& ctx,
                                            ConstDeviceJetView<T> A_alpha_jet,
                                            std::size_t N_alpha,
                                            ConstDeviceJetView<T> A_beta_jet,
                                            std::size_t N_beta,
                                            const T* d_det_weights,
                                            const T* d_upstream_dlog,
                                            T* d_sign_out,
                                            T* d_logabs_out,
                                            T* d_grad_out,
                                            T* d_lap_out,
                                            T* d_A_alpha_bar_out = nullptr,
                                            T* d_A_beta_bar_out = nullptr);

/// Batched Sherman-Morrison single-electron row-replacement determinant ratio (`O(N)` per item, FP64 dot):
/// For item `m in [0, num_items)`, uses `A_inv` number `inv_idx` (`d_inv_indices == nullptr ? m : d_inv_indices[m]`),
/// replaces row `d_row_indices[m]` with `d_new_rows + m * N`, and writes `det(A') / det(A)` to `d_ratios_out[m]`.
template <typename T>
void cuda_sherman_morrison_row_ratio_batched(CudaContext& ctx,
                                             const T* d_A_inv_batch,
                                             std::size_t N,
                                             const int* d_inv_indices,
                                             const int* d_row_indices,
                                             const T* d_new_rows,
                                             std::size_t num_items,
                                             T* d_ratios_out);

/// Batched in-place Sherman-Morrison row-replacement inverse update (`O(N^2)` per matrix, FP64 internal):
/// Updates `d_A_inv_batch[b]` (`[B, N, N]`) when `d_accept_mask == nullptr || d_accept_mask[b] != 0`.
template <typename T>
void cuda_sherman_morrison_row_update_batched(CudaContext& ctx,
                                              T* d_A_inv_batch,
                                              std::size_t N,
                                              const int* d_row_indices,
                                              const T* d_new_rows,
                                              const int* d_accept_mask,
                                              std::size_t batch_size,
                                              T* d_ratios_out = nullptr);

}  // namespace ferminet::cuda
