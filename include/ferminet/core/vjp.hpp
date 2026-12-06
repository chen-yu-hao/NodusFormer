#pragma once

#include <cstddef>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/tensor.hpp"

namespace ferminet::core::vjp {

/// Optional lightweight sink invoked during `linear_vjp` to accumulate Kronecker curvature
/// statistics `(A, G)` in the SAME backward pass as parameter gradients (zero second VJP pass!).
class LinearKfacSink {
 public:
  virtual ~LinearKfacSink() = default;

  /// Called with layer activation `X` (`[T, C_in]`) and unit-seed output sensitivity `dY` (`[T, C_out]`).
  virtual void on_linear_layer(std::size_t block_idx,
                               ConstMatrixView X,
                               ConstMatrixView dY,
                               bool has_bias) = 0;
};

/// MKL-accelerated helper accumulating exact `fisher_exact` (`variance = 0.5`) Kronecker factors
/// for a single walker's `[T, C_in] -> [T, C_out]` linear layer (`spec_opt_train.md` §4.3):
///   - `A_acc += scale_a * (X_tilde^T * X_tilde) / T`        (default `scale_a = 1.0`, factor 1 on A)
///   - `G_acc += scale_g * (dY_re^T * dY_re + dY_im^T * dY_im) / T` (default `scale_g = 2.0`, factor 2 on G)
/// where `X_tilde = [X, 1]` (`[T, C_in + 1]`) if `has_bias == true`, else `X` (`[T, C_in]`).
void accumulate_kronecker_stats(ConstMatrixView X,
                                bool has_bias,
                                ConstMatrixView dY_re,
                                ConstMatrixView dY_im,
                                MatrixView<double> A_acc,
                                MatrixView<double> G_acc,
                                double scale_a = 1.0,
                                double scale_g = 2.0) noexcept;

// -----------------------------------------------------------------------------
// Reverse-Mode VJP Primitives (all verified < 1e-10 vs central finite differences)
// -----------------------------------------------------------------------------

/// Reverse-mode VJP of `Y = X * W + 1_T * b^T` (`X`: `[T, C_in]`, `W`: `[C_in, C_out]`, `dY`: `[T, C_out]`):
///   - If `!dX.empty()`: writes `dX = dY * W^T` (or `dX += dY * W^T` if `accumulate_dx == true`).
///   - If `!dW.empty()`: accumulates `dW += X^T * dY` (or overwrites if `accumulate_params == false`).
///   - If `db != nullptr`: accumulates `db[c] += sum_t dY(t, c)` (or overwrites if `accumulate_params == false`).
///   - If `kfac_sink != nullptr`: notifies `kfac_sink->on_linear_layer(kfac_block_idx, X, dY, db != nullptr)`.
void linear_vjp(ConstMatrixView X,
                ConstMatrixView W,
                ConstMatrixView dY,
                MatrixView<double> dX,
                MatrixView<double> dW,
                double* db = nullptr,
                bool accumulate_params = true,
                bool accumulate_dx = false,
                LinearKfacSink* kfac_sink = nullptr,
                std::size_t kfac_block_idx = 0) noexcept;

/// Reverse-mode VJP of `y = tanh(x)`: `dx[i] = dy[i] * (1 - tanh(x[i])^2)` (`dx` may alias `dy`).
void tanh_vjp(const double* x, const double* dy, double* dx, std::size_t n,
              bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `y = tanh(x)` using cached forward output `y = tanh(x)` (`dx` may alias `dy`).
void tanh_vjp_from_output(const double* y, const double* dy, double* dx, std::size_t n,
                          bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `y = x / (1 + exp(-x))` (`dx` may alias `dy`).
void silu_vjp(const double* x, const double* dy, double* dx, std::size_t n,
              bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `y = 0.5 * x * (1 + erf(x / sqrt(2)))` (`dx` may alias `dy`).
void gelu_vjp(const double* x, const double* dy, double* dx, std::size_t n,
              bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `y = log(1 + exp(x))` (`dx` may alias `dy`).
void softplus_vjp(const double* x, const double* dy, double* dx, std::size_t n,
                  bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `y = exp(x)` (`dx` may alias `dy`).
void exp_vjp(const double* x, const double* dy, double* dx, std::size_t n,
             bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `Y = LayerNorm(X; gamma, beta, eps)` across each row of `[T, C]`:
///   - Computes `dX` (`[T, C]`, `dX` may alias `dY` when `accumulate_dx == false`).
///   - Optionally accumulates `dgamma[0..C-1]` and `dbeta[0..C-1]` (`gamma` may be `nullptr` -> `1`).
void layernorm_vjp(ConstMatrixView X,
                   const double* gamma,
                   double eps,
                   ConstMatrixView dY,
                   MatrixView<double> dX,
                   double* dgamma = nullptr,
                   double* dbeta = nullptr,
                   bool accumulate_params = true,
                   bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of `Y = RMSNorm(X; gamma, eps)` across each row of `[T, C]`.
void rmsnorm_vjp(ConstMatrixView X,
                 const double* gamma,
                 double eps,
                 ConstMatrixView dY,
                 MatrixView<double> dX,
                 double* dgamma = nullptr,
                 bool accumulate_params = true,
                 bool accumulate_dx = false) noexcept;

/// Reverse-mode VJP of row-wise `P = softmax(S)` on `[T, K]` from primal logits `S`.
void softmax_vjp(ConstMatrixView S,
                 ConstMatrixView dP,
                 MatrixView<double> dS,
                 bool accumulate_ds = false) noexcept;

/// Reverse-mode VJP of row-wise `P = softmax(S)` on `[T, K]` using cached probabilities `P`.
void softmax_vjp_from_probs(ConstMatrixView P,
                            ConstMatrixView dP,
                            MatrixView<double> dS,
                            bool accumulate_ds = false) noexcept;

/// Reverse-mode VJP of Multi-Head Scaled Dot-Product Attention on projected `Q, K, V`
/// (`Q`: `[T_q, H*d_h]`, `K, V`: `[T_kv, H*d_h]`, `dOut`: `[T_q, H*d_h]`).
void scaled_dot_product_attention_vjp(ConstMatrixView Q,
                                      ConstMatrixView K,
                                      ConstMatrixView V,
                                      ConstMatrixView dOut,
                                      std::size_t num_heads,
                                      std::size_t head_dim,
                                      MatrixView<double> dQ,
                                      MatrixView<double> dK,
                                      MatrixView<double> dV,
                                      Arena* scratch = nullptr,
                                      double scale = 0.0,
                                      bool accumulate_dqkv = false);

/// Reverse-mode VJP of full Psiformer Multi-Head Attention (`make_multi_head_attention`):
/// Supports self-attention aliasing (`d_query`, `d_key`, `d_value` may all point to the SAME `dX`
/// matrix — contributions `dQ * W_q^T + dK * W_k^T + dV * W_v^T` are summed safely!).
void attention_vjp(ConstMatrixView query,
                   ConstMatrixView key,
                   ConstMatrixView value,
                   ConstMatrixView W_q,
                   ConstMatrixView W_k,
                   ConstMatrixView W_v,
                   ConstMatrixView W_out,
                   ConstMatrixView dOut,
                   std::size_t num_heads,
                   std::size_t head_dim,
                   MatrixView<double> d_query,
                   MatrixView<double> d_key,
                   MatrixView<double> d_value,
                   MatrixView<double> dW_q,
                   MatrixView<double> dW_k,
                   MatrixView<double> dW_v,
                   MatrixView<double> dW_out,
                   Arena* scratch = nullptr,
                   bool accumulate_params = true,
                   bool accumulate_dx = false,
                   LinearKfacSink* kfac_sink = nullptr,
                   std::size_t q_block_idx = 0,
                   std::size_t k_block_idx = 0,
                   std::size_t v_block_idx = 0,
                   std::size_t out_block_idx = 0);

/// Reverse-mode VJP of `slogdet(A)`: computes `(sign, log|det A|)` and accumulates
/// `dA(i, j) += d_logabsdet * (A^{-1})_{j, i}` (node-safe: adds `0` if `A` is singular).
linalg::SlogdetResult slater_slogdet_vjp(ConstMatrixView A,
                                         double d_logabsdet,
                                         MatrixView<double> dA,
                                         Arena* scratch = nullptr,
                                         bool accumulate_da = true);

/// Reverse-mode VJP of signed `logdet_matmul` (`Psi = sum_k w_k * sign_k * exp(logdet_k)`):
/// writes per-determinant sensitivities `d_logdet_out[k] = d_log_out * alpha_k` and optional
/// `d_weights_out[k] += d_log_out * (sign_k * exp(logdet_k - max_l) / sum_c)`.
linalg::SlogdetResult logdet_matmul_vjp(const double* signs,
                                        const double* logabsdets,
                                        std::size_t num_dets,
                                        const double* weights,
                                        double d_log_out,
                                        double* d_logdet_out,
                                        double* d_weights_out = nullptr,
                                        bool accumulate_dw = true);

}  // namespace ferminet::core::vjp
