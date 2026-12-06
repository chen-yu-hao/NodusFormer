#pragma once

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <type_traits>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/tensor.hpp"

namespace ferminet::core::jet {

/// Non-owning view of a 2nd-order Forward-Laplacian Jet `(val, grad, lap)` over coordinate dim `D`.
///
/// Memory layout is contiguous row-major `[(D + 2), T, C]` (total `(D + 2) * M` scalars with `M = T * C`):
///   - Plane `0`         (`[T, C]`, length `M`): primal value `x`
///   - Planes `1 .. D`   (`[D, T, C]`, each length `M`): Jacobian `grad[d] = d x / d r_d`
///   - Plane `D + 1`     (`[T, C]`, length `M`): Laplacian `lap = sum_{d=0}^{D-1} d^2 x / d r_d^2`
///
/// Crucially, `[(D + 2), T, C]` is SIMULTANEOUSLY a contiguous `[(D + 2) * T, C]` 2D matrix with
/// row stride `C`! Thus `linear_jet(in, W, b, out)` computes `(val, grad, lap)` across ALL `T` tokens
/// in ONE SINGLE MKL `cblas_dgemm` call of shape `[(D + 2) * T, C_in] x [C_in, C_out]`, while
/// elementwise nonlinearities stream linearly across `M = T * C` elements with AVX-512!
template <typename T = double>
class JetView {
 public:
  using value_type = T;

  constexpr JetView() noexcept = default;

  /// Construct a 1D feature-vector JetView (`num_tokens = 1, dim = M`).
  constexpr JetView(T* data, std::size_t coord_dim, std::size_t feat_dim) noexcept
      : data_(data), coord_dim_(coord_dim), num_tokens_(1), channels_(feat_dim) {}

  /// Construct a token-batched 2D JetView (`[T_tokens, C_channels]`, flat size `M = T * C`).
  constexpr JetView(T* data,
                    std::size_t coord_dim,
                    std::size_t num_tokens,
                    std::size_t channels) noexcept
      : data_(data), coord_dim_(coord_dim), num_tokens_(num_tokens), channels_(channels) {}

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  constexpr operator JetView<const U>() const noexcept {
    return JetView<const U>(data_, coord_dim_, num_tokens_, channels_);
  }

  constexpr T* data() const noexcept { return data_; }
  constexpr std::size_t coord_dim() const noexcept { return coord_dim_; }   ///< `D = 3 * N_e`
  constexpr std::size_t num_planes() const noexcept { return coord_dim_ + 2; }
  constexpr std::size_t num_tokens() const noexcept { return num_tokens_; } ///< `T`
  constexpr std::size_t channels() const noexcept { return channels_; }     ///< `C`
  constexpr std::size_t flat_dim() const noexcept { return num_tokens_ * channels_; } ///< `M = T*C`
  constexpr std::size_t total_size() const noexcept { return (coord_dim_ + 2) * flat_dim(); }
  constexpr bool empty() const noexcept { return flat_dim() == 0; }

  /// Reinterpret token/channel factoring `(T, C) -> (new_T, new_C)` with zero copy (`new_T*new_C == M`).
  constexpr JetView reshape_tokens(std::size_t new_tokens, std::size_t new_channels) const noexcept {
    assert(new_tokens * new_channels == flat_dim());
    return JetView(data_, coord_dim_, new_tokens, new_channels);
  }

  // Flat pointer accessors (`[0 .. M-1]`):
  constexpr T* val_ptr() const noexcept { return data_; }
  constexpr T* grad_ptr(std::size_t d) const noexcept {
    assert(d < coord_dim_);
    return data_ + (1 + d) * flat_dim();
  }
  constexpr T* all_grads_ptr() const noexcept { return data_ + flat_dim(); }
  constexpr T* lap_ptr() const noexcept { return data_ + (coord_dim_ + 1) * flat_dim(); }

  // Structured MatrixView accessors:
  constexpr MatrixView<T> val_matrix() const noexcept {
    return MatrixView<T>(val_ptr(), num_tokens_, channels_, channels_);
  }
  constexpr MatrixView<T> grad_matrix(std::size_t d) const noexcept {
    return MatrixView<T>(grad_ptr(d), num_tokens_, channels_, channels_);
  }
  /// Full `[D, M]` Jacobian matrix (`row d = d x / d r_d`).
  constexpr MatrixView<T> jacobian_dm() const noexcept {
    return MatrixView<T>(all_grads_ptr(), coord_dim_, flat_dim(), flat_dim());
  }
  constexpr MatrixView<T> lap_matrix() const noexcept {
    return MatrixView<T>(lap_ptr(), num_tokens_, channels_, channels_);
  }
  /// Stacked `[(D + 2) * T, C]` matrix for single-GEMM `linear_jet`.
  constexpr MatrixView<T> stacked_token_matrix() const noexcept {
    return MatrixView<T>(data_, (coord_dim_ + 2) * num_tokens_, channels_, channels_);
  }
  /// Stacked `[(D + 2), M]` matrix.
  constexpr MatrixView<T> stacked_flat_matrix() const noexcept {
    return MatrixView<T>(data_, coord_dim_ + 2, flat_dim(), flat_dim());
  }

  template <typename U = T, typename = std::enable_if_t<!std::is_const_v<U>>>
  void set_zero() const noexcept {
    if (total_size() > 0) {
      std::memset(data_, 0, total_size() * sizeof(U));
    }
  }

 private:
  T* data_ = nullptr;
  std::size_t coord_dim_ = 0;
  std::size_t num_tokens_ = 0;
  std::size_t channels_ = 0;
};

using ConstJetView = JetView<const double>;

/// Owning 64-byte aligned Forward-Laplacian `Jet` container.
template <typename T = double>
class Jet {
 public:
  Jet() noexcept = default;

  /// Allocate a 1D feature-vector Jet of shape `(D + 2, 1, M)`.
  Jet(std::size_t coord_dim, std::size_t feat_dim, bool zero_init = true) {
    resize(coord_dim, 1, feat_dim, zero_init);
  }

  /// Allocate a token-batched Jet of shape `(D + 2, T_tokens, C_channels)`.
  Jet(std::size_t coord_dim,
      std::size_t num_tokens,
      std::size_t channels,
      bool zero_init = true) {
    resize(coord_dim, num_tokens, channels, zero_init);
  }

  void resize(std::size_t coord_dim, std::size_t feat_dim, bool zero_init = true) {
    resize(coord_dim, 1, feat_dim, zero_init);
  }

  void resize(std::size_t coord_dim,
              std::size_t num_tokens,
              std::size_t channels,
              bool zero_init = true) {
    coord_dim_ = coord_dim;
    num_tokens_ = num_tokens;
    channels_ = channels;
    storage_.resize({coord_dim + 2, num_tokens, channels}, zero_init);
  }

  std::size_t coord_dim() const noexcept { return coord_dim_; }
  std::size_t num_tokens() const noexcept { return num_tokens_; }
  std::size_t channels() const noexcept { return channels_; }
  std::size_t flat_dim() const noexcept { return num_tokens_ * channels_; }

  T* data() noexcept { return storage_.data(); }
  const T* data() const noexcept { return storage_.data(); }

  T* val_ptr() noexcept { return view().val_ptr(); }
  const T* val_ptr() const noexcept { return view().val_ptr(); }

  T* grad_ptr(std::size_t d) noexcept { return view().grad_ptr(d); }
  const T* grad_ptr(std::size_t d) const noexcept { return view().grad_ptr(d); }

  T* lap_ptr() noexcept { return view().lap_ptr(); }
  const T* lap_ptr() const noexcept { return view().lap_ptr(); }

  MatrixView<T> val_matrix() noexcept { return view().val_matrix(); }
  MatrixView<const T> val_matrix() const noexcept { return view().val_matrix(); }

  MatrixView<T> grad_matrix(std::size_t d) noexcept { return view().grad_matrix(d); }
  MatrixView<const T> grad_matrix(std::size_t d) const noexcept { return view().grad_matrix(d); }

  MatrixView<T> lap_matrix() noexcept { return view().lap_matrix(); }
  MatrixView<const T> lap_matrix() const noexcept { return view().lap_matrix(); }

  void set_zero() noexcept { storage_.set_zero(); }

  JetView<T> view() noexcept {
    return JetView<T>(storage_.data(), coord_dim_, num_tokens_, channels_);
  }
  JetView<const T> view() const noexcept {
    return JetView<const T>(storage_.data(), coord_dim_, num_tokens_, channels_);
  }

  operator JetView<T>() noexcept { return view(); }
  operator JetView<const T>() const noexcept { return view(); }

 private:
  std::size_t coord_dim_ = 0;
  std::size_t num_tokens_ = 0;
  std::size_t channels_ = 0;
  Tensor<T> storage_;
};

/// Zero-allocation Arena factory for `JetView<T>`.
template <typename T = double>
inline JetView<T> make_arena_jet(Arena& arena,
                                 std::size_t coord_dim,
                                 std::size_t num_tokens,
                                 std::size_t channels,
                                 bool zero_init = false) {
  const std::size_t total = (coord_dim + 2) * num_tokens * channels;
  T* ptr = zero_init ? arena.alloc_zero<T>(total) : arena.alloc<T>(total);
  return JetView<T>(ptr, coord_dim, num_tokens, channels);
}

template <typename T = double>
inline JetView<T> make_arena_jet(Arena& arena,
                                 std::size_t coord_dim,
                                 std::size_t feat_dim,
                                 bool zero_init = false) {
  return make_arena_jet<T>(arena, coord_dim, 1, feat_dim, zero_init);
}

// -----------------------------------------------------------------------------
// Coordinate Seeding & Basic Linear/Structural Jet Operations
// -----------------------------------------------------------------------------

/// Initialize `out` (`flat_dim() == D`) as identity coordinate jet: `val = r`, `grad = I_D`, `lap = 0`.
void seed_coordinates_jet(const double* r, std::size_t D, JetView<double> out) noexcept;

/// Initialize `out` (`flat_dim() == M, coord_dim() == D`) with linear tangent map `L` (`M x D`):
/// `val = r`, `grad[d][m] = L(m, d)`, `lap = 0` (enables single-pass Cholesky Pseudo-Hamiltonian!).
void seed_metric_coordinates_jet(const double* r, ConstMatrixView L, JetView<double> out) noexcept;

void copy_jet(ConstJetView src, JetView<double> dst) noexcept;

/// `out = a + b` (`out` may alias `a` or `b`).
void add_jet(ConstJetView a, ConstJetView b, JetView<double> out) noexcept;

/// `y += alpha * x` (residual skip connection).
void axpy_jet(double alpha, ConstJetView x, JetView<double> y) noexcept;

/// `x *= alpha` (scales primal, grad, and lap by constant `alpha`).
void scale_jet(double alpha, JetView<double> x) noexcept;

/// Add a constant bias `b[0..C-1]` to the primal value of each token in `x` (`grad` and `lap` unchanged).
void add_bias_jet(const double* bias, JetView<double> x) noexcept;

/// Concatenate `count` Jets `ins[k]` (`[T, C_k]`) along channel axis into `out` (`[T, sum_k C_k]`).
void concat_channels_jet(const ConstJetView* ins, std::size_t count, JetView<double> out) noexcept;

/// Mean-pool tokens `[t_begin, t_end)` of `in` (`[T, C]`) into `out` (`[1, C]`).
void mean_tokens_jet(ConstJetView in,
                     std::size_t t_begin,
                     std::size_t t_end,
                     JetView<double> out) noexcept;

/// Exact 3D Euclidean norm jet: for `vec3_in` of shape `[T, 3]`, computes `r_t = ||vec3_in[t]||_2`
/// into `norm_out` of shape `[T, 1]`.
void l2_norm_3d_jet(ConstJetView vec3_in, JetView<double> norm_out) noexcept;

// -----------------------------------------------------------------------------
// Fused Single-GEMM Linear Layer & Bilinear Matrix Multiply Jets
// -----------------------------------------------------------------------------

/// Exact Forward-Laplacian of `Y = X * W + b`:
/// `in` has shape `(D, T, C_in)`, `W` has shape `(C_in, C_out)`, optional `bias` has length `C_out`,
/// `out` has shape `(D, T, C_out)`. Executed as ONE SINGLE MKL `cblas_dgemm` call!
void linear_jet(ConstJetView in,
                ConstMatrixView W,
                const double* bias,
                JetView<double> out) noexcept;

/// Exact Forward-Laplacian of general matrix product `C = alpha * A * op(B)`:
/// `A` has tokens/channels `[M, K]`, `B` has `[K, N]` (`kNoTrans`) or `[N, K]` (`kTrans`),
/// and `C` has `[M, N]`.
void matmul_jet(ConstJetView A,
                ConstJetView B,
                linalg::Transpose trans_b,
                double alpha,
                JetView<double> C,
                Arena* scratch = nullptr);

// -----------------------------------------------------------------------------
// AVX-512 Vectorized Elementwise Nonlinearities & Binary Product
// -----------------------------------------------------------------------------

/// `y = tanh(x)` (`in` and `out` may alias).
void tanh_jet(ConstJetView in, JetView<double> out) noexcept;

/// `y = x / (1 + exp(-x))` (`in` and `out` may alias).
void silu_jet(ConstJetView in, JetView<double> out) noexcept;

/// Exact GELU `y = 0.5 * x * (1 + erf(x / sqrt(2)))` (`in` and `out` may alias).
void gelu_jet(ConstJetView in, JetView<double> out) noexcept;

/// Numerically stable `y = log(1 + exp(x))` (`in` and `out` may alias).
void softplus_jet(ConstJetView in, JetView<double> out) noexcept;

/// `y = exp(x)` (`in` and `out` may alias).
void exp_jet(ConstJetView in, JetView<double> out) noexcept;

/// `y = log(x)` for `x > 0` (`in` and `out` may alias).
void log_jet(ConstJetView in, JetView<double> out) noexcept;

/// Elementwise binary product `out = a * b`:
/// `grad(out) = grad(a)*b + a*grad(b)`, `lap(out) = lap(a)*b + a*lap(b) + 2 * <grad(a), grad(b)>`.
/// (`out` may alias `a` or `b`).
void mul_jet(ConstJetView a, ConstJetView b, JetView<double> out) noexcept;

// -----------------------------------------------------------------------------
// LayerNorm, Softmax & Multi-Head Self-Attention Forward-Laplacian (Psiformer)
// -----------------------------------------------------------------------------

/// Exact Forward-Laplacian of LayerNorm along each token's `C`-channel vector:
/// `y_{t, c} = gamma_c * (x_{t, c} - mean_t) / sqrt(var_t + eps) + beta_c`.
/// `gamma` and `beta` may be `nullptr` (defaults: `gamma = 1`, `beta = 0`).
void layernorm_jet(ConstJetView in,
                   const double* gamma,
                   const double* beta,
                   double eps,
                   JetView<double> out) noexcept;

/// Exact Forward-Laplacian of RMSNorm along each token's `C`-channel vector:
/// `y_{t, c} = gamma_c * x_{t, c} / sqrt(mean_c(x_{t, c}^2) + eps)` (`gamma` may be `nullptr` -> `1`).
void rmsnorm_jet(ConstJetView in,
                 const double* gamma,
                 double eps,
                 JetView<double> out) noexcept;

/// Exact Forward-Laplacian of row-wise Softmax along each token's `C`-channel logits (`[T, C]`).
void softmax_jet(ConstJetView in, JetView<double> out) noexcept;

/// Exact Forward-Laplacian of Multi-Head Scaled Dot-Product Attention on projected `Q, K, V`:
/// `Q` is `[T_q, num_heads * head_dim]`, `K, V` are `[T_kv, num_heads * head_dim]`,
/// `out` is `[T_q, num_heads * head_dim]`. If `scale <= 0`, uses `1 / sqrt(head_dim)`.
void scaled_dot_product_attention_jet(ConstJetView Q,
                                      ConstJetView K,
                                      ConstJetView V,
                                      std::size_t num_heads,
                                      std::size_t head_dim,
                                      JetView<double> out,
                                      Arena* scratch = nullptr,
                                      double scale = 0.0);

/// Full Psiformer Multi-Head Attention Forward-Laplacian (`make_multi_head_attention` in `psiformer.py`):
/// Projects `Q = query * W_q`, `K = key * W_k`, `V = value * W_v`, applies scaled dot-product
/// softmax attention across `num_heads` of size `head_dim`, and projects `out = attn * W_out`.
void attention_jet(ConstJetView query,
                   ConstJetView key,
                   ConstJetView value,
                   ConstMatrixView W_q,
                   ConstMatrixView W_k,
                   ConstMatrixView W_v,
                   ConstMatrixView W_out,
                   std::size_t num_heads,
                   std::size_t head_dim,
                   JetView<double> out,
                   Arena* scratch = nullptr);

// -----------------------------------------------------------------------------
// Slater Determinant (`slogdet`) & Multi-Determinant (`logdet_matmul`) Jets
// -----------------------------------------------------------------------------

struct SlaterSlogdetJetOutput {
  double sign = 0.0;
  double logabsdet = -std::numeric_limits<double>::infinity();
  double lap = 0.0;             ///< `Delta_r ln|det A|`
  Tensor<double> grad;          ///< `[D]` vector `nabla_r ln|det A|`
  Tensor<double> grad_A_bar;    ///< `[N, N]` reverse-mode VJP sensitivity `d(ln|det A|)/dA = A^{-T}`
  int info = 0;
};

/// Exact Forward-Laplacian of `ln|det A(r)|` + reverse-mode parameter sensitivity `A_bar = A^{-T}`:
///   - `d_k ln|det A|   = tr(A^{-1} d_k A)`
///   - `Delta ln|det A| = tr(A^{-1} Delta A) - sum_{k=0}^{D-1} tr(((d_k A) A^{-1})^2)`
///   - `A_bar           = A^{-T}`
/// Here `A` is `[N, N]`, `grad_A` is `[D, N, N]` contiguous, and `lap_A` is `[N, N]`.
void slater_slogdet_jet(ConstMatrixView A,
                        const double* grad_A,
                        ConstMatrixView lap_A,
                        std::size_t coord_dim,
                        SlaterSlogdetJetOutput& out,
                        Arena* scratch = nullptr);

/// Overload taking a `ConstJetView` representing an `N x N` orbital matrix (`flat_dim() == N * N`).
void slater_slogdet_jet(ConstJetView A_jet,
                        std::size_t N,
                        SlaterSlogdetJetOutput& out,
                        Arena* scratch = nullptr);

/// Combine `num_dets` signed determinant jets `Psi = sum_{k=0}^{num_dets-1} w_k * s_k * exp(l_k)`
/// in the log domain (`logdet_matmul` in `network_blocks.py`) with exact Forward-Laplacian propagation
/// AND optional reverse-mode per-determinant weights `alpha_k = d(ln|Psi|) / d(l_k)`.
/// If `weights == nullptr`, uniform weights `w_k = 1` are used.
void logdet_matmul_jet(const SlaterSlogdetJetOutput* dets,
                       std::size_t num_dets,
                       const double* weights,
                       SlaterSlogdetJetOutput& out,
                       double* alpha_vjp_out = nullptr);

}  // namespace ferminet::core::jet
