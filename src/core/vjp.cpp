#include "ferminet/core/vjp.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ferminet::core::vjp {

namespace {

inline double stable_sigmoid(double x) noexcept {
  if (x >= 0.0) {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  } else {
    const double e = std::exp(x);
    return e / (1.0 + e);
  }
}

}  // namespace

void accumulate_kronecker_stats(ConstMatrixView X,
                                bool has_bias,
                                ConstMatrixView dY_re,
                                ConstMatrixView dY_im,
                                MatrixView<double> A_acc,
                                MatrixView<double> G_acc,
                                double scale_a,
                                double scale_g) noexcept {
  const std::size_t T = X.rows();
  const std::size_t C_in = X.cols();
  const std::size_t C_out = dY_re.cols();
  if (T == 0) return;

  const std::size_t d_a = C_in + (has_bias ? 1 : 0);
  assert(dY_re.rows() == T);
  assert(A_acc.rows() == d_a && A_acc.cols() == d_a);
  assert(G_acc.rows() == C_out && G_acc.cols() == C_out);
  (void)C_out;
  (void)d_a;

  const double inv_t_a = scale_a / static_cast<double>(T);
  const double inv_t_g = scale_g / static_cast<double>(T);

  // 1. Accumulate A: upper-left [C_in, C_in] via MKL GEMM X^T * X
  MatrixView<double> A_ww = A_acc.submatrix(0, 0, C_in, C_in);
  linalg::gemm(X, X, A_ww, inv_t_a, 1.0, linalg::Transpose::kTrans, linalg::Transpose::kNoTrans);

  if (has_bias) {
    for (std::size_t t = 0; t < T; ++t) {
      const double* xr = X.row_ptr(t);
      for (std::size_t i = 0; i < C_in; ++i) {
        const double v = inv_t_a * xr[i];
        A_acc(i, C_in) += v;
        A_acc(C_in, i) += v;
      }
    }
    A_acc(C_in, C_in) += scale_a;  // (1 / T) * sum_{t=1}^T 1^2 = 1 * scale_a
  }

  // 2. Accumulate G: (2 / T) * (dY_re^T * dY_re + dY_im^T * dY_im)
  linalg::gemm(dY_re, dY_re, G_acc, inv_t_g, 1.0,
               linalg::Transpose::kTrans, linalg::Transpose::kNoTrans);
  if (!dY_im.empty()) {
    assert(dY_im.rows() == T && dY_im.cols() == C_out);
    linalg::gemm(dY_im, dY_im, G_acc, inv_t_g, 1.0,
                 linalg::Transpose::kTrans, linalg::Transpose::kNoTrans);
  }
}

void linear_vjp(ConstMatrixView X,
                ConstMatrixView W,
                ConstMatrixView dY,
                MatrixView<double> dX,
                MatrixView<double> dW,
                double* db,
                bool accumulate_params,
                bool accumulate_dx,
                LinearKfacSink* kfac_sink,
                std::size_t kfac_block_idx) noexcept {
  const std::size_t T = X.rows();
  const std::size_t C_in = X.cols();
  const std::size_t C_out = W.cols();
  assert(W.rows() == C_in);
  assert(dY.rows() == T && dY.cols() == C_out);
  (void)C_in;

  if (kfac_sink != nullptr) {
    kfac_sink->on_linear_layer(kfac_block_idx, X, dY, db != nullptr);
  }

  // Parameter gradients BEFORE dX (in case caller ever aliases, though X and dX are distinct):
  if (!dW.empty()) {
    assert(dW.rows() == W.rows() && dW.cols() == C_out);
    linalg::gemm(X, dY, dW, 1.0, accumulate_params ? 1.0 : 0.0,
                 linalg::Transpose::kTrans, linalg::Transpose::kNoTrans);
  }

  if (db != nullptr) {
    if (!accumulate_params) {
      std::memset(db, 0, C_out * sizeof(double));
    }
    for (std::size_t t = 0; t < T; ++t) {
      linalg::axpy(C_out, 1.0, dY.row_ptr(t), db);
    }
  }

  if (!dX.empty()) {
    assert(dX.rows() == T && dX.cols() == W.rows());
    linalg::gemm(dY, W, dX, 1.0, accumulate_dx ? 1.0 : 0.0,
                 linalg::Transpose::kNoTrans, linalg::Transpose::kTrans);
  }
}

void tanh_vjp(const double* x, const double* dy, double* dx, std::size_t n,
              bool accumulate_dx) noexcept {
  if (accumulate_dx) {
    for (std::size_t i = 0; i < n; ++i) {
      const double t = std::tanh(x[i]);
      dx[i] = std::fma(dy[i], 1.0 - t * t, dx[i]);
    }
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      const double t = std::tanh(x[i]);
      dx[i] = dy[i] * (1.0 - t * t);
    }
  }
}

void tanh_vjp_from_output(const double* y, const double* dy, double* dx, std::size_t n,
                          bool accumulate_dx) noexcept {
#if defined(__AVX512F__)
  const __m512d vone = _mm512_set1_pd(1.0);
  const std::size_t vec_end = n & ~std::size_t(7);
  std::size_t i = 0;
  if (accumulate_dx) {
    for (; i < vec_end; i += 8) {
      const __m512d vy = _mm512_loadu_pd(y + i);
      const __m512d vdy = _mm512_loadu_pd(dy + i);
      const __m512d vdx = _mm512_loadu_pd(dx + i);
      const __m512d vd1 = _mm512_fnmadd_pd(vy, vy, vone);
      _mm512_storeu_pd(dx + i, _mm512_fmadd_pd(vdy, vd1, vdx));
    }
    for (; i < n; ++i) {
      dx[i] = std::fma(dy[i], 1.0 - y[i] * y[i], dx[i]);
    }
  } else {
    for (; i < vec_end; i += 8) {
      const __m512d vy = _mm512_loadu_pd(y + i);
      const __m512d vdy = _mm512_loadu_pd(dy + i);
      const __m512d vd1 = _mm512_fnmadd_pd(vy, vy, vone);
      _mm512_storeu_pd(dx + i, _mm512_mul_pd(vdy, vd1));
    }
    for (; i < n; ++i) {
      dx[i] = dy[i] * (1.0 - y[i] * y[i]);
    }
  }
#else
  if (accumulate_dx) {
    for (std::size_t i = 0; i < n; ++i) dx[i] = std::fma(dy[i], 1.0 - y[i] * y[i], dx[i]);
  } else {
    for (std::size_t i = 0; i < n; ++i) dx[i] = dy[i] * (1.0 - y[i] * y[i]);
  }
#endif
}

void silu_vjp(const double* x, const double* dy, double* dx, std::size_t n,
              bool accumulate_dx) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = x[i];
    const double s = stable_sigmoid(xi);
    const double d1 = s * (1.0 + xi * (1.0 - s));
    dx[i] = accumulate_dx ? std::fma(dy[i], d1, dx[i]) : (dy[i] * d1);
  }
}

void gelu_vjp(const double* x, const double* dy, double* dx, std::size_t n,
              bool accumulate_dx) noexcept {
  constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
  constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
  for (std::size_t i = 0; i < n; ++i) {
    const double xi = x[i];
    const double cdf = 0.5 * std::erfc(-xi * kInvSqrt2);
    const double pdf = kInvSqrt2Pi * std::exp(-0.5 * xi * xi);
    const double d1 = cdf + xi * pdf;
    dx[i] = accumulate_dx ? std::fma(dy[i], d1, dx[i]) : (dy[i] * d1);
  }
}

void softplus_vjp(const double* x, const double* dy, double* dx, std::size_t n,
                  bool accumulate_dx) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    const double s = stable_sigmoid(x[i]);
    dx[i] = accumulate_dx ? std::fma(dy[i], s, dx[i]) : (dy[i] * s);
  }
}

void exp_vjp(const double* x, const double* dy, double* dx, std::size_t n,
             bool accumulate_dx) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    const double e = std::exp(x[i]);
    dx[i] = accumulate_dx ? std::fma(dy[i], e, dx[i]) : (dy[i] * e);
  }
}

void layernorm_vjp(ConstMatrixView X,
                   const double* gamma,
                   double eps,
                   ConstMatrixView dY,
                   MatrixView<double> dX,
                   double* dgamma,
                   double* dbeta,
                   bool accumulate_params,
                   bool accumulate_dx) {
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  assert(dY.rows() == T && dY.cols() == C);
  if (!dX.empty()) {
    assert(dX.rows() == T && dX.cols() == C);
  }
  if (C == 0) return;

  if (!accumulate_params) {
    if (dgamma != nullptr) std::memset(dgamma, 0, C * sizeof(double));
    if (dbeta != nullptr) std::memset(dbeta, 0, C * sizeof(double));
  }

  const double inv_c = 1.0 / static_cast<double>(C);
  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf * 2> stack_buf{};
  std::vector<double> heap_buf;
  double* buf = stack_buf.data();
  if (C > kSmallBuf) {
    heap_buf.resize(2 * C);
    buf = heap_buf.data();
  }
  double* xhat = buf;
  double* dxhat = buf + C;

  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    const double* dyr = dY.row_ptr(t);

    double mean = 0.0;
    for (std::size_t c = 0; c < C; ++c) mean += xr[c];
    mean *= inv_c;

    double var = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double u = xr[c] - mean;
      var = std::fma(u, u, var);
    }
    var *= inv_c;
    const double s = 1.0 / std::sqrt(var + eps);

    double mean_dxhat = 0.0;
    double mean_dxhat_xhat = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double xh = (xr[c] - mean) * s;
      const double dyc = dyr[c];
      xhat[c] = xh;
      if (dgamma != nullptr) dgamma[c] = std::fma(dyc, xh, dgamma[c]);
      if (dbeta != nullptr) dbeta[c] += dyc;

      const double dxh = (gamma != nullptr) ? (dyc * gamma[c]) : dyc;
      dxhat[c] = dxh;
      mean_dxhat += dxh;
      mean_dxhat_xhat = std::fma(dxh, xh, mean_dxhat_xhat);
    }
    mean_dxhat *= inv_c;
    mean_dxhat_xhat *= inv_c;

    if (!dX.empty()) {
      double* dxr = dX.row_ptr(t);
      if (accumulate_dx) {
        for (std::size_t c = 0; c < C; ++c) {
          dxr[c] = std::fma(s, dxhat[c] - mean_dxhat - xhat[c] * mean_dxhat_xhat, dxr[c]);
        }
      } else {
        for (std::size_t c = 0; c < C; ++c) {
          dxr[c] = s * (dxhat[c] - mean_dxhat - xhat[c] * mean_dxhat_xhat);
        }
      }
    }
  }
}

void rmsnorm_vjp(ConstMatrixView X,
                 const double* gamma,
                 double eps,
                 ConstMatrixView dY,
                 MatrixView<double> dX,
                 double* dgamma,
                 bool accumulate_params,
                 bool accumulate_dx) {
  const std::size_t T = X.rows();
  const std::size_t C = X.cols();
  assert(dY.rows() == T && dY.cols() == C);
  if (!dX.empty()) {
    assert(dX.rows() == T && dX.cols() == C);
  }
  if (C == 0) return;

  if (!accumulate_params && dgamma != nullptr) {
    std::memset(dgamma, 0, C * sizeof(double));
  }

  const double inv_c = 1.0 / static_cast<double>(C);
  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf * 2> stack_buf{};
  std::vector<double> heap_buf;
  double* buf = stack_buf.data();
  if (C > kSmallBuf) {
    heap_buf.resize(2 * C);
    buf = heap_buf.data();
  }
  double* xhat = buf;
  double* dxhat = buf + C;

  for (std::size_t t = 0; t < T; ++t) {
    const double* xr = X.row_ptr(t);
    const double* dyr = dY.row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      ms = std::fma(xr[c], xr[c], ms);
    }
    ms *= inv_c;
    const double s = 1.0 / std::sqrt(ms + eps);

    double mean_dxhat_xhat = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double xh = xr[c] * s;
      const double dyc = dyr[c];
      xhat[c] = xh;
      if (dgamma != nullptr) dgamma[c] = std::fma(dyc, xh, dgamma[c]);
      const double dxh = (gamma != nullptr) ? (dyc * gamma[c]) : dyc;
      dxhat[c] = dxh;
      mean_dxhat_xhat = std::fma(dxh, xh, mean_dxhat_xhat);
    }
    mean_dxhat_xhat *= inv_c;

    if (!dX.empty()) {
      double* dxr = dX.row_ptr(t);
      if (accumulate_dx) {
        for (std::size_t c = 0; c < C; ++c) {
          dxr[c] = std::fma(s, dxhat[c] - xhat[c] * mean_dxhat_xhat, dxr[c]);
        }
      } else {
        for (std::size_t c = 0; c < C; ++c) {
          dxr[c] = s * (dxhat[c] - xhat[c] * mean_dxhat_xhat);
        }
      }
    }
  }
}

void softmax_vjp(ConstMatrixView S,
                 ConstMatrixView dP,
                 MatrixView<double> dS,
                 bool accumulate_ds) {
  const std::size_t T = S.rows();
  const std::size_t K = S.cols();
  assert(dP.rows() == T && dP.cols() == K);
  assert(dS.rows() == T && dS.cols() == K);
  if (T == 0 || K == 0) return;

  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf> stack_p{};
  std::vector<double> heap_p;
  double* p = stack_p.data();
  if (K > kSmallBuf) {
    heap_p.resize(K);
    p = heap_p.data();
  }
  for (std::size_t t = 0; t < T; ++t) {
    const double* sr = S.row_ptr(t);
    const double* dpr = dP.row_ptr(t);
    double* dsr = dS.row_ptr(t);

    double max_s = sr[0];
    for (std::size_t k = 1; k < K; ++k) {
      if (sr[k] > max_s) max_s = sr[k];
    }
    double sum_e = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      p[k] = std::exp(sr[k] - max_s);
      sum_e += p[k];
    }
    const double inv_sum = 1.0 / sum_e;
    double dot_p_dp = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      p[k] *= inv_sum;
      dot_p_dp = std::fma(p[k], dpr[k], dot_p_dp);
    }

    if (accumulate_ds) {
      for (std::size_t k = 0; k < K; ++k) {
        dsr[k] = std::fma(p[k], dpr[k] - dot_p_dp, dsr[k]);
      }
    } else {
      for (std::size_t k = 0; k < K; ++k) {
        dsr[k] = p[k] * (dpr[k] - dot_p_dp);
      }
    }
  }
}

void softmax_vjp_from_probs(ConstMatrixView P,
                            ConstMatrixView dP,
                            MatrixView<double> dS,
                            bool accumulate_ds) noexcept {
  const std::size_t T = P.rows();
  const std::size_t K = P.cols();
  assert(dP.rows() == T && dP.cols() == K);
  assert(dS.rows() == T && dS.cols() == K);
  for (std::size_t t = 0; t < T; ++t) {
    const double* pr = P.row_ptr(t);
    const double* dpr = dP.row_ptr(t);
    double* dsr = dS.row_ptr(t);
    double dot_p_dp = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      dot_p_dp = std::fma(pr[k], dpr[k], dot_p_dp);
    }
    if (accumulate_ds) {
      for (std::size_t k = 0; k < K; ++k) dsr[k] = std::fma(pr[k], dpr[k] - dot_p_dp, dsr[k]);
    } else {
      for (std::size_t k = 0; k < K; ++k) dsr[k] = pr[k] * (dpr[k] - dot_p_dp);
    }
  }
}

void scaled_dot_product_attention_vjp(ConstMatrixView Q,
                                      ConstMatrixView K,
                                      ConstMatrixView V,
                                      ConstMatrixView dOut,
                                      std::size_t num_heads,
                                      std::size_t head_dim,
                                      MatrixView<double> dQ,
                                      MatrixView<double> dK,
                                      MatrixView<double> dV,
                                      Arena* scratch,
                                      double scale,
                                      bool accumulate_dqkv) {
  const std::size_t T_q = Q.rows();
  const std::size_t T_kv = K.rows();
  const std::size_t qkv_dim = num_heads * head_dim;
  assert(Q.cols() == qkv_dim && K.cols() == qkv_dim && V.cols() == qkv_dim);
  assert(V.rows() == T_kv && dOut.rows() == T_q && dOut.cols() == qkv_dim);
  assert(dQ.rows() == T_q && dQ.cols() == qkv_dim);
  assert(dK.rows() == T_kv && dK.cols() == qkv_dim);
  assert(dV.rows() == T_kv && dV.cols() == qkv_dim);

  if (!accumulate_dqkv) {
    dQ.set_zero();
    dK.set_zero();
    dV.set_zero();
  }
  if (T_q == 0 || T_kv == 0 || qkv_dim == 0) return;

  const double eff_scale = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(head_dim)));

  Arena local_arena(0);
  Arena& arena = (scratch != nullptr) ? *scratch : local_arena;
  ArenaScope scope(arena);

  MatrixView<double> S = make_arena_matrix<double>(arena, T_q, T_kv, false);
  MatrixView<double> P = make_arena_matrix<double>(arena, T_q, T_kv, false);
  MatrixView<double> dP = make_arena_matrix<double>(arena, T_q, T_kv, false);
  MatrixView<double> dS = make_arena_matrix<double>(arena, T_q, T_kv, false);

  for (std::size_t h = 0; h < num_heads; ++h) {
    const std::size_t c0 = h * head_dim;
    ConstMatrixView Qh = Q.submatrix(0, c0, T_q, head_dim);
    ConstMatrixView Kh = K.submatrix(0, c0, T_kv, head_dim);
    ConstMatrixView Vh = V.submatrix(0, c0, T_kv, head_dim);
    ConstMatrixView dAh = dOut.submatrix(0, c0, T_q, head_dim);

    MatrixView<double> dQh = dQ.submatrix(0, c0, T_q, head_dim);
    MatrixView<double> dKh = dK.submatrix(0, c0, T_kv, head_dim);
    MatrixView<double> dVh = dV.submatrix(0, c0, T_kv, head_dim);

    // 1. Recompute head attention weights P = softmax(eff_scale * Qh * Kh^T)
    linalg::gemm(Qh, Kh, S, eff_scale, 0.0, linalg::Transpose::kNoTrans, linalg::Transpose::kTrans);
    for (std::size_t t = 0; t < T_q; ++t) {
      const double* sr = S.row_ptr(t);
      double* pr = P.row_ptr(t);
      double max_s = sr[0];
      for (std::size_t j = 1; j < T_kv; ++j) {
        if (sr[j] > max_s) max_s = sr[j];
      }
      double sum_e = 0.0;
      for (std::size_t j = 0; j < T_kv; ++j) {
        pr[j] = std::exp(sr[j] - max_s);
        sum_e += pr[j];
      }
      const double inv_sum = 1.0 / sum_e;
      for (std::size_t j = 0; j < T_kv; ++j) pr[j] *= inv_sum;
    }

    // 2. Backprop through Ah = P * Vh:
    //    dP  = dAh * Vh^T
    //    dVh += P^T * dAh
    linalg::gemm(dAh, Vh, dP, 1.0, 0.0, linalg::Transpose::kNoTrans, linalg::Transpose::kTrans);
    linalg::gemm(P, dAh, dVh, 1.0, 1.0, linalg::Transpose::kTrans, linalg::Transpose::kNoTrans);

    // 3. Backprop through P = softmax(S):
    softmax_vjp_from_probs(P, dP, dS, false);

    // 4. Backprop through S = eff_scale * Qh * Kh^T:
    //    dQh += eff_scale * dS * Kh
    //    dKh += eff_scale * dS^T * Qh
    linalg::gemm(dS, Kh, dQh, eff_scale, 1.0,
                 linalg::Transpose::kNoTrans, linalg::Transpose::kNoTrans);
    linalg::gemm(dS, Qh, dKh, eff_scale, 1.0,
                 linalg::Transpose::kTrans, linalg::Transpose::kNoTrans);
  }
}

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
                   Arena* scratch,
                   bool accumulate_params,
                   bool accumulate_dx,
                   LinearKfacSink* kfac_sink,
                   std::size_t q_block_idx,
                   std::size_t k_block_idx,
                   std::size_t v_block_idx,
                   std::size_t out_block_idx) {
  const std::size_t T_q = query.rows();
  const std::size_t T_kv = key.rows();
  const std::size_t qkv_dim = num_heads * head_dim;

  Arena local_arena(0);
  Arena& arena = (scratch != nullptr) ? *scratch : local_arena;
  ArenaScope scope(arena);

  MatrixView<double> Q = make_arena_matrix<double>(arena, T_q, qkv_dim, false);
  MatrixView<double> K = make_arena_matrix<double>(arena, T_kv, qkv_dim, false);
  MatrixView<double> V = make_arena_matrix<double>(arena, T_kv, qkv_dim, false);
  MatrixView<double> attn_concat = make_arena_matrix<double>(arena, T_q, qkv_dim, false);
  MatrixView<double> S = make_arena_matrix<double>(arena, T_q, T_kv, false);
  MatrixView<double> P = make_arena_matrix<double>(arena, T_q, T_kv, false);

  // Forward Q, K, V and concatenated attention output (needed for dW_out = attn_concat^T * dOut!):
  linalg::gemm(query, W_q, Q, 1.0, 0.0);
  linalg::gemm(key, W_k, K, 1.0, 0.0);
  linalg::gemm(value, W_v, V, 1.0, 0.0);

  const double eff_scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  for (std::size_t h = 0; h < num_heads; ++h) {
    const std::size_t c0 = h * head_dim;
    ConstMatrixView Qh = Q.submatrix(0, c0, T_q, head_dim);
    ConstMatrixView Kh = K.submatrix(0, c0, T_kv, head_dim);
    ConstMatrixView Vh = V.submatrix(0, c0, T_kv, head_dim);
    MatrixView<double> Ah = attn_concat.submatrix(0, c0, T_q, head_dim);

    linalg::gemm(Qh, Kh, S, eff_scale, 0.0, linalg::Transpose::kNoTrans, linalg::Transpose::kTrans);
    for (std::size_t t = 0; t < T_q; ++t) {
      const double* sr = S.row_ptr(t);
      double* pr = P.row_ptr(t);
      double max_s = sr[0];
      for (std::size_t j = 1; j < T_kv; ++j) {
        if (sr[j] > max_s) max_s = sr[j];
      }
      double sum_e = 0.0;
      for (std::size_t j = 0; j < T_kv; ++j) {
        pr[j] = std::exp(sr[j] - max_s);
        sum_e += pr[j];
      }
      const double inv_sum = 1.0 / sum_e;
      for (std::size_t j = 0; j < T_kv; ++j) pr[j] *= inv_sum;
    }
    linalg::gemm(P, Vh, Ah, 1.0, 0.0);
  }

  // 1. Backprop output projection `out = attn_concat * W_out`:
  MatrixView<double> dAttn = make_arena_matrix<double>(arena, T_q, qkv_dim, false);
  linear_vjp(attn_concat, W_out, dOut, dAttn, dW_out, nullptr,
             accumulate_params, false, kfac_sink, out_block_idx);

  // 2. Backprop scaled dot-product attention -> dQ, dK, dV:
  MatrixView<double> dQ = make_arena_matrix<double>(arena, T_q, qkv_dim, false);
  MatrixView<double> dK = make_arena_matrix<double>(arena, T_kv, qkv_dim, false);
  MatrixView<double> dV = make_arena_matrix<double>(arena, T_kv, qkv_dim, false);
  scaled_dot_product_attention_vjp(Q, K, V, dAttn, num_heads, head_dim,
                                   dQ, dK, dV, &arena, eff_scale, false);

  // 3. Zero d_query/d_key/d_value first if `!accumulate_dx`, then accumulate (`+=`) all 3 so
  //    self-attention (`d_query == d_key == d_value == dX`) sums `dQ*W_q^T + dK*W_k^T + dV*W_v^T`!
  if (!accumulate_dx) {
    if (!d_query.empty()) d_query.set_zero();
    if (!d_key.empty()) d_key.set_zero();
    if (!d_value.empty()) d_value.set_zero();
  }

  linear_vjp(query, W_q, dQ, d_query, dW_q, nullptr, accumulate_params, true, kfac_sink, q_block_idx);
  linear_vjp(key, W_k, dK, d_key, dW_k, nullptr, accumulate_params, true, kfac_sink, k_block_idx);
  linear_vjp(value, W_v, dV, d_value, dW_v, nullptr, accumulate_params, true, kfac_sink, v_block_idx);
}

linalg::SlogdetResult slater_slogdet_vjp(ConstMatrixView A,
                                         double d_logabsdet,
                                         MatrixView<double> dA,
                                         Arena* scratch,
                                         bool accumulate_da) {
  assert(A.rows() == A.cols());
  const std::size_t N = A.rows();
  assert(dA.rows() == N && dA.cols() == N);

  if (!accumulate_da) {
    dA.set_zero();
  }
  if (N == 0) {
    return linalg::SlogdetResult{1.0, 0.0, 0};
  }

  Arena local_arena(0);
  Arena& arena = (scratch != nullptr) ? *scratch : local_arena;
  ArenaScope scope(arena);

  MatrixView<double> A_inv = make_arena_matrix<double>(arena, N, N, false);
  const linalg::SlogdetResult sd = linalg::slogdet_and_inv(A, A_inv, &arena);
  if (sd.info != 0 || sd.sign == 0.0 || !std::isfinite(sd.logabsdet)) {
    return sd;
  }

  // d(ln|det A|) / dA(i, j) = (A^{-1})_{j, i}
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      dA(i, j) = std::fma(d_logabsdet, A_inv(j, i), dA(i, j));
    }
  }
  return sd;
}

linalg::SlogdetResult logdet_matmul_vjp(const double* signs,
                                        const double* logabsdets,
                                        std::size_t num_dets,
                                        const double* weights,
                                        double d_log_out,
                                        double* d_logdet_out,
                                        double* d_weights_out,
                                        bool accumulate_dw) {
  assert(num_dets > 0 && signs != nullptr && logabsdets != nullptr && d_logdet_out != nullptr);
  if (d_weights_out != nullptr && !accumulate_dw) {
    std::memset(d_weights_out, 0, num_dets * sizeof(double));
  }

  double max_log = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < num_dets; ++k) {
    if (signs[k] != 0.0 && logabsdets[k] > max_log) {
      max_log = logabsdets[k];
    }
  }
  if (!std::isfinite(max_log)) {
    std::memset(d_logdet_out, 0, num_dets * sizeof(double));
    return linalg::SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 1};
  }

  std::vector<double> scaled_det(num_dets, 0.0);
  double sum_c = 0.0;
  for (std::size_t k = 0; k < num_dets; ++k) {
    scaled_det[k] = signs[k] * std::exp(logabsdets[k] - max_log);
    const double wk = (weights != nullptr) ? weights[k] : 1.0;
    sum_c += wk * scaled_det[k];
  }
  if (sum_c == 0.0) {
    std::memset(d_logdet_out, 0, num_dets * sizeof(double));
    return linalg::SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 1};
  }

  const double inv_sum = 1.0 / sum_c;
  for (std::size_t k = 0; k < num_dets; ++k) {
    const double wk = (weights != nullptr) ? weights[k] : 1.0;
    d_logdet_out[k] = d_log_out * (wk * scaled_det[k] * inv_sum);
    if (d_weights_out != nullptr) {
      d_weights_out[k] = std::fma(d_log_out, scaled_det[k] * inv_sum, d_weights_out[k]);
    }
  }

  return linalg::SlogdetResult{sum_c > 0.0 ? 1.0 : -1.0,
                               max_log + std::log(std::abs(sum_c)),
                               0};
}

}  // namespace ferminet::core::vjp
