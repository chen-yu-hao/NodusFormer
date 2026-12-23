#include "ferminet/core/jet.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace ferminet::core::jet {

namespace {

constexpr std::size_t kTileSize = 64;  // 64 doubles = 512B = 8 ZMM registers (fits L1d across D<=64)

/// Generic L1d-tiled + AVX-512 vectorized forward-Laplacian kernel for any smooth scalar
/// nonlinearity `y = sigma(x)`:
///   - `PointwiseFn(x, y, d1, d2)` computes `sigma(x), sigma'(x), sigma''(x)` once per feature,
///   - Streams across `d = 0..D-1` with 8-wide AVX-512 FMAs (`out_g = d1 * g`, `gn2 += g * g`),
///   - Writes `out_lap = d1 * in_lap + d2 * gn2` (`in` and `out` may alias safely!).
template <typename PointwiseFn>
inline void apply_unary_nonlinearity_jet(ConstJetView in,
                                         JetView<double> out,
                                         PointwiseFn&& fn) noexcept {
  assert(in.coord_dim() == out.coord_dim());
  assert(in.flat_dim() == out.flat_dim());
  const std::size_t D = in.coord_dim();
  const std::size_t M = in.flat_dim();
  if (M == 0) return;

  const double* in_val = in.val_ptr();
  const double* in_lap = in.lap_ptr();
  double* out_val = out.val_ptr();
  double* out_lap = out.lap_ptr();

  alignas(64) double y_tile[kTileSize];
  alignas(64) double d1_tile[kTileSize];
  alignas(64) double d2_tile[kTileSize];
  alignas(64) double gn2_tile[kTileSize];

  for (std::size_t m0 = 0; m0 < M; m0 += kTileSize) {
    const std::size_t blk = std::min(kTileSize, M - m0);

    for (std::size_t b = 0; b < blk; ++b) {
      fn(in_val[m0 + b], y_tile[b], d1_tile[b], d2_tile[b]);
      gn2_tile[b] = 0.0;
    }

    for (std::size_t b = 0; b < blk; ++b) {
      out_val[m0 + b] = y_tile[b];
    }

#if defined(__AVX512F__)
    const std::size_t vec_end = blk & ~std::size_t(7);
    for (std::size_t d = 0; d < D; ++d) {
      const double* gx = in.grad_ptr(d) + m0;
      double* gy = out.grad_ptr(d) + m0;
      std::size_t b = 0;
      for (; b < vec_end; b += 8) {
        const __m512d vg = _mm512_loadu_pd(gx + b);
        const __m512d vd1 = _mm512_load_pd(d1_tile + b);
        const __m512d vgn2 = _mm512_load_pd(gn2_tile + b);
        _mm512_storeu_pd(gy + b, _mm512_mul_pd(vd1, vg));
        _mm512_store_pd(gn2_tile + b, _mm512_fmadd_pd(vg, vg, vgn2));
      }
      for (; b < blk; ++b) {
        const double g = gx[b];
        gy[b] = d1_tile[b] * g;
        gn2_tile[b] = std::fma(g, g, gn2_tile[b]);
      }
    }

    {
      std::size_t b = 0;
      for (; b < vec_end; b += 8) {
        const __m512d vlap = _mm512_loadu_pd(in_lap + m0 + b);
        const __m512d vd1 = _mm512_load_pd(d1_tile + b);
        const __m512d vd2 = _mm512_load_pd(d2_tile + b);
        const __m512d vgn2 = _mm512_load_pd(gn2_tile + b);
        const __m512d vres = _mm512_fmadd_pd(vd1, vlap, _mm512_mul_pd(vd2, vgn2));
        _mm512_storeu_pd(out_lap + m0 + b, vres);
      }
      for (; b < blk; ++b) {
        out_lap[m0 + b] = std::fma(d1_tile[b], in_lap[m0 + b], d2_tile[b] * gn2_tile[b]);
      }
    }
#else
    for (std::size_t d = 0; d < D; ++d) {
      const double* gx = in.grad_ptr(d) + m0;
      double* gy = out.grad_ptr(d) + m0;
      for (std::size_t b = 0; b < blk; ++b) {
        const double g = gx[b];
        gy[b] = d1_tile[b] * g;
        gn2_tile[b] = std::fma(g, g, gn2_tile[b]);
      }
    }
    for (std::size_t b = 0; b < blk; ++b) {
      out_lap[m0 + b] = std::fma(d1_tile[b], in_lap[m0 + b], d2_tile[b] * gn2_tile[b]);
    }
#endif
  }
}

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

void seed_coordinates_jet(const double* r, std::size_t D, JetView<double> out) noexcept {
  assert(out.coord_dim() == D && out.flat_dim() == D);
  out.set_zero();
  if (D == 0) return;
  std::memcpy(out.val_ptr(), r, D * sizeof(double));
  for (std::size_t d = 0; d < D; ++d) {
    out.grad_ptr(d)[d] = 1.0;
  }
}

void seed_metric_coordinates_jet(const double* r, ConstMatrixView L, JetView<double> out) noexcept {
  const std::size_t M = L.rows();
  const std::size_t D = L.cols();
  assert(out.coord_dim() == D && out.flat_dim() == M);
  out.set_zero();
  if (M == 0) return;
  std::memcpy(out.val_ptr(), r, M * sizeof(double));
  for (std::size_t d = 0; d < D; ++d) {
    double* gd = out.grad_ptr(d);
    for (std::size_t m = 0; m < M; ++m) {
      gd[m] = L(m, d);
    }
  }
}

void copy_jet(ConstJetView src, JetView<double> dst) noexcept {
  assert(src.coord_dim() == dst.coord_dim() && src.flat_dim() == dst.flat_dim());
  if (src.data() != dst.data() && src.total_size() > 0) {
    std::memcpy(dst.data(), src.data(), src.total_size() * sizeof(double));
  }
}

void add_jet(ConstJetView a, ConstJetView b, JetView<double> out) noexcept {
  assert(a.coord_dim() == b.coord_dim() && a.coord_dim() == out.coord_dim());
  assert(a.flat_dim() == b.flat_dim() && a.flat_dim() == out.flat_dim());
  const std::size_t N = a.total_size();
  const double* pa = a.data();
  const double* pb = b.data();
  double* po = out.data();
#if defined(__AVX512F__)
  std::size_t i = 0;
  const std::size_t vec_end = N & ~std::size_t(7);
  for (; i < vec_end; i += 8) {
    _mm512_storeu_pd(po + i, _mm512_add_pd(_mm512_loadu_pd(pa + i), _mm512_loadu_pd(pb + i)));
  }
  for (; i < N; ++i) {
    po[i] = pa[i] + pb[i];
  }
#else
  for (std::size_t i = 0; i < N; ++i) {
    po[i] = pa[i] + pb[i];
  }
#endif
}

void axpy_jet(double alpha, ConstJetView x, JetView<double> y) noexcept {
  assert(x.coord_dim() == y.coord_dim() && x.flat_dim() == y.flat_dim());
  linalg::axpy(x.total_size(), alpha, x.data(), y.data());
}

void scale_jet(double alpha, JetView<double> x) noexcept {
  linalg::scal(x.total_size(), alpha, x.data());
}

void add_bias_jet(const double* bias, JetView<double> x) noexcept {
  if (bias == nullptr || x.empty()) return;
  const std::size_t T = x.num_tokens();
  const std::size_t C = x.channels();
  MatrixView<double> val = x.val_matrix();
  for (std::size_t t = 0; t < T; ++t) {
    double* row = val.row_ptr(t);
    for (std::size_t c = 0; c < C; ++c) {
      row[c] += bias[c];
    }
  }
}

void concat_channels_jet(const ConstJetView* ins, std::size_t count, JetView<double> out) noexcept {
  if (count == 0 || out.empty()) return;
  const std::size_t D = out.coord_dim();
  const std::size_t T = out.num_tokens();
  const std::size_t C_out = out.channels();
  const std::size_t planes = D + 2;

  std::size_t c_sum = 0;
  for (std::size_t k = 0; k < count; ++k) {
    assert(ins[k].coord_dim() == D && ins[k].num_tokens() == T);
    c_sum += ins[k].channels();
  }
  assert(c_sum == C_out);
  (void)c_sum;

  for (std::size_t p = 0; p < planes; ++p) {
    double* dst_plane = out.data() + p * T * C_out;
    for (std::size_t t = 0; t < T; ++t) {
      std::size_t offset = 0;
      for (std::size_t k = 0; k < count; ++k) {
        const std::size_t ck = ins[k].channels();
        const double* src_row = ins[k].data() + (p * T + t) * ck;
        std::memcpy(dst_plane + t * C_out + offset, src_row, ck * sizeof(double));
        offset += ck;
      }
    }
  }
}

void mean_tokens_jet(ConstJetView in,
                     std::size_t t_begin,
                     std::size_t t_end,
                     JetView<double> out) noexcept {
  assert(in.coord_dim() == out.coord_dim());
  assert(out.num_tokens() == 1 && out.channels() == in.channels());
  assert(t_begin <= t_end && t_end <= in.num_tokens());

  out.set_zero();
  const std::size_t count = t_end - t_begin;
  if (count == 0) return;

  const double inv_n = 1.0 / static_cast<double>(count);
  const std::size_t planes = in.num_planes();
  const std::size_t T = in.num_tokens();
  const std::size_t C = in.channels();

  for (std::size_t p = 0; p < planes; ++p) {
    double* dst = out.data() + p * C;
    const double* src_plane = in.data() + p * T * C;
    for (std::size_t t = t_begin; t < t_end; ++t) {
      const double* row = src_plane + t * C;
      for (std::size_t c = 0; c < C; ++c) {
        dst[c] += row[c];
      }
    }
    for (std::size_t c = 0; c < C; ++c) {
      dst[c] *= inv_n;
    }
  }
}

void l2_norm_3d_jet(ConstJetView vec3_in, JetView<double> norm_out) {
  assert(vec3_in.coord_dim() == norm_out.coord_dim());
  assert(vec3_in.channels() == 3);
  assert(norm_out.num_tokens() == vec3_in.num_tokens() && norm_out.channels() == 1);

  const std::size_t D = vec3_in.coord_dim();
  const std::size_t T = vec3_in.num_tokens();
  if (T == 0) return;

  const double* u_val = vec3_in.val_ptr();
  const double* u_lap = vec3_in.lap_ptr();
  double* r_val = norm_out.val_ptr();
  double* r_lap = norm_out.lap_ptr();

  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf> stack_inv_r{};
  std::array<double, kSmallBuf> stack_acc_num{};
  std::vector<double> heap_buf;
  double* inv_r = stack_inv_r.data();
  double* acc_num = stack_acc_num.data();
  if (T > kSmallBuf) {
    heap_buf.assign(2 * T, 0.0);
    inv_r = heap_buf.data();
    acc_num = heap_buf.data() + T;
  }

  for (std::size_t t = 0; t < T; ++t) {
    const double ux = u_val[3 * t + 0];
    const double uy = u_val[3 * t + 1];
    const double uz = u_val[3 * t + 2];
    const double r = std::sqrt(ux * ux + uy * uy + uz * uz);
    r_val[t] = r;
    inv_r[t] = (r > 0.0) ? (1.0 / r) : 0.0;
    acc_num[t] = ux * u_lap[3 * t + 0] + uy * u_lap[3 * t + 1] + uz * u_lap[3 * t + 2];
  }

  for (std::size_t d = 0; d < D; ++d) {
    const double* gu = vec3_in.grad_ptr(d);
    double* gr = norm_out.grad_ptr(d);
    for (std::size_t t = 0; t < T; ++t) {
      const double ux = u_val[3 * t + 0];
      const double uy = u_val[3 * t + 1];
      const double uz = u_val[3 * t + 2];
      const double gx = gu[3 * t + 0];
      const double gy = gu[3 * t + 1];
      const double gz = gu[3 * t + 2];
      const double dr = (ux * gx + uy * gy + uz * gz) * inv_r[t];
      gr[t] = dr;
      acc_num[t] += (gx * gx + gy * gy + gz * gz) - dr * dr;
    }
  }

  for (std::size_t t = 0; t < T; ++t) {
    r_lap[t] = acc_num[t] * inv_r[t];
  }
}

void linear_jet(ConstJetView in,
                ConstMatrixView W,
                const double* bias,
                JetView<double> out) noexcept {
  assert(in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens());
  assert(in.channels() == W.rows() && out.channels() == W.cols());
  assert(in.data() != out.data() && "linear_jet input and output must not alias");

  // ONE SINGLE MKL `cblas_dgemm` on stacked `[(D + 2) * T, C_in] x [C_in, C_out]`!
  linalg::gemm(in.stacked_token_matrix(), W, out.stacked_token_matrix(), 1.0, 0.0);
  if (bias != nullptr) {
    add_bias_jet(bias, out);
  }
}

void matmul_jet(ConstJetView A,
                ConstJetView B,
                linalg::Transpose trans_b,
                double alpha,
                JetView<double> C,
                Arena* scratch) {
  assert(A.coord_dim() == B.coord_dim() && A.coord_dim() == C.coord_dim());
  const std::size_t D = A.coord_dim();
  const std::size_t M = A.num_tokens();
  const std::size_t K = A.channels();
  const std::size_t K_b = (trans_b == linalg::Transpose::kNoTrans) ? B.num_tokens() : B.channels();
  const std::size_t N = (trans_b == linalg::Transpose::kNoTrans) ? B.channels() : B.num_tokens();
  assert(K == K_b && C.num_tokens() == M && C.channels() == N);
  (void)K_b;

  if (M == 0 || N == 0) return;
  if (K == 0 || alpha == 0.0) {
    C.set_zero();
    return;
  }

  const ConstMatrixView A_val = A.val_matrix();
  const ConstMatrixView B_val = B.val_matrix();
  const ConstMatrixView A_lap = A.lap_matrix();
  const ConstMatrixView B_lap = B.lap_matrix();

  // 1. Primal: C_val = alpha * A_val * op(B_val)
  linalg::gemm(A_val, B_val, C.val_matrix(), alpha, 0.0, linalg::Transpose::kNoTrans, trans_b);

  // 2. Gradients:
  //    Part 1: [D * M, K] * op(B_val) -> [D * M, N] in ONE GEMM!
  ConstMatrixView A_grads_stacked(A.all_grads_ptr(), D * M, K, K);
  MatrixView<double> C_grads_stacked(C.all_grads_ptr(), D * M, N, N);
  linalg::gemm(A_grads_stacked, B_val, C_grads_stacked, alpha, 0.0,
               linalg::Transpose::kNoTrans, trans_b);

  //    Part 2: C_grad[d] += alpha * A_val * op(B_grad[d])
  for (std::size_t d = 0; d < D; ++d) {
    linalg::gemm(A_val, B.grad_matrix(d), C.grad_matrix(d), alpha, 1.0,
                 linalg::Transpose::kNoTrans, trans_b);
  }

  // 3. Laplacian:
  //    C_lap = alpha * A_lap * op(B_val) + alpha * A_val * op(B_lap)
  //            + 2 * alpha * sum_{d=0}^{D-1} A_grad[d] * op(B_grad[d])
  MatrixView<double> C_lap = C.lap_matrix();
  linalg::gemm(A_lap, B_val, C_lap, alpha, 0.0, linalg::Transpose::kNoTrans, trans_b);
  linalg::gemm(A_val, B_lap, C_lap, alpha, 1.0, linalg::Transpose::kNoTrans, trans_b);

  if (D > 0) {
    const std::size_t DK = D * K;
    std::optional<ArenaScope> scope;
    std::vector<double> heap_pack;

    if (trans_b == linalg::Transpose::kNoTrans) {
      // B_grads ALREADY has contiguous layout [D * K, N]! Only pack A_grads -> [M, D * K]!
      double* a_pack = nullptr;
      if (scratch != nullptr) {
        scope.emplace(*scratch);
        a_pack = scratch->alloc<double>(M * DK);
      } else {
        heap_pack.resize(M * DK);
        a_pack = heap_pack.data();
      }
      for (std::size_t d = 0; d < D; ++d) {
        const double* gd = A.grad_ptr(d);
        for (std::size_t m = 0; m < M; ++m) {
          std::memcpy(a_pack + m * DK + d * K, gd + m * K, K * sizeof(double));
        }
      }
      ConstMatrixView A_pack_view(a_pack, M, DK, DK);
      ConstMatrixView B_grads_flat(B.all_grads_ptr(), DK, N, N);
      linalg::gemm(A_pack_view, B_grads_flat, C_lap, 2.0 * alpha, 1.0);
    } else {
      // Pack A_grads -> [M, D * K] and B_grads -> [N, D * K], then ONE GEMM!
      double* a_pack = nullptr;
      double* b_pack = nullptr;
      if (scratch != nullptr) {
        scope.emplace(*scratch);
        a_pack = scratch->alloc<double>(M * DK);
        b_pack = scratch->alloc<double>(N * DK);
      } else {
        heap_pack.resize((M + N) * DK);
        a_pack = heap_pack.data();
        b_pack = heap_pack.data() + M * DK;
      }
      for (std::size_t d = 0; d < D; ++d) {
        const double* ga = A.grad_ptr(d);
        for (std::size_t m = 0; m < M; ++m) {
          std::memcpy(a_pack + m * DK + d * K, ga + m * K, K * sizeof(double));
        }
        const double* gb = B.grad_ptr(d);
        for (std::size_t n = 0; n < N; ++n) {
          std::memcpy(b_pack + n * DK + d * K, gb + n * K, K * sizeof(double));
        }
      }
      ConstMatrixView A_pack_view(a_pack, M, DK, DK);
      ConstMatrixView B_pack_view(b_pack, N, DK, DK);
      linalg::gemm(A_pack_view, B_pack_view, C_lap, 2.0 * alpha, 1.0,
                   linalg::Transpose::kNoTrans, linalg::Transpose::kTrans);
    }
  }
}

void tanh_jet(ConstJetView in, JetView<double> out) noexcept {
  apply_unary_nonlinearity_jet(in, out, [](double x, double& y, double& d1, double& d2) noexcept {
    const double t = std::tanh(x);
    y = t;
    d1 = 1.0 - t * t;
    d2 = -2.0 * t * d1;
  });
}

void silu_jet(ConstJetView in, JetView<double> out) noexcept {
  apply_unary_nonlinearity_jet(in, out, [](double x, double& y, double& d1, double& d2) noexcept {
    const double s = stable_sigmoid(x);
    const double om_s = 1.0 - s;
    y = x * s;
    d1 = s * (1.0 + x * om_s);
    d2 = s * om_s * (2.0 + x * (1.0 - 2.0 * s));
  });
}

void gelu_jet(ConstJetView in, JetView<double> out) noexcept {
  constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;
  constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
  apply_unary_nonlinearity_jet(in, out, [=](double x, double& y, double& d1, double& d2) noexcept {
    const double cdf = 0.5 * std::erfc(-x * kInvSqrt2);
    const double pdf = kInvSqrt2Pi * std::exp(-0.5 * x * x);
    y = x * cdf;
    d1 = cdf + x * pdf;
    d2 = (2.0 - x * x) * pdf;
  });
}

void softplus_jet(ConstJetView in, JetView<double> out) noexcept {
  apply_unary_nonlinearity_jet(in, out, [](double x, double& y, double& d1, double& d2) noexcept {
    y = std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
    const double s = stable_sigmoid(x);
    d1 = s;
    d2 = s * (1.0 - s);
  });
}

void exp_jet(ConstJetView in, JetView<double> out) noexcept {
  apply_unary_nonlinearity_jet(in, out, [](double x, double& y, double& d1, double& d2) noexcept {
    const double e = std::exp(x);
    y = e;
    d1 = e;
    d2 = e;
  });
}

void log_jet(ConstJetView in, JetView<double> out) noexcept {
  apply_unary_nonlinearity_jet(in, out, [](double x, double& y, double& d1, double& d2) noexcept {
    y = std::log(x);
    const double inv = 1.0 / x;
    d1 = inv;
    d2 = -inv * inv;
  });
}

void mul_jet(ConstJetView a, ConstJetView b, JetView<double> out) noexcept {
  assert(a.coord_dim() == b.coord_dim() && a.coord_dim() == out.coord_dim());
  assert(a.flat_dim() == b.flat_dim() && a.flat_dim() == out.flat_dim());
  const std::size_t D = a.coord_dim();
  const std::size_t M = a.flat_dim();
  if (M == 0) return;

  const double* a_val = a.val_ptr();
  const double* b_val = b.val_ptr();
  const double* a_lap = a.lap_ptr();
  const double* b_lap = b.lap_ptr();
  double* out_val = out.val_ptr();
  double* out_lap = out.lap_ptr();

  alignas(64) double av_tile[kTileSize];
  alignas(64) double bv_tile[kTileSize];
  alignas(64) double gdot_tile[kTileSize];

  for (std::size_t m0 = 0; m0 < M; m0 += kTileSize) {
    const std::size_t blk = std::min(kTileSize, M - m0);
    for (std::size_t k = 0; k < blk; ++k) {
      av_tile[k] = a_val[m0 + k];
      bv_tile[k] = b_val[m0 + k];
      gdot_tile[k] = 0.0;
    }

#if defined(__AVX512F__)
    const std::size_t vec_end = blk & ~std::size_t(7);
    for (std::size_t d = 0; d < D; ++d) {
      const double* ga = a.grad_ptr(d) + m0;
      const double* gb = b.grad_ptr(d) + m0;
      double* go = out.grad_ptr(d) + m0;
      std::size_t k = 0;
      for (; k < vec_end; k += 8) {
        const __m512d vga = _mm512_loadu_pd(ga + k);
        const __m512d vgb = _mm512_loadu_pd(gb + k);
        const __m512d vav = _mm512_load_pd(av_tile + k);
        const __m512d vbv = _mm512_load_pd(bv_tile + k);
        const __m512d vgd = _mm512_load_pd(gdot_tile + k);
        _mm512_store_pd(gdot_tile + k, _mm512_fmadd_pd(vga, vgb, vgd));
        _mm512_storeu_pd(go + k, _mm512_fmadd_pd(vga, vbv, _mm512_mul_pd(vav, vgb)));
      }
      for (; k < blk; ++k) {
        const double g_a = ga[k];
        const double g_b = gb[k];
        gdot_tile[k] = std::fma(g_a, g_b, gdot_tile[k]);
        go[k] = g_a * bv_tile[k] + av_tile[k] * g_b;
      }
    }
#else
    for (std::size_t d = 0; d < D; ++d) {
      const double* ga = a.grad_ptr(d) + m0;
      const double* gb = b.grad_ptr(d) + m0;
      double* go = out.grad_ptr(d) + m0;
      for (std::size_t k = 0; k < blk; ++k) {
        const double g_a = ga[k];
        const double g_b = gb[k];
        gdot_tile[k] = std::fma(g_a, g_b, gdot_tile[k]);
        go[k] = g_a * bv_tile[k] + av_tile[k] * g_b;
      }
    }
#endif

    for (std::size_t k = 0; k < blk; ++k) {
      out_val[m0 + k] = av_tile[k] * bv_tile[k];
      out_lap[m0 + k] = a_lap[m0 + k] * bv_tile[k] + av_tile[k] * b_lap[m0 + k]
                        + 2.0 * gdot_tile[k];
    }
  }
}

void layernorm_jet(ConstJetView in,
                   const double* gamma,
                   const double* beta,
                   double eps,
                   JetView<double> out) {
  assert(in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens() && in.channels() == out.channels());
  const std::size_t D = in.coord_dim();
  const std::size_t T = in.num_tokens();
  const std::size_t C = in.channels();
  if (T == 0 || C == 0) return;

  const double inv_c = 1.0 / static_cast<double>(C);
  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf * 4> stack_buf{};
  std::vector<double> heap_buf;
  double* buf = stack_buf.data();
  if (C > kSmallBuf) {
    heap_buf.resize(4 * C);
    buf = heap_buf.data();
  }
  double* u = buf;
  double* lap_u = buf + C;
  double* gn2_u = buf + 2 * C;
  double* cross_ds_du = buf + 3 * C;

  for (std::size_t t = 0; t < T; ++t) {
    const double* x = in.val_matrix().row_ptr(t);
    const double* lx = in.lap_matrix().row_ptr(t);
    double* y = out.val_matrix().row_ptr(t);
    double* ly = out.lap_matrix().row_ptr(t);

    double mean = 0.0;
    double d_mean_lap = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      mean += x[c];
      d_mean_lap += lx[c];
    }
    mean *= inv_c;
    d_mean_lap *= inv_c;

    double var = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      const double uc = x[c] - mean;
      u[c] = uc;
      var = std::fma(uc, uc, var);
      lap_u[c] = lx[c] - d_mean_lap;
      gn2_u[c] = 0.0;
      cross_ds_du[c] = 0.0;
    }
    var *= inv_c;

    const double s = 1.0 / std::sqrt(var + eps);
    const double s3 = s * s * s;
    const double s5 = s3 * s * s;

    double dv_norm2 = 0.0;
    for (std::size_t d = 0; d < D; ++d) {
      const double* gx = in.grad_matrix(d).row_ptr(t);
      double* gy = out.grad_matrix(d).row_ptr(t);

      double d_mu = 0.0;
      double sum_u_gx = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        d_mu += gx[c];
        sum_u_gx = std::fma(u[c], gx[c], sum_u_gx);
      }
      d_mu *= inv_c;
      // dv = (2 / C) * sum_c u_c * (gx_c - d_mu) = (2 / C) * sum_c u_c * gx_c
      const double dv = 2.0 * inv_c * sum_u_gx;
      dv_norm2 = std::fma(dv, dv, dv_norm2);
      const double ds = -0.5 * s3 * dv;

      for (std::size_t c = 0; c < C; ++c) {
        const double du_c = gx[c] - d_mu;
        gn2_u[c] = std::fma(du_c, du_c, gn2_u[c]);
        cross_ds_du[c] = std::fma(ds, du_c, cross_ds_du[c]);
        const double dxhat = ds * u[c] + s * du_c;
        gy[c] = (gamma != nullptr) ? (gamma[c] * dxhat) : dxhat;
      }
    }

    double sum_lap_v = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      sum_lap_v += gn2_u[c] + u[c] * lap_u[c];
    }
    const double lap_v = 2.0 * inv_c * sum_lap_v;
    const double lap_s = 0.75 * s5 * dv_norm2 - 0.5 * s3 * lap_v;

    for (std::size_t c = 0; c < C; ++c) {
      const double g_scale = (gamma != nullptr) ? gamma[c] : 1.0;
      const double b_off = (beta != nullptr) ? beta[c] : 0.0;
      y[c] = g_scale * (s * u[c]) + b_off;
      const double lap_xhat = lap_s * u[c] + 2.0 * cross_ds_du[c] + s * lap_u[c];
      ly[c] = g_scale * lap_xhat;
    }
  }
}

void rmsnorm_jet(ConstJetView in,
                 const double* gamma,
                 double eps,
                 JetView<double> out) {
  assert(in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens() && in.channels() == out.channels());
  const std::size_t D = in.coord_dim();
  const std::size_t T = in.num_tokens();
  const std::size_t C = in.channels();
  if (T == 0 || C == 0) return;

  const double inv_c = 1.0 / static_cast<double>(C);
  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf * 4> stack_buf{};
  std::vector<double> heap_buf;
  double* buf = stack_buf.data();
  if (C > kSmallBuf) {
    heap_buf.resize(4 * C);
    buf = heap_buf.data();
  }
  double* u = buf;
  double* lap_u = buf + C;
  double* gn2_u = buf + 2 * C;
  double* cross_ds_du = buf + 3 * C;

  for (std::size_t t = 0; t < T; ++t) {
    const double* x = in.val_matrix().row_ptr(t);
    const double* lx = in.lap_matrix().row_ptr(t);
    double* y = out.val_matrix().row_ptr(t);
    double* ly = out.lap_matrix().row_ptr(t);

    double ms = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      u[c] = x[c];
      ms = std::fma(x[c], x[c], ms);
      lap_u[c] = lx[c];
      gn2_u[c] = 0.0;
      cross_ds_du[c] = 0.0;
    }
    ms *= inv_c;

    const double s = 1.0 / std::sqrt(ms + eps);
    const double s3 = s * s * s;
    const double s5 = s3 * s * s;

    double dv_norm2 = 0.0;
    for (std::size_t d = 0; d < D; ++d) {
      const double* gx = in.grad_matrix(d).row_ptr(t);
      double* gy = out.grad_matrix(d).row_ptr(t);

      double sum_u_gx = 0.0;
      for (std::size_t c = 0; c < C; ++c) {
        sum_u_gx = std::fma(u[c], gx[c], sum_u_gx);
      }
      const double dv = 2.0 * inv_c * sum_u_gx;
      dv_norm2 = std::fma(dv, dv, dv_norm2);
      const double ds = -0.5 * s3 * dv;

      for (std::size_t c = 0; c < C; ++c) {
        const double du_c = gx[c];
        gn2_u[c] = std::fma(du_c, du_c, gn2_u[c]);
        cross_ds_du[c] = std::fma(ds, du_c, cross_ds_du[c]);
        const double dxhat = ds * u[c] + s * du_c;
        gy[c] = (gamma != nullptr) ? (gamma[c] * dxhat) : dxhat;
      }
    }

    double sum_lap_v = 0.0;
    for (std::size_t c = 0; c < C; ++c) {
      sum_lap_v += gn2_u[c] + u[c] * lap_u[c];
    }
    const double lap_v = 2.0 * inv_c * sum_lap_v;
    const double lap_s = 0.75 * s5 * dv_norm2 - 0.5 * s3 * lap_v;

    for (std::size_t c = 0; c < C; ++c) {
      const double g_scale = (gamma != nullptr) ? gamma[c] : 1.0;
      y[c] = g_scale * (s * u[c]);
      const double lap_xhat = lap_s * u[c] + 2.0 * cross_ds_du[c] + s * lap_u[c];
      ly[c] = g_scale * lap_xhat;
    }
  }
}

void softmax_jet(ConstJetView in, JetView<double> out) {
  assert(in.coord_dim() == out.coord_dim());
  assert(in.num_tokens() == out.num_tokens() && in.channels() == out.channels());
  const std::size_t D = in.coord_dim();
  const std::size_t T = in.num_tokens();
  const std::size_t K = in.channels();
  if (T == 0 || K == 0) return;

  constexpr std::size_t kSmallBuf = 256;
  std::array<double, kSmallBuf * 2> stack_buf{};
  std::vector<double> heap_buf;
  double* buf = stack_buf.data();
  if (K > kSmallBuf) {
    heap_buf.resize(2 * K);
    buf = heap_buf.data();
  }
  double* p = buf;
  double* q = buf + K;

  for (std::size_t t = 0; t < T; ++t) {
    const double* s_val = in.val_matrix().row_ptr(t);
    const double* s_lap = in.lap_matrix().row_ptr(t);

    double max_s = s_val[0];
    for (std::size_t k = 1; k < K; ++k) {
      if (s_val[k] > max_s) max_s = s_val[k];
    }
    double sum_e = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      p[k] = std::exp(s_val[k] - max_s);
      sum_e += p[k];
    }
    const double inv_sum = 1.0 / sum_e;
    for (std::size_t k = 0; k < K; ++k) {
      p[k] *= inv_sum;
      q[k] = s_lap[k];
    }

    // Exact Softmax cumulant identity:
    //   d_d p_k   = p_k * u_{d, k},   where u_{d, k} = d_d s_k - sum_j p_j d_d s_j
    //   Delta p_k = p_k * (q_k - sum_j p_j q_j),  where q_k = Delta s_k + sum_d u_{d, k}^2
    for (std::size_t d = 0; d < D; ++d) {
      const double* gs = in.grad_matrix(d).row_ptr(t);
      double* gp = out.grad_matrix(d).row_ptr(t);
      double g_bar = 0.0;
      for (std::size_t k = 0; k < K; ++k) {
        g_bar = std::fma(p[k], gs[k], g_bar);
      }
      for (std::size_t k = 0; k < K; ++k) {
        const double u_dk = gs[k] - g_bar;
        q[k] = std::fma(u_dk, u_dk, q[k]);
        gp[k] = p[k] * u_dk;
      }
    }

    double q_bar = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      q_bar = std::fma(p[k], q[k], q_bar);
    }

    double* out_val = out.val_matrix().row_ptr(t);
    double* out_lap = out.lap_matrix().row_ptr(t);
    for (std::size_t k = 0; k < K; ++k) {
      out_val[k] = p[k];
      out_lap[k] = p[k] * (q[k] - q_bar);
    }
  }
}

void scaled_dot_product_attention_jet(ConstJetView Q,
                                      ConstJetView K,
                                      ConstJetView V,
                                      std::size_t num_heads,
                                      std::size_t head_dim,
                                      JetView<double> out,
                                      Arena* scratch,
                                      double scale) {
  const std::size_t D = Q.coord_dim();
  const std::size_t T_q = Q.num_tokens();
  const std::size_t T_kv = K.num_tokens();
  const std::size_t qkv_dim = num_heads * head_dim;
  assert(K.coord_dim() == D && V.coord_dim() == D && out.coord_dim() == D);
  assert(V.num_tokens() == T_kv && out.num_tokens() == T_q);
  assert(Q.channels() == qkv_dim && K.channels() == qkv_dim);
  assert(V.channels() == qkv_dim && out.channels() == qkv_dim);
  assert(out.data() != Q.data() && out.data() != K.data() && out.data() != V.data());

  if (T_q == 0 || qkv_dim == 0) return;
  const double eff_scale = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(head_dim)));

  Arena local_arena(0);
  Arena& arena = (scratch != nullptr) ? *scratch : local_arena;
  ArenaScope outer_scope(arena);

  // Fast path when `num_heads == 1`: zero head slicing/packing!
  if (num_heads == 1) {
    JetView<double> S = make_arena_jet(arena, D, T_q, T_kv, false);
    JetView<double> P = make_arena_jet(arena, D, T_q, T_kv, false);
    matmul_jet(Q, K, linalg::Transpose::kTrans, eff_scale, S, &arena);
    softmax_jet(S, P);
    matmul_jet(P, V, linalg::Transpose::kNoTrans, 1.0, out, &arena);
    return;
  }

  const std::size_t planes = D + 2;
  JetView<double> Qh = make_arena_jet(arena, D, T_q, head_dim, false);
  JetView<double> Kh = make_arena_jet(arena, D, T_kv, head_dim, false);
  JetView<double> Vh = make_arena_jet(arena, D, T_kv, head_dim, false);
  JetView<double> S = make_arena_jet(arena, D, T_q, T_kv, false);
  JetView<double> P = make_arena_jet(arena, D, T_q, T_kv, false);
  JetView<double> Ah = make_arena_jet(arena, D, T_q, head_dim, false);

  auto slice_head = [&](ConstJetView src, std::size_t T_tok, std::size_t h, JetView<double> dst) {
    for (std::size_t p = 0; p < planes; ++p) {
      const double* sp = src.data() + p * T_tok * qkv_dim + h * head_dim;
      double* dp = dst.data() + p * T_tok * head_dim;
      for (std::size_t t = 0; t < T_tok; ++t) {
        std::memcpy(dp + t * head_dim, sp + t * qkv_dim, head_dim * sizeof(double));
      }
    }
  };

  auto scatter_head = [&](ConstJetView src, std::size_t h, JetView<double> dst) {
    for (std::size_t p = 0; p < planes; ++p) {
      const double* sp = src.data() + p * T_q * head_dim;
      double* dp = dst.data() + p * T_q * qkv_dim + h * head_dim;
      for (std::size_t t = 0; t < T_q; ++t) {
        std::memcpy(dp + t * qkv_dim, sp + t * head_dim, head_dim * sizeof(double));
      }
    }
  };

  for (std::size_t h = 0; h < num_heads; ++h) {
    ArenaScope head_scope(arena);
    slice_head(Q, T_q, h, Qh);
    slice_head(K, T_kv, h, Kh);
    slice_head(V, T_kv, h, Vh);

    matmul_jet(Qh, Kh, linalg::Transpose::kTrans, eff_scale, S, &arena);
    softmax_jet(S, P);
    matmul_jet(P, Vh, linalg::Transpose::kNoTrans, 1.0, Ah, &arena);

    scatter_head(Ah, h, out);
  }
}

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
                   Arena* scratch) {
  const std::size_t D = query.coord_dim();
  const std::size_t T_q = query.num_tokens();
  const std::size_t T_kv = key.num_tokens();
  const std::size_t qkv_dim = num_heads * head_dim;
  assert(W_q.cols() == qkv_dim && W_k.cols() == qkv_dim && W_v.cols() == qkv_dim);
  assert(W_out.rows() == qkv_dim && out.channels() == W_out.cols());

  Arena local_arena(0);
  Arena& arena = (scratch != nullptr) ? *scratch : local_arena;
  ArenaScope scope(arena);

  JetView<double> Q = make_arena_jet(arena, D, T_q, qkv_dim, false);
  JetView<double> K = make_arena_jet(arena, D, T_kv, qkv_dim, false);
  JetView<double> V = make_arena_jet(arena, D, T_kv, qkv_dim, false);
  JetView<double> attn_concat = make_arena_jet(arena, D, T_q, qkv_dim, false);

  linear_jet(query, W_q, nullptr, Q);
  linear_jet(key, W_k, nullptr, K);
  linear_jet(value, W_v, nullptr, V);

  scaled_dot_product_attention_jet(Q, K, V, num_heads, head_dim, attn_concat, &arena);
  linear_jet(attn_concat, W_out, nullptr, out);
}

void slater_slogdet_jet(ConstMatrixView A,
                        const double* grad_A,
                        ConstMatrixView lap_A,
                        std::size_t coord_dim,
                        SlaterSlogdetJetOutput& out,
                        Arena* scratch) {
  assert(A.rows() == A.cols());
  assert(lap_A.rows() == A.rows() && lap_A.cols() == A.cols());
  const std::size_t N = A.rows();
  const std::size_t D = coord_dim;

  out.grad.resize({D}, true);
  out.grad_A_bar.resize({N, N}, true);
  out.lap = 0.0;

  if (N == 0) {
    out.sign = 1.0;
    out.logabsdet = 0.0;
    out.info = 0;
    return;
  }

  Arena local_arena(0);
  Arena& arena = (scratch != nullptr) ? *scratch : local_arena;
  ArenaScope scope(arena);

  MatrixView<double> A_inv = make_arena_matrix<double>(arena, N, N, false);
  const linalg::SlogdetResult sd = linalg::slogdet_and_inv(A, A_inv, &arena);
  out.sign = sd.sign;
  out.logabsdet = sd.logabsdet;
  out.info = sd.info;

  if (sd.info != 0 || sd.sign == 0.0) {
    return;
  }

  // Reverse-mode parameter sensitivity: `grad_A_bar(i, j) = d(ln|det A|)/dA_{i, j} = (A^{-1})_{j, i}`.
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      out.grad_A_bar(i, j) = A_inv(j, i);
    }
  }

  // First term of Laplacian: `tr(A^{-1} * lap_A) = sum_{i, j} (A^{-T})_{i, j} * lap_A(i, j)`.
  double tr_ainv_lap = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double* abar_row = out.grad_A_bar.matrix_view().row_ptr(i);
    const double* lap_row = lap_A.row_ptr(i);
    for (std::size_t j = 0; j < N; ++j) {
      tr_ainv_lap = std::fma(abar_row[j], lap_row[j], tr_ainv_lap);
    }
  }

  if (D == 0 || grad_A == nullptr) {
    out.lap = tr_ainv_lap;
    return;
  }

  // Compute `H^{(d)} = (d_d A) * A^{-1}` for ALL `d = 0..D-1` in ONE SINGLE MKL `cblas_dgemm`:
  // `[D * N, N] x [N, N] -> [D * N, N]`!
  MatrixView<double> H_all = make_arena_matrix<double>(arena, D * N, N, false);
  ConstMatrixView grad_A_stacked(grad_A, D * N, N, N);
  linalg::gemm(grad_A_stacked, A_inv, H_all, 1.0, 0.0);

  double sum_tr_h2 = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    const double* Hd = H_all.data() + d * N * N;
    double tr_h = 0.0;
    double tr_h2 = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      tr_h += Hd[i * N + i];
      for (std::size_t j = 0; j < N; ++j) {
        tr_h2 = std::fma(Hd[i * N + j], Hd[j * N + i], tr_h2);
      }
    }
    out.grad[d] = tr_h;
    sum_tr_h2 += tr_h2;
  }

  out.lap = tr_ainv_lap - sum_tr_h2;
}

void slater_slogdet_jet(ConstJetView A_jet,
                        std::size_t N,
                        SlaterSlogdetJetOutput& out,
                        Arena* scratch) {
  assert(A_jet.flat_dim() == N * N);
  ConstMatrixView A_mat(A_jet.val_ptr(), N, N, N);
  ConstMatrixView lap_mat(A_jet.lap_ptr(), N, N, N);
  slater_slogdet_jet(A_mat, A_jet.all_grads_ptr(), lap_mat, A_jet.coord_dim(), out, scratch);
}

void logdet_matmul_jet(const SlaterSlogdetJetOutput* dets,
                       std::size_t num_dets,
                       const double* weights,
                       SlaterSlogdetJetOutput& out,
                       double* alpha_vjp_out) {
  assert(num_dets > 0 && dets != nullptr);
  const std::size_t D = dets[0].grad.size();
  out.grad.resize({D}, true);
  out.lap = 0.0;

  double max_log = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < num_dets; ++k) {
    assert(dets[k].grad.size() == D);
    if (dets[k].sign != 0.0 && dets[k].logabsdet > max_log) {
      max_log = dets[k].logabsdet;
    }
  }

  if (!std::isfinite(max_log)) {
    out.sign = 0.0;
    out.logabsdet = -std::numeric_limits<double>::infinity();
    out.info = 1;
    if (alpha_vjp_out != nullptr) {
      std::memset(alpha_vjp_out, 0, num_dets * sizeof(double));
    }
    return;
  }

  std::vector<double> c(num_dets, 0.0);
  double sum_c = 0.0;
  for (std::size_t k = 0; k < num_dets; ++k) {
    const double wk = (weights != nullptr) ? weights[k] : 1.0;
    c[k] = wk * dets[k].sign * std::exp(dets[k].logabsdet - max_log);
    sum_c += c[k];
  }

  if (sum_c == 0.0) {
    out.sign = 0.0;
    out.logabsdet = -std::numeric_limits<double>::infinity();
    out.info = 1;
    if (alpha_vjp_out != nullptr) {
      std::memset(alpha_vjp_out, 0, num_dets * sizeof(double));
    }
    return;
  }

  out.sign = (sum_c > 0.0) ? 1.0 : -1.0;
  out.logabsdet = max_log + std::log(std::abs(sum_c));
  out.info = 0;

  const double inv_sum = 1.0 / sum_c;
  std::vector<double> alpha(num_dets);
  for (std::size_t k = 0; k < num_dets; ++k) {
    alpha[k] = c[k] * inv_sum;
    if (alpha_vjp_out != nullptr) {
      alpha_vjp_out[k] = alpha[k];
    }
  }

  // `grad = sum_k alpha_k * grad_k`
  for (std::size_t k = 0; k < num_dets; ++k) {
    const double ak = alpha[k];
    for (std::size_t d = 0; d < D; ++d) {
      out.grad[d] = std::fma(ak, dets[k].grad[d], out.grad[d]);
    }
  }

  // Cancellation-free multi-determinant Laplacian:
  // `Delta ln|Psi| = sum_k alpha_k * (Delta l_k + ||grad_k - grad||^2)`
  double lap_acc = 0.0;
  for (std::size_t k = 0; k < num_dets; ++k) {
    double diff_norm2 = 0.0;
    for (std::size_t d = 0; d < D; ++d) {
      const double diff = dets[k].grad[d] - out.grad[d];
      diff_norm2 = std::fma(diff, diff, diff_norm2);
    }
    lap_acc = std::fma(alpha[k], dets[k].lap + diff_norm2, lap_acc);
  }
  out.lap = lap_acc;
}

}  // namespace ferminet::core::jet
