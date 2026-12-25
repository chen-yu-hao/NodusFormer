#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/parallel.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/core/vjp.hpp"
#include "ferminet/system.hpp"
#include "ferminet/wavefunction.hpp"

using namespace ferminet::core;

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define FERMINET_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define FERMINET_TEST_HAS_ASAN 1
#endif
#if defined(FERMINET_TEST_HAS_ASAN)
extern "C" const char* __asan_default_options() {
  return "allocator_may_return_null=1";
}
#endif

namespace {

int g_failures = 0;

void check_true(bool cond, const char* expr, const char* file, int line, const std::string& msg = "") {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s:%d: %s %s\n", file, line, expr, msg.c_str());
    ++g_failures;
  }
}

void check_close(double actual, double expected, double tol, const char* label, const char* file, int line) {
  const double abs_err = std::abs(actual - expected);
  const double scale = std::max(1.0, std::max(std::abs(actual), std::abs(expected)));
  const double err = std::min(abs_err, abs_err / scale);
  if (!(err <= tol) || std::isnan(actual) || std::isnan(expected)) {
    std::fprintf(stderr, "[FAIL] %s:%d (%s): actual=%.15e expected=%.15e abs_err=%.3e scaled_err=%.3e (tol=%.1e)\n",
                 file, line, label, actual, expected, abs_err, err, tol);
    ++g_failures;
  }
}

#define CHECK_TRUE(cond) check_true((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(act, exp, tol, label) check_close((act), (exp), (tol), (label), __FILE__, __LINE__)

/// Build a smooth, nonlinear curved input Jet `X(r)` of shape `(D, T, C)` from coordinates `r[0..D-1]`
/// so that EVERY downstream operator is tested with BOTH non-zero Jacobian `grad` AND non-zero `lap`!
void build_curved_input_jet(const double* r,
                            std::size_t D,
                            std::size_t T,
                            std::size_t C,
                            const Tensor<double>& W1,
                            const std::vector<double>& b1,
                            jet::JetView<double> out,
                            double shift = 0.0) {
  const std::size_t M = T * C;
  assert(W1.dim(0) == D && W1.dim(1) == M);
  jet::Jet<double> coord_jet(D, 1, D, true);
  jet::seed_coordinates_jet(r, D, coord_jet);

  jet::Jet<double> lin_jet(D, 1, M, false);
  jet::linear_jet(coord_jet, W1.matrix_view(), b1.data(), lin_jet);

  // Apply smooth cubic/sinusoidal curvature analytically:
  //   f(u) = u + 0.25 * sin(u) + shift
  //   f'(u) = 1 + 0.25 * cos(u)
  //   f''(u) = -0.25 * sin(u)
  const double* u_val = lin_jet.val_ptr();
  const double* u_lap = lin_jet.lap_ptr();
  double* y_val = out.val_ptr();
  double* y_lap = out.lap_ptr();
  std::vector<double> d1(M), d2(M), gn2(M, 0.0);
  for (std::size_t m = 0; m < M; ++m) {
    const double u = u_val[m];
    y_val[m] = u + 0.25 * std::sin(u) + shift;
    d1[m] = 1.0 + 0.25 * std::cos(u);
    d2[m] = -0.25 * std::sin(u);
  }
  for (std::size_t d = 0; d < D; ++d) {
    const double* gu = lin_jet.grad_ptr(d);
    double* gy = out.grad_ptr(d);
    for (std::size_t m = 0; m < M; ++m) {
      gy[m] = d1[m] * gu[m];
      gn2[m] += gu[m] * gu[m];
    }
  }
  for (std::size_t m = 0; m < M; ++m) {
    y_lap[m] = d1[m] * u_lap[m] + d2[m] * gn2[m];
  }
}

struct FDErrorSummary {
  double max_grad_err = 0.0;
  double max_lap_err = 0.0;
};

/// Verify ANY `Jet`-producing closure `eval_fn(r, out_jet)` against 5-point O(h^4) central
/// finite differences for EVERY coordinate `d = 0..D-1` and EVERY output feature `m = 0..M-1`!
FDErrorSummary verify_jet_against_central_fd(const char* name,
                                             const std::vector<double>& r0,
                                             std::size_t T,
                                             std::size_t C,
                                             const std::function<void(const double*, jet::JetView<double>)>& eval_fn,
                                             double tol = 1e-9,
                                             double h_grad = 5e-4,
                                             double h_lap = 6e-3) {
  const std::size_t D = r0.size();
  const std::size_t M = T * C;

  jet::Jet<double> exact(D, T, C, true);
  eval_fn(r0.data(), exact);

  std::vector<double> f0(exact.val_ptr(), exact.val_ptr() + M);
  std::vector<double> fd_lap(M, 0.0);

  std::vector<double> r = r0;
  jet::Jet<double> tmp(D, T, C, true);
  std::vector<double> gp1(M), gm1(M), gp2(M), gm2(M);
  std::vector<double> lp1(M), lm1(M), lp2(M), lm2(M), lp3(M), lm3(M);

  FDErrorSummary summary{};

  for (std::size_t d = 0; d < D; ++d) {
    // 5-point O(h^4) central 1st derivative at h_grad = 5e-4 (~1e-12 accuracy):
    r[d] = r0[d] + h_grad;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, gp1.begin());
    r[d] = r0[d] - h_grad;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, gm1.begin());
    r[d] = r0[d] + 2.0 * h_grad;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, gp2.begin());
    r[d] = r0[d] - 2.0 * h_grad;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, gm2.begin());

    // 7-point O(h^6) central 2nd derivative at h_lap = 6e-3 (~1e-12 accuracy, zero roundoff blowup!):
    r[d] = r0[d] + h_lap;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, lp1.begin());
    r[d] = r0[d] - h_lap;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, lm1.begin());
    r[d] = r0[d] + 2.0 * h_lap;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, lp2.begin());
    r[d] = r0[d] - 2.0 * h_lap;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, lm2.begin());
    r[d] = r0[d] + 3.0 * h_lap;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, lp3.begin());
    r[d] = r0[d] - 3.0 * h_lap;
    eval_fn(r.data(), tmp);
    std::copy(tmp.val_ptr(), tmp.val_ptr() + M, lm3.begin());

    r[d] = r0[d];

    const double* g_exact = exact.grad_ptr(d);
    const double inv_h2 = 1.0 / (h_lap * h_lap);
    for (std::size_t m = 0; m < M; ++m) {
      const double g_fd = (-gp2[m] + 8.0 * gp1[m] - 8.0 * gm1[m] + gm2[m]) / (12.0 * h_grad);
      // 7-point O(h^6) stencil: (2*f(+-3h) - 27*f(+-2h) + 270*f(+-h) - 490*f(0)) / (180*h^2)
      const double d2_fd =
          (2.0 * (lp3[m] + lm3[m]) - 27.0 * (lp2[m] + lm2[m]) + 270.0 * (lp1[m] + lm1[m]) - 490.0 * f0[m]) *
          (inv_h2 / 180.0);
      fd_lap[m] += d2_fd;

      const double scale = std::max(1.0, std::max(std::abs(g_exact[m]), std::abs(g_fd)));
      summary.max_grad_err = std::max(summary.max_grad_err, std::abs(g_exact[m] - g_fd) / scale);
      CHECK_CLOSE(g_exact[m], g_fd, tol, (std::string(name) + "::grad").c_str());
    }
  }

  const double* lap_exact = exact.lap_ptr();
  for (std::size_t m = 0; m < M; ++m) {
    const double scale = std::max(1.0, std::max(std::abs(lap_exact[m]), std::abs(fd_lap[m])));
    summary.max_lap_err = std::max(summary.max_lap_err, std::abs(lap_exact[m] - fd_lap[m]) / scale);
    CHECK_CLOSE(lap_exact[m], fd_lap[m], tol, (std::string(name) + "::lap").c_str());
  }

  std::printf("  [PASS] %-34s | max_grad_err = %.2e | max_lap_err = %.2e\n", name, summary.max_grad_err,
              summary.max_lap_err);
  return summary;
}

// -----------------------------------------------------------------------------
// 1. Arena & Tensor Tests
// -----------------------------------------------------------------------------
void test_arena_and_tensor() {
  std::printf("=== 1. Testing Arena & 64-byte Aligned Tensor/MatrixView ===\n");
  Tensor<double> td({4, 8, 16});
  Tensor<float> tf({7, 13});
  CHECK_TRUE(td.is_aligned(64));
  CHECK_TRUE(tf.is_aligned(64));
  CHECK_TRUE(td.size() == 4 * 8 * 16);

  td(2, 5, 11) = 3.141592653589793;
  ConstTensorView tv = td.view();
  CHECK_CLOSE(tv(2, 5, 11), 3.141592653589793, 1e-15, "Tensor indexing");

  Arena arena(1024);
  const auto cp0 = arena.save();
  {
    ArenaScope s1(arena);
    double* p1 = arena.alloc<double>(37);
    double* p2 = arena.alloc<double>(500);  // triggers dynamic slab growth
    CHECK_TRUE((reinterpret_cast<std::uintptr_t>(p1) % 64) == 0);
    CHECK_TRUE((reinterpret_cast<std::uintptr_t>(p2) % 64) == 0);
    p1[0] = 42.0;
    p2[499] = -17.5;
    CHECK_CLOSE(p1[0] + p2[499], 24.5, 1e-15, "Arena read/write");
  }
  const auto cp1 = arena.save();
  CHECK_TRUE(cp0.slab_idx == cp1.slab_idx && cp0.offset == cp1.offset);

  MatrixView<double> m = make_arena_matrix<double>(arena, 6, 10, true);
  m(4, 7) = 9.25;
  MatrixView<double> sub = m.submatrix(2, 3, 3, 5);
  CHECK_TRUE(!sub.is_contiguous());
  CHECK_CLOSE(sub(2, 4), 9.25, 1e-15, "MatrixView submatrix");
  std::printf("  [PASS] Arena & Tensor 64B alignment, slab growth, and views\n");
}

// -----------------------------------------------------------------------------
// 2. Linalg Tests: BLAS, LU slogdet_and_inv, Sherman-Morrison, Cholesky, Eigh, SVD
// -----------------------------------------------------------------------------
void test_linalg() {
  std::printf("=== 2. Testing Linalg (GEMM, LU slogdet+inv, Sherman-Morrison, Cholesky, Eigh, SVD) ===\n");
  PCG64 rng(123456789ULL);
  Arena arena(2ULL << 20);

  // 2a. GEMM float & double with Transposes
  {
    Tensor<double> A({5, 7}), B({9, 7}), C({5, 9});
    rng.fill_normal(A.data(), A.size());
    rng.fill_normal(B.data(), B.size());
    linalg::gemm(A.matrix_view(), B.matrix_view(), C.matrix_view(), 1.5, 0.0, linalg::Transpose::kNoTrans,
                 linalg::Transpose::kTrans);
    for (std::size_t i = 0; i < 5; ++i) {
      for (std::size_t j = 0; j < 9; ++j) {
        double ref = 0.0;
        for (std::size_t k = 0; k < 7; ++k)
          ref += 1.5 * A(i, k) * B(j, k);
        CHECK_CLOSE(C(i, j), ref, 1e-13, "dgemm NT");
      }
    }
  }

  // 2b. slogdet & slogdet_and_inv across N = 1, 2, 3, 4, 8, 17, 36 + extreme underflow scaling!
  for (std::size_t N : {std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(4), std::size_t(8), std::size_t(17),
                        std::size_t(36)}) {
    Tensor<double> A({N, N}), B({N, N}), AB({N, N}), A_inv({N, N}), I_chk({N, N});
    for (std::size_t i = 0; i < N * N; ++i) {
      A[i] = rng.normal();
      B[i] = rng.normal();
    }
    for (std::size_t i = 0; i < N; ++i) {
      A(i, i) += 2.0;
      B(i, i) -= 2.0;
    }
    linalg::gemm(A.matrix_view(), B.matrix_view(), AB.matrix_view());

    const auto sd_a = linalg::slogdet_and_inv(A.matrix_view(), A_inv.matrix_view(), &arena);
    const auto sd_a_only = linalg::slogdet(A.matrix_view(), &arena);
    const auto sd_b = linalg::slogdet(B.matrix_view(), &arena);
    const auto sd_ab = linalg::slogdet(AB.matrix_view(), &arena);

    CHECK_TRUE(sd_a.info == 0);
    CHECK_CLOSE(sd_a.sign, sd_a_only.sign, 1e-15, "slogdet sign consistency");
    CHECK_CLOSE(sd_a.logabsdet, sd_a_only.logabsdet, 1e-12, "slogdet val consistency");
    CHECK_CLOSE(sd_a.sign * sd_b.sign, sd_ab.sign, 1e-15, "det(AB) sign");
    CHECK_CLOSE(sd_a.logabsdet + sd_b.logabsdet, sd_ab.logabsdet, 1e-11, "log|det(AB)|");

    linalg::gemm(A.matrix_view(), A_inv.matrix_view(), I_chk.matrix_view());
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        CHECK_CLOSE(I_chk(i, j), (i == j) ? 1.0 : 0.0, 1e-12, "A * A_inv == I");
      }
    }
  }

  // Extreme scaling check on 2x2 (1e-200 where naive a*d - b*c underflows to 0.0!):
  {
    Tensor<double> A_tiny({2, 2}), A_tiny_inv({2, 2});
    const double s = 1e-200;
    A_tiny(0, 0) = 3.0 * s;
    A_tiny(0, 1) = 1.0 * s;
    A_tiny(1, 0) = 2.0 * s;
    A_tiny(1, 1) = 5.0 * s;
    const auto sd = linalg::slogdet_and_inv(A_tiny.matrix_view(), A_tiny_inv.matrix_view());
    CHECK_CLOSE(sd.sign, 1.0, 1e-15, "2x2 tiny sign");
    CHECK_CLOSE(sd.logabsdet, std::log(13.0) + 2.0 * std::log(s), 1e-12, "2x2 tiny logabsdet");
  }
  std::printf("  [PASS] LU slogdet & slogdet_and_inv (N=1..36 + 1e-200 underflow guard)\n");

  // 2c. Sherman-Morrison general, row-update (single-electron move!), and col-update
  for (std::size_t N : {std::size_t(1), std::size_t(2), std::size_t(7), std::size_t(16)}) {
    Tensor<double> A({N, N}), A_inv({N, N});
    rng.fill_normal(A.data(), N * N);
    for (std::size_t i = 0; i < N; ++i)
      A(i, i) += 2.5;
    auto sd0 = linalg::slogdet_and_inv(A.matrix_view(), A_inv.matrix_view(), &arena);

    // Chained single-electron row replacements:
    double running_sign = sd0.sign;
    double running_logdet = sd0.logabsdet;
    for (std::size_t step = 0; step < 5; ++step) {
      const std::size_t r_idx = step % N;
      std::vector<double> new_row(N);
      rng.fill_normal(new_row.data(), N);
      new_row[r_idx] += 2.0;

      const double r_fast = linalg::sherman_morrison_row_ratio(A_inv.matrix_view(), r_idx, new_row.data());
      const double r_upd = linalg::sherman_morrison_row_update(A_inv.matrix_view(), r_idx, new_row.data());
      CHECK_CLOSE(r_fast, r_upd, 1e-13, "SM row ratio vs update");

      for (std::size_t j = 0; j < N; ++j)
        A(r_idx, j) = new_row[j];
      running_sign *= (r_upd >= 0.0 ? 1.0 : -1.0);
      running_logdet += std::log(std::abs(r_upd));

      Tensor<double> ref_inv({N, N});
      const auto sd_ref = linalg::slogdet_and_inv(A.matrix_view(), ref_inv.matrix_view(), &arena);
      CHECK_CLOSE(running_sign, sd_ref.sign, 1e-15, "SM row sign");
      CHECK_CLOSE(running_logdet, sd_ref.logabsdet, 1e-11, "SM row logabsdet");
      for (std::size_t i = 0; i < N * N; ++i) {
        CHECK_CLOSE(A_inv[i], ref_inv[i], 1e-11, "SM row inverse");
      }
    }

    // Column replacement + general u v^T update:
    const std::size_t c_idx = N / 2;
    std::vector<double> new_col(N);
    rng.fill_normal(new_col.data(), N);
    new_col[c_idx] += 2.0;
    const double rc1 = linalg::sherman_morrison_col_ratio(A_inv.matrix_view(), c_idx, new_col.data());
    const double rc2 = linalg::sherman_morrison_col_update(A_inv.matrix_view(), c_idx, new_col.data());
    CHECK_CLOSE(rc1, rc2, 1e-13, "SM col ratio vs update");
    for (std::size_t i = 0; i < N; ++i)
      A(i, c_idx) = new_col[i];

    std::vector<double> u(N), v(N);
    rng.fill_normal(u.data(), N, 0.0, 0.3);
    rng.fill_normal(v.data(), N, 0.0, 0.3);
    const double rg1 = linalg::sherman_morrison_ratio(A_inv.matrix_view(), u.data(), v.data());
    const double rg2 = linalg::sherman_morrison_update(A_inv.matrix_view(), u.data(), v.data());
    CHECK_CLOSE(rg1, rg2, 1e-13, "SM general ratio vs update");
    linalg::ger(N, N, 1.0, u.data(), v.data(), A.data(), N);

    Tensor<double> ref_inv({N, N});
    linalg::slogdet_and_inv(A.matrix_view(), ref_inv.matrix_view(), &arena);
    for (std::size_t i = 0; i < N * N; ++i) {
      CHECK_CLOSE(A_inv[i], ref_inv[i], 1e-11, "SM col+general inverse");
    }
  }
  std::printf("  [PASS] Sherman-Morrison O(N)/O(N^2) row, col, and general rank-1 updates\n");

  // 2d. Cholesky solve (SPRING / minSR Gram system G = O O^T + lambda I)
  {
    const std::size_t Nw = 64;
    const std::size_t Np = 128;
    const double damping = 1e-3;
    Tensor<double> O({Nw, Np}), G({Nw, Nw}), B({Nw, 4}), X({Nw, 4}), Res({Nw, 4});
    rng.fill_normal(O.data(), O.size(), 0.0, 0.2);
    rng.fill_normal(B.data(), B.size());
    linalg::gemm(O.matrix_view(), O.matrix_view(), G.matrix_view(), 1.0, 0.0, linalg::Transpose::kNoTrans,
                 linalg::Transpose::kTrans);

    const int info = linalg::cholesky_solve(G.matrix_view(), B.matrix_view(), X.matrix_view(), damping, &arena);
    CHECK_TRUE(info == 0);
    for (std::size_t i = 0; i < Nw; ++i)
      G(i, i) += damping;
    linalg::gemm(G.matrix_view(), X.matrix_view(), Res.matrix_view());
    for (std::size_t i = 0; i < B.size(); ++i) {
      CHECK_CLOSE(Res[i], B[i], 1e-11, "Cholesky multi-RHS residual");
    }

    std::vector<double> b_vec(Nw), x_vec(Nw), r_vec(Nw);
    rng.fill_normal(b_vec.data(), Nw);
    // Pass G (already includes damping) with damping=0:
    CHECK_TRUE(linalg::cholesky_solve_vec(G.matrix_view(), b_vec.data(), x_vec.data(), 0.0, &arena) == 0);
    linalg::gemv(linalg::Transpose::kNoTrans, G.matrix_view(), x_vec.data(), r_vec.data());
    for (std::size_t i = 0; i < Nw; ++i) {
      CHECK_CLOSE(r_vec[i], b_vec[i], 1e-11, "Cholesky vec residual");
    }
  }
  std::printf("  [PASS] Cholesky solve (`dpotrf` + `dpotrs`/`dtrsm`) for SPRING Gram systems\n");

  // 2e. Symmetric eigensolve (`dsyevd`) & Thin SVD (`dgesvd`)
  {
    const std::size_t N = 20;
    Tensor<double> M({N, N}), Sym({N, N}), V({N, N}), AV({N, N}), VtV({N, N});
    std::vector<double> w(N);
    rng.fill_normal(M.data(), M.size());
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        Sym(i, j) = 0.5 * (M(i, j) + M(j, i));
      }
    }
    CHECK_TRUE(linalg::eigh_symmetric(Sym.matrix_view(), w.data(), V.matrix_view(), &arena) == 0);
    for (std::size_t i = 1; i < N; ++i)
      CHECK_TRUE(w[i] >= w[i - 1]);
    linalg::gemm(Sym.matrix_view(), V.matrix_view(), AV.matrix_view());
    linalg::gemm(V.matrix_view(), V.matrix_view(), VtV.matrix_view(), 1.0, 0.0, linalg::Transpose::kTrans,
                 linalg::Transpose::kNoTrans);
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t k = 0; k < N; ++k) {
        CHECK_CLOSE(AV(i, k), V(i, k) * w[k], 1e-12, "dsyevd A*V == V*diag(w)");
        CHECK_CLOSE(VtV(i, k), (i == k) ? 1.0 : 0.0, 1e-12, "dsyevd V^T*V == I");
      }
    }

    for (auto [rows, cols] :
         {std::pair<std::size_t, std::size_t>{24, 10}, std::pair<std::size_t, std::size_t>{10, 24}}) {
      const std::size_t K = std::min(rows, cols);
      Tensor<double> A({rows, cols}), U({rows, K}), Vt({K, cols}), US({rows, K}), Rec({rows, cols});
      std::vector<double> S(K);
      rng.fill_normal(A.data(), A.size());
      CHECK_TRUE(linalg::svd_thin(A.matrix_view(), U.matrix_view(), S.data(), Vt.matrix_view(), &arena) == 0);
      for (std::size_t k = 1; k < K; ++k)
        CHECK_TRUE(S[k] <= S[k - 1]);
      for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t k = 0; k < K; ++k)
          US(i, k) = U(i, k) * S[k];
      }
      linalg::gemm(US.matrix_view(), Vt.matrix_view(), Rec.matrix_view());
      for (std::size_t i = 0; i < A.size(); ++i) {
        CHECK_CLOSE(Rec[i], A[i], 1e-12, "dgesvd U*S*Vt == A");
      }
    }
  }
  std::printf("  [PASS] Symmetric eigensolve (`dsyevd`) & Thin SVD (`dgesvd`)\n");
}

// -----------------------------------------------------------------------------
// 3. Forward-Laplacian Jet Engine Finite-Difference Verification (< 1e-9!)
// -----------------------------------------------------------------------------
void test_jets_finite_difference() {
  std::printf("=== 3. Verifying ALL Forward-Laplacian Jet Ops vs Central Finite Differences (< 1e-9) ===\n");
  PCG64 rng(987654321ULL);
  Arena arena(16ULL << 20);

  const std::size_t Ne = 4;
  const std::size_t D = 3 * Ne;  // 12 coordinates
  std::vector<double> r0(D);
  rng.fill_normal(r0.data(), D, 0.0, 0.8);

  // Curved input generator parameters for [T=5, C=12]:
  const std::size_t T = 5;
  const std::size_t C = 12;
  Tensor<double> W_curve_a({D, T * C}), W_curve_b({D, T * C});
  std::vector<double> b_curve_a(T * C), b_curve_b(T * C);
  rng.fill_normal(W_curve_a.data(), W_curve_a.size(), 0.0, 0.35);
  rng.fill_normal(W_curve_b.data(), W_curve_b.size(), 0.0, 0.35);
  rng.fill_normal(b_curve_a.data(), b_curve_a.size(), 0.0, 0.5);
  rng.fill_normal(b_curve_b.data(), b_curve_b.size(), 0.0, 0.5);

  // 3a. `linear_jet` (token-batched single GEMM)
  {
    const std::size_t C_out = 9;
    Tensor<double> W({C, C_out});
    std::vector<double> b(C_out);
    rng.fill_normal(W.data(), W.size(), 0.0, 0.4);
    rng.fill_normal(b.data(), b.size(), 0.0, 0.3);

    verify_jet_against_central_fd("linear_jet [T=5, 12->9]", r0, T, C_out,
                                  [&](const double* r, jet::JetView<double> out) {
                                    jet::Jet<double> x(D, T, C, false);
                                    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
                                    jet::linear_jet(x, W.matrix_view(), b.data(), out);
                                  });
  }

  // 3b. Elementwise AVX-512 nonlinearities (including in-place aliasing!)
  verify_jet_against_central_fd("tanh_jet (in-place)", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, out);
    jet::tanh_jet(out, out);
  });

  verify_jet_against_central_fd("silu_jet (in-place)", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, out);
    jet::silu_jet(out, out);
  });

  verify_jet_against_central_fd("gelu_jet", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    jet::Jet<double> x(D, T, C, false);
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
    jet::gelu_jet(x, out);
  });

  verify_jet_against_central_fd("softplus_jet", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    jet::Jet<double> x(D, T, C, false);
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
    jet::softplus_jet(x, out);
  });

  verify_jet_against_central_fd("exp_jet", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    jet::Jet<double> x(D, T, C, false);
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
    jet::exp_jet(x, out);
  });

  verify_jet_against_central_fd("log_jet", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    jet::Jet<double> x(D, T, C, false);
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x, 3.5);
    jet::log_jet(x, out);
  });

  // 3c. `mul_jet`, `matmul_jet`, `l2_norm_3d_jet`
  verify_jet_against_central_fd("mul_jet", r0, T, C, [&](const double* r, jet::JetView<double> out) {
    jet::Jet<double> a(D, T, C, false), b(D, T, C, false);
    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, a);
    build_curved_input_jet(r, D, T, C, W_curve_b, b_curve_b, b);
    jet::mul_jet(a, b, out);
  });

  {
    const std::size_t M_a = 4, K_ab = 6, N_b = 5;
    Tensor<double> Wa({D, M_a * K_ab}), Wb({D, N_b * K_ab});
    std::vector<double> ba(M_a * K_ab), bb(N_b * K_ab);
    rng.fill_normal(Wa.data(), Wa.size(), 0.0, 0.3);
    rng.fill_normal(Wb.data(), Wb.size(), 0.0, 0.3);
    rng.fill_normal(ba.data(), ba.size(), 0.0, 0.2);
    rng.fill_normal(bb.data(), bb.size(), 0.0, 0.2);

    verify_jet_against_central_fd("matmul_jet (A * B^T)", r0, M_a, N_b, [&](const double* r, jet::JetView<double> out) {
      jet::Jet<double> A(D, M_a, K_ab, false), B(D, N_b, K_ab, false);
      build_curved_input_jet(r, D, M_a, K_ab, Wa, ba, A);
      build_curved_input_jet(r, D, N_b, K_ab, Wb, bb, B);
      jet::matmul_jet(A, B, linalg::Transpose::kTrans, 0.7, out, &arena);
    });
  }

  {
    Tensor<double> W3({D, Ne * 3});
    std::vector<double> b3(Ne * 3);
    rng.fill_normal(W3.data(), W3.size(), 0.0, 0.3);
    rng.fill_normal(b3.data(), b3.size(), 0.8, 0.2);
    verify_jet_against_central_fd("l2_norm_3d_jet", r0, Ne, 1, [&](const double* r, jet::JetView<double> out) {
      jet::Jet<double> v3(D, Ne, 3, false);
      build_curved_input_jet(r, D, Ne, 3, W3, b3, v3, 1.5);
      jet::l2_norm_3d_jet(v3, out);
    });
  }

  // 3d. `layernorm_jet` & `softmax_jet`
  {
    std::vector<double> gamma(C), beta(C);
    rng.fill_normal(gamma.data(), C, 1.0, 0.25);
    rng.fill_normal(beta.data(), C, 0.0, 0.2);
    verify_jet_against_central_fd("layernorm_jet [T=5, C=12]", r0, T, C,
                                  [&](const double* r, jet::JetView<double> out) {
                                    jet::Jet<double> x(D, T, C, false);
                                    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
                                    jet::layernorm_jet(x, gamma.data(), beta.data(), 1e-5, out);
                                  });

    verify_jet_against_central_fd("softmax_jet [T=5, K=12]", r0, T, C, [&](const double* r, jet::JetView<double> out) {
      jet::Jet<double> x(D, T, C, false);
      build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
      jet::softmax_jet(x, out);
    });
  }

  // 3e. `attention_jet` (Multi-Head Self-Attention for Psiformer!)
  {
    const std::size_t H = 3;
    const std::size_t dh = 4;
    const std::size_t qkv_d = H * dh;  // 12
    const std::size_t out_c = 10;
    Tensor<double> Wq({C, qkv_d}), Wk({C, qkv_d}), Wv({C, qkv_d}), Wout({qkv_d, out_c});
    rng.fill_normal(Wq.data(), Wq.size(), 0.0, 0.35);
    rng.fill_normal(Wk.data(), Wk.size(), 0.0, 0.35);
    rng.fill_normal(Wv.data(), Wv.size(), 0.0, 0.35);
    rng.fill_normal(Wout.data(), Wout.size(), 0.0, 0.35);

    verify_jet_against_central_fd("attention_jet [T=5, H=3, d=4]", r0, T, out_c,
                                  [&](const double* r, jet::JetView<double> out) {
                                    jet::Jet<double> x(D, T, C, false);
                                    build_curved_input_jet(r, D, T, C, W_curve_a, b_curve_a, x);
                                    jet::attention_jet(x, x, x, Wq.matrix_view(), Wk.matrix_view(), Wv.matrix_view(),
                                                       Wout.matrix_view(), H, dh, out, &arena);
                                  });
  }

  // 3f. `slater_slogdet_jet` across N = 1, 2, 4, 7 + Reverse-Mode Parameter VJP `A_bar = A^{-T}`!
  for (std::size_t N_orb : {std::size_t(1), std::size_t(2), std::size_t(4), std::size_t(7)}) {
    Tensor<double> W_orb({D, N_orb * N_orb});
    std::vector<double> b_orb(N_orb * N_orb);
    rng.fill_normal(W_orb.data(), W_orb.size(), 0.0, 0.25);
    rng.fill_normal(b_orb.data(), b_orb.size(), 0.0, 0.2);
    for (std::size_t i = 0; i < N_orb; ++i)
      b_orb[i * N_orb + i] += 2.2;  // keep away from nodal 0

    const std::string label = "slater_slogdet_jet [N=" + std::to_string(N_orb) + "]";
    verify_jet_against_central_fd(label.c_str(), r0, 1, 1, [&](const double* r, jet::JetView<double> out) {
      jet::Jet<double> A_jet(D, 1, N_orb * N_orb, false);
      build_curved_input_jet(r, D, 1, N_orb * N_orb, W_orb, b_orb, A_jet);
      jet::SlaterSlogdetJetOutput sd;
      jet::slater_slogdet_jet(A_jet, N_orb, sd, &arena);
      out.val_ptr()[0] = sd.logabsdet;
      for (std::size_t d = 0; d < D; ++d)
        out.grad_ptr(d)[0] = sd.grad[d];
      out.lap_ptr()[0] = sd.lap;
    });

    // Also verify reverse-mode VJP `grad_A_bar = d(ln|det A|)/dA == A^{-T}` to < 1e-11!
    jet::Jet<double> A_jet(D, 1, N_orb * N_orb, false);
    build_curved_input_jet(r0.data(), D, 1, N_orb * N_orb, W_orb, b_orb, A_jet);
    jet::SlaterSlogdetJetOutput sd0;
    jet::slater_slogdet_jet(A_jet, N_orb, sd0, &arena);

    Tensor<double> A_mat({N_orb, N_orb});
    std::copy(A_jet.val_ptr(), A_jet.val_ptr() + N_orb * N_orb, A_mat.data());
    const double eps_p = 2e-4;
    for (std::size_t i = 0; i < N_orb; ++i) {
      for (std::size_t j = 0; j < N_orb; ++j) {
        const double orig = A_mat(i, j);
        A_mat(i, j) = orig + eps_p;
        const double lp1 = linalg::slogdet(A_mat.matrix_view(), &arena).logabsdet;
        A_mat(i, j) = orig - eps_p;
        const double lm1 = linalg::slogdet(A_mat.matrix_view(), &arena).logabsdet;
        A_mat(i, j) = orig + 2.0 * eps_p;
        const double lp2 = linalg::slogdet(A_mat.matrix_view(), &arena).logabsdet;
        A_mat(i, j) = orig - 2.0 * eps_p;
        const double lm2 = linalg::slogdet(A_mat.matrix_view(), &arena).logabsdet;
        A_mat(i, j) = orig;
        const double fd_vjp = (-lp2 + 8.0 * lp1 - 8.0 * lm1 + lm2) / (12.0 * eps_p);
        CHECK_CLOSE(sd0.grad_A_bar(i, j), fd_vjp, 1e-11, "slater_slogdet_jet VJP A_bar");
      }
    }
  }
  std::printf("  [PASS] slater_slogdet_jet reverse-mode parameter sensitivity `A_bar = A^{-T}` (< 1e-10)\n");

  // 3g. Multi-determinant `logdet_matmul_jet` (mixed signs + weights + VJP!)
  {
    const std::size_t K_det = 4;
    const std::size_t N_orb = 4;
    std::vector<Tensor<double>> W_dets(K_det);
    std::vector<std::vector<double>> b_dets(K_det);
    std::vector<double> det_weights = {0.8, -0.45, 0.3, 0.55};
    for (std::size_t k = 0; k < K_det; ++k) {
      W_dets[k].resize({D, N_orb * N_orb});
      b_dets[k].resize(N_orb * N_orb);
      rng.fill_normal(W_dets[k].data(), W_dets[k].size(), 0.0, 0.25);
      rng.fill_normal(b_dets[k].data(), b_dets[k].size(), 0.0, 0.2);
      for (std::size_t i = 0; i < N_orb; ++i)
        b_dets[k][i * N_orb + i] += 2.0 + 0.2 * k;
    }

    verify_jet_against_central_fd("logdet_matmul_jet [K=4 dets]", r0, 1, 1,
                                  [&](const double* r, jet::JetView<double> out) {
                                    std::vector<jet::SlaterSlogdetJetOutput> dets(K_det);
                                    for (std::size_t k = 0; k < K_det; ++k) {
                                      jet::Jet<double> Ak(D, 1, N_orb * N_orb, false);
                                      build_curved_input_jet(r, D, 1, N_orb * N_orb, W_dets[k], b_dets[k], Ak);
                                      jet::slater_slogdet_jet(Ak, N_orb, dets[k], &arena);
                                    }
                                    jet::SlaterSlogdetJetOutput total;
                                    jet::logdet_matmul_jet(dets.data(), K_det, det_weights.data(), total);
                                    out.val_ptr()[0] = total.logabsdet;
                                    for (std::size_t d = 0; d < D; ++d)
                                      out.grad_ptr(d)[0] = total.grad[d];
                                    out.lap_ptr()[0] = total.lap;
                                  });
  }

  // 3h. End-to-End Composed Mini-Psiformer Wavefunction Pipeline (`log|Psi(r)|`)!
  {
    const std::size_t H = 2, dh = 8, embed = 16;
    Tensor<double> W_in({4, embed}), Wq({embed, embed}), Wk({embed, embed}), Wv({embed, embed});
    Tensor<double> Wout({embed, embed}), W_mlp1({embed, 24}), W_mlp2({24, embed}), W_orb({embed, Ne});
    std::vector<double> b_in(embed), b_mlp1(24), b_mlp2(embed), b_orb(Ne);
    std::vector<double> ln1_g(embed), ln1_b(embed), ln2_g(embed), ln2_b(embed);
    for (auto* t : {&W_in, &Wq, &Wk, &Wv, &Wout, &W_mlp1, &W_mlp2, &W_orb}) {
      rng.fill_normal(t->data(), t->size(), 0.0, 0.3);
    }
    for (auto* v : {&b_in, &b_mlp1, &b_mlp2, &b_orb, &ln1_b, &ln2_b}) {
      rng.fill_normal(v->data(), v->size(), 0.0, 0.15);
    }
    rng.fill_normal(ln1_g.data(), embed, 1.0, 0.1);
    rng.fill_normal(ln2_g.data(), embed, 1.0, 0.1);

    // Ensure non-zero electron-nucleus distances at r0:
    std::vector<double> r_mol = {0.7, -0.3, 0.4, -0.6, 0.8, 0.2, 0.3, 0.5, -0.9, -0.5, -0.7, -0.4};

    verify_jet_against_central_fd("End-to-End Mini-Psiformer log|Psi|", r_mol, 1, 1,
                                  [&](const double* r, jet::JetView<double> out) {
                                    ArenaScope s(arena);
                                    // 1. Coordinate jet [Ne, 3] + electron-origin distance [Ne, 1] -> concat [Ne, 4]
                                    jet::JetView<double> r_jet = jet::make_arena_jet(arena, D, 1, D, true);
                                    jet::seed_coordinates_jet(r, D, r_jet);
                                    jet::JetView<double> r_tok = r_jet.reshape_tokens(Ne, 3);
                                    jet::JetView<double> r_norm = jet::make_arena_jet(arena, D, Ne, 1, false);
                                    jet::l2_norm_3d_jet(r_tok, r_norm);

                                    jet::ConstJetView feats_in[2] = {r_tok, r_norm};
                                    jet::JetView<double> feats = jet::make_arena_jet(arena, D, Ne, 4, false);
                                    jet::concat_channels_jet(feats_in, 2, feats);

                                    // 2. Input embedding + SiLU
                                    jet::JetView<double> h = jet::make_arena_jet(arena, D, Ne, embed, false);
                                    jet::linear_jet(feats, W_in.matrix_view(), b_in.data(), h);
                                    jet::silu_jet(h, h);

                                    // 3. Self-attention + residual + LayerNorm
                                    jet::JetView<double> attn = jet::make_arena_jet(arena, D, Ne, embed, false);
                                    jet::attention_jet(h, h, h, Wq.matrix_view(), Wk.matrix_view(), Wv.matrix_view(),
                                                       Wout.matrix_view(), H, dh, attn, &arena);
                                    jet::axpy_jet(1.0, attn, h);
                                    jet::JetView<double> h_ln1 = jet::make_arena_jet(arena, D, Ne, embed, false);
                                    jet::layernorm_jet(h, ln1_g.data(), ln1_b.data(), 1e-5, h_ln1);

                                    // 4. MLP (Linear -> tanh -> Linear -> tanh) + residual + LayerNorm
                                    jet::JetView<double> mlp1 = jet::make_arena_jet(arena, D, Ne, 24, false);
                                    jet::JetView<double> mlp2 = jet::make_arena_jet(arena, D, Ne, embed, false);
                                    jet::linear_jet(h_ln1, W_mlp1.matrix_view(), b_mlp1.data(), mlp1);
                                    jet::tanh_jet(mlp1, mlp1);
                                    jet::linear_jet(mlp1, W_mlp2.matrix_view(), b_mlp2.data(), mlp2);
                                    jet::tanh_jet(mlp2, mlp2);
                                    jet::axpy_jet(1.0, mlp2, h_ln1);
                                    jet::JetView<double> h_ln2 = jet::make_arena_jet(arena, D, Ne, embed, false);
                                    jet::layernorm_jet(h_ln1, ln2_g.data(), ln2_b.data(), 1e-5, h_ln2);

                                    // 5. Orbital head + isotropic exponential envelope exp(-0.5 * |r_i|) -> Slater
                                    // slogdet!
                                    jet::JetView<double> orb = jet::make_arena_jet(arena, D, Ne, Ne, false);
                                    jet::linear_jet(h_ln2, W_orb.matrix_view(), b_orb.data(), orb);
                                    // Add diagonal bias for strong conditioning:
                                    for (std::size_t i = 0; i < Ne; ++i)
                                      orb.val_matrix()(i, i) += 1.5;

                                    jet::SlaterSlogdetJetOutput sd;
                                    jet::slater_slogdet_jet(orb.reshape_tokens(1, Ne * Ne), Ne, sd, &arena);
                                    out.val_ptr()[0] = sd.logabsdet;
                                    for (std::size_t d = 0; d < D; ++d)
                                      out.grad_ptr(d)[0] = sd.grad[d];
                                    out.lap_ptr()[0] = sd.lap;
                                  });
  }
}

// -----------------------------------------------------------------------------
// 4. RNG & OpenMP Parallel Walker Executor Tests
// -----------------------------------------------------------------------------
void test_rng_and_parallel() {
  std::printf("=== 4. Testing Deterministic PCG64 RNG & OpenMP Parallel Walker Executor ===\n");
  // PCG-XSL-RR-128/64 reference sequence. This catches both the output
  // projection and accidental compiler-dependent seed initialization.
  {
    PCG64 reference_rng(123456789ULL);
    constexpr std::uint64_t kExpected[] = {
        0x1106C6668E2C3A13ULL,
        0x39B6B81155F0CB08ULL,
        0x99FAE8DE88AEB806ULL,
        0x05DBD192DD280C3AULL,
    };
    for (const std::uint64_t expected : kExpected) {
      CHECK_TRUE(reference_rng.next_u64() == expected);
    }
  }
  PCG64 r1 = PCG64::for_walker(42ULL, 10ULL, 7ULL);
  PCG64 r2 = PCG64::for_walker(42ULL, 10ULL, 7ULL);
  PCG64 r3 = PCG64::for_walker(42ULL, 10ULL, 8ULL);

  for (int i = 0; i < 100; ++i) {
    const std::uint64_t a = r1.next_u64();
    const std::uint64_t b = r2.next_u64();
    CHECK_TRUE(a == b);
  }
  CHECK_TRUE(r1.next_u64() != r3.next_u64());

  // Check empirical moments of normal() & SO(3) Haar rotation matrices
  double sum = 0.0, sum2 = 0.0;
  constexpr int kSamples = 200000;
  for (int i = 0; i < kSamples; ++i) {
    const double z = r1.normal();
    sum += z;
    sum2 += z * z;
  }
  const double mean = sum / kSamples;
  const double var = sum2 / kSamples - mean * mean;
  CHECK_TRUE(std::abs(mean) < 0.02);
  CHECK_TRUE(std::abs(var - 1.0) < 0.02);

  for (int k = 0; k < 50; ++k) {
    double R[9];
    r1.random_so3(R);
    Tensor<double> Rm({3, 3}), RtR({3, 3});
    std::copy(R, R + 9, Rm.data());
    linalg::gemm(Rm.matrix_view(), Rm.matrix_view(), RtR.matrix_view(), 1.0, 0.0, linalg::Transpose::kTrans,
                 linalg::Transpose::kNoTrans);
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        CHECK_CLOSE(RtR(i, j), (i == j) ? 1.0 : 0.0, 1e-14, "SO(3) orthogonality");
      }
    }
    const auto sd = linalg::slogdet(Rm.matrix_view());
    CHECK_CLOSE(sd.sign * std::exp(sd.logabsdet), 1.0, 1e-14, "SO(3) det == +1");
  }

  // Verify bit-for-bit thread-count invariance of `parallel_reduce_walkers` (1 vs 8 vs 56 threads!)
  const std::size_t num_walkers = 256;
  auto walker_job = [](std::size_t w, Arena& arena, PCG64& rng) -> double {
    MatrixView<double> A = make_arena_matrix<double>(arena, 6, 6, false);
    MatrixView<double> A_inv = make_arena_matrix<double>(arena, 6, 6, false);
    rng.fill_normal(A.data(), 36);
    for (std::size_t i = 0; i < 6; ++i)
      A(i, i) += 3.0 + 0.01 * static_cast<double>(w);
    const auto sd = linalg::slogdet_and_inv(A, A_inv, &arena);
    return sd.logabsdet;
  };
  auto sum_op = [](double a, double b) { return a + b; };

  const double sum_1t =
      parallel_reduce_walkers<double>(num_walkers, 2026ULL, 5ULL, 0.0, walker_job, sum_op, global_arena_pool(), 1);
  const double sum_8t =
      parallel_reduce_walkers<double>(num_walkers, 2026ULL, 5ULL, 0.0, walker_job, sum_op, global_arena_pool(), 8);
  const double sum_max = parallel_reduce_walkers<double>(num_walkers, 2026ULL, 5ULL, 0.0, walker_job, sum_op,
                                                         global_arena_pool(), std::min(56, max_threads()));

  CHECK_TRUE(sum_1t == sum_8t);
  CHECK_TRUE(sum_1t == sum_max);
  std::printf("  [PASS] PCG64 moments, SO(3) rotations, and bit-exact 1T vs 8T vs %dT walker reduction\n",
              std::min(56, max_threads()));
}

// -----------------------------------------------------------------------------
// 5. Reverse-Mode VJP (< 1e-10) & Shared Interfaces (system.hpp, wavefunction.hpp)
// -----------------------------------------------------------------------------

/// Verify directional derivative `dot(grad_exact, delta)` or full vector gradient against 5-point
/// O(h^4) central finite differences of scalar objective `f(vec) = dot(cotangent, op(vec))`.
double verify_vjp_vector_fd(const char* name,
                            std::vector<double>& vec,
                            const double* grad_exact,
                            const std::function<double()>& scalar_loss_fn,
                            double tol = 1e-10,
                            double h = 2e-4) {
  double max_err = 0.0;
  for (std::size_t i = 0; i < vec.size(); ++i) {
    const double orig = vec[i];
    vec[i] = orig + h;
    const double fp1 = scalar_loss_fn();
    vec[i] = orig - h;
    const double fm1 = scalar_loss_fn();
    vec[i] = orig + 2.0 * h;
    const double fp2 = scalar_loss_fn();
    vec[i] = orig - 2.0 * h;
    const double fm2 = scalar_loss_fn();
    vec[i] = orig;

    const double g_fd = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
    const double scale = std::max(1.0, std::max(std::abs(grad_exact[i]), std::abs(g_fd)));
    max_err = std::max(max_err, std::abs(grad_exact[i] - g_fd) / scale);
    CHECK_CLOSE(grad_exact[i], g_fd, tol, name);
  }
  return max_err;
}

class TestKfacCollector final : public ferminet::KfacBlockAccumulator {
 public:
  explicit TestKfacCollector(const std::vector<ferminet::ParamBlockMeta>& blocks)
      : blocks_(blocks), A(blocks.size()), G(blocks.size()), diag(blocks.size()) {
    for (std::size_t b = 0; b < blocks.size(); ++b) {
      if (blocks[b].kfac_type == ferminet::ParamBlockType::DenseKronecker ||
          blocks[b].kfac_type == ferminet::ParamBlockType::RepeatedDenseKronecker) {
        const std::size_t da = blocks[b].in_dim + (blocks[b].has_bias ? 1 : 0);
        const std::size_t dg = blocks[b].out_dim;
        A[b].resize({da, da}, true);
        G[b].resize({dg, dg}, true);
      } else {
        diag[b].assign(blocks[b].size, 0.0);
      }
    }
  }

  void accumulate_dense(std::size_t block_idx,
                        ConstMatrixView X,
                        bool has_bias,
                        ConstMatrixView dY_re,
                        ConstMatrixView dY_im) override {
    vjp::accumulate_kronecker_stats(X, has_bias, dY_re, dY_im, A[block_idx].matrix_view(), G[block_idx].matrix_view(),
                                    1.0, 2.0);
  }

  void accumulate_diagonal(std::size_t block_idx,
                           const double* dparam_re,
                           const double* dparam_im,
                           std::size_t n) override {
    for (std::size_t i = 0; i < n; ++i) {
      const double re = dparam_re[i];
      const double im = (dparam_im != nullptr) ? dparam_im[i] : 0.0;
      diag[block_idx][i] += 2.0 * (re * re + im * im);
    }
  }

  const std::vector<ferminet::ParamBlockMeta>& blocks_;
  std::vector<Tensor<double>> A;
  std::vector<Tensor<double>> G;
  std::vector<std::vector<double>> diag;
};

/// Concrete mock Wavefunction exercising `system.hpp`, `wavefunction.hpp`, `jet.hpp`, and `vjp.hpp`
/// together: `R [Ne, 3] -> Linear1(3 -> H) + b1 -> tanh -> Linear2(H -> Ne) -> +1.8*I -> slogdet`.
class MockNeuralSlaterWavefunction final : public ferminet::Wavefunction {
 public:
  MockNeuralSlaterWavefunction(ferminet::SystemSpec sys, std::size_t hidden, PCG64& rng)
      : sys_(std::move(sys)), ne_(sys_.num_electrons()), hidden_(hidden) {
    // Layout in flat `theta_`: [W1 (3 x H), b1 (H), W2 (H x Ne)]
    const std::size_t sz_w1 = 3 * hidden_;
    const std::size_t sz_b1 = hidden_;
    const std::size_t sz_w2 = hidden_ * ne_;
    theta_.resize(sz_w1 + sz_b1 + sz_w2);
    rng.fill_normal(theta_.data(), theta_.size(), 0.0, 0.3);

    ferminet::ParamBlockMeta b0;
    b0.name = "layer1";
    b0.offset = 0;
    b0.size = sz_w1 + sz_b1;
    b0.in_dim = 3;
    b0.out_dim = hidden_;
    b0.repeat_count = ne_;
    b0.has_bias = true;
    b0.bias_offset = sz_w1;
    b0.weight_decay = true;
    b0.kfac_type = ferminet::ParamBlockType::RepeatedDenseKronecker;
    b0.shape = {3, hidden_};

    ferminet::ParamBlockMeta b1;
    b1.name = "orbital";
    b1.offset = sz_w1 + sz_b1;
    b1.size = sz_w2;
    b1.in_dim = hidden_;
    b1.out_dim = ne_;
    b1.repeat_count = ne_;
    b1.has_bias = false;
    b1.weight_decay = true;
    b1.kfac_type = ferminet::ParamBlockType::RepeatedDenseKronecker;
    b1.shape = {hidden_, ne_};

    blocks_ = {b0, b1};
  }

  const ferminet::SystemSpec& system() const noexcept override { return sys_; }
  std::size_t num_params() const noexcept override { return theta_.size(); }
  const std::vector<ferminet::ParamBlockMeta>& param_blocks() const noexcept override { return blocks_; }

  void get_params(double* out) const override { std::copy(theta_.begin(), theta_.end(), out); }
  void set_params(const double* in) override { std::copy(in, in + theta_.size(), theta_.begin()); }

  ConstMatrixView w1() const noexcept { return ConstMatrixView(theta_.data(), 3, hidden_); }
  const double* b1() const noexcept { return theta_.data() + 3 * hidden_; }
  ConstMatrixView w2() const noexcept { return ConstMatrixView(theta_.data() + 3 * hidden_ + hidden_, hidden_, ne_); }

  ferminet::PsiVal eval_log_psi(ConstMatrixView R, Arena& arena) const override {
    ArenaScope scope(arena);
    ConstMatrixView R_ne3(R.data(), ne_, 3);
    MatrixView<double> h = make_arena_matrix<double>(arena, ne_, hidden_, false);
    MatrixView<double> A = make_arena_matrix<double>(arena, ne_, ne_, false);
    linalg::gemm(R_ne3, w1(), h);
    for (std::size_t i = 0; i < ne_; ++i) {
      for (std::size_t c = 0; c < hidden_; ++c) {
        h(i, c) = std::tanh(h(i, c) + b1()[c]);
      }
    }
    linalg::gemm(h, w2(), A);
    for (std::size_t i = 0; i < ne_; ++i)
      A(i, i) += 2.0;
    const auto sd = linalg::slogdet(A, &arena);
    return ferminet::PsiVal{sd.sign, sd.logabsdet, false};
  }

  ferminet::JetEvalResult eval_jet(ConstMatrixView R,
                                   double* grad_log_abs_out,
                                   double* grad_phase_out,
                                   Arena& arena,
                                   const double* metric_chol_LT) const override {
    (void)grad_phase_out;
    ArenaScope scope(arena);
    const std::size_t D = sys_.coord_dim();
    jet::JetView<double> r_jet = jet::make_arena_jet(arena, D, 1, D, true);
    if (metric_chol_LT == nullptr) {
      jet::seed_coordinates_jet(R.data(), D, r_jet);
    } else {
      MatrixView<double> L_full = make_arena_matrix<double>(arena, D, D, true);
      for (std::size_t e = 0; e < ne_; ++e) {
        const double* Le = metric_chol_LT + 9 * e;
        for (std::size_t a = 0; a < 3; ++a) {
          for (std::size_t b = 0; b < 3; ++b) {
            L_full(3 * e + a, 3 * e + b) = Le[3 * a + b];
          }
        }
      }
      jet::seed_metric_coordinates_jet(R.data(), L_full, r_jet);
    }

    jet::JetView<double> r_tok = r_jet.reshape_tokens(ne_, 3);
    jet::JetView<double> h_jet = jet::make_arena_jet(arena, D, ne_, hidden_, false);
    jet::linear_jet(r_tok, w1(), b1(), h_jet);
    jet::tanh_jet(h_jet, h_jet);

    jet::JetView<double> orb_jet = jet::make_arena_jet(arena, D, ne_, ne_, false);
    jet::linear_jet(h_jet, w2(), nullptr, orb_jet);
    for (std::size_t i = 0; i < ne_; ++i)
      orb_jet.val_matrix()(i, i) += 2.0;

    jet::SlaterSlogdetJetOutput sd;
    jet::slater_slogdet_jet(orb_jet.reshape_tokens(1, ne_ * ne_), ne_, sd, &arena);
    if (grad_log_abs_out != nullptr) {
      std::copy(sd.grad.data(), sd.grad.data() + D, grad_log_abs_out);
    }
    return ferminet::JetEvalResult{ferminet::PsiVal{sd.sign, sd.logabsdet, false}, sd.lap, 0.0};
  }

  ferminet::PsiVal eval_param_grad(ConstMatrixView R,
                                   double* dtheta_log_abs_out,
                                   double* dtheta_phase_out,
                                   Arena& arena,
                                   ferminet::KfacBlockAccumulator* kfac_acc) const override {
    (void)dtheta_phase_out;
    ArenaScope scope(arena);
    ConstMatrixView R_ne3(R.data(), ne_, 3);
    MatrixView<double> h_pre = make_arena_matrix<double>(arena, ne_, hidden_, false);
    MatrixView<double> h = make_arena_matrix<double>(arena, ne_, hidden_, false);
    MatrixView<double> A = make_arena_matrix<double>(arena, ne_, ne_, false);

    linalg::gemm(R_ne3, w1(), h_pre);
    for (std::size_t i = 0; i < ne_; ++i) {
      for (std::size_t c = 0; c < hidden_; ++c) {
        h_pre(i, c) += b1()[c];
        h(i, c) = std::tanh(h_pre(i, c));
      }
    }
    linalg::gemm(h, w2(), A);
    for (std::size_t i = 0; i < ne_; ++i)
      A(i, i) += 2.0;

    std::memset(dtheta_log_abs_out, 0, theta_.size() * sizeof(double));
    MatrixView<double> dW1(dtheta_log_abs_out, 3, hidden_);
    double* db1 = dtheta_log_abs_out + 3 * hidden_;
    MatrixView<double> dW2(dtheta_log_abs_out + 3 * hidden_ + hidden_, hidden_, ne_);

    MatrixView<double> dA = make_arena_matrix<double>(arena, ne_, ne_, false);
    const auto sd = vjp::slater_slogdet_vjp(A, 1.0, dA, &arena, false);

    MatrixView<double> dh = make_arena_matrix<double>(arena, ne_, hidden_, false);
    vjp::linear_vjp(h, w2(), dA, dh, dW2, nullptr, true, false, kfac_acc, 1);

    MatrixView<double> dh_pre = make_arena_matrix<double>(arena, ne_, hidden_, false);
    vjp::tanh_vjp_from_output(h.data(), dh.data(), dh_pre.data(), ne_ * hidden_, false);

    MatrixView<double> dR_unused;
    vjp::linear_vjp(R_ne3, w1(), dh_pre, dR_unused, dW1, db1, true, false, kfac_acc, 0);

    return ferminet::PsiVal{sd.sign, sd.logabsdet, false};
  }

 private:
  ferminet::SystemSpec sys_;
  std::size_t ne_ = 0;
  std::size_t hidden_ = 0;
  std::vector<double> theta_;
  std::vector<ferminet::ParamBlockMeta> blocks_;
};

void test_vjp_and_shared_interfaces() {
  std::printf("=== 5. Testing Reverse-Mode VJP (< 1e-10) & Shared Wavefunction/System Headers ===\n");
  PCG64 rng(20261205ULL);
  Arena arena(16ULL << 20);

  // 5a. `linear_vjp` + KFAC `(A, G)` stats
  {
    const std::size_t T = 6, Ci = 8, Co = 7;
    std::vector<double> x_vec(T * Ci), w_vec(Ci * Co), b_vec(Co), dy_vec(T * Co);
    rng.fill_normal(x_vec.data(), x_vec.size(), 0.0, 0.5);
    rng.fill_normal(w_vec.data(), w_vec.size(), 0.0, 0.4);
    rng.fill_normal(b_vec.data(), b_vec.size(), 0.0, 0.3);
    rng.fill_normal(dy_vec.data(), dy_vec.size(), 0.0, 0.6);

    Tensor<double> dX({T, Ci}), dW({Ci, Co});
    std::vector<double> db(Co, 0.0);
    vjp::linear_vjp(ConstMatrixView(x_vec.data(), T, Ci), ConstMatrixView(w_vec.data(), Ci, Co),
                    ConstMatrixView(dy_vec.data(), T, Co), dX.matrix_view(), dW.matrix_view(), db.data(), false, false);

    auto loss_fn = [&]() {
      Tensor<double> Y({T, Co});
      linalg::gemm(ConstMatrixView(x_vec.data(), T, Ci), ConstMatrixView(w_vec.data(), Ci, Co), Y.matrix_view());
      double L = 0.0;
      for (std::size_t t = 0; t < T; ++t) {
        for (std::size_t c = 0; c < Co; ++c) {
          L += dy_vec[t * Co + c] * (Y(t, c) + b_vec[c]);
        }
      }
      return L;
    };
    const double ex = verify_vjp_vector_fd("linear_vjp::dX", x_vec, dX.data(), loss_fn);
    const double ew = verify_vjp_vector_fd("linear_vjp::dW", w_vec, dW.data(), loss_fn);
    const double eb = verify_vjp_vector_fd("linear_vjp::db", b_vec, db.data(), loss_fn);
    std::printf("  [PASS] linear_vjp (dX=%.2e, dW=%.2e, db=%.2e)\n", ex, ew, eb);
  }

  // 5b. Elementwise VJPs: `tanh_vjp`, `tanh_vjp_from_output`, `silu_vjp`, `gelu_vjp`, `softplus_vjp`, `exp_vjp`
  {
    const std::size_t N = 29;
    std::vector<double> x(N), dy(N), dx(N), dx2(N), y_tanh(N);
    rng.fill_normal(x.data(), N, 0.0, 0.9);
    rng.fill_normal(dy.data(), N, 0.0, 0.7);
    for (std::size_t i = 0; i < N; ++i)
      y_tanh[i] = std::tanh(x[i]);

    vjp::tanh_vjp(x.data(), dy.data(), dx.data(), N);
    vjp::tanh_vjp_from_output(y_tanh.data(), dy.data(), dx2.data(), N);
    for (std::size_t i = 0; i < N; ++i)
      CHECK_CLOSE(dx[i], dx2[i], 1e-15, "tanh_vjp vs output");
    const double e_tanh = verify_vjp_vector_fd("tanh_vjp", x, dx.data(), [&]() {
      double s = 0.0;
      for (std::size_t i = 0; i < N; ++i)
        s += dy[i] * std::tanh(x[i]);
      return s;
    });

    vjp::silu_vjp(x.data(), dy.data(), dx.data(), N);
    const double e_silu = verify_vjp_vector_fd("silu_vjp", x, dx.data(), [&]() {
      double s = 0.0;
      for (std::size_t i = 0; i < N; ++i)
        s += dy[i] * (x[i] / (1.0 + std::exp(-x[i])));
      return s;
    });

    vjp::gelu_vjp(x.data(), dy.data(), dx.data(), N);
    const double e_gelu = verify_vjp_vector_fd("gelu_vjp", x, dx.data(), [&]() {
      double s = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        s += dy[i] * 0.5 * x[i] * std::erfc(-x[i] * 0.70710678118654752440);
      }
      return s;
    });

    vjp::softplus_vjp(x.data(), dy.data(), dx.data(), N);
    const double e_sp = verify_vjp_vector_fd("softplus_vjp", x, dx.data(), [&]() {
      double s = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        s += dy[i] * (std::max(x[i], 0.0) + std::log1p(std::exp(-std::abs(x[i]))));
      }
      return s;
    });

    vjp::exp_vjp(x.data(), dy.data(), dx.data(), N);
    const double e_exp = verify_vjp_vector_fd("exp_vjp", x, dx.data(), [&]() {
      double s = 0.0;
      for (std::size_t i = 0; i < N; ++i)
        s += dy[i] * std::exp(x[i]);
      return s;
    });

    std::printf("  [PASS] elementwise VJPs (tanh=%.2e, silu=%.2e, gelu=%.2e, softplus=%.2e, exp=%.2e)\n", e_tanh,
                e_silu, e_gelu, e_sp, e_exp);
  }

  // 5c. `layernorm_vjp` & `softmax_vjp`
  {
    const std::size_t T = 5, C = 11;
    std::vector<double> x(T * C), gamma(C), beta(C), dy(T * C), dgamma(C), dbeta(C);
    rng.fill_normal(x.data(), x.size(), 0.2, 0.8);
    rng.fill_normal(gamma.data(), C, 1.0, 0.3);
    rng.fill_normal(beta.data(), C, 0.0, 0.2);
    rng.fill_normal(dy.data(), dy.size(), 0.0, 0.5);

    Tensor<double> dX({T, C});
    vjp::layernorm_vjp(ConstMatrixView(x.data(), T, C), gamma.data(), 1e-5, ConstMatrixView(dy.data(), T, C),
                       dX.matrix_view(), dgamma.data(), dbeta.data(), false, false);

    auto ln_loss = [&]() {
      jet::Jet<double> in_j(1, T, C, true), out_j(1, T, C, true);
      std::copy(x.begin(), x.end(), in_j.val_ptr());
      jet::layernorm_jet(in_j, gamma.data(), beta.data(), 1e-5, out_j);
      return linalg::dot(T * C, dy.data(), out_j.val_ptr());
    };
    const double elx = verify_vjp_vector_fd("layernorm_vjp::dX", x, dX.data(), ln_loss);
    const double elg = verify_vjp_vector_fd("layernorm_vjp::dgamma", gamma, dgamma.data(), ln_loss);
    const double elb = verify_vjp_vector_fd("layernorm_vjp::dbeta", beta, dbeta.data(), ln_loss);

    Tensor<double> dS({T, C});
    vjp::softmax_vjp(ConstMatrixView(x.data(), T, C), ConstMatrixView(dy.data(), T, C), dS.matrix_view(), false);
    const double esm = verify_vjp_vector_fd("softmax_vjp::dS", x, dS.data(), [&]() {
      jet::Jet<double> in_j(1, T, C, true), out_j(1, T, C, true);
      std::copy(x.begin(), x.end(), in_j.val_ptr());
      jet::softmax_jet(in_j, out_j);
      return linalg::dot(T * C, dy.data(), out_j.val_ptr());
    });
    std::printf("  [PASS] layernorm_vjp (dX=%.2e, dgamma=%.2e, dbeta=%.2e) & softmax_vjp (%.2e)\n", elx, elg, elb, esm);
  }

  // 5d. `attention_vjp` (Self-Attention with aliased `dX` + all 4 weight matrices `W_q, W_k, W_v, W_out`)
  {
    const std::size_t T = 5, C = 8, H = 2, dh = 4, Co = 6;
    const std::size_t qkv_d = H * dh;
    std::vector<double> x(T * C), wq(C * qkv_d), wk(C * qkv_d), wv(C * qkv_d), wout(qkv_d * Co), dout(T * Co);
    for (auto* v : {&x, &wq, &wk, &wv, &wout, &dout})
      rng.fill_normal(v->data(), v->size(), 0.0, 0.4);

    Tensor<double> dX({T, C}), dWq({C, qkv_d}), dWk({C, qkv_d}), dWv({C, qkv_d}), dWout({qkv_d, Co});
    ConstMatrixView Xv(x.data(), T, C);
    vjp::attention_vjp(Xv, Xv, Xv, ConstMatrixView(wq.data(), C, qkv_d), ConstMatrixView(wk.data(), C, qkv_d),
                       ConstMatrixView(wv.data(), C, qkv_d), ConstMatrixView(wout.data(), qkv_d, Co),
                       ConstMatrixView(dout.data(), T, Co), H, dh, dX.matrix_view(), dX.matrix_view(),
                       dX.matrix_view(),  // aliased self-attention!
                       dWq.matrix_view(), dWk.matrix_view(), dWv.matrix_view(), dWout.matrix_view(), &arena, false,
                       false);

    auto attn_loss = [&]() {
      jet::Jet<double> in_j(1, T, C, true), out_j(1, T, Co, true);
      std::copy(x.begin(), x.end(), in_j.val_ptr());
      jet::attention_jet(in_j, in_j, in_j, ConstMatrixView(wq.data(), C, qkv_d), ConstMatrixView(wk.data(), C, qkv_d),
                         ConstMatrixView(wv.data(), C, qkv_d), ConstMatrixView(wout.data(), qkv_d, Co), H, dh, out_j,
                         &arena);
      return linalg::dot(T * Co, dout.data(), out_j.val_ptr());
    };
    const double eax = verify_vjp_vector_fd("attention_vjp::dX(self)", x, dX.data(), attn_loss);
    const double eaq = verify_vjp_vector_fd("attention_vjp::dWq", wq, dWq.data(), attn_loss);
    const double eak = verify_vjp_vector_fd("attention_vjp::dWk", wk, dWk.data(), attn_loss);
    const double eav = verify_vjp_vector_fd("attention_vjp::dWv", wv, dWv.data(), attn_loss);
    const double eao = verify_vjp_vector_fd("attention_vjp::dWout", wout, dWout.data(), attn_loss);
    std::printf("  [PASS] attention_vjp self-attention (dX=%.2e, dWq=%.2e, dWk=%.2e, dWv=%.2e, dWo=%.2e)\n", eax, eaq,
                eak, eav, eao);
  }

  // 5e. `slater_slogdet_vjp` & `logdet_matmul_vjp`
  {
    const std::size_t N = 5;
    std::vector<double> a_vec(N * N);
    rng.fill_normal(a_vec.data(), N * N, 0.0, 0.4);
    for (std::size_t i = 0; i < N; ++i)
      a_vec[i * N + i] += 2.2;

    Tensor<double> dA({N, N});
    vjp::slater_slogdet_vjp(ConstMatrixView(a_vec.data(), N, N), -1.75, dA.matrix_view(), &arena, false);
    const double esd = verify_vjp_vector_fd("slater_slogdet_vjp::dA", a_vec, dA.data(), [&]() {
      return -1.75 * linalg::slogdet(ConstMatrixView(a_vec.data(), N, N), &arena).logabsdet;
    });

    std::vector<double> signs = {1.0, -1.0, 1.0, 1.0};
    std::vector<double> logdets = {1.2, 0.8, 1.5, 0.4};
    std::vector<double> weights = {0.7, 0.5, 0.9, -0.3};
    std::vector<double> dl(4, 0.0), dw(4, 0.0);
    vjp::logdet_matmul_vjp(signs.data(), logdets.data(), 4, weights.data(), 2.3, dl.data(), dw.data(), false);
    auto ldm_loss = [&]() {
      double d_unused[4];
      const auto r =
          vjp::logdet_matmul_vjp(signs.data(), logdets.data(), 4, weights.data(), 1.0, d_unused, nullptr, false);
      return 2.3 * r.logabsdet;
    };
    const double eldl = verify_vjp_vector_fd("logdet_matmul_vjp::d_logdet", logdets, dl.data(), ldm_loss);
    const double eldw = verify_vjp_vector_fd("logdet_matmul_vjp::d_weights", weights, dw.data(), ldm_loss);
    std::printf("  [PASS] slater_slogdet_vjp (%.2e) & logdet_matmul_vjp (dl=%.2e, dw=%.2e)\n", esd, eldl, eldw);
  }

  // 5f. `SystemSpec`, `LatticeSpec`, & End-to-End `ferminet::Wavefunction` Interface Verification
  {
    const double lat[9] = {4.2, 0.5, 0.1, 0.2, 3.9, -0.3, -0.1, 0.4, 4.5};
    const auto pbc = ferminet::LatticeSpec::from_lattice(lat);
    CHECK_TRUE(pbc.enabled && pbc.volume > 50.0);
    Tensor<double> prod({3, 3});
    linalg::gemm(ConstMatrixView(pbc.lattice.data(), 3, 3), ConstMatrixView(pbc.inv_lattice.data(), 3, 3),
                 prod.matrix_view());
    for (std::size_t i = 0; i < 3; ++i) {
      for (std::size_t j = 0; j < 3; ++j) {
        CHECK_CLOSE(prod(i, j), (i == j) ? 1.0 : 0.0, 1e-14, "Lattice * inv_lattice == I");
      }
    }

    ferminet::SystemSpec sys;
    sys.atoms = {ferminet::Atom("Li", 3, {0.0, 0.0, 0.0}), ferminet::Atom("H", 1, {0.0, 0.0, 3.015})};
    const int fails_before = g_failures;
    sys.nspins = {2, 2};
    CHECK_TRUE(sys.num_electrons() == 4 && sys.coord_dim() == 12 && sys.num_atoms() == 2);

    MockNeuralSlaterWavefunction wf(sys, 10, rng);
    Tensor<double> R({4, 3});
    rng.fill_normal(R.data(), 12, 0.0, 0.8);

    // Verify `eval_log_psi` == `eval_jet` == `eval_param_grad` primal values:
    const auto p0 = wf.eval_log_psi(R.matrix_view(), arena);
    std::vector<double> grad_r(12, 0.0);
    const auto jet_res = wf.eval_jet(R.matrix_view(), grad_r.data(), nullptr, arena, nullptr);
    CHECK_CLOSE(p0.sign_or_phase, jet_res.psi.sign_or_phase, 1e-15, "Wavefunction sign");
    CHECK_CLOSE(p0.log_abs, jet_res.psi.log_abs, 1e-14, "Wavefunction log_abs");

    // Verify 1-pass Cholesky Pseudo-Hamiltonian `metric_chol_LT` (`sum_i Tr(L_i L_i^T H_i)`):
    std::vector<double> L_blocks(4 * 9, 0.0);
    for (std::size_t e = 0; e < 4; ++e) {
      double* Le = L_blocks.data() + 9 * e;
      Le[0] = 0.8 + 0.05 * e;
      Le[3] = 0.12;
      Le[4] = 0.75;
      Le[6] = -0.08;
      Le[7] = 0.10;
      Le[8] = 0.90;
    }
    std::vector<double> g_tilde(12, 0.0);
    const auto ph_jet = wf.eval_jet(R.matrix_view(), g_tilde.data(), nullptr, arena, L_blocks.data());
    // Finite-difference Laplacian in `y` where `R(y)_e = R_e + L_e * y_e` at `y = 0`:
    double fd_ph_lap = 0.0;
    const double h_y = 4e-3;
    for (std::size_t e = 0; e < 4; ++e) {
      const double* Le = L_blocks.data() + 9 * e;
      for (std::size_t b = 0; b < 3; ++b) {
        auto eval_shift = [&](double step) {
          Tensor<double> Rs = R;
          for (std::size_t a = 0; a < 3; ++a)
            Rs(e, a) += Le[3 * a + b] * step;
          return wf.eval_log_psi(Rs.matrix_view(), arena).log_abs;
        };
        const double fp1 = eval_shift(+h_y), fm1 = eval_shift(-h_y);
        const double fp2 = eval_shift(+2.0 * h_y), fm2 = eval_shift(-2.0 * h_y);
        fd_ph_lap += (-fp2 + 16.0 * fp1 - 30.0 * p0.log_abs + 16.0 * fm1 - fm2) / (12.0 * h_y * h_y);

        const double g_fd_y =
            (eval_shift(+2e-4) * 8.0 - eval_shift(-2e-4) * 8.0 - eval_shift(+4e-4) + eval_shift(-4e-4)) / (12.0 * 2e-4);
        CHECK_CLOSE(g_tilde[3 * e + b], g_fd_y, 1e-11, "Wavefunction PH L^T * grad");
      }
    }
    // 4th-order central FD with h_y = 4e-3 has O(h_y^4) ~ 2.6e-10 truncation floor (matches Section 3 < 1e-9):
    CHECK_CLOSE(ph_jet.lap_log_abs, fd_ph_lap, 1e-9, "Wavefunction PH 1-pass Cholesky Tr(M H)");

    // Verify `eval_param_grad` + `KfacBlockAccumulator` against parameter finite differences (< 1e-11):
    std::vector<double> theta(wf.num_params());
    wf.get_params(theta.data());
    std::vector<double> dtheta(wf.num_params(), 0.0);
    TestKfacCollector kfac_col(wf.param_blocks());
    const auto pg_psi = wf.eval_param_grad(R.matrix_view(), dtheta.data(), nullptr, arena, &kfac_col);
    CHECK_CLOSE(pg_psi.log_abs, p0.log_abs, 1e-14, "eval_param_grad primal");

    const double ep_err = verify_vjp_vector_fd("Wavefunction::eval_param_grad", theta, dtheta.data(), [&]() {
      wf.set_params(theta.data());
      return wf.eval_log_psi(R.matrix_view(), arena).log_abs;
    });
    wf.set_params(theta.data());

    // Check KFAC A[0] bottom-right bias entry == 1.0 (factor 1 on A) and G[1] > 0 (factor 2 on G):
    CHECK_CLOSE(kfac_col.A[0](3, 3), 1.0, 1e-14, "KFAC A bias corner == 1.0");
    CHECK_TRUE(kfac_col.G[1](0, 0) > 0.0);

    // Verify single-electron hooks (`init`, `ratio`, `ratios_batch`, `accept`):
    auto se_state = wf.init_single_electron(R.matrix_view(), arena);
    const double new_r1[3] = {0.25, -0.4, 0.6};
    const auto r_se = wf.ratio_single_electron(*se_state, 1, new_r1, arena);
    wf.accept_single_electron(*se_state, 1, new_r1, arena);
    CHECK_CLOSE(se_state->current_psi.log_abs - p0.log_abs, r_se.log_abs, 1e-14, "SingleElectron ratio vs accept");

    if (g_failures == fails_before) {
      std::printf(
          "  [PASS] Wavefunction eval_param_grad (err=%.2e), KFAC (1,2) collector, "
          "1-pass Cholesky PH, & single-electron hooks\n",
          ep_err);
    }
  }
}

// -----------------------------------------------------------------------------
// 5. Microbenchmarks on Xeon Platinum 8176 (AVX-512 + Intel MKL + OpenMP)
// -----------------------------------------------------------------------------
void run_microbenchmarks() {
  std::printf("=== 5. Core Forward-Laplacian Microbenchmarks (CH4 10e, D=30, C=256) ===\n");
  using Clock = std::chrono::steady_clock;

  PCG64 rng(777ULL);
  Arena arena(32ULL << 20);
  const std::size_t Ne = 10;
  const std::size_t D = 3 * Ne;  // 30
  const std::size_t C = 256;
  const std::size_t H = 4;
  const std::size_t dh = 64;

  Tensor<double> W({C, C}), Wq({C, C}), Wk({C, C}), Wv({C, C}), Wout({C, C});
  std::vector<double> bias(C);
  for (auto* m : {&W, &Wq, &Wk, &Wv, &Wout})
    rng.fill_normal(m->data(), m->size(), 0.0, 0.1);
  rng.fill_normal(bias.data(), C, 0.0, 0.1);

  jet::Jet<double> x(D, Ne, C, false), y(D, Ne, C, false);
  rng.fill_normal(x.data(), x.view().total_size(), 0.0, 0.5);

  {
    linalg::ScopedBlasSingleThread st;
    // Warmup
    for (int i = 0; i < 20; ++i) {
      jet::linear_jet(x, W.matrix_view(), bias.data(), y);
      jet::silu_jet(y, y);
      jet::attention_jet(x, x, x, Wq.matrix_view(), Wk.matrix_view(), Wv.matrix_view(), Wout.matrix_view(), H, dh, y,
                         &arena);
    }

    constexpr int kIters = 500;
    auto t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
      jet::linear_jet(x, W.matrix_view(), bias.data(), y);
    }
    double us_linear = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kIters;
    const double gflops_linear =
        (2.0 * static_cast<double>((D + 2) * Ne) * static_cast<double>(C) * static_cast<double>(C)) / (us_linear * 1e3);

    t0 = Clock::now();
    for (int i = 0; i < kIters; ++i) {
      jet::silu_jet(y, y);
    }
    double us_silu = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kIters;

    constexpr int kAttnIters = 200;
    t0 = Clock::now();
    for (int i = 0; i < kAttnIters; ++i) {
      jet::attention_jet(x, x, x, Wq.matrix_view(), Wk.matrix_view(), Wv.matrix_view(), Wout.matrix_view(), H, dh, y,
                         &arena);
    }
    double us_attn = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kAttnIters;

    jet::Jet<double> A_jet(42, 1, 7 * 7, false);  // N2 spin channel: D=42, N=7
    rng.fill_normal(A_jet.data(), A_jet.view().total_size(), 0.0, 0.2);
    for (std::size_t i = 0; i < 7; ++i)
      A_jet.val_ptr()[i * 7 + i] += 2.5;
    jet::SlaterSlogdetJetOutput sd_out;
    sd_out.grad.resize({42});
    sd_out.grad_A_bar.resize({7, 7});
    t0 = Clock::now();
    for (int i = 0; i < 2000; ++i) {
      jet::slater_slogdet_jet(A_jet, 7, sd_out, &arena);
    }
    double us_slogdet = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / 2000.0;

    std::printf("  [1-core] linear_jet (D=30, T=10, 256->256): %7.2f us  (%.1f GFLOP/s single core!)\n", us_linear,
                gflops_linear);
    std::printf("  [1-core] silu_jet   (D=30, M=2560, AVX512): %7.2f us\n", us_silu);
    std::printf("  [1-core] attention_jet (Psiformer 4x64):    %7.2f us\n", us_attn);
    std::printf("  [1-core] slater_slogdet_jet (N2 D=42, N=7): %7.2f us\n", us_slogdet);
  }

  // Multi-core 56-thread walker batch benchmark: 2-layer Psiformer block + Slater slogdet (256 walkers)
  const int bench_threads = std::min(56, max_threads());
  const std::size_t n_walkers = 256;
  Tensor<double> W_orb({C, Ne});
  rng.fill_normal(W_orb.data(), W_orb.size(), 0.0, 0.1);
  std::vector<double> walker_out(n_walkers, 0.0);

  auto run_batch = [&](int nthreads) {
    parallel_for_walkers(
        n_walkers, 999ULL, 1ULL,
        [&](std::size_t w, Arena& w_arena, PCG64&) {
          jet::JetView<double> h = jet::make_arena_jet(w_arena, D, Ne, C, false);
          std::copy(x.data(), x.data() + x.view().total_size(), h.data());
          jet::JetView<double> tmp = jet::make_arena_jet(w_arena, D, Ne, C, false);
          for (int layer = 0; layer < 2; ++layer) {
            jet::attention_jet(h, h, h, Wq.matrix_view(), Wk.matrix_view(), Wv.matrix_view(), Wout.matrix_view(), H, dh,
                               tmp, &w_arena);
            jet::axpy_jet(1.0, tmp, h);
            jet::linear_jet(h, W.matrix_view(), bias.data(), tmp);
            jet::tanh_jet(tmp, tmp);
            jet::axpy_jet(1.0, tmp, h);
          }
          jet::JetView<double> orb = jet::make_arena_jet(w_arena, D, Ne, Ne, false);
          jet::linear_jet(h, W_orb.matrix_view(), nullptr, orb);
          for (std::size_t i = 0; i < Ne; ++i)
            orb.val_matrix()(i, i) += 2.0;
          jet::SlaterSlogdetJetOutput sd;
          jet::slater_slogdet_jet(orb.reshape_tokens(1, Ne * Ne), Ne, sd, &w_arena);
          walker_out[w] = sd.lap;
        },
        global_arena_pool(), nthreads);
  };

  run_batch(bench_threads);  // warmup
  constexpr int kBatchIters = 10;
  auto tb0 = Clock::now();
  for (int it = 0; it < kBatchIters; ++it) {
    run_batch(bench_threads);
  }
  const double ms_batch = std::chrono::duration<double, std::milli>(Clock::now() - tb0).count() / kBatchIters;
  const double walkers_per_sec = (static_cast<double>(n_walkers) * 1000.0) / ms_batch;
  std::printf(
      "  [%d-core] 256-walker CH4 (10e) 2-layer Psiformer + Slater Forward-Laplacian: "
      "%.2f ms/batch (%.0f walkers/sec!)\n",
      bench_threads, ms_batch, walkers_per_sec);
}

void test_tensor_safety_and_noexcept_contracts() {
  std::printf("=== 6. Testing P0.2a Tensor::resize Safety & P1.2c/3.1c Core Contracts ===\n");

  // Stage 3.1c: PCG64::u128 compat type & determinism
  static_assert(sizeof(PCG64::u128) == 16, "PCG64::u128 must be 128-bit");
  {
    auto r1 = PCG64::for_walker(42ULL, 7ULL, 3ULL);
    auto r2 = PCG64::for_walker(42ULL, 7ULL, 3ULL);
    CHECK_TRUE(r1.next_u64() == r2.next_u64());
  }

  // P0.2a: Tensor::resize overflow checks & strong exception safety (zero double-free on OOM)
  {
    Tensor<double> t({3, 4}, true);
    t(1, 2) = 7.25;
    const double* orig_ptr = t.data();

    // 1. Element-count product overflow
    bool threw_elem_ovf = false;
    try {
      t.resize({std::size_t{1} << 40, std::size_t{1} << 40});
    } catch (const std::overflow_error&) {
      threw_elem_ovf = true;
    }
    CHECK_TRUE(threw_elem_ovf);
    CHECK_TRUE(t.rank() == 2 && t.dim(0) == 3 && t.dim(1) == 4 && t.size() == 12 && t.data() == orig_ptr &&
               t(1, 2) == 7.25);

    // 2. Byte-size overflow (element count fits in size_t, byte count overflows size_t)
    bool threw_byte_ovf = false;
    try {
      const std::size_t ovf_elems = (std::numeric_limits<std::size_t>::max() / sizeof(double)) + 1;
      t.resize({ovf_elems});
    } catch (const std::overflow_error&) {
      threw_byte_ovf = true;
    }
    CHECK_TRUE(threw_byte_ovf);
    CHECK_TRUE(t.rank() == 2 && t.dim(0) == 3 && t.dim(1) == 4 && t.size() == 12 && t.data() == orig_ptr &&
               t(1, 2) == 7.25);

    // 3. OOM during aligned_malloc: must throw bad_alloc and leave prior buffer valid (no double-free)
    bool threw_oom = false;
    try {
      const std::size_t huge_elems = (std::numeric_limits<std::size_t>::max() - 128) / sizeof(double);
      t.resize({huge_elems});
    } catch (const std::bad_alloc&) {
      threw_oom = true;
    } catch (const std::overflow_error&) {
      threw_oom = true;
    }
    CHECK_TRUE(threw_oom);
    CHECK_TRUE(t.rank() == 2 && t.dim(0) == 3 && t.dim(1) == 4 && t.size() == 12 && t.data() == orig_ptr &&
               t(1, 2) == 7.25);
  }

  // P1.2c: Compile-time noexcept removal checks for allocating jet/vjp ops
  static_assert(!noexcept(jet::l2_norm_3d_jet(std::declval<jet::ConstJetView>(), std::declval<jet::JetView<double>>())),
                "l2_norm_3d_jet must not be noexcept");
  static_assert(!noexcept(jet::layernorm_jet(std::declval<jet::ConstJetView>(), nullptr, nullptr, 1e-5,
                                             std::declval<jet::JetView<double>>())),
                "layernorm_jet must not be noexcept");
  static_assert(!noexcept(jet::rmsnorm_jet(std::declval<jet::ConstJetView>(), nullptr, 1e-5,
                                           std::declval<jet::JetView<double>>())),
                "rmsnorm_jet must not be noexcept");
  static_assert(!noexcept(jet::softmax_jet(std::declval<jet::ConstJetView>(), std::declval<jet::JetView<double>>())),
                "softmax_jet must not be noexcept");
  static_assert(!noexcept(vjp::layernorm_vjp(std::declval<ConstMatrixView>(), nullptr, 1e-5,
                                             std::declval<ConstMatrixView>(), std::declval<MatrixView<double>>())),
                "layernorm_vjp must not be noexcept");
  static_assert(!noexcept(vjp::rmsnorm_vjp(std::declval<ConstMatrixView>(), nullptr, 1e-5,
                                           std::declval<ConstMatrixView>(), std::declval<MatrixView<double>>())),
                "rmsnorm_vjp must not be noexcept");
  static_assert(!noexcept(vjp::softmax_vjp(std::declval<ConstMatrixView>(), std::declval<ConstMatrixView>(),
                                           std::declval<MatrixView<double>>())),
                "softmax_vjp must not be noexcept");

  // Exercise both small-buffer (<=256) and heap-fallback (>256) paths cleanly
  {
    PCG64 rng(98765ULL);
    for (std::size_t C : {std::size_t{16}, std::size_t{300}}) {
      jet::Jet<double> in_j(3, 2, C, true);
      jet::Jet<double> out_j(3, 2, C, true);
      rng.fill_normal(in_j.data(), in_j.view().total_size(), 0.1, 0.5);
      jet::layernorm_jet(in_j, nullptr, nullptr, 1e-5, out_j);
      jet::rmsnorm_jet(in_j, nullptr, 1e-5, out_j);
      jet::softmax_jet(in_j, out_j);
      Tensor<double> dy({2, C}), dx({2, C});
      rng.fill_normal(dy.data(), dy.size(), 0.0, 0.4);
      vjp::layernorm_vjp(in_j.val_matrix(), nullptr, 1e-5, dy.matrix_view(), dx.matrix_view());
      vjp::rmsnorm_vjp(in_j.val_matrix(), nullptr, 1e-5, dy.matrix_view(), dx.matrix_view());
      vjp::softmax_vjp(in_j.val_matrix(), dy.matrix_view(), dx.matrix_view());
      for (std::size_t i = 0; i < dx.size(); ++i) {
        CHECK_TRUE(std::isfinite(dx.data()[i]));
      }
    }
    jet::Jet<double> vec3_j(3, 300, 3, true);
    jet::Jet<double> norm_j(3, 300, 1, true);
    rng.fill_normal(vec3_j.data(), vec3_j.view().total_size(), 1.0, 0.3);
    jet::l2_norm_3d_jet(vec3_j, norm_j);
    CHECK_TRUE(std::isfinite(norm_j.lap_ptr()[0]));
  }
  std::printf("  [PASS] Tensor::resize safety & P1.2c noexcept contracts\n");
}

}  // namespace

int main() {
  std::printf("==========================================================================\n");
  std::printf(" ferminet_cpp :: Phase 1 Core Verification & Forward-Laplacian Test Suite\n");
  std::printf(" max_threads = %d\n", max_threads());
  std::printf("==========================================================================\n");

  test_arena_and_tensor();
  test_linalg();
  test_jets_finite_difference();
  test_rng_and_parallel();
  test_vjp_and_shared_interfaces();
  test_tensor_safety_and_noexcept_contracts();
  run_microbenchmarks();

  if (g_failures == 0) {
    std::printf("==========================================================================\n");
    std::printf(" ALL CORE TESTS PASSED (0 failures)\n");
    std::printf("==========================================================================\n");
    return 0;
  } else {
    std::fprintf(stderr, "FAILED with %d error(s)!\n", g_failures);
    return 1;
  }
}
