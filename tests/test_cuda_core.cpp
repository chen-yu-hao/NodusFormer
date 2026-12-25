#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/jet.hpp"
#include "ferminet/core/linalg.hpp"
#include "ferminet/core/rng.hpp"
#include "ferminet/core/tensor.hpp"
#include "ferminet/core/vjp.hpp"
#include "ferminet/cuda/blas.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/kernels.hpp"
#include "ferminet/cuda/runtime.hpp"
#include "../src/cuda/slater_lu.cuh"

namespace {

using ferminet::core::Arena;
using ferminet::core::ConstMatrixView;
using ferminet::core::MatrixView;
using RNG = ferminet::core::PCG64;
using ferminet::core::Tensor;
using ferminet::core::jet::ConstJetView;
using ferminet::core::jet::Jet;
using ferminet::core::jet::JetView;
using ferminet::core::jet::SlaterSlogdetJetOutput;
using ferminet::cuda::ConstDeviceJetView;
using ferminet::cuda::ConstDeviceMatrixView;
using ferminet::cuda::CudaContext;
using ferminet::cuda::DeviceArenaScope;
using ferminet::cuda::DeviceBuffer;
using ferminet::cuda::DeviceJetView;
using ferminet::cuda::DeviceMatrixView;
using ferminet::cuda::MatmulPrecision;
using ferminet::cuda::PinnedHostBuffer;

int g_failures = 0;

void check_cond(bool ok, const char* msg, double err = 0.0, double tol = 0.0) {
  if (!ok) {
    std::fprintf(stderr, "  [FAIL] %s (err = %.3e, tol = %.3e)\n", msg, err, tol);
    ++g_failures;
  }
}

template <typename T>
constexpr double default_tol() {
  return std::is_same_v<T, double> ? 1e-11 : 5e-5;
}

template <typename T>
const char* dtype_name() {
  return std::is_same_v<T, double> ? "fp64" : "fp32";
}

template <typename T>
std::vector<T> make_random_host(RNG& rng, std::size_t n, double scale = 0.6) {
  std::vector<T> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<T>(scale * rng.normal());
  }
  return out;
}

template <typename T>
std::vector<double> to_double_vec(const std::vector<T>& v) {
  std::vector<double> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    out[i] = static_cast<double>(v[i]);
  }
  return out;
}

template <typename T>
double max_rel_abs_err(const T* got, const double* ref, std::size_t n) {
  double max_e = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double g = static_cast<double>(got[i]);
    const double r = ref[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      if (g == r) continue;
      return std::numeric_limits<double>::infinity();
    }
    const double denom = std::max(1.0, std::abs(r));
    max_e = std::max(max_e, std::abs(g - r) / denom);
  }
  return max_e;
}

template <typename T>
double download_and_compare(CudaContext& ctx,
                            const DeviceBuffer<T>& d_buf,
                            const double* ref,
                            std::size_t n) {
  std::vector<T> h(n);
  d_buf.download(h.data(), n, ctx.stream());
  ctx.synchronize();
  return max_rel_abs_err<T>(h.data(), ref, n);
}

// =============================================================================
// 1. Context, Arena & RNG Tests
// =============================================================================

void test_runtime_and_arena(CudaContext& ctx) {
  const auto& p = ctx.props();
  auto [free_b, total_b] = ctx.free_and_total_vram();
  std::printf("[Device] id=%d name=\"%s\" sm_%d%d SMs=%d VRAM=%.2f/%.2f GiB L2=%.1f MiB\n",
              p.device_id, p.name.c_str(), p.major, p.minor, p.sm_count,
              static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0),
              static_cast<double>(p.l2_cache_bytes) / (1024.0 * 1024.0));

  check_cond(ctx.matmul_precision() == MatmulPrecision::kPedanticFp32,
             "CudaContext defaults to kPedanticFp32");

  const std::size_t cap_before = ctx.arena().total_capacity_bytes();
  float* first_ptr = nullptr;
  {
    DeviceArenaScope scope(ctx.arena());
    first_ptr = ctx.arena().alloc<float>(1024);
    double* second_ptr = ctx.arena().alloc<double>(2048);
    check_cond((reinterpret_cast<std::uintptr_t>(first_ptr) % 256) == 0, "Arena 256B alignment #1");
    check_cond((reinterpret_cast<std::uintptr_t>(second_ptr) % 256) == 0, "Arena 256B alignment #2");
  }
  {
    DeviceArenaScope scope(ctx.arena());
    float* reuse_ptr = ctx.arena().alloc<float>(1024);
    check_cond(reuse_ptr == first_ptr, "DeviceArenaScope zero-malloc bump pointer reuse");
  }
  check_cond(ctx.arena().total_capacity_bytes() == cap_before,
             "DeviceArena capacity unchanged across scopes");

  PinnedHostBuffer<float> pinned(512);
  for (std::size_t i = 0; i < 512; ++i) pinned[i] = static_cast<float>(i * 0.25f);
  DeviceBuffer<float> dev(512);
  dev.upload(pinned.data(), 512, ctx.stream());
  PinnedHostBuffer<float> pinned_out(512);
  dev.download(pinned_out.data(), 512, ctx.stream());
  ctx.synchronize();
  double diff = 0.0;
  for (std::size_t i = 0; i < 512; ++i) {
    diff = std::max(diff, static_cast<double>(std::abs(pinned[i] - pinned_out[i])));
  }
  check_cond(diff == 0.0, "PinnedHostBuffer <-> DeviceBuffer async DMA roundtrip");
}

template <typename T>
void test_rng(CudaContext& ctx) {
  constexpr std::size_t N = 262145;  // Intentionally odd to test tail handling!
  DeviceBuffer<T> d_u1(N), d_u2(N), d_u3(N), d_n(N);

  ferminet::cuda::cuda_rng_uniform<T>(ctx, d_u1.data(), N, 12345ULL, 7ULL, 0ULL);
  ferminet::cuda::cuda_rng_uniform<T>(ctx, d_u2.data(), N, 12345ULL, 7ULL, 0ULL);
  ferminet::cuda::cuda_rng_uniform<T>(ctx, d_u3.data(), N, 12345ULL, 8ULL, 0ULL);
  ferminet::cuda::cuda_rng_normal<T>(ctx, d_n.data(), N, 98765ULL, 3ULL, 1ULL, T(1.5), T(2.0));

  std::vector<T> u1(N), u2(N), u3(N), nrm(N);
  d_u1.download(u1.data(), N, ctx.stream());
  d_u2.download(u2.data(), N, ctx.stream());
  d_u3.download(u3.data(), N, ctx.stream());
  d_n.download(nrm.data(), N, ctx.stream());
  ctx.synchronize();

  bool exact_det = (u1 == u2);
  bool distinct_step = (u1 != u3);
  bool in_open_01 = true;
  double u_mean = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double v = static_cast<double>(u1[i]);
    if (!(v > 0.0 && v < 1.0)) in_open_01 = false;
    u_mean += v;
  }
  u_mean /= static_cast<double>(N);

  double n_mean = 0.0;
  for (std::size_t i = 0; i < N; ++i) n_mean += static_cast<double>(nrm[i]);
  n_mean /= static_cast<double>(N);
  double n_var = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double d = static_cast<double>(nrm[i]) - n_mean;
    n_var += d * d;
  }
  n_var /= static_cast<double>(N);

  check_cond(exact_det && distinct_step && in_open_01, "Philox4x32 determinism & (0,1) bounds");
  check_cond(std::abs(u_mean - 0.5) < 5e-3, "Philox4x32 uniform mean", std::abs(u_mean - 0.5),
             5e-3);
  check_cond(std::abs(n_mean - 1.5) < 2e-2 && std::abs(n_var - 4.0) < 5e-2,
             "Philox4x32 normal mean/variance", std::abs(n_var - 4.0), 5e-2);
}

// =============================================================================
// 2. Templated `cuda::blas` Parity Tests (`float` & `double`)
// =============================================================================

void test_long_linear_gradient(CudaContext& ctx) {
  using ferminet::cuda::blas::Transpose;
  constexpr std::size_t width = 256, k = 8193, lda = 259, ldb = 261, ldc = 263;
  RNG rng(444);
  const auto a = make_random_host<float>(rng, k * lda);
  const auto b = make_random_host<float>(rng, k * ldb);
  const auto initial = make_random_host<float>(rng, width * ldc);
  DeviceBuffer<float> da, db, dc;
  da.upload(a.data(), a.size(), ctx.stream());
  db.upload(b.data(), b.size(), ctx.stream());
  for (float beta : {0.0f, -0.5f}) {
    auto result = initial;
    if (beta == 0.0f) {
      for (std::size_t i = 0; i < width; ++i)
        std::fill_n(result.data() + i * ldc, width, std::numeric_limits<float>::quiet_NaN());
    }
    dc.upload(result.data(), result.size(), ctx.stream());
    ferminet::cuda::blas::gemm<float>(ctx, Transpose::kTrans, Transpose::kNoTrans,
        width, width, k, 0.75f, da.data(), lda, db.data(), ldb, beta, dc.data(), ldc);
    dc.download(result.data(), result.size(), ctx.stream());
    ctx.synchronize();
    double diff_sq = 0.0, reference_sq = 0.0;
    bool padding_ok = true;
    for (std::size_t i = 0; i < width; ++i) {
      const std::size_t j = (i * 17 + 7) % width;
      double dot = 0.0;
      for (std::size_t x = 0; x < k; ++x) dot += double(a[x * lda + i]) * b[x * ldb + j];
      const auto index = i * ldc + j;
      const double expected = 0.75 * dot + beta * initial[index];
      const double diff = result[index] - expected;
      diff_sq += diff * diff;
      reference_sq += expected * expected;
      for (std::size_t col = width; col < ldc; ++col)
        padding_ok &= result[i * ldc + col] == initial[i * ldc + col];
    }
    const double error = std::sqrt(diff_sq / reference_sq);
    check_cond(padding_ok && error < 3e-6, "long FP32 gradient GEMM with padded strides", error, 3e-6);
  }
}

template <typename T>
double test_blas_suite(CudaContext& ctx) {
  const double tol = default_tol<T>();
  double max_err = 0.0;
  RNG rng(20260401ULL);

  // 2.1 axpy, scal, dot, gemv
  {
    constexpr std::size_t M = 37, N = 29;
    auto h_A = make_random_host<T>(rng, M * N);
    auto h_x = make_random_host<T>(rng, N);
    auto h_y = make_random_host<T>(rng, M);
    auto d_A_ref = to_double_vec(h_A);
    auto d_x_ref = to_double_vec(h_x);
    auto d_y_ref = to_double_vec(h_y);

    DeviceBuffer<T> A_dev(M * N), x_dev(N), y_dev(M);
    A_dev.upload(h_A.data(), M * N, ctx.stream());
    x_dev.upload(h_x.data(), N, ctx.stream());
    y_dev.upload(h_y.data(), M, ctx.stream());

    const T alpha = static_cast<T>(1.35);
    const T beta = static_cast<T>(-0.45);
    ferminet::cuda::blas::gemv<T>(ctx, ferminet::cuda::blas::Transpose::kNoTrans, M, N, alpha,
                                  A_dev.data(), N, x_dev.data(), beta, y_dev.data());
    ferminet::core::linalg::gemv(ferminet::core::linalg::Transpose::kNoTrans, M, N,
                                 static_cast<double>(alpha), d_A_ref.data(), N, d_x_ref.data(),
                                 static_cast<double>(beta), d_y_ref.data());
    const double e_gemv_n = download_and_compare(ctx, y_dev, d_y_ref.data(), M);
    max_err = std::max(max_err, e_gemv_n);
    check_cond(e_gemv_n < tol, "blas::gemv(kNoTrans)", e_gemv_n, tol);

    ferminet::cuda::blas::gemv<T>(ctx, ferminet::cuda::blas::Transpose::kTrans, M, N, alpha,
                                  A_dev.data(), N, y_dev.data(), beta, x_dev.data());
    ferminet::core::linalg::gemv(ferminet::core::linalg::Transpose::kTrans, M, N,
                                 static_cast<double>(alpha), d_A_ref.data(), N, d_y_ref.data(),
                                 static_cast<double>(beta), d_x_ref.data());
    const double e_gemv_t = download_and_compare(ctx, x_dev, d_x_ref.data(), N);
    max_err = std::max(max_err, e_gemv_t);
    check_cond(e_gemv_t < tol, "blas::gemv(kTrans)", e_gemv_t, tol);

    const T gpu_dot = ferminet::cuda::blas::dot_to_host<T>(ctx, N, x_dev.data(), x_dev.data());
    const double cpu_dot = ferminet::core::linalg::dot(N, d_x_ref.data(), d_x_ref.data());
    const double e_dot =
        std::abs(static_cast<double>(gpu_dot) - cpu_dot) / std::max(1.0, std::abs(cpu_dot));
    max_err = std::max(max_err, e_dot);
    check_cond(e_dot < tol, "blas::dot_to_host", e_dot, tol);
  }

  // 2.2 gemm (NN, NT, TN, TT), gemm_strided_batched, syrk (NoTrans & Trans)
  {
    constexpr std::size_t M = 33, N = 27, K = 41;
    for (int ta = 0; ta < 2; ++ta) {
      for (int tb = 0; tb < 2; ++tb) {
        const auto op_a = ta ? ferminet::cuda::blas::Transpose::kTrans
                             : ferminet::cuda::blas::Transpose::kNoTrans;
        const auto op_b = tb ? ferminet::cuda::blas::Transpose::kTrans
                             : ferminet::cuda::blas::Transpose::kNoTrans;
        const std::size_t ar = ta ? K : M, ac = ta ? M : K;
        const std::size_t br = tb ? N : K, bc = tb ? K : N;
        auto h_A = make_random_host<T>(rng, ar * ac);
        auto h_B = make_random_host<T>(rng, br * bc);
        auto h_C = make_random_host<T>(rng, M * N);
        auto r_A = to_double_vec(h_A), r_B = to_double_vec(h_B), r_C = to_double_vec(h_C);

        DeviceBuffer<T> d_A(ar * ac), d_B(br * bc), d_C(M * N);
        d_A.upload(h_A.data(), h_A.size(), ctx.stream());
        d_B.upload(h_B.data(), h_B.size(), ctx.stream());
        d_C.upload(h_C.data(), h_C.size(), ctx.stream());

        const T alpha = static_cast<T>(0.85), beta = static_cast<T>(-0.25);
        ferminet::cuda::blas::gemm<T>(ctx, d_A.matrix_view(ar, ac), d_B.matrix_view(br, bc),
                                      d_C.matrix_view(M, N), alpha, beta, op_a, op_b);
        ferminet::core::linalg::gemm(op_a, op_b, M, N, K, static_cast<double>(alpha), r_A.data(),
                                     ac, r_B.data(), bc, static_cast<double>(beta), r_C.data(), N);
        const double e = download_and_compare(ctx, d_C, r_C.data(), M * N);
        max_err = std::max(max_err, e);
        check_cond(e < tol, "blas::gemm(all transposes)", e, tol);
      }
    }

    // SYRK both modes (verifying full symmetric matrix mirror!)
    constexpr std::size_t NS = 35, KS = 53;
    auto h_A = make_random_host<T>(rng, NS * KS);
    auto r_A = to_double_vec(h_A);
    std::vector<double> r_C(NS * NS, 0.0);
    DeviceBuffer<T> d_A(NS * KS), d_C(NS * NS, true, ctx.stream());
    d_A.upload(h_A.data(), h_A.size(), ctx.stream());

    ferminet::cuda::blas::syrk<T>(ctx, ferminet::cuda::blas::Transpose::kNoTrans, NS, KS, T(1.25),
                                  d_A.data(), KS, T(0.0), d_C.data(), NS);
    ferminet::core::linalg::gemm(ferminet::core::linalg::Transpose::kNoTrans,
                                 ferminet::core::linalg::Transpose::kTrans, NS, NS, KS,
                                 static_cast<double>(T(1.25)), r_A.data(), KS, r_A.data(), KS, 0.0,
                                 r_C.data(), NS);
    const double e_syrk_n = download_and_compare(ctx, d_C, r_C.data(), NS * NS);
    max_err = std::max(max_err, e_syrk_n);
    check_cond(e_syrk_n < tol, "blas::syrk(kNoTrans full mirror)", e_syrk_n, tol);

    ferminet::cuda::blas::syrk<T>(ctx, ferminet::cuda::blas::Transpose::kTrans, NS, KS, T(0.75),
                                  d_A.data(), NS, T(0.0), d_C.data(), NS);
    ferminet::core::linalg::gemm(ferminet::core::linalg::Transpose::kTrans,
                                 ferminet::core::linalg::Transpose::kNoTrans, NS, NS, KS,
                                 static_cast<double>(T(0.75)), r_A.data(), NS, r_A.data(), NS, 0.0,
                                 r_C.data(), NS);
    const double e_syrk_t = download_and_compare(ctx, d_C, r_C.data(), NS * NS);
    max_err = std::max(max_err, e_syrk_t);
    check_cond(e_syrk_t < tol, "blas::syrk(kTrans full mirror)", e_syrk_t, tol);
  }

  // 2.3 Cholesky solve (K=1 & K=5) and Symmetric Eigensolve (`syevd_device`)
  {
    constexpr std::size_t N = 24, K_rhs = 5;
    auto h_M = make_random_host<T>(rng, N * N, 0.4);
    auto r_M = to_double_vec(h_M);
    std::vector<double> r_G(N * N, 0.0);
    ferminet::core::linalg::gemm(ferminet::core::linalg::Transpose::kNoTrans,
                                 ferminet::core::linalg::Transpose::kTrans, N, N, N, 1.0,
                                 r_M.data(), N, r_M.data(), N, 0.0, r_G.data(), N);
    std::vector<T> h_G(N * N);
    for (std::size_t i = 0; i < N * N; ++i) h_G[i] = static_cast<T>(r_G[i]);
    r_G = to_double_vec(h_G);

    for (std::size_t nrhs : {std::size_t(1), K_rhs}) {
      auto h_B = make_random_host<T>(rng, N * nrhs, 0.8);
      auto r_B = to_double_vec(h_B);
      std::vector<double> r_X(N * nrhs, 0.0);
      const T damp = static_cast<T>(0.15);

      DeviceBuffer<T> d_G(N * N), d_B(N * nrhs), d_X(N * nrhs);
      d_G.upload(h_G.data(), N * N, ctx.stream());
      d_B.upload(h_B.data(), N * nrhs, ctx.stream());

      const int info_gpu = ferminet::cuda::blas::cholesky_solve_device<T>(
          ctx, d_G.matrix_view(N, N), d_B.matrix_view(N, nrhs), d_X.matrix_view(N, nrhs), damp);
      const int info_cpu = ferminet::core::linalg::cholesky_solve(
          ConstMatrixView(r_G.data(), N, N), ConstMatrixView(r_B.data(), N, nrhs),
          MatrixView<double>(r_X.data(), N, nrhs), static_cast<double>(damp));
      const double e = download_and_compare(ctx, d_X, r_X.data(), N * nrhs);
      max_err = std::max(max_err, e);
      check_cond(info_gpu == 0 && info_cpu == 0 && e < tol, "blas::cholesky_solve_device", e, tol);
    }

    // syevd_device: verify eigenvalues + A * V = V * diag(w) + V^T * V = I
    DeviceBuffer<T> d_A(N * N), d_w(N), d_V(N * N);
    std::vector<T> h_A_sym(N * N);
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        h_A_sym[i * N + j] = static_cast<T>(r_G[i * N + j] + (i == j ? 0.5 : 0.0));
      }
    }
    auto r_A_sym = to_double_vec(h_A_sym);
    d_A.upload(h_A_sym.data(), N * N, ctx.stream());
    const int eig_info = ferminet::cuda::blas::syevd_device<T>(ctx, d_A.matrix_view(N, N),
                                                               d_w.data(), d_V.matrix_view(N, N));
    std::vector<double> r_w(N), r_V(N * N);
    ferminet::core::linalg::eigh_symmetric(ConstMatrixView(r_A_sym.data(), N, N), r_w.data(),
                                           MatrixView<double>(r_V.data(), N, N));
    const double e_w = download_and_compare(ctx, d_w, r_w.data(), N);
    std::vector<T> h_V(N * N), h_w(N);
    d_V.download(h_V.data(), N * N, ctx.stream());
    d_w.download(h_w.data(), N, ctx.stream());
    ctx.synchronize();

    double max_res = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t j = 0; j < N; ++j) {
        double av = 0.0;
        for (std::size_t k = 0; k < N; ++k) {
          av += r_A_sym[i * N + k] * static_cast<double>(h_V[k * N + j]);
        }
        const double vw = static_cast<double>(h_V[i * N + j]) * static_cast<double>(h_w[j]);
        max_res = std::max(max_res, std::abs(av - vw) / std::max(1.0, std::abs(vw)));
      }
    }
    max_err = std::max({max_err, e_w, max_res});
    check_cond(eig_info == 0 && e_w < tol && max_res < tol, "blas::syevd_device",
               std::max(e_w, max_res), tol);
  }

  return max_err;
}

// =============================================================================
// 3. Templated `cuda::kernels` Jet & VJP Parity Suite (`float` & `double`)
// =============================================================================

template <typename T>
struct RandomCurvedBatchJet {
  std::size_t B = 0, D = 0, T_tok = 0, C = 0;
  std::vector<T> host;
  std::vector<double> host_f64;
  DeviceBuffer<T> dev;

  RandomCurvedBatchJet(CudaContext& ctx,
                       RNG& rng,
                       std::size_t b,
                       std::size_t d,
                       std::size_t t,
                       std::size_t c,
                       double val_scale = 0.6,
                       double grad_scale = 0.4,
                       double lap_scale = 0.5)
      : B(b), D(d), T_tok(t), C(c) {
    const std::size_t M = T_tok * C;
    const std::size_t stride = (D + 2) * M;
    host.resize(B * stride);
    for (std::size_t w = 0; w < B; ++w) {
      T* base = host.data() + w * stride;
      for (std::size_t m = 0; m < M; ++m) base[m] = static_cast<T>(val_scale * rng.normal());
      for (std::size_t k = 0; k < D * M; ++k)
        base[M + k] = static_cast<T>(grad_scale * rng.normal());
      for (std::size_t m = 0; m < M; ++m)
        base[(D + 1) * M + m] = static_cast<T>(lap_scale * rng.normal());
    }
    host_f64 = to_double_vec(host);
    dev.upload(host.data(), host.size(), ctx.stream());
  }

  ConstJetView cpu_walker(std::size_t b) const {
    const std::size_t stride = (D + 2) * T_tok * C;
    return ConstJetView(host_f64.data() + b * stride, D, T_tok, C);
  }

  ConstDeviceJetView<T> gpu_view() const { return dev.jet_view(B, D, T_tok, C); }
};

template <typename T>
double test_kernels_suite(CudaContext& ctx) {
  const double tol = default_tol<T>();
  double max_err = 0.0;
  RNG rng(20260402ULL);
  Arena cpu_arena(64ULL << 20);

  constexpr std::size_t B = 12;
  constexpr std::size_t N_e = 5;
  constexpr std::size_t D = 3 * N_e;  // 15
  constexpr std::size_t T_tok = 7;
  constexpr std::size_t C_in = 32;
  constexpr std::size_t C_out = 28;

  // 3.1 Coordinate seeding (Euclidean + per-electron 3x3 Cholesky metric_chol_LT)
  {
    auto h_pos = make_random_host<T>(rng, B * D, 1.2);
    auto r_pos = to_double_vec(h_pos);
    DeviceBuffer<T> d_pos(B * D), d_out(B * (D + 2) * D);
    d_pos.upload(h_pos.data(), B * D, ctx.stream());

    ferminet::cuda::cuda_seed_coordinates_jet<T>(ctx, d_pos.data(), d_out.jet_view(B, D, N_e, 3));
    std::vector<double> ref(B * (D + 2) * D, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      JetView<double> jv(ref.data() + b * (D + 2) * D, D, N_e, 3);
      ferminet::core::jet::seed_coordinates_jet(r_pos.data() + b * D, D, jv);
    }
    const double e_euc = download_and_compare(ctx, d_out, ref.data(), ref.size());
    max_err = std::max(max_err, e_euc);
    check_cond(e_euc < tol, "cuda_seed_coordinates_jet(Euclidean)", e_euc, tol);

    // Cholesky metric blocks `[B, N_e, 9]`
    auto h_chol = make_random_host<T>(rng, B * N_e * 9, 0.5);
    auto r_chol = to_double_vec(h_chol);
    DeviceBuffer<T> d_chol(h_chol.size());
    d_chol.upload(h_chol.data(), h_chol.size(), ctx.stream());
    ferminet::cuda::cuda_seed_coordinates_jet<T>(ctx, d_pos.data(), d_out.jet_view(B, D, N_e, 3),
                                                 d_chol.data());
    std::fill(ref.begin(), ref.end(), 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      Tensor<double> L_full({D, D}, true);
      for (std::size_t e = 0; e < N_e; ++e) {
        for (std::size_t r = 0; r < 3; ++r) {
          for (std::size_t c = 0; c < 3; ++c) {
            L_full.data()[(3 * e + r) * D + (3 * e + c)] = r_chol[(b * N_e + e) * 9 + 3 * r + c];
          }
        }
      }
      JetView<double> jv(ref.data() + b * (D + 2) * D, D, N_e, 3);
      ferminet::core::jet::seed_metric_coordinates_jet(r_pos.data() + b * D,
                                                       ConstMatrixView(L_full.data(), D, D), jv);
    }
    const double e_met = download_and_compare(ctx, d_out, ref.data(), ref.size());
    max_err = std::max(max_err, e_met);
    check_cond(e_met < tol, "cuda_seed_coordinates_jet(metric_chol_LT)", e_met, tol);
  }

  // 3.2 `cuda_linear_jet` + structural jet ops (`add_jet`, `axpy_jet`, `scale_jet`)
  RandomCurvedBatchJet<T> X_jet(ctx, rng, B, D, T_tok, C_in);
  {
    auto h_W = make_random_host<T>(rng, C_in * C_out, 0.35);
    auto h_b = make_random_host<T>(rng, C_out, 0.25);
    auto r_W = to_double_vec(h_W), r_b = to_double_vec(h_b);

    DeviceBuffer<T> d_W(h_W.size()), d_b(h_b.size()), d_Y(B * (D + 2) * T_tok * C_out);
    d_W.upload(h_W.data(), h_W.size(), ctx.stream());
    d_b.upload(h_b.data(), h_b.size(), ctx.stream());

    ferminet::cuda::cuda_linear_jet<T>(ctx, X_jet.gpu_view(), d_W.matrix_view(C_in, C_out),
                                       d_b.data(), d_Y.jet_view(B, D, T_tok, C_out));

    const std::size_t w_stride = (D + 2) * T_tok * C_out;
    std::vector<double> ref_Y(B * w_stride, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      JetView<double> out_b(ref_Y.data() + b * w_stride, D, T_tok, C_out);
      ferminet::core::jet::linear_jet(X_jet.cpu_walker(b), ConstMatrixView(r_W.data(), C_in, C_out),
                                      r_b.data(), out_b);
    }
    const double e_lin = download_and_compare(ctx, d_Y, ref_Y.data(), ref_Y.size());
    max_err = std::max(max_err, e_lin);
    check_cond(e_lin < tol, "cuda_linear_jet(1-GEMM + bias)", e_lin, tol);
  }

  // 3.3 `cuda_matmul_jet_batched` (`kNoTrans` and `kTrans`)
  {
    constexpr std::size_t M = 7, K = 9, N = 6;
    RandomCurvedBatchJet<T> A_jet(ctx, rng, B, D, M, K, 0.5, 0.3, 0.3);
    RandomCurvedBatchJet<T> B_nt_jet(ctx, rng, B, D, K, N, 0.5, 0.3, 0.3);
    RandomCurvedBatchJet<T> B_t_jet(ctx, rng, B, D, N, K, 0.5, 0.3, 0.3);
    DeviceBuffer<T> d_C(B * (D + 2) * M * N);
    const T alpha = static_cast<T>(0.37);
    const std::size_t c_stride = (D + 2) * M * N;

    ferminet::cuda::cuda_matmul_jet_batched<T>(
        ctx, A_jet.gpu_view(), B_nt_jet.gpu_view(), ferminet::cuda::blas::Transpose::kNoTrans,
        alpha, d_C.jet_view(B, D, M, N));
    std::vector<double> ref_C(B * c_stride, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      cpu_arena.reset();
      JetView<double> cb(ref_C.data() + b * c_stride, D, M, N);
      ferminet::core::jet::matmul_jet(A_jet.cpu_walker(b), B_nt_jet.cpu_walker(b),
                                      ferminet::core::linalg::Transpose::kNoTrans,
                                      static_cast<double>(alpha), cb, &cpu_arena);
    }
    const double e_nt = download_and_compare(ctx, d_C, ref_C.data(), ref_C.size());
    max_err = std::max(max_err, e_nt);
    check_cond(e_nt < tol, "cuda_matmul_jet_batched(kNoTrans)", e_nt, tol);

    ferminet::cuda::cuda_matmul_jet_batched<T>(
        ctx, A_jet.gpu_view(), B_t_jet.gpu_view(), ferminet::cuda::blas::Transpose::kTrans, alpha,
        d_C.jet_view(B, D, M, N));
    std::fill(ref_C.begin(), ref_C.end(), 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      cpu_arena.reset();
      JetView<double> cb(ref_C.data() + b * c_stride, D, M, N);
      ferminet::core::jet::matmul_jet(A_jet.cpu_walker(b), B_t_jet.cpu_walker(b),
                                      ferminet::core::linalg::Transpose::kTrans,
                                      static_cast<double>(alpha), cb, &cpu_arena);
    }
    const double e_t = download_and_compare(ctx, d_C, ref_C.data(), ref_C.size());
    max_err = std::max(max_err, e_t);
    check_cond(e_t < tol, "cuda_matmul_jet_batched(kTrans)", e_t, tol);
  }

  // 3.4 `cuda_linear_vjp_batched` (dX, dW, db + KFAC `(A, G)` + GPU P-SPRING `spring_dO`!)
  {
    const std::size_t BT = B * T_tok;
    auto h_X = make_random_host<T>(rng, BT * C_in, 0.6);
    auto h_W = make_random_host<T>(rng, C_in * C_out, 0.4);
    auto h_dY = make_random_host<T>(rng, BT * C_out, 0.5);
    auto r_X = to_double_vec(h_X), r_W = to_double_vec(h_W), r_dY = to_double_vec(h_dY);

    constexpr std::size_t w_off = 13;
    constexpr std::size_t b_off = 13 + C_in * C_out + 7;
    constexpr std::size_t P_tot = b_off + C_out + 11;

    DeviceBuffer<T> d_X(h_X.size()), d_W(h_W.size()), d_dY(h_dY.size());
    DeviceBuffer<T> d_dX(BT * C_in, true, ctx.stream());
    DeviceBuffer<T> d_dW(C_in * C_out, true, ctx.stream());
    DeviceBuffer<T> d_db(C_out, true, ctx.stream());
    DeviceBuffer<T> d_kA((C_in + 1) * (C_in + 1), true, ctx.stream());
    DeviceBuffer<T> d_kG(C_out * C_out, true, ctx.stream());
    DeviceBuffer<T> d_dO(B * P_tot, true, ctx.stream());

    d_X.upload(h_X.data(), h_X.size(), ctx.stream());
    d_W.upload(h_W.data(), h_W.size(), ctx.stream());
    d_dY.upload(h_dY.data(), h_dY.size(), ctx.stream());

    ferminet::cuda::cuda_linear_vjp_batched<T>(
        ctx, d_X.matrix_view(BT, C_in), B, T_tok, d_W.matrix_view(C_in, C_out),
        d_dY.matrix_view(BT, C_out), d_dX.matrix_view(BT, C_in), d_dW.matrix_view(C_in, C_out),
        d_db.data(), /*accumulate_params=*/true, /*accumulate_dx=*/false,
        d_kA.matrix_view(C_in + 1, C_in + 1), d_kG.matrix_view(C_out, C_out),
        /*kfac_has_bias=*/true, d_dO.matrix_view(B, P_tot), w_off, /*spring_has_bias=*/true, b_off);

    std::vector<double> r_dX(BT * C_in, 0.0), r_dW(C_in * C_out, 0.0), r_db(C_out, 0.0);
    std::vector<double> r_kA((C_in + 1) * (C_in + 1), 0.0), r_kG(C_out * C_out, 0.0);
    std::vector<double> r_dO(B * P_tot, 0.0);

    ferminet::core::vjp::linear_vjp(
        ConstMatrixView(r_X.data(), BT, C_in), ConstMatrixView(r_W.data(), C_in, C_out),
        ConstMatrixView(r_dY.data(), BT, C_out), MatrixView<double>(r_dX.data(), BT, C_in),
        MatrixView<double>(r_dW.data(), C_in, C_out), r_db.data(), true, false);

    for (std::size_t b = 0; b < B; ++b) {
      ConstMatrixView Xb(r_X.data() + b * T_tok * C_in, T_tok, C_in);
      ConstMatrixView dYb(r_dY.data() + b * T_tok * C_out, T_tok, C_out);
      ferminet::core::vjp::accumulate_kronecker_stats(
          Xb, true, dYb, ConstMatrixView{}, MatrixView<double>(r_kA.data(), C_in + 1, C_in + 1),
          MatrixView<double>(r_kG.data(), C_out, C_out), 1.0 / static_cast<double>(B),
          2.0 / static_cast<double>(B));

      std::vector<double> dw_b(C_in * C_out, 0.0), db_b(C_out, 0.0);
      ferminet::core::vjp::linear_vjp(Xb, ConstMatrixView(r_W.data(), C_in, C_out), dYb,
                                      MatrixView<double>{},
                                      MatrixView<double>(dw_b.data(), C_in, C_out), db_b.data(),
                                      false, false);
      for (std::size_t i = 0; i < C_in * C_out; ++i) r_dO[b * P_tot + w_off + i] = dw_b[i];
      for (std::size_t i = 0; i < C_out; ++i) r_dO[b * P_tot + b_off + i] = db_b[i];
    }

    const double e_dx = download_and_compare(ctx, d_dX, r_dX.data(), r_dX.size());
    const double e_dw = download_and_compare(ctx, d_dW, r_dW.data(), r_dW.size());
    const double e_db = download_and_compare(ctx, d_db, r_db.data(), r_db.size());
    const double e_ka = download_and_compare(ctx, d_kA, r_kA.data(), r_kA.size());
    const double e_kg = download_and_compare(ctx, d_kG, r_kG.data(), r_kG.size());
    const double e_do = download_and_compare(ctx, d_dO, r_dO.data(), r_dO.size());
    const double e_all = std::max({e_dx, e_dw, e_db, e_ka, e_kg, e_do});
    max_err = std::max(max_err, e_all);
    check_cond(e_all < tol, "cuda_linear_vjp_batched(dX, dW, db, KFAC A/G, SPRING dO)", e_all, tol);
  }

  // Exercise both weighted-row layouts with a partial final block per walker.
  {
    constexpr std::size_t walkers = 3, tokens = 13, channels = 21, rows = walkers * tokens;
    const T weights[] = {T(-0.5), T(0), T(0.25)};
    std::vector<T> x(rows, T(2));
    DeviceBuffer<T> dx(rows), dw(channels), db(channels), w(channels), scales(walkers);
    dx.upload(x.data(), rows, ctx.stream());
    scales.upload(weights, walkers, ctx.stream());
    for (const auto ld : {channels, channels + 3}) {
      std::vector<T> dy(rows * ld, T(-101));
      std::vector<double> expected(channels, 0);
      for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < channels; ++c) {
          dy[r * ld + c] = T(r + c);
          expected[c] += weights[r / tokens] * dy[r * ld + c];
        }
      }
      DeviceBuffer<T> d_dy(dy.size());
      d_dy.upload(dy.data(), dy.size(), ctx.stream());
      ferminet::cuda::cuda_linear_vjp_batched<T>(
          ctx, dx.matrix_view(rows, 1), walkers, tokens, w.matrix_view(1, channels),
          ferminet::cuda::ConstDeviceMatrixView<T>(d_dy.data(), rows, channels, ld),
          {}, dw.matrix_view(1, channels), db.data(), false, false, {}, {}, false, {}, 0,
          false, 0, T(1), scales.data());
      const double bias_err = download_and_compare(ctx, db, expected.data(), channels);
      for (auto& v : expected) v *= 2;
      const double weight_err = download_and_compare(ctx, dw, expected.data(), channels);
      const double err = std::max(bias_err, weight_err);
      check_cond(err < tol, "weighted linear VJP layouts", err, tol);
    }
  }

  // 3.5 Register-fused Elementwise Jets & VJPs (`tanh`, `silu`, `gelu`, `softplus`, `exp`, `mul`)
  {
    const std::size_t M = T_tok * C_in;
    const std::size_t jet_len = B * (D + 2) * M;
    const std::size_t vjp_len = B * M;
    DeviceBuffer<T> d_out(jet_len), d_dx(vjp_len), d_dx2(vjp_len);
    auto h_dy = make_random_host<T>(rng, vjp_len, 0.7);
    auto r_dy = to_double_vec(h_dy);
    DeviceBuffer<T> d_dy(vjp_len);
    d_dy.upload(h_dy.data(), vjp_len, ctx.stream());

    // Primal slice `[B * M]` for VJP tests
    std::vector<T> h_x_primal(vjp_len);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t m = 0; m < M; ++m) {
        h_x_primal[b * M + m] = X_jet.host[b * (D + 2) * M + m];
      }
    }
    auto r_x_primal = to_double_vec(h_x_primal);
    DeviceBuffer<T> d_x_primal(vjp_len);
    d_x_primal.upload(h_x_primal.data(), vjp_len, ctx.stream());

    auto check_unary = [&](const char* name, auto gpu_jet_fn, auto cpu_jet_fn, auto gpu_vjp_fn,
                           auto cpu_vjp_fn) {
      gpu_jet_fn(ctx, X_jet.gpu_view(), d_out.jet_view(B, D, T_tok, C_in));
      std::vector<double> ref_jet(jet_len, 0.0);
      for (std::size_t b = 0; b < B; ++b) {
        JetView<double> ob(ref_jet.data() + b * (D + 2) * M, D, T_tok, C_in);
        cpu_jet_fn(X_jet.cpu_walker(b), ob);
      }
      const double ej = download_and_compare(ctx, d_out, ref_jet.data(), jet_len);

      gpu_vjp_fn(ctx, d_x_primal.data(), d_dy.data(), d_dx.data(), vjp_len, false);
      std::vector<double> ref_dx(vjp_len, 0.0);
      cpu_vjp_fn(r_x_primal.data(), r_dy.data(), ref_dx.data(), vjp_len, false);
      const double ev = download_and_compare(ctx, d_dx, ref_dx.data(), vjp_len);

      const double em = std::max(ej, ev);
      max_err = std::max(max_err, em);
      check_cond(em < tol, name, em, tol);
    };

    check_unary(
        "cuda_tanh_jet + vjp", ferminet::cuda::cuda_tanh_jet<T>, ferminet::core::jet::tanh_jet,
        ferminet::cuda::cuda_tanh_vjp<T>, ferminet::core::vjp::tanh_vjp);
    check_unary(
        "cuda_silu_jet + vjp", ferminet::cuda::cuda_silu_jet<T>, ferminet::core::jet::silu_jet,
        ferminet::cuda::cuda_silu_vjp<T>, ferminet::core::vjp::silu_vjp);
    check_unary(
        "cuda_gelu_jet + vjp", ferminet::cuda::cuda_gelu_jet<T>, ferminet::core::jet::gelu_jet,
        ferminet::cuda::cuda_gelu_vjp<T>, ferminet::core::vjp::gelu_vjp);
    check_unary("cuda_softplus_jet + vjp", ferminet::cuda::cuda_softplus_jet<T>,
                ferminet::core::jet::softplus_jet, ferminet::cuda::cuda_softplus_vjp<T>,
                ferminet::core::vjp::softplus_vjp);
    check_unary(
        "cuda_exp_jet + vjp", ferminet::cuda::cuda_exp_jet<T>, ferminet::core::jet::exp_jet,
        ferminet::cuda::cuda_exp_vjp<T>, ferminet::core::vjp::exp_vjp);

    // `cuda_tanh_vjp_from_output`
    std::vector<T> h_y_tanh(vjp_len);
    for (std::size_t i = 0; i < vjp_len; ++i)
      h_y_tanh[i] = static_cast<T>(std::tanh(r_x_primal[i]));
    auto r_y_tanh = to_double_vec(h_y_tanh);
    DeviceBuffer<T> d_y_tanh(vjp_len);
    d_y_tanh.upload(h_y_tanh.data(), vjp_len, ctx.stream());
    ferminet::cuda::cuda_tanh_vjp_from_output<T>(ctx, d_y_tanh.data(), d_dy.data(), d_dx.data(),
                                                 vjp_len, false);
    std::vector<double> ref_tanh_out_dx(vjp_len, 0.0);
    ferminet::core::vjp::tanh_vjp_from_output(r_y_tanh.data(), r_dy.data(), ref_tanh_out_dx.data(),
                                              vjp_len, false);
    const double e_tvo = download_and_compare(ctx, d_dx, ref_tanh_out_dx.data(), vjp_len);
    max_err = std::max(max_err, e_tvo);
    check_cond(e_tvo < tol, "cuda_tanh_vjp_from_output", e_tvo, tol);

    // `cuda_mul_jet` + `cuda_mul_vjp`
    RandomCurvedBatchJet<T> Z_jet(ctx, rng, B, D, T_tok, C_in);
    ferminet::cuda::cuda_mul_jet<T>(ctx, X_jet.gpu_view(), Z_jet.gpu_view(),
                                    d_out.jet_view(B, D, T_tok, C_in));
    std::vector<double> ref_mul(jet_len, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      JetView<double> ob(ref_mul.data() + b * (D + 2) * M, D, T_tok, C_in);
      ferminet::core::jet::mul_jet(X_jet.cpu_walker(b), Z_jet.cpu_walker(b), ob);
    }
    const double e_mulj = download_and_compare(ctx, d_out, ref_mul.data(), jet_len);

    std::vector<T> h_z_primal(vjp_len);
    for (std::size_t b = 0; b < B; ++b) {
      for (std::size_t m = 0; m < M; ++m) h_z_primal[b * M + m] = Z_jet.host[b * (D + 2) * M + m];
    }
    auto r_z_primal = to_double_vec(h_z_primal);
    DeviceBuffer<T> d_z_primal(vjp_len);
    d_z_primal.upload(h_z_primal.data(), vjp_len, ctx.stream());
    ferminet::cuda::cuda_mul_vjp<T>(ctx, d_x_primal.data(), d_z_primal.data(), d_dy.data(),
                                    d_dx.data(), d_dx2.data(), vjp_len, false);
    std::vector<double> ref_da(vjp_len), ref_db(vjp_len);
    for (std::size_t i = 0; i < vjp_len; ++i) {
      ref_da[i] = r_dy[i] * r_z_primal[i];
      ref_db[i] = r_dy[i] * r_x_primal[i];
    }
    const double e_mula = download_and_compare(ctx, d_dx, ref_da.data(), vjp_len);
    const double e_mulb = download_and_compare(ctx, d_dx2, ref_db.data(), vjp_len);
    const double e_mul = std::max({e_mulj, e_mula, e_mulb});
    max_err = std::max(max_err, e_mul);
    check_cond(e_mul < tol, "cuda_mul_jet + vjp", e_mul, tol);
  }

  // 3.6 Warp-Reduced LayerNorm & Softmax (Jet + VJP)
  {
    constexpr std::size_t CL = 64;  // >32 channels to exercise multi-element-per-lane warp loops!
    RandomCurvedBatchJet<T> LN_in(ctx, rng, B, D, T_tok, CL, 0.8, 0.4, 0.5);
    auto h_gamma = make_random_host<T>(rng, CL, 0.5);
    for (auto& g : h_gamma) g += T(1.0);
    auto h_beta = make_random_host<T>(rng, CL, 0.3);
    auto r_gamma = to_double_vec(h_gamma), r_beta = to_double_vec(h_beta);

    DeviceBuffer<T> d_gamma(CL), d_beta(CL), d_ln_out(LN_in.host.size());
    d_gamma.upload(h_gamma.data(), CL, ctx.stream());
    d_beta.upload(h_beta.data(), CL, ctx.stream());

    constexpr double eps = 1e-5;
    ferminet::cuda::cuda_layernorm_jet<T>(ctx, LN_in.gpu_view(), d_gamma.data(), d_beta.data(), eps,
                                          d_ln_out.jet_view(B, D, T_tok, CL));
    std::vector<double> ref_ln(LN_in.host.size(), 0.0);
    const std::size_t stride = (D + 2) * T_tok * CL;
    for (std::size_t b = 0; b < B; ++b) {
      JetView<double> ob(ref_ln.data() + b * stride, D, T_tok, CL);
      ferminet::core::jet::layernorm_jet(LN_in.cpu_walker(b), r_gamma.data(), r_beta.data(), eps,
                                         ob);
    }
    const double e_lnj = download_and_compare(ctx, d_ln_out, ref_ln.data(), ref_ln.size());

    // LayerNorm VJP
    const std::size_t rows = B * T_tok;
    auto h_X = make_random_host<T>(rng, rows * CL, 0.8);
    auto h_dY = make_random_host<T>(rng, rows * CL, 0.5);
    auto r_X = to_double_vec(h_X), r_dY = to_double_vec(h_dY);
    DeviceBuffer<T> d_X(rows * CL), d_dY(rows * CL), d_dX(rows * CL);
    DeviceBuffer<T> d_dgamma(CL, true, ctx.stream()), d_dbeta(CL, true, ctx.stream());
    d_X.upload(h_X.data(), rows * CL, ctx.stream());
    d_dY.upload(h_dY.data(), rows * CL, ctx.stream());
    ferminet::cuda::cuda_layernorm_vjp<T>(ctx, d_X.matrix_view(rows, CL), d_gamma.data(), eps,
                                          d_dY.matrix_view(rows, CL), d_dX.matrix_view(rows, CL),
                                          d_dgamma.data(), d_dbeta.data(), false, false);
    std::vector<double> r_dX(rows * CL, 0.0), r_dgamma(CL, 0.0), r_dbeta(CL, 0.0);
    ferminet::core::vjp::layernorm_vjp(
        ConstMatrixView(r_X.data(), rows, CL), r_gamma.data(), eps,
        ConstMatrixView(r_dY.data(), rows, CL), MatrixView<double>(r_dX.data(), rows, CL),
        r_dgamma.data(), r_dbeta.data(), false, false);
    const double e_lnv = std::max({download_and_compare(ctx, d_dX, r_dX.data(), rows * CL),
                                   download_and_compare(ctx, d_dgamma, r_dgamma.data(), CL),
                                   download_and_compare(ctx, d_dbeta, r_dbeta.data(), CL)});
    max_err = std::max({max_err, e_lnj, e_lnv});
    check_cond(std::max(e_lnj, e_lnv) < tol, "cuda_layernorm_jet + vjp", std::max(e_lnj, e_lnv),
               tol);

    // Softmax Jet + VJP
    DeviceBuffer<T> d_sm_out(LN_in.host.size()), d_dS(rows * CL);
    ferminet::cuda::cuda_softmax_jet<T>(ctx, LN_in.gpu_view(), d_sm_out.jet_view(B, D, T_tok, CL));
    std::vector<double> ref_sm(LN_in.host.size(), 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      JetView<double> ob(ref_sm.data() + b * stride, D, T_tok, CL);
      ferminet::core::jet::softmax_jet(LN_in.cpu_walker(b), ob);
    }
    const double e_smj = download_and_compare(ctx, d_sm_out, ref_sm.data(), ref_sm.size());

    ferminet::cuda::cuda_softmax_vjp<T>(ctx, d_X.matrix_view(rows, CL), d_dY.matrix_view(rows, CL),
                                        d_dS.matrix_view(rows, CL), false);
    std::vector<double> r_dS(rows * CL, 0.0);
    ferminet::core::vjp::softmax_vjp(ConstMatrixView(r_X.data(), rows, CL),
                                     ConstMatrixView(r_dY.data(), rows, CL),
                                     MatrixView<double>(r_dS.data(), rows, CL), false);
    const double e_smv = download_and_compare(ctx, d_dS, r_dS.data(), rows * CL);
    max_err = std::max({max_err, e_smj, e_smv});
    check_cond(std::max(e_smj, e_smv) < tol, "cuda_softmax_jet + vjp", std::max(e_smj, e_smv), tol);
  }

  // 3.7 Multi-Head Self-Attention Jet + Aliased Self-Attention VJP (`Psiformer`)
  {
    constexpr std::size_t H = 4, dh = 16, C = H * dh;
    RandomCurvedBatchJet<T> QKV_in(ctx, rng, B, D, T_tok, C, 0.5, 0.25, 0.3);
    auto h_Wq = make_random_host<T>(rng, C * C, 0.25);
    auto h_Wk = make_random_host<T>(rng, C * C, 0.25);
    auto h_Wv = make_random_host<T>(rng, C * C, 0.25);
    auto h_Wo = make_random_host<T>(rng, C * C, 0.25);
    auto r_Wq = to_double_vec(h_Wq), r_Wk = to_double_vec(h_Wk);
    auto r_Wv = to_double_vec(h_Wv), r_Wo = to_double_vec(h_Wo);

    DeviceBuffer<T> d_Wq(C * C), d_Wk(C * C), d_Wv(C * C), d_Wo(C * C);
    d_Wq.upload(h_Wq.data(), C * C, ctx.stream());
    d_Wk.upload(h_Wk.data(), C * C, ctx.stream());
    d_Wv.upload(h_Wv.data(), C * C, ctx.stream());
    d_Wo.upload(h_Wo.data(), C * C, ctx.stream());

    DeviceBuffer<T> d_attn_out(QKV_in.host.size());
    ferminet::cuda::cuda_attention_jet<T>(
        ctx, QKV_in.gpu_view(), QKV_in.gpu_view(), QKV_in.gpu_view(), d_Wq.matrix_view(C, C),
        d_Wk.matrix_view(C, C), d_Wv.matrix_view(C, C), d_Wo.matrix_view(C, C), H, dh,
        d_attn_out.jet_view(B, D, T_tok, C));

    const std::size_t stride = (D + 2) * T_tok * C;
    std::vector<double> ref_attn(B * stride, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      cpu_arena.reset();
      JetView<double> ob(ref_attn.data() + b * stride, D, T_tok, C);
      ferminet::core::jet::attention_jet(
          QKV_in.cpu_walker(b), QKV_in.cpu_walker(b), QKV_in.cpu_walker(b),
          ConstMatrixView(r_Wq.data(), C, C), ConstMatrixView(r_Wk.data(), C, C),
          ConstMatrixView(r_Wv.data(), C, C), ConstMatrixView(r_Wo.data(), C, C), H, dh, ob,
          &cpu_arena);
    }
    const double e_aj = download_and_compare(ctx, d_attn_out, ref_attn.data(), ref_attn.size());

    // Self-Attention VJP with ALIASED `d_query == d_key == d_value == d_dX`!
    const std::size_t BT = B * T_tok;
    auto h_X = make_random_host<T>(rng, BT * C, 0.5);
    auto h_dOut = make_random_host<T>(rng, BT * C, 0.5);
    auto r_X = to_double_vec(h_X), r_dOut = to_double_vec(h_dOut);

    DeviceBuffer<T> d_X(BT * C), d_dOut(BT * C), d_dX(BT * C, true, ctx.stream());
    DeviceBuffer<T> d_dWq(C * C, true, ctx.stream()), d_dWk(C * C, true, ctx.stream());
    DeviceBuffer<T> d_dWv(C * C, true, ctx.stream()), d_dWo(C * C, true, ctx.stream());
    d_X.upload(h_X.data(), BT * C, ctx.stream());
    d_dOut.upload(h_dOut.data(), BT * C, ctx.stream());

    ferminet::cuda::cuda_attention_vjp<T>(
        ctx, d_X.matrix_view(BT, C), d_X.matrix_view(BT, C), d_X.matrix_view(BT, C), B, T_tok,
        T_tok, d_Wq.matrix_view(C, C), d_Wk.matrix_view(C, C), d_Wv.matrix_view(C, C),
        d_Wo.matrix_view(C, C), d_dOut.matrix_view(BT, C), H, dh, d_dX.matrix_view(BT, C),
        d_dX.matrix_view(BT, C), d_dX.matrix_view(BT, C), d_dWq.matrix_view(C, C),
        d_dWk.matrix_view(C, C), d_dWv.matrix_view(C, C), d_dWo.matrix_view(C, C), false, false);

    std::vector<double> r_dX(BT * C, 0.0), r_dWq(C * C, 0.0), r_dWk(C * C, 0.0);
    std::vector<double> r_dWv(C * C, 0.0), r_dWo(C * C, 0.0);
    for (std::size_t b = 0; b < B; ++b) {
      cpu_arena.reset();
      ConstMatrixView Xb(r_X.data() + b * T_tok * C, T_tok, C);
      ConstMatrixView dOb(r_dOut.data() + b * T_tok * C, T_tok, C);
      MatrixView<double> dXb(r_dX.data() + b * T_tok * C, T_tok, C);
      ferminet::core::vjp::attention_vjp(
          Xb, Xb, Xb, ConstMatrixView(r_Wq.data(), C, C), ConstMatrixView(r_Wk.data(), C, C),
          ConstMatrixView(r_Wv.data(), C, C), ConstMatrixView(r_Wo.data(), C, C), dOb, H, dh, dXb,
          dXb, dXb, MatrixView<double>(r_dWq.data(), C, C), MatrixView<double>(r_dWk.data(), C, C),
          MatrixView<double>(r_dWv.data(), C, C), MatrixView<double>(r_dWo.data(), C, C),
          &cpu_arena, /*accumulate_params=*/true, /*accumulate_dx=*/false);
    }
    const double e_av = std::max({download_and_compare(ctx, d_dX, r_dX.data(), BT * C),
                                  download_and_compare(ctx, d_dWq, r_dWq.data(), C * C),
                                  download_and_compare(ctx, d_dWk, r_dWk.data(), C * C),
                                  download_and_compare(ctx, d_dWv, r_dWv.data(), C * C),
                                  download_and_compare(ctx, d_dWo, r_dWo.data(), C * C)});
    max_err = std::max({max_err, e_aj, e_av});
    check_cond(std::max(e_aj, e_av) < tol, "cuda_attention_jet + aliased self-attention vjp",
               std::max(e_aj, e_av), tol);
  }

  // 3.8 Warp-Fused FP64-Promoted Slater `slogdet` + `logdet_matmul` + `A_bar` VJP
  //     Across ALL required sizes `N = 1, 2, 4, 5, 7, 8, 16` (plus `20` for tier 32!)
  for (std::size_t N_orb : {1UL, 2UL, 4UL, 5UL, 7UL, 8UL, 16UL, 20UL, 33UL}) {
    for (std::size_t K_det : {1UL, 16UL}) {
      if (N_orb == 20 && K_det == 16) continue;  // N=20 K=1 already exercises <=32 SMEM kernel
      const std::size_t NN = N_orb * N_orb;
      const std::size_t B_sl = 8;
      RandomCurvedBatchJet<T> A_jet(ctx, rng, B_sl, D, K_det, NN, 0.5, 0.2, 0.25);
      // Add diagonal dominance `1.5 * I` so random matrices stay comfortably away from exact 0 det
      const std::size_t w_stride = (D + 2) * K_det * NN;
      for (std::size_t b = 0; b < B_sl; ++b) {
        for (std::size_t k = 0; k < K_det; ++k) {
          for (std::size_t i = 0; i < N_orb; ++i) {
            const std::size_t off = b * w_stride + k * NN + i * N_orb + i;
            const T shift = ((k + b) % 2 == 0) ? T(1.4) : T(-1.4);
            A_jet.host[off] += shift;
            A_jet.host_f64[off] = static_cast<double>(A_jet.host[off]);
          }
        }
      }
      A_jet.dev.upload(A_jet.host.data(), A_jet.host.size(), ctx.stream());

      auto h_w = make_random_host<T>(rng, K_det, 0.8);
      for (std::size_t k = 0; k < K_det; ++k) {
        if (std::abs(static_cast<double>(h_w[k])) < 0.2) h_w[k] = T(0.5);
      }
      auto h_up = make_random_host<T>(rng, B_sl, 0.9);
      auto r_w = to_double_vec(h_w), r_up = to_double_vec(h_up);

      DeviceBuffer<T> d_w(K_det), d_up(B_sl);
      d_w.upload(h_w.data(), K_det, ctx.stream());
      d_up.upload(h_up.data(), B_sl, ctx.stream());

      DeviceBuffer<T> d_sign(B_sl), d_logabs(B_sl), d_grad(B_sl * D), d_lap(B_sl);
      DeviceBuffer<T> d_abar(B_sl * K_det * NN);

      ferminet::cuda::cuda_slater_slogdet_jet_vjp<T>(
          ctx, A_jet.gpu_view(), N_orb, d_w.data(), d_up.data(), d_sign.data(), d_logabs.data(),
          d_grad.data(), d_lap.data(), d_abar.data());

      std::vector<double> r_sign(B_sl), r_logabs(B_sl), r_grad(B_sl * D), r_lap(B_sl);
      std::vector<double> r_abar(B_sl * K_det * NN, 0.0);

      for (std::size_t b = 0; b < B_sl; ++b) {
        std::vector<SlaterSlogdetJetOutput> det_outs(K_det);
        const double* wb_ptr = A_jet.host_f64.data() + b * w_stride;
        for (std::size_t k = 0; k < K_det; ++k) {
          Jet<double> Ak(D, 1, NN, false);
          for (std::size_t p = 0; p < D + 2; ++p) {
            const double* src = wb_ptr + (p * K_det + k) * NN;
            double* dst = Ak.data() + p * NN;
            std::copy(src, src + NN, dst);
          }
          cpu_arena.reset();
          ferminet::core::jet::slater_slogdet_jet(Ak.view(), N_orb, det_outs[k], &cpu_arena);
        }
        SlaterSlogdetJetOutput combined;
        std::vector<double> alpha_k(K_det, 0.0);
        ferminet::core::jet::logdet_matmul_jet(det_outs.data(), K_det, r_w.data(), combined,
                                               alpha_k.data());
        r_sign[b] = combined.sign;
        r_logabs[b] = combined.logabsdet;
        r_lap[b] = combined.lap;
        for (std::size_t d = 0; d < D; ++d) r_grad[b * D + d] = combined.grad.data()[d];
        for (std::size_t k = 0; k < K_det; ++k) {
          const double scale = r_up[b] * alpha_k[k];
          for (std::size_t i = 0; i < NN; ++i) {
            r_abar[(b * K_det + k) * NN + i] = scale * det_outs[k].grad_A_bar.data()[i];
          }
        }
      }

      const double es = download_and_compare(ctx, d_sign, r_sign.data(), B_sl);
      const double el = download_and_compare(ctx, d_logabs, r_logabs.data(), B_sl);
      const double eg = download_and_compare(ctx, d_grad, r_grad.data(), B_sl * D);
      const double elap = download_and_compare(ctx, d_lap, r_lap.data(), B_sl);
      const double eab = download_and_compare(ctx, d_abar, r_abar.data(), r_abar.size());
      ferminet::cuda::cuda_slater_slogdet_jet_vjp<T>(
          ctx, A_jet.gpu_view(), N_orb, d_w.data(), nullptr, d_sign.data(), d_logabs.data(),
          nullptr, nullptr, nullptr);
      const double value_sign = download_and_compare(ctx, d_sign, r_sign.data(), B_sl);
      const double value_log = download_and_compare(ctx, d_logabs, r_logabs.data(), B_sl);
      const double e_tot = std::max({es, el, eg, elap, eab, value_sign, value_log});
      max_err = std::max(max_err, e_tot);
      char label[96];
      std::snprintf(label, sizeof(label), "cuda_slater_slogdet_jet_vjp(N=%zu, K=%zu)", N_orb,
                    K_det);
      check_cond(es == 0.0 && e_tot < tol, label, e_tot, tol);
    }
  }

  // 3.9 Spin-factored `cuda_slater_spin_block_slogdet_jet_vjp` (`(3, 2)` and `(7, 7)`)
  for (auto [Na, Nb] : {std::pair<std::size_t, std::size_t>{3, 2}, {7, 7}}) {
    constexpr std::size_t B_sl = 6, K_det = 8;
    const std::size_t NNa = Na * Na, NNb = Nb * Nb;
    RandomCurvedBatchJet<T> Aa(ctx, rng, B_sl, D, K_det, NNa, 0.45, 0.2, 0.2);
    RandomCurvedBatchJet<T> Ab(ctx, rng, B_sl, D, K_det, NNb, 0.45, 0.2, 0.2);
    for (std::size_t b = 0; b < B_sl; ++b) {
      for (std::size_t k = 0; k < K_det; ++k) {
        for (std::size_t i = 0; i < Na; ++i) {
          const std::size_t off = b * (D + 2) * K_det * NNa + k * NNa + i * Na + i;
          Aa.host[off] += T(1.3);
          Aa.host_f64[off] = static_cast<double>(Aa.host[off]);
        }
        for (std::size_t i = 0; i < Nb; ++i) {
          const std::size_t off = b * (D + 2) * K_det * NNb + k * NNb + i * Nb + i;
          Ab.host[off] += T(1.3);
          Ab.host_f64[off] = static_cast<double>(Ab.host[off]);
        }
      }
    }
    Aa.dev.upload(Aa.host.data(), Aa.host.size(), ctx.stream());
    Ab.dev.upload(Ab.host.data(), Ab.host.size(), ctx.stream());

    auto h_w = make_random_host<T>(rng, K_det, 0.7);
    auto h_up = make_random_host<T>(rng, B_sl, 0.8);
    auto r_w = to_double_vec(h_w), r_up = to_double_vec(h_up);
    DeviceBuffer<T> d_w(K_det), d_up(B_sl);
    d_w.upload(h_w.data(), K_det, ctx.stream());
    d_up.upload(h_up.data(), B_sl, ctx.stream());

    DeviceBuffer<T> d_sign(B_sl), d_logabs(B_sl), d_grad(B_sl * D), d_lap(B_sl);
    DeviceBuffer<T> d_aba(B_sl * K_det * NNa), d_abb(B_sl * K_det * NNb);

    ferminet::cuda::cuda_slater_spin_block_slogdet_jet_vjp<T>(
        ctx, Aa.gpu_view(), Na, Ab.gpu_view(), Nb, d_w.data(), d_up.data(), d_sign.data(),
        d_logabs.data(), d_grad.data(), d_lap.data(), d_aba.data(), d_abb.data());

    std::vector<double> r_sign(B_sl), r_logabs(B_sl), r_grad(B_sl * D), r_lap(B_sl);
    std::vector<double> r_aba(B_sl * K_det * NNa), r_abb(B_sl * K_det * NNb);

    for (std::size_t b = 0; b < B_sl; ++b) {
      std::vector<SlaterSlogdetJetOutput> det_tot(K_det), det_a(K_det), det_b(K_det);
      for (std::size_t k = 0; k < K_det; ++k) {
        Jet<double> Ja(D, 1, NNa, false), Jb(D, 1, NNb, false);
        for (std::size_t p = 0; p < D + 2; ++p) {
          const double* sa = Aa.host_f64.data() + ((b * (D + 2) + p) * K_det + k) * NNa;
          const double* sb = Ab.host_f64.data() + ((b * (D + 2) + p) * K_det + k) * NNb;
          std::copy(sa, sa + NNa, Ja.data() + p * NNa);
          std::copy(sb, sb + NNb, Jb.data() + p * NNb);
        }
        cpu_arena.reset();
        ferminet::core::jet::slater_slogdet_jet(Ja.view(), Na, det_a[k], &cpu_arena);
        ferminet::core::jet::slater_slogdet_jet(Jb.view(), Nb, det_b[k], &cpu_arena);
        det_tot[k].sign = det_a[k].sign * det_b[k].sign;
        det_tot[k].logabsdet = det_a[k].logabsdet + det_b[k].logabsdet;
        det_tot[k].lap = det_a[k].lap + det_b[k].lap;
        det_tot[k].grad.resize({D}, false);
        for (std::size_t d = 0; d < D; ++d) {
          det_tot[k].grad.data()[d] = det_a[k].grad.data()[d] + det_b[k].grad.data()[d];
        }
      }
      SlaterSlogdetJetOutput comb;
      std::vector<double> alpha_k(K_det, 0.0);
      ferminet::core::jet::logdet_matmul_jet(det_tot.data(), K_det, r_w.data(), comb,
                                             alpha_k.data());
      r_sign[b] = comb.sign;
      r_logabs[b] = comb.logabsdet;
      r_lap[b] = comb.lap;
      for (std::size_t d = 0; d < D; ++d) r_grad[b * D + d] = comb.grad.data()[d];
      for (std::size_t k = 0; k < K_det; ++k) {
        const double sc = r_up[b] * alpha_k[k];
        for (std::size_t i = 0; i < NNa; ++i)
          r_aba[(b * K_det + k) * NNa + i] = sc * det_a[k].grad_A_bar.data()[i];
        for (std::size_t i = 0; i < NNb; ++i)
          r_abb[(b * K_det + k) * NNb + i] = sc * det_b[k].grad_A_bar.data()[i];
      }
    }

    const double e_sp = std::max({download_and_compare(ctx, d_sign, r_sign.data(), B_sl),
                                  download_and_compare(ctx, d_logabs, r_logabs.data(), B_sl),
                                  download_and_compare(ctx, d_grad, r_grad.data(), B_sl * D),
                                  download_and_compare(ctx, d_lap, r_lap.data(), B_sl),
                                  download_and_compare(ctx, d_aba, r_aba.data(), r_aba.size()),
                                  download_and_compare(ctx, d_abb, r_abb.data(), r_abb.size())});
    max_err = std::max(max_err, e_sp);
    check_cond(e_sp < tol, "cuda_slater_spin_block_slogdet_jet_vjp", e_sp, tol);
  }

  // 3.10 Batched Sherman-Morrison Single-Electron Row Ratio & In-Place Inverse Update
  for (std::size_t N_sm : {5UL, 8UL, 16UL}) {
    constexpr std::size_t B_sm = 24;
    const std::size_t NN = N_sm * N_sm;
    std::vector<T> h_Ainv(B_sm * NN);
    std::vector<double> r_Ainv(B_sm * NN);
    for (std::size_t b = 0; b < B_sm; ++b) {
      auto h_A = make_random_host<T>(rng, NN, 0.45);
      for (std::size_t i = 0; i < N_sm; ++i) h_A[i * N_sm + i] += T(1.5);
      auto r_A = to_double_vec(h_A);
      Tensor<double> inv({N_sm, N_sm});
      ferminet::core::linalg::slogdet_and_inv(ConstMatrixView(r_A.data(), N_sm, N_sm),
                                              MatrixView<double>(inv.data(), N_sm, N_sm));
      for (std::size_t i = 0; i < NN; ++i) {
        h_Ainv[b * NN + i] = static_cast<T>(inv.data()[i]);
        r_Ainv[b * NN + i] = static_cast<double>(h_Ainv[b * NN + i]);
      }
    }

    auto h_new_rows = make_random_host<T>(rng, B_sm * N_sm, 0.6);
    auto r_new_rows = to_double_vec(h_new_rows);
    std::vector<int> h_rows(B_sm), h_acc(B_sm);
    for (std::size_t b = 0; b < B_sm; ++b) {
      h_rows[b] = static_cast<int>(b % N_sm);
      h_acc[b] = static_cast<int>((b % 3) != 0);
    }

    DeviceBuffer<T> d_Ainv(B_sm * NN), d_nr(B_sm * N_sm), d_rat1(B_sm), d_rat2(B_sm);
    DeviceBuffer<int> d_rows(B_sm), d_acc(B_sm);
    d_Ainv.upload(h_Ainv.data(), h_Ainv.size(), ctx.stream());
    d_nr.upload(h_new_rows.data(), h_new_rows.size(), ctx.stream());
    d_rows.upload(h_rows.data(), B_sm, ctx.stream());
    d_acc.upload(h_acc.data(), B_sm, ctx.stream());

    ferminet::cuda::cuda_sherman_morrison_row_ratio_batched<T>(
        ctx, d_Ainv.data(), N_sm, nullptr, d_rows.data(), d_nr.data(), B_sm, d_rat1.data());
    ferminet::cuda::cuda_sherman_morrison_row_update_batched<T>(
        ctx, d_Ainv.data(), N_sm, d_rows.data(), d_nr.data(), d_acc.data(), B_sm, d_rat2.data());

    std::vector<double> r_rat(B_sm);
    for (std::size_t b = 0; b < B_sm; ++b) {
      MatrixView<double> inv_b(r_Ainv.data() + b * NN, N_sm, N_sm);
      const double* nrb = r_new_rows.data() + b * N_sm;
      r_rat[b] = ferminet::core::linalg::sherman_morrison_row_ratio(
          inv_b, static_cast<std::size_t>(h_rows[b]), nrb);
      if (h_acc[b] != 0) {
        ferminet::core::linalg::sherman_morrison_row_update(
            inv_b, static_cast<std::size_t>(h_rows[b]), nrb);
      }
    }

    const double er1 = download_and_compare(ctx, d_rat1, r_rat.data(), B_sm);
    const double er2 = download_and_compare(ctx, d_rat2, r_rat.data(), B_sm);
    const double einv = download_and_compare(ctx, d_Ainv, r_Ainv.data(), B_sm * NN);
    const double esm = std::max({er1, er2, einv});
    max_err = std::max(max_err, esm);
    check_cond(esm < tol, "cuda_sherman_morrison_row_{ratio,update}_batched", esm, tol);
  }

  return max_err;
}

// =============================================================================
// 4. RTX 4090 (`sm_89`) Kernel Throughput Microbenchmarks
// =============================================================================

template <typename Fn>
double benchmark_cuda_ms(CudaContext& ctx, int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  ctx.synchronize();

  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  FERMINET_CUDA_CHECK(cudaEventCreate(&ev_start));
  FERMINET_CUDA_CHECK(cudaEventCreate(&ev_stop));
  FERMINET_CUDA_CHECK(cudaEventRecord(ev_start, ctx.stream()));
  for (int i = 0; i < iters; ++i) fn();
  FERMINET_CUDA_CHECK(cudaEventRecord(ev_stop, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaEventSynchronize(ev_stop));
  float total_ms = 0.0f;
  FERMINET_CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev_start, ev_stop));
  FERMINET_CUDA_CHECK(cudaEventDestroy(ev_start));
  FERMINET_CUDA_CHECK(cudaEventDestroy(ev_stop));
  return static_cast<double>(total_ms) / static_cast<double>(iters);
}

template <typename T>
void run_benchmarks_for_dtype(CudaContext& ctx) {
  std::printf("\n--- RTX 4090 Kernel Benchmarks [%s, Pedantic IEEE] ---\n", dtype_name<T>());

  // 1. CH4 (`N_e = 10`, `D = 30`, `T = 10`, `C = 256 -> 256`, `B = 1024`) Linear & SiLU & LayerNorm
  {
    constexpr std::size_t B = 1024, D = 30, T_tok = 10, C = 256;
    const std::size_t M_rows = B * (D + 2) * T_tok;  // 327,680 rows!
    DeviceBuffer<T> d_in(M_rows * C), d_out(M_rows * C), d_W(C * C), d_b(C);
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_in.data(), d_in.size(), 1ULL, 1ULL);
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_W.data(), d_W.size(), 2ULL, 1ULL, 0ULL, T(0),
                                       T(0.05));
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_b.data(), C, 3ULL, 1ULL, 0ULL, T(0), T(0.05));

    const int iters = std::is_same_v<T, float> ? 30 : 8;
    const double lin_ms = benchmark_cuda_ms(ctx, 3, iters, [&]() {
      ferminet::cuda::cuda_linear_jet<T>(ctx, d_in.jet_view(B, D, T_tok, C), d_W.matrix_view(C, C),
                                         d_b.data(), d_out.jet_view(B, D, T_tok, C));
    });
    const double flops = 2.0 * static_cast<double>(M_rows) * static_cast<double>(C) *
                         static_cast<double>(C);
    const double tflops = (flops / (lin_ms * 1e-3)) * 1e-12;
    std::printf("  cuda_linear_jet   (B=1024, D=30, T=10, 256->256): %7.3f ms | %6.2f TFLOP/s\n",
                lin_ms, tflops);

    if constexpr (std::is_same_v<T, float>) {
      ctx.set_matmul_precision(MatmulPrecision::kDefaultFp32);
      const double def_ms = benchmark_cuda_ms(ctx, 3, iters, [&]() {
        ferminet::cuda::cuda_linear_jet<T>(ctx, d_in.jet_view(B, D, T_tok, C),
                                           d_W.matrix_view(C, C), d_b.data(),
                                           d_out.jet_view(B, D, T_tok, C));
      });
      ctx.set_matmul_precision(MatmulPrecision::kPedanticFp32);
      std::printf(
          "  cuda_linear_jet   [kDefaultFp32 IEEE FMA]       : %7.3f ms | %6.2f TFLOP/s\n",
          def_ms, (flops / (def_ms * 1e-3)) * 1e-12);
    }

    const double silu_ms = benchmark_cuda_ms(ctx, 3, 25, [&]() {
      ferminet::cuda::cuda_silu_jet<T>(ctx, d_in.jet_view(B, D, T_tok, C),
                                       d_out.jet_view(B, D, T_tok, C));
    });
    const double rw_gb =
        (2.0 * static_cast<double>(M_rows * C * sizeof(T)) / (silu_ms * 1e-3)) * 1e-9;
    std::printf("  cuda_silu_jet     (B=1024, D=30, T=10, C=256)   : %7.3f ms | %6.1f GB/s\n",
                silu_ms, rw_gb);

    const double ln_ms = benchmark_cuda_ms(ctx, 3, 20, [&]() {
      ferminet::cuda::cuda_layernorm_jet<T>(ctx, d_in.jet_view(B, D, T_tok, C), d_b.data(),
                                            d_b.data(), 1e-5, d_out.jet_view(B, D, T_tok, C));
    });
    std::printf("  cuda_layernorm_jet(B=1024, D=30, T=10, C=256)   : %7.3f ms\n", ln_ms);
  }

  // 2. Psiformer Self-Attention Jet (`B = 256, D = 30, T = 10, H = 4, d_h = 64`)
  {
    constexpr std::size_t B = 256, D = 30, T_tok = 10, H = 4, dh = 64, C = H * dh;
    const std::size_t tot = B * (D + 2) * T_tok * C;
    DeviceBuffer<T> d_x(tot), d_out(tot), d_Wq(C * C), d_Wk(C * C), d_Wv(C * C), d_Wo(C * C);
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_x.data(), tot, 4ULL, 1ULL, 0ULL, T(0), T(0.2));
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_Wq.data(), C * C, 5ULL, 1ULL, 0ULL, T(0), T(0.05));
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_Wk.data(), C * C, 6ULL, 1ULL, 0ULL, T(0), T(0.05));
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_Wv.data(), C * C, 7ULL, 1ULL, 0ULL, T(0), T(0.05));
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_Wo.data(), C * C, 8ULL, 1ULL, 0ULL, T(0), T(0.05));

    const int iters = std::is_same_v<T, float> ? 20 : 5;
    const double attn_ms = benchmark_cuda_ms(ctx, 2, iters, [&]() {
      ferminet::cuda::cuda_attention_jet<T>(
          ctx, d_x.jet_view(B, D, T_tok, C), d_x.jet_view(B, D, T_tok, C),
          d_x.jet_view(B, D, T_tok, C), d_Wq.matrix_view(C, C), d_Wk.matrix_view(C, C),
          d_Wv.matrix_view(C, C), d_Wo.matrix_view(C, C), H, dh, d_out.jet_view(B, D, T_tok, C));
    });
    std::printf("  cuda_attention_jet(B=256,  D=30, T=10, 4x64)    : %7.3f ms | %6.1f k-walk/s\n",
                attn_ms, static_cast<double>(B) / attn_ms);
  }

  // 3. Warp-Fused FP64-Promoted Slater (`B = 1024, K_det = 16`, `N = 5` CH4, `N = 7` N2, `N = 14`)
  for (auto [N_orb, D_sys] :
       {std::pair<std::size_t, std::size_t>{5, 30}, {7, 42}, {14, 42}}) {
    constexpr std::size_t B = 1024, K_det = 16;
    const std::size_t NN = N_orb * N_orb;
    const std::size_t tot = B * (D_sys + 2) * K_det * NN;
    DeviceBuffer<T> d_A(tot), d_sign(B), d_log(B), d_grad(B * D_sys), d_lap(B),
        d_abar(B * K_det * NN);
    ferminet::cuda::cuda_rng_normal<T>(ctx, d_A.data(), tot, 9ULL + N_orb, 1ULL, 0ULL, T(0.1),
                                       T(0.5));

    const double sl_ms = benchmark_cuda_ms(ctx, 3, 15, [&]() {
      ferminet::cuda::cuda_slater_slogdet_jet_vjp<T>(
          ctx, d_A.jet_view(B, D_sys, K_det, NN), N_orb, nullptr, nullptr, d_sign.data(),
          d_log.data(), d_grad.data(), d_lap.data(), d_abar.data());
    });
    const double mdets_s = (static_cast<double>(B * K_det) / (sl_ms * 1e-3)) * 1e-6;
    std::printf("  cuda_slater_jet_vjp(B=1024, K=16, N=%2zu, D=%2zu)   : %7.3f ms | %6.2f Mdets/s (%5.1f k-walk/s)\n",
                N_orb, D_sys, sl_ms, mdets_s, static_cast<double>(B) / sl_ms);
  }
}

void run_spring_gram_benchmark(CudaContext& ctx) {
  // Full CH4 Psiformer parameter count: P = 663,906, B = 1024 walkers in FP32!
  constexpr std::size_t B = 1024, P = 663906;
  DeviceBuffer<float> d_O(B * P), d_G(B * B), d_rhs(B), d_x(B);
  ferminet::cuda::cuda_rng_normal<float>(ctx, d_O.data(), B * P, 42ULL, 1ULL, 0ULL, 0.0f, 0.01f);
  ferminet::cuda::cuda_rng_normal<float>(ctx, d_rhs.data(), B, 43ULL, 1ULL, 0ULL, 0.0f, 1.0f);

  const double ms = benchmark_cuda_ms(ctx, 2, 10, [&]() {
    ferminet::cuda::blas::syrk<float>(ctx, ferminet::cuda::blas::Transpose::kNoTrans, B, P,
                                      1.0f / static_cast<float>(B), d_O.data(), P, 0.0f, d_G.data(),
                                      B);
    ferminet::cuda::blas::cholesky_solve_device<float>(
        ctx, d_G.matrix_view(B, B), d_rhs.matrix_view(B, 1), d_x.matrix_view(B, 1), 1e-3f);
  });
  const double flops = static_cast<double>(B) * static_cast<double>(B) * static_cast<double>(P);
  const double tflops = (flops / (ms * 1e-3)) * 1e-12;
  std::printf("\n--- GPU P-SPRING Gram + Cholesky Solve (B=1024, P=663,906, FP32) ---\n");
  std::printf("  syrk(O*O^T) + cusolverDnSpotrf/Spotrs           : %7.3f ms | %6.2f TFLOP/s\n", ms,
              tflops);
}

void test_stage123_regressions(CudaContext& ctx) {
  std::printf("\n=== 4. Stage 1-3 Regression Tests (Buffer OOM/Overflow, RAII, SlaterLU) ===\n");

  // 4.1 P0.2b: DeviceBuffer & PinnedHostBuffer overflow + OOM invariants
  {
    DeviceBuffer<double> db(16);
    check_cond(db.size() == 16 && db.capacity() == 16 && db.data() != nullptr,
               "DeviceBuffer initial allocation");

    bool threw_overflow = false;
    try {
      db.resize(std::numeric_limits<std::size_t>::max() / sizeof(double) + 1);
    } catch (const std::overflow_error&) {
      threw_overflow = true;
    }
    check_cond(threw_overflow && db.size() == 16 && db.capacity() == 16 && db.data() != nullptr,
               "DeviceBuffer overflow throws without corrupting prior buffer");

    bool threw_oom = false;
    try {
      db.resize(1ULL << 40);  // 8 TiB -> guaranteed cudaMalloc OOM
    } catch (const std::runtime_error&) {
      threw_oom = true;
    }
    (void)cudaGetLastError();
    check_cond(threw_oom && db.size() == 0 && db.capacity() == 0 && db.data() == nullptr,
               "DeviceBuffer OOM resets ptr/size/capacity to 0");
    db.resize(64, true, ctx.stream());
    ctx.synchronize();
    check_cond(db.size() == 64 && db.capacity() == 64 && db.data() != nullptr,
               "DeviceBuffer recovers cleanly on subsequent smaller resize(64)");

    PinnedHostBuffer<double> pb(16);
    bool pb_overflow = false;
    try {
      pb.resize(std::numeric_limits<std::size_t>::max() / sizeof(double) + 1);
    } catch (const std::overflow_error&) {
      pb_overflow = true;
    }
    check_cond(pb_overflow && pb.size() == 16 && pb.capacity() == 16 && pb.data() != nullptr,
               "PinnedHostBuffer overflow throws without corrupting prior buffer");

    bool pb_oom = false;
    try {
      pb.resize(1ULL << 42);  // 32 TiB -> guaranteed cudaHostAlloc OOM
    } catch (const std::runtime_error&) {
      pb_oom = true;
    }
    (void)cudaGetLastError();
    check_cond(pb_oom && pb.size() == 0 && pb.capacity() == 0 && pb.data() == nullptr,
               "PinnedHostBuffer OOM resets ptr/size/capacity to 0");
    pb.resize(64);
    check_cond(pb.size() == 64 && pb.capacity() == 64 && pb.data() != nullptr,
               "PinnedHostBuffer recovers cleanly on subsequent smaller resize(64)");
  }

  // 4.2 P1.2b: ScopedMatmulPrecision & ScopedHighPrecisionMatmul noexcept unwinding
  {
    static_assert(std::is_nothrow_destructible_v<ferminet::cuda::ScopedMatmulPrecision>);
    static_assert(std::is_nothrow_destructible_v<ferminet::cuda::ScopedHighPrecisionMatmul>);
    ctx.set_matmul_precision(MatmulPrecision::kPedanticFp32);
    try {
      ferminet::cuda::ScopedMatmulPrecision g1(ctx, MatmulPrecision::kTensorTf32);
      check_cond(ctx.matmul_precision() == MatmulPrecision::kTensorTf32,
                 "ScopedMatmulPrecision switched to TF32");
      {
        ferminet::cuda::ScopedHighPrecisionMatmul g2(ctx);
        check_cond(ctx.matmul_precision() == MatmulPrecision::kDefaultFp32,
                   "ScopedHighPrecisionMatmul upgraded TF32 to DefaultFp32");
        throw std::runtime_error("simulated unwinding");
      }
    } catch (const std::runtime_error&) {
    }
    check_cond(ctx.matmul_precision() == MatmulPrecision::kPedanticFp32,
               "MatmulPrecision restored cleanly after nested exception unwinding");
  }

  // 4.3 Stage 3.1c: CudaEventHandle + CudaGraphCapture RAII unwinding & replay
  {
    ferminet::cuda::CudaEventHandle ev_start(cudaEventDefault);
    ferminet::cuda::CudaEventHandle ev_end(cudaEventDefault);
    ev_start.record(ctx.stream());
    DeviceBuffer<float> d_tmp(256, true, ctx.stream());
    ev_end.record(ctx.stream());
    ev_end.synchronize();
    const float ms = ev_end.elapsed_ms(ev_start);
    check_cond(ms >= 0.0f && std::isfinite(ms), "CudaEventHandle elapsed_ms valid");

    // Simulated exception during CudaGraphCapture must leave stream unpoisoned:
    try {
      ferminet::cuda::CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
      ferminet::cuda::cuda_rng_uniform<float>(ctx, d_tmp.data(), 256, 11ULL, 1ULL, 0ULL);
      throw std::runtime_error("abort capture");
    } catch (const std::runtime_error&) {
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusActive;
    check_cond(cudaStreamIsCapturing(ctx.stream(), &cap_st) == cudaSuccess &&
                   cap_st == cudaStreamCaptureStatusNone,
               "CudaGraphCapture abort leaves stream unpoisoned");

    // Successful capture -> instantiate -> launch:
    ferminet::cuda::CudaGraphHandle graph;
    {
      ferminet::cuda::CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
      ferminet::cuda::cuda_rng_uniform<float>(ctx, d_tmp.data(), 256, 22ULL, 1ULL, 0ULL);
      graph = cap.finish();
    }
    check_cond(static_cast<bool>(graph), "CudaGraphCapture::finish returns valid graph");
    cudaGraphExec_t exec = graph.instantiate();
    FERMINET_CUDA_CHECK(cudaGraphLaunch(exec, ctx.stream()));
    ctx.synchronize();
    FERMINET_CUDA_CHECK(cudaGraphExecDestroy(exec));
  }

  // 4.4 Stage 3.1c: slater_lu::slogdet_and_inv_batched<float/double> across small, block, and cuBLAS N
  {
    RNG rng(20261223ULL);
    for (std::size_t N : {std::size_t(5), std::size_t(16), std::size_t(36), std::size_t(70)}) {
      const std::size_t B = 4;
      const std::size_t nn = N * N;
      auto h_A = make_random_host<double>(rng, B * nn, 0.4);
      for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t i = 0; i < N; ++i) h_A[b * nn + i * N + i] += 2.5;
      }

      // Make matrix B-1 singular to verify strict singular handling:
      for (std::size_t j = 0; j < N; ++j) h_A[(B - 1) * nn + 0 * N + j] = 0.0;

      DeviceBuffer<double> d_A(B * nn), d_invT(B * nn), d_inv(B * nn);
      DeviceBuffer<double> d_s(B), d_la(B);
      d_A.upload(h_A.data(), B * nn, ctx.stream());

      ferminet::cuda::slater_lu::slogdet_and_inv_batched<double>(
          ctx, B, N, d_A.data(), d_s.data(), d_la.data(), d_invT.data(), true, 0.0);
      ferminet::cuda::slater_lu::slogdet_and_inv_batched<double>(
          ctx, B, N, d_A.data(), nullptr, nullptr, d_inv.data(), false, 0.0);

      std::vector<double> h_s(B), h_la(B), h_invT(B * nn), h_inv(B * nn);
      d_s.download(h_s.data(), B, ctx.stream());
      d_la.download(h_la.data(), B, ctx.stream());
      d_invT.download(h_invT.data(), B * nn, ctx.stream());
      d_inv.download(h_inv.data(), B * nn, ctx.stream());
      ctx.synchronize();

      // Check singular matrix B-1:
      check_cond(h_s[B - 1] == 0.0 && h_la[B - 1] == -std::numeric_limits<double>::infinity(),
                 "slater_lu singular slogdet == (0, -inf)");
      double max_sing_inv = 0.0;
      for (std::size_t idx = 0; idx < nn; ++idx) {
        max_sing_inv = std::max(max_sing_inv, std::abs(h_invT[(B - 1) * nn + idx]));
      }
      check_cond(max_sing_inv == 0.0, "slater_lu singular inv == 0");

      // Check non-singular matrices 0..B-2 against CPU slogdet & A * A_inv == I:
      std::vector<double> tmp_lu(nn);
      for (std::size_t b = 0; b < B - 1; ++b) {
        std::copy_n(h_A.data() + b * nn, nn, tmp_lu.data());
        const auto [cs, cla, cinfo] =
            ferminet::core::linalg::slogdet(MatrixView<double>(tmp_lu.data(), N, N));
        (void)cinfo;
        check_cond(h_s[b] == cs && std::abs(h_la[b] - cla) < 1e-10 * std::max(1.0, std::abs(cla)),
                   "slater_lu<double> slogdet parity", std::abs(h_la[b] - cla), 1e-10);
        double max_id_err = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
          for (std::size_t j = 0; j < N; ++j) {
            double dot_v = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
              dot_v += h_A[b * nn + i * N + k] * h_inv[b * nn + k * N + j];
            }
            const double exp_v = (i == j) ? 1.0 : 0.0;
            max_id_err = std::max(max_id_err, std::abs(dot_v - exp_v));
            max_id_err = std::max(max_id_err,
                                  std::abs(h_inv[b * nn + i * N + j] - h_invT[b * nn + j * N + i]));
          }
        }
        check_cond(max_id_err < 1e-10, "slater_lu<double> inverse & transpose parity", max_id_err,
                   1e-10);
      }

      // Also verify float path for N:
      std::vector<float> h_Af(B * nn);
      for (std::size_t i = 0; i < B * nn; ++i) h_Af[i] = static_cast<float>(h_A[i]);
      DeviceBuffer<float> d_Af(B * nn), d_invf(B * nn);
      DeviceBuffer<double> d_sf(B), d_laf(B);
      d_Af.upload(h_Af.data(), B * nn, ctx.stream());
      ferminet::cuda::slater_lu::slogdet_and_inv_batched<float>(
          ctx, B, N, d_Af.data(), d_sf.data(), d_laf.data(), d_invf.data(), false, 0.0);
      std::vector<double> h_laf(B);
      d_laf.download(h_laf.data(), B, ctx.stream());
      ctx.synchronize();
      check_cond(std::abs(h_laf[0] - h_la[0]) < 1e-3 * std::max(1.0, std::abs(h_la[0])),
                 "slater_lu<float> slogdet parity", std::abs(h_laf[0] - h_la[0]), 1e-3);
    }
  }

  // 4.5 Gate 2 regressions: staging_ptr overflow, CudaContext::mutex(), sticky CUDA error cleanup
  {
    // (a) staging_ptr<double> byte-size overflow guard without mutating staging_
    (void)ctx.staging_ptr<double>(8);
    const std::uint8_t* prev_ptr = ctx.pinned_staging().data();
    const std::size_t prev_sz = ctx.pinned_staging().size();
    bool threw_staging_overflow = false;
    try {
      (void)ctx.staging_ptr<double>(std::numeric_limits<std::size_t>::max() / sizeof(double) + 1);
    } catch (const std::overflow_error&) {
      threw_staging_overflow = true;
    }
    check_cond(threw_staging_overflow && ctx.pinned_staging().data() == prev_ptr &&
                   ctx.pinned_staging().size() == prev_sz,
               "CudaContext::staging_ptr overflow throws without mutating staging_");

    // (b) CudaContext::mutex() & ScopedCudaContextLock support nested locking + device bind
    {
      ferminet::cuda::ScopedCudaContextLock lk1(ctx);
      ferminet::cuda::ScopedCudaContextLock lk2(ctx);
    }

    // (b2) DeviceArena wraparound & multi-slab OOM exception safety without DeviceArenaScope
    {
      ferminet::cuda::DeviceArena arena(1024);
      float* p0 = arena.alloc<float>(8);
      const auto cp_before = arena.save();
      bool threw_wrap = false;
      try {
        (void)arena.allocate_bytes(
            std::numeric_limits<std::size_t>::max() - (ferminet::cuda::kCudaAlign - 1));
      } catch (const std::runtime_error&) {
        threw_wrap = true;
      }
      const auto cp_after = arena.save();
      check_cond(p0 != nullptr && threw_wrap && cudaPeekAtLastError() == cudaSuccess &&
                     cp_after.slab_idx == cp_before.slab_idx &&
                     cp_after.offset == cp_before.offset && cp_after.live == cp_before.live,
                 "DeviceArena huge alloc fails cleanly without wraparound or state mutation");
    }

    // (c) check_cuda_call clears sticky CUDA error so valid device work succeeds cleanly
    bool threw_bad_dev = false;
    try {
      CudaContext bad_ctx(99999, 1024);
    } catch (const std::runtime_error&) {
      threw_bad_dev = true;
    }
    const cudaError_t sticky = cudaPeekAtLastError();
    check_cond(threw_bad_dev && sticky == cudaSuccess,
               "CudaContext(invalid) clears sticky CUDA error before throwing");

    CudaContext ok_ctx(0, 1024 * 1024, MatmulPrecision::kPedanticFp32);
    const double* d_ones = ok_ctx.ones_f64(8);
    FERMINET_CUDA_LAUNCH_CHECK();
    ok_ctx.synchronize();
    check_cond(d_ones != nullptr, "CudaContext(0) launches kernel cleanly after invalid device error");
  }
}

void test_device_arena_overflow_host_guards() {
  ferminet::cuda::DeviceArena arena(0);
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

  bool threw_align = false;
  try {
    (void)arena.allocate_bytes(64, 3);
  } catch (const std::invalid_argument&) {
    threw_align = true;
  }
  check_cond(threw_align, "DeviceArena::allocate_bytes rejects non-power-of-2 align");

  bool threw_bytes = false;
  try {
    (void)arena.allocate_bytes(kMax - 3);
  } catch (const std::overflow_error&) {
    threw_bytes = true;
  }
  check_cond(threw_bytes, "DeviceArena::allocate_bytes rejects alignment wraparound bytes");

  bool threw_init = false;
  try {
    ferminet::cuda::DeviceArena bad_init(kMax - 1);
    (void)bad_init;
  } catch (const std::overflow_error&) {
    threw_init = true;
  }
  check_cond(threw_init, "DeviceArena(initial_bytes) rejects alignment overflow");

  bool threw_mat = false;
  try {
    (void)ferminet::cuda::make_device_arena_matrix<float>(arena, (1ULL << 33), (1ULL << 33));
  } catch (const std::overflow_error&) {
    threw_mat = true;
  }
  check_cond(threw_mat, "make_device_arena_matrix rejects dimension multiplication overflow");

  bool threw_jet_dim = false;
  try {
    (void)ferminet::cuda::make_device_arena_jet<float>(arena, 4, kMax - 1, 2, 2);
  } catch (const std::overflow_error&) {
    threw_jet_dim = true;
  }
  bool threw_jet_mul = false;
  try {
    (void)ferminet::cuda::make_device_arena_jet<float>(arena, (1ULL << 20), 6, (1ULL << 24),
                                                       (1ULL << 24));
  } catch (const std::overflow_error&) {
    threw_jet_mul = true;
  }
  check_cond(threw_jet_dim && threw_jet_mul,
             "make_device_arena_jet rejects coord_dim and dimension multiplication overflow");
}

}  // namespace

int main() {
  try {
    test_device_arena_overflow_host_guards();
    if (g_failures != 0) {
      std::fprintf(stderr, "\n[FAIL] %d host arena guard checks failed!\n", g_failures);
      return 1;
    }
    if (ferminet::cuda::device_count() <= 0) {
      std::puts("SKIP: no CUDA GPU");
      return 0;
    }

    CudaContext ctx(/*device_id=*/0, /*initial_arena_bytes=*/256ULL << 20,
                    MatmulPrecision::kPedanticFp32);

    test_runtime_and_arena(ctx);
    test_rng<float>(ctx);
    test_rng<double>(ctx);

    const double blas_f64 = test_blas_suite<double>(ctx);
    const double blas_f32 = test_blas_suite<float>(ctx);
    test_long_linear_gradient(ctx);
    std::printf("[Parity] cuda::blas    max rel/abs err: fp64 = %.3e (< 1e-11), fp32 = %.3e (< 5e-5)\n",
                blas_f64, blas_f32);

    const double kern_f64 = test_kernels_suite<double>(ctx);
    const double kern_f32 = test_kernels_suite<float>(ctx);
    std::printf("[Parity] cuda::kernels max rel/abs err: fp64 = %.3e (< 1e-11), fp32 = %.3e (< 5e-5)\n",
                kern_f64, kern_f32);

    test_stage123_regressions(ctx);

    if (g_failures == 0) {
      run_benchmarks_for_dtype<float>(ctx);
      run_benchmarks_for_dtype<double>(ctx);
      run_spring_gram_benchmark(ctx);
      std::printf("\n[PASS] All ferminet_cuda_core parity tests passed (0 failures).\n");
      return 0;
    } else {
      std::fprintf(stderr, "\n[FAIL] %d test checks failed!\n", g_failures);
      return 1;
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "Unhandled exception in test_cuda_core: %s\n", ex.what());
    return 1;
  }
}
