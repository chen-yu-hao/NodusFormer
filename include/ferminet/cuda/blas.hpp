#pragma once

#include <cassert>
#include <cstddef>

#include "ferminet/core/linalg.hpp"
#include "ferminet/cuda/buffer.hpp"
#include "ferminet/cuda/runtime.hpp"

namespace ferminet::cuda::blas {

using Transpose = ferminet::core::linalg::Transpose;

// =============================================================================
// Level-1 & Level-2 Row-Major cuBLAS Wrappers (`T = float` and `T = double`)
// =============================================================================

template <typename T>
void axpy(CudaContext& ctx, std::size_t n, T alpha, const T* d_x, T* d_y);

template <typename T>
void scal(CudaContext& ctx, std::size_t n, T alpha, T* d_x);

/// Dot product `<d_x, d_y>` returned on host (synchronizes `ctx.stream()`).
template <typename T>
T dot_to_host(CudaContext& ctx, std::size_t n, const T* d_x, const T* d_y);

/// Row-major matrix-vector product `y = alpha * op(A) * x + beta * y` (`A` is `rows x cols`, stride `lda`).
template <typename T>
void gemv(CudaContext& ctx,
          Transpose trans,
          std::size_t rows,
          std::size_t cols,
          T alpha,
          const T* d_A,
          std::size_t lda,
          const T* d_x,
          T beta,
          T* d_y);

// =============================================================================
// Level-3 Row-Major cuBLAS GEMM, Strided-Batched GEMM & SYRK (`float` & `double`)
// =============================================================================

/// Row-major `C = alpha * op(A) * op(B) + beta * C`, where `op(A)` is `M x K`, `op(B)` is `K x N`,
/// and `C` is `M x N`.
template <typename T>
void gemm(CudaContext& ctx,
          Transpose trans_a,
          Transpose trans_b,
          std::size_t M,
          std::size_t N,
          std::size_t K,
          T alpha,
          const T* d_A,
          std::size_t lda,
          const T* d_B,
          std::size_t ldb,
          T beta,
          T* d_C,
          std::size_t ldc);

template <typename T>
inline void gemm(CudaContext& ctx,
                 ConstDeviceMatrixView<T> A,
                 ConstDeviceMatrixView<T> B,
                 DeviceMatrixView<T> C,
                 T alpha = T(1),
                 T beta = T(0),
                 Transpose trans_a = Transpose::kNoTrans,
                 Transpose trans_b = Transpose::kNoTrans) {
  const std::size_t M = (trans_a == Transpose::kNoTrans) ? A.rows() : A.cols();
  const std::size_t K = (trans_a == Transpose::kNoTrans) ? A.cols() : A.rows();
  const std::size_t K_b = (trans_b == Transpose::kNoTrans) ? B.rows() : B.cols();
  const std::size_t N = (trans_b == Transpose::kNoTrans) ? B.cols() : B.rows();
  assert(K == K_b && C.rows() == M && C.cols() == N);
  (void)K_b;
  gemm<T>(ctx, trans_a, trans_b, M, N, K, alpha, A.data(), A.ld(), B.data(), B.ld(), beta, C.data(),
          C.ld());
}

/// Row-major strided-batched GEMM across `batch_count` matrices:
/// `C[b] = alpha * op(A[b]) * op(B[b]) + beta * C[b]`.
template <typename T>
void gemm_strided_batched(CudaContext& ctx,
                          Transpose trans_a,
                          Transpose trans_b,
                          std::size_t M,
                          std::size_t N,
                          std::size_t K,
                          T alpha,
                          const T* d_A,
                          std::size_t lda,
                          long long stride_a,
                          const T* d_B,
                          std::size_t ldb,
                          long long stride_b,
                          T beta,
                          T* d_C,
                          std::size_t ldc,
                          long long stride_c,
                          std::size_t batch_count);

/// Row-major symmetric rank-K update writing BOTH upper and lower triangles of `C` (`N x N`):
///   - `trans == kNoTrans`: `A` is `N x K`, computes `C = alpha * A * A^T + beta * C` (e.g. SPRING Gram `O * O^T`!)
///   - `trans == kTrans`:   `A` is `K x N`, computes `C = alpha * A^T * A + beta * C` (e.g. KFAC `X^T * X`!)
template <typename T>
void syrk(CudaContext& ctx,
          Transpose trans,
          std::size_t N,
          std::size_t K,
          T alpha,
          const T* d_A,
          std::size_t lda,
          T beta,
          T* d_C,
          std::size_t ldc);

// =============================================================================
// Device Cholesky Solve & Symmetric Eigensolve (`cusolverDn`, `float` & `double`)
// =============================================================================

/// Solve `(G + damping * I) * X = B` on GPU for symmetric SPD `N x N` matrix `G` and row-major
/// `N x K` right-hand side `B` (`B` and `X` may alias). Returns cuSolver `devInfo` (`0` = SPD success).
template <typename T>
int cholesky_solve_device(CudaContext& ctx,
                          ConstDeviceMatrixView<T> G,
                          ConstDeviceMatrixView<T> B,
                          DeviceMatrixView<T> X,
                          T damping = T(0));

/// Symmetric divide-and-conquer eigensolver (`cusolverDn{S,D}syevd`) on GPU:
/// Computes ascending eigenvalues `d_eigvals[0..N-1]` and row-major `eigvecs` (`N x N`) whose
/// COLUMNS are orthonormal eigenvectors (`A * eigvecs = eigvecs * diag(eigvals)`). Returns `devInfo`.
template <typename T>
int syevd_device(CudaContext& ctx,
                 ConstDeviceMatrixView<T> A,
                 T* d_eigvals,
                 DeviceMatrixView<T> eigvecs);

}  // namespace ferminet::cuda::blas
