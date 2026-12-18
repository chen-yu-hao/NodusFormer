#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "ferminet/core/arena.hpp"
#include "ferminet/core/tensor.hpp"

namespace ferminet::core::linalg {

enum class Transpose {
  kNoTrans = 0,
  kTrans = 1,
};

struct SlogdetResult {
  double sign = 0.0;        ///< +1.0, -1.0, or 0.0 (if singular)
  double logabsdet = -std::numeric_limits<double>::infinity();
  int info = 0;             ///< 0 on success, >0 if singular
};

// -----------------------------------------------------------------------------
// BLAS Threading Control (prevents nested OpenMP + MKL thread oversubscription)
// -----------------------------------------------------------------------------

/// Set thread-local BLAS thread count (returns previous setting if MKL is active).
int set_blas_threads_local(int num_threads) noexcept;

/// Reference-counted single-thread BLAS guard helpers (safe for process-global backends like OpenBLAS).
int acquire_blas_single_thread() noexcept;
void release_blas_single_thread(int token) noexcept;

/// RAII guard forcing single-threaded BLAS on the current thread (used inside walker loops).
class ScopedBlasSingleThread {
 public:
  ScopedBlasSingleThread() noexcept : token_(acquire_blas_single_thread()) {}
  ~ScopedBlasSingleThread() noexcept { release_blas_single_thread(token_); }

  ScopedBlasSingleThread(const ScopedBlasSingleThread&) = delete;
  ScopedBlasSingleThread& operator=(const ScopedBlasSingleThread&) = delete;

 private:
  int token_;
};

// -----------------------------------------------------------------------------
// Level-1 BLAS: dot, axpy, scal, nrm2
// -----------------------------------------------------------------------------

double dot(std::size_t n, const double* x, const double* y) noexcept;
float dot(std::size_t n, const float* x, const float* y) noexcept;

/// `y[i] += alpha * x[i]`
void axpy(std::size_t n, double alpha, const double* x, double* y) noexcept;
void axpy(std::size_t n, float alpha, const float* x, float* y) noexcept;

/// `x[i] *= alpha`
void scal(std::size_t n, double alpha, double* x) noexcept;
void scal(std::size_t n, float alpha, float* x) noexcept;

double nrm2(std::size_t n, const double* x) noexcept;

// -----------------------------------------------------------------------------
// Level-2 BLAS: gemv, ger (row-major)
// -----------------------------------------------------------------------------

/// Row-major matrix-vector multiply: `y = alpha * op(A) * x + beta * y`.
/// `A` has physical dimensions `rows x cols` with row stride `lda`.
void gemv(Transpose trans,
          std::size_t rows,
          std::size_t cols,
          double alpha,
          const double* A,
          std::size_t lda,
          const double* x,
          double beta,
          double* y) noexcept;

inline void gemv(Transpose trans,
                 ConstMatrixView A,
                 const double* x,
                 double* y,
                 double alpha = 1.0,
                 double beta = 0.0) noexcept {
  gemv(trans, A.rows(), A.cols(), alpha, A.data(), A.ld(), x, beta, y);
}

/// Row-major rank-1 update: `A += alpha * x * y^T` (`A` is `rows x cols`, `x` len `rows`, `y` len `cols`).
void ger(std::size_t rows,
         std::size_t cols,
         double alpha,
         const double* x,
         const double* y,
         double* A,
         std::size_t lda) noexcept;

// -----------------------------------------------------------------------------
// Level-3 BLAS: gemm (row-major, double & float)
// -----------------------------------------------------------------------------

/// Row-major GEMM: `C = alpha * op(A) * op(B) + beta * C`, where `op(A)` is `M x K`,
/// `op(B)` is `K x N`, and `C` is `M x N`.
void gemm(Transpose trans_a,
          Transpose trans_b,
          std::size_t M,
          std::size_t N,
          std::size_t K,
          double alpha,
          const double* A,
          std::size_t lda,
          const double* B,
          std::size_t ldb,
          double beta,
          double* C,
          std::size_t ldc) noexcept;

void gemm(Transpose trans_a,
          Transpose trans_b,
          std::size_t M,
          std::size_t N,
          std::size_t K,
          float alpha,
          const float* A,
          std::size_t lda,
          const float* B,
          std::size_t ldb,
          float beta,
          float* C,
          std::size_t ldc) noexcept;

inline void gemm(ConstMatrixView A,
                 ConstMatrixView B,
                 MatrixView<double> C,
                 double alpha = 1.0,
                 double beta = 0.0,
                 Transpose trans_a = Transpose::kNoTrans,
                 Transpose trans_b = Transpose::kNoTrans) noexcept {
  const std::size_t M = (trans_a == Transpose::kNoTrans) ? A.rows() : A.cols();
  const std::size_t K = (trans_a == Transpose::kNoTrans) ? A.cols() : A.rows();
  const std::size_t K_b = (trans_b == Transpose::kNoTrans) ? B.rows() : B.cols();
  const std::size_t N = (trans_b == Transpose::kNoTrans) ? B.cols() : B.rows();
  assert(K == K_b && C.rows() == M && C.cols() == N);
  (void)K_b;
  gemm(trans_a, trans_b, M, N, K, alpha, A.data(), A.ld(), B.data(), B.ld(), beta, C.data(), C.ld());
}

// -----------------------------------------------------------------------------
// Determinant, Inverse & Sherman-Morrison Rank-1 Updates
// -----------------------------------------------------------------------------

/// Compute `(sign, log|det(A)|)` via LU (`dgetrf`) without computing `A^{-1}`.
SlogdetResult slogdet(ConstMatrixView A, Arena* scratch = nullptr);

/// Compute `(sign, log|det(A)|)` AND overwrite `A_inv` (`N x N`) with `A^{-1}` via `dgetrf`+`dgetri`
/// (includes zero-overhead register fast paths for `N = 1, 2`). `A` and `A_inv` may alias.
SlogdetResult slogdet_and_inv(ConstMatrixView A,
                              MatrixView<double> A_inv,
                              Arena* scratch = nullptr);

/// General rank-1 determinant ratio `det(A + u v^T) / det(A) = 1 + v^T A^{-1} u` in `O(N^2)`.
double sherman_morrison_ratio(ConstMatrixView A_inv,
                              const double* u,
                              const double* v) noexcept;

/// General rank-1 Sherman-Morrison inverse update in-place (`O(N^2)`):
/// updates `A_inv` from `A^{-1}` to `(A + u v^T)^{-1}` and returns the determinant ratio `R`.
/// `work` must have length >= `2 * N` (stack-allocated internally when `N <= 128` if `work == nullptr`).
double sherman_morrison_update(MatrixView<double> A_inv,
                               const double* u,
                               const double* v,
                               double* work = nullptr);

/// Single-electron row replacement determinant ratio:
/// `det(A') / det(A)` when row `row_idx` of `A` is replaced by `new_row[0..N-1]` (`O(N)`!).
double sherman_morrison_row_ratio(ConstMatrixView A_inv,
                                  std::size_t row_idx,
                                  const double* new_row) noexcept;

/// Single-electron row replacement inverse update in-place (`O(N^2)`):
/// updates `A_inv` when row `row_idx` of `A` is replaced by `new_row[0..N-1]`, returning `det(A')/det(A)`.
/// Requires ONLY `A_inv` and `new_row` (does not even require old `A`).
double sherman_morrison_row_update(MatrixView<double> A_inv,
                                   std::size_t row_idx,
                                   const double* new_row,
                                   double* work = nullptr);

/// Single-column replacement determinant ratio:
/// `det(A') / det(A)` when column `col_idx` of `A` is replaced by `new_col[0..N-1]` (`O(N)`!).
double sherman_morrison_col_ratio(ConstMatrixView A_inv,
                                  std::size_t col_idx,
                                  const double* new_col) noexcept;

/// Single-column replacement inverse update in-place (`O(N^2)`):
/// updates `A_inv` when column `col_idx` of `A` is replaced by `new_col[0..N-1]`, returning `det(A')/det(A)`.
double sherman_morrison_col_update(MatrixView<double> A_inv,
                                   std::size_t col_idx,
                                   const double* new_col,
                                   double* work = nullptr);

// -----------------------------------------------------------------------------
// Cholesky Solve (SPRING / minSR Gram systems `(G + damping * I) X = B`),
// Symmetric Eigensolve (`dsyevd`), and Thin SVD (`dgesvd`)
// -----------------------------------------------------------------------------

/// Solve `(G + damping * I) x = b` via Cholesky (`dpotrf` + `dpotrs`) for SPD `N x N` matrix `G`.
/// Returns 0 on success, >0 if `G + damping * I` is not positive definite.
int cholesky_solve_vec(ConstMatrixView G,
                       const double* b,
                       double* x,
                       double damping = 0.0,
                       Arena* scratch = nullptr);

/// Solve `(G + damping * I) X = B` for multiple right-hand sides (`B` and `X` are `N x K` row-major;
/// `B` and `X` may alias). Returns 0 on success.
int cholesky_solve(ConstMatrixView G,
                   ConstMatrixView B,
                   MatrixView<double> X,
                   double damping = 0.0,
                   Arena* scratch = nullptr);

/// Divide-and-conquer symmetric eigensolver (`dsyevd`):
/// Computes ascending eigenvalues `eigvals[0..N-1]` and row-major `eigvecs` (`N x N`) whose
/// COLUMNS are the orthonormal eigenvectors: `A * eigvecs = eigvecs * diag(eigvals)`.
/// Returns 0 on success.
int eigh_symmetric(ConstMatrixView A,
                   double* eigvals,
                   MatrixView<double> eigvecs,
                   Arena* scratch = nullptr);

/// Thin Singular Value Decomposition (`dgesvd`): `A = U * diag(S) * Vt`
/// for row-major `A` (`M x N`), with `K = min(M, N)`:
/// `U` (`M x K`), `S` (`K`, descending), `Vt` (`K x N`). Returns 0 on success.
int svd_thin(ConstMatrixView A,
             MatrixView<double> U,
             double* S,
             MatrixView<double> Vt,
             Arena* scratch = nullptr);

/// General real non-symmetric eigendecomposition result (`dgeev`):
/// `A * v_k = (eigvals_re[k] + i * eigvals_im[k]) * v_k`, sorted ascending by `eigvals_re`.
struct RealEigResult {
  std::vector<double> eigvals_re;  ///< `[N]` real parts of eigenvalues (ascending)
  std::vector<double> eigvals_im;  ///< `[N]` imaginary parts of eigenvalues
  Tensor<double> eigvecs_re;       ///< `[N, N]` row-major right eigenvectors (columns), real part
  Tensor<double> eigvecs_im;       ///< `[N, N]` row-major right eigenvectors (columns), imag part
  int info = 0;                    ///< LAPACK `dgeev` info (`0` = success)
};

/// General real non-symmetric eigensolver (`dgeev`) for square row-major `A` (`N x N`).
/// Eigenvalues and right eigenvectors are sorted in ascending order of `eigvals_re`.
RealEigResult eig_real(ConstMatrixView A, Arena* scratch = nullptr);

}  // namespace ferminet::core::linalg
