#include "ferminet/core/linalg.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <vector>

#if defined(__linux__) && !defined(FERMINET_USE_MKL)
#include <dlfcn.h>
#endif
#ifdef FERMINET_HAS_OPENMP
#include <omp.h>
#endif

#if defined(FERMINET_HAS_MKL_H)
#include <mkl_cblas.h>
#include <mkl_service.h>
#else
extern "C" {
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
enum CBLAS_UPLO { CblasUpper = 121, CblasLower = 122 };
enum CBLAS_DIAG { CblasNonUnit = 131, CblasUnit = 132 };
enum CBLAS_SIDE { CblasLeft = 141, CblasRight = 142 };

double cblas_ddot(int n, const double* x, int incx, const double* y, int incy);
float cblas_sdot(int n, const float* x, int incx, const float* y, int incy);
void cblas_daxpy(int n, double alpha, const double* x, int incx, double* y, int incy);
void cblas_saxpy(int n, float alpha, const float* x, int incx, float* y, int incy);
void cblas_dscal(int n, double alpha, double* x, int incx);
void cblas_sscal(int n, float alpha, float* x, int incx);
double cblas_dnrm2(int n, const double* x, int incx);

void cblas_dgemv(CBLAS_ORDER order, CBLAS_TRANSPOSE trans, int m, int n,
                 double alpha, const double* a, int lda, const double* x, int incx,
                 double beta, double* y, int incy);
void cblas_dger(CBLAS_ORDER order, int m, int n, double alpha,
                const double* x, int incx, const double* y, int incy, double* a, int lda);

void cblas_dgemm(CBLAS_ORDER order, CBLAS_TRANSPOSE transa, CBLAS_TRANSPOSE transb,
                 int m, int n, int k, double alpha, const double* a, int lda,
                 const double* b, int ldb, double beta, double* c, int ldc);
void cblas_sgemm(CBLAS_ORDER order, CBLAS_TRANSPOSE transa, CBLAS_TRANSPOSE transb,
                 int m, int n, int k, float alpha, const float* a, int lda,
                 const float* b, int ldb, float beta, float* c, int ldc);
void cblas_dtrsm(CBLAS_ORDER order, CBLAS_SIDE side, CBLAS_UPLO uplo,
                 CBLAS_TRANSPOSE transa, CBLAS_DIAG diag, int m, int n,
                 double alpha, const double* a, int lda, double* b, int ldb);
}
#endif

#if defined(FERMINET_USE_MKL) && !defined(FERMINET_HAS_MKL_H)
extern "C" int MKL_Set_Num_Threads_Local(int nth);
#endif

// Standard Fortran LAPACK LP64 symbols (provided identically by Intel MKL, OpenBLAS, Netlib LAPACK)
extern "C" {
void dgetrf_(const int* m, const int* n, double* a, const int* lda, int* ipiv, int* info);
void dgetri_(const int* n, double* a, const int* lda, const int* ipiv,
             double* work, const int* lwork, int* info);
void dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info);
void dpotrs_(const char* uplo, const int* n, const int* nrhs,
             const double* a, const int* lda, double* b, const int* ldb, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda,
             double* w, double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void dgesvd_(const char* jobu, const char* jobvt, const int* m, const int* n,
             double* a, const int* lda, double* s, double* u, const int* ldu,
             double* vt, const int* ldvt, double* work, const int* lwork, int* info);
void dgeev_(const char* jobvl, const char* jobvr, const int* n, double* a, const int* lda,
            double* wr, double* wi, double* vl, const int* ldvl, double* vr, const int* ldvr,
            double* work, const int* lwork, int* info);
}

namespace ferminet::core::linalg {

namespace {

inline CBLAS_TRANSPOSE to_cblas_trans(Transpose t) noexcept {
  return (t == Transpose::kTrans) ? CblasTrans : CblasNoTrans;
}

inline void copy_to_contiguous(ConstMatrixView src, double* dst) noexcept {
  const std::size_t rows = src.rows();
  const std::size_t cols = src.cols();
  if (src.is_contiguous()) {
    std::memcpy(dst, src.data(), rows * cols * sizeof(double));
  } else {
    for (std::size_t r = 0; r < rows; ++r) {
      std::memcpy(dst + r * cols, src.row_ptr(r), cols * sizeof(double));
    }
  }
}

inline void copy_from_contiguous(const double* src, MatrixView<double> dst) noexcept {
  const std::size_t rows = dst.rows();
  const std::size_t cols = dst.cols();
  if (dst.is_contiguous()) {
    std::memcpy(dst.data(), src, rows * cols * sizeof(double));
  } else {
    for (std::size_t r = 0; r < rows; ++r) {
      std::memcpy(dst.row_ptr(r), src + r * cols, cols * sizeof(double));
    }
  }
}

}  // namespace

#if defined(__linux__) && !defined(FERMINET_USE_MKL)
namespace {

struct OpenBlasControl {
  using GetFn = int (*)();
  using SetFn = void (*)(int);
  GetFn get_fn = nullptr;
  SetFn set_fn = nullptr;
  std::mutex mu;
  int single_depth = 0;
  int saved_threads = 1;

  OpenBlasControl() noexcept {
    get_fn = reinterpret_cast<GetFn>(dlsym(RTLD_DEFAULT, "openblas_get_num_threads"));
    set_fn = reinterpret_cast<SetFn>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
  }
};

OpenBlasControl& openblas_control() noexcept {
  static OpenBlasControl ctrl;
  return ctrl;
}

}  // namespace
#endif

int set_blas_threads_local(int num_threads) noexcept {
#if defined(FERMINET_HAS_MKL_H)
  return mkl_set_num_threads_local(num_threads);
#elif defined(FERMINET_USE_MKL)
  return MKL_Set_Num_Threads_Local(num_threads);
#elif defined(__linux__)
#ifdef FERMINET_HAS_OPENMP
  if (omp_in_parallel()) {
    return 1;  // Process-global OpenBLAS thread count is managed by the outer region guard
  }
#endif
  auto& ctrl = openblas_control();
  if (ctrl.get_fn != nullptr && ctrl.set_fn != nullptr && num_threads > 0) {
    std::lock_guard<std::mutex> lk(ctrl.mu);
    const int prev = ctrl.get_fn();
    if (prev != num_threads) {
      ctrl.set_fn(num_threads);
    }
    return prev > 0 ? prev : 1;
  }
  return 1;
#else
  (void)num_threads;
  return 1;
#endif
}

int acquire_blas_single_thread() noexcept {
#if defined(FERMINET_HAS_MKL_H) || defined(FERMINET_USE_MKL)
  return set_blas_threads_local(1);
#elif defined(__linux__)
#ifdef FERMINET_HAS_OPENMP
  if (omp_in_parallel()) {
    return 0;  // Managed by outer region guard; avoid toggling process-global OpenBLAS inside OMP
  }
#endif
  auto& ctrl = openblas_control();
  if (ctrl.get_fn == nullptr || ctrl.set_fn == nullptr) {
    return 0;
  }
  std::lock_guard<std::mutex> lk(ctrl.mu);
  if (ctrl.single_depth == 0) {
    const int cur = ctrl.get_fn();
    ctrl.saved_threads = (cur > 0) ? cur : 1;
    if (ctrl.saved_threads != 1) {
      ctrl.set_fn(1);
    }
  }
  ++ctrl.single_depth;
  return 1;
#else
  return 0;
#endif
}

void release_blas_single_thread(int token) noexcept {
#if defined(FERMINET_HAS_MKL_H) || defined(FERMINET_USE_MKL)
  (void)set_blas_threads_local(token);
#elif defined(__linux__)
  if (token <= 0) return;
  auto& ctrl = openblas_control();
  if (ctrl.set_fn == nullptr) return;
  std::lock_guard<std::mutex> lk(ctrl.mu);
  if (ctrl.single_depth > 0) {
    --ctrl.single_depth;
    if (ctrl.single_depth == 0 && ctrl.saved_threads > 1) {
      ctrl.set_fn(ctrl.saved_threads);
    }
  }
#else
  (void)token;
#endif
}

double dot(std::size_t n, const double* x, const double* y) noexcept {
  if (n == 0) return 0.0;
  return cblas_ddot(static_cast<int>(n), x, 1, y, 1);
}

float dot(std::size_t n, const float* x, const float* y) noexcept {
  if (n == 0) return 0.0f;
  return cblas_sdot(static_cast<int>(n), x, 1, y, 1);
}

void axpy(std::size_t n, double alpha, const double* x, double* y) noexcept {
  if (n == 0 || alpha == 0.0) return;
  cblas_daxpy(static_cast<int>(n), alpha, x, 1, y, 1);
}

void axpy(std::size_t n, float alpha, const float* x, float* y) noexcept {
  if (n == 0 || alpha == 0.0f) return;
  cblas_saxpy(static_cast<int>(n), alpha, x, 1, y, 1);
}

void scal(std::size_t n, double alpha, double* x) noexcept {
  if (n == 0) return;
  cblas_dscal(static_cast<int>(n), alpha, x, 1);
}

void scal(std::size_t n, float alpha, float* x) noexcept {
  if (n == 0) return;
  cblas_sscal(static_cast<int>(n), alpha, x, 1);
}

double nrm2(std::size_t n, const double* x) noexcept {
  if (n == 0) return 0.0;
  return cblas_dnrm2(static_cast<int>(n), x, 1);
}

void gemv(Transpose trans,
          std::size_t rows,
          std::size_t cols,
          double alpha,
          const double* A,
          std::size_t lda,
          const double* x,
          double beta,
          double* y) noexcept {
  if (rows == 0 || cols == 0) return;
  cblas_dgemv(CblasRowMajor, to_cblas_trans(trans),
              static_cast<int>(rows), static_cast<int>(cols),
              alpha, A, static_cast<int>(lda), x, 1, beta, y, 1);
}

void ger(std::size_t rows,
         std::size_t cols,
         double alpha,
         const double* x,
         const double* y,
         double* A,
         std::size_t lda) noexcept {
  if (rows == 0 || cols == 0 || alpha == 0.0) return;
  cblas_dger(CblasRowMajor, static_cast<int>(rows), static_cast<int>(cols),
             alpha, x, 1, y, 1, A, static_cast<int>(lda));
}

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
          std::size_t ldc) noexcept {
  if (M == 0 || N == 0) return;
  if (K == 0) {
    if (beta == 0.0) {
      MatrixView<double>(C, M, N, ldc).set_zero();
    } else if (beta != 1.0) {
      for (std::size_t r = 0; r < M; ++r) {
        scal(N, beta, C + r * ldc);
      }
    }
    return;
  }
  cblas_dgemm(CblasRowMajor, to_cblas_trans(trans_a), to_cblas_trans(trans_b),
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              alpha, A, static_cast<int>(lda), B, static_cast<int>(ldb),
              beta, C, static_cast<int>(ldc));
}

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
          std::size_t ldc) noexcept {
  if (M == 0 || N == 0) return;
  if (K == 0) {
    if (beta == 0.0f) {
      MatrixView<float>(C, M, N, ldc).set_zero();
    } else if (beta != 1.0f) {
      for (std::size_t r = 0; r < M; ++r) {
        scal(N, beta, C + r * ldc);
      }
    }
    return;
  }
  cblas_sgemm(CblasRowMajor, to_cblas_trans(trans_a), to_cblas_trans(trans_b),
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              alpha, A, static_cast<int>(lda), B, static_cast<int>(ldb),
              beta, C, static_cast<int>(ldc));
}

SlogdetResult slogdet(ConstMatrixView A, Arena* scratch) {
  assert(A.rows() == A.cols());
  const std::size_t N = A.rows();
  if (N == 0) {
    return SlogdetResult{1.0, 0.0, 0};
  }
  if (N == 1) {
    const double v = A(0, 0);
    if (v == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 1};
    }
    if (std::isnan(v)) {
      return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::quiet_NaN(), -1};
    }
    return SlogdetResult{v > 0.0 ? 1.0 : -1.0, std::log(std::abs(v)), 0};
  }
  if (N == 2) {
    // Partial-pivoted 2x2 LU in registers (avoids det = a*d - b*c overflow/underflow!).
    double a00 = A(0, 0), a01 = A(0, 1);
    double a10 = A(1, 0), a11 = A(1, 1);
    if (std::isnan(a00) || std::isnan(a01) || std::isnan(a10) || std::isnan(a11)) {
      return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::quiet_NaN(), -1};
    }
    double sign = 1.0;
    if (std::abs(a10) > std::abs(a00)) {
      std::swap(a00, a10);
      std::swap(a01, a11);
      sign = -1.0;
    }
    if (a00 == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 1};
    }
    const double l10 = a10 / a00;
    const double u11 = std::fma(-l10, a01, a11);
    if (std::isnan(u11)) {
      return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::quiet_NaN(), -1};
    }
    if (u11 == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 2};
    }
    if (a00 < 0.0) sign = -sign;
    if (u11 < 0.0) sign = -sign;
    return SlogdetResult{sign, std::log(std::abs(a00)) + std::log(std::abs(u11)), 0};
  }

  constexpr std::size_t kStackMaxN = 32;
  std::array<double, kStackMaxN * kStackMaxN> stack_a;
  std::array<int, kStackMaxN> stack_ipiv;

  std::vector<double> heap_a;
  std::vector<int> heap_ipiv;
  double* buf = nullptr;
  int* ipiv = nullptr;

  std::optional<ArenaScope> scope;
  if (N <= kStackMaxN) {
    buf = stack_a.data();
    ipiv = stack_ipiv.data();
  } else if (scratch != nullptr) {
    scope.emplace(*scratch);
    buf = scratch->alloc<double>(N * N);
    ipiv = scratch->alloc<int>(N);
  } else {
    heap_a.resize(N * N);
    heap_ipiv.resize(N);
    buf = heap_a.data();
    ipiv = heap_ipiv.data();
  }

  copy_to_contiguous(A, buf);
  const int n = static_cast<int>(N);
  int info = 0;
  dgetrf_(&n, &n, buf, &n, ipiv, &info);

  if (info > 0) {
    return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), info};
  }
  if (info < 0) {
    return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::quiet_NaN(), info};
  }

  double sign = 1.0;
  double logabs = 0.0;
  for (int i = 0; i < n; ++i) {
    if (ipiv[i] != i + 1) {
      sign = -sign;
    }
    const double diag = buf[static_cast<std::size_t>(i) * N + static_cast<std::size_t>(i)];
    if (std::isnan(diag)) {
      return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::quiet_NaN(), -1};
    }
    if (diag == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), i + 1};
    }
    if (diag < 0.0) {
      sign = -sign;
    }
    logabs += std::log(std::abs(diag));
  }
  return SlogdetResult{sign, logabs, 0};
}

SlogdetResult slogdet_and_inv(ConstMatrixView A, MatrixView<double> A_inv, Arena* scratch) {
  assert(A.rows() == A.cols());
  assert(A_inv.rows() == A.rows() && A_inv.cols() == A.cols());
  const std::size_t N = A.rows();
  if (N == 0) {
    return SlogdetResult{1.0, 0.0, 0};
  }
  if (N == 1) {
    const double v = A(0, 0);
    if (std::isnan(v)) {
      A_inv(0, 0) = std::numeric_limits<double>::quiet_NaN();
      return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::quiet_NaN(), -1};
    }
    if (v == 0.0) {
      A_inv(0, 0) = std::numeric_limits<double>::quiet_NaN();
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 1};
    }
    A_inv(0, 0) = 1.0 / v;
    return SlogdetResult{v > 0.0 ? 1.0 : -1.0, std::log(std::abs(v)), 0};
  }
  if (N == 2) {
    const double orig00 = A(0, 0), orig01 = A(0, 1);
    const double orig10 = A(1, 0), orig11 = A(1, 1);
    if (std::isnan(orig00) || std::isnan(orig01) || std::isnan(orig10) || std::isnan(orig11)) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      A_inv(0, 0) = qnan;
      A_inv(0, 1) = qnan;
      A_inv(1, 0) = qnan;
      A_inv(1, 1) = qnan;
      return SlogdetResult{qnan, qnan, -1};
    }
    double a00 = orig00, a01 = orig01;
    double a10 = orig10, a11 = orig11;
    double sign = 1.0;
    bool swapped = false;
    if (std::abs(a10) > std::abs(a00)) {
      std::swap(a00, a10);
      std::swap(a01, a11);
      sign = -1.0;
      swapped = true;
    }
    if (a00 == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 1};
    }
    const double l10 = a10 / a00;
    const double u11 = std::fma(-l10, a01, a11);
    if (std::isnan(u11)) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      A_inv(0, 0) = qnan;
      A_inv(0, 1) = qnan;
      A_inv(1, 0) = qnan;
      A_inv(1, 1) = qnan;
      return SlogdetResult{qnan, qnan, -1};
    }
    if (u11 == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), 2};
    }
    if (a00 < 0.0) sign = -sign;
    if (u11 < 0.0) sign = -sign;
    const double logabs = std::log(std::abs(a00)) + std::log(std::abs(u11));

    // Exact 2x2 inverse via pivoted triangular backsolve (overflow/underflow safe!):
    // Solve P A X = L U X = P I_2
    const double inv_u11 = 1.0 / u11;
    const double inv_a00 = 1.0 / a00;
    // Column c of P I_2:
    double b0_0 = swapped ? 0.0 : 1.0;
    double b1_0 = swapped ? 1.0 : 0.0;
    double b0_1 = swapped ? 1.0 : 0.0;
    double b1_1 = swapped ? 0.0 : 1.0;

    const double y1_0 = b1_0 - l10 * b0_0;
    const double x1_0 = y1_0 * inv_u11;
    const double x0_0 = (b0_0 - a01 * x1_0) * inv_a00;

    const double y1_1 = b1_1 - l10 * b0_1;
    const double x1_1 = y1_1 * inv_u11;
    const double x0_1 = (b0_1 - a01 * x1_1) * inv_a00;

    A_inv(0, 0) = x0_0;
    A_inv(0, 1) = x0_1;
    A_inv(1, 0) = x1_0;
    A_inv(1, 1) = x1_1;
    return SlogdetResult{sign, logabs, 0};
  }

  constexpr std::size_t kStackMaxN = 32;
  constexpr std::size_t kStackWork = 64 * kStackMaxN;
  std::array<double, kStackMaxN * kStackMaxN> stack_buf;
  std::array<int, kStackMaxN> stack_ipiv;
  std::array<double, kStackWork> stack_work;

  const bool inv_contiguous = A_inv.is_contiguous();
  double* buf = nullptr;
  int* ipiv = nullptr;
  double* work = nullptr;
  int lwork = 0;

  std::vector<double> heap_buf;
  std::vector<int> heap_ipiv;
  std::vector<double> heap_work;
  std::optional<ArenaScope> scope;

  if (inv_contiguous) {
    if (A.data() != A_inv.data()) {
      copy_to_contiguous(A, A_inv.data());
    }
    buf = A_inv.data();
  } else if (N <= kStackMaxN) {
    buf = stack_buf.data();
    copy_to_contiguous(A, buf);
  } else if (scratch != nullptr) {
    scope.emplace(*scratch);
    buf = scratch->alloc<double>(N * N);
    copy_to_contiguous(A, buf);
  } else {
    heap_buf.resize(N * N);
    buf = heap_buf.data();
    copy_to_contiguous(A, buf);
  }

  if (N <= kStackMaxN) {
    ipiv = stack_ipiv.data();
    work = stack_work.data();
    lwork = static_cast<int>(kStackWork);
  } else {
    const int n_int = static_cast<int>(N);
    double wkopt = 0.0;
    int query_lwork = -1;
    int qinfo = 0;
    dgetri_(&n_int, buf, &n_int, ipiv, &wkopt, &query_lwork, &qinfo);
    lwork = std::max(static_cast<int>(wkopt), 64 * n_int);
    if (scratch != nullptr) {
      if (!scope.has_value()) scope.emplace(*scratch);
      ipiv = scratch->alloc<int>(N);
      work = scratch->alloc<double>(static_cast<std::size_t>(lwork));
    } else {
      heap_ipiv.resize(N);
      heap_work.resize(static_cast<std::size_t>(lwork));
      ipiv = heap_ipiv.data();
      work = heap_work.data();
    }
  }

  const int n = static_cast<int>(N);
  int info = 0;
  // Row-major `A` appears to Fortran as `A^T`. `dgetrf` gives exact det(A^T) = det(A),
  // and `dgetri` computes `(A^T)^{-1} = (A^{-1})^T` in column-major, which equals `A^{-1}`
  // in C++ row-major with zero transpose!
  dgetrf_(&n, &n, buf, &n, ipiv, &info);
  if (info != 0) {
    return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), info};
  }

  double sign = 1.0;
  double logabs = 0.0;
  for (int i = 0; i < n; ++i) {
    if (ipiv[i] != i + 1) {
      sign = -sign;
    }
    const double diag = buf[static_cast<std::size_t>(i) * N + static_cast<std::size_t>(i)];
    if (std::isnan(diag)) {
      return SlogdetResult{std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::quiet_NaN(), -1};
    }
    if (diag == 0.0) {
      return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), i + 1};
    }
    if (diag < 0.0) {
      sign = -sign;
    }
    logabs += std::log(std::abs(diag));
  }

  dgetri_(&n, buf, &n, ipiv, work, &lwork, &info);
  if (info != 0) {
    return SlogdetResult{0.0, -std::numeric_limits<double>::infinity(), info};
  }

  if (!inv_contiguous) {
    copy_from_contiguous(buf, A_inv);
  }

  return SlogdetResult{sign, logabs, 0};
}

double sherman_morrison_ratio(ConstMatrixView A_inv,
                              const double* u,
                              const double* v) noexcept {
  assert(A_inv.rows() == A_inv.cols());
  const std::size_t N = A_inv.rows();
  // 1 + v^T A^{-1} u
  double quad = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    quad += v[i] * dot(N, A_inv.row_ptr(i), u);
  }
  return 1.0 + quad;
}

double sherman_morrison_update(MatrixView<double> A_inv,
                               const double* u,
                               const double* v,
                               double* work) {
  assert(A_inv.rows() == A_inv.cols());
  const std::size_t N = A_inv.rows();
  constexpr std::size_t kStackMaxN = 128;
  std::array<double, 2 * kStackMaxN> stack_work;
  std::vector<double> heap_work;

  double* z = nullptr;  // z = A^{-1} u
  double* w = nullptr;  // w = A^{-T} v = (v^T A^{-1})^T
  if (work != nullptr) {
    z = work;
    w = work + N;
  } else if (N <= kStackMaxN) {
    z = stack_work.data();
    w = stack_work.data() + N;
  } else {
    heap_work.resize(2 * N);
    z = heap_work.data();
    w = heap_work.data() + N;
  }

  gemv(Transpose::kNoTrans, A_inv, u, z, 1.0, 0.0);
  gemv(Transpose::kTrans, A_inv, v, w, 1.0, 0.0);

  const double ratio = 1.0 + dot(N, v, z);
  if (ratio != 0.0) {
    ger(N, N, -1.0 / ratio, z, w, A_inv.data(), A_inv.ld());
  }
  return ratio;
}

double sherman_morrison_row_ratio(ConstMatrixView A_inv,
                                  std::size_t row_idx,
                                  const double* new_row) noexcept {
  assert(A_inv.rows() == A_inv.cols() && row_idx < A_inv.rows());
  const std::size_t N = A_inv.rows();
  const std::size_t ld = A_inv.ld();
  const double* col_ptr = A_inv.data() + row_idx;
  double ratio = 0.0;
  for (std::size_t j = 0; j < N; ++j) {
    ratio = std::fma(new_row[j], col_ptr[j * ld], ratio);
  }
  return ratio;
}

double sherman_morrison_row_update(MatrixView<double> A_inv,
                                   std::size_t row_idx,
                                   const double* new_row,
                                   double* work) {
  assert(A_inv.rows() == A_inv.cols() && row_idx < A_inv.rows());
  const std::size_t N = A_inv.rows();
  constexpr std::size_t kStackMaxN = 128;
  std::array<double, 2 * kStackMaxN> stack_work;
  std::vector<double> heap_work;

  double* col_r = nullptr;  // c = A^{-1} e_r (column `row_idx` of A_inv)
  double* w = nullptr;      // w^T = new_row^T A^{-1} - e_r^T
  if (work != nullptr) {
    col_r = work;
    w = work + N;
  } else if (N <= kStackMaxN) {
    col_r = stack_work.data();
    w = stack_work.data() + N;
  } else {
    heap_work.resize(2 * N);
    col_r = heap_work.data();
    w = heap_work.data() + N;
  }

  const std::size_t ld = A_inv.ld();
  for (std::size_t i = 0; i < N; ++i) {
    col_r[i] = A_inv.data()[i * ld + row_idx];
  }
  // w = A_inv^T * new_row
  gemv(Transpose::kTrans, A_inv, new_row, w, 1.0, 0.0);
  const double ratio = w[row_idx];
  w[row_idx] -= 1.0;

  if (ratio != 0.0) {
    ger(N, N, -1.0 / ratio, col_r, w, A_inv.data(), ld);
  }
  return ratio;
}

double sherman_morrison_col_ratio(ConstMatrixView A_inv,
                                  std::size_t col_idx,
                                  const double* new_col) noexcept {
  assert(A_inv.rows() == A_inv.cols() && col_idx < A_inv.cols());
  // det(A') / det(A) = (A^{-1} new_col)_{col_idx} = dot(row `col_idx` of A_inv, new_col)
  return dot(A_inv.cols(), A_inv.row_ptr(col_idx), new_col);
}

double sherman_morrison_col_update(MatrixView<double> A_inv,
                                   std::size_t col_idx,
                                   const double* new_col,
                                   double* work) {
  assert(A_inv.rows() == A_inv.cols() && col_idx < A_inv.cols());
  const std::size_t N = A_inv.rows();
  constexpr std::size_t kStackMaxN = 128;
  std::array<double, 2 * kStackMaxN> stack_work;
  std::vector<double> heap_work;

  double* z = nullptr;      // z = A^{-1} new_col - e_c
  double* row_c = nullptr;  // row `col_idx` of A_inv
  if (work != nullptr) {
    z = work;
    row_c = work + N;
  } else if (N <= kStackMaxN) {
    z = stack_work.data();
    row_c = stack_work.data() + N;
  } else {
    heap_work.resize(2 * N);
    z = heap_work.data();
    row_c = heap_work.data() + N;
  }

  std::memcpy(row_c, A_inv.row_ptr(col_idx), N * sizeof(double));
  gemv(Transpose::kNoTrans, A_inv, new_col, z, 1.0, 0.0);
  const double ratio = z[col_idx];
  z[col_idx] -= 1.0;

  if (ratio != 0.0) {
    ger(N, N, -1.0 / ratio, z, row_c, A_inv.data(), A_inv.ld());
  }
  return ratio;
}

int cholesky_solve_vec(ConstMatrixView G,
                       const double* b,
                       double* x,
                       double damping,
                       Arena* scratch) {
  return cholesky_solve(G, ConstMatrixView(b, G.rows(), 1), MatrixView<double>(x, G.rows(), 1),
                        damping, scratch);
}

int cholesky_solve(ConstMatrixView G,
                   ConstMatrixView B,
                   MatrixView<double> X,
                   double damping,
                   Arena* scratch) {
  assert(G.rows() == G.cols());
  const std::size_t N = G.rows();
  const std::size_t K = B.cols();
  assert(B.rows() == N && X.rows() == N && X.cols() == K);
  if (N == 0 || K == 0) return 0;

  std::vector<double> heap_g;
  double* g_buf = nullptr;
  std::optional<ArenaScope> scope;
  if (scratch != nullptr) {
    scope.emplace(*scratch);
    g_buf = scratch->alloc<double>(N * N);
  } else {
    heap_g.resize(N * N);
    g_buf = heap_g.data();
  }

  copy_to_contiguous(G, g_buf);
  if (damping != 0.0) {
    for (std::size_t i = 0; i < N; ++i) {
      g_buf[i * N + i] += damping;
    }
  }

  // Copy B -> X if not already aliased
  if (B.data() != X.data() || B.ld() != X.ld()) {
    for (std::size_t r = 0; r < N; ++r) {
      std::memcpy(X.row_ptr(r), B.row_ptr(r), K * sizeof(double));
    }
  }

  // Factorize symmetric G in Fortran with uplo="U": Fortran writes upper U_F (col-major),
  // which in C++ row-major is lower-triangular L (since U_F(r, c) at c*N + r = L(c, r) for c >= r)
  // satisfying G = L * L^T!
  const char uplo = 'U';
  const int n = static_cast<int>(N);
  int info = 0;
  dpotrf_(&uplo, &n, g_buf, &n, &info);
  if (info != 0) {
    return info;
  }

  if (K == 1 && X.is_contiguous()) {
    const int nrhs = 1;
    dpotrs_(&uplo, &n, &nrhs, g_buf, &n, X.data(), &n, &info);
    return info;
  }

  // Solve L * Y = B then L^T * X = Y directly on row-major X (arbitrary K and X.ld())!
  cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit,
              n, static_cast<int>(K), 1.0, g_buf, n, X.data(), static_cast<int>(X.ld()));
  cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
              n, static_cast<int>(K), 1.0, g_buf, n, X.data(), static_cast<int>(X.ld()));
  return 0;
}

int eigh_symmetric(ConstMatrixView A,
                   double* eigvals,
                   MatrixView<double> eigvecs,
                   Arena* scratch) {
  assert(A.rows() == A.cols());
  const std::size_t N = A.rows();
  assert(eigvecs.rows() == N && eigvecs.cols() == N);
  if (N == 0) return 0;
  if (N == 1) {
    eigvals[0] = A(0, 0);
    eigvecs(0, 0) = 1.0;
    return 0;
  }

  const char jobz = 'V';
  const char uplo = 'U';
  const int n = static_cast<int>(N);

  double wkopt = 0.0;
  int iwkopt = 0;
  const int minus_one = -1;
  int info = 0;
  dsyevd_(&jobz, &uplo, &n, nullptr, &n, eigvals, &wkopt, &minus_one, &iwkopt, &minus_one, &info);

  const int lwork = std::max(static_cast<int>(wkopt), static_cast<int>(1 + 6 * N + 2 * N * N));
  const int liwork = std::max(iwkopt, static_cast<int>(3 + 5 * N));

  std::vector<double> heap_buf;
  std::vector<double> heap_work;
  std::vector<int> heap_iwork;
  double* buf = nullptr;
  double* work = nullptr;
  int* iwork = nullptr;

  std::optional<ArenaScope> scope;
  if (scratch != nullptr) {
    scope.emplace(*scratch);
    buf = scratch->alloc<double>(N * N);
    work = scratch->alloc<double>(static_cast<std::size_t>(lwork));
    iwork = scratch->alloc<int>(static_cast<std::size_t>(liwork));
  } else {
    heap_buf.resize(N * N);
    heap_work.resize(static_cast<std::size_t>(lwork));
    heap_iwork.resize(static_cast<std::size_t>(liwork));
    buf = heap_buf.data();
    work = heap_work.data();
    iwork = heap_iwork.data();
  }

  copy_to_contiguous(A, buf);
  dsyevd_(&jobz, &uplo, &n, buf, &n, eigvals, work, &lwork, iwork, &liwork, &info);
  if (info != 0) {
    return info;
  }

  // Fortran stores eigenvector `k` in column `k` -> `buf[k * N + i]`.
  // Transpose into `eigvecs(i, k)` so columns of `eigvecs` are eigenvectors (`A * V = V * diag(w)`).
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t k = 0; k < N; ++k) {
      eigvecs(i, k) = buf[k * N + i];
    }
  }
  return 0;
}

int svd_thin(ConstMatrixView A,
             MatrixView<double> U,
             double* S,
             MatrixView<double> Vt,
             Arena* scratch) {
  const std::size_t M = A.rows();
  const std::size_t N = A.cols();
  const std::size_t K = std::min(M, N);
  assert(U.rows() == M && U.cols() == K);
  assert(Vt.rows() == K && Vt.cols() == N);
  if (K == 0) return 0;

  // Row-major A (M x N) is Fortran column-major A_F = A^T (N x M).
  // Thin SVD of A_F = U_F (N x K) * diag(S) * VT_F (K x M) gives:
  //   A = (VT_F)^T * diag(S) * (U_F)^T
  // where VT_F (col-major K x M) IS U (row-major M x K), and U_F (col-major N x K) IS Vt (row-major K x N)!
  const char job = 'S';
  const int m_f = static_cast<int>(N);
  const int n_f = static_cast<int>(M);
  const int k_f = static_cast<int>(K);

  double wkopt = 0.0;
  const int minus_one = -1;
  int info = 0;
  dgesvd_(&job, &job, &m_f, &n_f, nullptr, &m_f, S,
          nullptr, &m_f, nullptr, &k_f, &wkopt, &minus_one, &info);
  const int lwork = std::max(static_cast<int>(wkopt),
                             static_cast<int>(5 * K + std::max(M, N)));

  const bool u_contig = U.is_contiguous();
  const bool vt_contig = Vt.is_contiguous();

  std::vector<double> heap_a, heap_work, heap_u, heap_vt;
  double* a_buf = nullptr;
  double* work = nullptr;
  double* u_f_ptr = nullptr;   // writes Vt (row-major K x N)
  double* vt_f_ptr = nullptr;  // writes U  (row-major M x K)

  std::optional<ArenaScope> scope;
  if (scratch != nullptr) {
    scope.emplace(*scratch);
    a_buf = scratch->alloc<double>(M * N);
    work = scratch->alloc<double>(static_cast<std::size_t>(lwork));
    u_f_ptr = vt_contig ? Vt.data() : scratch->alloc<double>(K * N);
    vt_f_ptr = u_contig ? U.data() : scratch->alloc<double>(M * K);
  } else {
    heap_a.resize(M * N);
    heap_work.resize(static_cast<std::size_t>(lwork));
    a_buf = heap_a.data();
    work = heap_work.data();
    if (vt_contig) {
      u_f_ptr = Vt.data();
    } else {
      heap_vt.resize(K * N);
      u_f_ptr = heap_vt.data();
    }
    if (u_contig) {
      vt_f_ptr = U.data();
    } else {
      heap_u.resize(M * K);
      vt_f_ptr = heap_u.data();
    }
  }

  copy_to_contiguous(A, a_buf);
  dgesvd_(&job, &job, &m_f, &n_f, a_buf, &m_f, S,
          u_f_ptr, &m_f, vt_f_ptr, &k_f, work, &lwork, &info);
  if (info != 0) {
    return info;
  }

  if (!vt_contig) {
    copy_from_contiguous(u_f_ptr, Vt);
  }
  if (!u_contig) {
    copy_from_contiguous(vt_f_ptr, U);
  }
  return 0;
}

RealEigResult eig_real(ConstMatrixView A, Arena* scratch) {
  assert(A.rows() == A.cols());
  const std::size_t N = A.rows();
  RealEigResult out;
  out.eigvals_re.assign(N, 0.0);
  out.eigvals_im.assign(N, 0.0);
  out.eigvecs_re.resize({N, N}, true);
  out.eigvecs_im.resize({N, N}, true);
  if (N == 0) {
    out.info = 0;
    return out;
  }
  for (std::size_t r = 0; r < N; ++r) {
    for (std::size_t c = 0; c < N; ++c) {
      if (!std::isfinite(A(r, c))) {
        out.info = -1;
        return out;
      }
    }
  }
  if (N == 1) {
    out.eigvals_re[0] = A(0, 0);
    out.eigvals_im[0] = 0.0;
    out.eigvecs_re(0, 0) = 1.0;
    out.eigvecs_im(0, 0) = 0.0;
    out.info = 0;
    return out;
  }

  const char jobvl = 'N';
  const char jobvr = 'V';
  const int n = static_cast<int>(N);
  const int one = 1;
  double wkopt = 0.0;
  const int minus_one = -1;
  int info = 0;
  dgeev_(&jobvl, &jobvr, &n, nullptr, &n, nullptr, nullptr, nullptr, &one, nullptr, &n,
         &wkopt, &minus_one, &info);
  const int lwork = std::max(static_cast<int>(wkopt), std::max(4 * n, 1));

  std::vector<double> heap_a, heap_vr, heap_wr, heap_wi, heap_work;
  double* a_col = nullptr;
  double* vr_col = nullptr;
  double* wr = nullptr;
  double* wi = nullptr;
  double* work = nullptr;

  std::optional<ArenaScope> scope;
  if (scratch != nullptr) {
    scope.emplace(*scratch);
    a_col = scratch->alloc<double>(N * N);
    vr_col = scratch->alloc<double>(N * N);
    wr = scratch->alloc<double>(N);
    wi = scratch->alloc<double>(N);
    work = scratch->alloc<double>(static_cast<std::size_t>(lwork));
  } else {
    heap_a.resize(N * N);
    heap_vr.resize(N * N);
    heap_wr.resize(N);
    heap_wi.resize(N);
    heap_work.resize(static_cast<std::size_t>(lwork));
    a_col = heap_a.data();
    vr_col = heap_vr.data();
    wr = heap_wr.data();
    wi = heap_wi.data();
    work = heap_work.data();
  }

  // Convert row-major `A(r, c)` to Fortran column-major `a_col[c * N + r]`.
  for (std::size_t r = 0; r < N; ++r) {
    for (std::size_t c = 0; c < N; ++c) {
      a_col[c * N + r] = A(r, c);
    }
  }

  dgeev_(&jobvl, &jobvr, &n, a_col, &n, wr, wi, nullptr, &one, vr_col, &n,
         work, &lwork, &info);
  out.info = info;
  if (info != 0) {
    return out;
  }

  // Unpack right eigenvectors from LAPACK compact real-Schur storage.
  std::vector<double> raw_vr_re(N * N, 0.0);
  std::vector<double> raw_vr_im(N * N, 0.0);
  for (std::size_t j = 0; j < N;) {
    if (wi[j] != 0.0 && j + 1 < N) {
      for (std::size_t i = 0; i < N; ++i) {
        const double re = vr_col[j * N + i];
        const double im = vr_col[(j + 1) * N + i];
        raw_vr_re[j * N + i] = re;
        raw_vr_im[j * N + i] = im;
        raw_vr_re[(j + 1) * N + i] = re;
        raw_vr_im[(j + 1) * N + i] = -im;
      }
      j += 2;
    } else {
      for (std::size_t i = 0; i < N; ++i) {
        raw_vr_re[j * N + i] = vr_col[j * N + i];
        raw_vr_im[j * N + i] = 0.0;
      }
      j += 1;
    }
  }

  // Sort eigenpairs ascending by `wr` (tie-breaking by `wi`).
  std::vector<std::size_t> order(N);
  for (std::size_t j = 0; j < N; ++j) order[j] = j;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (wr[a] != wr[b]) return wr[a] < wr[b];
    return wi[a] < wi[b];
  });

  for (std::size_t k = 0; k < N; ++k) {
    const std::size_t src = order[k];
    out.eigvals_re[k] = wr[src];
    out.eigvals_im[k] = wi[src];
    // Canonicalize unit-norm column sign so the largest-magnitude real/complex entry is positive.
    double norm_sq = 0.0;
    double best_abs = -1.0;
    double lead_re = 1.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double re = raw_vr_re[src * N + i];
      const double im = raw_vr_im[src * N + i];
      const double mag = std::hypot(re, im);
      norm_sq += re * re + im * im;
      if (mag > best_abs) {
        best_abs = mag;
        lead_re = re;
      }
    }
    const double inv_norm = (norm_sq > 0.0) ? (1.0 / std::sqrt(norm_sq)) : 1.0;
    const double sign = (lead_re < 0.0) ? -1.0 : 1.0;
    for (std::size_t i = 0; i < N; ++i) {
      out.eigvecs_re(i, k) = raw_vr_re[src * N + i] * inv_norm * sign;
      out.eigvecs_im(i, k) = raw_vr_im[src * N + i] * inv_norm * sign;
    }
  }
  return out;
}

}  // namespace ferminet::core::linalg
