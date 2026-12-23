#include "ferminet/cuda/blas.hpp"

#include <algorithm>
#include <cassert>

namespace ferminet::cuda::blas {

namespace {

inline cublasOperation_t to_cublas_op(Transpose t) noexcept {
  return (t == Transpose::kTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
}

template <typename T>
__global__ void scale_2d_kernel(T* C, std::size_t rows, std::size_t cols, std::size_t ldc, T beta) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = rows * cols;
  if (idx >= total) return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx % cols;
  if (beta == T(0)) {
    C[r * ldc + c] = T(0);
  } else {
    C[r * ldc + c] *= beta;
  }
}

template <typename T>
__global__ void scale_2d_strided_kernel(T* C,
                                        std::size_t rows,
                                        std::size_t cols,
                                        std::size_t ldc,
                                        long long stride_c,
                                        std::size_t batch_count,
                                        T beta) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.y);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = rows * cols;
  if (b >= batch_count || idx >= total) return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx % cols;
  T* Cb = C + static_cast<std::ptrdiff_t>(b) * stride_c;
  if (beta == T(0)) {
    Cb[r * ldc + c] = T(0);
  } else {
    Cb[r * ldc + c] *= beta;
  }
}

/// Mirror upper triangle (col-major, i.e. lower triangle `r >= c` in row-major!) into `r < c`.
template <typename T>
__global__ void mirror_lower_to_upper_rowmajor_kernel(T* C, std::size_t N, std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = N * N;
  if (idx >= total) return;
  const std::size_t r = idx / N;
  const std::size_t c = idx % N;
  if (r < c) {
    C[r * ldc + c] = C[c * ldc + r];
  }
}

/// Coalesced 32x32 shared-memory tiled lower->upper mirror (`r >= c` -> `r < c`) for large `N`.
template <typename T>
__global__ void mirror_lower_to_upper_tiled_kernel(T* C, std::size_t N, std::size_t ldc) {
  const std::size_t bx = static_cast<std::size_t>(blockIdx.x);
  const std::size_t by = static_cast<std::size_t>(blockIdx.y);
  if (bx < by) return;
  const std::size_t c0 = bx * 32u;
  const std::size_t r0 = by * 32u;
  if (r0 >= N || c0 >= N) return;

  __shared__ T s_tile[32][33];
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;

  // Load lower-triangle tile `(c0..c0+31, r0..r0+31)` coalesced along row index `r0 + tx`:
  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t rl = c0 + y;
    const std::size_t cl = r0 + tx;
    s_tile[y][tx] = (rl < N && cl < N) ? C[rl * ldc + cl] : T(0);
  }
  __syncthreads();

  // Write transposed upper-triangle tile `(r0..r0+31, c0..c0+31)` coalesced along `c0 + tx`:
  for (unsigned int y = ty; y < 32u; y += 8u) {
    const std::size_t ru = r0 + y;
    const std::size_t cu = c0 + tx;
    if (ru < N && cu < N && ru < cu) {
      C[ru * ldc + cu] = s_tile[tx][y];
    }
  }
}

template <typename T>
__global__ void copy_matrix_add_damping_kernel(const T* src,
                                               std::size_t ld_src,
                                               T* dst,
                                               std::size_t ld_dst,
                                               std::size_t rows,
                                               std::size_t cols,
                                               T damping) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = rows * cols;
  if (idx >= total) return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx % cols;
  T val = src[r * ld_src + c];
  if (r == c) val += damping;
  dst[r * ld_dst + c] = val;
}

template <typename T>
__global__ void transpose_square_kernel(const T* src, T* dst, std::size_t N, std::size_t ld_dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = N * N;
  if (idx >= total) return;
  const std::size_t r = idx / N;
  const std::size_t c = idx % N;
  // Fortran col-major column `c` at `src[c * N + r]` -> row-major `(r, c)` at `dst[r * ld_dst + c]`!
  dst[r * ld_dst + c] = src[c * N + r];
}

constexpr std::size_t kSplitGemmWidth = 256;

// Sum independent K slices in double, applying alpha and beta only once.
__global__ void finish_split_gemm(const float* partials, std::size_t count,
                                  float alpha, float beta, float* output, std::size_t ld) {
  constexpr std::size_t width = kSplitGemmWidth;
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  double product = 0.0;
  for (std::size_t b = 0; b < count; ++b) product += partials[b * width * width + i];
  float& value = output[(i / width) * ld + i % width];
  value = static_cast<float>(alpha * product + (beta == 0.0f ? 0.0 : double(beta) * value));
}

}  // namespace

// -----------------------------------------------------------------------------
// Level 1 & 2
// -----------------------------------------------------------------------------

template <>
void axpy<float>(CudaContext& ctx, std::size_t n, float alpha, const float* d_x, float* d_y) {
  if (n == 0 || alpha == 0.0f) return;
  FERMINET_CUBLAS_CHECK(cublasSaxpy(ctx.cublas(), static_cast<int>(n), &alpha, d_x, 1, d_y, 1));
}

template <>
void axpy<double>(CudaContext& ctx, std::size_t n, double alpha, const double* d_x, double* d_y) {
  if (n == 0 || alpha == 0.0) return;
  FERMINET_CUBLAS_CHECK(cublasDaxpy(ctx.cublas(), static_cast<int>(n), &alpha, d_x, 1, d_y, 1));
}

template <>
void scal<float>(CudaContext& ctx, std::size_t n, float alpha, float* d_x) {
  if (n == 0) return;
  FERMINET_CUBLAS_CHECK(cublasSscal(ctx.cublas(), static_cast<int>(n), &alpha, d_x, 1));
}

template <>
void scal<double>(CudaContext& ctx, std::size_t n, double alpha, double* d_x) {
  if (n == 0) return;
  FERMINET_CUBLAS_CHECK(cublasDscal(ctx.cublas(), static_cast<int>(n), &alpha, d_x, 1));
}

template <>
float dot_to_host<float>(CudaContext& ctx, std::size_t n, const float* d_x, const float* d_y) {
  if (n == 0) return 0.0f;
  float res = 0.0f;
  FERMINET_CUBLAS_CHECK(cublasSdot(ctx.cublas(), static_cast<int>(n), d_x, 1, d_y, 1, &res));
  ctx.synchronize();
  return res;
}

template <>
double dot_to_host<double>(CudaContext& ctx, std::size_t n, const double* d_x, const double* d_y) {
  if (n == 0) return 0.0;
  double res = 0.0;
  FERMINET_CUBLAS_CHECK(cublasDdot(ctx.cublas(), static_cast<int>(n), d_x, 1, d_y, 1, &res));
  ctx.synchronize();
  return res;
}

template <>
void gemv<float>(CudaContext& ctx,
                 Transpose trans,
                 std::size_t rows,
                 std::size_t cols,
                 float alpha,
                 const float* d_A,
                 std::size_t lda,
                 const float* d_x,
                 float beta,
                 float* d_y) {
  if (rows == 0 || cols == 0) return;
  // Row-major `A` (`rows x cols`) is col-major `A^T` (`cols x rows`):
  //   `trans == kNoTrans` (`A * x`)   -> col-major `CUBLAS_OP_T` on `cols x rows`!
  //   `trans == kTrans`   (`A^T * x`) -> col-major `CUBLAS_OP_N` on `cols x rows`!
  const cublasOperation_t op = (trans == Transpose::kNoTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
  FERMINET_CUBLAS_CHECK(cublasSgemv(ctx.cublas(), op, static_cast<int>(cols),
                                    static_cast<int>(rows), &alpha, d_A, static_cast<int>(lda), d_x,
                                    1, &beta, d_y, 1));
}

template <>
void gemv<double>(CudaContext& ctx,
                  Transpose trans,
                  std::size_t rows,
                  std::size_t cols,
                  double alpha,
                  const double* d_A,
                  std::size_t lda,
                  const double* d_x,
                  double beta,
                  double* d_y) {
  if (rows == 0 || cols == 0) return;
  const cublasOperation_t op = (trans == Transpose::kNoTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
  FERMINET_CUBLAS_CHECK(cublasDgemv(ctx.cublas(), op, static_cast<int>(cols),
                                    static_cast<int>(rows), &alpha, d_A, static_cast<int>(lda), d_x,
                                    1, &beta, d_y, 1));
}

// -----------------------------------------------------------------------------
// Level 3: Row-Major GEMM, Strided-Batched GEMM, SYRK
// -----------------------------------------------------------------------------

template <>
void gemm<float>(CudaContext& ctx,
                 Transpose trans_a,
                 Transpose trans_b,
                 std::size_t M,
                 std::size_t N,
                 std::size_t K,
                 float alpha,
                 const float* d_A,
                 std::size_t lda,
                 const float* d_B,
                 std::size_t ldb,
                 float beta,
                 float* d_C,
                 std::size_t ldc) {
  if (M == 0 || N == 0) return;
  if (K == 0) {
    const std::size_t blocks = (M * N + 255) / 256;
    scale_2d_kernel<float><<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(
        d_C, M, N, ldc, beta);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  // A100 wide linear-layer gradients and 256-channel KFAC covariance blocks.
  if (ctx.props().major == 8 && ctx.props().minor == 0 &&
      ctx.matmul_precision() != MatmulPrecision::kTensorTf32 && alpha != 0.0f &&
      trans_a == Transpose::kTrans && trans_b == Transpose::kNoTrans &&
      M == kSplitGemmWidth && N == kSplitGemmWidth && K >= 8192 && K <= 16384) {
    constexpr std::size_t slice = 256;
    const std::size_t batches = K / slice;
    const std::size_t tail = K % slice;
    const std::size_t count = batches + (tail != 0);
    DeviceArenaScope scope(ctx.arena());
    float* parts = ctx.arena().alloc<float>(count * M * N);
    const float one = 1.0f, zero = 0.0f;
    FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(
        ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, N, M, slice, &one, d_B, ldb, slice * ldb,
        d_A, lda, slice * lda, &zero, parts, N, M * N, batches));
    if (tail != 0) {
      const std::size_t first = batches * slice;
      gemm<float>(ctx, trans_a, trans_b, M, N, tail, 1.0f,
                  d_A + first * lda, lda, d_B + first * ldb, ldb, 0.0f, parts + batches * M * N, N);
    }
    finish_split_gemm<<<M * N / 256, 256, 0, ctx.stream()>>>(parts, count, alpha, beta, d_C, ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  // Row-major C = opA(A) * opB(B)  <=>  Col-major C^T = opB(B)^T * opA(A)^T:
  FERMINET_CUBLAS_CHECK(cublasSgemm(ctx.cublas(), to_cublas_op(trans_b), to_cublas_op(trans_a),
                                    static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                                    &alpha, d_B, static_cast<int>(ldb), d_A, static_cast<int>(lda),
                                    &beta, d_C, static_cast<int>(ldc)));
}

template <>
void gemm<double>(CudaContext& ctx,
                  Transpose trans_a,
                  Transpose trans_b,
                  std::size_t M,
                  std::size_t N,
                  std::size_t K,
                  double alpha,
                  const double* d_A,
                  std::size_t lda,
                  const double* d_B,
                  std::size_t ldb,
                  double beta,
                  double* d_C,
                  std::size_t ldc) {
  if (M == 0 || N == 0) return;
  if (K == 0) {
    const std::size_t blocks = (M * N + 255) / 256;
    scale_2d_kernel<double><<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(
        d_C, M, N, ldc, beta);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  FERMINET_CUBLAS_CHECK(cublasDgemm(ctx.cublas(), to_cublas_op(trans_b), to_cublas_op(trans_a),
                                    static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                                    &alpha, d_B, static_cast<int>(ldb), d_A, static_cast<int>(lda),
                                    &beta, d_C, static_cast<int>(ldc)));
}

template <>
void gemm_strided_batched<float>(CudaContext& ctx,
                                 Transpose trans_a,
                                 Transpose trans_b,
                                 std::size_t M,
                                 std::size_t N,
                                 std::size_t K,
                                 float alpha,
                                 const float* d_A,
                                 std::size_t lda,
                                 long long stride_a,
                                 const float* d_B,
                                 std::size_t ldb,
                                 long long stride_b,
                                 float beta,
                                 float* d_C,
                                 std::size_t ldc,
                                 long long stride_c,
                                 std::size_t batch_count) {
  if (M == 0 || N == 0 || batch_count == 0) return;
  if (K == 0) {
    const unsigned int blocks = static_cast<unsigned int>((M * N + 255) / 256);
    for (std::size_t b0 = 0; b0 < batch_count; b0 += 65535) {
      const std::size_t bc = std::min<std::size_t>(65535, batch_count - b0);
      scale_2d_strided_kernel<float>
          <<<dim3(blocks, static_cast<unsigned int>(bc)), 256, 0, ctx.stream()>>>(
              d_C + static_cast<std::ptrdiff_t>(b0) * stride_c, M, N, ldc, stride_c, bc, beta);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }
  FERMINET_CUBLAS_CHECK(cublasSgemmStridedBatched(
      ctx.cublas(), to_cublas_op(trans_b), to_cublas_op(trans_a), static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &alpha, d_B, static_cast<int>(ldb), stride_b, d_A,
      static_cast<int>(lda), stride_a, &beta, d_C, static_cast<int>(ldc), stride_c,
      static_cast<int>(batch_count)));
}

template <>
void gemm_strided_batched<double>(CudaContext& ctx,
                                  Transpose trans_a,
                                  Transpose trans_b,
                                  std::size_t M,
                                  std::size_t N,
                                  std::size_t K,
                                  double alpha,
                                  const double* d_A,
                                  std::size_t lda,
                                  long long stride_a,
                                  const double* d_B,
                                  std::size_t ldb,
                                  long long stride_b,
                                  double beta,
                                  double* d_C,
                                  std::size_t ldc,
                                  long long stride_c,
                                  std::size_t batch_count) {
  if (M == 0 || N == 0 || batch_count == 0) return;
  if (K == 0) {
    const unsigned int blocks = static_cast<unsigned int>((M * N + 255) / 256);
    for (std::size_t b0 = 0; b0 < batch_count; b0 += 65535) {
      const std::size_t bc = std::min<std::size_t>(65535, batch_count - b0);
      scale_2d_strided_kernel<double>
          <<<dim3(blocks, static_cast<unsigned int>(bc)), 256, 0, ctx.stream()>>>(
              d_C + static_cast<std::ptrdiff_t>(b0) * stride_c, M, N, ldc, stride_c, bc, beta);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }
  FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(
      ctx.cublas(), to_cublas_op(trans_b), to_cublas_op(trans_a), static_cast<int>(N),
      static_cast<int>(M), static_cast<int>(K), &alpha, d_B, static_cast<int>(ldb), stride_b, d_A,
      static_cast<int>(lda), stride_a, &beta, d_C, static_cast<int>(ldc), stride_c,
      static_cast<int>(batch_count)));
}

template <>
void syrk<float>(CudaContext& ctx,
                 Transpose trans,
                 std::size_t N,
                 std::size_t K,
                 float alpha,
                 const float* d_A,
                 std::size_t lda,
                 float beta,
                 float* d_C,
                 std::size_t ldc) {
  if (N == 0) return;
  // Row-major `A` is col-major `A^T`:
  //   row-major `A * A^T`   (`trans == kNoTrans`, A is N x K) -> col-major `CUBLAS_OP_T` on K x N
  //   row-major `A^T * A`   (`trans == kTrans`,   A is K x N) -> col-major `CUBLAS_OP_N` on N x K
  // Using `CUBLAS_FILL_MODE_UPPER` in col-major writes `r >= c` (lower triangle) in row-major!
  const cublasOperation_t op = (trans == Transpose::kNoTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
  FERMINET_CUBLAS_CHECK(cublasSsyrk(ctx.cublas(), CUBLAS_FILL_MODE_UPPER, op, static_cast<int>(N),
                                    static_cast<int>(K), &alpha, d_A, static_cast<int>(lda), &beta,
                                    d_C, static_cast<int>(ldc)));
  if (N > 128) {
    const unsigned int ntiles = static_cast<unsigned int>((N + 31) / 32);
    mirror_lower_to_upper_tiled_kernel<float>
        <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(d_C, N, ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    const std::size_t blocks = (N * N + 255) / 256;
    mirror_lower_to_upper_rowmajor_kernel<float>
        <<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(d_C, N, ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <>
void syrk<double>(CudaContext& ctx,
                  Transpose trans,
                  std::size_t N,
                  std::size_t K,
                  double alpha,
                  const double* d_A,
                  std::size_t lda,
                  double beta,
                  double* d_C,
                  std::size_t ldc) {
  if (N == 0) return;
  const cublasOperation_t op = (trans == Transpose::kNoTrans) ? CUBLAS_OP_T : CUBLAS_OP_N;
  FERMINET_CUBLAS_CHECK(cublasDsyrk(ctx.cublas(), CUBLAS_FILL_MODE_UPPER, op, static_cast<int>(N),
                                    static_cast<int>(K), &alpha, d_A, static_cast<int>(lda), &beta,
                                    d_C, static_cast<int>(ldc)));
  if (N > 128) {
    const unsigned int ntiles = static_cast<unsigned int>((N + 31) / 32);
    mirror_lower_to_upper_tiled_kernel<double>
        <<<dim3(ntiles, ntiles), dim3(32, 8), 0, ctx.stream()>>>(d_C, N, ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    const std::size_t blocks = (N * N + 255) / 256;
    mirror_lower_to_upper_rowmajor_kernel<double>
        <<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(d_C, N, ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// -----------------------------------------------------------------------------
// Cholesky Solve & Symmetric Eigensolve (`cusolverDn`)
// -----------------------------------------------------------------------------

template <typename T>
static int cholesky_solve_impl(CudaContext& ctx,
                               ConstDeviceMatrixView<T> G,
                               ConstDeviceMatrixView<T> B,
                               DeviceMatrixView<T> X,
                               T damping) {
  assert(G.rows() == G.cols());
  const std::size_t N = G.rows();
  const std::size_t K = B.cols();
  assert(B.rows() == N && X.rows() == N && X.cols() == K);
  if (N == 0 || K == 0) return 0;

  DeviceArenaScope scope(ctx.arena());
  T* d_G = ctx.arena().alloc<T>(N * N);
  int* d_info = ctx.arena().alloc<int>(1);

  {
    const std::size_t blocks = (N * N + 255) / 256;
    copy_matrix_add_damping_kernel<T><<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(
        G.data(), G.ld(), d_G, N, N, N, damping);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (B.data() != X.data() || B.ld() != X.ld()) {
    const std::size_t blocks = (N * K + 255) / 256;
    copy_matrix_add_damping_kernel<T><<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(
        B.data(), B.ld(), X.data(), X.ld(), N, K, T(0));
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const int n = static_cast<int>(N);
  int lwork = 0;
  if constexpr (std::is_same_v<T, float>) {
    FERMINET_CUSOLVER_CHECK(
        cusolverDnSpotrf_bufferSize(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, n, d_G, n, &lwork));
    float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(
        cusolverDnSpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, n, d_G, n, d_work, lwork, d_info));
  } else {
    FERMINET_CUSOLVER_CHECK(
        cusolverDnDpotrf_bufferSize(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, n, d_G, n, &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(
        cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, n, d_G, n, d_work, lwork, d_info));
  }

  int h_info = 0;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if (h_info != 0) return h_info;

  if (K == 1 && X.is_contiguous()) {
    if constexpr (std::is_same_v<T, float>) {
      FERMINET_CUSOLVER_CHECK(cusolverDnSpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, n, 1, d_G, n,
                                               X.data(), n, d_info));
    } else {
      FERMINET_CUSOLVER_CHECK(cusolverDnDpotrs(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, n, 1, d_G, n,
                                               X.data(), n, d_info));
    }
    return 0;
  }

  // `d_G` has col-major upper `U` (`G = U^T U`), which is row-major lower `L = U^T` (`G = L L^T`).
  // Row-major `L * Y = B`  <=>  Col-major `Y^T * L^T = B^T` (`Y_col * U = B_col`, `SIDE_RIGHT`, `UPPER`, `OP_N`)!
  // Row-major `L^T * X = Y` <=> Col-major `X^T * L = Y^T`   (`X_col * U^T = Y_col`, `SIDE_RIGHT`, `UPPER`, `OP_T`)!
  const T one = T(1);
  const int k_int = static_cast<int>(K);
  const int ldx = static_cast<int>(X.ld());
  if constexpr (std::is_same_v<T, float>) {
    FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, k_int, n, &one, d_G, n,
                                      X.data(), ldx));
    FERMINET_CUBLAS_CHECK(cublasStrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, k_int, n, &one, d_G, n,
                                      X.data(), ldx));
  } else {
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, k_int, n, &one, d_G, n,
                                      X.data(), ldx));
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
                                      CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, k_int, n, &one, d_G, n,
                                      X.data(), ldx));
  }
  return 0;
}

template <>
int cholesky_solve_device<float>(CudaContext& ctx,
                                 ConstDeviceMatrixView<float> G,
                                 ConstDeviceMatrixView<float> B,
                                 DeviceMatrixView<float> X,
                                 float damping) {
  return cholesky_solve_impl<float>(ctx, G, B, X, damping);
}

template <>
int cholesky_solve_device<double>(CudaContext& ctx,
                                  ConstDeviceMatrixView<double> G,
                                  ConstDeviceMatrixView<double> B,
                                  DeviceMatrixView<double> X,
                                  double damping) {
  return cholesky_solve_impl<double>(ctx, G, B, X, damping);
}

template <typename T>
static int syevd_impl(CudaContext& ctx,
                      ConstDeviceMatrixView<T> A,
                      T* d_eigvals,
                      DeviceMatrixView<T> eigvecs) {
  assert(A.rows() == A.cols());
  const std::size_t N = A.rows();
  assert(eigvecs.rows() == N && eigvecs.cols() == N);
  if (N == 0) return 0;

  DeviceArenaScope scope(ctx.arena());
  T* d_buf = ctx.arena().alloc<T>(N * N);
  int* d_info = ctx.arena().alloc<int>(1);

  {
    const std::size_t blocks = (N * N + 255) / 256;
    copy_matrix_add_damping_kernel<T><<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(
        A.data(), A.ld(), d_buf, N, N, N, T(0));
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const int n = static_cast<int>(N);
  int lwork = 0;
  if constexpr (std::is_same_v<T, float>) {
    FERMINET_CUSOLVER_CHECK(cusolverDnSsyevd_bufferSize(
        ctx.cusolver(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, d_buf, n, d_eigvals,
        &lwork));
    float* d_work = ctx.arena().alloc<float>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnSsyevd(ctx.cusolver(), CUSOLVER_EIG_MODE_VECTOR,
                                             CUBLAS_FILL_MODE_UPPER, n, d_buf, n, d_eigvals, d_work,
                                             lwork, d_info));
  } else {
    FERMINET_CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
        ctx.cusolver(), CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_UPPER, n, d_buf, n, d_eigvals,
        &lwork));
    double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
    FERMINET_CUSOLVER_CHECK(cusolverDnDsyevd(ctx.cusolver(), CUSOLVER_EIG_MODE_VECTOR,
                                             CUBLAS_FILL_MODE_UPPER, n, d_buf, n, d_eigvals, d_work,
                                             lwork, d_info));
  }

  int h_info = 0;
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if (h_info != 0) return h_info;

  const std::size_t blocks = (N * N + 255) / 256;
  transpose_square_kernel<T>
      <<<static_cast<unsigned int>(blocks), 256, 0, ctx.stream()>>>(d_buf, eigvecs.data(), N,
                                                                    eigvecs.ld());
  FERMINET_CUDA_LAUNCH_CHECK();
  return 0;
}

template <>
int syevd_device<float>(CudaContext& ctx,
                        ConstDeviceMatrixView<float> A,
                        float* d_eigvals,
                        DeviceMatrixView<float> eigvecs) {
  return syevd_impl<float>(ctx, A, d_eigvals, eigvecs);
}

template <>
int syevd_device<double>(CudaContext& ctx,
                         ConstDeviceMatrixView<double> A,
                         double* d_eigvals,
                         DeviceMatrixView<double> eigvecs) {
  return syevd_impl<double>(ctx, A, d_eigvals, eigvecs);
}

}  // namespace ferminet::cuda::blas
