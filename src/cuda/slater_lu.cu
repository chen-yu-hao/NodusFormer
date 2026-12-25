#include "slater_lu.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ferminet::cuda::slater_lu {

namespace {

template <typename T, int kMaxN, int kWarpsPerBlock, bool TransposeOut, MinPivotPolicy PivotPolicy>
__global__ void warp_slogdet_inv_kernel(std::size_t batch_mats,
                                        int N,
                                        const T* __restrict__ A_batch,
                                        double min_pivot,
                                        double* __restrict__ signs_out,
                                        double* __restrict__ logabs_out,
                                        T* __restrict__ inv_batch_out) {
  __shared__ double smem_A[kWarpsPerBlock][kMaxN * kMaxN];
  __shared__ double smem_inv[kWarpsPerBlock][kMaxN * kMaxN];
  __shared__ double smem_fac[kWarpsPerBlock][32];

  const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
  if (m >= batch_mats)
    return;

  const std::size_t nn = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  double* s_A = smem_A[warp_in_block];
  const T* A_src = A_batch + m * nn;
  for (int idx = lane; idx < static_cast<int>(nn); idx += 32) {
    s_A[idx] = static_cast<double>(A_src[idx]);
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;
  T* inv_dst = (inv_batch_out != nullptr) ? (inv_batch_out + m * nn) : nullptr;
  warp_slogdet_and_inv_dev<T, TransposeOut, PivotPolicy>(N, lane, s_A, smem_inv[warp_in_block], smem_fac[warp_in_block],
                                                         min_pivot, sign, logabs, singular, inv_dst);

  if (lane == 0) {
    if (signs_out != nullptr)
      signs_out[m] = sign;
    if (logabs_out != nullptr)
      logabs_out[m] = logabs;
  }
}

template <typename T, bool TransposeOut, MinPivotPolicy PivotPolicy>
__global__ void block_slogdet_inv_smem_kernel(std::size_t batch_mats,
                                              int N,
                                              const T* __restrict__ A_batch,
                                              double min_pivot,
                                              double* __restrict__ signs_out,
                                              double* __restrict__ logabs_out,
                                              T* __restrict__ inv_batch_out) {
  extern __shared__ double smem[];
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= batch_mats)
    return;

  const std::size_t nn = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  double* w_A = smem;
  double* w_inv = w_A + nn;
  double* w_fac = w_inv + nn;

  __shared__ double smem_red[256];
  __shared__ int smem_idx[256];

  const T* A_src = A_batch + m * nn;
  for (std::size_t idx = threadIdx.x; idx < nn; idx += blockDim.x) {
    w_A[idx] = static_cast<double>(A_src[idx]);
  }
  __syncthreads();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;
  T* inv_dst = (inv_batch_out != nullptr) ? (inv_batch_out + m * nn) : nullptr;
  block_slogdet_and_inv_dev<T, TransposeOut, PivotPolicy>(N, w_A, w_inv, w_fac, smem_red, smem_idx, min_pivot, sign,
                                                          logabs, singular, inv_dst);

  if (threadIdx.x == 0) {
    if (signs_out != nullptr)
      signs_out[m] = sign;
    if (logabs_out != nullptr)
      logabs_out[m] = logabs;
  }
}

template <typename T, bool TransposeOut, MinPivotPolicy PivotPolicy>
__global__ void block_slogdet_inv_global_kernel(std::size_t batch_mats,
                                                int N,
                                                const T* __restrict__ A_batch,
                                                double* __restrict__ work_buf,
                                                double min_pivot,
                                                double* __restrict__ signs_out,
                                                double* __restrict__ logabs_out,
                                                T* __restrict__ inv_batch_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= batch_mats)
    return;

  const std::size_t nn = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  const std::size_t stride = 2ULL * nn + static_cast<std::size_t>(N);
  double* w_A = work_buf + m * stride;
  double* w_inv = w_A + nn;
  double* w_fac = w_inv + nn;

  __shared__ double smem_red[256];
  __shared__ int smem_idx[256];

  const T* A_src = A_batch + m * nn;
  for (std::size_t idx = threadIdx.x; idx < nn; idx += blockDim.x) {
    w_A[idx] = static_cast<double>(A_src[idx]);
  }
  __syncthreads();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;
  T* inv_dst = (inv_batch_out != nullptr) ? (inv_batch_out + m * nn) : nullptr;
  block_slogdet_and_inv_dev<T, TransposeOut, PivotPolicy>(N, w_A, w_inv, w_fac, smem_red, smem_idx, min_pivot, sign,
                                                          logabs, singular, inv_dst);

  if (threadIdx.x == 0) {
    if (signs_out != nullptr)
      signs_out[m] = sign;
    if (logabs_out != nullptr)
      logabs_out[m] = logabs;
  }
}

template <typename T>
__global__ void setup_lu_ptrs_kernel(std::size_t batch_mats,
                                     std::size_t nn,
                                     T* lu_base,
                                     T* inv_base,
                                     T** lu_ptrs,
                                     T** inv_ptrs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= batch_mats)
    return;
  lu_ptrs[m] = lu_base + m * nn;
  if (inv_ptrs != nullptr && inv_base != nullptr) {
    inv_ptrs[m] = inv_base + m * nn;
  }
}

template <typename T>
__global__ void extract_slogdet_from_getrf_kernel(std::size_t batch_mats,
                                                  int N,
                                                  const T* __restrict__ lu_batch,
                                                  const int* __restrict__ pivots,
                                                  const int* __restrict__ infos,
                                                  double* __restrict__ signs_out,
                                                  double* __restrict__ logabs_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= batch_mats)
    return;

  const std::size_t nn = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  const T* lu = lu_batch + m * nn;
  const int* piv = pivots + m * static_cast<std::size_t>(N);
  if (infos[m] != 0) {
    if (signs_out != nullptr)
      signs_out[m] = 0.0;
    if (logabs_out != nullptr)
      logabs_out[m] = -INFINITY;
    return;
  }

  double sign = 1.0;
  double logabs = 0.0;
  for (int i = 0; i < N; ++i) {
    if (piv[i] != i + 1)
      sign = -sign;
    const double d = static_cast<double>(lu[static_cast<std::size_t>(i) * N + i]);
    if (!(fabs(d) > 0.0) || !isfinite(d)) {
      if (signs_out != nullptr)
        signs_out[m] = 0.0;
      if (logabs_out != nullptr)
        logabs_out[m] = -INFINITY;
      return;
    }
    if (d < 0.0)
      sign = -sign;
    logabs += log(fabs(d));
  }
  if (signs_out != nullptr)
    signs_out[m] = sign;
  if (logabs_out != nullptr)
    logabs_out[m] = logabs;
}

template <typename T>
__global__ void transpose_or_zero_singular_kernel(std::size_t batch_mats,
                                                  int N,
                                                  const int* __restrict__ infos,
                                                  const T* __restrict__ src,
                                                  T* __restrict__ dst,
                                                  bool transpose) {
  const std::size_t nn = static_cast<std::size_t>(N) * static_cast<std::size_t>(N);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= batch_mats * nn)
    return;
  const std::size_t m = idx / nn;
  if (infos[m] != 0) {
    dst[idx] = T(0);
    return;
  }
  if (!transpose)
    return;
  const std::size_t rem = idx - m * nn;
  const int r = static_cast<int>(rem / static_cast<std::size_t>(N));
  const int c = static_cast<int>(rem % static_cast<std::size_t>(N));
  dst[m * nn + static_cast<std::size_t>(c) * N + r] = src[idx];
}

template <typename T, bool TransposeOut, MinPivotPolicy PivotPolicy>
void dispatch_small_or_block(CudaContext& ctx,
                             std::size_t batch_mats,
                             std::size_t N,
                             const T* d_A,
                             double* d_signs_out,
                             double* d_logabs_out,
                             T* d_A_inv_out,
                             double min_pivot) {
  const int n_int = static_cast<int>(N);
  if (N <= 8) {
    const unsigned int blocks = static_cast<unsigned int>((batch_mats + 3) / 4);
    warp_slogdet_inv_kernel<T, 8, 4, TransposeOut, PivotPolicy>
        <<<blocks, 128, 0, ctx.stream()>>>(batch_mats, n_int, d_A, min_pivot, d_signs_out, d_logabs_out, d_A_inv_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (N <= 16) {
    const unsigned int blocks = static_cast<unsigned int>((batch_mats + 3) / 4);
    warp_slogdet_inv_kernel<T, 16, 4, TransposeOut, PivotPolicy>
        <<<blocks, 128, 0, ctx.stream()>>>(batch_mats, n_int, d_A, min_pivot, d_signs_out, d_logabs_out, d_A_inv_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }
  if (N <= 32) {
    const unsigned int blocks = static_cast<unsigned int>(batch_mats);
    warp_slogdet_inv_kernel<T, 32, 1, TransposeOut, PivotPolicy>
        <<<blocks, 32, 0, ctx.stream()>>>(batch_mats, n_int, d_A, min_pivot, d_signs_out, d_logabs_out, d_A_inv_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  const std::size_t smem_bytes = (2ULL * N * N + N) * sizeof(double);
  if (N <= 64 && configure_kernel_smem(ctx, block_slogdet_inv_smem_kernel<T, TransposeOut, PivotPolicy>, smem_bytes)) {
    block_slogdet_inv_smem_kernel<T, TransposeOut, PivotPolicy>
        <<<static_cast<unsigned int>(batch_mats), 256, smem_bytes, ctx.stream()>>>(
            batch_mats, n_int, d_A, min_pivot, d_signs_out, d_logabs_out, d_A_inv_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  // Fallback for large N when clamping or non-cuBLAS path is needed:
  DeviceArenaScope scope(ctx.arena());
  const std::size_t stride = 2ULL * N * N + N;
  double* d_work = ctx.arena().alloc<double>(batch_mats * stride);
  block_slogdet_inv_global_kernel<T, TransposeOut, PivotPolicy>
      <<<static_cast<unsigned int>(batch_mats), 256, 0, ctx.stream()>>>(batch_mats, n_int, d_A, d_work, min_pivot,
                                                                        d_signs_out, d_logabs_out, d_A_inv_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

}  // namespace

template <typename T>
void slogdet_and_inv_batched(CudaContext& ctx,
                             std::size_t batch_mats,
                             std::size_t N,
                             const T* d_A,
                             double* d_signs_out,
                             double* d_logabs_out,
                             T* d_A_inv_out,
                             bool transpose_out,
                             double min_pivot) {
  if (batch_mats == 0)
    return;
  if (N == 0) {
    throw std::invalid_argument("slater_lu::slogdet_and_inv_batched requires N >= 1");
  }
  ctx.bind_device();

  if (min_pivot > 0.0) {
    if (transpose_out) {
      dispatch_small_or_block<T, true, MinPivotPolicy::kClampFloor>(ctx, batch_mats, N, d_A, d_signs_out, d_logabs_out,
                                                                    d_A_inv_out, min_pivot);
    } else {
      dispatch_small_or_block<T, false, MinPivotPolicy::kClampFloor>(ctx, batch_mats, N, d_A, d_signs_out, d_logabs_out,
                                                                     d_A_inv_out, min_pivot);
    }
    return;
  }

  if (N <= 64) {
    if (transpose_out) {
      dispatch_small_or_block<T, true, MinPivotPolicy::kStrictZero>(ctx, batch_mats, N, d_A, d_signs_out, d_logabs_out,
                                                                    d_A_inv_out, 0.0);
    } else {
      dispatch_small_or_block<T, false, MinPivotPolicy::kStrictZero>(ctx, batch_mats, N, d_A, d_signs_out, d_logabs_out,
                                                                     d_A_inv_out, 0.0);
    }
    return;
  }

  // Large N > 64: cuBLAS batched LU + batched inversion (with row-major transpose if requested).
  DeviceArenaScope scope(ctx.arena());
  const std::size_t nn = N * N;
  T* d_lu = ctx.arena().alloc<T>(batch_mats * nn);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_lu, d_A, batch_mats * nn * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));

  T** d_lu_ptrs = ctx.arena().alloc<T*>(batch_mats);
  int* d_pivots = ctx.arena().alloc<int>(batch_mats * N);
  int* d_infos = ctx.arena().alloc<int>(batch_mats);

  T* d_inv_tmp = nullptr;
  T** d_inv_ptrs = nullptr;
  if (d_A_inv_out != nullptr) {
    d_inv_tmp = transpose_out ? ctx.arena().alloc<T>(batch_mats * nn) : d_A_inv_out;
    d_inv_ptrs = ctx.arena().alloc<T*>(batch_mats);
  }

  const unsigned int ptr_blocks = static_cast<unsigned int>((batch_mats + 255) / 256);
  setup_lu_ptrs_kernel<T><<<ptr_blocks, 256, 0, ctx.stream()>>>(batch_mats, nn, d_lu, d_inv_tmp, d_lu_ptrs, d_inv_ptrs);
  FERMINET_CUDA_LAUNCH_CHECK();

  cublas_getrf_batched(ctx, static_cast<int>(N), d_lu_ptrs, static_cast<int>(N), d_pivots, d_infos,
                       static_cast<int>(batch_mats));

  if (d_signs_out != nullptr || d_logabs_out != nullptr) {
    extract_slogdet_from_getrf_kernel<T><<<ptr_blocks, 256, 0, ctx.stream()>>>(
        batch_mats, static_cast<int>(N), d_lu, d_pivots, d_infos, d_signs_out, d_logabs_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  if (d_A_inv_out != nullptr) {
    cublas_getri_batched(ctx, static_cast<int>(N), d_lu_ptrs, static_cast<int>(N), d_pivots, d_inv_ptrs,
                         static_cast<int>(N), d_infos, static_cast<int>(batch_mats));
    const unsigned int t_blocks = static_cast<unsigned int>((batch_mats * nn + 255) / 256);
    transpose_or_zero_singular_kernel<T><<<t_blocks, 256, 0, ctx.stream()>>>(batch_mats, static_cast<int>(N), d_infos,
                                                                             d_inv_tmp, d_A_inv_out, transpose_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template void slogdet_and_inv_batched<float>(CudaContext&,
                                             std::size_t,
                                             std::size_t,
                                             const float*,
                                             double*,
                                             double*,
                                             float*,
                                             bool,
                                             double);
template void slogdet_and_inv_batched<double>(CudaContext&,
                                              std::size_t,
                                              std::size_t,
                                              const double*,
                                              double*,
                                              double*,
                                              double*,
                                              bool,
                                              double);

}  // namespace ferminet::cuda::slater_lu
