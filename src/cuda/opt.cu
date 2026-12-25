#include "opt_common.cuh"

namespace ferminet::cuda::opt {

#define FERMINET_OPT_DEFINE_ROBUST_KERNELS
#include "opt_robust_adaptive.cuh"
#undef FERMINET_OPT_DEFINE_ROBUST_KERNELS

namespace {
__global__ void reduce_finalize_f64_kernel(const double* partials,
                                           std::size_t num_blocks,
                                           std::size_t num_metrics,
                                           double* out_metrics) {
  __shared__ double smem[8];
  for (std::size_t m = 0; m < num_metrics; ++m) {
    double acc = 0.0;
    for (std::size_t b = threadIdx.x; b < num_blocks; b += blockDim.x) {
      acc += partials[m * num_blocks + b];
    }
    const double sum_m = block_sum_f64(acc, smem);
    if (threadIdx.x == 0) {
      out_metrics[m] = sum_m;
    }
    __syncthreads();
  }
}
__global__ void set_scaled_identity_f64_kernel(double* M, std::size_t n, double diag_val) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n)
    return;
  M[idx] = ((idx / n) == (idx % n)) ? diag_val : 0.0;
}

/// Check cuSolver `d_info == 0`, lower-triangle finiteness (`r >= c` in row-major), and `L(i, i) >= min_pivot`.
__global__ void check_chol_lower_f64_kernel(const double* chol_lower,
                                            std::size_t n,
                                            double min_pivot,
                                            const int* d_cusolver_info,
                                            int* d_ok_out) {
  __shared__ int s_bad;
  if (threadIdx.x == 0) {
    s_bad = (*d_cusolver_info != 0) ? 1 : 0;
  }
  __syncthreads();
  if (s_bad != 0) {
    if (threadIdx.x == 0)
      *d_ok_out = 0;
    return;
  }

  const std::size_t tot = n * n;
  for (std::size_t idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const std::size_t r = idx / n;
    const std::size_t c = idx % n;
    if (r >= c) {
      const double v = chol_lower[idx];
      if (!isfinite(v) || (r == c && v < min_pivot)) {
        s_bad = 1;
        break;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *d_ok_out = (s_bad == 0) ? 1 : 0;
  }
}
__global__ void scale_eigvecs_inv_f64_kernel(const double* V,
                                             const double* eigs,
                                             double* V_scaled,
                                             std::size_t n,
                                             double scale_out,
                                             double min_eig_clamp,
                                             double add_damping) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n * n)
    return;
  const std::size_t c = idx % n;
  const double clamped = fmax(eigs[c], min_eig_clamp);
  const double inv_e = scale_out / fmax(clamped + add_damping, 1.0e-30);
  V_scaled[idx] = V[idx] * inv_e;
}
}  // namespace

void launch_reduce_finalize_f64(CudaContext& ctx,
                                const double* d_partials,
                                std::size_t num_blocks,
                                std::size_t num_metrics,
                                double* d_out_metrics) {
  reduce_finalize_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_partials, num_blocks, num_metrics, d_out_metrics);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_check_chol_lower_f64(CudaContext& ctx,
                                 const double* d_chol_lower,
                                 std::size_t n,
                                 double min_pivot,
                                 const int* d_cusolver_info,
                                 int* d_ok_out) {
  check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_chol_lower, n, min_pivot, d_cusolver_info,
                                                                     d_ok_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_scale_eigvecs_inv_f64(CudaContext& ctx,
                                  const double* d_V,
                                  const double* d_eigs,
                                  double* d_V_scaled,
                                  std::size_t n,
                                  double scale_out,
                                  double min_eig_clamp,
                                  double add_damping) {
  if (n == 0)
    return;
  const unsigned int blk = static_cast<unsigned int>((n * n + kBlockThreads - 1) / kBlockThreads);
  scale_eigvecs_inv_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(d_V, d_eigs, d_V_scaled, n, scale_out,
                                                                        min_eig_clamp, add_damping);
  FERMINET_CUDA_LAUNCH_CHECK();
}
template <typename T>
void invert_psd_scaled_fp64_on_gpu(CudaContext& ctx,
                                   const double* d_M_f64,
                                   std::size_t n,
                                   double scale_out,
                                   DeviceBuffer<T>& d_inv_out,
                                   DeviceBuffer<int>& d_info_buf) {
  d_inv_out.resize(n * n, false, ctx.stream());
  if (n == 0)
    return;
  if (d_info_buf.size() < 2)
    d_info_buf.resize(2, false, ctx.stream());

  DeviceArenaScope scope(ctx.arena());
  if (n == 1) {
    double h_m = 0.0;
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_m, d_M_f64, sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    T* stg = ctx.staging_ptr<T>(1);
    stg[0] = static_cast<T>(scale_out / std::max(h_m, 1.0e-30));
    d_inv_out.upload(stg, 1, ctx.stream());
    ctx.synchronize();
    return;
  }

  double* d_chol = ctx.arena().alloc<double>(n * n);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_chol, d_M_f64, n * n * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));

  const int ni = static_cast<int>(n);
  int lwork = 0;
  FERMINET_CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol, ni, &lwork));
  double* d_work = ctx.arena().alloc<double>(static_cast<std::size_t>(std::max(lwork, 1)));
  FERMINET_CUSOLVER_CHECK(
      cusolverDnDpotrf(ctx.cusolver(), CUBLAS_FILL_MODE_UPPER, ni, d_chol, ni, d_work, lwork, d_info_buf.data()));

  check_chol_lower_f64_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_chol, n, 1.0e-30, d_info_buf.data(),
                                                                     d_info_buf.data() + 1);
  FERMINET_CUDA_LAUNCH_CHECK();
  int h_ok = 0;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(&h_ok, d_info_buf.data() + 1, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  double* d_X = ctx.arena().alloc<double>(n * n);
  const unsigned int blk = static_cast<unsigned int>((n * n + kBlockThreads - 1) / kBlockThreads);
  if (h_ok == 1) {
    set_scaled_identity_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(d_X, n, scale_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    const double one = 1.0;
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                      CUBLAS_DIAG_NON_UNIT, ni, ni, &one, d_chol, ni, d_X, ni));
    FERMINET_CUBLAS_CHECK(cublasDtrsm(ctx.cublas(), CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T,
                                      CUBLAS_DIAG_NON_UNIT, ni, ni, &one, d_chol, ni, d_X, ni));
    symmetrize_cast_f64_to_T_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(d_X, d_inv_out.data(), n);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  // Automatic PSD `syevd_device<double>` fallback:
  double* d_V = ctx.arena().alloc<double>(n * n);
  double* d_eigs = ctx.arena().alloc<double>(n);
  double* d_Vs = ctx.arena().alloc<double>(n * n);
  blas::syevd_device<double>(ctx, ConstDeviceMatrixView<double>(d_M_f64, n, n, n), d_eigs,
                             DeviceMatrixView<double>(d_V, n, n, n));
  scale_eigvecs_inv_f64_kernel<<<blk, kBlockThreads, 0, ctx.stream()>>>(d_V, d_eigs, d_Vs, n, scale_out, 1.0e-30, 0.0);
  FERMINET_CUDA_LAUNCH_CHECK();
  blas::gemm<double>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, n, n, n, 1.0, d_Vs, n, d_V, n, 0.0, d_X,
                     n);
  symmetrize_cast_f64_to_T_kernel<T><<<blk, kBlockThreads, 0, ctx.stream()>>>(d_X, d_inv_out.data(), n);
  FERMINET_CUDA_LAUNCH_CHECK();
}
__global__ void ozaki_quantize_rows_f64_kernel(const double* __restrict__ X,
                                               std::size_t rows,
                                               std::size_t K,
                                               std::size_t ldx,
                                               std::size_t rows_p,
                                               std::size_t K_p,
                                               std::int8_t* __restrict__ X_q,
                                               int* __restrict__ s_row) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= rows_p)
    return;
  const std::size_t slice_stride = rows_p * K_p;
  const std::size_t row_off = i * K_p;
  if (i >= rows) {
    for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
      for (int s = 0; s < ozaki::kOzakiS; ++s)
        X_q[static_cast<std::size_t>(s) * slice_stride + row_off + k] = 0;
    }
    return;
  }

  const double* row = X + i * ldx;
  double sum2 = 0.0;
  for (std::size_t k = threadIdx.x; k < K; k += blockDim.x) {
    const double v = row[k];
    sum2 = fma(v, v, sum2);
  }
  __shared__ double smem[8];
  __shared__ int s_sh;
  const double tot = block_sum_f64(sum2, smem);
  if (threadIdx.x == 0) {
    const double nrm = sqrt(tot);
    int sh = 0;
    if (!isfinite(tot) || !isfinite(nrm)) {
      sh = ozaki::kTcNonFiniteExp;
    } else if (nrm > 1.0e-250) {
      sh = ozaki::kOzakiBits - (ilogb(nrm) + 1);
    }
    s_sh = sh;
    s_row[i] = sh;
  }
  __syncthreads();
  const int sh = s_sh;
  const bool valid_row = (sh != ozaki::kTcNonFiniteExp);
  for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
    const std::int64_t q = (valid_row && k < K) ? llrint(ldexp(row[k], sh)) : 0LL;
    ozaki::oz_write_15_slices(q, row_off + k, slice_stride, X_q);
  }
}

__global__ void ozaki_quantize_cols_f64_kernel(const double* __restrict__ X,
                                               std::size_t K,
                                               std::size_t cols,
                                               std::size_t ldx,
                                               std::size_t K_p,
                                               std::size_t cols_p,
                                               std::int8_t* __restrict__ X_q,
                                               int* __restrict__ s_col) {
  __shared__ double s_partial[8][33];
  __shared__ int s_sh[32];
  __shared__ double s_tile[32][33];

  const std::size_t j0 = static_cast<std::size_t>(blockIdx.x) * 32u;
  const unsigned int tx = threadIdx.x;
  const unsigned int ty = threadIdx.y;
  const std::size_t j_col = j0 + tx;

  double sum2 = 0.0;
  if (j_col < cols) {
    for (std::size_t k = ty; k < K; k += 8u) {
      const double v = X[k * ldx + j_col];
      sum2 = fma(v, v, sum2);
    }
  }
  s_partial[ty][tx] = sum2;
  __syncthreads();
  if (ty == 0u) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w)
      tot += s_partial[w][tx];
    const double nrm = sqrt(tot);
    int sh = 0;
    if (!isfinite(tot) || !isfinite(nrm)) {
      sh = ozaki::kTcNonFiniteExp;
    } else if (nrm > 1.0e-250) {
      sh = ozaki::kOzakiBits - (ilogb(nrm) + 1);
    }
    s_sh[tx] = sh;
    if (j_col < cols)
      s_col[j_col] = sh;
  }
  __syncthreads();

  const std::size_t slice_stride = cols_p * K_p;
  for (std::size_t k0 = 0; k0 < K_p; k0 += 32u) {
#pragma unroll
    for (unsigned int y = 0; y < 32u; y += 8u) {
      const std::size_t k = k0 + ty + y;
      s_tile[ty + y][tx] = (k < K && j_col < cols) ? X[k * ldx + j_col] : 0.0;
    }
    __syncthreads();
    const std::size_t k_out = k0 + tx;
    if (k_out < K_p) {
#pragma unroll
      for (unsigned int y = 0; y < 32u; y += 8u) {
        const std::size_t j_out = j0 + ty + y;
        if (j_out < cols_p) {
          const int sh_j = s_sh[ty + y];
          const std::int64_t q = (j_out < cols && k_out < K && sh_j != ozaki::kTcNonFiniteExp)
                                     ? llrint(ldexp(s_tile[tx][ty + y], sh_j))
                                     : 0LL;
          ozaki::oz_write_15_slices(q, j_out * K_p + k_out, slice_stride, X_q);
        }
      }
    }
    __syncthreads();
  }
}
__global__ void ozaki_crt_fixed96_f64_kernel(const std::int32_t* __restrict__ C_q,
                                             std::size_t M,
                                             std::size_t N,
                                             std::size_t M_p,
                                             std::size_t N_p,
                                             const int* __restrict__ s_A,
                                             const int* __restrict__ s_B,
                                             double beta,
                                             double* __restrict__ C_out,
                                             std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = M * N;
  if (idx >= total)
    return;
  const std::size_t i = idx / N;
  const std::size_t j = idx - i * N;
  const int sa = s_A[i];
  const int sb = s_B[j];
  if (sa == ozaki::kTcNonFiniteExp || sb == ozaki::kTcNonFiniteExp) {
    C_out[i * ldc + j] = nan("");
    return;
  }
  const double val = ozaki::oz_crt_reconstruct_15_f64(C_q, M_p * N_p, i * N_p + j, sa + sb);
  double& dst = C_out[i * ldc + j];
  dst = (beta == 0.0) ? val : fma(beta, dst, val);
}

void ozaki_fp64_gram_aat(CudaContext& ctx,
                         const double* d_A,
                         std::size_t N,
                         std::size_t K,
                         std::size_t lda,
                         double beta,
                         double* d_C,
                         std::size_t ldc) {
  const std::size_t N_p = ((N + 15u) / 16u) * 16u;
  // Bound INT32 accumulator (K_chunk <= 65536) and INT8 scratch (<= 64 MiB):
  const std::size_t max_k_mem =
      std::max<std::size_t>(256u, ((64ULL << 20) / (static_cast<std::size_t>(ozaki::kOzakiS) * N_p)) & ~15ULL);
  const std::size_t K_chunk = std::min<std::size_t>(65536u, max_k_mem);
  const std::int32_t ialpha = 1, ibeta = 0;

  for (std::size_t k0 = 0; k0 < K; k0 += K_chunk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t kc = std::min(K_chunk, K - k0);
    const std::size_t kc_p = ((kc + 15u) / 16u) * 16u;
    auto* d_Aq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * N_p * kc_p);
    auto* d_Gq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(ozaki::kOzakiS) * N_p * N_p);
    int* d_sA = ctx.arena().alloc<int>(N);

    ozaki_quantize_rows_f64_kernel<<<static_cast<unsigned int>(N_p), kBlockThreads, 0, ctx.stream()>>>(
        d_A + k0, N, kc, lda, N_p, kc_p, d_Aq, d_sA);
    FERMINET_CUDA_LAUNCH_CHECK();
    FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N_p), static_cast<int>(N_p), static_cast<int>(kc_p),
        &ialpha, d_Aq, CUDA_R_8I, static_cast<int>(kc_p), static_cast<long long>(N_p * kc_p), d_Aq, CUDA_R_8I,
        static_cast<int>(kc_p), static_cast<long long>(N_p * kc_p), &ibeta, d_Gq, CUDA_R_32I, static_cast<int>(N_p),
        static_cast<long long>(N_p * N_p), ozaki::kOzakiS, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const unsigned int nb = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
    const double cur_beta = (k0 == 0) ? beta : 1.0;
    ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(d_Gq, N, N, N_p, N_p, d_sA, d_sA, cur_beta,
                                                                         d_C, ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

void ozaki_fp64_kron_pair(CudaContext& ctx,
                          std::size_t d_a,
                          std::size_t d_g,
                          std::size_t M,
                          const double* d_Q_A,
                          const double* d_Q_G,
                          double* d_V_amg,
                          double* d_tmp_amg) {
  const std::size_t da_p = ((d_a + 15u) / 16u) * 16u;
  const std::size_t dg_p = ((d_g + 15u) / 16u) * 16u;
  const std::int32_t ialpha = 1, ibeta = 0;

  // Step 1: d_tmp_amg[d_a, M*d_g] = Q_A^T[d_a, d_a] * d_V_amg[d_a, M*d_g]
  {
    DeviceArenaScope qa_scope(ctx.arena());
    auto* d_QAq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * da_p * da_p);
    int* d_sQA = ctx.arena().alloc<int>(d_a);
    ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((da_p + 31u) / 32u), dim3(32, 8), 0, ctx.stream()>>>(
        d_Q_A, d_a, d_a, d_a, da_p, da_p, d_QAq, d_sQA);
    FERMINET_CUDA_LAUNCH_CHECK();

    const std::size_t N_tot = M * d_g;
    // Keep C_q <= ~32 MiB on large-L2 GPUs (L4 48 MB) and <= ~64 MiB VRAM on all GPUs:
    const std::size_t target_cq = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
    const std::size_t N_chunk = std::max<std::size_t>(
        256u,
        std::min<std::size_t>(N_tot, (target_cq / (static_cast<std::size_t>(ozaki::kOzakiS) * da_p * 4u)) & ~15ULL));
    for (std::size_t j0 = 0; j0 < N_tot; j0 += N_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t nc = std::min(N_chunk, N_tot - j0);
      const std::size_t nc_p = ((nc + 15u) / 16u) * 16u;
      auto* d_Bq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * nc_p * da_p);
      auto* d_Cq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(ozaki::kOzakiS) * da_p * nc_p);
      int* d_sB = ctx.arena().alloc<int>(nc);
      ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((nc_p + 31u) / 32u), dim3(32, 8), 0, ctx.stream()>>>(
          d_V_amg + j0, d_a, nc, N_tot, da_p, nc_p, d_Bq, d_sB);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(nc_p), static_cast<int>(da_p),
          static_cast<int>(da_p), &ialpha, d_Bq, CUDA_R_8I, static_cast<int>(da_p), static_cast<long long>(nc_p * da_p),
          d_QAq, CUDA_R_8I, static_cast<int>(da_p), static_cast<long long>(da_p * da_p), &ibeta, d_Cq, CUDA_R_32I,
          static_cast<int>(nc_p), static_cast<long long>(da_p * nc_p), ozaki::kOzakiS, CUBLAS_COMPUTE_32I,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int nb = static_cast<unsigned int>((d_a * nc + kBlockThreads - 1) / kBlockThreads);
      ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(d_Cq, d_a, nc, da_p, nc_p, d_sQA, d_sB, 0.0,
                                                                           d_tmp_amg + j0, N_tot);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // Step 2: d_V_amg[d_a*M, d_g] = d_tmp_amg[d_a*M, d_g] * Q_G[d_g, d_g]
  {
    DeviceArenaScope qg_scope(ctx.arena());
    auto* d_QGq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * dg_p * dg_p);
    int* d_sQG = ctx.arena().alloc<int>(d_g);
    ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((dg_p + 31u) / 32u), dim3(32, 8), 0, ctx.stream()>>>(
        d_Q_G, d_g, d_g, d_g, dg_p, dg_p, d_QGq, d_sQG);
    FERMINET_CUDA_LAUNCH_CHECK();

    const std::size_t M_tot = d_a * M;
    const std::size_t target_cq = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
    const std::size_t M_chunk = std::max<std::size_t>(
        256u,
        std::min<std::size_t>(M_tot, (target_cq / (static_cast<std::size_t>(ozaki::kOzakiS) * dg_p * 4u)) & ~15ULL));
    for (std::size_t m0 = 0; m0 < M_tot; m0 += M_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t mc = std::min(M_chunk, M_tot - m0);
      const std::size_t mc_p = ((mc + 15u) / 16u) * 16u;
      auto* d_Aq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * mc_p * dg_p);
      auto* d_Cq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(ozaki::kOzakiS) * mc_p * dg_p);
      int* d_sA = ctx.arena().alloc<int>(mc);
      ozaki_quantize_rows_f64_kernel<<<static_cast<unsigned int>(mc_p), kBlockThreads, 0, ctx.stream()>>>(
          d_tmp_amg + m0 * d_g, mc, d_g, d_g, mc_p, dg_p, d_Aq, d_sA);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
          ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p),
          static_cast<int>(dg_p), &ialpha, d_QGq, CUDA_R_8I, static_cast<int>(dg_p),
          static_cast<long long>(dg_p * dg_p), d_Aq, CUDA_R_8I, static_cast<int>(dg_p),
          static_cast<long long>(mc_p * dg_p), &ibeta, d_Cq, CUDA_R_32I, static_cast<int>(dg_p),
          static_cast<long long>(mc_p * dg_p), ozaki::kOzakiS, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int nb = static_cast<unsigned int>((mc * d_g + kBlockThreads - 1) / kBlockThreads);
      ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(d_Cq, mc, d_g, mc_p, dg_p, d_sA, d_sQG, 0.0,
                                                                           d_V_amg + m0 * d_g, d_g);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

void ozaki_fp64_right_mul_q(CudaContext& ctx,
                            std::size_t M_tot,
                            std::size_t d_g,
                            const double* d_tmp,
                            const double* d_Q_G,
                            double* d_out) {
  const std::size_t dg_p = ((d_g + 15u) / 16u) * 16u;
  const std::int32_t ialpha = 1, ibeta = 0;
  DeviceArenaScope qg_scope(ctx.arena());
  auto* d_QGq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * dg_p * dg_p);
  int* d_sQG = ctx.arena().alloc<int>(d_g);
  ozaki_quantize_cols_f64_kernel<<<static_cast<unsigned int>((dg_p + 31u) / 32u), dim3(32, 8), 0, ctx.stream()>>>(
      d_Q_G, d_g, d_g, d_g, dg_p, dg_p, d_QGq, d_sQG);
  FERMINET_CUDA_LAUNCH_CHECK();
  const std::size_t target_cq = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (32ULL << 20) : (64ULL << 20);
  const std::size_t M_chunk = std::max<std::size_t>(
      256u,
      std::min<std::size_t>(M_tot, (target_cq / (static_cast<std::size_t>(ozaki::kOzakiS) * dg_p * 4u)) & ~15ULL));
  for (std::size_t m0 = 0; m0 < M_tot; m0 += M_chunk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t mc = std::min(M_chunk, M_tot - m0);
    const std::size_t mc_p = ((mc + 15u) / 16u) * 16u;
    auto* d_Aq = ctx.arena().alloc<std::int8_t>(static_cast<std::size_t>(ozaki::kOzakiS) * mc_p * dg_p);
    auto* d_Cq = ctx.arena().alloc<std::int32_t>(static_cast<std::size_t>(ozaki::kOzakiS) * mc_p * dg_p);
    int* d_sA = ctx.arena().alloc<int>(mc);
    ozaki_quantize_rows_f64_kernel<<<static_cast<unsigned int>(mc_p), kBlockThreads, 0, ctx.stream()>>>(
        d_tmp + m0 * d_g, mc, d_g, d_g, mc_p, dg_p, d_Aq, d_sA);
    FERMINET_CUDA_LAUNCH_CHECK();
    FERMINET_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(dg_p), static_cast<int>(mc_p), static_cast<int>(dg_p),
        &ialpha, d_QGq, CUDA_R_8I, static_cast<int>(dg_p), static_cast<long long>(dg_p * dg_p), d_Aq, CUDA_R_8I,
        static_cast<int>(dg_p), static_cast<long long>(mc_p * dg_p), &ibeta, d_Cq, CUDA_R_32I, static_cast<int>(dg_p),
        static_cast<long long>(mc_p * dg_p), ozaki::kOzakiS, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const unsigned int nb = static_cast<unsigned int>((mc * d_g + kBlockThreads - 1) / kBlockThreads);
    ozaki_crt_fixed96_f64_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(d_Cq, mc, d_g, mc_p, dg_p, d_sA, d_sQG, 0.0,
                                                                         d_out + m0 * d_g, d_g);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// --- FP32 2x-FP16 Symmetric Gram & 3x-FP16 Kronecker TC Helpers (zero host sync!) ---

__global__ void split_rows_fp16x2_f32_kernel(const float* __restrict__ A,
                                             std::size_t N,
                                             std::size_t K,
                                             std::size_t lda,
                                             std::size_t N_p,
                                             std::size_t K_p,
                                             __half* __restrict__ A_hi,
                                             __half* __restrict__ A_lo,
                                             int* __restrict__ e_row) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x);
  if (i >= N_p)
    return;
  const std::size_t dst_off = i * K_p;
  if (i >= N) {
    for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
      A_hi[dst_off + k] = __float2half_rn(0.0f);
      A_lo[dst_off + k] = __float2half_rn(0.0f);
    }
    return;
  }

  const float* row = A + i * lda;
  float mx = 0.0f;
  int bad = 0;
  for (std::size_t k = threadIdx.x; k < K; k += blockDim.x) {
    const float rv = row[k];
    if (!isfinite(rv))
      bad = 1;
    mx = fmaxf(mx, fabsf(rv));
  }
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(kFullWarpMask, mx, off));
  const int warp_bad = __any_sync(kFullWarpMask, bad);
  __shared__ float smem[8];
  __shared__ int s_bad[8];
  __shared__ int s_e;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem[wid] = mx;
    s_bad[wid] = warp_bad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    int gbad = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) {
      gmx = fmaxf(gmx, smem[w]);
      gbad |= s_bad[w];
    }
    int e = 0;
    if (gbad || !isfinite(gmx)) {
      e = ozaki::kTcNonFiniteExp;
    } else if (gmx > 1.0e-30f) {
      e = ilogbf(gmx) - 2;  // |row[k] * 2^-e| <= 8.0 -> FP16 sweet spot!
    }
    s_e = e;
    e_row[i] = e;
  }
  __syncthreads();
  const bool valid_row = (s_e != ozaki::kTcNonFiniteExp);
  const float inv_s = valid_row ? ldexpf(1.0f, -s_e) : 0.0f;
  for (std::size_t k = threadIdx.x; k < K_p; k += blockDim.x) {
    const float v = (valid_row && k < K) ? (row[k] * inv_s) : 0.0f;
    const __half h = __float2half_rn(v);
    A_hi[dst_off + k] = h;
    A_lo[dst_off + k] = __float2half_rn((v - __half2float(h)) * 2048.0f);
  }
}

__global__ void sym_combine_fp16x2_gram_kernel(const float* __restrict__ G_hh,
                                               const float* __restrict__ G_hl,
                                               const int* __restrict__ e_row,
                                               std::size_t N,
                                               std::size_t N_p,
                                               float beta,
                                               float* __restrict__ C,
                                               std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= N * N)
    return;
  const std::size_t i = idx / N;
  const std::size_t j = idx - i * N;
  const int ei = e_row[i];
  const int ej = e_row[j];
  if (ei == ozaki::kTcNonFiniteExp || ej == ozaki::kTcNonFiniteExp) {
    C[i * ldc + j] = nanf("");
    return;
  }
  const float hh = G_hh[i * N_p + j];
  const float hl = G_hl[i * N_p + j] + G_hl[j * N_p + i];
  const float val = ldexpf(fmaf(1.0f / 2048.0f, hl, hh), ei + ej);
  float& dst = C[i * ldc + j];
  dst = (beta == 0.0f) ? val : fmaf(beta, dst, val);
}

void fp16x2_gram_aat_f32(CudaContext& ctx,
                         const float* d_A,
                         std::size_t N,
                         std::size_t K,
                         std::size_t lda,
                         float beta,
                         float* d_C,
                         std::size_t ldc) {
  const std::size_t N_p = ((N + 7u) / 8u) * 8u;
  // Bound FP16 scratch (d_Ah + d_Al = 4 * N_p * K_chunk bytes <= 32 MiB):
  const std::size_t K_chunk =
      std::max<std::size_t>(256u, std::min<std::size_t>(65536u, ((32ULL << 20) / (4u * N_p)) & ~7ULL));
  const float one = 1.0f, zero = 0.0f;

  for (std::size_t k0 = 0; k0 < K; k0 += K_chunk) {
    DeviceArenaScope scope(ctx.arena());
    const std::size_t kc = std::min(K_chunk, K - k0);
    const std::size_t kc_p = ((kc + 7u) / 8u) * 8u;
    auto* d_Ah = ctx.arena().alloc<__half>(N_p * kc_p);
    auto* d_Al = ctx.arena().alloc<__half>(N_p * kc_p);
    float* d_Ghh = ctx.arena().alloc<float>(N_p * N_p);
    float* d_Ghl = ctx.arena().alloc<float>(N_p * N_p);
    int* d_erow = ctx.arena().alloc<int>(N);

    split_rows_fp16x2_f32_kernel<<<static_cast<unsigned int>(N_p), kBlockThreads, 0, ctx.stream()>>>(
        d_A + k0, N, kc, lda, N_p, kc_p, d_Ah, d_Al, d_erow);
    FERMINET_CUDA_LAUNCH_CHECK();
    FERMINET_CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N_p), static_cast<int>(N_p), static_cast<int>(kc_p),
        &one, d_Ah, CUDA_R_16F, static_cast<int>(kc_p), d_Ah, CUDA_R_16F, static_cast<int>(kc_p), &zero, d_Ghh,
        CUDA_R_32F, static_cast<int>(N_p), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    FERMINET_CUBLAS_CHECK(cublasGemmEx(
        ctx.cublas(), CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N_p), static_cast<int>(N_p), static_cast<int>(kc_p),
        &one, d_Ah, CUDA_R_16F, static_cast<int>(kc_p), d_Al, CUDA_R_16F, static_cast<int>(kc_p), &zero, d_Ghl,
        CUDA_R_32F, static_cast<int>(N_p), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const unsigned int nb = static_cast<unsigned int>((N * N + kBlockThreads - 1) / kBlockThreads);
    const float cur_beta = (k0 == 0) ? beta : 1.0f;
    sym_combine_fp16x2_gram_kernel<<<nb, kBlockThreads, 0, ctx.stream()>>>(d_Ghh, d_Ghl, d_erow, N, N_p, cur_beta, d_C,
                                                                           ldc);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

__global__ void max_abs_partials_f32_kernel(const float* __restrict__ X, std::size_t n, float* __restrict__ partials) {
  float mx = 0.0f;
  int bad = 0;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float xv = X[i];
    if (!isfinite(xv))
      bad = 1;
    mx = fmaxf(mx, fabsf(xv));
  }
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(kFullWarpMask, mx, off));
  const int wbad = __any_sync(kFullWarpMask, bad);
  __shared__ float smem[8];
  __shared__ int sbad[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem[wid] = mx;
    sbad[wid] = wbad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    int gbad = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) {
      gmx = fmaxf(gmx, smem[w]);
      gbad |= sbad[w];
    }
    partials[blockIdx.x] = gbad ? nanf("") : gmx;
  }
}

__global__ void finalize_exp_from_maxabs_f32_kernel(const float* __restrict__ partials,
                                                    std::size_t n_blocks,
                                                    int* __restrict__ e_out) {
  float mx = 0.0f;
  int bad = 0;
  for (std::size_t i = threadIdx.x; i < n_blocks; i += blockDim.x) {
    const float pv = partials[i];
    if (!isfinite(pv))
      bad = 1;
    mx = fmaxf(mx, pv);
  }
  for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(kFullWarpMask, mx, off));
  const int wbad = __any_sync(kFullWarpMask, bad);
  __shared__ float smem[8];
  __shared__ int sbad[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) {
    smem[wid] = mx;
    sbad[wid] = wbad;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    int gbad = 0;
    const int nw = blockDim.x >> 5;
    for (int w = 0; w < nw; ++w) {
      gmx = fmaxf(gmx, smem[w]);
      gbad |= sbad[w];
    }
    int e = 0;
    if (gbad || !isfinite(gmx))
      e = ozaki::kTcNonFiniteExp;
    else if (gmx > 1.0e-30f)
      e = ilogbf(gmx) - 2;
    *e_out = e;
  }
}

__global__ void split_pad_mat_fp16x2_f32_kernel(const float* __restrict__ X,
                                                std::size_t rows,
                                                std::size_t cols,
                                                std::size_t ldx,
                                                std::size_t rows_p,
                                                std::size_t cols_p,
                                                const int* __restrict__ e_ptr,
                                                __half* __restrict__ X_hi,
                                                __half* __restrict__ X_lo) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = rows_p * cols_p;
  if (idx >= tot)
    return;
  const std::size_t r = idx / cols_p;
  const std::size_t c = idx - r * cols_p;
  const int e = (e_ptr != nullptr) ? (*e_ptr) : 0;
  const bool ok = (e != ozaki::kTcNonFiniteExp);
  const float inv_s = ok ? ldexpf(1.0f, -e) : 0.0f;
  const float v = (ok && r < rows && c < cols) ? (X[r * ldx + c] * inv_s) : 0.0f;
  const __half h = __float2half_rn(v);
  X_hi[idx] = h;
  X_lo[idx] = __float2half_rn((v - __half2float(h)) * 2048.0f);
}

__global__ void unpad_rescale_mat_f32_kernel(const float* __restrict__ C_pad,
                                             std::size_t rows,
                                             std::size_t cols,
                                             std::size_t cols_p,
                                             const int* __restrict__ e_ptr,
                                             float* __restrict__ C_out,
                                             std::size_t ldc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const std::size_t r = idx / cols;
  const std::size_t c = idx - r * cols;
  const int e = (e_ptr != nullptr) ? (*e_ptr) : 0;
  if (e == ozaki::kTcNonFiniteExp) {
    C_out[r * ldc + c] = nanf("");
    return;
  }
  const float s = ldexpf(1.0f, e);
  C_out[r * ldc + c] = C_pad[r * cols_p + c] * s;
}

void fp16x3_kron_pair_f32(CudaContext& ctx,
                          std::size_t d_a,
                          std::size_t d_g,
                          std::size_t M,
                          const float* d_Q_A,
                          const float* d_Q_G,
                          float* d_V_amg,
                          float* d_tmp_amg) {
  const std::size_t da_p = ((d_a + 7u) / 8u) * 8u;
  const std::size_t dg_p = ((d_g + 7u) / 8u) * 8u;
  const float one = 1.0f, zero = 0.0f, inv2048 = 1.0f / 2048.0f;
  const std::size_t tot_v = d_a * M * d_g;

  // Step 1: d_tmp_amg[d_a, M*d_g] = Q_A^T[d_a, d_a] * d_V_amg[d_a, M*d_g]
  {
    DeviceArenaScope qa_scope(ctx.arena());
    auto* d_QAh = ctx.arena().alloc<__half>(da_p * da_p);
    auto* d_QAl = ctx.arena().alloc<__half>(da_p * da_p);
    const unsigned int qblk = static_cast<unsigned int>((da_p * da_p + kBlockThreads - 1) / kBlockThreads);
    split_pad_mat_fp16x2_f32_kernel<<<qblk, kBlockThreads, 0, ctx.stream()>>>(d_Q_A, d_a, d_a, d_a, da_p, da_p, nullptr,
                                                                              d_QAh, d_QAl);
    FERMINET_CUDA_LAUNCH_CHECK();

    const unsigned int nb_red = calc_reduce_blocks(tot_v);
    float* d_mp = ctx.arena().alloc<float>(nb_red);
    int* d_eV = ctx.arena().alloc<int>(1);
    max_abs_partials_f32_kernel<<<nb_red, kBlockThreads, 0, ctx.stream()>>>(d_V_amg, tot_v, d_mp);
    FERMINET_CUDA_LAUNCH_CHECK();
    finalize_exp_from_maxabs_f32_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_mp, nb_red, d_eV);
    FERMINET_CUDA_LAUNCH_CHECK();

    const std::size_t N_tot = M * d_g;
    // Keep C_tile (da_p * N_chunk * 4 bytes) L2-resident (~4 MB on T4, ~16 MB on L4/A100/H100):
    const std::size_t target_c = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (16ULL << 20) : (4ULL << 20);
    const std::size_t N_chunk =
        std::max<std::size_t>(512u, std::min<std::size_t>(N_tot, (target_c / (da_p * sizeof(float))) & ~7ULL));
    for (std::size_t j0 = 0; j0 < N_tot; j0 += N_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t nc = std::min(N_chunk, N_tot - j0);
      const std::size_t nc_p = ((nc + 7u) / 8u) * 8u;
      auto* d_Vh = ctx.arena().alloc<__half>(da_p * nc_p);
      auto* d_Vl = ctx.arena().alloc<__half>(da_p * nc_p);
      float* d_Ctile = ctx.arena().alloc<float>(da_p * nc_p);
      const unsigned int sblk = static_cast<unsigned int>((da_p * nc_p + kBlockThreads - 1) / kBlockThreads);
      split_pad_mat_fp16x2_f32_kernel<<<sblk, kBlockThreads, 0, ctx.stream()>>>(d_V_amg + j0, d_a, nc, N_tot, da_p,
                                                                                nc_p, d_eV, d_Vh, d_Vl);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUBLAS_CHECK(cublasGemmEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc_p),
                                         static_cast<int>(da_p), static_cast<int>(da_p), &one, d_Vh, CUDA_R_16F,
                                         static_cast<int>(nc_p), d_QAh, CUDA_R_16F, static_cast<int>(da_p), &zero,
                                         d_Ctile, CUDA_R_32F, static_cast<int>(nc_p), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc_p),
                                         static_cast<int>(da_p), static_cast<int>(da_p), &inv2048, d_Vl, CUDA_R_16F,
                                         static_cast<int>(nc_p), d_QAh, CUDA_R_16F, static_cast<int>(da_p), &one,
                                         d_Ctile, CUDA_R_32F, static_cast<int>(nc_p), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc_p),
                                         static_cast<int>(da_p), static_cast<int>(da_p), &inv2048, d_Vh, CUDA_R_16F,
                                         static_cast<int>(nc_p), d_QAl, CUDA_R_16F, static_cast<int>(da_p), &one,
                                         d_Ctile, CUDA_R_32F, static_cast<int>(nc_p), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int ublk = static_cast<unsigned int>((d_a * nc + kBlockThreads - 1) / kBlockThreads);
      unpad_rescale_mat_f32_kernel<<<ublk, kBlockThreads, 0, ctx.stream()>>>(d_Ctile, d_a, nc, nc_p, d_eV,
                                                                             d_tmp_amg + j0, N_tot);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // Step 2: d_V_amg[d_a*M, d_g] = d_tmp_amg[d_a*M, d_g] * Q_G[d_g, d_g]
  {
    DeviceArenaScope qg_scope(ctx.arena());
    auto* d_QGh = ctx.arena().alloc<__half>(dg_p * dg_p);
    auto* d_QGl = ctx.arena().alloc<__half>(dg_p * dg_p);
    const unsigned int qblk = static_cast<unsigned int>((dg_p * dg_p + kBlockThreads - 1) / kBlockThreads);
    split_pad_mat_fp16x2_f32_kernel<<<qblk, kBlockThreads, 0, ctx.stream()>>>(d_Q_G, d_g, d_g, d_g, dg_p, dg_p, nullptr,
                                                                              d_QGh, d_QGl);
    FERMINET_CUDA_LAUNCH_CHECK();

    const unsigned int nb_red = calc_reduce_blocks(tot_v);
    float* d_mp = ctx.arena().alloc<float>(nb_red);
    int* d_eT = ctx.arena().alloc<int>(1);
    max_abs_partials_f32_kernel<<<nb_red, kBlockThreads, 0, ctx.stream()>>>(d_tmp_amg, tot_v, d_mp);
    FERMINET_CUDA_LAUNCH_CHECK();
    finalize_exp_from_maxabs_f32_kernel<<<1, kBlockThreads, 0, ctx.stream()>>>(d_mp, nb_red, d_eT);
    FERMINET_CUDA_LAUNCH_CHECK();

    const std::size_t M_tot = d_a * M;
    const std::size_t target_c = (ctx.props().l2_cache_bytes >= (16ULL << 20)) ? (16ULL << 20) : (4ULL << 20);
    const std::size_t M_chunk =
        std::max<std::size_t>(512u, std::min<std::size_t>(M_tot, (target_c / (dg_p * sizeof(float))) & ~7ULL));
    for (std::size_t m0 = 0; m0 < M_tot; m0 += M_chunk) {
      DeviceArenaScope scope(ctx.arena());
      const std::size_t mc = std::min(M_chunk, M_tot - m0);
      const std::size_t mc_p = ((mc + 7u) / 8u) * 8u;
      auto* d_Th = ctx.arena().alloc<__half>(mc_p * dg_p);
      auto* d_Tl = ctx.arena().alloc<__half>(mc_p * dg_p);
      float* d_Ctile = ctx.arena().alloc<float>(mc_p * dg_p);
      const unsigned int sblk = static_cast<unsigned int>((mc_p * dg_p + kBlockThreads - 1) / kBlockThreads);
      split_pad_mat_fp16x2_f32_kernel<<<sblk, kBlockThreads, 0, ctx.stream()>>>(d_tmp_amg + m0 * d_g, mc, d_g, d_g,
                                                                                mc_p, dg_p, d_eT, d_Th, d_Tl);
      FERMINET_CUDA_LAUNCH_CHECK();
      FERMINET_CUBLAS_CHECK(cublasGemmEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dg_p),
                                         static_cast<int>(mc_p), static_cast<int>(dg_p), &one, d_QGh, CUDA_R_16F,
                                         static_cast<int>(dg_p), d_Th, CUDA_R_16F, static_cast<int>(dg_p), &zero,
                                         d_Ctile, CUDA_R_32F, static_cast<int>(dg_p), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dg_p),
                                         static_cast<int>(mc_p), static_cast<int>(dg_p), &inv2048, d_QGh, CUDA_R_16F,
                                         static_cast<int>(dg_p), d_Tl, CUDA_R_16F, static_cast<int>(dg_p), &one,
                                         d_Ctile, CUDA_R_32F, static_cast<int>(dg_p), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      FERMINET_CUBLAS_CHECK(cublasGemmEx(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(dg_p),
                                         static_cast<int>(mc_p), static_cast<int>(dg_p), &inv2048, d_QGl, CUDA_R_16F,
                                         static_cast<int>(dg_p), d_Th, CUDA_R_16F, static_cast<int>(dg_p), &one,
                                         d_Ctile, CUDA_R_32F, static_cast<int>(dg_p), CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      const unsigned int ublk = static_cast<unsigned int>((mc * d_g + kBlockThreads - 1) / kBlockThreads);
      unpad_rescale_mat_f32_kernel<<<ublk, kBlockThreads, 0, ctx.stream()>>>(d_Ctile, mc, d_g, dg_p, d_eT,
                                                                             d_V_amg + m0 * d_g, d_g);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

/// Accelerated AMG Kronecker projection pair `d_V_amg = (Q_A^T * d_V_amg) * Q_G` in-place
/// (using `d_tmp_amg` scratch): dispatches to Ozaki-II INT8 TC / IEEE FP64 DMMA / 3x-FP16 TC!
// =============================================================================
// GPU Cubic Newton-Schulz Spherical Isotropy Target (`NullspaceSpherical`)
// =============================================================================

template <typename T>
void build_spherical_isotropy_target_gpu(CudaContext& ctx,
                                         const T* d_params,
                                         const std::vector<ParamBlockMeta>& blocks,
                                         std::size_t num_params,
                                         T* d_g_sph_out) {
  if (num_params == 0)
    return;
  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_g_sph_out, 0, num_params * sizeof(T), ctx.stream()));
  DeviceBuffer<double> d_sc(4, false, ctx.stream());

  for (const auto& blk : blocks) {
    if (path_excludes_wd_host(blk.name))
      continue;
    std::size_t m = 0, n = 0;
    const std::size_t w_off = blk.offset;
    if (blk.has_bias && blk.in_dim > 0 && blk.out_dim > 0) {
      m = blk.in_dim;
      n = blk.out_dim;
    } else if (blk.shape.size() >= 2 && blk.size > 0) {
      m = blk.shape[0];
      n = blk.size / std::max<std::size_t>(m, 1);
    } else if (blk.weight_decay && blk.in_dim > 0 && blk.out_dim > 0) {
      m = blk.in_dim;
      n = blk.out_dim;
    }
    const std::size_t sz = m * n;
    if (m < 1 || n < 1 || sz <= 1 || w_off + sz > num_params ||
        !(blk.weight_decay || blk.shape.size() >= 2 || (blk.in_dim > 1 && blk.out_dim > 1))) {
      continue;
    }

    const T* d_W = d_params + w_off;
    const double w_norm_sq = dot_fp64_to_host<T>(ctx, sz, d_W, nullptr, d_sc);
    if (w_norm_sq <= 1.0e-24)
      continue;
    const double w_norm = std::sqrt(w_norm_sq);

    DeviceArenaScope scope(ctx.arena());
    T* d_What = ctx.arena().alloc<T>(sz);
    T* d_Wns = ctx.arena().alloc<T>(sz);
    const unsigned int nb = static_cast<unsigned int>((sz + kBlockThreads - 1) / kBlockThreads);
    scale_copy_vec_kernel<T><<<nb, kBlockThreads, 0, ctx.stream()>>>(d_W, 1.0 / w_norm, d_What, sz);
    FERMINET_CUDA_LAUNCH_CHECK();
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_Wns, d_What, sz * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));

    if (m >= n) {
      T* d_gram = ctx.arena().alloc<T>(n * n);
      blas::gemm<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, n, n, m, T(1), d_What, n, d_What, n, T(0),
                    d_gram, n);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m, n, n, T(-0.5), d_What, n, d_gram, n,
                    T(1.5), d_Wns, n);
    } else {
      T* d_gram = ctx.arena().alloc<T>(m * m);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, m, m, n, T(1), d_What, n, d_What, n, T(0),
                    d_gram, m);
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, m, n, m, T(-0.5), d_gram, m, d_What, n,
                    T(1.5), d_Wns, n);
    }

    const double y_norm_sq = dot_fp64_to_host<T>(ctx, sz, d_Wns, nullptr, d_sc);
    const double scale_ns = w_norm / std::sqrt(std::max(y_norm_sq, 1.0e-24));
    const double dot_raw = dot_fp64_to_host<T>(ctx, sz, d_Wns, d_W, d_sc);
    const double proj = (scale_ns * dot_raw) / w_norm_sq;
    spherical_project_kernel<T>
        <<<nb, kBlockThreads, 0, ctx.stream()>>>(d_W, d_Wns, scale_ns, proj, d_g_sph_out + w_off, sz);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}
template <typename T>
double compute_ps_clip_energy_weights_gpu(CudaContext& ctx,
                                          std::size_t B,
                                          const T* d_local_energy,
                                          double c_e,
                                          T* d_weights_out,
                                          double* unweighted_mean_out,
                                          double* unweighted_var_out,
                                          const double* d_base_weights_f64) {
  if (B == 0 || d_local_energy == nullptr || d_weights_out == nullptr) {
    if (unweighted_mean_out != nullptr)
      *unweighted_mean_out = 0.0;
    if (unweighted_var_out != nullptr)
      *unweighted_var_out = 0.0;
    return 1.0;
  }
  std::vector<T> h_el_t(B);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_el_t.data(), d_local_energy, B * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
  std::vector<double> h_p_raw;
  if (d_base_weights_f64 != nullptr) {
    h_p_raw.resize(B);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(h_p_raw.data(), d_base_weights_f64, B * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  }
  ctx.synchronize();

  // Normalize base weights `p_b` (`1/B` when `d_base_weights_f64 == nullptr`):
  std::vector<double> h_p(B, 1.0 / static_cast<double>(B));
  bool has_base_w = false;
  if (d_base_weights_f64 != nullptr) {
    double p_sum = 0.0;
    for (std::size_t b = 0; b < B; ++b) {
      if (std::isfinite(h_p_raw[b]) && h_p_raw[b] > 0.0) {
        h_p[b] = h_p_raw[b];
        p_sum += h_p_raw[b];
      } else {
        h_p[b] = 0.0;
      }
    }
    if (p_sum > 1.0e-30) {
      const double inv_p = 1.0 / p_sum;
      for (double& pb : h_p)
        pb *= inv_p;
      has_base_w = true;
    } else {
      std::fill(h_p.begin(), h_p.end(), 1.0 / static_cast<double>(B));
    }
  }

  std::vector<double> h_el(B);
  double mean = 0.0;
  bool all_fin = true;
  for (std::size_t b = 0; b < B; ++b) {
    const double e = static_cast<double>(h_el_t[b]);
    h_el[b] = e;
    if (!std::isfinite(e)) {
      if (!has_base_w || h_p[b] > 0.0)
        all_fin = false;
    } else {
      mean += h_p[b] * e;
    }
  }
  if (unweighted_mean_out != nullptr) {
    *unweighted_mean_out = all_fin ? mean : std::numeric_limits<double>::quiet_NaN();
  }
  if (unweighted_var_out != nullptr) {
    if (!all_fin) {
      *unweighted_var_out = std::numeric_limits<double>::quiet_NaN();
    } else {
      double v = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        if (h_p[b] > 0.0) {
          const double d = h_el[b] - mean;
          v += h_p[b] * d * d;
        }
      }
      *unweighted_var_out = v;
    }
  }
  const auto ps = robust_detail::compute_ps_clip_weights_host(has_base_w ? h_p.data() : nullptr, nullptr, h_el.data(),
                                                              B, /*c_o=*/0.0, c_e,
                                                              /*ess_min=*/0.0);
  std::vector<T> h_w(B);
  for (std::size_t b = 0; b < B; ++b)
    h_w[b] = static_cast<T>(ps.p_tilde[b]);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_weights_out, h_w.data(), B * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();
  return ps.ess_ratio;
}

template void invert_psd_scaled_fp64_on_gpu<float>(CudaContext&,
                                                   const double*,
                                                   std::size_t,
                                                   double,
                                                   DeviceBuffer<float>&,
                                                   DeviceBuffer<int>&);
template void invert_psd_scaled_fp64_on_gpu<double>(CudaContext&,
                                                    const double*,
                                                    std::size_t,
                                                    double,
                                                    DeviceBuffer<double>&,
                                                    DeviceBuffer<int>&);

template double compute_ps_clip_energy_weights_gpu<float>(CudaContext&,
                                                          std::size_t,
                                                          const float*,
                                                          double,
                                                          float*,
                                                          double*,
                                                          double*,
                                                          const double*);
template double compute_ps_clip_energy_weights_gpu<double>(CudaContext&,
                                                           std::size_t,
                                                           const double*,
                                                           double,
                                                           double*,
                                                           double*,
                                                           double*,
                                                           const double*);

template void build_spherical_isotropy_target_gpu<float>(CudaContext&,
                                                         const float*,
                                                         const std::vector<ParamBlockMeta>&,
                                                         std::size_t,
                                                         float*);
template void build_spherical_isotropy_target_gpu<double>(CudaContext&,
                                                          const double*,
                                                          const std::vector<ParamBlockMeta>&,
                                                          std::size_t,
                                                          double*);

}  // namespace ferminet::cuda::opt
