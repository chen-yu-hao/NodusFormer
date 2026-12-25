#include "ferminet/cuda/trainer.hpp"
#include "opt_landscape_sampling.cuh"

#include <algorithm>
#include <cmath>

namespace ferminet::cuda::detail {

namespace {

template <typename T>
__global__ void blend_pretrain_log_psi_kernel(std::size_t B,
                                              double w_nn,
                                              double w_scf,
                                              const T* nn_sign,
                                              const T* nn_log,
                                              const T* scf_sign,
                                              const T* scf_log,
                                              T* out_sign,
                                              T* out_log) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B)
    return;

  const double sn = (nn_sign != nullptr) ? static_cast<double>(nn_sign[b]) : 1.0;
  const double ss = (scf_sign != nullptr) ? static_cast<double>(scf_sign[b]) : 1.0;
  const double ln = static_cast<double>(nn_log[b]);
  const double ls = static_cast<double>(scf_log[b]);

  const bool bad_nn = (w_nn > 0.0) && (sn == 0.0 || !isfinite(ln));
  const bool bad_scf = (w_scf > 0.0) && (ss == 0.0 || !isfinite(ls));
  if (bad_nn || bad_scf) {
    if (out_sign != nullptr)
      out_sign[b] = T(0);
    out_log[b] = static_cast<T>(-INFINITY);
    return;
  }

  if (out_sign != nullptr)
    out_sign[b] = T(1);
  out_log[b] = static_cast<T>(w_nn * ln + w_scf * ls);
}

template <typename T>
__global__ void gather_walker_rows_kernel(std::size_t r,
                                          std::size_t D,
                                          const T* R_full,
                                          const std::size_t* indices,
                                          T* R_sub_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = r * D;
  if (idx >= tot)
    return;
  const std::size_t row = idx / D;
  const std::size_t col = idx % D;
  const std::size_t src_row = indices[row];
  R_sub_out[idx] = R_full[src_row * D + col];
}

}  // namespace

template <typename T>
void gather_walker_rows_cuda(CudaContext& ctx,
                             std::size_t r,
                             std::size_t D,
                             const T* d_R_full,
                             const std::size_t* d_indices,
                             T* d_R_sub_out) {
  const std::size_t tot = r * D;
  if (tot == 0)
    return;
  const unsigned int blocks = static_cast<unsigned int>((tot + 255) / 256);
  gather_walker_rows_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(r, D, d_R_full, d_indices, d_R_sub_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void blend_pretrain_log_psi_cuda(CudaContext& ctx,
                                 std::size_t B,
                                 double scf_fraction,
                                 const T* d_nn_sign,
                                 const T* d_nn_log,
                                 const T* d_scf_sign,
                                 const T* d_scf_log,
                                 T* d_out_sign,
                                 T* d_out_log) {
  if (B == 0)
    return;
  const double w_scf = scf_fraction;
  const double w_nn = 1.0 - scf_fraction;
  const unsigned int blocks = static_cast<unsigned int>((B + 255) / 256);
  blend_pretrain_log_psi_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(B, w_nn, w_scf, d_nn_sign, d_nn_log, d_scf_sign,
                                                                     d_scf_log, d_out_sign, d_out_log);
  FERMINET_CUDA_LAUNCH_CHECK();
}

namespace {

template <typename T>
__global__ void cast_f64_to_t_tr_kernel(std::size_t n, const double* src, T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = static_cast<T>(src[idx]);
}

__global__ void reduce_f64_cols_mean_kernel(std::size_t B,
                                            std::size_t cols,
                                            const double* mat_b_x_cols,
                                            double* means_out) {
  const std::size_t c = blockIdx.x;
  if (c >= cols)
    return;
  __shared__ double s_sum[256];
  double acc = 0.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    const double v = mat_b_x_cols[b * cols + c];
    if (isfinite(v))
      acc += v;
  }
  s_sum[threadIdx.x] = acc;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    means_out[c] = (B > 0) ? (s_sum[0] / static_cast<double>(B)) : 0.0;
  }
}

template <typename T>
__global__ void update_ema_params_f64_kernel(std::size_t n,
                                             double decay,
                                             double one_minus_decay,
                                             const T* params,
                                             double* ema_f64_inout,
                                             bool initialize) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const double cur = static_cast<double>(params[idx]);
  if (initialize) {
    ema_f64_inout[idx] = cur;
  } else {
    ema_f64_inout[idx] = decay * ema_f64_inout[idx] + one_minus_decay * cur;
  }
}

template <typename T>
__global__ void axpby_f64_accum_kernel(std::size_t n, double w_a, const T* a, double w_b, const T* b, T* out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  out[idx] = static_cast<T>(w_a * static_cast<double>(a[idx]) + w_b * static_cast<double>(b[idx]));
}

}  // namespace

template <typename T>
void update_ema_params_f64_cuda(CudaContext& ctx,
                                std::size_t n,
                                double decay,
                                const T* d_params,
                                double* d_ema_f64_inout,
                                bool initialize) {
  if (n == 0)
    return;
  const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
  update_ema_params_f64_kernel<T>
      <<<blocks, 256, 0, ctx.stream()>>>(n, decay, 1.0 - decay, d_params, d_ema_f64_inout, initialize);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void combine_kfac_stats_cuda(CudaContext& ctx,
                             double w_a,
                             const DeviceKfacStats<T>& a,
                             double w_b,
                             const DeviceKfacStats<T>& b,
                             DeviceKfacStats<T>& out) {
  const std::size_t nb = out.num_blocks();
  auto combine_buf = [&](const DeviceBuffer<T>& ba, const DeviceBuffer<T>& bb, DeviceBuffer<T>& bo) {
    const std::size_t n = bo.size();
    if (n == 0)
      return;
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    axpby_f64_accum_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(n, w_a, ba.data(), w_b, bb.data(), bo.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  };
  for (std::size_t i = 0; i < nb; ++i) {
    auto& dst = out[i];
    const auto& sa = a[i];
    const auto& sb = b[i];
    for (std::size_t j = 0; j < dst.kron.size(); ++j) {
      combine_buf(sa.kron[j].d_A, sb.kron[j].d_A, dst.kron[j].d_A);
      combine_buf(sa.kron[j].d_G, sb.kron[j].d_G, dst.kron[j].d_G);
    }
    if (dst.has_diagonal()) {
      combine_buf(sa.d_diag, sb.d_diag, dst.d_diag);
      combine_buf(sa.d_diag_sum, sb.d_diag_sum, dst.d_diag_sum);
    }
  }
}

template <typename T>
void cast_f64_to_t_cuda(CudaContext& ctx, std::size_t n, const double* d_src_f64, T* d_dst_t) {
  if (n == 0)
    return;
  if constexpr (std::is_same_v<T, double>) {
    if (d_src_f64 != d_dst_t) {
      FERMINET_CUDA_CHECK(
          cudaMemcpyAsync(d_dst_t, d_src_f64, n * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  } else {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    cast_f64_to_t_tr_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(n, d_src_f64, d_dst_t);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

void mean_f64_columns_cuda(CudaContext& ctx,
                           std::size_t B,
                           std::size_t cols,
                           const double* d_mat_b_x_cols,
                           double* h_means_out) {
  if (cols == 0)
    return;
  if (B == 0) {
    for (std::size_t c = 0; c < cols; ++c)
      h_means_out[c] = 0.0;
    return;
  }
  DeviceArenaScope scope(ctx.arena());
  double* d_means = ctx.arena().alloc<double>(cols);
  reduce_f64_cols_mean_kernel<<<static_cast<unsigned int>(cols), 256, 0, ctx.stream()>>>(B, cols, d_mat_b_x_cols,
                                                                                         d_means);
  FERMINET_CUDA_LAUNCH_CHECK();
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_means_out, d_means, cols * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
}

namespace {

template <typename T>
__global__ void smc_prep_mean1_logw_kernel(std::size_t B,
                                           std::size_t N_pow2,
                                           const T* d_sign,
                                           const T* d_log_abs,
                                           const double* d_log_psi_prev,
                                           double* raw_out,
                                           double* sort_out,
                                           unsigned int* nfin_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < B) {
    const double s = (d_sign != nullptr) ? static_cast<double>(d_sign[idx]) : 1.0;
    const double la = static_cast<double>(d_log_abs[idx]);
    const double lp_c = (s == 0.0 || !isfinite(la)) ? (-1.0 / 0.0) : la;
    const double lp_p = d_log_psi_prev[idx];
    if (isfinite(lp_c) && isfinite(lp_p)) {
      const double rw = 2.0 * (lp_c - lp_p);
      raw_out[idx] = rw;
      sort_out[idx] = rw;
      atomicAdd(nfin_out, 1u);
    } else {
      raw_out[idx] = -1.0 / 0.0;
      sort_out[idx] = 1.0 / 0.0;
    }
  } else if (idx < N_pow2) {
    sort_out[idx] = 1.0 / 0.0;
  }
}

template <typename T>
__global__ void smc_mean1_softmax_kernel(std::size_t B,
                                         const double* raw_log_w,
                                         const double* med_in,
                                         double log_weight_clip,
                                         T* w_out,
                                         double* w_f64_out) {
  __shared__ double smem[8];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int num_warps = static_cast<int>(blockDim.x >> 5);
  const double center = (med_in != nullptr) ? *med_in : 0.0;

  double local_max = -1.0 / 0.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    const double rw = raw_log_w[b];
    if (isfinite(rw)) {
      const double lw = (log_weight_clip > 0.0) ? fmin(rw - center, log_weight_clip) : rw;
      if (lw > local_max)
        local_max = lw;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const double o = __shfl_xor_sync(0xffffffffu, local_max, off);
    if (o > local_max)
      local_max = o;
  }
  if (lane == 0)
    smem[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    double m = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem[threadIdx.x] : (-1.0 / 0.0);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const double o = __shfl_xor_sync(0xffffffffu, m, off);
      if (o > m)
        m = o;
    }
    if (threadIdx.x == 0)
      smem[0] = m;
  }
  __syncthreads();
  const double max_lw = smem[0];

  if (!isfinite(max_lw)) {
    for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
      if (w_out != nullptr)
        w_out[b] = T(1);
      if (w_f64_out != nullptr)
        w_f64_out[b] = 1.0;
    }
    return;
  }

  double s1_loc = 0.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    const double rw = raw_log_w[b];
    double u = 0.0;
    if (isfinite(rw)) {
      const double lw = (log_weight_clip > 0.0) ? fmin(rw - center, log_weight_clip) : rw;
      u = exp(lw - max_lw);
    }
    s1_loc += u;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s1_loc += __shfl_xor_sync(0xffffffffu, s1_loc, off);
  }
  if (lane == 0)
    smem[wid] = s1_loc;
  __syncthreads();
  if (wid == 0) {
    double ts1 = (threadIdx.x < static_cast<unsigned int>(num_warps)) ? smem[threadIdx.x] : 0.0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ts1 += __shfl_xor_sync(0xffffffffu, ts1, off);
    }
    if (threadIdx.x == 0)
      smem[0] = ts1;
  }
  __syncthreads();
  const double s1 = smem[0];
  const double scale = (s1 > 0.0) ? (static_cast<double>(B) / s1) : 1.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    const double rw = raw_log_w[b];
    double w = 1.0;
    if (s1 > 0.0) {
      if (isfinite(rw)) {
        const double lw = (log_weight_clip > 0.0) ? fmin(rw - center, log_weight_clip) : rw;
        w = exp(lw - max_lw) * scale;
      } else {
        w = 0.0;
      }
    }
    if (w_out != nullptr)
      w_out[b] = static_cast<T>(w);
    if (w_f64_out != nullptr)
      w_f64_out[b] = w;
  }
}

}  // namespace

template <typename T>
void compute_smc_weights_mean1_cuda(CudaContext& ctx,
                                    std::size_t B,
                                    const T* d_sign,
                                    const T* d_log_abs,
                                    const double* d_log_psi_prev,
                                    double log_weight_clip,
                                    T* d_weights_out,
                                    double* d_weights_f64_out) {
  if (B == 0)
    return;
  ctx.bind_device();
  std::size_t n_pow2 = 1;
  while (n_pow2 < B)
    n_pow2 <<= 1;

  DeviceArenaScope scope(ctx.arena());
  double* d_raw = ctx.arena().alloc<double>(B);
  double* d_sort = ctx.arena().alloc<double>(n_pow2);
  double* d_med = (log_weight_clip > 0.0) ? ctx.arena().alloc_zero<double>(1, ctx.stream()) : nullptr;
  unsigned int* d_nfin = ctx.arena().alloc_zero<unsigned int>(1, ctx.stream());

  constexpr unsigned int kThreads = 256;
  const unsigned int p2_blocks = static_cast<unsigned int>((n_pow2 + kThreads - 1) / kThreads);
  smc_prep_mean1_logw_kernel<T>
      <<<p2_blocks, kThreads, 0, ctx.stream()>>>(B, n_pow2, d_sign, d_log_abs, d_log_psi_prev, d_raw, d_sort, d_nfin);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (log_weight_clip > 0.0) {
    landscape_kernels::run_bitonic_sort_f64(ctx, d_sort, n_pow2);
    landscape_kernels::extract_finite_median_kernel<<<1, 1, 0, ctx.stream()>>>(d_sort, d_nfin, d_med);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  smc_mean1_softmax_kernel<T>
      <<<1, kThreads, 0, ctx.stream()>>>(B, d_raw, d_med, log_weight_clip, d_weights_out, d_weights_f64_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template void update_ema_params_f64_cuda<float>(CudaContext&, std::size_t, double, const float*, double*, bool);
template void update_ema_params_f64_cuda<double>(CudaContext&, std::size_t, double, const double*, double*, bool);
template void combine_kfac_stats_cuda<float>(CudaContext&,
                                             double,
                                             const DeviceKfacStats<float>&,
                                             double,
                                             const DeviceKfacStats<float>&,
                                             DeviceKfacStats<float>&);
template void combine_kfac_stats_cuda<double>(CudaContext&,
                                              double,
                                              const DeviceKfacStats<double>&,
                                              double,
                                              const DeviceKfacStats<double>&,
                                              DeviceKfacStats<double>&);

template void cast_f64_to_t_cuda<float>(CudaContext&, std::size_t, const double*, float*);
template void cast_f64_to_t_cuda<double>(CudaContext&, std::size_t, const double*, double*);

template void blend_pretrain_log_psi_cuda<float>(CudaContext&,
                                                 std::size_t,
                                                 double,
                                                 const float*,
                                                 const float*,
                                                 const float*,
                                                 const float*,
                                                 float*,
                                                 float*);
template void blend_pretrain_log_psi_cuda<double>(CudaContext&,
                                                  std::size_t,
                                                  double,
                                                  const double*,
                                                  const double*,
                                                  const double*,
                                                  const double*,
                                                  double*,
                                                  double*);

template void gather_walker_rows_cuda<float>(CudaContext&,
                                             std::size_t,
                                             std::size_t,
                                             const float*,
                                             const std::size_t*,
                                             float*);
template void gather_walker_rows_cuda<double>(CudaContext&,
                                              std::size_t,
                                              std::size_t,
                                              const double*,
                                              const std::size_t*,
                                              double*);

template ImportanceWeightStats compute_tempered_born_weights_cuda<float>(CudaContext&,
                                                                         std::size_t,
                                                                         const float*,
                                                                         const float*,
                                                                         double,
                                                                         double,
                                                                         float*,
                                                                         double*);
template ImportanceWeightStats compute_tempered_born_weights_cuda<double>(CudaContext&,
                                                                          std::size_t,
                                                                          const double*,
                                                                          const double*,
                                                                          double,
                                                                          double,
                                                                          double*,
                                                                          double*);

template ImportanceWeightStats compute_off_policy_weights_cuda<float>(CudaContext&,
                                                                      std::size_t,
                                                                      const float*,
                                                                      const float*,
                                                                      const float*,
                                                                      double,
                                                                      double,
                                                                      double,
                                                                      const double*,
                                                                      double,
                                                                      float*,
                                                                      double*);
template ImportanceWeightStats compute_off_policy_weights_cuda<double>(CudaContext&,
                                                                       std::size_t,
                                                                       const double*,
                                                                       const double*,
                                                                       const double*,
                                                                       double,
                                                                       double,
                                                                       double,
                                                                       const double*,
                                                                       double,
                                                                       double*,
                                                                       double*);

template PtSwapStats pt_replica_exchange_cuda<float>(CudaContext&,
                                                     std::size_t,
                                                     std::size_t,
                                                     int,
                                                     const double*,
                                                     int,
                                                     std::size_t,
                                                     std::uint64_t,
                                                     std::uint64_t,
                                                     float*,
                                                     float*,
                                                     float*,
                                                     float*,
                                                     double*,
                                                     double*);
template PtSwapStats pt_replica_exchange_cuda<double>(CudaContext&,
                                                      std::size_t,
                                                      std::size_t,
                                                      int,
                                                      const double*,
                                                      int,
                                                      std::size_t,
                                                      std::uint64_t,
                                                      std::uint64_t,
                                                      double*,
                                                      double*,
                                                      double*,
                                                      double*,
                                                      double*,
                                                      double*);

template ImportanceWeightStats compute_pt_stratified_weights_cuda<float>(CudaContext&,
                                                                         std::size_t,
                                                                         int,
                                                                         const double*,
                                                                         const float*,
                                                                         const float*,
                                                                         double,
                                                                         float*,
                                                                         double*,
                                                                         const float*,
                                                                         double,
                                                                         const double*,
                                                                         double);
template ImportanceWeightStats compute_pt_stratified_weights_cuda<double>(CudaContext&,
                                                                          std::size_t,
                                                                          int,
                                                                          const double*,
                                                                          const double*,
                                                                          const double*,
                                                                          double,
                                                                          double*,
                                                                          double*,
                                                                          const double*,
                                                                          double,
                                                                          const double*,
                                                                          double);

template void compute_smc_weights_mean1_cuda<float>(CudaContext&,
                                                    std::size_t,
                                                    const float*,
                                                    const float*,
                                                    const double*,
                                                    double,
                                                    float*,
                                                    double*);
template void compute_smc_weights_mean1_cuda<double>(CudaContext&,
                                                     std::size_t,
                                                     const double*,
                                                     const double*,
                                                     const double*,
                                                     double,
                                                     double*,
                                                     double*);

}  // namespace ferminet::cuda::detail
