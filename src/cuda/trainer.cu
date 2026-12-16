#include "ferminet/cuda/trainer.hpp"
#include "opt_landscape_sampling.cuh"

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
  if (b >= B) return;

  const double sn = (nn_sign != nullptr) ? static_cast<double>(nn_sign[b]) : 1.0;
  const double ss = (scf_sign != nullptr) ? static_cast<double>(scf_sign[b]) : 1.0;
  const double ln = static_cast<double>(nn_log[b]);
  const double ls = static_cast<double>(scf_log[b]);

  const bool bad_nn = (w_nn > 0.0) && (sn == 0.0 || !isfinite(ln));
  const bool bad_scf = (w_scf > 0.0) && (ss == 0.0 || !isfinite(ls));
  if (bad_nn || bad_scf) {
    if (out_sign != nullptr) out_sign[b] = T(0);
    out_log[b] = static_cast<T>(-INFINITY);
    return;
  }

  if (out_sign != nullptr) out_sign[b] = T(1);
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
  if (idx >= tot) return;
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
  if (tot == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((tot + 255) / 256);
  gather_walker_rows_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(r, D, d_R_full, d_indices, d_R_sub_out);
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
  if (B == 0) return;
  const double w_scf = scf_fraction;
  const double w_nn = 1.0 - scf_fraction;
  const unsigned int blocks = static_cast<unsigned int>((B + 255) / 256);
  blend_pretrain_log_psi_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(
      B, w_nn, w_scf, d_nn_sign, d_nn_log, d_scf_sign, d_scf_log, d_out_sign, d_out_log);
}

namespace {

template <typename T>
__global__ void cast_f64_to_t_tr_kernel(std::size_t n, const double* src, T* dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = static_cast<T>(src[idx]);
}

__global__ void reduce_f64_cols_mean_kernel(std::size_t B,
                                            std::size_t cols,
                                            const double* mat_b_x_cols,
                                            double* means_out) {
  const std::size_t c = blockIdx.x;
  if (c >= cols) return;
  __shared__ double s_sum[256];
  double acc = 0.0;
  for (std::size_t b = threadIdx.x; b < B; b += blockDim.x) {
    const double v = mat_b_x_cols[b * cols + c];
    if (isfinite(v)) acc += v;
  }
  s_sum[threadIdx.x] = acc;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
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
  if (idx >= n) return;
  const double cur = static_cast<double>(params[idx]);
  if (initialize) {
    ema_f64_inout[idx] = cur;
  } else {
    ema_f64_inout[idx] = decay * ema_f64_inout[idx] + one_minus_decay * cur;
  }
}

template <typename T>
__global__ void axpby_f64_accum_kernel(std::size_t n,
                                       double w_a,
                                       const T* a,
                                       double w_b,
                                       const T* b,
                                       T* out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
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
  if (n == 0) return;
  const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
  update_ema_params_f64_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(
      n, decay, 1.0 - decay, d_params, d_ema_f64_inout, initialize);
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
    if (n == 0) return;
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    axpby_f64_accum_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(
        n, w_a, ba.data(), w_b, bb.data(), bo.data());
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
  if (n == 0) return;
  if constexpr (std::is_same_v<T, double>) {
    if (d_src_f64 != d_dst_t) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(
          d_dst_t, d_src_f64, n * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  } else {
    const unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    cast_f64_to_t_tr_kernel<T><<<blocks, 256, 0, ctx.stream()>>>(n, d_src_f64, d_dst_t);
  }
}

void mean_f64_columns_cuda(CudaContext& ctx,
                           std::size_t B,
                           std::size_t cols,
                           const double* d_mat_b_x_cols,
                           double* h_means_out) {
  if (cols == 0) return;
  if (B == 0) {
    for (std::size_t c = 0; c < cols; ++c) h_means_out[c] = 0.0;
    return;
  }
  DeviceArenaScope scope(ctx.arena());
  double* d_means = ctx.arena().alloc<double>(cols);
  reduce_f64_cols_mean_kernel<<<static_cast<unsigned int>(cols), 256, 0, ctx.stream()>>>(
      B, cols, d_mat_b_x_cols, d_means);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(
      h_means_out, d_means, cols * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
}

template void update_ema_params_f64_cuda<float>(CudaContext&, std::size_t, double, const float*,
                                                double*, bool);
template void update_ema_params_f64_cuda<double>(CudaContext&, std::size_t, double, const double*,
                                                 double*, bool);
template void combine_kfac_stats_cuda<float>(CudaContext&, double, const DeviceKfacStats<float>&,
                                             double, const DeviceKfacStats<float>&,
                                             DeviceKfacStats<float>&);
template void combine_kfac_stats_cuda<double>(CudaContext&, double, const DeviceKfacStats<double>&,
                                              double, const DeviceKfacStats<double>&,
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

template ImportanceWeightStats compute_tempered_born_weights_cuda<float>(
    CudaContext&, std::size_t, const float*, const float*, double, double, float*, double*);
template ImportanceWeightStats compute_tempered_born_weights_cuda<double>(
    CudaContext&, std::size_t, const double*, const double*, double, double, double*, double*);

template ImportanceWeightStats compute_off_policy_weights_cuda<float>(
    CudaContext&, std::size_t, const float*, const float*, const float*, double, double, double,
    const double*, double, float*, double*);
template ImportanceWeightStats compute_off_policy_weights_cuda<double>(
    CudaContext&, std::size_t, const double*, const double*, const double*, double, double, double,
    const double*, double, double*, double*);

template PtSwapStats pt_replica_exchange_cuda<float>(
    CudaContext&, std::size_t, std::size_t, int, const double*, int, std::size_t, std::uint64_t,
    std::uint64_t, float*, float*, float*, float*, double*, double*);
template PtSwapStats pt_replica_exchange_cuda<double>(
    CudaContext&, std::size_t, std::size_t, int, const double*, int, std::size_t, std::uint64_t,
    std::uint64_t, double*, double*, double*, double*, double*, double*);

template ImportanceWeightStats compute_pt_stratified_weights_cuda<float>(
    CudaContext&, std::size_t, int, const double*, const float*, const float*, double, float*,
    double*, const float*, double, const double*, double);
template ImportanceWeightStats compute_pt_stratified_weights_cuda<double>(
    CudaContext&, std::size_t, int, const double*, const double*, const double*, double, double*,
    double*, const double*, double, const double*, double);

}  // namespace ferminet::cuda::detail
