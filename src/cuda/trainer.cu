#include "ferminet/cuda/trainer.hpp"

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

}  // namespace ferminet::cuda::detail
