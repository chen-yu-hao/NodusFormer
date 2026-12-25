#include "src/cuda/net_fir_nodusformer_internal.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_fir;
template <typename T>
__global__ __launch_bounds__(256) void rmsnorm_vjp_dgamma_per_walker_2d_kernel(std::size_t B_c,
                                                                               std::size_t ne,
                                                                               std::size_t C,
                                                                               const T* __restrict__ X,
                                                                               const T* __restrict__ dY,
                                                                               const T* __restrict__ inv_rms,
                                                                               T* __restrict__ dgamma_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t c = static_cast<std::size_t>(blockIdx.y) * 32 + static_cast<std::size_t>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tx = static_cast<int>(threadIdx.x);
  if (b >= B_c)
    return;

  T acc = T(0);
  if (c < C) {
    const std::size_t base = b * ne;
    for (std::size_t i = static_cast<std::size_t>(ty); i < ne; i += 8) {
      const std::size_t bi = base + i;
      acc = fir_math::fma_t(dY[bi * C + c], inv_rms[bi] * X[bi * C + c], acc);
    }
  }
  __shared__ T s_acc[8][33];
  s_acc[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    dgamma_b_out[b * C + c] = (s_acc[0][tx] + s_acc[1][tx]) + (s_acc[2][tx] + s_acc[3][tx]) +
                              (s_acc[4][tx] + s_acc[5][tx]) + (s_acc[6][tx] + s_acc[7][tx]);
  }
}

template <typename T>
inline void launch_fused_rmsnorm_tanh_res_g0_vjp_commit(CudaContext& ctx,
                                                        DeviceArena& arena,
                                                        std::size_t B_c,
                                                        std::size_t B_total,
                                                        std::size_t ne,
                                                        std::size_t C,
                                                        const T* prenorm,
                                                        const T* P,
                                                        const net::FirNodusFormerWavefunction::ScaleRef* sref,
                                                        const T* dy_in,
                                                        const T* tanh_saved,
                                                        const T* skip_in,
                                                        const T* g0_in,
                                                        const T* g0_scale,
                                                        T* dz_out,
                                                        T* dx_skip_out,
                                                        T* dg0_acc,
                                                        T* eff_grad_acc,
                                                        DeviceMatrixView<T> spring_buf,
                                                        DeviceKfacStats<T>* kfac_stats,
                                                        const T* linear_walker_weights) {
  const std::size_t rows = B_c * ne;
  if (rows == 0 || C == 0)
    return;
  DeviceArenaScope scope(arena);
  const bool use_layer_norm = (sref != nullptr);
  T* inv_rms = use_layer_norm ? arena.alloc<T>(rows) : nullptr;
  const T* norm_scale = use_layer_norm ? (P + sref->off) : nullptr;
  detail_fir::launch_fused_rmsnorm_tanh_res_g0_vjp<T>(ctx, prenorm, norm_scale, dy_in, tanh_saved, skip_in, g0_in,
                                                      g0_scale, inv_rms, dz_out, dx_skip_out, dg0_acc, rows, C);
  if (!use_layer_norm)
    return;
  T* dgamma_b = arena.alloc<T>(B_c * C);
  const dim3 dgrid(static_cast<unsigned int>(B_c), static_cast<unsigned int>((C + 31) / 32));
  const dim3 dblk(32, 8);
  rmsnorm_vjp_dgamma_per_walker_2d_kernel<T>
      <<<dgrid, dblk, 0, ctx.stream()>>>(B_c, ne, C, prenorm, dy_in, inv_rms, dgamma_b);
  FERMINET_CUDA_LAUNCH_CHECK();
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dgamma_b, sref->off, C, linear_walker_weights,
                                           eff_grad_acc, spring_buf, kfac_stats, sref->blk_idx);
}

template <typename T>
__global__ __launch_bounds__(256) void g0_scale_per_walker_grad_2d_kernel(std::size_t B_c,
                                                                          std::size_t ne,
                                                                          std::size_t C,
                                                                          const T* __restrict__ dg_pre,
                                                                          const T* __restrict__ g0,
                                                                          T* __restrict__ dg0_scale_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  const std::size_t c = static_cast<std::size_t>(blockIdx.y) * 32 + static_cast<std::size_t>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tx = static_cast<int>(threadIdx.x);
  if (b >= B_c)
    return;

  T acc = T(0);
  if (c < C) {
    const std::size_t base = b * ne;
    for (std::size_t i = static_cast<std::size_t>(ty); i < ne; i += 8) {
      const std::size_t bi = base + i;
      acc = fir_math::fma_t(dg_pre[bi * C + c], g0[bi * C + c], acc);
    }
  }
  __shared__ T s_acc[8][33];
  s_acc[ty][tx] = acc;
  __syncthreads();
  if (ty == 0 && c < C) {
    dg0_scale_b_out[b * C + c] = (s_acc[0][tx] + s_acc[1][tx]) + (s_acc[2][tx] + s_acc[3][tx]) +
                                 (s_acc[4][tx] + s_acc[5][tx]) + (s_acc[6][tx] + s_acc[7][tx]);
  }
}

template <typename T>
inline void launch_g0_scale_per_walker_grad(CudaContext& ctx,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t C,
                                            const T* dg_pre,
                                            const T* g0,
                                            T* dg0_scale_b_out) {
  if (B_c == 0 || C == 0)
    return;
  const dim3 grid(static_cast<unsigned int>(B_c), static_cast<unsigned int>((C + 31) / 32));
  const dim3 blk(32, 8);
  g0_scale_per_walker_grad_2d_kernel<T><<<grid, blk, 0, ctx.stream()>>>(B_c, ne, C, dg_pre, g0, dg0_scale_b_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
__global__ void add_bias_rows_inplace_kernel(std::size_t rows,
                                             std::size_t cols,
                                             const T* __restrict__ bias,
                                             T* __restrict__ mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < rows * cols)
    mat[idx] += ldg_t(bias + (idx % cols));
}

template <typename T>
__global__ void scale_dV_by_weights_kernel(std::size_t B_c,
                                           std::size_t K_det,
                                           std::size_t rn,
                                           const double* __restrict__ det_weights,
                                           const T* __restrict__ walker_weights,
                                           T* __restrict__ dV_inout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * K_det * rn)
    return;
  const std::size_t m = idx / rn;
  const std::size_t b = m / K_det;
  const double w = det_weights[m] * ((walker_weights != nullptr) ? static_cast<double>(walker_weights[b]) : 1.0);
  dV_inout[idx] = (w == 0.0) ? T(0) : static_cast<T>(w * static_cast<double>(dV_inout[idx]));
}

template <typename T>
__global__ void copy_vec_with_scale_kernel(std::size_t n, T scale, const T* __restrict__ src, T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n)
    dst[idx] = scale * src[idx];
}

// =============================================================================
// Round-3 Split-K NT-GEMM, Shared KFAC (A, G), and Fused QKV VJP Helpers
// =============================================================================

inline int fir_splitk_env_mode() noexcept {
  static const int mode = []() {
    const char* s = std::getenv("FIR_SPLITK_MODE");
    if (s == nullptr || s[0] == '\0')
      return -1;  // -1=auto (FP64 S=8, FP32 off), 0=off, 1=S=4, 2=S=8
    return std::atoi(s);
  }();
  return mode;
}

template <typename T>
__global__ __launch_bounds__(256) void reduce_splitk_accum_2d_kernel(std::size_t S,
                                                                     std::size_t M,
                                                                     std::size_t N,
                                                                     std::size_t ldt,
                                                                     const T* __restrict__ tmp,
                                                                     T* __restrict__ dst,
                                                                     std::size_t ldc,
                                                                     bool accum_dst,
                                                                     T* __restrict__ save_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = M * N;
  if (idx >= tot)
    return;
  const std::size_t r = idx / N;
  const std::size_t c = idx - r * N;
  const std::size_t slice_stride = M * ldt;
  const std::size_t off = r * ldt + c;
  T sum = T(0);
  for (std::size_t s = 0; s < S; ++s) {
    sum += tmp[s * slice_stride + off];
  }
  if (dst != nullptr) {
    T& d = dst[r * ldc + c];
    d = accum_dst ? (d + sum) : sum;
  }
  if (save_out != nullptr) {
    save_out[idx] = sum;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void add_2d_contig_to_view_kernel(std::size_t M,
                                                                    std::size_t N,
                                                                    const T* __restrict__ src,
                                                                    T* __restrict__ dst,
                                                                    std::size_t ldc,
                                                                    bool accum_dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M * N)
    return;
  const std::size_t r = idx / N;
  const std::size_t c = idx - r * N;
  T& d = dst[r * ldc + c];
  d = accum_dst ? (d + src[idx]) : src[idx];
}

template <typename T>
__global__ __launch_bounds__(256) void accum_scaled_vec_kernel(std::size_t n,
                                                               T scale,
                                                               const T* __restrict__ src,
                                                               T* __restrict__ dst,
                                                               bool accum) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  const T v = scale * src[idx];
  dst[idx] = accum ? (dst[idx] + v) : v;
}

template <typename T>
__global__ __launch_bounds__(256) void fir_kfac_bias_border_scatter_kernel(const T* __restrict__ col_mean,
                                                                           std::size_t cin,
                                                                           DeviceMatrixView<T> A_acc,
                                                                           T scale_a) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i > cin)
    return;
  if (i == cin) {
    A_acc(cin, cin) += scale_a;
    return;
  }
  const T v = col_mean[i];
  A_acc(i, cin) += v;
  A_acc(cin, i) += v;
}

template <typename T>
__global__ __launch_bounds__(256) void fir_scale_walker_rows_kernel(ConstDeviceMatrixView<T> src,
                                                                    const T* __restrict__ walker_weights,
                                                                    std::size_t B,
                                                                    std::size_t T_tok,
                                                                    T* __restrict__ dst) {
  const std::size_t Cout = src.cols();
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B * T_tok * Cout;
  if (idx >= tot)
    return;
  const std::size_t bt = idx / Cout;
  const std::size_t c = idx - bt * Cout;
  const std::size_t b = bt / T_tok;
  dst[idx] = ldg_t(walker_weights + b) * src(bt, c);
}

template <typename T>
__global__ __launch_bounds__(256) void scale_walker_rows_inplace_copy_head_kernel(std::size_t B,
                                                                                  std::size_t T_tok,
                                                                                  std::size_t C_tot,
                                                                                  std::size_t C_head,
                                                                                  const T* __restrict__ walker_weights,
                                                                                  T* __restrict__ mat,
                                                                                  T* __restrict__ head_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot = B * T_tok * C_tot;
  if (idx >= tot)
    return;
  const std::size_t bt = idx / C_tot;
  const std::size_t c = idx - bt * C_tot;
  const std::size_t b = bt / T_tok;
  const T v = ldg_t(walker_weights + b) * mat[idx];
  mat[idx] = v;
  if (head_out != nullptr && c < C_head) {
    head_out[bt * C_head + c] = v;
  }
}

template <typename T>
__global__ __launch_bounds__(256) void pack_3cols_kernel(std::size_t rows,
                                                         std::size_t c0,
                                                         std::size_t c1,
                                                         std::size_t c2,
                                                         const T* __restrict__ a,
                                                         const T* __restrict__ b,
                                                         const T* __restrict__ d,
                                                         T* __restrict__ out) {
  const std::size_t c_tot = c0 + c1 + c2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * c_tot)
    return;
  const std::size_t r = idx / c_tot;
  const std::size_t c = idx - r * c_tot;
  if (c < c0) {
    out[idx] = a[r * c0 + c];
  } else if (c < c0 + c1) {
    out[idx] = b[r * c1 + (c - c0)];
  } else {
    out[idx] = d[r * c2 + (c - c0 - c1)];
  }
}

template <typename T>
__global__ __launch_bounds__(256) void scatter_add_3cols_kernel(std::size_t rows,
                                                                std::size_t c0,
                                                                std::size_t c1,
                                                                std::size_t c2,
                                                                const T* __restrict__ src,
                                                                T* __restrict__ out0,
                                                                T* __restrict__ out1,
                                                                T* __restrict__ out2) {
  const std::size_t c_tot = c0 + c1 + c2;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * c_tot)
    return;
  const std::size_t r = idx / c_tot;
  const std::size_t c = idx - r * c_tot;
  const T v = src[idx];
  if (c < c0) {
    out0[r * c0 + c] += v;
  } else if (c < c0 + c1) {
    out1[r * c1 + (c - c0)] += v;
  } else {
    out2[r * c2 + (c - c0 - c1)] += v;
  }
}

template <typename T>
inline bool is_cublas_aligned4(const T* ptr, std::size_t ld) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) % (4 * sizeof(T)) == 0) && ((ld % 4) == 0);
}

template <typename T>
inline std::size_t choose_splitk_slices(std::size_t M, std::size_t N, std::size_t K, std::size_t ldt) noexcept {
  const int raw_mode = fir_splitk_env_mode();
  const int mode = (raw_mode < 0) ? (std::is_same_v<T, double> ? 2 : 0) : raw_mode;
  if (mode <= 0 || K < 1024 || M == 0 || N == 0)
    return 1;
  const std::size_t tiles = ((M + 31) / 32) * ((N + 31) / 32);
  if (M > 512 || N > 512 || tiles >= 108)
    return 1;
  if constexpr (std::is_same_v<T, float>) {
    if (mode == 1 && M * N > 256 * 64)
      return 1;
  }
  const std::size_t target_ctas = (mode == 2) ? 512u : 256u;
  std::size_t S = (target_ctas + tiles - 1) / tiles;
  S = std::min<std::size_t>(S, 16);
  S = std::min<std::size_t>(S, K / 256);
  const std::size_t slice_bytes = M * ldt * sizeof(T);
  if (slice_bytes > 0) {
    S = std::min<std::size_t>(S, (8ULL << 20) / slice_bytes);
  }
  return (S >= 2) ? S : 1;
}

/// Computes `dst = (accum_dst ? dst : 0) + alpha * A^T @ B` (`A [K, M]`, `B [K, N]`, `dst [M, N]`),
/// using Split-K `gemm_strided_batched` when `[M, N]` under-occupies A100 SMs and optionally
/// saving the un-accumulated `[M, N]` chunk result to contiguous `save_out`.
template <typename T>
inline void fir_splitk_nt_gemm(CudaContext& ctx,
                               DeviceArena& arena,
                               ConstDeviceMatrixView<T> A,
                               ConstDeviceMatrixView<T> B,
                               DeviceMatrixView<T> dst,
                               T alpha,
                               bool accum_dst,
                               T* save_out = nullptr) {
  const std::size_t K = A.rows();
  const std::size_t M = A.cols();
  const std::size_t N = B.cols();
  if (M == 0 || N == 0)
    return;
  if (K == 0) {
    if (!dst.empty() && !accum_dst) {
      FERMINET_CUDA_CHECK(cudaMemset2DAsync(dst.data(), dst.ld() * sizeof(T), 0, N * sizeof(T), M, ctx.stream()));
    }
    if (save_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(save_out, 0, M * N * sizeof(T), ctx.stream()));
    }
    return;
  }

  const std::size_t ldt = (N + 3u) & ~std::size_t(3u);
  const std::size_t S = choose_splitk_slices<T>(M, N, K, ldt);

  if (S >= 2) {
    const std::size_t k_base = (K / S) & ~std::size_t(15u);
    if (k_base >= 16) {
      DeviceArenaScope sk_scope(arena);
      T* tmp = arena.alloc<T>(S * M * ldt);
      const long long stride_a = static_cast<long long>(k_base * A.ld());
      const long long stride_b = static_cast<long long>(k_base * B.ld());
      const long long stride_c = static_cast<long long>(M * ldt);
      blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, M, N, k_base, alpha,
                                    A.data(), A.ld(), stride_a, B.data(), B.ld(), stride_b, T(0), tmp, ldt, stride_c,
                                    S);
      const std::size_t k_done = S * k_base;
      if (k_done < K) {
        const std::size_t k_rem = K - k_done;
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(A.data() + k_done * A.ld(), k_rem, M, A.ld()),
                      ConstDeviceMatrixView<T>(B.data() + k_done * B.ld(), k_rem, N, B.ld()),
                      DeviceMatrixView<T>(tmp, M, N, ldt), alpha, T(1), blas::Transpose::kTrans,
                      blas::Transpose::kNoTrans);
      }
      reduce_splitk_accum_2d_kernel<T><<<static_cast<unsigned int>((M * N + 255) / 256), 256, 0, ctx.stream()>>>(
          S, M, N, ldt, tmp, dst.empty() ? nullptr : dst.data(), dst.ld(), accum_dst, save_out);
      FERMINET_CUDA_LAUNCH_CHECK();
      return;
    }
  }

  const bool need_aligned_tmp =
      (save_out != nullptr) || dst.empty() ||
      (std::is_same_v<T, float> && K >= 64 && M * N >= 128 && is_cublas_aligned4(A.data(), A.ld()) &&
       is_cublas_aligned4(B.data(), B.ld()) && !is_cublas_aligned4(dst.data(), dst.ld()));
  if (need_aligned_tmp) {
    DeviceArenaScope tmp_scope(arena);
    T* tmp = arena.alloc<T>(M * ldt);
    blas::gemm<T>(ctx, A, B, DeviceMatrixView<T>(tmp, M, N, ldt), alpha, T(0), blas::Transpose::kTrans,
                  blas::Transpose::kNoTrans);
    reduce_splitk_accum_2d_kernel<T><<<static_cast<unsigned int>((M * N + 255) / 256), 256, 0, ctx.stream()>>>(
        1, M, N, ldt, tmp, dst.empty() ? nullptr : dst.data(), dst.ld(), accum_dst, save_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    blas::gemm<T>(ctx, A, B, dst, alpha, accum_dst ? T(1) : T(0), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
  }
}

/// Fast FiR linear VJP + KFAC with Split-K NT-GEMMs and optional precomputed `(A, mean, G, dY_w)` reuse.
template <typename T>
inline void fir_linear_vjp_fast(CudaContext& ctx,
                                DeviceArena& arena,
                                std::size_t B_c,
                                std::size_t B_total,
                                std::size_t num_tokens,
                                ConstDeviceMatrixView<T> X,
                                ConstDeviceMatrixView<T> W,
                                ConstDeviceMatrixView<T> dY,
                                DeviceMatrixView<T> dX,
                                DeviceMatrixView<T> dW,
                                T* d_db,
                                bool accumulate_params,
                                bool accumulate_dx,
                                DeviceKfacStats<T>* kfac_stats,
                                std::size_t blk_idx,
                                bool has_bias,
                                DeviceMatrixView<T> spring_dO,
                                std::size_t off_w,
                                std::size_t off_b,
                                const T* d_walker_weights,
                                const T* pre_A_ww = nullptr,
                                const T* pre_A_mean = nullptr,
                                const T* pre_G = nullptr,
                                ConstDeviceMatrixView<T> pre_dY_w = {},
                                T* save_A_ww_out = nullptr,
                                T* save_A_mean_out = nullptr,
                                T* save_G_out = nullptr,
                                T* save_dY_w_out = nullptr) {
  if (B_c == 0 || num_tokens == 0)
    return;
  if (!spring_dO.empty()) {
    detail::linear_vjp_chunked<T>(ctx, B_c, B_total, num_tokens, X, W, dY, dX, dW, d_db, accumulate_params,
                                  accumulate_dx, kfac_stats, blk_idx, has_bias, spring_dO, off_w, off_b,
                                  d_walker_weights);
    return;
  }

  const std::size_t BT = B_c * num_tokens;
  const std::size_t Cin = W.rows();
  const std::size_t Cout = W.cols();
  DeviceArenaScope scope(arena);

  // 1. KFAC `(A, G)` with sharing & Split-K NT-GEMM / SYRK.
  if (kfac_stats != nullptr && blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[blk_idx].has_kronecker()) {
    auto& kp = (*kfac_stats)[blk_idx].kron[0];
    const T kfac_scale = (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total)) : T(1);
    const T inv_bt = kfac_scale / static_cast<T>(BT);

    DeviceMatrixView<T> kfac_A = kp.A_view();
    if (!kfac_A.empty()) {
      DeviceMatrixView<T> A_ww = kfac_A.submatrix(0, 0, Cin, Cin);
      if (pre_A_ww != nullptr) {
        add_2d_contig_to_view_kernel<T><<<static_cast<unsigned int>((Cin * Cin + 255) / 256), 256, 0, ctx.stream()>>>(
            Cin, Cin, pre_A_ww, A_ww.data(), A_ww.ld(), true);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (save_A_ww_out != nullptr && save_A_ww_out != pre_A_ww) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(save_A_ww_out, pre_A_ww, Cin * Cin * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else {
        fir_splitk_nt_gemm<T>(ctx, arena, X, X, A_ww, inv_bt, true, save_A_ww_out);
      }
      if (has_bias) {
        const T* mean_ptr = pre_A_mean;
        if (mean_ptr == nullptr) {
          T* m_dst = (save_A_mean_out != nullptr) ? save_A_mean_out : arena.alloc<T>(Cin);
          blas::gemv<T>(ctx, blas::Transpose::kTrans, BT, Cin, inv_bt, X.data(), X.ld(), ctx.ones_ptr<T>(BT), T(0),
                        m_dst);
          mean_ptr = m_dst;
        } else if (save_A_mean_out != nullptr && save_A_mean_out != pre_A_mean) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(save_A_mean_out, pre_A_mean, Cin * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        fir_kfac_bias_border_scatter_kernel<T>
            <<<static_cast<unsigned int>((Cin + 256) / 256), 256, 0, ctx.stream()>>>(mean_ptr, Cin, kfac_A, kfac_scale);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    DeviceMatrixView<T> kfac_G = kp.G_view();
    if (!kfac_G.empty()) {
      const T two_inv_bt = (T(2) * kfac_scale) / static_cast<T>(BT);
      if (pre_G != nullptr) {
        add_2d_contig_to_view_kernel<T><<<static_cast<unsigned int>((Cout * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
            Cout, Cout, pre_G, kfac_G.data(), kfac_G.ld(), true);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (save_G_out != nullptr && save_G_out != pre_G) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(save_G_out, pre_G, Cout * Cout * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (Cout >= 1024 && kfac_G.rows() == Cout && kfac_G.cols() == Cout && save_G_out == nullptr) {
        if constexpr (std::is_same_v<T, float>) {
          if (BT >= 64 && is_cublas_aligned4(dY.data(), dY.ld()) && !is_cublas_aligned4(kfac_G.data(), kfac_G.ld())) {
            DeviceArenaScope g_scope(arena);
            const std::size_t g_ld = (Cout + 3u) & ~std::size_t(3u);
            float* g_tmp = arena.alloc<float>(Cout * g_ld);
            blas::syrk<float>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY.data(), dY.ld(), 0.0f, g_tmp,
                              g_ld);
            reduce_splitk_accum_2d_kernel<float>
                <<<static_cast<unsigned int>((Cout * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
                    1, Cout, Cout, g_ld, g_tmp, kfac_G.data(), kfac_G.ld(), true, nullptr);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            blas::syrk<T>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY.data(), dY.ld(), T(1), kfac_G.data(),
                          kfac_G.ld());
          }
        } else {
          blas::syrk<T>(ctx, blas::Transpose::kTrans, Cout, BT, two_inv_bt, dY.data(), dY.ld(), T(1), kfac_G.data(),
                        kfac_G.ld());
        }
      } else {
        fir_splitk_nt_gemm<T>(ctx, arena, dY, dY, kfac_G, two_inv_bt, true, save_G_out);
      }
    }
  }

  // 2. Parameter gradients `dW` & `db` (walker-weighted when `d_walker_weights != nullptr`).
  if (!dW.empty() || d_db != nullptr) {
    ConstDeviceMatrixView<T> dY_param = (!pre_dY_w.empty()) ? pre_dY_w : dY;
    if (pre_dY_w.empty() && d_walker_weights != nullptr) {
      T* d_dy_w = (save_dY_w_out != nullptr) ? save_dY_w_out : arena.alloc<T>(BT * Cout);
      fir_scale_walker_rows_kernel<T><<<static_cast<unsigned int>((BT * Cout + 255) / 256), 256, 0, ctx.stream()>>>(
          dY, d_walker_weights, B_c, num_tokens, d_dy_w);
      FERMINET_CUDA_LAUNCH_CHECK();
      dY_param = ConstDeviceMatrixView<T>(d_dy_w, BT, Cout, Cout);
    }
    if (!dW.empty()) {
      fir_splitk_nt_gemm<T>(ctx, arena, X, dY_param, dW, T(1), accumulate_params, nullptr);
    }
    if (d_db != nullptr) {
      blas::gemv<T>(ctx, blas::Transpose::kTrans, BT, Cout, T(1), dY_param.data(), dY_param.ld(), ctx.ones_ptr<T>(BT),
                    accumulate_params ? T(1) : T(0), d_db);
    }
  }

  // 3. Downstream input sensitivity `dX = dY @ W^T`.
  if (!dX.empty()) {
    if constexpr (std::is_same_v<T, float>) {
      if (BT >= 64 && Cin * Cout >= 128 && is_cublas_aligned4(dY.data(), dY.ld()) &&
          is_cublas_aligned4(dX.data(), dX.ld()) && !is_cublas_aligned4(W.data(), W.ld())) {
        DeviceArenaScope w_scope(arena);
        const std::size_t w_ld = (Cout + 3u) & ~std::size_t(3u);
        float* w_tmp = arena.alloc<float>(Cin * w_ld);
        add_2d_contig_to_view_kernel<float>
            <<<static_cast<unsigned int>((Cin * Cout + 255) / 256), 256, 0, ctx.stream()>>>(Cin, Cout, W.data(), w_tmp,
                                                                                            w_ld, false);
        FERMINET_CUDA_LAUNCH_CHECK();
        blas::gemm<float>(ctx, dY, ConstDeviceMatrixView<float>(w_tmp, Cin, Cout, w_ld), dX, 1.0f,
                          accumulate_dx ? 1.0f : 0.0f, blas::Transpose::kNoTrans, blas::Transpose::kTrans);
      } else {
        blas::gemm<T>(ctx, dY, W, dX, T(1), accumulate_dx ? T(1) : T(0), blas::Transpose::kNoTrans,
                      blas::Transpose::kTrans);
      }
    } else {
      blas::gemm<T>(ctx, dY, W, dX, T(1), accumulate_dx ? T(1) : T(0), blas::Transpose::kNoTrans,
                    blas::Transpose::kTrans);
    }
  }
}

/// Fused VJP + KFAC for attention `(q_w, k_w, v_w)` sharing input `X = g_post_t`:
/// - Reuses `pre_A_g` (0 `KFAC A` GEMMs!) or computes `A_g` ONCE for all 3 blocks.
/// - Fuses `dX += dQ W_q^T + dK W_k^T + dV W_v^T` into ONE GEMM (`[BT, 2*d_qk+d_a]`).
/// - Fuses `[dW_q | dW_k | dW_v] = X^T @ [dQ_w | dK_w | dV_w]` into ONE Split-K GEMM.
template <typename T>
inline void fir_attn_qkv_vjp_fused(CudaContext& ctx,
                                   DeviceArena& arena,
                                   std::size_t B_c,
                                   std::size_t B_total,
                                   std::size_t ne,
                                   ConstDeviceMatrixView<T> g_post_t,
                                   const T* P,
                                   const net::FirNodusFormerWavefunction::LinearRef& q_ref,
                                   const net::FirNodusFormerWavefunction::LinearRef& k_ref,
                                   const net::FirNodusFormerWavefunction::LinearRef& v_ref,
                                   ConstDeviceMatrixView<T> dQ,
                                   ConstDeviceMatrixView<T> dK,
                                   ConstDeviceMatrixView<T> dV,
                                   DeviceMatrixView<T> dg_cur,
                                   T* eff_grad_acc,
                                   DeviceKfacStats<T>* kfac_stats,
                                   const T* linear_walker_weights,
                                   const T* pre_A_g,
                                   T* save_G_dQ_out = nullptr,
                                   T* save_dQ_w_out = nullptr) {
  const std::size_t BT = B_c * ne;
  const std::size_t d_g = g_post_t.cols();
  const std::size_t d_qk = dQ.cols();
  const std::size_t d_a = dV.cols();
  if (BT == 0 || d_g == 0 || d_qk == 0 || d_a == 0)
    return;
  DeviceArenaScope scope(arena);

  // 1. KFAC `(A, G)` for `(q_w, k_w, v_w)` sharing `A_g`!
  if (kfac_stats != nullptr) {
    const auto has_kron = [&](std::size_t blk) {
      return blk < kfac_stats->num_blocks() && (*kfac_stats)[blk].has_kronecker();
    };
    const bool hq = has_kron(q_ref.blk_idx);
    const bool hk = has_kron(k_ref.blk_idx);
    const bool hv = has_kron(v_ref.blk_idx);
    if (hq || hk || hv) {
      const T kfac_scale =
          (B_total > 0) ? static_cast<T>(static_cast<double>(B_c) / static_cast<double>(B_total)) : T(1);
      const T inv_bt = kfac_scale / static_cast<T>(BT);
      const T two_inv_bt = T(2) * inv_bt;

      const T* a_src = pre_A_g;
      if (a_src == nullptr) {
        T* a_tmp = arena.alloc<T>(d_g * d_g);
        fir_splitk_nt_gemm<T>(ctx, arena, g_post_t, g_post_t, DeviceMatrixView<T>{}, inv_bt, false, a_tmp);
        a_src = a_tmp;
      }
      auto accum_A = [&](std::size_t blk) {
        DeviceMatrixView<T> kA = (*kfac_stats)[blk].kron[0].A_view();
        if (!kA.empty()) {
          DeviceMatrixView<T> A_ww = kA.submatrix(0, 0, d_g, d_g);
          add_2d_contig_to_view_kernel<T><<<static_cast<unsigned int>((d_g * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              d_g, d_g, a_src, A_ww.data(), A_ww.ld(), true);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      };
      if (hq)
        accum_A(q_ref.blk_idx);
      if (hk)
        accum_A(k_ref.blk_idx);
      if (hv)
        accum_A(v_ref.blk_idx);

      if (hq) {
        DeviceMatrixView<T> kG = (*kfac_stats)[q_ref.blk_idx].kron[0].G_view();
        if (!kG.empty()) {
          fir_splitk_nt_gemm<T>(ctx, arena, dQ, dQ, kG, two_inv_bt, true, save_G_dQ_out);
        }
      }
      if (hk) {
        DeviceMatrixView<T> kG = (*kfac_stats)[k_ref.blk_idx].kron[0].G_view();
        if (!kG.empty()) {
          fir_splitk_nt_gemm<T>(ctx, arena, dK, dK, kG, two_inv_bt, true, nullptr);
        }
      }
      if (hv) {
        DeviceMatrixView<T> kG = (*kfac_stats)[v_ref.blk_idx].kron[0].G_view();
        if (!kG.empty()) {
          fir_splitk_nt_gemm<T>(ctx, arena, dV, dV, kG, two_inv_bt, true, nullptr);
        }
      }
    }
  }

  // 2. Pack `dQKV [BT, C_qkv]` and `W_qkv [d_g, C_qkv]` -> ONE `dX` GEMM into `dg_cur`!
  const std::size_t C_qkv = 2 * d_qk + d_a;
  DeviceMatrixView<T> dQKV = make_device_arena_matrix<T>(arena, BT, C_qkv);
  pack_3cols_kernel<T><<<static_cast<unsigned int>((BT * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
      BT, d_qk, d_qk, d_a, dQ.data(), dK.data(), dV.data(), dQKV.data());
  FERMINET_CUDA_LAUNCH_CHECK();
  {
    DeviceArenaScope w_scope(arena);
    DeviceMatrixView<T> W_qkv = make_device_arena_matrix<T>(arena, d_g, C_qkv);
    pack_3cols_kernel<T><<<static_cast<unsigned int>((d_g * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
        d_g, d_qk, d_qk, d_a, P + q_ref.off_w, P + k_ref.off_w, P + v_ref.off_w, W_qkv.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, dQKV, W_qkv, dg_cur, T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  }

  // 3. ONE Split-K `dW` GEMM for `(q_w, k_w, v_w)` (scaling `dQKV` in-place + saving `dQ_w` if asked)!
  if (eff_grad_acc != nullptr) {
    if (linear_walker_weights != nullptr) {
      scale_walker_rows_inplace_copy_head_kernel<T>
          <<<static_cast<unsigned int>((BT * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, C_qkv, d_qk, linear_walker_weights, dQKV.data(), save_dQ_w_out);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    DeviceMatrixView<T> dW_qkv = make_device_arena_matrix<T>(arena, d_g, C_qkv);
    fir_splitk_nt_gemm<T>(ctx, arena, g_post_t, dQKV, dW_qkv, T(1), false, nullptr);
    scatter_add_3cols_kernel<T><<<static_cast<unsigned int>((d_g * C_qkv + 255) / 256), 256, 0, ctx.stream()>>>(
        d_g, d_qk, d_qk, d_a, dW_qkv.data(), eff_grad_acc + q_ref.off_w, eff_grad_acc + k_ref.off_w,
        eff_grad_acc + v_ref.off_w);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

}  // namespace

template <typename T>
void GpuFirNodusFormer<T>::eval_param_grad_chunk(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t B_total,
                                                 const T* d_R_c,
                                                 const T* d_weights_c,
                                                 T* d_grad_params_acc,
                                                 bool first_chunk,
                                                 DeviceMatrixView<T> d_spring_O_c,
                                                 DeviceKfacStats<T>* kfac_stats,
                                                 T* d_sign_c,
                                                 T* d_log_abs_c,
                                                 TapeLevel reuse_level,
                                                 std::size_t offset,
                                                 const FirCsrChunk* cached_csr) const {
  (void)first_chunk;
  if (B_c == 0)
    return;

  DeviceArena& arena = ctx.arena();
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t K_det = cfg_.determinants;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_start = s_idx * K_det;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();

  const bool has_caller_spring = !d_spring_O_c.empty();
  const bool unit_seed_kfac_only = (!has_caller_spring && kfac_stats != nullptr);
  const bool use_unit_seed = has_caller_spring || unit_seed_kfac_only;
  const T* slater_weights = use_unit_seed ? nullptr : d_weights_c;
  const T* linear_walker_weights = unit_seed_kfac_only ? d_weights_c : nullptr;
  T* eff_grad_acc = has_caller_spring ? nullptr : d_grad_params_acc;
  DeviceMatrixView<T> spring_buf = d_spring_O_c;
  const bool need_any_vjp = (d_grad_params_acc != nullptr) || has_caller_spring || (kfac_stats != nullptr);

  const bool reuse_bb = (reuse_level == TapeLevel::kBackbone || reuse_level == TapeLevel::kFull);
  const bool reuse_sl = (reuse_level == TapeLevel::kSlater || reuse_level == TapeLevel::kFull);
  if (reuse_bb) {
    checkpoint_stats_.reused_walkers += B_c;
  } else {
    checkpoint_stats_.replayed_backbones += B_c;
  }

  if (has_caller_spring) {
    FERMINET_CUDA_CHECK(cudaMemset2DAsync(spring_buf.data(), spring_buf.ld() * sizeof(T), 0,
                                          spring_buf.cols() * sizeof(T), spring_buf.rows(), ctx.stream()));
  }

  const bool need_sep_jas = lay_.nj.enabled && !lay_.share_ee_jastrow_graph;
  const unsigned vjp_m = this->vjp_mode(kfac_stats, d_spring_O_c, d_grad_params_acc, reuse_bb);
  const bool probe_wc = (this->walker_bytes_[this->Vjp][vjp_m] == 0 && B_c == 1);
  fir_nbr::ExactCsrGraphs g{};
  if (cached_csr != nullptr) {
    g.B_c = cached_csr->B_c;
    g.ne = ne;
    g.na = na;
    g.E_dir_total = g.E_dir_alloc = cached_csr->E_dir_total;
    g.E_u_total = g.E_u_alloc = cached_csr->E_u_total;
    g.E_en_total = g.E_en_alloc = cached_csr->E_en_total;
    g.E_jas_dir_total = g.E_jas_dir_alloc = cached_csr->E_jas_dir_total;
    g.E_jas_u_total = g.E_jas_u_alloc = cached_csr->E_jas_u_total;
    g.ch0_n_el = cached_csr->ch0_n_el;
    g.n_nb_ch0 = cached_csr->n_nb_ch0;
    g.n_nb_ch1 = cached_csr->n_nb_ch1;
    g.has_en_cutoff = cached_csr->has_en_cutoff;
    g.has_sep_jas = cached_csr->has_sep_jas;
    g.ee_row_ptr = cached_csr->ee_row_ptr;
    g.ee_col_idx = cached_csr->ee_col_idx;
    g.ee_edge_w = cached_csr->ee_edge_w;
    g.ee_edge_src = cached_csr->ee_edge_src;
    g.ee_rev_edge = cached_csr->ee_rev_edge;
    g.ee_edge_to_upair = cached_csr->ee_edge_to_upair;
    g.ee_u_row_ptr = cached_csr->ee_u_row_ptr;
    g.ee_upair_w = cached_csr->ee_upair_w;
    g.ee_upair_ab = cached_csr->ee_upair_ab;
    g.ee_upair_to_fwd = cached_csr->ee_upair_to_fwd;
    g.en_row_ptr = cached_csr->en_row_ptr;
    g.en_col_idx = cached_csr->en_col_idx;
    g.en_edge_bi = cached_csr->en_edge_bi;
    g.jas_row_ptr = cached_csr->jas_row_ptr;
    g.jas_col_idx = cached_csr->jas_col_idx;
    g.jas_edge_to_upair = cached_csr->jas_edge_to_upair;
    g.jas_u_row_ptr = cached_csr->jas_u_row_ptr;
    g.jas_upair_w = cached_csr->jas_upair_w;
    g.jas_upair_ab = cached_csr->jas_upair_ab;
  } else {
    g = fir_nbr::build_exact_csr_graphs<T>(
        ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_, cfg_.ee_cutoff,
        cfg_.en_cutoff, lay_.effective_jastrow_cutoff, need_sep_jas, d_R_c, d_atoms_.data(), probe_wc);
  }

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  const bool need_ae = (na > 0) && (need_any_vjp || !reuse_sl);
  T* d_ae = (need_ae && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = need_ae ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (need_ae) {
    fir_nbr::build_raw_ae_kernel<T><<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // Active-edge unordered pair RBFs + cutoff `c_val_u` + single fused `B_u_all`
  const std::size_t B_stride = (1 + n_dense) * H;
  const bool need_ee_rbf = (!reuse_bb || need_any_vjp || (lay_.nj.enabled && !need_sep_jas));
  const bool need_B_u = (!reuse_bb || need_any_vjp);
  T* pair_f_ee_u = (need_ee_rbf && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (need_ee_rbf && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (need_B_u && g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (need_ee_rbf && g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0, ctx.stream()>>>(
            g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(), g.ee_upair_w, g.ee_upair_ab,
            pair_f_ee_u, nullptr, c_val_ee_u);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (need_B_u) {
      DeviceArenaScope pw_scope(arena);
      ScopedHighPrecisionMatmul pw_hp(ctx);
      T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                    ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                    DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
    }
  }

  T* pair_f_jas_u = pair_f_ee_u;
  if (need_sep_jas && g.E_jas_u_alloc > 0) {
    pair_f_jas_u = arena.alloc<T>(g.E_jas_u_alloc * fir_math::kPairFeatDim);
    if (g.E_jas_u_total > 0) {
      fir_nbr::build_active_upair_rbf_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_jas_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_jas_u_total, ne, static_cast<T>(lay_.effective_jastrow_cutoff), d_R_c, d_spins_.data(), g.jas_upair_w,
              g.jas_upair_ab, pair_f_jas_u, nullptr, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  // 1e input features & embedding `g0` + Forward Backbone (skipped cleanly on JetTape hit!)
  const std::size_t L = cfg_.num_layers;
  T* f_en_val = nullptr;
  DeviceMatrixView<T> feat_dense{};
  ConstDeviceMatrixView<T> g0_view{};

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y;
  std::vector<DeviceMatrixView<T>> g_prenorm, g_post;
  DeviceMatrixView<T> q0{}, k0{}, v0{}, a0_prenorm{};
  T* alpha_self0 = nullptr;
  T* alpha_edge0 = nullptr;
  std::vector<DeviceMatrixView<T>> da_in, dq_mat, dk_mat, dv_mat, da_after_attn, da_prenorm;
  std::vector<T*> d_alpha_self, d_alpha_edge;

  ConstDeviceMatrixView<T> g_final{};
  ConstDeviceMatrixView<T> a_cur_view{};

  if (reuse_bb) {
    g0_view = ConstDeviceMatrixView<T>(tape_.g0.data() + offset * ne * d_g, B_c * ne, d_g);
    g_final = ConstDeviceMatrixView<T>(tape_.layers[L - 1].post.data() + offset * ne * d_g, B_c * ne, d_g);
    a_cur_view = ConstDeviceMatrixView<T>(tape_.a_post[n_dense].data() + offset * ne * d_a, B_c * ne, d_a);
  } else {
    f_en_val = (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
    if (!g.has_en_cutoff)
      feat_dense = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
    DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    if (g.has_en_cutoff) {
      if (g.E_en_total > 0) {
        fir_nbr::eval_en_feat_csr_kernel<T>
            <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_edge_bi, g.en_col_idx,
                f_en_val, nullptr, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      fir_nbr::sparse_embed_primal_csr_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr, g.en_col_idx, f_en_val,
              P + lay_.embed.off_w, g0.data());
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      fir_nbr::build_dense_1e_feat_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features, d_R_c, d_atoms_.data(),
              d_spins_.data(), z_ptr, feat_dense.data());
      FERMINET_CUDA_LAUNCH_CHECK();
      blas::gemm<T>(ctx, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
    }
    g0_view = g0;

    mlp_y.resize(L);
    g_prenorm.resize(L);
    g_post.resize(L);
    q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    alpha_self0 = arena.alloc<T>(B_c * ne * H);
    alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
    a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    da_in.resize(n_dense);
    dq_mat.resize(n_dense);
    dk_mat.resize(n_dense);
    dv_mat.resize(n_dense);
    d_alpha_self.assign(n_dense, nullptr);
    d_alpha_edge.assign(n_dense, nullptr);
    da_after_attn.resize(n_dense);
    da_prenorm.resize(n_dense);

    DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> tmp_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < L; ++t) {
      ConstDeviceMatrixView<T> g_in = (t == 0) ? g0_view : ConstDeviceMatrixView<T>(g_post[t - 1]);
      const std::size_t n_mlp = lay_.mlp[t].size();
      mlp_y[t].resize((n_mlp > 1) ? (n_mlp - 1) : 0);
      g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

      if (n_mlp == 0) {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      } else {
        ConstDeviceMatrixView<T> z = g_in;
        for (std::size_t p = 0; p < n_mlp; ++p) {
          const auto& mr = lay_.mlp[t][p];
          if (p + 1 < n_mlp) {
            mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
            blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), mlp_y[t][p]);
            detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
            z = mlp_y[t][p];
          } else {
            blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), tmp_g);
            const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
            const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
            detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(
                ctx, g_in.data(), tmp_g.data(), P + mr.off_b, g0_view.data(), gs_ptr, ns_ptr, nullptr,
                cfg_.use_layer_norm ? g_prenorm[t].data() : nullptr, g_post[t].data(), B_c * ne, d_g);
          }
        }
      }

      if (t == 0) {
        const auto& a0 = lay_.attn_l0;
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post[0], W_qk, qk_mat);
          detail_fir::launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, q0.data(), k0.data());
        } else {
          blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0, inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
        }
        blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
        fir_attn::launch_fir_attn_primal_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(),
                                                k0.data(), v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(),
                                                alpha_self0, alpha_edge0, nullptr);
        if (cfg_.use_layer_norm) {
          detail_fir::launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                               d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(), a_cur.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        da_in[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
        d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
        da_after_attn[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post[t], W_qk, qk_mat);
          detail_fir::launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_mat[d_idx].data(),
                                         dk_mat[d_idx].data());
        } else {
          blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx],
                        inv_sqrt_qk, T(0));
          blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
        }
        blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_mat[d_idx],
                      inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        fir_attn::launch_fir_attn_primal_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
                                                dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(),
                                                B_u_all, c_val_ee_u, da_after_attn[d_idx].data(), d_alpha_self[d_idx],
                                                d_alpha_edge[d_idx], nullptr);

        const auto& dm = lay_.dense_mlp[d_idx];
        blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
        blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                      T(1));
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, da_after_attn[d_idx].data(), tmp_a.data(),
                                                               P + dm.off_b_a, nullptr, nullptr, ns_a, nullptr,
                                                               da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
    g_final = g_post[L - 1];
    a_cur_view = a_cur;
  }

  // Active-state orbitals, low-rank Slater LU+inv (or JetTape reuse!), and Three-Term Jastrows
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_mats = B_c * K_det;
  DeviceMatrixView<T> dg_cur = need_any_vjp ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : DeviceMatrixView<T>{};
  DeviceMatrixView<T> da_cur = need_any_vjp ? make_device_arena_matrix<T>(arena, B_c * ne, d_a) : DeviceMatrixView<T>{};
  if (need_any_vjp) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));
  }

  // Shared KFAC `A(g_post[t])` & `col_mean(g_post[t])` carried across layers (eliminates 11
  // redundant `[d_g, d_g]` KFAC-A GEMMs/chunk across `orbital_1e`, `dense_steps`, `attn_l0`, `mlp`!).
  const bool share_kfac_g = (need_any_vjp && kfac_stats != nullptr && spring_buf.empty() && d_g > 0);
  T* A_next_g_post = share_kfac_g ? arena.alloc<T>(d_g * d_g) : nullptr;
  T* mean_next_g_post = share_kfac_g ? arena.alloc<T>(d_g) : nullptr;
  bool o1_partition_ok = (A_next_g_post != nullptr && n_ch > 0 && ne > 0);
  bool o1_all_bias = o1_partition_ok;
  if (o1_partition_ok) {
    std::size_t expected_off = 0;
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const auto& o1_ref = lay_.orbital_1e[ch];
      if (ns == 0 || s0 != expected_off || o1_ref.blk_idx >= kfac_stats->num_blocks() ||
          !(*kfac_stats)[o1_ref.blk_idx].has_kronecker()) {
        o1_partition_ok = false;
        break;
      }
      if (!o1_ref.has_bias)
        o1_all_bias = false;
      expected_off += ns;
    }
    if (expected_off != ne)
      o1_partition_ok = false;
    if (!o1_partition_ok)
      o1_all_bias = false;
  }

  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    DeviceArenaScope sl_scope(arena);
    std::vector<DeviceMatrixView<T>> g_ch_v, a_ch_v, o1_pre_env, olr_lin, env1_saved, envr_saved;
    const T* v_act = P + lay_.off_lowrank_v + k_start * rank * ne;
    T* full_A = nullptr;
    const T* invT_ro = nullptr;
    const T* plr_ptr = nullptr;
    const double* signs_k = nullptr;
    const double* logdets_k = nullptr;
    double* det_weights = need_any_vjp ? arena.alloc<double>(M_mats) : nullptr;

    if (!reuse_sl) {
      checkpoint_stats_.refactored_matrices += M_mats;
      g_ch_v.resize(n_ch);
      a_ch_v.resize(n_ch);
      o1_pre_env.resize(n_ch);
      olr_lin.resize(n_ch);
      env1_saved.resize(n_ch);
      envr_saved.resize(n_ch);
      const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
      const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
      const bool single_state = (k_tot == K_det && k_start == 0);
      const bool fast_lr_fuse = single_state && (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
      const bool fast_1e_fuse = single_state && (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
      full_A = arena.alloc<T>(M_mats * ne * ne);
      T* plr_buf = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        if (rank > 0) {
          a_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          fir_slater::gather_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_a, a_cur_view.data(), a_ch_v[ch].data());
          FERMINET_CUDA_LAUNCH_CHECK();
          olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          const auto& olr_ref = lay_.orbital_lr[ch];
          blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
          if (iso_lr)
            envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          if (fast_lr_fuse) {
            fir_nbr::launch_fir_iso_env_plr_primal<T>(
                ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, 0, K_det, rank, mr, cfg_.envelope_cutoff, P, d_r_ae,
                olr_lin[ch].data(), envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr_buf);
          } else {
            DeviceArenaScope er_tmp(arena);
            DeviceMatrixView<T> envr = iso_lr ? envr_saved[ch] : make_device_arena_matrix<T>(arena, B_c * ns, mr);
            fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch, cfg_.envelope_cutoff, P,
                                                 d_ae, d_r_ae, envr);
            fir_slater::scatter_orb_env_slice_kernel<T>
                <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, ns, s0, k_tot, k_start, K_det, rank, olr_lin[ch].data(), nullptr, envr.data(), nullptr,
                    plr_buf);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }

        g_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch_v[ch].data());
        FERMINET_CUDA_LAUNCH_CHECK();
        o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        const auto& o1_ref = lay_.orbital_1e[ch];
        blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1_pre_env[ch]);
        if (iso_1e)
          env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        if (fast_1e_fuse) {
          fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
              ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, 0, K_det, rank, m1, cfg_.envelope_cutoff, P,
              o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae, o1_pre_env[ch].data(), plr_buf, v_act,
              o1_pre_env[ch].data(), env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
        } else {
          DeviceArenaScope e1_tmp(arena);
          DeviceMatrixView<T> env1 = iso_1e ? env1_saved[ch] : make_device_arena_matrix<T>(arena, B_c * ns, m1);
          fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff, P,
                                               d_ae, d_r_ae, env1);
          fir_slater::scatter_orb_env_slice_kernel<T>
              <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, k_tot, k_start, K_det, ne, o1_pre_env[ch].data(),
                  o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(), full_A);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }

      if (!fast_1e_fuse && rank > 0) {
        fir_slater::assemble_lowrank_A_kernel<T>
            <<<static_cast<unsigned int>((M_mats * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, K_det, ne, rank, plr_buf, v_act, full_A);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      double* signs_k_buf = arena.alloc<double>(M_mats);
      double* logdets_k_buf = arena.alloc<double>(M_mats);
      if (need_any_vjp) {
        fir_slater::launch_fir_slogdet_invT_inplace<T>(ctx, arena, M_mats, ne, full_A, signs_k_buf, logdets_k_buf);
      } else {
        fir_slater::launch_fir_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k_buf, logdets_k_buf, nullptr);
      }
      signs_k = signs_k_buf;
      logdets_k = logdets_k_buf;
      plr_ptr = plr_buf;
    } else {
      signs_k = tape_.signs_k.data() + offset * K_det;
      logdets_k = tape_.logdets_k.data() + offset * K_det;
      invT_ro = tape_.ainv.data() + offset * K_det * ne * ne;
      plr_ptr = (rank > 0) ? (tape_.plr.data() + offset * K_det * ne * rank) : nullptr;
    }

    // Three-term Jastrows (forward + VJP + KFAC)
    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    T* j_simple = (jp.enabled && ne >= 2) ? arena.alloc<T>(B_c) : nullptr;
    if (j_simple != nullptr) {
      const T* simple_w = has_caller_spring ? nullptr : d_weights_c;
      fir_jas::launch_fir_simple_ee_primal_and_vjp<T>(ctx, arena, B_c, B_total, jp, P, d_R_c, j_simple, need_any_vjp,
                                                      simple_w, eff_grad_acc, spring_buf, kfac_stats);
    }

    T* j_neural = lay_.nj.enabled ? arena.alloc<T>(B_c) : nullptr;
    fir_jas::FirNjVjpCache<T> nj_cache{};
    if (lay_.nj.enabled) {
      nj_cache = fir_jas::launch_fir_nj_csr_forward_for_vjp<T>(ctx, arena, g, cfg_, lay_, P, d_R_c, pair_f_jas_u,
                                                               g_final, slater_weights, j_neural);
    }

    T* j_reg = lay_.reg.enabled ? arena.alloc<T>(B_c) : nullptr;
    fir_jas::FirRegVjpCache<T> reg_cache{};
    if (lay_.reg.enabled) {
      reg_cache = fir_jas::launch_fir_reg_forward_for_vjp<T>(ctx, arena, B_c, ne, cfg_, lay_, P, d_spins_.data(),
                                                             g_final, a_cur_view, j_reg);
    }

    fir_slater::combine_logsumexp_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, s_scale, signs_k, logdets_k, j_simple, j_neural, j_reg, d_sign_c, d_log_abs_c, det_weights);
    FERMINET_CUDA_LAUNCH_CHECK();

    if (!need_any_vjp)
      return;

    if (lay_.nj.enabled) {
      fir_jas::launch_fir_nj_csr_vjp_kfac<T>(ctx, arena, g, B_total, cfg_, lay_, P, g_final, nj_cache, dg_cur,
                                             eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
    }
    if (lay_.reg.enabled) {
      fir_jas::launch_fir_reg_vjp_kfac<T>(ctx, arena, B_c, B_total, ne, cfg_, lay_, P, d_spins_.data(), g_final,
                                          a_cur_view, reg_cache, slater_weights, dg_cur, da_cur, eff_grad_acc,
                                          spring_buf, kfac_stats, linear_walker_weights);
    }

    // Slater `dP`, `lowrank_v` VJP — ZERO `dA` allocation!
    if (!reuse_sl) {
      fir_slater::launch_fir_scale_invT_inplace<T>(ctx, B_c, K_det, ne, det_weights, slater_weights, full_A);
    }
    const T* inv_for_vjp = reuse_sl ? invT_ro : full_A;
    const double* dw_for_vjp = reuse_sl ? det_weights : nullptr;
    const T* sw_for_vjp = reuse_sl ? slater_weights : nullptr;

    T* dP = (rank > 0) ? arena.alloc<T>(M_mats * ne * rank) : nullptr;
    if (rank > 0) {
      fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, K_det, ne, rank, inv_for_vjp, dw_for_vjp, sw_for_vjp,
                                                     v_act, dP);
      DeviceArenaScope dv_scope(arena);
      const std::size_t rn = rank * ne;
      T* dV_act = arena.alloc<T>(M_mats * rn);
      blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1),
                                    plr_ptr, rank, static_cast<long long>(ne * rank), inv_for_vjp, ne,
                                    static_cast<long long>(ne * ne), T(0), dV_act, ne, static_cast<long long>(rn),
                                    M_mats);
      if (reuse_sl) {
        scale_dV_by_weights_kernel<T><<<static_cast<unsigned int>((M_mats * rn + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, K_det, rn, det_weights, slater_weights, dV_act);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      const std::size_t sz_v = k_tot * rn;
      const T* dV_commit = dV_act;
      if (lay_.num_states > 1) {
        T* dV_full = arena.alloc<T>(B_c * sz_v);
        fir_slater::scatter_active_dV_kernel<T>
            <<<static_cast<unsigned int>((B_c * sz_v + 255) / 256), 256, 0, ctx.stream()>>>(B_c, k_tot, k_start, K_det,
                                                                                            rn, dV_act, dV_full);
        FERMINET_CUDA_LAUNCH_CHECK();
        dV_commit = dV_full;
      }
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_commit, lay_.off_lowrank_v, sz_v,
                                               linear_walker_weights, eff_grad_acc, spring_buf, kfac_stats,
                                               lay_.blk_lowrank_v);
    }

    // Orbital & Envelope VJPs (`orbital_1e`, `envelope_1e`, `orbital_lr`, `envelope_lr`)
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      DeviceArenaScope ch_scope(arena);
      const auto& o1_ref = lay_.orbital_1e[ch];
      DeviceMatrixView<T> g_ch_cur{};
      DeviceMatrixView<T> o1_pre_cur{};
      const T* env1_ptr = nullptr;
      if (reuse_sl) {
        g_ch_cur = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        fir_slater::gather_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((g_ch_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, g_final.data(), g_ch_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
        o1_pre_cur = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        blas::gemm<T>(ctx, g_ch_cur, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1_pre_cur);
        if (o1_ref.has_bias) {
          add_bias_rows_inplace_kernel<T>
              <<<static_cast<unsigned int>((o1_pre_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c * ns, m1, P + o1_ref.off_b, o1_pre_cur.data());
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        env1_ptr = tape_.has_env1 ? (tape_.env1[ch].data() + offset * ns * m1) : nullptr;
      } else {
        g_ch_cur = g_ch_v[ch];
        o1_pre_cur = o1_pre_env[ch];
        env1_ptr = env1_saved[ch].empty() ? nullptr : env1_saved[ch].data();
      }

      DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      fir_slater::launch_fir_gather_dorb_from_invT<T>(ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, ne, inv_for_vjp,
                                                      dw_for_vjp, sw_for_vjp, dY1.data());
      fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff, P,
                                        d_ae, d_r_ae, o1_pre_cur, dY1, dX1, eff_grad_acc, spring_buf, kfac_stats,
                                        linear_walker_weights, env1_ptr);
      DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      T* o1_a_tmp = o1_partition_ok ? arena.alloc<T>(d_g * d_g) : nullptr;
      T* o1_m_tmp = o1_all_bias ? arena.alloc<T>(d_g) : nullptr;
      fir_linear_vjp_fast<T>(
          ctx, arena, B_c, B_total, ns, g_ch_cur, ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), dX1, dg_ch,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + o1_ref.off_w, d_g, m1) : DeviceMatrixView<T>{},
          (eff_grad_acc && o1_ref.has_bias) ? (eff_grad_acc + o1_ref.off_b) : nullptr, true, false, kfac_stats,
          o1_ref.blk_idx, o1_ref.has_bias, spring_buf, o1_ref.off_w, o1_ref.has_bias ? o1_ref.off_b : 0,
          linear_walker_weights, nullptr, nullptr, nullptr, {}, o1_a_tmp, o1_m_tmp, nullptr, nullptr);
      if (o1_partition_ok) {
        const T w_ch = static_cast<T>(static_cast<double>(ns) / static_cast<double>(ne));
        accum_scaled_vec_kernel<T><<<static_cast<unsigned int>((d_g * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            d_g * d_g, w_ch, o1_a_tmp, A_next_g_post, ch > 0);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (o1_all_bias) {
          accum_scaled_vec_kernel<T><<<static_cast<unsigned int>((d_g + 255) / 256), 256, 0, ctx.stream()>>>(
              d_g, w_ch, o1_m_tmp, mean_next_g_post, ch > 0);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
      fir_slater::scatter_add_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
      FERMINET_CUDA_LAUNCH_CHECK();

      if (rank > 0) {
        const auto& olr_ref = lay_.orbital_lr[ch];
        DeviceMatrixView<T> a_ch_cur{};
        DeviceMatrixView<T> olr_lin_cur{};
        const T* envr_ptr = nullptr;
        if (reuse_sl) {
          a_ch_cur = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          fir_slater::gather_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((a_ch_cur.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_a, a_cur_view.data(), a_ch_cur.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          olr_lin_cur = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          blas::gemm<T>(ctx, a_ch_cur, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin_cur);
          envr_ptr = tape_.has_env_lr ? (tape_.env_lr[ch].data() + offset * ns * mr) : nullptr;
        } else {
          a_ch_cur = a_ch_v[ch];
          olr_lin_cur = olr_lin[ch];
          envr_ptr = envr_saved[ch].empty() ? nullptr : envr_saved[ch].data();
        }
        DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_slater::launch_fir_gather_dorb_from_invT<T>(ctx, B_c, ne, ns, s0, k_tot, k_start, K_det, rank, dP, nullptr,
                                                        nullptr, dYr.data());
        fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_lr_spec, ch, cfg_.envelope_cutoff,
                                          P, d_ae, d_r_ae, olr_lin_cur, dYr, dXr, eff_grad_acc, spring_buf, kfac_stats,
                                          linear_walker_weights, envr_ptr);
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ns, a_ch_cur, ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), dXr, da_ch,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + olr_ref.off_w, d_a, mr) : DeviceMatrixView<T>{}, nullptr,
            true, false, kfac_stats, olr_ref.blk_idx, false, spring_buf, olr_ref.off_w, 0, linear_walker_weights);
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }

  // Precompute shared KFAC `pair_f_gram = (2 / (B_total * m_rep_ee)) * P_u^T @ P_u` ONCE!
  T* pair_f_gram = nullptr;
  if (kfac_stats != nullptr && B_total > 0 && g.E_u_total > 0) {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    pair_f_gram = arena.alloc<T>(fir_math::kPairFeatDim * fir_math::kPairFeatDim);
    const T scale = static_cast<T>(2.0 / static_cast<double>(B_total * lay_.m_rep_ee));
    ConstDeviceMatrixView<T> Pu(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim);
    fir_splitk_nt_gemm<T>(ctx, arena, Pu, Pu,
                          DeviceMatrixView<T>(pair_f_gram, fir_math::kPairFeatDim, fir_math::kPairFeatDim), scale,
                          false, nullptr);
  }

  // Reverse-mode Backbone VJP + KFAC
  bool have_A_next_g_post = o1_partition_ok;
  bool have_mean_next_g_post = o1_all_bias;
  DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
  DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  T* dB_dir_tmp = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;

  std::size_t rev_d = n_dense;
  for (std::size_t t = L; t-- > 0;) {
    ConstDeviceMatrixView<T> g_post_t =
        reuse_bb ? ConstDeviceMatrixView<T>(tape_.layers[t].post.data() + offset * ne * d_g, B_c * ne, d_g)
                 : ConstDeviceMatrixView<T>(g_post[t]);

    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
      --rev_d;
      const auto& da = lay_.dense_attn[rev_d];
      const auto& dm = lay_.dense_mlp[rev_d];
      DeviceArenaScope att_scope(arena);

      ConstDeviceMatrixView<T> da_in_d{};
      ConstDeviceMatrixView<T> da_pre_d{};
      ConstDeviceMatrixView<T> after_attn_d{};
      const T* dq_ptr = nullptr;
      const T* dk_ptr = nullptr;
      const T* dv_ptr = nullptr;
      const T* as_ptr = nullptr;
      const T* ae_ptr = nullptr;

      if (reuse_bb) {
        da_in_d = ConstDeviceMatrixView<T>(tape_.a_post[rev_d].data() + offset * ne * d_a, B_c * ne, d_a);
        da_pre_d = cfg_.use_layer_norm
                       ? ConstDeviceMatrixView<T>(tape_.da_prenorm[rev_d].data() + offset * ne * d_a, B_c * ne, d_a)
                       : ConstDeviceMatrixView<T>(tape_.a_post[1 + rev_d].data() + offset * ne * d_a, B_c * ne, d_a);
        DeviceMatrixView<T> dq_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> dk_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> dv_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        T* as_buf = arena.alloc<T>(B_c * ne * H);
        T* ae_buf = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
        DeviceMatrixView<T> aa_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + da.q_w.off_w, P + da.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post_t, W_qk, qk_mat);
          detail_fir::launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, dq_buf.data(), dk_buf.data());
        } else {
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_buf, inv_sqrt_qk,
                        T(0));
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_buf);
        }
        blas::gemm<T>(ctx, da_in_d, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_buf, inv_sqrt_qk, T(1));
        blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_buf);
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(aa_buf.data(), da_in_d.data(), aa_buf.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
        fir_attn::launch_fir_attn_primal_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H, true,
                                                dq_buf.data(), dk_buf.data(), dv_buf.data(), B_u_all, c_val_ee_u,
                                                aa_buf.data(), as_buf, ae_buf, nullptr);
        after_attn_d = aa_buf;
        dq_ptr = dq_buf.data();
        dk_ptr = dk_buf.data();
        dv_ptr = dv_buf.data();
        as_ptr = as_buf;
        ae_ptr = ae_buf;
      } else {
        da_in_d = da_in[rev_d];
        da_pre_d = da_prenorm[rev_d];
        after_attn_d = da_after_attn[rev_d];
        dq_ptr = dq_mat[rev_d].data();
        dk_ptr = dk_mat[rev_d].data();
        dv_ptr = dv_mat[rev_d].data();
        as_ptr = d_alpha_self[rev_d];
        ae_ptr = d_alpha_edge[rev_d];
      }

      launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_a, da_pre_d.data(), P,
                                                     cfg_.use_layer_norm ? &lay_.dense_norm_a[rev_d] : nullptr,
                                                     da_cur.data(), nullptr, after_attn_d.data(), nullptr, nullptr,
                                                     dz_a.data(), da_tmp.data(), nullptr, eff_grad_acc, spring_buf,
                                                     kfac_stats, linear_walker_weights);
      std::swap(da_cur, da_tmp);

      // `dense_mlp[rev_d]/w_ga` (`has_bias = true`, `off_b = dm.off_b_a`) & `w_aa` (`has_bias = false`)
      // Share `A(g_post_t)` (already precomputed!), `G(dz_a)`, and weighted `dz_a_w`!
      const bool dm_ga_kron =
          (kfac_stats != nullptr && spring_buf.empty() && dm.w_ga.blk_idx < kfac_stats->num_blocks() &&
           (*kfac_stats)[dm.w_ga.blk_idx].has_kronecker());
      const bool share_g_dza =
          (dm_ga_kron && dm.w_aa.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[dm.w_aa.blk_idx].has_kronecker());
      T* G_dza_buf = share_g_dza ? arena.alloc<T>(d_a * d_a) : nullptr;
      const bool share_dza_w = (spring_buf.empty() && eff_grad_acc != nullptr && linear_walker_weights != nullptr);
      T* dza_w_buf = share_dza_w ? arena.alloc<T>(B_c * ne * d_a) : nullptr;
      const bool save_a_from_dm = (!have_A_next_g_post && A_next_g_post != nullptr && dm_ga_kron);
      fir_linear_vjp_fast<T>(
          ctx, arena, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dz_a, dg_cur,
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_ga.off_w, d_g, d_a) : DeviceMatrixView<T>{},
          eff_grad_acc ? (eff_grad_acc + dm.off_b_a) : nullptr, true, true, kfac_stats, dm.w_ga.blk_idx, true,
          spring_buf, dm.w_ga.off_w, dm.off_b_a, linear_walker_weights, have_A_next_g_post ? A_next_g_post : nullptr,
          have_mean_next_g_post ? mean_next_g_post : nullptr, nullptr, {}, save_a_from_dm ? A_next_g_post : nullptr,
          nullptr, G_dza_buf, dza_w_buf);
      if (save_a_from_dm)
        have_A_next_g_post = true;
      fir_linear_vjp_fast<T>(
          ctx, arena, B_c, B_total, ne, after_attn_d, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), dz_a,
          da_cur, eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + dm.w_aa.off_w, d_a, d_a) : DeviceMatrixView<T>{},
          nullptr, true, true, kfac_stats, dm.w_aa.blk_idx, false, spring_buf, dm.w_aa.off_w, 0, linear_walker_weights,
          nullptr, nullptr, G_dza_buf,
          dza_w_buf ? ConstDeviceMatrixView<T>(dza_w_buf, B_c * ne, d_a) : ConstDeviceMatrixView<T>{});

      fir_attn::launch_fir_attn_vjp_csr<T>(ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
                                           dq_ptr, dk_ptr, dv_ptr, da_cur.data(), as_ptr, ae_ptr, nullptr,
                                           dQ_tmp.data(), dK_tmp.data(), dV_tmp.data(), dB_dir_tmp);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(ctx, arena, g, B_total, lay_.m_rep_ee, H, da.pair_w, pair_f_ee_u,
                                                    pair_f_gram, dB_dir_tmp, eff_grad_acc, spring_buf, kfac_stats,
                                                    linear_walker_weights);
      }

      if (spring_buf.empty() && d_qk > 0 && d_a > 0) {
        const bool share_g_dq =
            (kfac_stats != nullptr && da.q_w.blk_idx < kfac_stats->num_blocks() &&
             (*kfac_stats)[da.q_w.blk_idx].has_kronecker() && da.q_w_a.blk_idx < kfac_stats->num_blocks() &&
             (*kfac_stats)[da.q_w_a.blk_idx].has_kronecker());
        T* G_dq_buf = share_g_dq ? arena.alloc<T>(d_qk * d_qk) : nullptr;
        const bool share_dq_w = (eff_grad_acc != nullptr && linear_walker_weights != nullptr);
        T* dq_w_buf = share_dq_w ? arena.alloc<T>(B_c * ne * d_qk) : nullptr;
        fir_attn_qkv_vjp_fused<T>(ctx, arena, B_c, B_total, ne, g_post_t, P, da.q_w, da.k_w, da.v_w, dQ_tmp, dK_tmp,
                                  dV_tmp, dg_cur, eff_grad_acc, kfac_stats, linear_walker_weights,
                                  have_A_next_g_post ? A_next_g_post : nullptr, G_dq_buf, dq_w_buf);
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ne, da_in_d, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp,
            da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk) : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
            linear_walker_weights, nullptr, nullptr, G_dq_buf,
            dq_w_buf ? ConstDeviceMatrixView<T>(dq_w_buf, B_c * ne, d_qk) : ConstDeviceMatrixView<T>{});
      } else {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dQ_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, nullptr,
            true, true, kfac_stats, da.q_w.blk_idx, false, spring_buf, da.q_w.off_w, 0, linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, da_in_d, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp, da_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.q_w_a.off_w, d_a, d_qk) : DeviceMatrixView<T>{},
            nullptr, true, true, kfac_stats, da.q_w_a.blk_idx, false, spring_buf, da.q_w_a.off_w, 0,
            linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dK_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.k_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, nullptr,
            true, true, kfac_stats, da.k_w.blk_idx, false, spring_buf, da.k_w.off_w, 0, linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dV_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + da.v_w.off_w, d_g, d_a) : DeviceMatrixView<T>{}, nullptr,
            true, true, kfac_stats, da.v_w.blk_idx, false, spring_buf, da.v_w.off_w, 0, linear_walker_weights);
      }
    } else if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      DeviceArenaScope att0_scope(arena);
      const T* q0_ptr = nullptr;
      const T* k0_ptr = nullptr;
      const T* v0_ptr = nullptr;
      const T* a0_pre_ptr = nullptr;
      const T* as0_ptr = nullptr;
      const T* ae0_ptr = nullptr;
      if (reuse_bb) {
        DeviceMatrixView<T> q0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> k0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> v0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        T* as0_buf = arena.alloc<T>(B_c * ne * H);
        T* ae0_buf = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
        DeviceMatrixView<T> a0_buf = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        if (d_qk > 0 && d_qk < 64) {
          DeviceArenaScope qk_scope(arena);
          const auto W_qk = detail_fir::pack_w_qk<T>(ctx, arena, P + a0.q_w.off_w, P + a0.k_w.off_w, d_g, d_qk);
          DeviceMatrixView<T> qk_mat = make_device_arena_matrix<T>(arena, B_c * ne, 2 * d_qk);
          blas::gemm<T>(ctx, g_post_t, W_qk, qk_mat);
          detail_fir::launch_split_qk<T>(ctx, qk_mat.data(), B_c * ne, d_qk, inv_sqrt_qk, q0_buf.data(), k0_buf.data());
        } else {
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0_buf, inv_sqrt_qk,
                        T(0));
          blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0_buf);
        }
        blas::gemm<T>(ctx, g_post_t, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0_buf);
        fir_attn::launch_fir_attn_primal_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false,
                                                q0_buf.data(), k0_buf.data(), v0_buf.data(), B_u_all, c_val_ee_u,
                                                a0_buf.data(), as0_buf, ae0_buf, nullptr);
        q0_ptr = q0_buf.data();
        k0_ptr = k0_buf.data();
        v0_ptr = v0_buf.data();
        a0_pre_ptr = a0_buf.data();
        as0_ptr = as0_buf;
        ae0_ptr = ae0_buf;
      } else {
        q0_ptr = q0.data();
        k0_ptr = k0.data();
        v0_ptr = v0.data();
        a0_pre_ptr = a0_prenorm.data();
        as0_ptr = alpha_self0;
        ae0_ptr = alpha_edge0;
      }

      DeviceMatrixView<T> da_pre = da_cur;
      if (cfg_.use_layer_norm) {
        launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
            ctx, arena, B_c, B_total, ne, d_a, a0_pre_ptr, P, &lay_.norm_a0, da_cur.data(), nullptr, nullptr, nullptr,
            nullptr, nullptr, da_tmp.data(), nullptr, eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);
        da_pre = da_tmp;
      }
      fir_attn::launch_fir_attn_vjp_csr<T>(ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0_ptr, k0_ptr,
                                           v0_ptr, da_pre.data(), as0_ptr, ae0_ptr, nullptr, dQ_tmp.data(),
                                           dK_tmp.data(), dV_tmp.data(), dB_dir_tmp);
      {
        ScopedHighPrecisionMatmul hp_guard(ctx);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(ctx, arena, g, B_total, lay_.m_rep_ee, H, a0.pair_w, pair_f_ee_u,
                                                    pair_f_gram, dB_dir_tmp, eff_grad_acc, spring_buf, kfac_stats,
                                                    linear_walker_weights);
      }

      if (spring_buf.empty() && d_qk > 0 && d_a > 0) {
        fir_attn_qkv_vjp_fused<T>(ctx, arena, B_c, B_total, ne, g_post_t, P, a0.q_w, a0.k_w, a0.v_w, dQ_tmp, dK_tmp,
                                  dV_tmp, dg_cur, eff_grad_acc, kfac_stats, linear_walker_weights,
                                  have_A_next_g_post ? A_next_g_post : nullptr, nullptr, nullptr);
      } else {
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dQ_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.q_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, nullptr,
            true, true, kfac_stats, a0.q_w.blk_idx, false, spring_buf, a0.q_w.off_w, 0, linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dK_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.k_w.off_w, d_g, d_qk) : DeviceMatrixView<T>{}, nullptr,
            true, true, kfac_stats, a0.k_w.blk_idx, false, spring_buf, a0.k_w.off_w, 0, linear_walker_weights);
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post_t, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dV_tmp, dg_cur,
            eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + a0.v_w.off_w, d_g, d_a) : DeviceMatrixView<T>{}, nullptr,
            true, true, kfac_stats, a0.v_w.blk_idx, false, spring_buf, a0.v_w.off_w, 0, linear_walker_weights);
      }
    }

    const std::size_t n_mlp = lay_.mlp[t].size();
    if (n_mlp == 0) {
      have_A_next_g_post = false;
      have_mean_next_g_post = false;
      continue;
    }

    ConstDeviceMatrixView<T> g_in_mat =
        (t == 0)
            ? g0_view
            : (reuse_bb ? ConstDeviceMatrixView<T>(tape_.layers[t - 1].post.data() + offset * ne * d_g, B_c * ne, d_g)
                        : ConstDeviceMatrixView<T>(g_post[t - 1]));
    const T* g_pre_ptr = cfg_.use_layer_norm
                             ? (reuse_bb ? (tape_.layers[t].pre.data() + offset * ne * d_g) : g_prenorm[t].data())
                             : g_post_t.data();

    DeviceArenaScope mlp_vjp_scope(arena);
    DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
    launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
        ctx, arena, B_c, B_total, ne, d_g, g_pre_ptr, P, cfg_.use_layer_norm ? &lay_.norm_g[t] : nullptr, dg_cur.data(),
        nullptr, g_in_mat.data(), g0_view.data(), gs_ptr, dz.data(), dg_in.data(), (t > 0) ? dg0.data() : nullptr,
        eff_grad_acc, spring_buf, kfac_stats, linear_walker_weights);

    if (t > 0) {
      T* dg0_scale_b = arena.alloc<T>(B_c * d_g);
      launch_g0_scale_per_walker_grad<T>(ctx, B_c, ne, d_g, dg_in.data(), g0_view.data(), dg0_scale_b);
      detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dg0_scale_b, lay_.g0_scale[t - 1].off, d_g,
                                               linear_walker_weights, eff_grad_acc, spring_buf, kfac_stats,
                                               lay_.g0_scale[t - 1].blk_idx);
    }

    // Recompute hidden MLP post-tanh activations on-the-fly when reusing JetTape (~3 ms, saves 36% tape VRAM!).
    std::vector<DeviceMatrixView<T>> recomputed_hid;
    if (reuse_bb && n_mlp > 1) {
      recomputed_hid.resize(n_mlp - 1);
      ConstDeviceMatrixView<T> z_rec = g_in_mat;
      for (std::size_t p = 0; p + 1 < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        recomputed_hid[p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
        blas::gemm<T>(ctx, z_rec, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), recomputed_hid[p]);
        detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, recomputed_hid[p].data());
        z_rec = recomputed_hid[p];
      }
    }

    for (std::size_t p = n_mlp; p-- > 0;) {
      const auto& mr = lay_.mlp[t][p];
      ConstDeviceMatrixView<T> X_p = (p == 0) ? g_in_mat
                                              : (reuse_bb ? ConstDeviceMatrixView<T>(recomputed_hid[p - 1])
                                                          : ConstDeviceMatrixView<T>(mlp_y[t][p - 1]));
      DeviceMatrixView<T> dW_p =
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + mr.off_w, mr.in_dim, mr.out_dim) : DeviceMatrixView<T>{};
      T* db_p = eff_grad_acc ? (eff_grad_acc + mr.off_b) : nullptr;
      if (p == 0) {
        const bool save_for_prev = (t > 0 && A_next_g_post != nullptr && mr.in_dim == d_g &&
                                    mr.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[mr.blk_idx].has_kronecker());
        fir_linear_vjp_fast<T>(
            ctx, arena, B_c, B_total, ne, X_p, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dg_in,
            dW_p, db_p, true, true, kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w, mr.off_b, linear_walker_weights,
            nullptr, nullptr, nullptr, {}, save_for_prev ? A_next_g_post : nullptr,
            save_for_prev ? mean_next_g_post : nullptr, nullptr, nullptr);
        have_A_next_g_post = save_for_prev;
        have_mean_next_g_post = save_for_prev;
      } else {
        DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        fir_linear_vjp_fast<T>(ctx, arena, B_c, B_total, ne, X_p,
                               ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dx, dW_p, db_p, true,
                               false, kfac_stats, mr.blk_idx, true, spring_buf, mr.off_w, mr.off_b,
                               linear_walker_weights);
        detail_fir::launch_tanh_vjp_inplace<T>(ctx, X_p.data(), dx.data(), dx.size());
        dz = dx;
      }
    }
    std::swap(dg_cur, dg_in);
  }

  detail_fir::launch_add_vec_inplace<T>(ctx, dg0.size(), dg_cur.data(), dg0.data());

  // `layers/embed` VJP + KFAC (sparse when `en_cutoff > 0`, dense otherwise)
  {
    DeviceArenaScope emb_vjp_scope(arena);
    if (g.has_en_cutoff) {
      if (reuse_bb) {
        f_en_val = (g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
        if (g.E_en_total > 0) {
          fir_nbr::eval_en_feat_csr_kernel<T>
              <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
                  g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
                  static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_edge_bi, g.en_col_idx,
                  f_en_val, nullptr, nullptr);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
      fir_nbr::launch_sparse_embed_vjp_kfac<T>(ctx, B_c, B_total, g, d_atom, lay_.feat_spec.d1_in, d_g, lay_.embed,
                                               d_spins_.data(), f_en_val, dg0, eff_grad_acc, spring_buf, kfac_stats,
                                               linear_walker_weights);
    } else {
      if (reuse_bb) {
        feat_dense = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
        fir_nbr::build_dense_1e_feat_primal_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features, d_R_c,
                d_atoms_.data(), d_spins_.data(), z_ptr, feat_dense.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg0,
          DeviceMatrixView<T>{},
          eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay_.embed.off_w, d_in, d_g) : DeviceMatrixView<T>{},
          nullptr, true, false, kfac_stats, lay_.embed.blk_idx, false, spring_buf, lay_.embed.off_w, 0,
          linear_walker_weights);
    }
  }

  if (has_caller_spring) {
    if (kfac_stats != nullptr) {
      detail::accumulate_kfac_diagonals_from_spring_O<T>(ctx, B_c, B_total, spring_buf, *kfac_stats);
    }
    if (d_grad_params_acc != nullptr) {
      const T* w_ptr = (d_weights_c != nullptr) ? d_weights_c : ctx.ones_ptr<T>(B_c);
      blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, num_params_, T(1), spring_buf.data(), spring_buf.ld(), w_ptr,
                    T(1), d_grad_params_acc);
    }
  }
}

template <typename T>
void GpuFirNodusFormer<T>::eval_param_grad_batch_view(CudaContext& ctx,
                                                      std::size_t B,
                                                      const T* d_R,
                                                      const T* d_walker_weights,
                                                      T* d_grad_params_out,
                                                      DeviceMatrixView<T> d_spring_O_out,
                                                      DeviceKfacStats<T>* kfac_stats,
                                                      T* d_sign_out,
                                                      T* d_log_abs_out) const {
  ctx.bind_device();
  if (B == 0) {
    if (d_grad_params_out != nullptr && num_params_ > 0) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
    }
    if (kfac_stats != nullptr) {
      if (kfac_stats->empty())
        kfac_stats->init(blocks_);
      kfac_stats->zero_async(ctx);
    }
    return;
  }

  maybe_release_idle_caches(ctx, 4ULL << 30);
  const TapeLevel reuse_level = matches_tape(ctx, B, d_R);
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (kfac_stats != nullptr) {
    if (kfac_stats->empty())
      kfac_stats->init(blocks_);
    kfac_stats->zero_async(ctx);
  }

  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const bool reuse_bb = (reuse_level == TapeLevel::kBackbone || reuse_level == TapeLevel::kFull);
  const unsigned mode = this->vjp_mode(kfac_stats, d_spring_O_out, d_grad_params_out, reuse_bb);

  const std::size_t base_cap = (this->vjp_chunk_size() > 0) ? this->vjp_chunk_size() : 256;
  const std::size_t auto_cap = std::is_same_v<T, float>
                                   ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
                                   : ((ne >= 200) ? 32 : ((ne >= 100) ? 64 : ((ne >= 80) ? 128 : base_cap)));
  std::size_t chunk = std::min(base_cap, auto_cap);

  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  const std::size_t vb = this->walker_bytes_[this->Vjp][mode];
  if (vb > 0 && capture == cudaStreamCaptureStatusNone) {
    const std::size_t avail = ctx.free_and_total_vram().first + ctx.arena().reusable_bytes();
    const std::size_t safe_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail / 3) : (avail / 3);
    chunk = std::min(chunk, std::max<std::size_t>(1, safe_budget / vb));
  }

  std::size_t csr_end = 0;
  bool use_cached_csr = false;
  if (reuse_level != TapeLevel::kNone && tape_.has_csr && !tape_.csr_chunks.empty() && vb > 0 &&
      capture == cudaStreamCaptureStatusNone) {
    std::size_t pos = 0;
    for (std::size_t ci = 0; ci < tape_.csr_chunks.size(); ++ci) {
      const auto& ck = tape_.csr_chunks[ci];
      // Avoid CUDA 12.1 cuBLAS FP32 SIMT cliff at M=N=256, K=B_c*ne==7680 (10x slower!).
      if (std::is_same_v<T, float> && ck.B_c * ne == 7680)
        break;
      if (ck.b0 != pos || ck.B_c == 0 || ck.B_c > chunk || pos + ck.B_c > B)
        break;
      pos += ck.B_c;
      if (pos == B) {
        csr_end = ci + 1;
        use_cached_csr = true;
        break;
      }
    }
  }

  if (use_cached_csr) {
    // Cached CSR partitions bypass walker_chunks. Report the actual maximum,
    // including when the previous call used a different VJP cap.
    std::size_t largest = 0;
    for (std::size_t ci = 0; ci < csr_end; ++ci) {
      const auto& ck = tape_.csr_chunks[ci];
      const std::size_t b0 = ck.b0;
      const std::size_t B_c = ck.B_c;
      largest = std::max(largest, B_c);
      DeviceMatrixView<T> o_slice = d_spring_O_out.empty() ? DeviceMatrixView<T>{}
                                                           : DeviceMatrixView<T>(d_spring_O_out.row_ptr(b0), B_c,
                                                                                 num_params_, d_spring_O_out.ld());
      eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D, d_walker_weights ? (d_walker_weights + b0) : nullptr,
                            d_grad_params_out, (b0 == 0), o_slice, kfac_stats, d_sign_out ? (d_sign_out + b0) : nullptr,
                            d_log_abs_out ? (d_log_abs_out + b0) : nullptr, reuse_level, b0, &ck);
    }
    this->last_chunks_[this->Vjp] = largest;
    return;
  }

  if constexpr (std::is_same_v<T, float>) {
    if (chunk > 1 && std::min(B, chunk) * ne == 7680) {
      chunk = std::max<std::size_t>(1, std::min(B, chunk) / 2);
    }
  }

  this->walker_chunks(ctx, B, chunk, this->Vjp, mode, [&](std::size_t b0, std::size_t B_c) {
    DeviceMatrixView<T> o_slice =
        d_spring_O_out.empty() ? DeviceMatrixView<T>{}
                               : DeviceMatrixView<T>(d_spring_O_out.row_ptr(b0), B_c, num_params_, d_spring_O_out.ld());
    eval_param_grad_chunk(ctx, B_c, B, d_R + b0 * D, d_walker_weights ? (d_walker_weights + b0) : nullptr,
                          d_grad_params_out, (b0 == 0), o_slice, kfac_stats, d_sign_out ? (d_sign_out + b0) : nullptr,
                          d_log_abs_out ? (d_log_abs_out + b0) : nullptr, reuse_level, b0, nullptr);
  });
}

// =============================================================================
// 5. On-GPU Hartree-Fock Orbital-MSE Pretraining Loss & Gradient
// =============================================================================

template <typename T>
double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext& ctx,
                                                          std::size_t B_c,
                                                          std::size_t B_total,
                                                          const T* d_R_c,
                                                          const T* d_target_alpha_c,
                                                          const T* d_target_beta_c,
                                                          T* d_grad_params_acc) const {
  if (B_c == 0)
    return 0.0;
  DeviceArena& arena = ctx.arena();
  DeviceArenaScope scope(arena);

  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_atom = lay_.feat_spec.cfg.zora_features ? 8 : 4;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t d_qk = H * cfg_.qk_dim;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const T* z_ptr = d_z_scales_.empty() ? nullptr : d_z_scales_.data();
  const bool need_grad = (d_grad_params_acc != nullptr);

  const bool probe_wc = (this->walker_bytes_[this->Pretrain][need_grad ? 1u : 0u] == 0 && B_c == 1);
  auto g = fir_nbr::build_exact_csr_graphs<T>(
      ctx, arena, B_c, ne, na, ee_nbr_cap_, ee_upair_cap_, en_nbr_cap_, jas_upair_cap_, cfg_.ee_cutoff, cfg_.en_cutoff,
      lay_.effective_jastrow_cutoff, /*need_sep_jas=*/false, d_R_c, d_atoms_.data(), probe_wc);

  const bool need_ae_vec = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kFull ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kDiagonal ||
                            lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kFull);
  T* d_ae = (na > 0 && need_ae_vec) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  if (na > 0) {
    fir_nbr::build_raw_ae_kernel<T><<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  const std::size_t B_stride = (1 + n_dense) * H;
  T* pair_f_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * fir_math::kPairFeatDim) : nullptr;
  T* c_val_ee_u = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc) : nullptr;
  T* B_u_all = (g.E_u_alloc > 0) ? arena.alloc<T>(g.E_u_alloc * B_stride) : nullptr;
  if (g.E_u_total > 0) {
    fir_nbr::build_active_upair_rbf_csr_kernel<T>
        <<<static_cast<unsigned int>((g.E_u_total * fir_math::kPairFeatDim + 255) / 256), 256, 0, ctx.stream()>>>(
            g.E_u_total, ne, static_cast<T>(cfg_.ee_cutoff), d_R_c, d_spins_.data(), g.ee_upair_w, g.ee_upair_ab,
            pair_f_ee_u, nullptr, c_val_ee_u);
    FERMINET_CUDA_LAUNCH_CHECK();
    DeviceArenaScope pw_scope(arena);
    ScopedHighPrecisionMatmul pw_hp(ctx);
    T* W_cat = fir_attn::build_pair_w_cat<T>(ctx, arena, lay_, H, P);
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_ee_u, g.E_u_total, fir_math::kPairFeatDim),
                  ConstDeviceMatrixView<T>(W_cat, fir_math::kPairFeatDim, B_stride),
                  DeviceMatrixView<T>(B_u_all, g.E_u_total, B_stride));
  }

  T* f_en_val = (g.has_en_cutoff && g.E_en_alloc > 0) ? arena.alloc<T>(g.E_en_alloc * d_atom) : nullptr;
  DeviceMatrixView<T> feat_dense =
      g.has_en_cutoff ? DeviceMatrixView<T>{} : make_device_arena_matrix<T>(arena, B_c * ne, d_in);
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  if (g.has_en_cutoff) {
    if (g.E_en_total > 0) {
      fir_nbr::eval_en_feat_csr_kernel<T>
          <<<static_cast<unsigned int>((g.E_en_total + 255) / 256), 256, 0, ctx.stream()>>>(
              g.E_en_total, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features,
              static_cast<T>(cfg_.en_cutoff), d_R_c, d_atoms_.data(), z_ptr, nullptr, g.en_edge_bi, g.en_col_idx,
              f_en_val, nullptr, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    fir_nbr::sparse_embed_primal_csr_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, d_atom, lay_.feat_spec.d1_in, d_g, d_spins_.data(), g.en_row_ptr, g.en_col_idx, f_en_val,
            P + lay_.embed.off_w, g0.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    fir_nbr::build_dense_1e_feat_primal_kernel<T>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, ne, na, lay_.feat_spec.cfg.rescale_inputs, lay_.feat_spec.cfg.zora_features, d_R_c, d_atoms_.data(),
            d_spins_.data(), z_ptr, feat_dense.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }

  const std::size_t L = cfg_.num_layers;
  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(L);
  std::vector<DeviceMatrixView<T>> g_prenorm(L), g_post(L);

  DeviceMatrixView<T> q0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> k0 = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
  DeviceMatrixView<T> v0 = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  T* alpha_self0 = arena.alloc<T>(B_c * ne * H);
  T* alpha_edge0 = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
  DeviceMatrixView<T> a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<DeviceMatrixView<T>> da_in(n_dense), dq_mat(n_dense), dk_mat(n_dense), dv_mat(n_dense);
  std::vector<T*> d_alpha_self(n_dense, nullptr), d_alpha_edge(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> da_after_attn(n_dense), da_prenorm(n_dense);

  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> tmp_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t d_idx = 0;
  for (std::size_t t = 0; t < L; ++t) {
    DeviceMatrixView<T> g_in = (t == 0) ? g0 : g_post[t - 1];
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize((n_mlp > 1) ? (n_mlp - 1) : 0);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];

    if (n_mlp == 0) {
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(g_post[t].data(), g_in.data(), g_in.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
    } else {
      DeviceMatrixView<T> z = g_in;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        if (p + 1 < n_mlp) {
          mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), mlp_y[t][p]);
          detail_fir::launch_tanh_add_bias<T>(ctx, B_c * ne, mr.out_dim, P + mr.off_b, mlp_y[t][p].data());
          z = mlp_y[t][p];
        } else {
          blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), tmp_g);
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(
              ctx, g_in.data(), tmp_g.data(), P + mr.off_b, g0.data(), gs_ptr, ns_ptr, nullptr,
              cfg_.use_layer_norm ? g_prenorm[t].data() : nullptr, g_post[t].data(), B_c * ne, d_g);
        }
      }
    }

    if (t == 0) {
      const auto& a0 = lay_.attn_l0;
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), q0, inv_sqrt_qk, T(0));
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), k0);
      blas::gemm<T>(ctx, g_post[0], ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), v0);
      fir_attn::launch_fir_attn_primal_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, false, q0.data(),
                                              k0.data(), v0.data(), B_u_all, c_val_ee_u, a0_prenorm.data(), alpha_self0,
                                              alpha_edge0, nullptr);
      if (cfg_.use_layer_norm) {
        detail_fir::launch_rmsnorm_primal<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne, d_a);
      } else {
        FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(), a_cur.size() * sizeof(T),
                                            cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
      const auto& da = lay_.dense_attn[d_idx];
      da_in[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_in[d_idx].data(), a_cur.data(), a_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      dq_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dk_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
      dv_mat[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      d_alpha_self[d_idx] = arena.alloc<T>(B_c * ne * H);
      d_alpha_edge[d_idx] = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;
      da_after_attn[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
      da_prenorm[d_idx] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dq_mat[d_idx], inv_sqrt_qk,
                    T(0));
      blas::gemm<T>(ctx, da_in[d_idx], ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dq_mat[d_idx],
                    inv_sqrt_qk, T(1));
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dk_mat[d_idx]);
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dv_mat[d_idx]);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(da_after_attn[d_idx].data(), da_in[d_idx].data(), a_cur.size() * sizeof(T),
                                          cudaMemcpyDeviceToDevice, ctx.stream()));
      fir_attn::launch_fir_attn_primal_csr<T>(ctx, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + d_idx) * H, true,
                                              dq_mat[d_idx].data(), dk_mat[d_idx].data(), dv_mat[d_idx].data(), B_u_all,
                                              c_val_ee_u, da_after_attn[d_idx].data(), d_alpha_self[d_idx],
                                              d_alpha_edge[d_idx], nullptr);

      const auto& dm = lay_.dense_mlp[d_idx];
      blas::gemm<T>(ctx, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), tmp_a);
      blas::gemm<T>(ctx, da_after_attn[d_idx], ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), tmp_a, T(1),
                    T(1));
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
      detail_fir::launch_fused_tanh_res_g0_rmsnorm_primal<T>(ctx, da_after_attn[d_idx].data(), tmp_a.data(),
                                                             P + dm.off_b_a, nullptr, nullptr, ns_a, nullptr,
                                                             da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
      ++d_idx;
    }
  }
  DeviceMatrixView<T> g_final = g_post[L - 1];

  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t M_all = B_c * k_tot;
  std::vector<DeviceMatrixView<T>> g_ch_v(n_ch), a_ch_v(n_ch), o1_pre_env(n_ch), olr_lin(n_ch);
  std::vector<DeviceMatrixView<T>> env1_saved(n_ch), envr_saved(n_ch);
  const bool iso_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
  const bool iso_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic);
  const bool fast_lr_fuse = (iso_lr || lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool fast_1e_fuse = (iso_1e || lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  T* full_A = arena.alloc<T>(M_all * ne * ne);
  T* plr = arena.alloc<T>(M_all * ne * rank);
  {
    ScopedHighPrecisionMatmul hp_guard(ctx);
    for (std::size_t ch = 0; ch < n_ch; ++ch) {
      const std::size_t ns = lay_.active_spin_counts[ch];
      const std::size_t s0 = lay_.active_spin_offsets[ch];
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      a_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((a_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_a, a_cur.data(), a_ch_v[ch].data());
      FERMINET_CUDA_LAUNCH_CHECK();
      olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      const auto& olr_ref = lay_.orbital_lr[ch];
      blas::gemm<T>(ctx, a_ch_v[ch], ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), olr_lin[ch]);
      if (iso_lr && need_grad)
        envr_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, mr);
      if (fast_lr_fuse) {
        fir_nbr::launch_fir_iso_env_plr_primal<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, k_tot, 0, k_tot, rank, mr,
                                                  cfg_.envelope_cutoff, P, d_r_ae, olr_lin[ch].data(),
                                                  envr_saved[ch].empty() ? nullptr : envr_saved[ch].data(), plr);
      } else {
        DeviceArenaScope er_tmp(arena);
        DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_lr_spec, ch, cfg_.envelope_cutoff, P,
                                             d_ae, d_r_ae, envr);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, rank, olr_lin[ch].data(), nullptr, envr.data(), nullptr, plr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      g_ch_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
      fir_slater::gather_spin_rows_kernel<T>
          <<<static_cast<unsigned int>((g_ch_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, ns, s0, d_g, g_final.data(), g_ch_v[ch].data());
      FERMINET_CUDA_LAUNCH_CHECK();
      o1_pre_env[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      const auto& o1_ref = lay_.orbital_1e[ch];
      blas::gemm<T>(ctx, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), o1_pre_env[ch]);
      if (iso_1e && need_grad)
        env1_saved[ch] = make_device_arena_matrix<T>(arena, B_c * ns, m1);
      if (fast_1e_fuse) {
        fir_nbr::launch_fir_iso_env_1e_and_lowrank_A_primal<T>(
            ctx, B_c, ne, s0, lay_.env_1e_spec, ch, k_tot, 0, k_tot, rank, m1, cfg_.envelope_cutoff, P,
            o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, d_r_ae, o1_pre_env[ch].data(), plr, P + lay_.off_lowrank_v,
            o1_pre_env[ch].data(), env1_saved[ch].empty() ? nullptr : env1_saved[ch].data(), full_A);
      } else {
        DeviceArenaScope e1_tmp(arena);
        DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_nbr::eval_fir_envelope_primal<T>(ctx, arena, B_c, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff, P,
                                             d_ae, d_r_ae, env1);
        fir_slater::scatter_orb_env_slice_kernel<T>
            <<<static_cast<unsigned int>((B_c * ns * m1 + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, k_tot, 0, k_tot, ne, o1_pre_env[ch].data(),
                o1_ref.has_bias ? (P + o1_ref.off_b) : nullptr, env1.data(), o1_pre_env[ch].data(), full_A);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    if (!fast_1e_fuse) {
      fir_slater::assemble_lowrank_A_kernel<T>
          <<<static_cast<unsigned int>((M_all * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, ne, rank, plr, P + lay_.off_lowrank_v, full_A);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  const double inv_denom = 1.0 / static_cast<double>(B_total * lay_.num_states * cfg_.determinants * ne * ne);
  T* cot_A = need_grad ? arena.alloc<T>(M_all * ne * ne) : nullptr;
  double* d_loss_b = arena.alloc<double>(B_c);
  fir_slater::fir_orb_mse_loss_cot_warp_kernel<T>
      <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          B_c, lay_.num_states, cfg_.determinants, ne, sys_.n_alpha(), sys_.n_beta(), inv_denom, full_A,
          d_target_alpha_c, d_target_beta_c, cot_A, d_loss_b);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (need_grad) {
    DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));

    {
      ScopedHighPrecisionMatmul hp_guard(ctx);
      T* dP = (rank > 0) ? arena.alloc<T>(M_all * ne * rank) : nullptr;
      if (rank > 0) {
        fir_slater::launch_fir_lowrank_dP_from_invT<T>(ctx, B_c, k_tot, ne, rank, cot_A, nullptr, nullptr,
                                                       P + lay_.off_lowrank_v, dP);

        const std::size_t sz_v = k_tot * rank * ne;
        T* dV_b = arena.alloc<T>(B_c * sz_v);
        blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, rank, ne, ne, T(1), plr,
                                      rank, static_cast<long long>(ne * rank), cot_A, ne,
                                      static_cast<long long>(ne * ne), T(0), dV_b, ne,
                                      static_cast<long long>(rank * ne), M_all);
        detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dV_b, lay_.off_lowrank_v, sz_v, nullptr,
                                                 d_grad_params_acc, {}, nullptr, lay_.blk_lowrank_v);
      }

      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        DeviceArenaScope ch_scope(arena);
        DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        fir_slater::launch_fir_gather_dorb_from_invT<T>(ctx, B_c, ne, ns, s0, k_tot, 0, k_tot, ne, cot_A, nullptr,
                                                        nullptr, dY1.data());
        fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_1e_spec, ch, cfg_.envelope_cutoff,
                                          P, d_ae, d_r_ae, o1_pre_env[ch], dY1, dX1, d_grad_params_acc, {}, nullptr,
                                          nullptr, env1_saved[ch].empty() ? nullptr : env1_saved[ch].data());
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        const auto& o1_ref = lay_.orbital_1e[ch];
        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ns, g_ch_v[ch], ConstDeviceMatrixView<T>(P + o1_ref.off_w, d_g, m1), dX1, dg_ch,
            DeviceMatrixView<T>(d_grad_params_acc + o1_ref.off_w, d_g, m1),
            o1_ref.has_bias ? (d_grad_params_acc + o1_ref.off_b) : nullptr, true, false, nullptr, o1_ref.blk_idx,
            o1_ref.has_bias, {}, o1_ref.off_w, o1_ref.has_bias ? o1_ref.off_b : 0, nullptr);
        fir_slater::scatter_add_spin_rows_kernel<T>
            <<<static_cast<unsigned int>((dg_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();

        if (rank > 0) {
          DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          fir_slater::launch_fir_gather_dorb_from_invT<T>(ctx, B_c, ne, ns, s0, k_tot, 0, k_tot, rank, dP, nullptr,
                                                          nullptr, dYr.data());
          fir_nbr::eval_fir_envelope_vjp<T>(ctx, arena, B_c, B_total, ne, s0, lay_.env_lr_spec, ch,
                                            cfg_.envelope_cutoff, P, d_ae, d_r_ae, olr_lin[ch], dYr, dXr,
                                            d_grad_params_acc, {}, nullptr, nullptr,
                                            envr_saved[ch].empty() ? nullptr : envr_saved[ch].data());
          DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          const auto& olr_ref = lay_.orbital_lr[ch];
          detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ns, a_ch_v[ch],
                                        ConstDeviceMatrixView<T>(P + olr_ref.off_w, d_a, mr), dXr, da_ch,
                                        DeviceMatrixView<T>(d_grad_params_acc + olr_ref.off_w, d_a, mr), nullptr, true,
                                        false, nullptr, olr_ref.blk_idx, false, {}, olr_ref.off_w, 0, nullptr);
          fir_slater::scatter_add_spin_rows_kernel<T>
              <<<static_cast<unsigned int>((da_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    DeviceMatrixView<T> dg0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg0.data(), 0, dg0.size() * sizeof(T), ctx.stream()));
    DeviceMatrixView<T> dQ_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> dK_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    DeviceMatrixView<T> dV_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> da_tmp = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> dz_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    DeviceMatrixView<T> dg_in = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    T* dB_dir_tmp = (g.E_dir_alloc > 0) ? arena.alloc<T>(g.E_dir_alloc * H) : nullptr;

    std::size_t rev_d = n_dense;
    for (std::size_t t = L; t-- > 0;) {
      if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == t) {
        --rev_d;
        const auto& da = lay_.dense_attn[rev_d];
        const auto& dm = lay_.dense_mlp[rev_d];

        launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(ctx, arena, B_c, B_total, ne, d_a, da_prenorm[rev_d].data(), P,
                                                       cfg_.use_layer_norm ? &lay_.dense_norm_a[rev_d] : nullptr,
                                                       da_cur.data(), nullptr, da_after_attn[rev_d].data(), nullptr,
                                                       nullptr, dz_a.data(), da_tmp.data(), nullptr, d_grad_params_acc,
                                                       {}, nullptr, nullptr);
        std::swap(da_cur, da_tmp);

        detail::linear_vjp_chunked<T>(
            ctx, B_c, B_total, ne, g_post[t], ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dz_a, dg_cur,
            DeviceMatrixView<T>(d_grad_params_acc + dm.w_ga.off_w, d_g, d_a), d_grad_params_acc + dm.off_b_a, true,
            true, nullptr, dm.w_ga.blk_idx, true, {}, dm.w_ga.off_w, dm.off_b_a, nullptr);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, da_after_attn[rev_d],
                                      ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), dz_a, da_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + dm.w_aa.off_w, d_a, d_a), nullptr, true,
                                      true, nullptr, dm.w_aa.blk_idx, false, {}, dm.w_aa.off_w, 0, nullptr);

        fir_attn::launch_fir_attn_vjp_csr<T>(ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, (1 + rev_d) * H,
                                             dq_mat[rev_d].data(), dk_mat[rev_d].data(), dv_mat[rev_d].data(),
                                             da_cur.data(), d_alpha_self[rev_d], d_alpha_edge[rev_d], nullptr,
                                             dQ_tmp.data(), dK_tmp.data(), dV_tmp.data(), dB_dir_tmp);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(ctx, arena, g, B_total, lay_.m_rep_ee, H, da.pair_w, pair_f_ee_u,
                                                    nullptr, dB_dir_tmp, d_grad_params_acc, {}, nullptr, nullptr);

        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, g_post[t],
                                      ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dQ_tmp, dg_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + da.q_w.off_w, d_g, d_qk), nullptr, true,
                                      true, nullptr, da.q_w.blk_idx, false, {}, da.q_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, da_in[rev_d],
                                      ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), dQ_tmp, da_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + da.q_w_a.off_w, d_a, d_qk), nullptr, true,
                                      true, nullptr, da.q_w_a.blk_idx, false, {}, da.q_w_a.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, g_post[t],
                                      ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dK_tmp, dg_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + da.k_w.off_w, d_g, d_qk), nullptr, true,
                                      true, nullptr, da.k_w.blk_idx, false, {}, da.k_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, g_post[t],
                                      ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dV_tmp, dg_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + da.v_w.off_w, d_g, d_a), nullptr, true,
                                      true, nullptr, da.v_w.blk_idx, false, {}, da.v_w.off_w, 0, nullptr);
      } else if (t == 0) {
        DeviceMatrixView<T> da_pre = da_cur;
        if (cfg_.use_layer_norm) {
          launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
              ctx, arena, B_c, B_total, ne, d_a, a0_prenorm.data(), P, &lay_.norm_a0, da_cur.data(), nullptr, nullptr,
              nullptr, nullptr, nullptr, da_tmp.data(), nullptr, d_grad_params_acc, {}, nullptr, nullptr);
          da_pre = da_tmp;
        }
        const auto& a0 = lay_.attn_l0;
        fir_attn::launch_fir_attn_vjp_csr<T>(ctx, arena, g, H, cfg_.qk_dim, cfg_.heads_dim, B_stride, 0, q0.data(),
                                             k0.data(), v0.data(), da_pre.data(), alpha_self0, alpha_edge0, nullptr,
                                             dQ_tmp.data(), dK_tmp.data(), dV_tmp.data(), dB_dir_tmp);
        fir_attn::launch_fir_pair_w_vjp_kfac_csr<T>(ctx, arena, g, B_total, lay_.m_rep_ee, H, a0.pair_w, pair_f_ee_u,
                                                    nullptr, dB_dir_tmp, d_grad_params_acc, {}, nullptr, nullptr);

        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, g_post[0],
                                      ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dQ_tmp, dg_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + a0.q_w.off_w, d_g, d_qk), nullptr, true,
                                      true, nullptr, a0.q_w.blk_idx, false, {}, a0.q_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, g_post[0],
                                      ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dK_tmp, dg_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + a0.k_w.off_w, d_g, d_qk), nullptr, true,
                                      true, nullptr, a0.k_w.blk_idx, false, {}, a0.k_w.off_w, 0, nullptr);
        detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, g_post[0],
                                      ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dV_tmp, dg_cur,
                                      DeviceMatrixView<T>(d_grad_params_acc + a0.v_w.off_w, d_g, d_a), nullptr, true,
                                      true, nullptr, a0.v_w.blk_idx, false, {}, a0.v_w.off_w, 0, nullptr);
      }

      const std::size_t n_mlp = lay_.mlp[t].size();
      if (n_mlp == 0)
        continue;

      ConstDeviceMatrixView<T> g_in_mat = (t == 0) ? g0 : g_post[t - 1];
      DeviceArenaScope mlp_vjp_scope(arena);
      DeviceMatrixView<T> dz = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
      const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
      launch_fused_rmsnorm_tanh_res_g0_vjp_commit<T>(
          ctx, arena, B_c, B_total, ne, d_g, cfg_.use_layer_norm ? g_prenorm[t].data() : g_post[t].data(), P,
          cfg_.use_layer_norm ? &lay_.norm_g[t] : nullptr, dg_cur.data(), nullptr, g_in_mat.data(), g0.data(), gs_ptr,
          dz.data(), dg_in.data(), (t > 0) ? dg0.data() : nullptr, d_grad_params_acc, {}, nullptr, nullptr);

      if (t > 0) {
        T* dg0_scale_b = arena.alloc<T>(B_c * d_g);
        launch_g0_scale_per_walker_grad<T>(ctx, B_c, ne, d_g, dg_in.data(), g0.data(), dg0_scale_b);
        detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dg0_scale_b, lay_.g0_scale[t - 1].off, d_g, nullptr,
                                                 d_grad_params_acc, {}, nullptr, lay_.g0_scale[t - 1].blk_idx);
      }

      for (std::size_t p = n_mlp; p-- > 0;) {
        const auto& mr = lay_.mlp[t][p];
        ConstDeviceMatrixView<T> X_p = (p == 0) ? g_in_mat : ConstDeviceMatrixView<T>(mlp_y[t][p - 1]);
        DeviceMatrixView<T> dW_p(d_grad_params_acc + mr.off_w, mr.in_dim, mr.out_dim);
        T* db_p = d_grad_params_acc + mr.off_b;
        if (p == 0) {
          detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, X_p,
                                        ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dg_in, dW_p,
                                        db_p, true, true, nullptr, mr.blk_idx, true, {}, mr.off_w, mr.off_b, nullptr);
        } else {
          DeviceMatrixView<T> dx = make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
          detail::linear_vjp_chunked<T>(ctx, B_c, B_total, ne, X_p,
                                        ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz, dx, dW_p,
                                        db_p, true, false, nullptr, mr.blk_idx, true, {}, mr.off_w, mr.off_b, nullptr);
          detail_fir::launch_tanh_vjp_inplace<T>(ctx, mlp_y[t][p - 1].data(), dx.data(), dx.size());
          dz = dx;
        }
      }
      std::swap(dg_cur, dg_in);
    }

    detail_fir::launch_add_vec_inplace<T>(ctx, dg0.size(), dg_cur.data(), dg0.data());

    if (g.has_en_cutoff) {
      fir_nbr::launch_sparse_embed_vjp_kfac<T>(ctx, B_c, B_total, g, d_atom, lay_.feat_spec.d1_in, d_g, lay_.embed,
                                               d_spins_.data(), f_en_val, dg0, d_grad_params_acc, {}, nullptr, nullptr);
    } else {
      detail::linear_vjp_chunked<T>(
          ctx, B_c, B_total, ne, feat_dense, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), dg0,
          DeviceMatrixView<T>{}, DeviceMatrixView<T>(d_grad_params_acc + lay_.embed.off_w, d_in, d_g), nullptr, true,
          false, nullptr, lay_.embed.blk_idx, false, {}, lay_.embed.off_w, 0, nullptr);
    }
  }

  std::vector<double> h_loss(B_c, 0.0);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_loss.data(), d_loss_b, B_c * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  double sum_loss = 0.0;
  for (double v : h_loss)
    sum_loss += v;
  return sum_loss;
}

template <typename T>
double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext& ctx,
                                                          std::size_t B,
                                                          const T* d_R,
                                                          const T* d_target_alpha,
                                                          const T* d_target_beta,
                                                          T* d_grad_params_out) const {
  ctx.bind_device();
  if (d_grad_params_out != nullptr && num_params_ > 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_params_out, 0, num_params_ * sizeof(T), ctx.stream()));
  }
  if (B == 0)
    return 0.0;

  maybe_release_idle_caches(ctx, 6ULL << 30);

  const std::size_t D = sys_.coord_dim();
  const std::size_t ne = sys_.num_electrons();
  const std::size_t n_alpha = sys_.n_alpha();
  const std::size_t n_beta = sys_.n_beta();
  const std::size_t s_a = lay_.num_states * n_alpha * n_alpha;
  const std::size_t s_b = lay_.num_states * n_beta * n_beta;
  const unsigned mode = d_grad_params_out ? 1u : 0u;

  const std::size_t base_cap = (this->vjp_chunk_size() > 0) ? this->vjp_chunk_size() : 256;
  const std::size_t auto_cap = std::is_same_v<T, float>
                                   ? ((ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : base_cap)))
                                   : ((ne >= 200) ? 32 : ((ne >= 100) ? 64 : ((ne >= 80) ? 128 : base_cap)));
  std::size_t chunk = std::min(base_cap, auto_cap);
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  const std::size_t pb = this->walker_bytes_[this->Pretrain][mode];
  if (pb > 0 && capture == cudaStreamCaptureStatusNone) {
    const std::size_t avail = ctx.free_and_total_vram().first + ctx.arena().reusable_bytes();
    const std::size_t safe_budget =
        this->workspace_budget_ ? std::min(this->workspace_budget_, avail / 3) : (avail / 3);
    chunk = std::min(chunk, std::max<std::size_t>(1, safe_budget / pb));
  }
  if constexpr (std::is_same_v<T, float>) {
    if (chunk > 1 && std::min(B, chunk) * ne == 7680) {
      chunk = std::max<std::size_t>(1, std::min(B, chunk) / 2);
    }
  }

  double total_loss = 0.0;
  this->walker_chunks(ctx, B, chunk, this->Pretrain, mode, [&](std::size_t b0, std::size_t B_c) {
    const T* ta_c = (d_target_alpha != nullptr) ? (d_target_alpha + b0 * s_a) : nullptr;
    const T* tb_c = (d_target_beta != nullptr) ? (d_target_beta + b0 * s_b) : nullptr;
    total_loss += eval_orbitals_mse_grad_chunk(ctx, B_c, B, d_R + b0 * D, ta_c, tb_c, d_grad_params_out);
  });
  return total_loss;
}

// =============================================================================
// Explicit Instantiations (`float` and `double`)
// =============================================================================

#define FIR_INSTANTIATE_VJP(T)                                                                                         \
  template void GpuFirNodusFormer<T>::eval_param_grad_chunk(                                                           \
      CudaContext&, std::size_t, std::size_t, const T*, const T*, T*, bool, DeviceMatrixView<T>, DeviceKfacStats<T>*,  \
      T*, T*, typename GpuFirNodusFormer<T>::TapeLevel, std::size_t,                                                   \
      const typename GpuFirNodusFormer<T>::FirCsrChunk*) const;                                                        \
  template void GpuFirNodusFormer<T>::eval_param_grad_batch_view(                                                      \
      CudaContext&, std::size_t, const T*, const T*, T*, DeviceMatrixView<T>, DeviceKfacStats<T>*, T*, T*) const;      \
  template double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_chunk(CudaContext&, std::size_t, std::size_t, const T*, \
                                                                     const T*, const T*, T*) const;                    \
  template double GpuFirNodusFormer<T>::eval_orbitals_mse_grad_batch(CudaContext&, std::size_t, const T*, const T*,    \
                                                                     const T*, T*) const;
FIR_INSTANTIATE_VJP(float)
FIR_INSTANTIATE_VJP(double)
#undef FIR_INSTANTIATE_VJP

}  // namespace ferminet::cuda
