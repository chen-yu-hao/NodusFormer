#pragma once

#include "net_fir_nodusformer_attn.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ferminet::cuda::fir_jas {

// =============================================================================
// 0. Analytic `simple_ee` Jastrow Primal + Parameter VJP Directly From `d_R`
//    (Zero dense `d_ee` / `d_r_ee` buffers; exact match to `ferminet/net/jastrow.hpp`)
// =============================================================================

template <typename T>
__global__ void fir_simple_ee_primal_vjp_kernel(std::size_t B_c,
                                                detail::GpuJastrowParams jp,
                                                const T* __restrict__ params,
                                                const T* __restrict__ d_R,
                                                T* __restrict__ j_val_out,
                                                T* __restrict__ dj_anti_out,
                                                T* __restrict__ dj_par_out) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c)
    return;

  const std::size_t ne = static_cast<std::size_t>(jp.nelec);
  const std::size_t na = static_cast<std::size_t>(jp.n_alpha);
  const T* R_b = d_R + b * 3 * ne;

  auto sgn_d = [](double x) -> double { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); };
  const double raw_anti = static_cast<double>(params[jp.off_ee_anti]);
  const double raw_par = static_cast<double>(params[jp.off_ee_par]);
  const double a_anti = fabs(raw_anti);
  const double a_par = fabs(raw_par);
  const double sgn_anti = sgn_d(raw_anti);
  const double sgn_par = sgn_d(raw_par);
  constexpr double kCuspPar3D = 0.25;
  constexpr double kCuspAnti3D = 0.50;
  const double num_par = -kCuspPar3D * a_par * a_par;
  const double num_anti = -kCuspAnti3D * a_anti * a_anti;
  const bool need_vjp = (dj_anti_out != nullptr) || (dj_par_out != nullptr);

  double j_loc = 0.0, dja_loc = 0.0, djp_loc = 0.0;
  const std::size_t n_upairs = (ne * (ne - 1)) >> 1;
  for (std::size_t up = static_cast<std::size_t>(lane); up < n_upairs; up += 32) {
    // Unpack upper-triangular index `up` -> `(i < j)` in O(1):
    const double disc = static_cast<double>(2 * ne - 1);
    std::size_t i =
        static_cast<std::size_t>(floor(0.5 * (disc - sqrt(fmax(0.0, disc * disc - 8.0 * static_cast<double>(up))))));
    while ((i + 1) * (2 * ne - i - 2) / 2 <= up)
      ++i;
    while (i * (2 * ne - i - 1) / 2 > up)
      --i;
    const std::size_t j = (i + 1) + (up - i * (2 * ne - i - 1) / 2);

    const T* ri = R_b + i * 3;
    const T* rj = R_b + j * 3;
    const double vx = static_cast<double>(rj[0]) - static_cast<double>(ri[0]);
    const double vy = static_cast<double>(rj[1]) - static_cast<double>(ri[1]);
    const double vz = static_cast<double>(rj[2]) - static_cast<double>(ri[2]);
    const double r = sqrt(vx * vx + vy * vy + vz * vz);
    const bool same_sp = ((i < na) == (j < na));
    if (same_sp) {
      const double inv = 1.0 / (a_par + r);
      j_loc += num_par * inv;
      if (need_vjp)
        djp_loc += -kCuspPar3D * sgn_par * a_par * (a_par + 2.0 * r) * inv * inv;
    } else {
      const double inv = 1.0 / (a_anti + r);
      j_loc += num_anti * inv;
      if (need_vjp)
        dja_loc += -kCuspAnti3D * sgn_anti * a_anti * (a_anti + 2.0 * r) * inv * inv;
    }
  }

  j_loc = fir_math::warp_sum<double>(j_loc);
  if (need_vjp) {
    dja_loc = fir_math::warp_sum<double>(dja_loc);
    djp_loc = fir_math::warp_sum<double>(djp_loc);
  }
  if (lane == 0) {
    if (j_val_out != nullptr)
      j_val_out[b] = static_cast<T>(j_loc);
    if (dj_anti_out != nullptr)
      dj_anti_out[b] = static_cast<T>(dja_loc);
    if (dj_par_out != nullptr)
      dj_par_out[b] = static_cast<T>(djp_loc);
  }
}

template <typename T>
inline void launch_fir_simple_ee_primal_and_vjp(CudaContext& ctx,
                                                DeviceArena& arena,
                                                std::size_t B_c,
                                                std::size_t B_total,
                                                const detail::GpuJastrowParams& jp,
                                                const T* d_params,
                                                const T* d_R_c,
                                                T* d_j_val_out,
                                                bool do_vjp,
                                                const T* d_walker_weights,
                                                T* d_grad_params_acc,
                                                DeviceMatrixView<T> spring_dO,
                                                DeviceKfacStats<T>* kfac_stats) {
  if (B_c == 0)
    return;
  if (!jp.enabled || jp.nelec < 2) {
    if (d_j_val_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(d_j_val_out, 0, B_c * sizeof(T), ctx.stream()));
    }
    return;
  }
  DeviceArenaScope scope(arena);
  T* d_dj_anti = do_vjp ? arena.alloc<T>(B_c) : nullptr;
  T* d_dj_par = do_vjp ? arena.alloc<T>(B_c) : nullptr;
  fir_simple_ee_primal_vjp_kernel<T><<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      B_c, jp, d_params, d_R_c, d_j_val_out, d_dj_anti, d_dj_par);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (!do_vjp)
    return;
  const std::size_t b_tot = (B_total > 0) ? B_total : B_c;
  detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_anti, jp.off_ee_anti, 1, d_walker_weights,
                                           d_grad_params_acc, spring_dO, kfac_stats, jp.blk_ee_anti);
  detail::commit_per_walker_param_block<T>(ctx, B_c, b_tot, d_dj_par, jp.off_ee_par, 1, d_walker_weights,
                                           d_grad_params_acc, spring_dO, kfac_stats, jp.blk_ee_par);
}

// =============================================================================
// 1. Device Helpers: Half-Warp Reduce, Combined p=4 Cutoff * Rational Damping,
//    Native-T SiLU, Contiguous Sparse-Jet Allocator
// =============================================================================

template <typename T>
__device__ __forceinline__ T halfwarp_sum(T val, unsigned int hw_mask) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    val += __shfl_xor_sync(hw_mask, val, off);
  }
  return val;
}

template <typename T>
__device__ __forceinline__ T ldg_val(const T* ptr) {
#if defined(__CUDA_ARCH__)
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

template <typename T>
__device__ __forceinline__ bool
eval_combined_damping_u(T u_sq, T c_J, T s_J, T alpha_J, double& d0, double& d1, double& d2) {
  T g_t = T(0), g1_t = T(0), g2_t = T(0);
  if (!fir_math::eval_p4_cutoff_u<T>(u_sq, c_J, g_t, g1_t, g2_t)) {
    d0 = 0.0;
    d1 = 0.0;
    d2 = 0.0;
    return false;
  }
  const double u = static_cast<double>(u_sq);
  const double s = static_cast<double>(s_J);
  const double a = static_cast<double>(alpha_J);
  const double g = static_cast<double>(g_t);
  const double g1 = static_cast<double>(g1_t);
  const double g2 = static_cast<double>(g2_t);
  const double q = 1.0 / (1.0 + a * u);
  const double r0 = s * q;
  const double r1 = -s * a * q * q;
  const double r2 = 2.0 * s * a * a * q * q * q;
  d0 = r0 * g;
  d1 = r1 * g + r0 * g1;
  d2 = r2 * g + 2.0 * r1 * g1 + r0 * g2;
  return true;
}

template <typename T>
__device__ __forceinline__ bool eval_combined_damping_u_t(T u_sq, T c_J, T s_J, T alpha_J, T& d0, T& d1, T& d2) {
  T g = T(0), g1 = T(0), g2 = T(0);
  if (!fir_math::eval_p4_cutoff_u<T>(u_sq, c_J, g, g1, g2)) {
    d0 = T(0);
    d1 = T(0);
    d2 = T(0);
    return false;
  }
  const T q = T(1) / fir_math::fma_t(alpha_J, u_sq, T(1));
  const T r0 = s_J * q;
  const T r1 = -r0 * alpha_J * q;
  const T r2 = T(-2) * r1 * alpha_J * q;
  d0 = r0 * g;
  d1 = fir_math::fma_t(r1, g, r0 * g1);
  d2 = fir_math::fma_t(r2, g, fir_math::fma_t(T(2) * r1, g1, r0 * g2));
  return true;
}

template <typename T>
__device__ __forceinline__ T silu_val_dev(T x) {
  T sig = T(0);
  if (x >= T(0)) {
    sig = T(1) / (T(1) + fir_math::exp_t(-x));
  } else {
    const T ex = fir_math::exp_t(x);
    sig = ex / (T(1) + ex);
  }
  return x * sig;
}

template <typename T>
__global__ void tanh_add_bias_kernel(std::size_t rows,
                                     std::size_t cols,
                                     const T* __restrict__ bias,
                                     T* __restrict__ mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  mat[idx] = fir_math::tanh_t(mat[idx] + bias[idx % cols]);
}

/// Allocate a contiguous `FirSparseJetView<T>` (`val`, `lap`, `jac` packed back-to-back)
/// so `launch_sparse_linear_jet` can merge all 3 planes into ONE cuBLAS GEMM when supported.
template <typename T>
inline fir_attn::FirSparseJetView<T> make_contiguous_sparse_jet(DeviceArena& arena,
                                                                std::size_t B_c,
                                                                std::size_t ne,
                                                                std::size_t E_dir_total,
                                                                std::size_t E_dir_alloc,
                                                                std::size_t C) {
  fir_attn::FirSparseJetView<T> v{};
  v.B_c = B_c;
  v.ne = ne;
  v.E_dir_total = E_dir_total;
  v.S_tot = B_c * ne + E_dir_total;
  v.C = C;
  const std::size_t bn = B_c * ne;
  const std::size_t s_alloc = bn + std::max(E_dir_total, E_dir_alloc);
  if (bn > 0 && C > 0) {
    T* buf = arena.alloc<T>((2 * bn + 3 * s_alloc) * C);
    v.val = buf;
    v.lap = buf + bn * C;
    v.jac = buf + 2 * bn * C;
  }
  return v;
}

// =============================================================================
// 2. Cutoff-Sparse Bounded Neural Pair Jastrow (Fixed-Cap & Exact-CSR)
// =============================================================================

/// Warp-per-edge `pctx` builder for Fixed-Cap graphs: eliminates `% pair_in` divisions and reads
/// `nj_u` once for both `0.5 * (u_i + u_j)` and `0.5 * (u_i - u_j)^2`.
template <typename T>
__global__ void build_nj_pctx_fixed_cap_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t jas_upair_cap,
                                               std::size_t d_u,
                                               const int* __restrict__ jas_edge_cnt,
                                               const std::uint32_t* __restrict__ jas_upair_ab,
                                               const T* __restrict__ pair_f_u,
                                               const T* __restrict__ nj_u,
                                               T* __restrict__ pctx_out) {
  const std::size_t up = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (up >= B_c * jas_upair_cap)
    return;

  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t b = up / jas_upair_cap;
  const int u_loc = static_cast<int>(up % jas_upair_cap);
  T* dst = pctx_out + up * pair_in;

  if (u_loc >= jas_edge_cnt[b]) {
    for (std::size_t c = static_cast<std::size_t>(lane); c < pair_in; c += 32)
      dst[c] = T(0);
    return;
  }

  // `kPairFeatDim == 32`: 1:1 coalesced copy across the 32 lanes
  dst[lane] = pair_f_u[up * fir_math::kPairFeatDim + static_cast<std::size_t>(lane)];

  const std::uint32_t ab = jas_upair_ab[up];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const T* ui_ptr = nj_u + (b * ne + i) * d_u;
  const T* uj_ptr = nj_u + (b * ne + j) * d_u;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_u; c += 32) {
    const T ui = ui_ptr[c];
    const T uj = uj_ptr[c];
    const T diff = ui - uj;
    dst[fir_math::kPairFeatDim + c] = static_cast<T>(0.5) * (ui + uj);
    dst[fir_math::kPairFeatDim + d_u + c] = static_cast<T>(0.5) * diff * diff;
  }
}

/// Warp-per-edge `pctx` builder for Exact-CSR graphs.
template <typename T>
__global__ void build_nj_pctx_csr_kernel(std::size_t E_jas_u_total,
                                         std::size_t ne,
                                         std::size_t d_u,
                                         const int* __restrict__ jas_upair_w,
                                         const std::uint32_t* __restrict__ jas_upair_ab,
                                         const T* __restrict__ pair_f_u,
                                         const T* __restrict__ nj_u,
                                         T* __restrict__ pctx_out) {
  const std::size_t u = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (u >= E_jas_u_total)
    return;

  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  T* dst = pctx_out + u * pair_in;
  dst[lane] = pair_f_u[u * fir_math::kPairFeatDim + static_cast<std::size_t>(lane)];

  const std::size_t b = static_cast<std::size_t>(jas_upair_w[u]);
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const T* ui_ptr = nj_u + (b * ne + i) * d_u;
  const T* uj_ptr = nj_u + (b * ne + j) * d_u;
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_u; c += 32) {
    const T ui = ui_ptr[c];
    const T uj = uj_ptr[c];
    const T diff = ui - uj;
    dst[fir_math::kPairFeatDim + c] = static_cast<T>(0.5) * (ui + uj);
    dst[fir_math::kPairFeatDim + d_u + c] = static_cast<T>(0.5) * diff * diff;
  }
}

/// Fused Fixed-Cap Pair Jastrow `tanh(pre_h + b1) + dot(W2) + damped_tanh_sum + optional in-place dh_u`.
/// Eliminates `z_u`, `dz_u`, `dh_u` allocations, the `h_u @ W2` GEMM, and 3 separate kernels!
template <typename T, bool ExactDh48, bool DoValGrad>
__global__ __launch_bounds__(256) void nj_fused_act_w2_sum_bwd_fixed_cap_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t jas_upair_cap,
    std::size_t d_h,
    T c_J,
    T s_J,
    T alpha_J,
    const T* __restrict__ d_R,
    const int* __restrict__ jas_edge_cnt,
    const std::uint32_t* __restrict__ jas_upair_ab,
    const T* __restrict__ b1,
    const T* __restrict__ w2,
    T* __restrict__ h_u_inout,
    T* __restrict__ j_neural_out,
    T* __restrict__ d_u_damp_out,
    bool use_r_smem) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const unsigned int pb = static_cast<unsigned int>(blockIdx.y);
  const unsigned int n_pb = static_cast<unsigned int>(gridDim.y);

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int hw = tid >> 4;
  const unsigned int lane16 = tid & 15u;
  const unsigned int hw_mask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
  const int hw_root = static_cast<int>(tid & ~15u);

  const std::size_t D = 3 * ne;
  extern __shared__ unsigned char smem_raw[];
  T* s_ptr = reinterpret_cast<T*>(smem_raw);
  T* s_b1 = nullptr;
  T* s_w2 = nullptr;
  if constexpr (!ExactDh48) {
    s_b1 = s_ptr;
    s_w2 = s_b1 + d_h;
    s_ptr = s_w2 + d_h;
    for (std::size_t c = tid; c < d_h; c += 256) {
      s_b1[c] = b1[c];
      s_w2[c] = w2[c];
    }
  }
  T* s_R = s_ptr;
  const T* R_b = d_R + b * D;
  if (use_r_smem) {
    for (std::size_t d = tid; d < D; d += 256)
      s_R[d] = R_b[d];
  }
  __shared__ double s_warp_j[8];
  if (!ExactDh48 || use_r_smem)
    __syncthreads();
  const T* R_src = use_r_smem ? s_R : R_b;

  T b0 = T(0), b1v = T(0), b2 = T(0);
  T w0 = T(0), w1v = T(0), w2v = T(0);
  if constexpr (ExactDh48) {
    b0 = b1[lane16];
    b1v = b1[lane16 + 16u];
    b2 = b1[lane16 + 32u];
    w0 = w2[lane16];
    w1v = w2[lane16 + 16u];
    w2v = w2[lane16 + 32u];
  }

  const int cnt = jas_edge_cnt[b];
  const std::size_t base = b * jas_upair_cap;
  const int start = static_cast<int>(pb * 16u + hw);
  const int stride = static_cast<int>(n_pb * 16u);

  double j_sum = 0.0;
  for (int u_loc = start; u_loc < cnt; u_loc += stride) {
    const std::size_t up = base + static_cast<std::size_t>(u_loc);
    T* h_row = h_u_inout + up * (ExactDh48 ? std::size_t(48) : d_h);

    T h0 = T(0), h1 = T(0), h2 = T(0);
    T z_part = T(0);
    if constexpr (ExactDh48) {
      h0 = fir_math::tanh_t(h_row[lane16] + b0);
      h1 = fir_math::tanh_t(h_row[lane16 + 16u] + b1v);
      h2 = fir_math::tanh_t(h_row[lane16 + 32u] + b2);
      z_part = fir_math::fma_t(h2, w2v, fir_math::fma_t(h1, w1v, h0 * w0));
    } else {
      for (std::size_t c = lane16; c < d_h; c += 16) {
        const T hv = fir_math::tanh_t(h_row[c] + s_b1[c]);
        if constexpr (DoValGrad)
          h_row[c] = hv;
        z_part = fir_math::fma_t(hv, s_w2[c], z_part);
      }
    }
    const T z = halfwarp_sum<T>(z_part, hw_mask);

    T dz = T(0);
    if (lane16 == 0u) {
      const std::uint32_t ab = jas_upair_ab[up];
      const std::size_t i = static_cast<std::size_t>(ab >> 16);
      const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
      const T* ri = R_src + i * 3;
      const T* rj = R_src + j * 3;
      const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
      const T u_sq = vx * vx + vy * vy + vz * vz;

      T d0 = T(0), d1 = T(0), d2 = T(0);
      eval_combined_damping_u_t<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2);
      const T th = fir_math::tanh_t(z);
      j_sum += static_cast<double>(d0 * th);
      if constexpr (DoValGrad) {
        dz = d0 * (T(1) - th * th);
        d_u_damp_out[up] = d1 * th;
      }
    }
    if constexpr (DoValGrad) {
      dz = __shfl_sync(hw_mask, dz, hw_root);
      if constexpr (ExactDh48) {
        h_row[lane16] = (dz * w0) * (T(1) - h0 * h0);
        h_row[lane16 + 16u] = (dz * w1v) * (T(1) - h1 * h1);
        h_row[lane16 + 32u] = (dz * w2v) * (T(1) - h2 * h2);
      } else {
        for (std::size_t c = lane16; c < d_h; c += 16) {
          const T hv = h_row[c];
          h_row[c] = (dz * s_w2[c]) * (T(1) - hv * hv);
        }
      }
    }
  }

  if (j_neural_out != nullptr) {
    j_sum = fir_math::warp_sum<double>(j_sum);
    if ((tid & 31u) == 0u)
      s_warp_j[tid >> 5] = j_sum;
    __syncthreads();
    if (tid == 0u) {
      double tot = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        tot += s_warp_j[w];
      if (n_pb == 1u) {
        j_neural_out[b] = static_cast<T>(tot);
      } else if (tot != 0.0) {
        fir_math::atomic_add_t<T>(j_neural_out + b, static_cast<T>(tot));
      }
    }
  }
}

/// Fused Exact-CSR Pair Jastrow kernel:
/// - Mode 0: primal only (`j_neural_out` only, zero writes to `h_u_inout`)
/// - Mode 1: `val_grad` (overwrites `h_u_inout` IN-PLACE with `dh_u`, writes `d_u_damp_out` & `j_neural_out`)
/// - Mode 2: `param_grad` fwd (writes `tanh(pre_h + b1)` into `h_u_inout`, `dz_u_out` with optional `slater_weights`, &
/// `j_neural_out`)
template <typename T, bool ExactDh48, int Mode>
__global__ __launch_bounds__(256) void nj_fused_act_w2_sum_csr_kernel(std::size_t B_c,
                                                                      std::size_t ne,
                                                                      std::size_t d_h,
                                                                      T c_J,
                                                                      T s_J,
                                                                      T alpha_J,
                                                                      const T* __restrict__ d_R,
                                                                      const std::size_t* __restrict__ jas_u_row_ptr,
                                                                      const std::uint32_t* __restrict__ jas_upair_ab,
                                                                      const T* __restrict__ b1,
                                                                      const T* __restrict__ w2,
                                                                      const T* __restrict__ slater_weights,
                                                                      T* __restrict__ h_u_inout,
                                                                      T* __restrict__ j_neural_out,
                                                                      T* __restrict__ dz_or_damp_out,
                                                                      bool use_r_smem) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const unsigned int pb = static_cast<unsigned int>(blockIdx.y);
  const unsigned int n_pb = static_cast<unsigned int>(gridDim.y);

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int hw = tid >> 4;
  const unsigned int lane16 = tid & 15u;
  const unsigned int hw_mask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
  const int hw_root = static_cast<int>(tid & ~15u);

  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];
  if (u0 >= u1) {
    if (tid == 0u && n_pb == 1u && j_neural_out != nullptr)
      j_neural_out[b] = T(0);
    return;
  }

  const std::size_t D = 3 * ne;
  extern __shared__ unsigned char smem_raw[];
  T* s_ptr = reinterpret_cast<T*>(smem_raw);
  T* s_b1 = nullptr;
  T* s_w2 = nullptr;
  if constexpr (!ExactDh48) {
    s_b1 = s_ptr;
    s_w2 = s_b1 + d_h;
    s_ptr = s_w2 + d_h;
    for (std::size_t c = tid; c < d_h; c += 256) {
      s_b1[c] = b1[c];
      s_w2[c] = w2[c];
    }
  }
  T* s_R = s_ptr;
  const T* R_b = d_R + b * D;
  if (use_r_smem) {
    for (std::size_t d = tid; d < D; d += 256)
      s_R[d] = R_b[d];
  }
  __shared__ double s_warp_j[8];
  if (!ExactDh48 || use_r_smem)
    __syncthreads();
  const T* R_src = use_r_smem ? s_R : R_b;

  T b0 = T(0), b1v = T(0), b2 = T(0);
  T w0 = T(0), w1v = T(0), w2v = T(0);
  if constexpr (ExactDh48) {
    b0 = b1[lane16];
    b1v = b1[lane16 + 16u];
    b2 = b1[lane16 + 32u];
    w0 = w2[lane16];
    w1v = w2[lane16 + 16u];
    w2v = w2[lane16 + 32u];
  }

  const T wb = (Mode == 2 && slater_weights != nullptr) ? slater_weights[b] : T(1);
  const std::size_t start = static_cast<std::size_t>(pb * 16u + hw);
  const std::size_t stride = static_cast<std::size_t>(n_pb * 16u);

  double j_sum = 0.0;
  for (std::size_t u = u0 + start; u < u1; u += stride) {
    T* h_row = h_u_inout + u * (ExactDh48 ? std::size_t(48) : d_h);

    T h0 = T(0), h1 = T(0), h2 = T(0);
    T z_part = T(0);
    if constexpr (ExactDh48) {
      h0 = fir_math::tanh_t(h_row[lane16] + b0);
      h1 = fir_math::tanh_t(h_row[lane16 + 16u] + b1v);
      h2 = fir_math::tanh_t(h_row[lane16 + 32u] + b2);
      if constexpr (Mode == 2) {
        h_row[lane16] = h0;
        h_row[lane16 + 16u] = h1;
        h_row[lane16 + 32u] = h2;
      }
      z_part = fir_math::fma_t(h2, w2v, fir_math::fma_t(h1, w1v, h0 * w0));
    } else {
      for (std::size_t c = lane16; c < d_h; c += 16) {
        const T hv = fir_math::tanh_t(h_row[c] + s_b1[c]);
        if constexpr (Mode == 1 || Mode == 2)
          h_row[c] = hv;
        z_part = fir_math::fma_t(hv, s_w2[c], z_part);
      }
    }
    const T z = halfwarp_sum<T>(z_part, hw_mask);

    T dz = T(0);
    if (lane16 == 0u) {
      const std::uint32_t ab = jas_upair_ab[u];
      const std::size_t i = static_cast<std::size_t>(ab >> 16);
      const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
      const T* ri = R_src + i * 3;
      const T* rj = R_src + j * 3;
      const T vx = rj[0] - ri[0], vy = rj[1] - ri[1], vz = rj[2] - ri[2];
      const T u_sq = vx * vx + vy * vy + vz * vz;

      T d0 = T(0), d1 = T(0), d2 = T(0);
      eval_combined_damping_u_t<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2);
      const T th = fir_math::tanh_t(z);
      j_sum += static_cast<double>(d0 * th);
      if constexpr (Mode == 1) {
        dz = d0 * (T(1) - th * th);
        dz_or_damp_out[u] = d1 * th;
      } else if constexpr (Mode == 2) {
        dz_or_damp_out[u] = wb * d0 * (T(1) - th * th);
      }
    }
    if constexpr (Mode == 1) {
      dz = __shfl_sync(hw_mask, dz, hw_root);
      if constexpr (ExactDh48) {
        h_row[lane16] = (dz * w0) * (T(1) - h0 * h0);
        h_row[lane16 + 16u] = (dz * w1v) * (T(1) - h1 * h1);
        h_row[lane16 + 32u] = (dz * w2v) * (T(1) - h2 * h2);
      } else {
        for (std::size_t c = lane16; c < d_h; c += 16) {
          const T hv = h_row[c];
          h_row[c] = (dz * s_w2[c]) * (T(1) - hv * hv);
        }
      }
    }
  }

  if (j_neural_out != nullptr) {
    j_sum = fir_math::warp_sum<double>(j_sum);
    if ((tid & 31u) == 0u)
      s_warp_j[tid >> 5] = j_sum;
    __syncthreads();
    if (tid == 0u) {
      double tot = 0.0;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        tot += s_warp_j[w];
      if (n_pb == 1u) {
        j_neural_out[b] = static_cast<T>(tot);
      } else if (tot != 0.0) {
        fir_math::atomic_add_t<T>(j_neural_out + b, static_cast<T>(tot));
      }
    }
  }
}

template <typename T>
__global__ void nj_dz_to_dh_kernel(std::size_t M_u,
                                   std::size_t d_h,
                                   const T* __restrict__ dz_u,
                                   const T* __restrict__ W2,
                                   const T* __restrict__ h_u,
                                   T* __restrict__ dh_u_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= M_u * d_h)
    return;
  const std::size_t c = idx % d_h;
  const std::size_t u = idx / d_h;
  const T h = h_u[idx];
  dh_u_out[idx] = dz_u[u] * W2[c] * (T(1) - h * h);
}

/// Zero-atomic Fixed-Cap Pair Jastrow `val_grad` gather (`!g.has_sep_jas`, `d_u <= 16`).
/// Replaces the 38-atomic/edge scatter with 1 half-warp (16 lanes) per electron `bi`!
template <typename T, bool HasMetric>
__global__ void nj_gather_val_grad_fixed_cap_hw16_kernel(std::size_t B_c,
                                                         std::size_t ne,
                                                         std::size_t ee_nbr_cap,
                                                         std::size_t jas_upair_cap,
                                                         std::size_t d_u,
                                                         const int* __restrict__ ee_nbr_cnt,
                                                         const int* __restrict__ ee_nbr_idx,
                                                         const int* __restrict__ ee_nbr_to_upair,
                                                         const T* __restrict__ d_R,
                                                         const T* __restrict__ d_spins,
                                                         const T* __restrict__ d_metric,
                                                         const T* __restrict__ pair_d1_u,
                                                         const T* __restrict__ d_u_damp,
                                                         const T* __restrict__ nj_u,
                                                         const T* __restrict__ dpctx_u,
                                                         T* __restrict__ du_out,
                                                         T* __restrict__ grad_r_acc) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
  const unsigned int lane16 = static_cast<unsigned int>(threadIdx.x) & 15u;
  const unsigned int hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  if (bi >= B_c * ne)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;

  const int cnt = ee_nbr_cnt[bi];
  const int* nbr_i = ee_nbr_idx + bi * ee_nbr_cap;
  const int* map_i = ee_nbr_to_upair + bi * ee_nbr_cap;
  const T spin_i = ldg_val(d_spins + i);
  const T ui = (lane16 < d_u) ? ldg_val(nj_u + bi * d_u + lane16) : T(0);

  T ri0 = T(0), ri1 = T(0), ri2 = T(0);
  T L0 = T(0), L1 = T(0), L2 = T(0), L3 = T(0), L4 = T(0), L5 = T(0), L6 = T(0), L7 = T(0), L8 = T(0);
  if (lane16 == 0u) {
    const T* ri = d_R + bi * 3;
    ri0 = ri[0];
    ri1 = ri[1];
    ri2 = ri[2];
    if constexpr (HasMetric) {
      const T* Li = d_metric + bi * 9;
      L0 = Li[0];
      L1 = Li[1];
      L2 = Li[2];
      L3 = Li[3];
      L4 = Li[4];
      L5 = Li[5];
      L6 = Li[6];
      L7 = Li[7];
      L8 = Li[8];
    }
  }

  T du_acc = T(0);
  T g0 = T(0), g1 = T(0), g2 = T(0);
  const std::size_t base_up = b * jas_upair_cap;

  for (int s = 0; s < cnt; ++s) {
    const int u_loc = map_i[s];
    if (u_loc < 0)
      continue;
    const std::size_t j = static_cast<std::size_t>(nbr_i[s]);
    const std::size_t up = base_up + static_cast<std::size_t>(u_loc);
    const T* dp = dpctx_u + up * pair_in;
    const std::size_t sp_off = (spin_i * ldg_val(d_spins + j) > T(0)) ? 0 : fir_math::kNumRbfPerSpin;

    const T rbf_term = ldg_val(dp + sp_off + lane16) * ldg_val(pair_d1_u + up * 16 + lane16);
    const T du_sc_sum = halfwarp_sum<T>(rbf_term, hw_mask);
    if (lane16 == 0u && grad_r_acc != nullptr) {
      const T two_du = T(2) * (du_sc_sum + ldg_val(d_u_damp + up));
      const T* rj = d_R + (b * ne + j) * 3;
      const T dx = ri0 - rj[0];
      const T dy = ri1 - rj[1];
      const T dz = ri2 - rj[2];
      if constexpr (!HasMetric) {
        g0 = fir_math::fma_t(two_du, dx, g0);
        g1 = fir_math::fma_t(two_du, dy, g1);
        g2 = fir_math::fma_t(two_du, dz, g2);
      } else {
        g0 = fir_math::fma_t(two_du, dx * L0 + dy * L3 + dz * L6, g0);
        g1 = fir_math::fma_t(two_du, dx * L1 + dy * L4 + dz * L7, g1);
        g2 = fir_math::fma_t(two_du, dx * L2 + dy * L5 + dz * L8, g2);
      }
    }
    if (lane16 < d_u) {
      const T uj = ldg_val(nj_u + (b * ne + j) * d_u + lane16);
      du_acc =
          fir_math::fma_t(ldg_val(dp + fir_math::kPairFeatDim + d_u + lane16), ui - uj,
                          fir_math::fma_t(static_cast<T>(0.5), ldg_val(dp + fir_math::kPairFeatDim + lane16), du_acc));
    }
  }

  if (lane16 < d_u)
    du_out[bi * d_u + lane16] = du_acc;
  if (lane16 == 0u && grad_r_acc != nullptr) {
    grad_r_acc[bi * 3 + 0] += g0;
    grad_r_acc[bi * 3 + 1] += g1;
    grad_r_acc[bi * 3 + 2] += g2;
  }
}

/// Zero-atomic Fixed-Cap Pair Jastrow `val_grad` gather for general `d_u > 16` (`!g.has_sep_jas`).
template <typename T, bool HasMetric>
__global__ void nj_gather_val_grad_fixed_cap_warp_kernel(std::size_t B_c,
                                                         std::size_t ne,
                                                         std::size_t ee_nbr_cap,
                                                         std::size_t jas_upair_cap,
                                                         std::size_t d_u,
                                                         const int* __restrict__ ee_nbr_cnt,
                                                         const int* __restrict__ ee_nbr_idx,
                                                         const int* __restrict__ ee_nbr_to_upair,
                                                         const T* __restrict__ d_R,
                                                         const T* __restrict__ d_spins,
                                                         const T* __restrict__ d_metric,
                                                         const T* __restrict__ pair_d1_u,
                                                         const T* __restrict__ d_u_damp,
                                                         const T* __restrict__ nj_u,
                                                         const T* __restrict__ dpctx_u,
                                                         T* __restrict__ du_out,
                                                         T* __restrict__ grad_r_acc) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned int lane = static_cast<unsigned int>(threadIdx.x) & 31u;
  if (bi >= B_c * ne)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const int cnt = ee_nbr_cnt[bi];
  const int* nbr_i = ee_nbr_idx + bi * ee_nbr_cap;
  const int* map_i = ee_nbr_to_upair + bi * ee_nbr_cap;
  const T spin_i = ldg_val(d_spins + i);
  const std::size_t base_up = b * jas_upair_cap;

  // 1. Coordinate gradient (warp-reduced RBF dot)
  if (grad_r_acc != nullptr) {
    T ri0 = T(0), ri1 = T(0), ri2 = T(0);
    T L0 = T(0), L1 = T(0), L2 = T(0), L3 = T(0), L4 = T(0), L5 = T(0), L6 = T(0), L7 = T(0), L8 = T(0);
    if (lane == 0u) {
      const T* ri = d_R + bi * 3;
      ri0 = ri[0];
      ri1 = ri[1];
      ri2 = ri[2];
      if constexpr (HasMetric) {
        const T* Li = d_metric + bi * 9;
        L0 = Li[0];
        L1 = Li[1];
        L2 = Li[2];
        L3 = Li[3];
        L4 = Li[4];
        L5 = Li[5];
        L6 = Li[6];
        L7 = Li[7];
        L8 = Li[8];
      }
    }
    T g0 = T(0), g1 = T(0), g2 = T(0);
    for (int s = 0; s < cnt; ++s) {
      const int u_loc = map_i[s];
      if (u_loc < 0)
        continue;
      const std::size_t j = static_cast<std::size_t>(nbr_i[s]);
      const std::size_t up = base_up + static_cast<std::size_t>(u_loc);
      const T* dp = dpctx_u + up * pair_in;
      const std::size_t sp_off = (spin_i * ldg_val(d_spins + j) > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
      const T term = (lane < 16u) ? (dp[sp_off + lane] * pair_d1_u[up * 16 + lane]) : T(0);
      const T du_sc = fir_math::warp_sum<T>(term);
      if (lane == 0u) {
        const T two_du = T(2) * (du_sc + d_u_damp[up]);
        const T* rj = d_R + (b * ne + j) * 3;
        const T dx = ri0 - rj[0], dy = ri1 - rj[1], dz = ri2 - rj[2];
        if constexpr (!HasMetric) {
          g0 = fir_math::fma_t(two_du, dx, g0);
          g1 = fir_math::fma_t(two_du, dy, g1);
          g2 = fir_math::fma_t(two_du, dz, g2);
        } else {
          g0 = fir_math::fma_t(two_du, dx * L0 + dy * L3 + dz * L6, g0);
          g1 = fir_math::fma_t(two_du, dx * L1 + dy * L4 + dz * L7, g1);
          g2 = fir_math::fma_t(two_du, dx * L2 + dy * L5 + dz * L8, g2);
        }
      }
    }
    if (lane == 0u) {
      grad_r_acc[bi * 3 + 0] += g0;
      grad_r_acc[bi * 3 + 1] += g1;
      grad_r_acc[bi * 3 + 2] += g2;
    }
  }

  // 2. `du` gather
  for (std::size_t c = lane; c < d_u; c += 32) {
    const T ui = nj_u[bi * d_u + c];
    T acc = T(0);
    for (int s = 0; s < cnt; ++s) {
      const int u_loc = map_i[s];
      if (u_loc < 0)
        continue;
      const std::size_t j = static_cast<std::size_t>(nbr_i[s]);
      const std::size_t up = base_up + static_cast<std::size_t>(u_loc);
      const T* dp = dpctx_u + up * pair_in;
      const T uj = nj_u[(b * ne + j) * d_u + c];
      acc = fir_math::fma_t(dp[fir_math::kPairFeatDim + d_u + c], ui - uj,
                            fir_math::fma_t(static_cast<T>(0.5), dp[fir_math::kPairFeatDim + c], acc));
    }
    du_out[bi * d_u + c] = acc;
  }
}

/// SMEM-reduced zero-global-atomic scatter for separate-Jastrow-cutoff Fixed-Cap (`g.has_sep_jas`).
template <typename T, bool HasMetric>
__global__ __launch_bounds__(256) void nj_scatter_val_grad_sep_jas_smem_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t jas_upair_cap,
    std::size_t d_u,
    const int* __restrict__ jas_edge_cnt,
    const std::uint32_t* __restrict__ jas_upair_ab,
    const T* __restrict__ d_R,
    const T* __restrict__ d_spins,
    const T* __restrict__ d_metric,
    const T* __restrict__ pair_d1_u,
    const T* __restrict__ d_u_damp,
    const T* __restrict__ nj_u,
    const T* __restrict__ dpctx_u,
    T* __restrict__ du_out,
    T* __restrict__ grad_r_acc) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int hw = tid >> 4;
  const unsigned int lane16 = tid & 15u;
  const unsigned int hw_mask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;

  const std::size_t D = 3 * ne;
  const std::size_t nu = ne * d_u;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const bool need_grad = (grad_r_acc != nullptr);

  extern __shared__ unsigned char smem_raw[];
  T* s_u = reinterpret_cast<T*>(smem_raw);
  T* s_du = s_u + nu;
  T* s_R = s_du + nu;
  T* s_grad = s_R + D;

  const T* u_b = nj_u + b * nu;
  for (std::size_t idx = tid; idx < nu; idx += 256) {
    s_u[idx] = u_b[idx];
    s_du[idx] = T(0);
  }
  const T* R_b = d_R + b * D;
  for (std::size_t d = tid; d < D; d += 256) {
    s_R[d] = R_b[d];
    if (need_grad)
      s_grad[d] = T(0);
  }
  __syncthreads();

  const int cnt = jas_edge_cnt[b];
  const std::size_t base_up = b * jas_upair_cap;
  for (int u_loc = static_cast<int>(hw); u_loc < cnt; u_loc += 16) {
    const std::size_t up = base_up + static_cast<std::size_t>(u_loc);
    const std::uint32_t ab = jas_upair_ab[up];
    const std::size_t i = static_cast<std::size_t>(ab >> 16);
    const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
    const T* dp = dpctx_u + up * pair_in;
    const std::size_t sp_off = (ldg_val(d_spins + i) * ldg_val(d_spins + j) > T(0)) ? 0 : fir_math::kNumRbfPerSpin;

    const T rbf_term = dp[sp_off + lane16] * pair_d1_u[up * 16 + lane16];
    const T du_sc_sum = halfwarp_sum<T>(rbf_term, hw_mask);
    if (lane16 == 0u && need_grad) {
      const T du_sc = du_sc_sum + d_u_damp[up];
      const T vx = s_R[j * 3 + 0] - s_R[i * 3 + 0];
      const T vy = s_R[j * 3 + 1] - s_R[i * 3 + 1];
      const T vz = s_R[j * 3 + 2] - s_R[i * 3 + 2];
      if constexpr (!HasMetric) {
        const T two_du = T(2) * du_sc;
        const T gx = two_du * vx, gy = two_du * vy, gz = two_du * vz;
        fir_math::atomic_add_t<T>(&s_grad[i * 3 + 0], -gx);
        fir_math::atomic_add_t<T>(&s_grad[i * 3 + 1], -gy);
        fir_math::atomic_add_t<T>(&s_grad[i * 3 + 2], -gz);
        fir_math::atomic_add_t<T>(&s_grad[j * 3 + 0], gx);
        fir_math::atomic_add_t<T>(&s_grad[j * 3 + 1], gy);
        fir_math::atomic_add_t<T>(&s_grad[j * 3 + 2], gz);
      } else {
        T Ji[3][3], Jj[3][3];
        fir_math::get_pair_jac<T>(b, i, j, ne, d_metric, Ji, Jj);
        const T v[3] = {vx, vy, vz};
        const T two_du = T(2) * du_sc;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          T gi = T(0), gj = T(0);
#pragma unroll
          for (int a = 0; a < 3; ++a) {
            gi = fir_math::fma_t(v[a], Ji[c][a], gi);
            gj = fir_math::fma_t(v[a], Jj[c][a], gj);
          }
          fir_math::atomic_add_t<T>(&s_grad[i * 3 + c], two_du * gi);
          fir_math::atomic_add_t<T>(&s_grad[j * 3 + c], two_du * gj);
        }
      }
    }

    const T* dp_sum = dp + fir_math::kPairFeatDim;
    const T* dp_diff = dp + fir_math::kPairFeatDim + d_u;
    for (std::size_t c = lane16; c < d_u; c += 16) {
      const T half_s = static_cast<T>(0.5) * dp_sum[c];
      const T term_d = dp_diff[c] * (s_u[i * d_u + c] - s_u[j * d_u + c]);
      fir_math::atomic_add_t<T>(&s_du[i * d_u + c], half_s + term_d);
      fir_math::atomic_add_t<T>(&s_du[j * d_u + c], half_s - term_d);
    }
  }
  __syncthreads();

  T* du_b = du_out + b * nu;
  for (std::size_t idx = tid; idx < nu; idx += 256)
    du_b[idx] = s_du[idx];
  if (need_grad) {
    T* gr_b = grad_r_acc + b * D;
    for (std::size_t d = tid; d < D; d += 256)
      gr_b[d] += s_grad[d];
  }
}

/// Fallback native-`T` Fixed-Cap scatter when `g.has_sep_jas` and `ne * d_u` exceeds default SMEM.
template <typename T>
__global__ void nj_scatter_val_grad_fixed_cap_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t jas_upair_cap,
                                                     std::size_t d_u,
                                                     const int* __restrict__ jas_edge_cnt,
                                                     const std::uint32_t* __restrict__ jas_upair_ab,
                                                     const T* __restrict__ d_R,
                                                     const T* __restrict__ d_spins,
                                                     const T* __restrict__ d_metric,
                                                     const T* __restrict__ pair_d1_u,
                                                     const T* __restrict__ d_u_damp,
                                                     const T* __restrict__ nj_u,
                                                     const T* __restrict__ dpctx_u,
                                                     T* __restrict__ du_acc,
                                                     T* __restrict__ grad_r_acc) {
  const std::size_t up = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (up >= B_c * jas_upair_cap)
    return;
  const std::size_t b = up / jas_upair_cap;
  const int u_loc = static_cast<int>(up % jas_upair_cap);
  if (u_loc >= jas_edge_cnt[b])
    return;

  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::uint32_t ab = jas_upair_ab[up];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t bi = b * ne + i;
  const std::size_t bj = b * ne + j;

  const T* dp = dpctx_u + up * pair_in;
  if (grad_r_acc != nullptr) {
    T du_sc = d_u_damp[up];
    const std::size_t sp_off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
    const T* d1 = pair_d1_u + up * fir_math::kNumRbfPerSpin;
    for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
      du_sc = fir_math::fma_t(dp[sp_off + k], d1[k], du_sc);
    }
    T u_sq = T(0), du_i[3], du_j[3], dummy_sq = T(0), dummy_lap = T(0);
    fir_math::eval_pair_u_derivs<T>(b, i, j, ne, d_R, d_metric, u_sq, du_i, du_j, dummy_sq, dummy_lap);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      fir_math::atomic_add_t<T>(&grad_r_acc[bi * 3 + c], du_sc * du_i[c]);
      fir_math::atomic_add_t<T>(&grad_r_acc[bj * 3 + c], du_sc * du_j[c]);
    }
  }

  const T* dp_sum = dp + fir_math::kPairFeatDim;
  const T* dp_diff = dp + fir_math::kPairFeatDim + d_u;
  const T* ui = nj_u + bi * d_u;
  const T* uj = nj_u + bj * d_u;
  for (std::size_t c = 0; c < d_u; ++c) {
    const T half_s = static_cast<T>(0.5) * dp_sum[c];
    const T term_d = dp_diff[c] * (ui[c] - uj[c]);
    fir_math::atomic_add_t<T>(&du_acc[bi * d_u + c], half_s + term_d);
    fir_math::atomic_add_t<T>(&du_acc[bj * d_u + c], half_s - term_d);
  }
}

/// Zero-atomic Exact-CSR Pair Jastrow `val_grad` fused gather (`du` + `grad_r_acc`, `d_u <= 16`).
template <typename T, bool HasMetric>
__global__ void nj_gather_val_grad_csr_hw16_kernel(std::size_t B_c,
                                                   std::size_t ne,
                                                   std::size_t d_u,
                                                   const std::size_t* __restrict__ jas_row_ptr,
                                                   const int* __restrict__ jas_col_idx,
                                                   const std::size_t* __restrict__ jas_edge_to_upair,
                                                   const T* __restrict__ d_R,
                                                   const T* __restrict__ d_spins,
                                                   const T* __restrict__ d_metric,
                                                   const T* __restrict__ pair_d1_u,
                                                   const T* __restrict__ d_u_damp,
                                                   const T* __restrict__ nj_u,
                                                   const T* __restrict__ dpctx_u,
                                                   T* __restrict__ du_out,
                                                   T* __restrict__ grad_r_acc) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 4;
  const unsigned int lane16 = static_cast<unsigned int>(threadIdx.x) & 15u;
  const unsigned int hw_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  if (bi >= B_c * ne)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t p0 = jas_row_ptr[bi];
  const std::size_t p1 = jas_row_ptr[bi + 1];
  const T spin_i = ldg_val(d_spins + i);
  const T ui = (lane16 < d_u) ? ldg_val(nj_u + bi * d_u + lane16) : T(0);

  T ri0 = T(0), ri1 = T(0), ri2 = T(0);
  T L0 = T(0), L1 = T(0), L2 = T(0), L3 = T(0), L4 = T(0), L5 = T(0), L6 = T(0), L7 = T(0), L8 = T(0);
  if (lane16 == 0u) {
    const T* ri = d_R + bi * 3;
    ri0 = ri[0];
    ri1 = ri[1];
    ri2 = ri[2];
    if constexpr (HasMetric) {
      const T* Li = d_metric + bi * 9;
      L0 = Li[0];
      L1 = Li[1];
      L2 = Li[2];
      L3 = Li[3];
      L4 = Li[4];
      L5 = Li[5];
      L6 = Li[6];
      L7 = Li[7];
      L8 = Li[8];
    }
  }

  T du_acc = T(0);
  T g0 = T(0), g1 = T(0), g2 = T(0);
  for (std::size_t p = p0; p < p1; ++p) {
    const std::size_t j = static_cast<std::size_t>(jas_col_idx[p]);
    const std::size_t u = jas_edge_to_upair[p];
    const T* dp = dpctx_u + u * pair_in;
    const std::size_t sp_off = (spin_i * ldg_val(d_spins + j) > T(0)) ? 0 : fir_math::kNumRbfPerSpin;

    const T rbf_term = ldg_val(dp + sp_off + lane16) * ldg_val(pair_d1_u + u * 16 + lane16);
    const T du_sc_sum = halfwarp_sum<T>(rbf_term, hw_mask);
    if (lane16 == 0u && grad_r_acc != nullptr) {
      const T two_du = T(2) * (du_sc_sum + ldg_val(d_u_damp + u));
      const T* rj = d_R + (b * ne + j) * 3;
      const T dx = ri0 - rj[0];
      const T dy = ri1 - rj[1];
      const T dz = ri2 - rj[2];
      if constexpr (!HasMetric) {
        g0 = fir_math::fma_t(two_du, dx, g0);
        g1 = fir_math::fma_t(two_du, dy, g1);
        g2 = fir_math::fma_t(two_du, dz, g2);
      } else {
        g0 = fir_math::fma_t(two_du, dx * L0 + dy * L3 + dz * L6, g0);
        g1 = fir_math::fma_t(two_du, dx * L1 + dy * L4 + dz * L7, g1);
        g2 = fir_math::fma_t(two_du, dx * L2 + dy * L5 + dz * L8, g2);
      }
    }
    if (lane16 < d_u) {
      const T uj = ldg_val(nj_u + (b * ne + j) * d_u + lane16);
      du_acc =
          fir_math::fma_t(ldg_val(dp + fir_math::kPairFeatDim + d_u + lane16), ui - uj,
                          fir_math::fma_t(static_cast<T>(0.5), ldg_val(dp + fir_math::kPairFeatDim + lane16), du_acc));
    }
  }

  if (lane16 < d_u)
    du_out[bi * d_u + lane16] = du_acc;
  if (lane16 == 0u && grad_r_acc != nullptr) {
    grad_r_acc[bi * 3 + 0] += g0;
    grad_r_acc[bi * 3 + 1] += g1;
    grad_r_acc[bi * 3 + 2] += g2;
  }
}

/// Zero-atomic CSR gather `dpctx_u -> du` (native `T`, half-warp coalesced for `d_u <= 16`).
template <typename T>
__global__ void nj_gather_dpctx_to_du_csr_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t d_u,
                                                 const std::size_t* __restrict__ jas_row_ptr,
                                                 const int* __restrict__ jas_col_idx,
                                                 const std::size_t* __restrict__ jas_edge_to_upair,
                                                 const T* __restrict__ nj_u,
                                                 const T* __restrict__ dpctx_u,
                                                 T* __restrict__ du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u)
    return;
  const std::size_t c = idx % d_u;
  const std::size_t bi = idx / d_u;
  const std::size_t b = bi / ne;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const T ui = ldg_val(nj_u + idx);

  const std::size_t p0 = jas_row_ptr[bi];
  const std::size_t p1 = jas_row_ptr[bi + 1];
  T acc = T(0);
  for (std::size_t p = p0; p < p1; ++p) {
    const std::size_t j = static_cast<std::size_t>(jas_col_idx[p]);
    const std::size_t u = jas_edge_to_upair[p];
    const T* dp = dpctx_u + u * pair_in;
    const T uj = ldg_val(nj_u + (b * ne + j) * d_u + c);
    acc = fir_math::fma_t(ldg_val(dp + fir_math::kPairFeatDim + d_u + c), ui - uj,
                          fir_math::fma_t(static_cast<T>(0.5), ldg_val(dp + fir_math::kPairFeatDim + c), acc));
  }
  du_out[idx] = acc;
}

template <typename T>
__global__ void nj_u_scalar_csr_kernel(std::size_t E_jas_u_total,
                                       std::size_t pair_in,
                                       const std::uint32_t* __restrict__ jas_upair_ab,
                                       const T* __restrict__ d_spins,
                                       const T* __restrict__ dpctx_u,
                                       const T* __restrict__ pair_d1_jas_u,
                                       const T* __restrict__ d_u_damp,
                                       T* __restrict__ d_u_sc_out) {
  const std::size_t u = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (u >= E_jas_u_total)
    return;
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);
  const std::size_t sp_off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
  const T* dp = dpctx_u + u * pair_in + sp_off;
  const T* d1 = pair_d1_jas_u + u * fir_math::kNumRbfPerSpin;
  T acc = d_u_damp[u];
#pragma unroll
  for (std::size_t k = 0; k < fir_math::kNumRbfPerSpin; ++k) {
    acc = fir_math::fma_t(dp[k], d1[k], acc);
  }
  d_u_sc_out[u] = acc;
}

/// Fixed-Cap Neural Pair Jastrow primal (and optional `val_grad` reverse pass into `dg_cur` & `grad_r`)!
template <typename T>
inline void launch_fir_nj_fixed_cap(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const fir_nbr::FixedCapGraphs& g,
                                    const net::FirNodusFormerConfig& cfg,
                                    const net::FirNodusFormerWavefunction::Layout& lay,
                                    const T* P,
                                    const T* d_R,
                                    const T* d_spins,
                                    const T* d_metric,
                                    const T* pair_f_jas_u,
                                    const T* pair_d1_jas_u,
                                    ConstDeviceMatrixView<T> g_cur,
                                    T* j_neural_out,
                                    bool do_val_grad,
                                    DeviceMatrixView<T> dg_cur_inout,
                                    T* grad_r_acc) {
  if (!lay.nj.enabled || g.B_c == 0)
    return;
  if (g.ne < 2 || g.jas_upair_cap == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
    }
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t M_cap = g.B_c * g.jas_upair_cap;

  DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), nj_u);

  DeviceMatrixView<T> h_u = make_device_arena_matrix<T>(arena, M_cap, d_h);
  {
    DeviceArenaScope pctx_scope(arena);
    DeviceMatrixView<T> pctx_u = make_device_arena_matrix<T>(arena, M_cap, pair_in);
    build_nj_pctx_fixed_cap_kernel<T><<<static_cast<unsigned int>((M_cap * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        g.B_c, g.ne, g.jas_upair_cap, d_u, g.jas_edge_cnt, g.jas_upair_ab, pair_f_jas_u, nj_u.data(), pctx_u.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, pctx_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_u);
  }

  T* d_u_damp = do_val_grad ? arena.alloc<T>(M_cap) : nullptr;
  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));

  const std::size_t default_smem_cap =
      (ctx.props().shared_mem_per_block > 256) ? (ctx.props().shared_mem_per_block - 256) : (48 * 1024 - 256);
  const bool exact_dh48 = (d_h == 48);
  const std::size_t bw_smem = exact_dh48 ? 0 : (2 * d_h * sizeof(T));
  const std::size_t r_smem_bytes = 3 * g.ne * sizeof(T);
  const bool use_r_smem = (bw_smem + r_smem_bytes <= default_smem_cap);
  const std::size_t smem_bytes = bw_smem + (use_r_smem ? r_smem_bytes : 0);

  const std::size_t max_pb = (g.jas_upair_cap <= 256) ? std::size_t{1} : ((g.jas_upair_cap + 255) / 256);
  const std::size_t target_pb = (512 + g.B_c - 1) / g.B_c;
  const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
  if (pair_blocks > 1 && j_neural_out != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
  }
  const dim3 grid(static_cast<unsigned int>(g.B_c), static_cast<unsigned int>(pair_blocks));

  if (!do_val_grad) {
    if (exact_dh48) {
      nj_fused_act_w2_sum_bwd_fixed_cap_kernel<T, true, false><<<grid, 256, smem_bytes, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_upair_cap, d_h, c_J, s_J, alpha_J, d_R, g.jas_edge_cnt, g.jas_upair_ab, P + lay.nj.b1.off,
          P + lay.nj.w2.off_w, h_u.data(), j_neural_out, nullptr, use_r_smem);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      nj_fused_act_w2_sum_bwd_fixed_cap_kernel<T, false, false><<<grid, 256, smem_bytes, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_upair_cap, d_h, c_J, s_J, alpha_J, d_R, g.jas_edge_cnt, g.jas_upair_ab, P + lay.nj.b1.off,
          P + lay.nj.w2.off_w, h_u.data(), j_neural_out, nullptr, use_r_smem);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // In-place `h_u -> dh_u` + `j_neural_out` + `d_u_damp`:
  if (exact_dh48) {
    nj_fused_act_w2_sum_bwd_fixed_cap_kernel<T, true, true><<<grid, 256, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, g.jas_upair_cap, d_h, c_J, s_J, alpha_J, d_R, g.jas_edge_cnt, g.jas_upair_ab, P + lay.nj.b1.off,
        P + lay.nj.w2.off_w, h_u.data(), j_neural_out, d_u_damp, use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    nj_fused_act_w2_sum_bwd_fixed_cap_kernel<T, false, true><<<grid, 256, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, g.jas_upair_cap, d_h, c_J, s_J, alpha_J, d_R, g.jas_edge_cnt, g.jas_upair_ab, P + lay.nj.b1.off,
        P + lay.nj.w2.off_w, h_u.data(), j_neural_out, d_u_damp, use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  DeviceMatrixView<T> dpctx_u = make_device_arena_matrix<T>(arena, M_cap, pair_in);
  blas::gemm<T>(ctx, h_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), dpctx_u, T(1), T(0),
                blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  const bool has_metric = (d_metric != nullptr);
  if (!g.has_sep_jas && g.ee_nbr_cap > 0) {
    // Zero-atomic per-electron gather over `ee_nbr_idx` / `ee_nbr_to_upair`!
    if (d_u <= 16) {
      const unsigned int blks = static_cast<unsigned int>((g.B_c * g.ne * 16 + 127) / 128);
      if (!has_metric) {
        nj_gather_val_grad_fixed_cap_hw16_kernel<T, false><<<blks, 128, 0, ctx.stream()>>>(
            g.B_c, g.ne, g.ee_nbr_cap, g.jas_upair_cap, d_u, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R,
            d_spins, nullptr, pair_d1_jas_u, d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nj_gather_val_grad_fixed_cap_hw16_kernel<T, true><<<blks, 128, 0, ctx.stream()>>>(
            g.B_c, g.ne, g.ee_nbr_cap, g.jas_upair_cap, d_u, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R,
            d_spins, d_metric, pair_d1_jas_u, d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      const unsigned int blks = static_cast<unsigned int>((g.B_c * g.ne * 32 + 127) / 128);
      if (!has_metric) {
        nj_gather_val_grad_fixed_cap_warp_kernel<T, false><<<blks, 128, 0, ctx.stream()>>>(
            g.B_c, g.ne, g.ee_nbr_cap, g.jas_upair_cap, d_u, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R,
            d_spins, nullptr, pair_d1_jas_u, d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nj_gather_val_grad_fixed_cap_warp_kernel<T, true><<<blks, 128, 0, ctx.stream()>>>(
            g.B_c, g.ne, g.ee_nbr_cap, g.jas_upair_cap, d_u, g.ee_nbr_cnt, g.ee_nbr_idx, g.ee_nbr_to_upair, d_R,
            d_spins, d_metric, pair_d1_jas_u, d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  } else {
    const std::size_t sep_smem = (2 * g.ne * d_u + (grad_r_acc ? 6 : 3) * g.ne) * sizeof(T);
    if (sep_smem <= default_smem_cap) {
      if (!has_metric) {
        nj_scatter_val_grad_sep_jas_smem_kernel<T, false>
            <<<static_cast<unsigned int>(g.B_c), 256, sep_smem, ctx.stream()>>>(
                g.B_c, g.ne, g.jas_upair_cap, d_u, g.jas_edge_cnt, g.jas_upair_ab, d_R, d_spins, nullptr, pair_d1_jas_u,
                d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nj_scatter_val_grad_sep_jas_smem_kernel<T, true>
            <<<static_cast<unsigned int>(g.B_c), 256, sep_smem, ctx.stream()>>>(
                g.B_c, g.ne, g.jas_upair_cap, d_u, g.jas_edge_cnt, g.jas_upair_ab, d_R, d_spins, d_metric,
                pair_d1_jas_u, d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(du.data(), 0, du.size() * sizeof(T), ctx.stream()));
      nj_scatter_val_grad_fixed_cap_kernel<T><<<static_cast<unsigned int>((M_cap + 255) / 256), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, g.jas_upair_cap, d_u, g.jas_edge_cnt, g.jas_upair_ab, d_R, d_spins, d_metric, pair_d1_jas_u,
          d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }

  blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), dg_cur_inout, T(1), T(1),
                blas::Transpose::kNoTrans, blas::Transpose::kTrans);
}

/// Complete Exact-CSR Neural Pair Jastrow primal + `val_grad` (fused act+W2+bwd + zero-atomic gather).
template <typename T>
inline void launch_fir_nj_csr(CudaContext& ctx,
                              DeviceArena& arena,
                              const fir_nbr::ExactCsrGraphs& g,
                              const net::FirNodusFormerConfig& cfg,
                              const net::FirNodusFormerWavefunction::Layout& lay,
                              const T* P,
                              const T* d_R,
                              const T* d_spins,
                              const T* d_metric,
                              const T* pair_f_jas_u,
                              const T* pair_d1_jas_u,
                              ConstDeviceMatrixView<T> g_cur,
                              T* j_neural_out,
                              bool do_val_grad,
                              DeviceMatrixView<T> dg_cur_inout,
                              T* grad_r_acc) {
  if (!lay.nj.enabled || g.B_c == 0)
    return;
  if (g.E_jas_u_total == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
    }
    return;
  }

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), nj_u);

  T* h_buf = arena.alloc<T>(E_alloc * d_h);
  DeviceMatrixView<T> h_u(h_buf, E_u, d_h);
  {
    DeviceArenaScope pctx_scope(arena);
    T* pctx_buf = arena.alloc<T>(E_alloc * pair_in);
    DeviceMatrixView<T> pctx_u(pctx_buf, E_u, pair_in);
    build_nj_pctx_csr_kernel<T><<<static_cast<unsigned int>((E_u * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        E_u, g.ne, d_u, g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u, nj_u.data(), pctx_u.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, pctx_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), h_u);
  }

  T* d_u_damp = do_val_grad ? arena.alloc<T>(E_alloc) : nullptr;
  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));

  const std::size_t default_smem_cap =
      (ctx.props().shared_mem_per_block > 256) ? (ctx.props().shared_mem_per_block - 256) : (48 * 1024 - 256);
  const bool exact_dh48 = (d_h == 48);
  const std::size_t bw_smem = exact_dh48 ? 0 : (2 * d_h * sizeof(T));
  const std::size_t r_smem_bytes = 3 * g.ne * sizeof(T);
  const bool use_r_smem = (bw_smem + r_smem_bytes <= default_smem_cap);
  const std::size_t smem_bytes = bw_smem + (use_r_smem ? r_smem_bytes : 0);

  const std::size_t avg_u = (E_u + g.B_c - 1) / g.B_c;
  const std::size_t max_pb = (avg_u <= 256) ? std::size_t{1} : ((avg_u + 255) / 256);
  const std::size_t target_pb = (512 + g.B_c - 1) / g.B_c;
  const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
  if (pair_blocks > 1 && j_neural_out != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
  }
  const dim3 grid(static_cast<unsigned int>(g.B_c), static_cast<unsigned int>(pair_blocks));

  if (!do_val_grad) {
    if (exact_dh48) {
      nj_fused_act_w2_sum_csr_kernel<T, true, 0><<<grid, 256, smem_bytes, ctx.stream()>>>(
          g.B_c, g.ne, d_h, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, P + lay.nj.b1.off,
          P + lay.nj.w2.off_w, nullptr, h_u.data(), j_neural_out, nullptr, use_r_smem);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      nj_fused_act_w2_sum_csr_kernel<T, false, 0><<<grid, 256, smem_bytes, ctx.stream()>>>(
          g.B_c, g.ne, d_h, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, P + lay.nj.b1.off,
          P + lay.nj.w2.off_w, nullptr, h_u.data(), j_neural_out, nullptr, use_r_smem);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  if (exact_dh48) {
    nj_fused_act_w2_sum_csr_kernel<T, true, 1><<<grid, 256, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, d_h, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, P + lay.nj.b1.off,
        P + lay.nj.w2.off_w, nullptr, h_u.data(), j_neural_out, d_u_damp, use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    nj_fused_act_w2_sum_csr_kernel<T, false, 1><<<grid, 256, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, d_h, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, P + lay.nj.b1.off,
        P + lay.nj.w2.off_w, nullptr, h_u.data(), j_neural_out, d_u_damp, use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  T* dpctx_buf = arena.alloc<T>(E_alloc * pair_in);
  DeviceMatrixView<T> dpctx_u(dpctx_buf, E_u, pair_in);
  blas::gemm<T>(ctx, h_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), dpctx_u, T(1), T(0),
                blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  if (d_u <= 16) {
    const unsigned int blks = static_cast<unsigned int>((g.B_c * g.ne * 16 + 127) / 128);
    if (d_metric == nullptr) {
      nj_gather_val_grad_csr_hw16_kernel<T, false><<<blks, 128, 0, ctx.stream()>>>(
          g.B_c, g.ne, d_u, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, d_R, d_spins, nullptr, pair_d1_jas_u,
          d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      nj_gather_val_grad_csr_hw16_kernel<T, true><<<blks, 128, 0, ctx.stream()>>>(
          g.B_c, g.ne, d_u, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, d_R, d_spins, d_metric, pair_d1_jas_u,
          d_u_damp, nj_u.data(), dpctx_u.data(), du.data(), grad_r_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  } else {
    T* d_u_sc = arena.alloc<T>(E_alloc);
    nj_u_scalar_csr_kernel<T><<<static_cast<unsigned int>((E_u + 255) / 256), 256, 0, ctx.stream()>>>(
        E_u, pair_in, g.jas_upair_ab, d_spins, dpctx_u.data(), pair_d1_jas_u, d_u_damp, d_u_sc);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (grad_r_acc != nullptr) {
      fir_attn::accum_pair_coord_grad_csr_kernel<T>
          <<<static_cast<unsigned int>((g.B_c * g.ne + 255) / 256), 256, 0, ctx.stream()>>>(
              g.B_c, g.ne, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, d_R, d_metric, d_u_sc, grad_r_acc);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    nj_gather_dpctx_to_du_csr_kernel<T><<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
        g.B_c, g.ne, d_u, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, nj_u.data(), dpctx_u.data(), du.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), dg_cur_inout, T(1), T(1),
                blas::Transpose::kNoTrans, blas::Transpose::kTrans);
}

// -----------------------------------------------------------------------------
// 2b. Zero-DRAM Factorized Exact-CSR 8-Plane Neural Pair Jastrow Jet (Spec §5.2)
// -----------------------------------------------------------------------------

/// Specialized half-warp (`16`-lane, 8 edges/CTA) zero-DRAM factorized CSR Pair Jastrow Jet
/// for `d_u == 16, d_h == 48` (both FP32 and FP64!).
/// Eliminates `pctx_8p` (~7 MB/w), `pre_h_8p` (~6 MB/w), `sep_buf`, and per-edge global atomics!
template <typename T, bool HasMetric>
__global__ __launch_bounds__(128) void nj_fused_hw16_u16_h48_jet_accum_csr_kernel(
    std::size_t B_c,
    std::size_t ne,
    T c_J,
    T s_J,
    T alpha_J,
    const T* __restrict__ d_R_c,
    const T* __restrict__ d_spins,
    const T* __restrict__ d_metric_c,
    const std::size_t* __restrict__ jas_u_row_ptr,
    const std::uint32_t* __restrict__ jas_upair_ab,
    ConstDeviceJetView<T> u_5p,
    ConstDeviceJetView<T> us_5p,
    const T* __restrict__ w1,
    const T* __restrict__ b1,
    const T* __restrict__ w2,
    T* __restrict__ log_abs_io,
    T* __restrict__ grad_r_io,
    T* __restrict__ lap_r_io,
    bool single_full_walker_cta) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;

  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];
  if (u0 >= u1)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int hw_id = tid >> 4;
  const int sub_lane = tid & 15;
  const int hw_base = tid & 16;
  const unsigned int hw_mask = hw_base ? 0xffff0000u : 0x0000ffffu;
  const std::size_t D = 3 * ne;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.y);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.y);
  const bool need_grad = (grad_r_io != nullptr);

  extern __shared__ unsigned char nj_hw_smem_raw[];
  T* smem = reinterpret_cast<T*>(nj_hw_smem_raw);
  T* s_w1_rbf = smem;                                                 // 32 * 48 = 1536
  T* s_w1_sq = s_w1_rbf + 32 * 48;                                    // 16 * 48 = 768
  T* s_hw = s_w1_sq + 16 * 48;                                        // 8 * 11 * 16 = 1408 (FP32 broadcast buffer)
  T* r_smem = s_hw + (std::is_same_v<T, float> ? (8 * 11 * 16) : 0);  // D
  T* s_spins = r_smem + D;                                            // ne
  T* grad_smem = s_spins + ne;                                        // D (if need_grad)
  __shared__ double s_val[8];
  __shared__ double s_lap[8];

  const T* w1_sq_src = w1 + (32 + 16) * 48;
  for (int idx = tid; idx < 32 * 48; idx += 128)
    s_w1_rbf[idx] = ldg_val(w1 + idx);
  for (int idx = tid; idx < 16 * 48; idx += 128)
    s_w1_sq[idx] = ldg_val(w1_sq_src + idx);
  const T* R_b = d_R_c + b * D;
  for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
    r_smem[d] = ldg_val(R_b + d);
    if (need_grad)
      grad_smem[d] = T(0);
  }
  for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) {
    s_spins[e] = ldg_val(d_spins + e);
  }
  __syncthreads();

  T b1_r[3], w2_r[3];
  if constexpr (std::is_same_v<T, float>) {
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      b1_r[t] = ldg_val(b1 + t * 16 + sub_lane);
      w2_r[t] = ldg_val(w2 + t * 16 + sub_lane);
    }
  }

  const T* u_b_base = u_5p.val_ptr(b);
  const std::size_t u_pl_stride = ne * 16;
  const T* us_b_base = us_5p.val_ptr(b);
  const std::size_t us_pl_stride = ne * 48;

  double j_val_d = 0.0;
  double j_lap_d = 0.0;
  const std::size_t pair_start = pb * 8 + static_cast<std::size_t>(hw_id);
  const std::size_t pair_stride = n_pb * 8;

  for (std::size_t u = u0 + pair_start; u < u1; u += pair_stride) {
    const std::uint32_t ab = jas_upair_ab[u];
    const std::size_t i = static_cast<std::size_t>(ab >> 16);
    const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

    const T* ri = r_smem + i * 3;
    const T* rj = r_smem + j * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;

    T du_i[3], du_j[3];
    T du_lap = T(0), du_sq = T(0);
    if constexpr (!HasMetric) {
      du_i[0] = T(-2) * vx;
      du_i[1] = T(-2) * vy;
      du_i[2] = T(-2) * vz;
      du_j[0] = T(2) * vx;
      du_j[1] = T(2) * vy;
      du_j[2] = T(2) * vz;
      du_lap = T(12);
      du_sq = T(8) * u_sq;
    } else {
      T Ji[3][3], Jj[3][3];
      fir_math::get_pair_jac<T>(b, i, j, ne, d_metric_c, Ji, Jj);
      const T v[3] = {vx, vy, vz};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T gi = T(0), gj = T(0);
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          gi = fir_math::fma_t(v[a], Ji[c][a], gi);
          gj = fir_math::fma_t(v[a], Jj[c][a], gj);
          du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
        }
        du_i[c] = T(2) * gi;
        du_j[c] = T(2) * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }
    }

    T rbf_v = T(0), rbf_d1 = T(0), rbf_d2 = T(0);
    fir_math::eval_rbf_single<T>(sub_lane, u_sq, rbf_v, &rbf_d1, &rbf_d2);

    const std::size_t io = i * 16 + static_cast<std::size_t>(sub_lane);
    const std::size_t jo = j * 16 + static_cast<std::size_t>(sub_lane);
    const T diff = ldg_val(u_b_base + io) - ldg_val(u_b_base + jo);
    const T gi0 = ldg_val(u_b_base + u_pl_stride + io), gj0 = ldg_val(u_b_base + u_pl_stride + jo);
    const T gi1 = ldg_val(u_b_base + 2 * u_pl_stride + io), gj1 = ldg_val(u_b_base + 2 * u_pl_stride + jo);
    const T gi2 = ldg_val(u_b_base + 3 * u_pl_stride + io), gj2 = ldg_val(u_b_base + 3 * u_pl_stride + jo);
    const T g2 = gi0 * gi0 + gj0 * gj0 + gi1 * gi1 + gj1 * gj1 + gi2 * gi2 + gj2 * gj2;
    const T usq0 = static_cast<T>(0.5) * diff * diff;
    const T usq1 = diff * gi0;
    const T usq2 = diff * gi1;
    const T usq3 = diff * gi2;
    const T usq4 = -diff * gj0;
    const T usq5 = -diff * gj1;
    const T usq6 = -diff * gj2;
    const T usq7 =
        fir_math::fma_t(diff, ldg_val(u_b_base + 4 * u_pl_stride + io) - ldg_val(u_b_base + 4 * u_pl_stride + jo), g2);

    const int rbf_off = (s_spins[i] * s_spins[j] > T(0)) ? 0 : 16;
    const T* wr_base = s_w1_rbf + rbf_off * 48 + sub_lane;
    const T* wq_base = s_w1_sq + sub_lane;
    T zv = T(0), zg0 = T(0), zg1 = T(0), zg2 = T(0), zg3 = T(0), zg4 = T(0), zg5 = T(0), zl = T(0);

    if constexpr (std::is_same_v<T, float>) {
      float* hw_buf = reinterpret_cast<float*>(s_hw) + hw_id * (11 * 16);
      hw_buf[0 * 16 + sub_lane] = rbf_v;
      hw_buf[1 * 16 + sub_lane] = rbf_d1;
      hw_buf[2 * 16 + sub_lane] = rbf_d2;
      hw_buf[3 * 16 + sub_lane] = usq0;
      hw_buf[4 * 16 + sub_lane] = usq1;
      hw_buf[5 * 16 + sub_lane] = usq2;
      hw_buf[6 * 16 + sub_lane] = usq3;
      hw_buf[7 * 16 + sub_lane] = usq4;
      hw_buf[8 * 16 + sub_lane] = usq5;
      hw_buf[9 * 16 + sub_lane] = usq6;
      hw_buf[10 * 16 + sub_lane] = usq7;
      __syncwarp(hw_mask);

      T hv[3], g0[3], g1[3], g2a[3], g3[3], g4[3], g5[3], hl[3];
      T rv[3] = {T(0), T(0), T(0)};
      T rd1[3] = {T(0), T(0), T(0)};
      T rd2[3] = {T(0), T(0), T(0)};
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const std::size_t c = static_cast<std::size_t>(t * 16 + sub_lane);
        const std::size_t iho = i * 48 + c;
        const std::size_t jho = j * 48 + c;
        hv[t] = b1_r[t] + ldg_val(us_b_base + iho) + ldg_val(us_b_base + jho);
        g0[t] = ldg_val(us_b_base + us_pl_stride + iho);
        g1[t] = ldg_val(us_b_base + 2 * us_pl_stride + iho);
        g2a[t] = ldg_val(us_b_base + 3 * us_pl_stride + iho);
        g3[t] = ldg_val(us_b_base + us_pl_stride + jho);
        g4[t] = ldg_val(us_b_base + 2 * us_pl_stride + jho);
        g5[t] = ldg_val(us_b_base + 3 * us_pl_stride + jho);
        hl[t] = ldg_val(us_b_base + 4 * us_pl_stride + iho) + ldg_val(us_b_base + 4 * us_pl_stride + jho);
      }
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const T rvk = hw_buf[0 * 16 + k];
        const T rd1k = hw_buf[1 * 16 + k];
        const T rd2k = hw_buf[2 * 16 + k];
        const T* wrk = wr_base + k * 48;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          const T w = wrk[t * 16];
          rv[t] = fir_math::fma_t(rvk, w, rv[t]);
          rd1[t] = fir_math::fma_t(rd1k, w, rd1[t]);
          rd2[t] = fir_math::fma_t(rd2k, w, rd2[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        hv[t] += rv[t];
        g0[t] = fir_math::fma_t(du_i[0], rd1[t], g0[t]);
        g1[t] = fir_math::fma_t(du_i[1], rd1[t], g1[t]);
        g2a[t] = fir_math::fma_t(du_i[2], rd1[t], g2a[t]);
        g3[t] = fir_math::fma_t(du_j[0], rd1[t], g3[t]);
        g4[t] = fir_math::fma_t(du_j[1], rd1[t], g4[t]);
        g5[t] = fir_math::fma_t(du_j[2], rd1[t], g5[t]);
        hl[t] = fir_math::fma_t(du_lap, rd1[t], fir_math::fma_t(du_sq, rd2[t], hl[t]));
      }
#pragma unroll
      for (int uc = 0; uc < 16; ++uc) {
        const T q0 = hw_buf[3 * 16 + uc];
        const T q1 = hw_buf[4 * 16 + uc];
        const T q2 = hw_buf[5 * 16 + uc];
        const T q3 = hw_buf[6 * 16 + uc];
        const T q4 = hw_buf[7 * 16 + uc];
        const T q5 = hw_buf[8 * 16 + uc];
        const T q6 = hw_buf[9 * 16 + uc];
        const T q7 = hw_buf[10 * 16 + uc];
        const T* wqu = wq_base + uc * 48;
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          const T w = wqu[t * 16];
          hv[t] = fir_math::fma_t(q0, w, hv[t]);
          g0[t] = fir_math::fma_t(q1, w, g0[t]);
          g1[t] = fir_math::fma_t(q2, w, g1[t]);
          g2a[t] = fir_math::fma_t(q3, w, g2a[t]);
          g3[t] = fir_math::fma_t(q4, w, g3[t]);
          g4[t] = fir_math::fma_t(q5, w, g4[t]);
          g5[t] = fir_math::fma_t(q6, w, g5[t]);
          hl[t] = fir_math::fma_t(q7, w, hl[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < 3; ++t) {
        const T tv = fir_math::tanh_t(hv[t]);
        const T d1 = T(1) - tv * tv;
        const T d2 = T(-2) * tv * d1;
        const T w = w2_r[t];
        const T gn2 = g0[t] * g0[t] + g1[t] * g1[t] + g2a[t] * g2a[t] + g3[t] * g3[t] + g4[t] * g4[t] + g5[t] * g5[t];
        const T wd1 = w * d1;
        zv = fir_math::fma_t(w, tv, zv);
        zg0 = fir_math::fma_t(wd1, g0[t], zg0);
        zg1 = fir_math::fma_t(wd1, g1[t], zg1);
        zg2 = fir_math::fma_t(wd1, g2a[t], zg2);
        zg3 = fir_math::fma_t(wd1, g3[t], zg3);
        zg4 = fir_math::fma_t(wd1, g4[t], zg4);
        zg5 = fir_math::fma_t(wd1, g5[t], zg5);
        zl = fir_math::fma_t(w, fir_math::fma_t(d1, hl[t], d2 * gn2), zl);
      }
    } else {
#pragma unroll 1
      for (int t = 0; t < 3; ++t) {
        const std::size_t c = static_cast<std::size_t>(t * 16 + sub_lane);
        const std::size_t iho = i * 48 + c;
        const std::size_t jho = j * 48 + c;
        T hv = ldg_val(b1 + c) + ldg_val(us_b_base + iho) + ldg_val(us_b_base + jho);
        T g0 = ldg_val(us_b_base + us_pl_stride + iho);
        T g1 = ldg_val(us_b_base + 2 * us_pl_stride + iho);
        T g2a = ldg_val(us_b_base + 3 * us_pl_stride + iho);
        T g3 = ldg_val(us_b_base + us_pl_stride + jho);
        T g4 = ldg_val(us_b_base + 2 * us_pl_stride + jho);
        T g5 = ldg_val(us_b_base + 3 * us_pl_stride + jho);
        T hl = ldg_val(us_b_base + 4 * us_pl_stride + iho) + ldg_val(us_b_base + 4 * us_pl_stride + jho);

        T rv = T(0), rd1 = T(0), rd2 = T(0);
        const T* wr = wr_base + t * 16;
#pragma unroll 4
        for (int k = 0; k < 16; ++k) {
          const int src = hw_base + k;
          const T w = wr[k * 48];
          rv = fir_math::fma_t(__shfl_sync(hw_mask, rbf_v, src), w, rv);
          rd1 = fir_math::fma_t(__shfl_sync(hw_mask, rbf_d1, src), w, rd1);
          rd2 = fir_math::fma_t(__shfl_sync(hw_mask, rbf_d2, src), w, rd2);
        }
        hv += rv;
        g0 = fir_math::fma_t(du_i[0], rd1, g0);
        g1 = fir_math::fma_t(du_i[1], rd1, g1);
        g2a = fir_math::fma_t(du_i[2], rd1, g2a);
        g3 = fir_math::fma_t(du_j[0], rd1, g3);
        g4 = fir_math::fma_t(du_j[1], rd1, g4);
        g5 = fir_math::fma_t(du_j[2], rd1, g5);
        hl = fir_math::fma_t(du_lap, rd1, fir_math::fma_t(du_sq, rd2, hl));

        const T* wq = wq_base + t * 16;
#pragma unroll 4
        for (int uc = 0; uc < 16; ++uc) {
          const int src = hw_base + uc;
          const T w = wq[uc * 48];
          hv = fir_math::fma_t(__shfl_sync(hw_mask, usq0, src), w, hv);
          g0 = fir_math::fma_t(__shfl_sync(hw_mask, usq1, src), w, g0);
          g1 = fir_math::fma_t(__shfl_sync(hw_mask, usq2, src), w, g1);
          g2a = fir_math::fma_t(__shfl_sync(hw_mask, usq3, src), w, g2a);
          g3 = fir_math::fma_t(__shfl_sync(hw_mask, usq4, src), w, g3);
          g4 = fir_math::fma_t(__shfl_sync(hw_mask, usq5, src), w, g4);
          g5 = fir_math::fma_t(__shfl_sync(hw_mask, usq6, src), w, g5);
          hl = fir_math::fma_t(__shfl_sync(hw_mask, usq7, src), w, hl);
        }

        const T tv = fir_math::tanh_t(hv);
        const T d1 = T(1) - tv * tv;
        const T d2 = T(-2) * tv * d1;
        const T w = ldg_val(w2 + c);
        const T gn2 = g0 * g0 + g1 * g1 + g2a * g2a + g3 * g3 + g4 * g4 + g5 * g5;
        const T wd1 = w * d1;
        zv = fir_math::fma_t(w, tv, zv);
        zg0 = fir_math::fma_t(wd1, g0, zg0);
        zg1 = fir_math::fma_t(wd1, g1, zg1);
        zg2 = fir_math::fma_t(wd1, g2a, zg2);
        zg3 = fir_math::fma_t(wd1, g3, zg3);
        zg4 = fir_math::fma_t(wd1, g4, zg4);
        zg5 = fir_math::fma_t(wd1, g5, zg5);
        zl = fir_math::fma_t(w, fir_math::fma_t(d1, hl, d2 * gn2), zl);
      }
    }

    zv = halfwarp_sum<T>(zv, hw_mask);
    zg0 = halfwarp_sum<T>(zg0, hw_mask);
    zg1 = halfwarp_sum<T>(zg1, hw_mask);
    zg2 = halfwarp_sum<T>(zg2, hw_mask);
    zg3 = halfwarp_sum<T>(zg3, hw_mask);
    zg4 = halfwarp_sum<T>(zg4, hw_mask);
    zg5 = halfwarp_sum<T>(zg5, hw_mask);
    zl = halfwarp_sum<T>(zl, hw_mask);

    if (sub_lane == 0) {
      T d0 = T(0), d1 = T(0), d2 = T(0);
      if (eval_combined_damping_u_t<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2)) {
        const T d_lap = fir_math::fma_t(d1, du_lap, d2 * du_sq);
        const T tz = fir_math::tanh_t(zv);
        const T t1 = T(1) - tz * tz;
        const T t2 = T(-2) * tz * t1;
        const T zji[3] = {zg0, zg1, zg2};
        const T zjj[3] = {zg3, zg4, zg5};

        T z_g2 = T(0), dt_dot = T(0);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T dgi = d1 * du_i[c];
          const T dgj = d1 * du_j[c];
          const T tgi = t1 * zji[c];
          const T tgj = t1 * zjj[c];
          z_g2 += zji[c] * zji[c] + zjj[c] * zjj[c];
          dt_dot += dgi * tgi + dgj * tgj;
          if (need_grad) {
            const T di = fir_math::fma_t(dgi, tz, d0 * tgi);
            const T dj = fir_math::fma_t(dgj, tz, d0 * tgj);
            fir_math::atomic_add_t<T>(&grad_smem[i * 3 + static_cast<std::size_t>(c)], di);
            fir_math::atomic_add_t<T>(&grad_smem[j * 3 + static_cast<std::size_t>(c)], dj);
          }
        }
        const T t_lap = fir_math::fma_t(t1, zl, t2 * z_g2);
        j_val_d += static_cast<double>(d0 * tz);
        j_lap_d += static_cast<double>(d_lap * tz + d0 * t_lap + T(2) * dt_dot);
      }
    }
  }

  if (sub_lane == 0) {
    s_val[hw_id] = j_val_d;
    s_lap[hw_id] = j_lap_d;
  }
  __syncthreads();

  if (tid == 0) {
    double tot_v = 0.0, tot_l = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      tot_v += s_val[w];
      tot_l += s_lap[w];
    }
    if (single_full_walker_cta) {
      if (log_abs_io != nullptr) {
        log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) + tot_v);
      }
      if (lap_r_io != nullptr) {
        lap_r_io[b] = static_cast<T>(static_cast<double>(lap_r_io[b]) + tot_l);
      }
    } else {
      if (log_abs_io != nullptr && tot_v != 0.0) {
        fir_math::atomic_add_t<T>(&log_abs_io[b], static_cast<T>(tot_v));
      }
      if (lap_r_io != nullptr && tot_l != 0.0) {
        fir_math::atomic_add_t<T>(&lap_r_io[b], static_cast<T>(tot_l));
      }
    }
  }

  if (need_grad) {
    T* gr_b = grad_r_io + b * D;
    if (single_full_walker_cta) {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        gr_b[d] += grad_smem[d];
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        const T gv = grad_smem[d];
        if (gv != T(0))
          fir_math::atomic_add_t<T>(&gr_b[d], gv);
      }
    }
  }
}

/// General zero-DRAM factorized CSR Pair Jastrow Jet (`d_u <= 32, d_h <= 64`).
template <typename T, bool HasMetric>
__global__ __launch_bounds__(128) void nj_fused_full_jet_accum_csr_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t d_u,
    std::size_t d_h,
    T c_J,
    T s_J,
    T alpha_J,
    const T* __restrict__ d_R_c,
    const T* __restrict__ d_spins,
    const T* __restrict__ d_metric_c,
    const std::size_t* __restrict__ jas_u_row_ptr,
    const std::uint32_t* __restrict__ jas_upair_ab,
    ConstDeviceJetView<T> u_5p,
    ConstDeviceJetView<T> us_5p,
    const T* __restrict__ w1,
    const T* __restrict__ b1,
    const T* __restrict__ w2,
    T* __restrict__ log_abs_io,
    T* __restrict__ grad_r_io,
    T* __restrict__ lap_r_io,
    bool single_full_walker_cta) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;

  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];
  if (u0 >= u1)
    return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const std::size_t D = 3 * ne;
  const std::size_t pb = static_cast<std::size_t>(blockIdx.y);
  const std::size_t n_pb = static_cast<std::size_t>(gridDim.y);
  const bool need_grad = (grad_r_io != nullptr);

  extern __shared__ unsigned char nj_fused_smem_raw[];
  T* smem = reinterpret_cast<T*>(nj_fused_smem_raw);
  T* s_w1_rbf = smem;                                    // 32 * d_h
  T* s_w1_sq = s_w1_rbf + fir_math::kPairFeatDim * d_h;  // d_u * d_h
  T* s_b1 = s_w1_sq + d_u * d_h;                         // d_h
  T* s_w2 = s_b1 + d_h;                                  // d_h
  T* s_rbf = s_w2 + d_h;                                 // 4 * 3 * 16
  T* s_usq = s_rbf + 4 * 3 * 16;                         // 4 * 8 * d_u
  T* r_smem = s_usq + 4 * 8 * d_u;                       // D
  T* s_spins = r_smem + D;                               // ne
  T* grad_smem = s_spins + ne;                           // D (if need_grad)
  __shared__ double s_val[4];
  __shared__ double s_lap[4];

  const T* w1_sq_src = w1 + (fir_math::kPairFeatDim + d_u) * d_h;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < fir_math::kPairFeatDim * d_h; idx += 128) {
    s_w1_rbf[idx] = ldg_val(w1 + idx);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < d_u * d_h; idx += 128) {
    s_w1_sq[idx] = ldg_val(w1_sq_src + idx);
  }
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < d_h; idx += 128) {
    s_b1[idx] = ldg_val(b1 + idx);
    s_w2[idx] = ldg_val(w2 + idx);
  }
  const T* R_b = d_R_c + b * D;
  for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
    r_smem[d] = ldg_val(R_b + d);
    if (need_grad)
      grad_smem[d] = T(0);
  }
  for (std::size_t e = static_cast<std::size_t>(tid); e < ne; e += 128) {
    s_spins[e] = ldg_val(d_spins + e);
  }
  __syncthreads();

  T* my_rbf = s_rbf + static_cast<std::size_t>(wid) * (3 * 16);
  T* my_usq = s_usq + static_cast<std::size_t>(wid) * (8 * d_u);

  const T* u_val_b = u_5p.val_ptr(b);
  const T* u_g0_b = u_5p.grad_ptr(b, 0);
  const T* u_g1_b = u_5p.grad_ptr(b, 1);
  const T* u_g2_b = u_5p.grad_ptr(b, 2);
  const T* u_lap_b = u_5p.lap_ptr(b);

  const T* us_val_b = us_5p.val_ptr(b);
  const T* us_g0_b = us_5p.grad_ptr(b, 0);
  const T* us_g1_b = us_5p.grad_ptr(b, 1);
  const T* us_g2_b = us_5p.grad_ptr(b, 2);
  const T* us_lap_b = us_5p.lap_ptr(b);

  double j_val_d = 0.0;
  double j_lap_d = 0.0;
  const std::size_t pair_start = pb * 4 + static_cast<std::size_t>(wid);
  const std::size_t pair_stride = n_pb * 4;

  for (std::size_t u = u0 + pair_start; u < u1; u += pair_stride) {
    const std::uint32_t ab = jas_upair_ab[u];
    const std::size_t i = static_cast<std::size_t>(ab >> 16);
    const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

    const T* ri = r_smem + i * 3;
    const T* rj = r_smem + j * 3;
    const T vx = rj[0] - ri[0];
    const T vy = rj[1] - ri[1];
    const T vz = rj[2] - ri[2];
    const T u_sq = vx * vx + vy * vy + vz * vz;

    T du_i[3], du_j[3];
    T du_lap = T(0), du_sq = T(0);
    if constexpr (!HasMetric) {
      du_i[0] = T(-2) * vx;
      du_i[1] = T(-2) * vy;
      du_i[2] = T(-2) * vz;
      du_j[0] = T(2) * vx;
      du_j[1] = T(2) * vy;
      du_j[2] = T(2) * vz;
      du_lap = T(12);
      du_sq = T(8) * u_sq;
    } else {
      T Ji[3][3], Jj[3][3];
      fir_math::get_pair_jac<T>(b, i, j, ne, d_metric_c, Ji, Jj);
      const T v[3] = {vx, vy, vz};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        T gi = T(0), gj = T(0);
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          gi = fir_math::fma_t(v[a], Ji[c][a], gi);
          gj = fir_math::fma_t(v[a], Jj[c][a], gj);
          du_lap += T(2) * (Ji[c][a] * Ji[c][a] + Jj[c][a] * Jj[c][a]);
        }
        du_i[c] = T(2) * gi;
        du_j[c] = T(2) * gj;
        du_sq += du_i[c] * du_i[c] + du_j[c] * du_j[c];
      }
    }

    if (lane < 16) {
      T val = T(0), d1 = T(0), d2 = T(0);
      fir_math::eval_rbf_single<T>(lane, u_sq, val, &d1, &d2);
      my_rbf[0 * 16 + lane] = val;
      my_rbf[1 * 16 + lane] = d1;
      my_rbf[2 * 16 + lane] = d2;
    }

    if (static_cast<std::size_t>(lane) < d_u) {
      const std::size_t io = i * d_u + static_cast<std::size_t>(lane);
      const std::size_t jo = j * d_u + static_cast<std::size_t>(lane);
      const T diff = ldg_val(u_val_b + io) - ldg_val(u_val_b + jo);
      const T gi0 = ldg_val(u_g0_b + io), gj0 = ldg_val(u_g0_b + jo);
      const T gi1 = ldg_val(u_g1_b + io), gj1 = ldg_val(u_g1_b + jo);
      const T gi2 = ldg_val(u_g2_b + io), gj2 = ldg_val(u_g2_b + jo);
      const T g2 = gi0 * gi0 + gj0 * gj0 + gi1 * gi1 + gj1 * gj1 + gi2 * gi2 + gj2 * gj2;
      my_usq[0 * d_u + static_cast<std::size_t>(lane)] = static_cast<T>(0.5) * diff * diff;
      my_usq[1 * d_u + static_cast<std::size_t>(lane)] = diff * gi0;
      my_usq[2 * d_u + static_cast<std::size_t>(lane)] = diff * gi1;
      my_usq[3 * d_u + static_cast<std::size_t>(lane)] = diff * gi2;
      my_usq[4 * d_u + static_cast<std::size_t>(lane)] = -diff * gj0;
      my_usq[5 * d_u + static_cast<std::size_t>(lane)] = -diff * gj1;
      my_usq[6 * d_u + static_cast<std::size_t>(lane)] = -diff * gj2;
      my_usq[7 * d_u + static_cast<std::size_t>(lane)] =
          fir_math::fma_t(diff, ldg_val(u_lap_b + io) - ldg_val(u_lap_b + jo), g2);
    }
    __syncwarp();

    const std::size_t rbf_off = (s_spins[i] * s_spins[j] > T(0)) ? 0 : fir_math::kNumRbfPerSpin;
    T zv = T(0), zg0 = T(0), zg1 = T(0), zg2 = T(0), zg3 = T(0), zg4 = T(0), zg5 = T(0), zl = T(0);

    for (std::size_t c = static_cast<std::size_t>(lane); c < d_h; c += 32) {
      const std::size_t iho = i * d_h + c;
      const std::size_t jho = j * d_h + c;
      T hv = s_b1[c] + ldg_val(us_val_b + iho) + ldg_val(us_val_b + jho);
      T g0 = ldg_val(us_g0_b + iho);
      T g1 = ldg_val(us_g1_b + iho);
      T g2 = ldg_val(us_g2_b + iho);
      T g3 = ldg_val(us_g0_b + jho);
      T g4 = ldg_val(us_g1_b + jho);
      T g5 = ldg_val(us_g2_b + jho);
      T hl = ldg_val(us_lap_b + iho) + ldg_val(us_lap_b + jho);

      T rv = T(0), rd1 = T(0), rd2 = T(0);
      const T* wr = s_w1_rbf + rbf_off * d_h + c;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const T w = wr[static_cast<std::size_t>(k) * d_h];
        rv = fir_math::fma_t(my_rbf[0 * 16 + k], w, rv);
        rd1 = fir_math::fma_t(my_rbf[1 * 16 + k], w, rd1);
        rd2 = fir_math::fma_t(my_rbf[2 * 16 + k], w, rd2);
      }
      hv += rv;
      g0 = fir_math::fma_t(du_i[0], rd1, g0);
      g1 = fir_math::fma_t(du_i[1], rd1, g1);
      g2 = fir_math::fma_t(du_i[2], rd1, g2);
      g3 = fir_math::fma_t(du_j[0], rd1, g3);
      g4 = fir_math::fma_t(du_j[1], rd1, g4);
      g5 = fir_math::fma_t(du_j[2], rd1, g5);
      hl = fir_math::fma_t(du_lap, rd1, fir_math::fma_t(du_sq, rd2, hl));

      const T* wq = s_w1_sq + c;
      for (std::size_t uc = 0; uc < d_u; ++uc) {
        const T w = wq[uc * d_h];
        hv = fir_math::fma_t(my_usq[0 * d_u + uc], w, hv);
        g0 = fir_math::fma_t(my_usq[1 * d_u + uc], w, g0);
        g1 = fir_math::fma_t(my_usq[2 * d_u + uc], w, g1);
        g2 = fir_math::fma_t(my_usq[3 * d_u + uc], w, g2);
        g3 = fir_math::fma_t(my_usq[4 * d_u + uc], w, g3);
        g4 = fir_math::fma_t(my_usq[5 * d_u + uc], w, g4);
        g5 = fir_math::fma_t(my_usq[6 * d_u + uc], w, g5);
        hl = fir_math::fma_t(my_usq[7 * d_u + uc], w, hl);
      }

      const T tv = fir_math::tanh_t(hv);
      const T d1 = T(1) - tv * tv;
      const T d2 = T(-2) * tv * d1;
      const T w = s_w2[c];
      const T gn2 = g0 * g0 + g1 * g1 + g2 * g2 + g3 * g3 + g4 * g4 + g5 * g5;
      const T wd1 = w * d1;
      zv = fir_math::fma_t(w, tv, zv);
      zg0 = fir_math::fma_t(wd1, g0, zg0);
      zg1 = fir_math::fma_t(wd1, g1, zg1);
      zg2 = fir_math::fma_t(wd1, g2, zg2);
      zg3 = fir_math::fma_t(wd1, g3, zg3);
      zg4 = fir_math::fma_t(wd1, g4, zg4);
      zg5 = fir_math::fma_t(wd1, g5, zg5);
      zl = fir_math::fma_t(w, fir_math::fma_t(d1, hl, d2 * gn2), zl);
    }

    zv = fir_math::warp_sum<T>(zv);
    zg0 = fir_math::warp_sum<T>(zg0);
    zg1 = fir_math::warp_sum<T>(zg1);
    zg2 = fir_math::warp_sum<T>(zg2);
    zg3 = fir_math::warp_sum<T>(zg3);
    zg4 = fir_math::warp_sum<T>(zg4);
    zg5 = fir_math::warp_sum<T>(zg5);
    zl = fir_math::warp_sum<T>(zl);

    if (lane == 0) {
      T d0 = T(0), d1 = T(0), d2 = T(0);
      if (eval_combined_damping_u_t<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2)) {
        const T d_lap = fir_math::fma_t(d1, du_lap, d2 * du_sq);
        const T tz = fir_math::tanh_t(zv);
        const T t1 = T(1) - tz * tz;
        const T t2 = T(-2) * tz * t1;
        const T zji[3] = {zg0, zg1, zg2};
        const T zjj[3] = {zg3, zg4, zg5};

        T z_g2 = T(0), dt_dot = T(0);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const T dgi = d1 * du_i[c];
          const T dgj = d1 * du_j[c];
          const T tgi = t1 * zji[c];
          const T tgj = t1 * zjj[c];
          z_g2 += zji[c] * zji[c] + zjj[c] * zjj[c];
          dt_dot += dgi * tgi + dgj * tgj;
          if (need_grad) {
            const T di = fir_math::fma_t(dgi, tz, d0 * tgi);
            const T dj = fir_math::fma_t(dgj, tz, d0 * tgj);
            fir_math::atomic_add_t<T>(&grad_smem[i * 3 + static_cast<std::size_t>(c)], di);
            fir_math::atomic_add_t<T>(&grad_smem[j * 3 + static_cast<std::size_t>(c)], dj);
          }
        }
        const T t_lap = fir_math::fma_t(t1, zl, t2 * z_g2);
        j_val_d += static_cast<double>(d0 * tz);
        j_lap_d += static_cast<double>(d_lap * tz + d0 * t_lap + T(2) * dt_dot);
      }
    }
  }

  if (lane == 0) {
    s_val[wid] = j_val_d;
    s_lap[wid] = j_lap_d;
  }
  __syncthreads();

  if (tid == 0) {
    const double tot_v = (s_val[0] + s_val[1]) + (s_val[2] + s_val[3]);
    const double tot_l = (s_lap[0] + s_lap[1]) + (s_lap[2] + s_lap[3]);
    if (single_full_walker_cta) {
      if (log_abs_io != nullptr) {
        log_abs_io[b] = static_cast<T>(static_cast<double>(log_abs_io[b]) + tot_v);
      }
      if (lap_r_io != nullptr) {
        lap_r_io[b] = static_cast<T>(static_cast<double>(lap_r_io[b]) + tot_l);
      }
    } else {
      if (log_abs_io != nullptr && tot_v != 0.0) {
        fir_math::atomic_add_t<T>(&log_abs_io[b], static_cast<T>(tot_v));
      }
      if (lap_r_io != nullptr && tot_l != 0.0) {
        fir_math::atomic_add_t<T>(&lap_r_io[b], static_cast<T>(tot_l));
      }
    }
  }

  if (need_grad) {
    T* gr_b = grad_r_io + b * D;
    if (single_full_walker_cta) {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        gr_b[d] += grad_smem[d];
      }
    } else {
      for (std::size_t d = static_cast<std::size_t>(tid); d < D; d += 128) {
        const T gv = grad_smem[d];
        if (gv != T(0))
          fir_math::atomic_add_t<T>(&gr_b[d], gv);
      }
    }
  }
}

/// Edge-tiled fallback 8-plane Pair Jastrow Jet kernels (for unusual `d_u > 32`, `d_h > 64`, or huge `ne`).
template <typename T>
__global__ void build_nj_pctx_8p_csr_tile_kernel(std::size_t u_base,
                                                 std::size_t u_cur,
                                                 std::size_t ne,
                                                 std::size_t d_u,
                                                 const int* __restrict__ jas_upair_w,
                                                 const std::uint32_t* __restrict__ jas_upair_ab,
                                                 const T* __restrict__ d_R,
                                                 const T* __restrict__ d_spins,
                                                 const T* __restrict__ d_metric,
                                                 ConstDeviceJetView<T> u_5p,
                                                 T* __restrict__ pctx_8p_out) {
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= u_cur * pair_in)
    return;

  const std::size_t col = idx % pair_in;
  const std::size_t u_loc = idx / pair_in;
  const std::size_t u = u_base + u_loc;
  T* dst = pctx_8p_out + u_loc * (8 * pair_in);

  const std::size_t b = static_cast<std::size_t>(jas_upair_w[u]);
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

  if (col < fir_math::kPairFeatDim) {
    const int off = (d_spins[i] * d_spins[j] > T(0)) ? 0 : static_cast<int>(fir_math::kNumRbfPerSpin);
    const int k = static_cast<int>(col) - off;
    if (k < 0 || k >= static_cast<int>(fir_math::kNumRbfPerSpin)) {
#pragma unroll
      for (int pl = 0; pl < 8; ++pl)
        dst[static_cast<std::size_t>(pl) * pair_in + col] = T(0);
      return;
    }
    T u_sq = T(0), du_i[3], du_j[3], du_sq = T(0), du_lap = T(0);
    fir_math::eval_pair_u_derivs<T>(b, i, j, ne, d_R, d_metric, u_sq, du_i, du_j, du_sq, du_lap);
    T val = T(0), d1 = T(0), d2 = T(0);
    fir_math::eval_rbf_single<T>(k, u_sq, val, &d1, &d2);
    dst[0 * pair_in + col] = val;
    dst[1 * pair_in + col] = du_i[0] * d1;
    dst[2 * pair_in + col] = du_i[1] * d1;
    dst[3 * pair_in + col] = du_i[2] * d1;
    dst[4 * pair_in + col] = du_j[0] * d1;
    dst[5 * pair_in + col] = du_j[1] * d1;
    dst[6 * pair_in + col] = du_j[2] * d1;
    dst[7 * pair_in + col] = fir_math::fma_t(d1, du_lap, d2 * du_sq);
    return;
  }

  const std::size_t rem = col - fir_math::kPairFeatDim;
  const std::size_t c = (rem < d_u) ? rem : (rem - d_u);
  const std::size_t oi = i * d_u + c;
  const std::size_t oj = j * d_u + c;

  const T ui_v = u_5p.val_ptr(b)[oi];
  const T ui_g0 = u_5p.grad_ptr(b, 0)[oi];
  const T ui_g1 = u_5p.grad_ptr(b, 1)[oi];
  const T ui_g2 = u_5p.grad_ptr(b, 2)[oi];
  const T ui_l = u_5p.lap_ptr(b)[oi];

  const T uj_v = u_5p.val_ptr(b)[oj];
  const T uj_g0 = u_5p.grad_ptr(b, 0)[oj];
  const T uj_g1 = u_5p.grad_ptr(b, 1)[oj];
  const T uj_g2 = u_5p.grad_ptr(b, 2)[oj];
  const T uj_l = u_5p.lap_ptr(b)[oj];

  if (rem < d_u) {
    dst[0 * pair_in + col] = static_cast<T>(0.5) * (ui_v + uj_v);
    dst[1 * pair_in + col] = static_cast<T>(0.5) * ui_g0;
    dst[2 * pair_in + col] = static_cast<T>(0.5) * ui_g1;
    dst[3 * pair_in + col] = static_cast<T>(0.5) * ui_g2;
    dst[4 * pair_in + col] = static_cast<T>(0.5) * uj_g0;
    dst[5 * pair_in + col] = static_cast<T>(0.5) * uj_g1;
    dst[6 * pair_in + col] = static_cast<T>(0.5) * uj_g2;
    dst[7 * pair_in + col] = static_cast<T>(0.5) * (ui_l + uj_l);
  } else {
    const T d = ui_v - uj_v;
    dst[0 * pair_in + col] = static_cast<T>(0.5) * d * d;
    dst[1 * pair_in + col] = d * ui_g0;
    dst[2 * pair_in + col] = d * ui_g1;
    dst[3 * pair_in + col] = d * ui_g2;
    dst[4 * pair_in + col] = -d * uj_g0;
    dst[5 * pair_in + col] = -d * uj_g1;
    dst[6 * pair_in + col] = -d * uj_g2;
    dst[7 * pair_in + col] = d * (ui_l - uj_l) + (ui_g0 * ui_g0 + ui_g1 * ui_g1 + ui_g2 * ui_g2 + uj_g0 * uj_g0 +
                                                  uj_g1 * uj_g1 + uj_g2 * uj_g2);
  }
}

template <typename T>
__global__ void nj_8p_tanh_w2_damped_accum_tile_kernel(std::size_t u_base,
                                                       std::size_t u_cur,
                                                       std::size_t ne,
                                                       std::size_t d_h,
                                                       T c_J,
                                                       T s_J,
                                                       T alpha_J,
                                                       const T* __restrict__ d_R,
                                                       const T* __restrict__ d_metric,
                                                       const int* __restrict__ jas_upair_w,
                                                       const std::uint32_t* __restrict__ jas_upair_ab,
                                                       const T* __restrict__ pre_h_8p,
                                                       const T* __restrict__ b1,
                                                       const T* __restrict__ w2,
                                                       T* __restrict__ d_log_abs_inout,
                                                       T* __restrict__ d_grad_inout,
                                                       T* __restrict__ d_lap_inout) {
  const std::size_t u_loc = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (u_loc >= u_cur)
    return;
  const std::size_t u = u_base + u_loc;

  const T* pu = pre_h_8p + u_loc * (8 * d_h);
  T zv = T(0), zgi0 = T(0), zgi1 = T(0), zgi2 = T(0);
  T zgj0 = T(0), zgj1 = T(0), zgj2 = T(0), zl = T(0);

  for (std::size_t c = static_cast<std::size_t>(lane); c < d_h; c += 32) {
    const T x0 = pu[0 * d_h + c] + b1[c];
    const T gi0 = pu[1 * d_h + c];
    const T gi1 = pu[2 * d_h + c];
    const T gi2 = pu[3 * d_h + c];
    const T gj0 = pu[4 * d_h + c];
    const T gj1 = pu[5 * d_h + c];
    const T gj2 = pu[6 * d_h + c];
    const T xl = pu[7 * d_h + c];

    const T th = fir_math::tanh_t(x0);
    const T s2 = T(1) - th * th;
    const T tpp = T(-2) * th * s2;
    const T gn2 = gi0 * gi0 + gi1 * gi1 + gi2 * gi2 + gj0 * gj0 + gj1 * gj1 + gj2 * gj2;
    const T wc = w2[c];
    const T ws2 = wc * s2;

    zv = fir_math::fma_t(wc, th, zv);
    zgi0 = fir_math::fma_t(ws2, gi0, zgi0);
    zgi1 = fir_math::fma_t(ws2, gi1, zgi1);
    zgi2 = fir_math::fma_t(ws2, gi2, zgi2);
    zgj0 = fir_math::fma_t(ws2, gj0, zgj0);
    zgj1 = fir_math::fma_t(ws2, gj1, zgj1);
    zgj2 = fir_math::fma_t(ws2, gj2, zgj2);
    zl = fir_math::fma_t(wc, fir_math::fma_t(s2, xl, tpp * gn2), zl);
  }

  zv = fir_math::warp_sum<T>(zv);
  zgi0 = fir_math::warp_sum<T>(zgi0);
  zgi1 = fir_math::warp_sum<T>(zgi1);
  zgi2 = fir_math::warp_sum<T>(zgi2);
  zgj0 = fir_math::warp_sum<T>(zgj0);
  zgj1 = fir_math::warp_sum<T>(zgj1);
  zgj2 = fir_math::warp_sum<T>(zgj2);
  zl = fir_math::warp_sum<T>(zl);

  if (lane != 0)
    return;

  const std::size_t b = static_cast<std::size_t>(jas_upair_w[u]);
  const std::uint32_t ab = jas_upair_ab[u];
  const std::size_t i = static_cast<std::size_t>(ab >> 16);
  const std::size_t j = static_cast<std::size_t>(ab & 0xffffu);

  T u_sq = T(0), du_i[3], du_j[3], du_sq = T(0), du_lap = T(0);
  fir_math::eval_pair_u_derivs<T>(b, i, j, ne, d_R, d_metric, u_sq, du_i, du_j, du_sq, du_lap);

  T d0 = T(0), d1 = T(0), d2 = T(0);
  if (!eval_combined_damping_u_t<T>(u_sq, c_J, s_J, alpha_J, d0, d1, d2))
    return;

  const T dgi0 = d1 * du_i[0], dgi1 = d1 * du_i[1], dgi2 = d1 * du_i[2];
  const T dgj0 = d1 * du_j[0], dgj1 = d1 * du_j[1], dgj2 = d1 * du_j[2];
  const T dl = fir_math::fma_t(d1, du_lap, d2 * du_sq);

  const T tz = fir_math::tanh_t(zv);
  const T ts2 = T(1) - tz * tz;
  const T ttpp = T(-2) * tz * ts2;
  const T z_gn2 = zgi0 * zgi0 + zgi1 * zgi1 + zgi2 * zgi2 + zgj0 * zgj0 + zgj1 * zgj1 + zgj2 * zgj2;
  const T tgi0 = ts2 * zgi0, tgi1 = ts2 * zgi1, tgi2 = ts2 * zgi2;
  const T tgj0 = ts2 * zgj0, tgj1 = ts2 * zgj1, tgj2 = ts2 * zgj2;
  const T tl = fir_math::fma_t(ts2, zl, ttpp * z_gn2);

  const T yv = d0 * tz;
  const T ygi0 = fir_math::fma_t(dgi0, tz, d0 * tgi0);
  const T ygi1 = fir_math::fma_t(dgi1, tz, d0 * tgi1);
  const T ygi2 = fir_math::fma_t(dgi2, tz, d0 * tgi2);
  const T ygj0 = fir_math::fma_t(dgj0, tz, d0 * tgj0);
  const T ygj1 = fir_math::fma_t(dgj1, tz, d0 * tgj1);
  const T ygj2 = fir_math::fma_t(dgj2, tz, d0 * tgj2);
  const T yl =
      dl * tz + d0 * tl + T(2) * (dgi0 * tgi0 + dgi1 * tgi1 + dgi2 * tgi2 + dgj0 * tgj0 + dgj1 * tgj1 + dgj2 * tgj2);

  if (d_log_abs_inout != nullptr)
    fir_math::atomic_add_t<T>(&d_log_abs_inout[b], yv);
  if (d_grad_inout != nullptr) {
    const std::size_t D = 3 * ne;
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * i + 0], ygi0);
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * i + 1], ygi1);
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * i + 2], ygi2);
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * j + 0], ygj0);
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * j + 1], ygj1);
    fir_math::atomic_add_t<T>(&d_grad_inout[b * D + 3 * j + 2], ygj2);
  }
  if (d_lap_inout != nullptr)
    fir_math::atomic_add_t<T>(&d_lap_inout[b], yl);
}

template <typename T>
inline void launch_fir_nj_jet_accum_csr(CudaContext& ctx,
                                        DeviceArena& arena,
                                        const fir_nbr::ExactCsrGraphs& g,
                                        const net::FirNodusFormerConfig& cfg,
                                        const net::FirNodusFormerWavefunction::Layout& lay,
                                        const T* P,
                                        const T* d_R,
                                        const T* d_spins,
                                        const T* d_metric,
                                        const T* ee_pair_rbf_8p_u,
                                        ConstDeviceJetView<T> g_cur_5p,
                                        T* d_log_abs_inout,
                                        T* d_grad_inout,
                                        T* d_lap_inout) {
  (void)ee_pair_rbf_8p_u;
  if (!lay.nj.enabled || g.B_c == 0 || g.E_jas_u_total == 0)
    return;

  DeviceArenaScope scope(arena);
  const std::size_t B_c = g.B_c;
  const std::size_t ne = g.ne;
  const std::size_t D = 3 * ne;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t E_u = g.E_jas_u_total;

  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));
  const T* w1 = P + lay.nj.w1.off_w;
  const T* b1 = P + lay.nj.b1.off;
  const T* w2 = P + lay.nj.w2.off_w;

  DeviceJetView<T> u_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_u);
  cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), nullptr, u_5p);

  const std::size_t default_smem_cap =
      (ctx.props().shared_mem_per_block > 256) ? (ctx.props().shared_mem_per_block - 256) : (48 * 1024 - 256);
  const std::size_t avg_u = (E_u + B_c - 1) / B_c;

  // Fast Path A: Half-warp 16-lane zero-DRAM factorized CSR Jet (`d_u == 16, d_h == 48`, FP32 & FP64)
  const std::size_t hw16_smem_elems =
      (32 + 16) * 48 + (std::is_same_v<T, float> ? (8 * 11 * 16) : 0) + D + ne + ((d_grad_inout != nullptr) ? D : 0);
  const std::size_t hw16_smem_bytes = hw16_smem_elems * sizeof(T);
  if (d_u == 16 && d_h == 48 && hw16_smem_bytes <= default_smem_cap) {
    DeviceJetView<T> us_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_h);
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * 5 * ne, d_h, d_u,
                  static_cast<T>(0.5), u_5p.data(), d_u, w1 + fir_math::kPairFeatDim * d_h, d_h, T(0), us_5p.data(),
                  d_h);

    const std::size_t max_pb = (avg_u <= 64) ? std::size_t{1} : ((avg_u + 63) / 64);
    const std::size_t target_pb = (1024 + B_c - 1) / B_c;
    const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
    const bool single_full_walker_cta = (pair_blocks == 1);
    const dim3 grid(static_cast<unsigned int>(B_c), static_cast<unsigned int>(pair_blocks));
    if (d_metric == nullptr) {
      nj_fused_hw16_u16_h48_jet_accum_csr_kernel<T, false><<<grid, 128, hw16_smem_bytes, ctx.stream()>>>(
          B_c, ne, c_J, s_J, alpha_J, d_R, d_spins, nullptr, g.jas_u_row_ptr, g.jas_upair_ab, u_5p, us_5p, w1, b1, w2,
          d_log_abs_inout, d_grad_inout, d_lap_inout, single_full_walker_cta);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      nj_fused_hw16_u16_h48_jet_accum_csr_kernel<T, true><<<grid, 128, hw16_smem_bytes, ctx.stream()>>>(
          B_c, ne, c_J, s_J, alpha_J, d_R, d_spins, d_metric, g.jas_u_row_ptr, g.jas_upair_ab, u_5p, us_5p, w1, b1, w2,
          d_log_abs_inout, d_grad_inout, d_lap_inout, single_full_walker_cta);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // Fast Path B: General zero-DRAM factorized CSR Jet (`d_u <= 32, d_h <= 64`)
  const std::size_t fused_smem_elems = (fir_math::kPairFeatDim + d_u + 2) * d_h + 4 * 3 * 16 + 4 * 8 * d_u + D + ne +
                                       ((d_grad_inout != nullptr) ? D : 0);
  const std::size_t fused_smem_bytes = fused_smem_elems * sizeof(T);
  if (d_u <= 32 && d_h <= 64 && fused_smem_bytes <= default_smem_cap) {
    DeviceJetView<T> us_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_h);
    blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * 5 * ne, d_h, d_u,
                  static_cast<T>(0.5), u_5p.data(), d_u, w1 + fir_math::kPairFeatDim * d_h, d_h, T(0), us_5p.data(),
                  d_h);

    const std::size_t max_pb = (avg_u <= 32) ? std::size_t{1} : ((avg_u + 31) / 32);
    const std::size_t target_pb = (1024 + B_c - 1) / B_c;
    const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
    const bool single_full_walker_cta = (pair_blocks == 1);
    const dim3 grid(static_cast<unsigned int>(B_c), static_cast<unsigned int>(pair_blocks));
    if (d_metric == nullptr) {
      nj_fused_full_jet_accum_csr_kernel<T, false><<<grid, 128, fused_smem_bytes, ctx.stream()>>>(
          B_c, ne, d_u, d_h, c_J, s_J, alpha_J, d_R, d_spins, nullptr, g.jas_u_row_ptr, g.jas_upair_ab, u_5p, us_5p, w1,
          b1, w2, d_log_abs_inout, d_grad_inout, d_lap_inout, single_full_walker_cta);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      nj_fused_full_jet_accum_csr_kernel<T, true><<<grid, 128, fused_smem_bytes, ctx.stream()>>>(
          B_c, ne, d_u, d_h, c_J, s_J, alpha_J, d_R, d_spins, d_metric, g.jas_u_row_ptr, g.jas_upair_ab, u_5p, us_5p,
          w1, b1, w2, d_log_abs_inout, d_grad_inout, d_lap_inout, single_full_walker_cta);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    return;
  }

  // Fallback Path C: Edge-tiled 8-plane GEMM fallback (bounded VRAM for arbitrary `d_u, d_h, ne`)
  constexpr std::size_t kTileEdges = std::is_same_v<T, float> ? 32768 : 16384;
  const std::size_t u_tile_max = std::min<std::size_t>(E_u, kTileEdges);
  T* pctx_8p = arena.alloc<T>(u_tile_max * 8 * pair_in);
  T* pre_h_8p = arena.alloc<T>(u_tile_max * 8 * d_h);
  for (std::size_t u_base = 0; u_base < E_u; u_base += u_tile_max) {
    const std::size_t u_cur = std::min<std::size_t>(u_tile_max, E_u - u_base);
    build_nj_pctx_8p_csr_tile_kernel<T>
        <<<static_cast<unsigned int>((u_cur * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
            u_base, u_cur, ne, d_u, g.jas_upair_w, g.jas_upair_ab, d_R, d_spins, d_metric, u_5p, pctx_8p);
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pctx_8p, 8 * u_cur, pair_in),
                  ConstDeviceMatrixView<T>(w1, pair_in, d_h), DeviceMatrixView<T>(pre_h_8p, 8 * u_cur, d_h));
    nj_8p_tanh_w2_damped_accum_tile_kernel<T>
        <<<static_cast<unsigned int>((u_cur * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            u_base, u_cur, ne, d_h, c_J, s_J, alpha_J, d_R, d_metric, g.jas_upair_w, g.jas_upair_ab, pre_h_8p, b1, w2,
            d_log_abs_inout, d_grad_inout, d_lap_inout);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

// -----------------------------------------------------------------------------
// 2c. Exact-CSR Neural Pair Jastrow Parameter VJP + Bit-Consistent Sparse KFAC
// -----------------------------------------------------------------------------

template <typename T>
__global__ void scale_rows_by_walker_weight_kernel(std::size_t E_u,
                                                   std::size_t cols,
                                                   const int* __restrict__ upair_w,
                                                   const T* __restrict__ walker_weights,
                                                   const T* __restrict__ src,
                                                   T* __restrict__ dst) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= E_u * cols)
    return;
  const std::size_t u = idx / cols;
  dst[idx] = walker_weights[upair_w[u]] * src[idx];
}

/// Coalesced block-parallel segmented column sum (`db1_b [B_c, cols]`) and optional scalar-weighted
/// `w2` SPRING `O` (`sum_{u=u0}^{u1-1} src_u[u, c] * scalar_u[u]`). 1 CTA of 256 threads per walker `b`.
template <typename T, bool HasScalar, bool WriteSpringO>
__global__ __launch_bounds__(256) void nj_segmented_vec_sum_block_kernel(std::size_t B_c,
                                                                         std::size_t ne,
                                                                         std::size_t cols,
                                                                         std::size_t off_out,
                                                                         const std::size_t* __restrict__ jas_u_row_ptr,
                                                                         const T* __restrict__ src_u,
                                                                         const T* __restrict__ scalar_u,
                                                                         T* __restrict__ per_w_out,
                                                                         DeviceMatrixView<T> spring_dO) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];

  if (cols <= 256) {
    __shared__ T s_red[256];
    const unsigned int n_workers = 256u / static_cast<unsigned int>(cols);
    const unsigned int w_id = tid / static_cast<unsigned int>(cols);
    const unsigned int c = tid % static_cast<unsigned int>(cols);
    T acc = T(0);
    if (w_id < n_workers) {
      for (std::size_t u = u0 + w_id; u < u1; u += n_workers) {
        const T v = ldg_val(src_u + u * cols + c);
        if constexpr (HasScalar) {
          acc = fir_math::fma_t(v, ldg_val(scalar_u + u), acc);
        } else {
          acc += v;
        }
      }
      s_red[w_id * static_cast<unsigned int>(cols) + c] = acc;
    }
    __syncthreads();
    if (tid < cols) {
      T tot = T(0);
      for (unsigned int w = 0; w < n_workers; ++w) {
        tot += s_red[w * static_cast<unsigned int>(cols) + tid];
      }
      if constexpr (WriteSpringO) {
        spring_dO.row_ptr(b)[off_out + tid] = tot;
      } else {
        per_w_out[b * cols + tid] = tot;
      }
    }
  } else {
    for (std::size_t c = tid; c < cols; c += 256) {
      T acc = T(0);
      for (std::size_t u = u0; u < u1; ++u) {
        const T v = ldg_val(src_u + u * cols + c);
        if constexpr (HasScalar)
          acc = fir_math::fma_t(v, ldg_val(scalar_u + u), acc);
        else
          acc += v;
      }
      if constexpr (WriteSpringO) {
        spring_dO.row_ptr(b)[off_out + c] = acc;
      } else {
        per_w_out[b * cols + c] = acc;
      }
    }
  }
}

/// SMEM-tiled per-walker GEMM for SPRING `O`: `O[b, off_w + m*c_out + n] = sum_{u=u0}^{u1-1} X_u[u, m] * dY_u[u, n]`.
/// Uses `32 x 32` output tiles with `BK = 16` SMEM staging (`2 x 2` register tile per thread, 256 threads/CTA) ->
/// 16x fewer DRAM reads than the naive serial loop and 100% coalesced loads/stores!
template <typename T>
__global__ __launch_bounds__(256) void nj_segmented_mat_spring_O_tiled_kernel(
    std::size_t B_c,
    std::size_t ne,
    std::size_t c_in,
    std::size_t c_out,
    std::size_t off_w,
    const std::size_t* __restrict__ jas_u_row_ptr,
    const T* __restrict__ X_u,
    const T* __restrict__ dY_u,
    DeviceMatrixView<T> spring_dO) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const std::size_t m0 = static_cast<std::size_t>(blockIdx.y) * 32;
  const std::size_t n0 = static_cast<std::size_t>(blockIdx.z) * 32;

  const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
  const unsigned int ty = tid >> 4;   // 0..15
  const unsigned int tx = tid & 15u;  // 0..15

  __shared__ T s_X[16][33];
  __shared__ T s_Y[16][33];

  const std::size_t u0 = jas_u_row_ptr[b * ne];
  const std::size_t u1 = jas_u_row_ptr[(b + 1) * ne];

  T acc00 = T(0), acc01 = T(0), acc10 = T(0), acc11 = T(0);

  for (std::size_t u_base = u0; u_base < u1; u_base += 16) {
    const std::size_t k_cnt = (u1 - u_base < 16) ? (u1 - u_base) : 16;

    // Load `16 x 32` tile of `X_u` (`2` elements per thread along `m`, coalesced!)
    const unsigned int lx_k = tid >> 4;          // 0..15
    const unsigned int lx_m = (tid & 15u) << 1;  // 0,2,..,30
    if (lx_k < k_cnt) {
      const T* x_row = X_u + (u_base + lx_k) * c_in + m0;
      s_X[lx_k][lx_m] = (m0 + lx_m < c_in) ? ldg_val(x_row + lx_m) : T(0);
      s_X[lx_k][lx_m + 1u] = (m0 + lx_m + 1u < c_in) ? ldg_val(x_row + lx_m + 1u) : T(0);

      const T* y_row = dY_u + (u_base + lx_k) * c_out + n0;
      s_Y[lx_k][lx_m] = (n0 + lx_m < c_out) ? ldg_val(y_row + lx_m) : T(0);
      s_Y[lx_k][lx_m + 1u] = (n0 + lx_m + 1u < c_out) ? ldg_val(y_row + lx_m + 1u) : T(0);
    } else {
      s_X[lx_k][lx_m] = T(0);
      s_X[lx_k][lx_m + 1u] = T(0);
      s_Y[lx_k][lx_m] = T(0);
      s_Y[lx_k][lx_m + 1u] = T(0);
    }
    __syncthreads();

    const unsigned int rm0 = ty << 1;
    const unsigned int cn0 = tx << 1;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const T x0 = s_X[k][rm0];
      const T x1 = s_X[k][rm0 + 1u];
      const T y0 = s_Y[k][cn0];
      const T y1 = s_Y[k][cn0 + 1u];
      acc00 = fir_math::fma_t(x0, y0, acc00);
      acc01 = fir_math::fma_t(x0, y1, acc01);
      acc10 = fir_math::fma_t(x1, y0, acc10);
      acc11 = fir_math::fma_t(x1, y1, acc11);
    }
    __syncthreads();
  }

  T* dst = spring_dO.row_ptr(b) + off_w;
  const std::size_t gm0 = m0 + (ty << 1);
  const std::size_t gn0 = n0 + (tx << 1);
  if (gm0 < c_in) {
    if (gn0 < c_out)
      dst[gm0 * c_out + gn0] = acc00;
    if (gn0 + 1 < c_out)
      dst[gm0 * c_out + gn0 + 1] = acc01;
  }
  if (gm0 + 1 < c_in) {
    if (gn0 < c_out)
      dst[(gm0 + 1) * c_out + gn0] = acc10;
    if (gn0 + 1 < c_out)
      dst[(gm0 + 1) * c_out + gn0 + 1] = acc11;
  }
}

template <typename T>
struct FirNjVjpCache {
  DeviceMatrixView<T> nj_u;
  DeviceMatrixView<T> pctx_u;
  DeviceMatrixView<T> h_u;
  T* dz_u = nullptr;
};

template <typename T>
inline FirNjVjpCache<T> launch_fir_nj_csr_forward_for_vjp(CudaContext& ctx,
                                                          DeviceArena& arena,
                                                          const fir_nbr::ExactCsrGraphs& g,
                                                          const net::FirNodusFormerConfig& cfg,
                                                          const net::FirNodusFormerWavefunction::Layout& lay,
                                                          const T* P,
                                                          const T* d_R,
                                                          const T* pair_f_jas_u,
                                                          ConstDeviceMatrixView<T> g_cur,
                                                          const T* slater_weights,
                                                          T* j_neural_out) {
  FirNjVjpCache<T> cache{};
  if (!lay.nj.enabled || g.B_c == 0)
    return cache;

  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;

  // ALWAYS evaluate `nj_u = g_cur @ W_u` so `nj.w_u` KFAC `A` is exact even when `E_jas_u_total == 0`!
  cache.nj_u = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), cache.nj_u);

  if (g.E_jas_u_total == 0) {
    if (j_neural_out != nullptr) {
      FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
    }
    return cache;
  }

  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  T* pctx_buf = arena.alloc<T>(E_alloc * pair_in);
  cache.pctx_u = DeviceMatrixView<T>(pctx_buf, E_u, pair_in);
  build_nj_pctx_csr_kernel<T><<<static_cast<unsigned int>((E_u * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      E_u, g.ne, d_u, g.jas_upair_w, g.jas_upair_ab, pair_f_jas_u, cache.nj_u.data(), cache.pctx_u.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  T* h_buf = arena.alloc<T>(E_alloc * d_h);
  cache.h_u = DeviceMatrixView<T>(h_buf, E_u, d_h);
  blas::gemm<T>(ctx, cache.pctx_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), cache.h_u);

  cache.dz_u = arena.alloc<T>(E_alloc);
  const T c_J = static_cast<T>(lay.effective_jastrow_cutoff);
  const T s_J = static_cast<T>(cfg.pair_jastrow_scale);
  const T alpha_J = static_cast<T>(1.0 / (cfg.pair_jastrow_r0 * cfg.pair_jastrow_r0));

  const std::size_t default_smem_cap =
      (ctx.props().shared_mem_per_block > 256) ? (ctx.props().shared_mem_per_block - 256) : (48 * 1024 - 256);
  const bool exact_dh48 = (d_h == 48);
  const std::size_t bw_smem = exact_dh48 ? 0 : (2 * d_h * sizeof(T));
  const std::size_t r_smem_bytes = 3 * g.ne * sizeof(T);
  const bool use_r_smem = (bw_smem + r_smem_bytes <= default_smem_cap);
  const std::size_t smem_bytes = bw_smem + (use_r_smem ? r_smem_bytes : 0);

  const std::size_t avg_u = (E_u + g.B_c - 1) / g.B_c;
  const std::size_t max_pb = (avg_u <= 256) ? std::size_t{1} : ((avg_u + 255) / 256);
  const std::size_t target_pb = (512 + g.B_c - 1) / g.B_c;
  const std::size_t pair_blocks = std::min(max_pb, std::max<std::size_t>(1, target_pb));
  if (pair_blocks > 1 && j_neural_out != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural_out, 0, g.B_c * sizeof(T), ctx.stream()));
  }
  const dim3 grid(static_cast<unsigned int>(g.B_c), static_cast<unsigned int>(pair_blocks));
  if (exact_dh48) {
    nj_fused_act_w2_sum_csr_kernel<T, true, 2><<<grid, 256, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, d_h, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, P + lay.nj.b1.off,
        P + lay.nj.w2.off_w, slater_weights, cache.h_u.data(), j_neural_out, cache.dz_u, use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    nj_fused_act_w2_sum_csr_kernel<T, false, 2><<<grid, 256, smem_bytes, ctx.stream()>>>(
        g.B_c, g.ne, d_h, c_J, s_J, alpha_J, d_R, g.jas_u_row_ptr, g.jas_upair_ab, P + lay.nj.b1.off,
        P + lay.nj.w2.off_w, slater_weights, cache.h_u.data(), j_neural_out, cache.dz_u, use_r_smem);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  return cache;
}

template <typename T>
inline void launch_fir_nj_csr_vjp_kfac(CudaContext& ctx,
                                       DeviceArena& arena,
                                       const fir_nbr::ExactCsrGraphs& g,
                                       std::size_t B_total,
                                       const net::FirNodusFormerConfig& cfg,
                                       const net::FirNodusFormerWavefunction::Layout& lay,
                                       const T* P,
                                       ConstDeviceMatrixView<T> g_cur,
                                       const FirNjVjpCache<T>& cache,
                                       DeviceMatrixView<T> dg_cur_inout,
                                       T* eff_grad_acc,
                                       DeviceMatrixView<T> spring_buf,
                                       DeviceKfacStats<T>* kfac_stats,
                                       const T* linear_walker_weights) {
  if (!lay.nj.enabled || g.B_c == 0)
    return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_u = cfg.pair_jastrow_ctx_dim;
  const std::size_t d_h = cfg.pair_jastrow_hidden_dim;
  const std::size_t pair_in = fir_math::kPairFeatDim + 2 * d_u;
  const std::size_t E_u = g.E_jas_u_total;
  const std::size_t E_alloc = g.E_jas_u_alloc;

  DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, g.B_c * g.ne, d_u);
  if (E_u == 0) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(du.data(), 0, du.size() * sizeof(T), ctx.stream()));
  } else {
    const T scale_a = static_cast<T>(2.0 / static_cast<double>(B_total * lay.m_rep_jas));
    const T scale_g = static_cast<T>(1.0 / static_cast<double>(B_total * lay.m_rep_jas));

    // 1. `neural_jastrow/w2` (`A`: `2/(B*M_rep) H^T H`, `G`: `1/(B*M_rep) dz^T dz`)
    ConstDeviceMatrixView<T> dz_mat(cache.dz_u, E_u, 1);
    if (kfac_stats != nullptr && B_total > 0 && lay.nj.w2.blk_idx < kfac_stats->num_blocks() &&
        (*kfac_stats)[lay.nj.w2.blk_idx].has_kronecker()) {
      auto& kp = (*kfac_stats)[lay.nj.w2.blk_idx].kron[0];
      blas::gemm<T>(ctx, cache.h_u, cache.h_u, kp.A_view(), scale_a, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
      blas::gemm<T>(ctx, dz_mat, dz_mat, kp.G_view(), scale_g, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
    }
    if (!spring_buf.empty()) {
      nj_segmented_vec_sum_block_kernel<T, true, true><<<static_cast<unsigned int>(g.B_c), 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, d_h, lay.nj.w2.off_w, g.jas_u_row_ptr, cache.h_u.data(), cache.dz_u, nullptr, spring_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (eff_grad_acc != nullptr) {
      ConstDeviceMatrixView<T> dz_eff = dz_mat;
      T* dz_w = nullptr;
      if (linear_walker_weights != nullptr) {
        dz_w = arena.alloc<T>(E_alloc);
        scale_rows_by_walker_weight_kernel<T><<<static_cast<unsigned int>((E_u + 255) / 256), 256, 0, ctx.stream()>>>(
            E_u, 1, g.jas_upair_w, linear_walker_weights, cache.dz_u, dz_w);
        FERMINET_CUDA_LAUNCH_CHECK();
        dz_eff = ConstDeviceMatrixView<T>(dz_w, E_u, 1);
      }
      DeviceMatrixView<T> dW2(eff_grad_acc + lay.nj.w2.off_w, d_h, 1);
      blas::gemm<T>(ctx, cache.h_u, dz_eff, dW2, T(1), T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    }

    // 2. `dh_u = (dz_u @ W2^T) * (1 - H_u^2)`
    T* dh_buf = arena.alloc<T>(E_alloc * d_h);
    DeviceMatrixView<T> dh_u(dh_buf, E_u, d_h);
    nj_dz_to_dh_kernel<T><<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
        E_u, d_h, cache.dz_u, P + lay.nj.w2.off_w, cache.h_u.data(), dh_u.data());
    FERMINET_CUDA_LAUNCH_CHECK();

    // 3. `neural_jastrow/b1` (`ScaleShiftDiagonal`, coalesced block-parallel per-walker sum)
    T* db1_b = arena.alloc<T>(g.B_c * d_h);
    nj_segmented_vec_sum_block_kernel<T, false, false><<<static_cast<unsigned int>(g.B_c), 256, 0, ctx.stream()>>>(
        g.B_c, g.ne, d_h, 0, g.jas_u_row_ptr, dh_u.data(), nullptr, db1_b, DeviceMatrixView<T>{});
    FERMINET_CUDA_LAUNCH_CHECK();
    detail::commit_per_walker_param_block<T>(ctx, g.B_c, B_total, db1_b, lay.nj.b1.off, d_h, linear_walker_weights,
                                             eff_grad_acc, spring_buf, kfac_stats, lay.nj.b1.blk_idx);

    // 4. `neural_jastrow/w1` (`A`: `2/(B*M_rep) P^T P`, `G`: `1/(B*M_rep) dh^T dh`)
    if (kfac_stats != nullptr && B_total > 0 && lay.nj.w1.blk_idx < kfac_stats->num_blocks() &&
        (*kfac_stats)[lay.nj.w1.blk_idx].has_kronecker()) {
      auto& kp = (*kfac_stats)[lay.nj.w1.blk_idx].kron[0];
      blas::gemm<T>(ctx, cache.pctx_u, cache.pctx_u, kp.A_view(), scale_a, T(1), blas::Transpose::kTrans,
                    blas::Transpose::kNoTrans);
      blas::gemm<T>(ctx, dh_u, dh_u, kp.G_view(), scale_g, T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    }
    if (!spring_buf.empty()) {
      const dim3 grid_o(static_cast<unsigned int>(g.B_c), static_cast<unsigned int>((pair_in + 31) / 32),
                        static_cast<unsigned int>((d_h + 31) / 32));
      nj_segmented_mat_spring_O_tiled_kernel<T><<<grid_o, 256, 0, ctx.stream()>>>(
          g.B_c, g.ne, pair_in, d_h, lay.nj.w1.off_w, g.jas_u_row_ptr, cache.pctx_u.data(), dh_u.data(), spring_buf);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (eff_grad_acc != nullptr) {
      ConstDeviceMatrixView<T> dh_eff = dh_u;
      T* dh_w = nullptr;
      if (linear_walker_weights != nullptr) {
        dh_w = arena.alloc<T>(E_alloc * d_h);
        scale_rows_by_walker_weight_kernel<T>
            <<<static_cast<unsigned int>((E_u * d_h + 255) / 256), 256, 0, ctx.stream()>>>(
                E_u, d_h, g.jas_upair_w, linear_walker_weights, dh_u.data(), dh_w);
        FERMINET_CUDA_LAUNCH_CHECK();
        dh_eff = ConstDeviceMatrixView<T>(dh_w, E_u, d_h);
      }
      DeviceMatrixView<T> dW1(eff_grad_acc + lay.nj.w1.off_w, pair_in, d_h);
      blas::gemm<T>(ctx, cache.pctx_u, dh_eff, dW1, T(1), T(1), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    }

    // 5. `dpctx_u = dh_u @ W1^T` -> zero-atomic CSR gather into `du`
    T* dpctx_buf = arena.alloc<T>(E_alloc * pair_in);
    DeviceMatrixView<T> dpctx_u(dpctx_buf, E_u, pair_in);
    blas::gemm<T>(ctx, dh_u, ConstDeviceMatrixView<T>(P + lay.nj.w1.off_w, pair_in, d_h), dpctx_u, T(1), T(0),
                  blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    nj_gather_dpctx_to_du_csr_kernel<T><<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
        g.B_c, g.ne, d_u, g.jas_row_ptr, g.jas_col_idx, g.jas_edge_to_upair, cache.nj_u.data(), dpctx_u.data(),
        du.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 6. ALWAYS run `linear_vjp_chunked` for `neural_jastrow/w_u` (exact KFAC `A` even when `E_u == 0`!)
  detail::linear_vjp_chunked<T>(
      ctx, g.B_c, B_total, g.ne, g_cur, ConstDeviceMatrixView<T>(P + lay.nj.w_u.off_w, d_g, d_u), du, dg_cur_inout,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.nj.w_u.off_w, d_g, d_u) : DeviceMatrixView<T>{}, nullptr,
      true, true, kfac_stats, lay.nj.w_u.blk_idx, false, spring_buf, lay.nj.w_u.off_w, 0, linear_walker_weights);
}

// =============================================================================
// 3. FiRE O(N) Spin-Separated Global Register Cross-Attention Jastrow (Spec §5.3)
//    Algebraically Double-Factored:
//      (a) Fold static `k_reg` into `U_gq = (-1/sqrt(d_reg)) W_gq . k_reg` (`256 -> N_reg=16` cols!)
//          and `U_aq = (-1/sqrt(d_reg)) W_aq . k_reg` (16x smaller Q GEMMs & VRAM!)
//      (b) In primal/val_grad/param_grad, pool `g_cur` & `a_cur` via `beta_spin` BEFORE `W_gv/W_av`
//          (eliminates `q_mat`, `v_mat`, `dq`, `dv` completely -> 7.6x fewer FLOPs & 10x less VRAM!)
//      (c) In `eval_jet`, tile `v_sp` over `r` (`C_tile <= 64`) and free `s_sp` & `v_sp_tile` before
//          Step-3 MLP (~30-35 MB/w FP64 VRAM saved at 100e!)
// =============================================================================

/// Contract static `k_reg [N_reg, d_reg]` into `W_gq [d_g, D_reg]` and `W_aq [d_a, D_reg]`:
/// `U[m, r] = neg_inv_sqrt_dreg * sum_{c=0}^{d_reg-1} W[m, r*d_reg + c] * k_reg[r, c]`.
template <typename T>
__global__ void fold_reg_k_into_wgq_waq_kernel(std::size_t d_g,
                                               std::size_t d_a,
                                               std::size_t N_reg,
                                               std::size_t d_reg,
                                               T neg_inv_sqrt_dreg,
                                               const T* __restrict__ W_gq,
                                               const T* __restrict__ W_aq,
                                               const T* __restrict__ k_reg,
                                               T* __restrict__ U_gq_out,
                                               T* __restrict__ U_aq_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t tot_rows = d_g + d_a;
  if (idx >= tot_rows * N_reg)
    return;

  const std::size_t row = idx / N_reg;
  const std::size_t r = idx % N_reg;
  const std::size_t D_reg = N_reg * d_reg;
  const T* kr = k_reg + r * d_reg;
  const T* w_row = (row < d_g) ? (W_gq + row * D_reg + r * d_reg) : (W_aq + (row - d_g) * D_reg + r * d_reg);
  T dot = T(0);
  for (std::size_t c = 0; c < d_reg; ++c) {
    dot = fir_math::fma_t(ldg_val(w_row + c), ldg_val(kr + c), dot);
  }
  const T val = neg_inv_sqrt_dreg * dot;
  if (row < d_g) {
    U_gq_out[row * N_reg + r] = val;
  } else {
    U_aq_out[(row - d_g) * N_reg + r] = val;
  }
}

/// Native-`T` spin-separated softmax over folded scores `s_mat [B_c, ne, N_reg]`.
/// Writes `beta_spin [B_c, 2 * N_reg, ne]` with `0` on opposite-spin entries and empty spin channels.
/// 1 warp per `(b, sigma, r)`; single-pass register cache for `ne <= 256`!
template <typename T>
__global__ void reg_folded_softmax_kernel(std::size_t B_c,
                                          std::size_t ne,
                                          std::size_t N_reg,
                                          const T* __restrict__ d_spins,
                                          const T* __restrict__ s_mat,
                                          T* __restrict__ beta_spin_out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t R2 = 2 * N_reg;
  if (warp_id >= B_c * R2)
    return;

  const std::size_t sr = warp_id % R2;
  const std::size_t b = warp_id / R2;
  const std::size_t sigma = sr / N_reg;
  const std::size_t r = sr % N_reg;
  const T* s_b = s_mat + (b * ne) * N_reg + r;
  T* dst = beta_spin_out + warp_id * ne;

  if (ne <= 256) {
    T s_reg[8];
    unsigned int act_bits = 0u;
    int n_sig = 0;
    T max_s = fir_math::neg_inf_t<T>();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t i = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
      if (i < ne && ((ldg_val(d_spins + i) > T(0)) ? 0 : 1) == sigma) {
        act_bits |= (1u << k);
        ++n_sig;
        const T sv = ldg_val(s_b + i * N_reg);
        s_reg[k] = sv;
        if (sv > max_s)
          max_s = sv;
      } else {
        s_reg[k] = T(0);
      }
    }
    n_sig = fir_math::warp_sum<int>(n_sig);
    if (n_sig == 0) {
      for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32)
        dst[i] = T(0);
      return;
    }
    max_s = fir_math::warp_max<T>(max_s);

    T z_loc = T(0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if ((act_bits >> k) & 1u) {
        const T w = fir_math::exp_t(s_reg[k] - max_s);
        s_reg[k] = w;
        z_loc += w;
      }
    }
    const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::size_t i = static_cast<std::size_t>(k) * 32 + static_cast<std::size_t>(lane);
      if (i < ne)
        dst[i] = ((act_bits >> k) & 1u) ? (s_reg[k] * inv_Z) : T(0);
    }
    return;
  }

  // General fallback for `ne > 256`
  int n_sig = 0;
  T max_s = fir_math::neg_inf_t<T>();
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;
    if (si != sigma)
      continue;
    ++n_sig;
    const T sv = ldg_val(s_b + i * N_reg);
    if (sv > max_s)
      max_s = sv;
  }
  n_sig = fir_math::warp_sum<int>(n_sig);
  if (n_sig == 0) {
    for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32)
      dst[i] = T(0);
    return;
  }
  max_s = fir_math::warp_max<T>(max_s);

  T z_loc = T(0);
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;
    if (si != sigma)
      continue;
    z_loc += fir_math::exp_t(ldg_val(s_b + i * N_reg) - max_s);
  }
  const T inv_Z = T(1) / fir_math::warp_sum<T>(z_loc);

  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;
    dst[i] = (si == sigma) ? (fir_math::exp_t(ldg_val(s_b + i * N_reg) - max_s) * inv_Z) : T(0);
  }
}

/// Compute `ds [(b * ne + i) * N_reg + r] = beta[b, i, r] * (dot_dvv[b, sigma(i), r, i] - <dV, V>)`.
/// 1 warp per `(b, sigma, r)`; every `(b, i, r)` is owned by its unique spin `sigma(i)` -> zero races!
template <typename T>
__global__ void reg_folded_ds_kernel(std::size_t B_c,
                                     std::size_t ne,
                                     std::size_t N_reg,
                                     std::size_t d_reg,
                                     const T* __restrict__ d_spins,
                                     const T* __restrict__ V_flat,
                                     const T* __restrict__ dV_flat,
                                     const T* __restrict__ beta_spin,
                                     const T* __restrict__ dot_dvv_spin,
                                     T* __restrict__ ds_out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t R2 = 2 * N_reg;
  if (warp_id >= B_c * R2)
    return;

  const std::size_t sr = warp_id % R2;
  const std::size_t b = warp_id / R2;
  const std::size_t sigma = sr / N_reg;
  const std::size_t r = sr % N_reg;

  const T* V_sr = V_flat + warp_id * d_reg;
  const T* dV_sr = dV_flat + warp_id * d_reg;
  T mu = T(0);
  for (std::size_t c = static_cast<std::size_t>(lane); c < d_reg; c += 32) {
    mu = fir_math::fma_t(dV_sr[c], V_sr[c], mu);
  }
  mu = fir_math::warp_sum<T>(mu);

  const T* beta_row = beta_spin + warp_id * ne;
  const T* dot_row = dot_dvv_spin + warp_id * ne;
  T* ds_b = ds_out + (b * ne) * N_reg + r;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;
    if (si == sigma) {
      ds_b[i * N_reg] = beta_row[i] * (dot_row[i] - mu);
    }
  }
}

template <typename T>
__global__ void reg_bias_silu_kernel(std::size_t B_c,
                                     std::size_t d_mlp,
                                     const T* __restrict__ b1,
                                     T* __restrict__ h_pre_inout,
                                     T* __restrict__ h_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * d_mlp)
    return;
  const T x = h_pre_inout[idx] + b1[idx % d_mlp];
  h_pre_inout[idx] = x;
  h_out[idx] = silu_val_dev<T>(x);
}

template <typename T>
__global__ void reg_scale_primal_and_upstream_kernel(std::size_t B_c,
                                                     const T* __restrict__ reg_scale_ptr,
                                                     const T* __restrict__ y_reg,
                                                     const T* __restrict__ slater_weights,
                                                     T* __restrict__ j_reg_out,
                                                     T* __restrict__ dy_reg_out,
                                                     T* __restrict__ dreg_scale_b_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= B_c)
    return;
  const T sc = *reg_scale_ptr;
  const T y = y_reg[b];
  if (j_reg_out != nullptr)
    j_reg_out[b] = sc * y;
  const T wb = (slater_weights != nullptr) ? slater_weights[b] : T(1);
  if (dy_reg_out != nullptr)
    dy_reg_out[b] = wb * sc;
  if (dreg_scale_b_out != nullptr)
    dreg_scale_b_out[b] = wb * y;
}

/// Register Jastrow Primal (+ optional `val_grad` reverse pass into `dg_cur` & `da_cur`)!
/// Double-factored (`U_gq/U_aq` + deferred `W_gv/W_av`): ZERO `q_mat`, `v_mat`, `dq`, `dv`!
/// CUDA-Graph capture safe (reads `reg_scale` from `P` on device!).
template <typename T>
inline void launch_fir_reg_jastrow_primal_or_val_grad(CudaContext& ctx,
                                                      DeviceArena& arena,
                                                      std::size_t B_c,
                                                      std::size_t ne,
                                                      const net::FirNodusFormerConfig& cfg,
                                                      const net::FirNodusFormerWavefunction::Layout& lay,
                                                      const T* P,
                                                      const T* d_spins,
                                                      ConstDeviceMatrixView<T> g_cur,
                                                      ConstDeviceMatrixView<T> a_cur,
                                                      T* j_reg_out,
                                                      bool do_val_grad,
                                                      DeviceMatrixView<T> dg_cur_inout,
                                                      DeviceMatrixView<T> da_cur_inout) {
  if (!lay.reg.enabled || B_c == 0)
    return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t R2 = 2 * N_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const T neg_inv_sqrt_dreg = static_cast<T>(-1.0 / std::sqrt(static_cast<double>(d_reg)));

  // 1. Fold static `k_reg` into `U_gq [d_g, N_reg]` & `U_aq [d_a, N_reg]`
  DeviceMatrixView<T> U_gq = make_device_arena_matrix<T>(arena, d_g, N_reg);
  DeviceMatrixView<T> U_aq = make_device_arena_matrix<T>(arena, d_a, N_reg);
  fold_reg_k_into_wgq_waq_kernel<T>
      <<<static_cast<unsigned int>(((d_g + d_a) * N_reg + 255) / 256), 256, 0, ctx.stream()>>>(
          d_g, d_a, N_reg, d_reg, neg_inv_sqrt_dreg, P + lay.reg.w_gq.off_w, P + lay.reg.w_aq.off_w,
          P + lay.reg.off_k_reg, U_gq.data(), U_aq.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  T* beta_spin = arena.alloc<T>(B_c * R2 * ne);
  DeviceMatrixView<T> V_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  {
    DeviceArenaScope pool_tmp(arena);
    // 2. 16x smaller folded score GEMMs `s_mat [B_c * ne, N_reg] = g_cur @ U_gq + a_cur @ U_aq`
    DeviceMatrixView<T> s_mat = make_device_arena_matrix<T>(arena, B_c * ne, N_reg);
    blas::gemm<T>(ctx, g_cur, U_gq, s_mat);
    blas::gemm<T>(ctx, a_cur, U_aq, s_mat, T(1), T(1));

    // 3. Spin-separated softmax -> `beta_spin [B_c, 2 * N_reg, ne]`
    reg_folded_softmax_kernel<T><<<static_cast<unsigned int>((B_c * R2 * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        B_c, ne, N_reg, d_spins, s_mat.data(), beta_spin);
    FERMINET_CUDA_LAUNCH_CHECK();

    // 4. Pool `g_cur` & `a_cur` first, then project by `W_gv` & `W_av` per register `r`!
    T* g_pool = arena.alloc<T>(B_c * R2 * d_g);
    T* a_pool = arena.alloc<T>(B_c * R2 * d_a);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, R2, d_g, ne, T(1),
                                  beta_spin, ne, static_cast<long long>(R2 * ne), g_cur.data(), g_cur.ld(),
                                  static_cast<long long>(ne * g_cur.ld()), T(0), g_pool, d_g,
                                  static_cast<long long>(R2 * d_g), B_c);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, R2, d_a, ne, T(1),
                                  beta_spin, ne, static_cast<long long>(R2 * ne), a_cur.data(), a_cur.ld(),
                                  static_cast<long long>(ne * a_cur.ld()), T(0), a_pool, d_a,
                                  static_cast<long long>(R2 * d_a), B_c);

    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * B_c, d_reg, d_g, T(1),
                                  g_pool, N_reg * d_g, static_cast<long long>(d_g), P + lay.reg.w_gv.off_w, D_reg,
                                  static_cast<long long>(d_reg), T(0), V_flat.data(), D_reg,
                                  static_cast<long long>(d_reg), N_reg);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * B_c, d_reg, d_a, T(1),
                                  a_pool, N_reg * d_a, static_cast<long long>(d_a), P + lay.reg.w_av.off_w, D_reg,
                                  static_cast<long long>(d_reg), T(1), V_flat.data(), D_reg,
                                  static_cast<long long>(d_reg), N_reg);
  }

  // 5. Global 2-layer SiLU MLP + `reg_scale`
  DeviceMatrixView<T> h_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  DeviceMatrixView<T> h_act = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  blas::gemm<T>(ctx, V_flat, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp), h_pre);
  reg_bias_silu_kernel<T><<<static_cast<unsigned int>((B_c * d_mlp + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, d_mlp, P + lay.reg.mlp_w1.off_b, h_pre.data(), h_act.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  DeviceMatrixView<T> y_reg = make_device_arena_matrix<T>(arena, B_c, 1);
  blas::gemm<T>(ctx, h_act, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), y_reg);

  DeviceMatrixView<T> dy_reg = do_val_grad ? make_device_arena_matrix<T>(arena, B_c, 1) : DeviceMatrixView<T>{};
  reg_scale_primal_and_upstream_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, P + lay.reg.reg_scale.off, y_reg.data(), nullptr, j_reg_out, do_val_grad ? dy_reg.data() : nullptr, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();

  if (!do_val_grad)
    return;

  // 6. Reverse pass through MLP
  DeviceMatrixView<T> dh = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  blas::gemm<T>(ctx, dy_reg, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), dh, T(1), T(0),
                blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  DeviceMatrixView<T> dh_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  cuda_silu_vjp<T>(ctx, h_pre.data(), dh.data(), dh_pre.data(), B_c * d_mlp, false);

  DeviceMatrixView<T> dV_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  blas::gemm<T>(ctx, dh_pre, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp), dV_flat, T(1), T(0),
                blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  // 7. Double-factored Pooling VJP:
  //    `w_g = dV @ W_gv^T`, `w_a = dV @ W_av^T` -> `dot_dvv = w_g @ g^T + w_a @ a^T` -> `ds` ->
  //    `dg += beta^T @ w_g + ds @ U_gq^T`, `da += beta^T @ w_a + ds @ U_aq^T`!
  T* w_g = arena.alloc<T>(B_c * R2 * d_g);
  T* w_a = arena.alloc<T>(B_c * R2 * d_a);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, 2 * B_c, d_g, d_reg, T(1),
                                dV_flat.data(), D_reg, static_cast<long long>(d_reg), P + lay.reg.w_gv.off_w, D_reg,
                                static_cast<long long>(d_reg), T(0), w_g, N_reg * d_g, static_cast<long long>(d_g),
                                N_reg);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, 2 * B_c, d_a, d_reg, T(1),
                                dV_flat.data(), D_reg, static_cast<long long>(d_reg), P + lay.reg.w_av.off_w, D_reg,
                                static_cast<long long>(d_reg), T(0), w_a, N_reg * d_a, static_cast<long long>(d_a),
                                N_reg);

  T* dot_dvv_spin = arena.alloc<T>(B_c * R2 * ne);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, R2, ne, d_g, T(1), w_g, d_g,
                                static_cast<long long>(R2 * d_g), g_cur.data(), g_cur.ld(),
                                static_cast<long long>(ne * g_cur.ld()), T(0), dot_dvv_spin, ne,
                                static_cast<long long>(R2 * ne), B_c);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, R2, ne, d_a, T(1), w_a, d_a,
                                static_cast<long long>(R2 * d_a), a_cur.data(), a_cur.ld(),
                                static_cast<long long>(ne * a_cur.ld()), T(1), dot_dvv_spin, ne,
                                static_cast<long long>(R2 * ne), B_c);

  DeviceMatrixView<T> ds = make_device_arena_matrix<T>(arena, B_c * ne, N_reg);
  reg_folded_ds_kernel<T><<<static_cast<unsigned int>((B_c * R2 * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      B_c, ne, N_reg, d_reg, d_spins, V_flat.data(), dV_flat.data(), beta_spin, dot_dvv_spin, ds.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, d_g, R2, T(1), beta_spin,
                                ne, static_cast<long long>(R2 * ne), w_g, d_g, static_cast<long long>(R2 * d_g), T(1),
                                dg_cur_inout.data(), dg_cur_inout.ld(), static_cast<long long>(ne * dg_cur_inout.ld()),
                                B_c);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, d_a, R2, T(1), beta_spin,
                                ne, static_cast<long long>(R2 * ne), w_a, d_a, static_cast<long long>(R2 * d_a), T(1),
                                da_cur_inout.data(), da_cur_inout.ld(), static_cast<long long>(ne * da_cur_inout.ld()),
                                B_c);
  blas::gemm<T>(ctx, ds, U_gq, dg_cur_inout, T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  blas::gemm<T>(ctx, ds, U_aq, da_cur_inout, T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
}

// -----------------------------------------------------------------------------
// 3b. Register Jastrow Forward-Laplacian Jet (Folded `k_reg` + Register-Tiled `v_sp`!)
// -----------------------------------------------------------------------------

/// Max shift `m_reg [B_c, 2, N_reg]` and spin counts `n_sig [B_c, 2]` directly from folded `s_val [bn, N_reg]`.
template <typename T>
__global__ void reg_jet_max_shift_folded_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t N_reg,
                                                const T* __restrict__ d_spins,
                                                const T* __restrict__ s_val,
                                                T* __restrict__ m_reg_out,
                                                int* __restrict__ n_sig_out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * 2 * N_reg)
    return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t rem = warp_id / N_reg;
  const std::size_t sigma = rem % 2;
  const std::size_t b = rem / 2;

  int n_sig = 0;
  T max_s = fir_math::neg_inf_t<T>();
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;
    if (si != sigma)
      continue;
    ++n_sig;
    const T sc = ldg_val(s_val + (b * ne + i) * N_reg + r);
    if (sc > max_s)
      max_s = sc;
  }
  n_sig = fir_math::warp_sum<int>(n_sig);
  max_s = fir_math::warp_max<T>(max_s);
  if (lane == 0) {
    m_reg_out[warp_id] = (n_sig > 0) ? max_s : T(0);
    if (r == 0)
      n_sig_out[b * 2 + sigma] = n_sig;
  }
}

/// Per-electron `w_tilde [bn, N_reg]`, `lap_w [bn, N_reg]`, and `dw_tilde [S_tot, 3, N_reg]`
/// directly from folded `s_sp` (`C = N_reg`): 1 thread per `(bi, r)`, ZERO dot products,
/// ZERO warp reductions, 100% coalesced across `r = 0..N_reg-1`, native `T`!
template <typename T>
__global__ void reg_jet_per_elec_weights_folded_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t N_reg,
                                                       const std::size_t* __restrict__ ee_row_ptr,
                                                       const T* __restrict__ d_spins,
                                                       const T* __restrict__ s_val,
                                                       const T* __restrict__ s_lap,
                                                       const T* __restrict__ s_jac,
                                                       const T* __restrict__ m_reg,
                                                       T* __restrict__ w_tilde_out,
                                                       T* __restrict__ lap_w_out,
                                                       T* __restrict__ dw_tilde_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t bn = B_c * ne;
  if (idx >= bn * N_reg)
    return;

  const std::size_t r = idx % N_reg;
  const std::size_t bi = idx / N_reg;
  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t sigma = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;

  const T m = ldg_val(m_reg + (b * 2 + sigma) * N_reg + r);
  const T wt = fir_math::exp_t(ldg_val(s_val + idx) - m);
  const T lap_s = ldg_val(s_lap + idx);

  const std::size_t p0 = ee_row_ptr[bi];
  const std::size_t p1 = ee_row_ptr[bi + 1];
  const std::size_t deg = p1 - p0;

  T gn2_s = T(0);
  for (std::size_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::size_t slot = (u_idx == 0) ? bi : (bn + p0 + u_idx - 1);
    const std::size_t s3 = slot * 3;
    const T ds0 = ldg_val(s_jac + (s3 + 0) * N_reg + r);
    const T ds1 = ldg_val(s_jac + (s3 + 1) * N_reg + r);
    const T ds2 = ldg_val(s_jac + (s3 + 2) * N_reg + r);
    gn2_s = fir_math::fma_t(ds0, ds0, fir_math::fma_t(ds1, ds1, fir_math::fma_t(ds2, ds2, gn2_s)));
    dw_tilde_out[(s3 + 0) * N_reg + r] = wt * ds0;
    dw_tilde_out[(s3 + 1) * N_reg + r] = wt * ds1;
    dw_tilde_out[(s3 + 2) * N_reg + r] = wt * ds2;
  }
  w_tilde_out[idx] = wt;
  lap_w_out[idx] = wt * (lap_s + gn2_s);
}

/// Compute `inv_Z [B_c, 2, N_reg]` and `Z_lap [B_c, 2, N_reg]` (1 warp per `(b, sigma, r)`).
template <typename T>
__global__ void reg_jet_invZ_Zlap_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t N_reg,
                                         const T* __restrict__ d_spins,
                                         const int* __restrict__ n_sig_in,
                                         const T* __restrict__ w_tilde,
                                         const T* __restrict__ lap_w,
                                         T* __restrict__ inv_Z_out,
                                         T* __restrict__ Z_lap_out) {
  const std::size_t warp_id = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= B_c * 2 * N_reg)
    return;

  const std::size_t r = warp_id % N_reg;
  const std::size_t rem = warp_id / N_reg;
  const std::size_t sigma = rem % 2;
  const std::size_t b = rem / 2;

  if (n_sig_in[b * 2 + sigma] == 0) {
    if (lane == 0) {
      inv_Z_out[warp_id] = T(0);
      Z_lap_out[warp_id] = T(0);
    }
    return;
  }

  T Zv = T(0), Zl = T(0);
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t si = (ldg_val(d_spins + i) > T(0)) ? 0 : 1;
    if (si != sigma)
      continue;
    const std::size_t bi = b * ne + i;
    Zv += ldg_val(w_tilde + bi * N_reg + r);
    Zl += ldg_val(lap_w + bi * N_reg + r);
  }
  Zv = fir_math::warp_sum<T>(Zv);
  Zl = fir_math::warp_sum<T>(Zl);
  if (lane == 0) {
    inv_Z_out[warp_id] = T(1) / Zv;
    Z_lap_out[warp_id] = Zl;
  }
}

/// Add 1e `v_g_5p.{val,lap}` into `[bn, D_reg]` `v_val` and `v_lap` (coalesced).
template <typename T>
__global__ void reg_add_vg_to_vl_kernel(std::size_t B_c,
                                        std::size_t ne,
                                        std::size_t D_reg,
                                        ConstDeviceJetView<T> v_g_5p,
                                        T* __restrict__ v_val,
                                        T* __restrict__ v_lap) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * D_reg)
    return;
  const std::size_t col = idx % D_reg;
  const std::size_t bi = idx / D_reg;
  const std::size_t b = bi / ne;
  const std::size_t ic = (bi % ne) * D_reg + col;
  v_val[idx] += v_g_5p.val_ptr(b)[ic];
  v_lap[idx] += v_g_5p.lap_ptr(b)[ic];
}

/// 1e-only value + Laplacian numerator (`ZERO` neighbor loop — loops strictly over `i = 0..ne-1`!).
/// Writes complete `V_jet.val` and the 1e part of `N_lap` (`lap_w * v_val + wt * v_lap + 2 * dw_self * v_g_grad`).
template <typename T>
__global__ void reg_jet_val_and_nlap_1e_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t N_reg,
                                               std::size_t d_reg,
                                               const T* __restrict__ d_spins,
                                               const int* __restrict__ n_sig_in,
                                               const T* __restrict__ inv_Z_in,
                                               const T* __restrict__ w_tilde,
                                               const T* __restrict__ lap_w,
                                               const T* __restrict__ dw_tilde,
                                               const T* __restrict__ v_val,
                                               const T* __restrict__ v_lap,
                                               ConstDeviceJetView<T> v_g_5p,
                                               T* __restrict__ N_lap_out,
                                               DeviceJetView<T> V_jet) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * D_reg)
    return;

  const std::size_t col = idx % D_reg;
  const std::size_t b = idx / D_reg;
  const std::size_t r = col / d_reg;
  const std::size_t D_pool = 2 * D_reg;

  const int n0 = n_sig_in[b * 2 + 0];
  const int n1 = n_sig_in[b * 2 + 1];
  const T* vg_g0 = v_g_5p.grad_ptr(b, 0);
  const T* vg_g1 = v_g_5p.grad_ptr(b, 1);
  const T* vg_g2 = v_g_5p.grad_ptr(b, 2);

  T nv0 = T(0), nl0 = T(0), nv1 = T(0), nl1 = T(0);
  for (std::size_t i = 0; i < ne; ++i) {
    const bool is_up = (ldg_val(d_spins + i) > T(0));
    const std::size_t bi = b * ne + i;
    const T wt = ldg_val(w_tilde + bi * N_reg + r);
    const T lw = ldg_val(lap_w + bi * N_reg + r);
    const T vv = ldg_val(v_val + bi * D_reg + col);
    const T vl = ldg_val(v_lap + bi * D_reg + col);
    const std::size_t s3 = bi * 3;
    const std::size_t ic = i * D_reg + col;
    const T c0 = ldg_val(dw_tilde + (s3 + 0) * N_reg + r) * ldg_val(vg_g0 + ic);
    const T c1 = ldg_val(dw_tilde + (s3 + 1) * N_reg + r) * ldg_val(vg_g1 + ic);
    const T c2 = ldg_val(dw_tilde + (s3 + 2) * N_reg + r) * ldg_val(vg_g2 + ic);

    const T nv_i = wt * vv;
    const T nl_i = fir_math::fma_t(T(2), c0 + c1 + c2, fir_math::fma_t(lw, vv, wt * vl));
    if (is_up) {
      nv0 += nv_i;
      nl0 += nl_i;
    } else {
      nv1 += nv_i;
      nl1 += nl_i;
    }
  }

  T* Vv = V_jet.val_ptr(b);
  T* Nl = N_lap_out + b * D_pool;
  const T inv_Z0 = (n0 > 0) ? inv_Z_in[(b * 2 + 0) * N_reg + r] : T(0);
  const T inv_Z1 = (n1 > 0) ? inv_Z_in[(b * 2 + 1) * N_reg + r] : T(0);
  Vv[col] = (n0 > 0) ? (nv0 * inv_Z0) : T(0);
  Nl[col] = (n0 > 0) ? nl0 : T(0);
  Vv[D_reg + col] = (n1 > 0) ? (nv1 * inv_Z1) : T(0);
  Nl[D_reg + col] = (n1 > 0) ? nl1 : T(0);
}

/// Zero-`v_sp` sparse Laplacian cross-term over `a_sparse.jac [S_tot, 3, d_a]`:
/// `A_lap_cross[b, sigma, r, k] = 2 * sum_{i in S_sigma} sum_{u in {i} U N_i} sum_{g=0..2} dw[u, g, r] * a_jac[u, g,
/// k]`. Splits `sigma = blockIdx.z` so each block holds only `RT` accumulators (NOT `2*RT`), allowing `RT = 16` in 1
/// SINGLE 1.0x pass over `a_sparse.jac` with 0 spills and <= 2 KB SMEM!
template <typename T, int RT>
__global__ void reg_jet_alap_cross_csr_kernel(std::size_t B_c,
                                              std::uint32_t ne,
                                              std::uint32_t N_reg,
                                              std::uint32_t d_a,
                                              std::uint32_t r0,
                                              std::uint32_t group_sz,
                                              const std::size_t* __restrict__ ee_row_ptr,
                                              const T* __restrict__ d_spins,
                                              const T* __restrict__ dw_tilde,
                                              const T* __restrict__ a_jac,
                                              T* __restrict__ A_lap_cross_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const std::uint32_t chunk_id = static_cast<std::uint32_t>(blockIdx.y);
  const std::uint32_t n_chunks = static_cast<std::uint32_t>(gridDim.y);
  const std::uint32_t sigma = static_cast<std::uint32_t>(blockIdx.z);

  const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
  const std::uint32_t n_workers = 256u / group_sz;
  const std::uint32_t w_id = tid / group_sz;
  const std::uint32_t lane_k = tid % group_sz;
  const std::size_t bn = B_c * static_cast<std::size_t>(ne);

  extern __shared__ unsigned char smem_raw[];
  T* s_red = reinterpret_cast<T*>(smem_raw);  // [n_workers, d_a] when `n_workers > 1`

  const std::uint32_t i_start = chunk_id * n_workers + w_id;
  const std::uint32_t i_stride = n_chunks * n_workers;

  for (std::uint32_t k_base = 0; k_base < d_a; k_base += group_sz) {
    const std::uint32_t k = k_base + lane_k;
    const bool active = (k < d_a);
    T acc[RT];
#pragma unroll
    for (int rl = 0; rl < RT; ++rl) {
      acc[rl] = T(0);
    }

    if (active) {
      for (std::uint32_t i = i_start; i < ne; i += i_stride) {
        const std::uint32_t spin_i = (ldg_val(d_spins + i) > T(0)) ? 0u : 1u;
        if (spin_i != sigma)
          continue;
        const std::size_t bi = b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(i);
        const std::size_t p0 = ee_row_ptr[bi];
        const std::size_t p1 = ee_row_ptr[bi + 1];
        const std::uint32_t deg = static_cast<std::uint32_t>(p1 - p0);
        for (std::uint32_t u_idx = 0; u_idx <= deg; ++u_idx) {
          const std::size_t slot = (u_idx == 0u) ? bi : (bn + p0 + static_cast<std::size_t>(u_idx - 1u));
          const std::size_t s3 = slot * 3;
          const T aj0 = ldg_val(a_jac + (s3 + 0) * d_a + k);
          const T aj1 = ldg_val(a_jac + (s3 + 1) * d_a + k);
          const T aj2 = ldg_val(a_jac + (s3 + 2) * d_a + k);
          const T* dw0_p = dw_tilde + (s3 + 0) * N_reg + r0;
          const T* dw1_p = dw_tilde + (s3 + 1) * N_reg + r0;
          const T* dw2_p = dw_tilde + (s3 + 2) * N_reg + r0;
#pragma unroll
          for (int rl = 0; rl < RT; ++rl) {
            acc[rl] = fir_math::fma_t(
                ldg_val(dw0_p + rl), aj0,
                fir_math::fma_t(ldg_val(dw1_p + rl), aj1, fir_math::fma_t(ldg_val(dw2_p + rl), aj2, acc[rl])));
          }
        }
      }
    }

#pragma unroll
    for (int rl = 0; rl < RT; ++rl) {
      T val = acc[rl];
      if (n_workers > 1u) {
        if (active) {
          s_red[w_id * d_a + k] = val;
        }
        __syncthreads();
        if (w_id == 0u && active) {
          val = T(0);
          for (std::uint32_t w = 0; w < n_workers; ++w) {
            val += s_red[w * d_a + k];
          }
        }
        __syncthreads();
      }
      if (w_id == 0u && active) {
        const std::size_t r = static_cast<std::size_t>(r0) + static_cast<std::size_t>(rl);
        const std::size_t off = ((b * 2 + static_cast<std::size_t>(sigma)) * N_reg + r) * d_a + k;
        if (n_chunks == 1u) {
          A_lap_cross_inout[off] = T(2) * val;
        } else if (val != T(0)) {
          fir_math::atomic_add_t<T>(&A_lap_cross_inout[off], T(2) * val);
        }
      }
    }
  }
}

/// Zero-`v_sp` reverse-CSR gather directly over `a_sparse.jac [S_tot, 3, d_a]`:
/// `dA_jac[rl, ((b*D + ec)*2 + sigma), k] = inv_Z[b, sigma, r0+rl] * sum_{i in S_sigma} w_tilde[b, i, r0+rl] *
/// a_jac[slot(i, e), gamma, k]`. Splits `sigma = blockIdx.y` so each warp uniformly skips opposite-spin `i` BEFORE
/// reading `a_jac`
/// -> 1.0x total `a_jac` reads across `sigma=0,1` and only `RT` accumulators/thread (`RT = 16` fits in registers)!
template <typename T, int RT>
__global__ void reg_jet_rev_csr_dA_jac_kernel(std::size_t B_c,
                                              std::uint32_t ne,
                                              std::uint32_t N_reg,
                                              std::uint32_t d_a,
                                              std::uint32_t r0,
                                              const std::size_t* __restrict__ ee_row_ptr,
                                              const int* __restrict__ ee_col_idx,
                                              const std::size_t* __restrict__ ee_rev_edge,
                                              const T* __restrict__ d_spins,
                                              const int* __restrict__ n_sig_in,
                                              const T* __restrict__ inv_Z_in,
                                              const T* __restrict__ w_tilde,
                                              const T* __restrict__ a_jac,
                                              T* __restrict__ dA_jac_out) {
  const std::size_t bn = B_c * static_cast<std::size_t>(ne);
  const std::size_t total_beg = bn * 3;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_beg * d_a)
    return;

  const std::uint32_t sigma = static_cast<std::uint32_t>(blockIdx.y);
  const std::uint32_t k = static_cast<std::uint32_t>(idx % d_a);
  const std::size_t beg = idx / d_a;
  const std::uint32_t gamma = static_cast<std::uint32_t>(beg % 3);
  const std::size_t be = beg / 3;
  const std::size_t b = be / ne;
  const std::uint32_t e = static_cast<std::uint32_t>(be % ne);

  const std::size_t rows_M = total_beg * 2;
  const std::size_t row_s = beg * 2 + static_cast<std::size_t>(sigma);
  const std::size_t bs = b * 2 + static_cast<std::size_t>(sigma);
  if (n_sig_in[bs] == 0) {
#pragma unroll
    for (int rl = 0; rl < RT; ++rl) {
      dA_jac_out[static_cast<std::size_t>(rl) * (rows_M * d_a) + row_s * d_a + k] = T(0);
    }
    return;
  }

  const std::size_t p0 = ee_row_ptr[be];
  const std::size_t p1 = ee_row_ptr[be + 1];
  const std::uint32_t deg = static_cast<std::uint32_t>(p1 - p0);

  T acc[RT];
#pragma unroll
  for (int rl = 0; rl < RT; ++rl) {
    acc[rl] = T(0);
  }

  for (std::uint32_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::uint32_t i = (u_idx == 0u) ? e : static_cast<std::uint32_t>(ee_col_idx[p0 + u_idx - 1u]);
    const std::uint32_t spin_i = (ldg_val(d_spins + i) > T(0)) ? 0u : 1u;
    if (spin_i != sigma)
      continue;
    const std::size_t bi = b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(i);
    const std::size_t slot = (u_idx == 0u) ? be : (bn + ee_rev_edge[p0 + u_idx - 1u]);
    const T aj = ldg_val(a_jac + (slot * 3 + gamma) * d_a + k);
    const T* wt_p = w_tilde + bi * N_reg + r0;
#pragma unroll
    for (int rl = 0; rl < RT; ++rl) {
      acc[rl] = fir_math::fma_t(ldg_val(wt_p + rl), aj, acc[rl]);
    }
  }

  const T* iz_p = inv_Z_in + bs * N_reg + r0;
#pragma unroll
  for (int rl = 0; rl < RT; ++rl) {
    dA_jac_out[static_cast<std::size_t>(rl) * (rows_M * d_a) + row_s * d_a + k] = ldg_val(iz_p + rl) * acc[rl];
  }
}

/// Fused reverse-CSR 1e + projected `dN_a` -> final `V_jet.grad` AND `gZ_buf` on register tile `[r0, r0 + rt)`!
/// Reads ONLY L2-resident `v_val [bn, D_reg]` in the neighbor loop (ZERO `v_jac` loads -> 4x fewer HBM reads!),
/// adds self `wt * v_g_grad` and cuBLAS-projected `dN_a`, subtracts `gZ * V_val`, and writes `V_jet.grad` + `gZ_out`.
template <typename T>
__global__ void reg_jet_rev_csr_grad_1e_fuse_kernel(std::size_t B_c,
                                                    std::uint32_t ne,
                                                    std::uint32_t N_reg,
                                                    std::uint32_t d_reg,
                                                    std::uint32_t r0,
                                                    std::uint32_t C_tile,
                                                    const std::size_t* __restrict__ ee_row_ptr,
                                                    const int* __restrict__ ee_col_idx,
                                                    const std::size_t* __restrict__ ee_rev_edge,
                                                    const T* __restrict__ d_spins,
                                                    const int* __restrict__ n_sig_in,
                                                    const T* __restrict__ inv_Z_in,
                                                    const T* __restrict__ w_tilde,
                                                    const T* __restrict__ dw_tilde,
                                                    const T* __restrict__ v_val,
                                                    ConstDeviceJetView<T> v_g_5p,
                                                    const T* __restrict__ dN_a,
                                                    T* __restrict__ gZ_out,
                                                    DeviceJetView<T> V_jet) {
  const std::size_t bn = B_c * static_cast<std::size_t>(ne);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bn * C_tile)
    return;

  const std::size_t be = idx / C_tile;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % C_tile);
  const std::size_t b = be / ne;
  const std::uint32_t e = static_cast<std::uint32_t>(be % ne);
  const std::uint32_t r_loc = col / d_reg;
  const std::uint32_t c = col % d_reg;
  const std::uint32_t r = r0 + r_loc;
  const std::uint32_t D_reg = N_reg * d_reg;
  const std::uint32_t gcol0 = r0 * d_reg + col;
  const std::uint32_t gcol1 = D_reg + gcol0;

  const int n0 = n_sig_in[b * 2 + 0];
  const int n1 = n_sig_in[b * 2 + 1];
  const std::size_t bsr0 = (b * 2 + 0) * N_reg + r;
  const std::size_t bsr1 = (b * 2 + 1) * N_reg + r;
  const T inv_Z0 = (n0 > 0) ? inv_Z_in[bsr0] : T(0);
  const T inv_Z1 = (n1 > 0) ? inv_Z_in[bsr1] : T(0);

  const std::size_t p0 = ee_row_ptr[be];
  const std::size_t p1 = ee_row_ptr[be + 1];
  const std::uint32_t deg = static_cast<std::uint32_t>(p1 - p0);

  T dN0_0 = T(0), dN0_1 = T(0), dN0_2 = T(0);
  T dN1_0 = T(0), dN1_1 = T(0), dN1_2 = T(0);
  T dZ0_0 = T(0), dZ0_1 = T(0), dZ0_2 = T(0);
  T dZ1_0 = T(0), dZ1_1 = T(0), dZ1_2 = T(0);

  for (std::uint32_t u_idx = 0; u_idx <= deg; ++u_idx) {
    const std::uint32_t i = (u_idx == 0u) ? e : static_cast<std::uint32_t>(ee_col_idx[p0 + u_idx - 1u]);
    const bool is_up = (ldg_val(d_spins + i) > T(0));
    const std::size_t bi = b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(i);
    const std::size_t slot = (u_idx == 0u) ? be : (bn + ee_rev_edge[p0 + u_idx - 1u]);
    const T vv = ldg_val(v_val + bi * D_reg + gcol0);
    const std::size_t s3 = slot * 3;
    const T dw0 = ldg_val(dw_tilde + (s3 + 0) * N_reg + r);
    const T dw1 = ldg_val(dw_tilde + (s3 + 1) * N_reg + r);
    const T dw2 = ldg_val(dw_tilde + (s3 + 2) * N_reg + r);

    if (is_up) {
      dZ0_0 += dw0;
      dZ0_1 += dw1;
      dZ0_2 += dw2;
      dN0_0 = fir_math::fma_t(dw0, vv, dN0_0);
      dN0_1 = fir_math::fma_t(dw1, vv, dN0_1);
      dN0_2 = fir_math::fma_t(dw2, vv, dN0_2);
    } else {
      dZ1_0 += dw0;
      dZ1_1 += dw1;
      dZ1_2 += dw2;
      dN1_0 = fir_math::fma_t(dw0, vv, dN1_0);
      dN1_1 = fir_math::fma_t(dw1, vv, dN1_1);
      dN1_2 = fir_math::fma_t(dw2, vv, dN1_2);
    }
  }

  // Add self-only 1e `wt[be, r] * v_g_grad[b, e, 0..2, gcol0]`
  const T wt_self = ldg_val(w_tilde + be * N_reg + r);
  const std::size_t ec_off = static_cast<std::size_t>(e) * D_reg + gcol0;
  const T vg0 = ldg_val(v_g_5p.grad_ptr(b, 0) + ec_off);
  const T vg1 = ldg_val(v_g_5p.grad_ptr(b, 1) + ec_off);
  const T vg2 = ldg_val(v_g_5p.grad_ptr(b, 2) + ec_off);
  if (ldg_val(d_spins + e) > T(0)) {
    dN0_0 = fir_math::fma_t(wt_self, vg0, dN0_0);
    dN0_1 = fir_math::fma_t(wt_self, vg1, dN0_1);
    dN0_2 = fir_math::fma_t(wt_self, vg2, dN0_2);
  } else {
    dN1_0 = fir_math::fma_t(wt_self, vg0, dN1_0);
    dN1_1 = fir_math::fma_t(wt_self, vg1, dN1_1);
    dN1_2 = fir_math::fma_t(wt_self, vg2, dN1_2);
  }

  const T gZ0_0 = (n0 > 0) ? (dZ0_0 * inv_Z0) : T(0);
  const T gZ0_1 = (n0 > 0) ? (dZ0_1 * inv_Z0) : T(0);
  const T gZ0_2 = (n0 > 0) ? (dZ0_2 * inv_Z0) : T(0);
  const T gZ1_0 = (n1 > 0) ? (dZ1_0 * inv_Z1) : T(0);
  const T gZ1_1 = (n1 > 0) ? (dZ1_1 * inv_Z1) : T(0);
  const T gZ1_2 = (n1 > 0) ? (dZ1_2 * inv_Z1) : T(0);

  const std::uint32_t D = 3u * ne;
  const std::uint32_t ec0 = 3u * e;
  if (c == 0u) {
    gZ_out[bsr0 * D + ec0 + 0u] = gZ0_0;
    gZ_out[bsr0 * D + ec0 + 1u] = gZ0_1;
    gZ_out[bsr0 * D + ec0 + 2u] = gZ0_2;
    gZ_out[bsr1 * D + ec0 + 0u] = gZ1_0;
    gZ_out[bsr1 * D + ec0 + 1u] = gZ1_1;
    gZ_out[bsr1 * D + ec0 + 2u] = gZ1_2;
  }

  const T* Vv_b = V_jet.val_ptr(b);
  const T Vv0 = (n0 > 0) ? ldg_val(Vv_b + gcol0) : T(0);
  const T Vv1 = (n1 > 0) ? ldg_val(Vv_b + gcol1) : T(0);
  const std::size_t beg0 = be * 3;

  V_jet.grad_ptr(b, ec0 + 0u)[gcol0] =
      (n0 > 0) ? (fir_math::fma_t(dN0_0, inv_Z0, ldg_val(dN_a + ((beg0 + 0) * 2 + 0) * C_tile + col)) - gZ0_0 * Vv0)
               : T(0);
  V_jet.grad_ptr(b, ec0 + 1u)[gcol0] =
      (n0 > 0) ? (fir_math::fma_t(dN0_1, inv_Z0, ldg_val(dN_a + ((beg0 + 1) * 2 + 0) * C_tile + col)) - gZ0_1 * Vv0)
               : T(0);
  V_jet.grad_ptr(b, ec0 + 2u)[gcol0] =
      (n0 > 0) ? (fir_math::fma_t(dN0_2, inv_Z0, ldg_val(dN_a + ((beg0 + 2) * 2 + 0) * C_tile + col)) - gZ0_2 * Vv0)
               : T(0);
  V_jet.grad_ptr(b, ec0 + 0u)[gcol1] =
      (n1 > 0) ? (fir_math::fma_t(dN1_0, inv_Z1, ldg_val(dN_a + ((beg0 + 0) * 2 + 1) * C_tile + col)) - gZ1_0 * Vv1)
               : T(0);
  V_jet.grad_ptr(b, ec0 + 1u)[gcol1] =
      (n1 > 0) ? (fir_math::fma_t(dN1_1, inv_Z1, ldg_val(dN_a + ((beg0 + 1) * 2 + 1) * C_tile + col)) - gZ1_1 * Vv1)
               : T(0);
  V_jet.grad_ptr(b, ec0 + 2u)[gcol1] =
      (n1 > 0) ? (fir_math::fma_t(dN1_2, inv_Z1, ldg_val(dN_a + ((beg0 + 2) * 2 + 1) * C_tile + col)) - gZ1_2 * Vv1)
               : T(0);
}

/// Tiled `v_jac_tile [3 * S_tot, C_tile]` sparse Laplacian cross-term on register tile `[r0, r0 + rt)`.
/// Adds `2 * sum_{i in S_sigma} sum_{u in {i} U N_i} sum_{g=0..2} dw[u, g, r] * v_jac_tile[u, g, col]`
/// directly into `N_lap_inout` (already holding the 1e part from `reg_jet_val_and_nlap_1e_kernel`).
template <typename T>
__global__ void reg_jet_nlap_vjac_tile_kernel(std::size_t B_c,
                                              std::uint32_t ne,
                                              std::uint32_t N_reg,
                                              std::uint32_t d_reg,
                                              std::uint32_t r0,
                                              std::uint32_t C_tile,
                                              std::uint32_t group_sz,
                                              const std::size_t* __restrict__ ee_row_ptr,
                                              const T* __restrict__ d_spins,
                                              const T* __restrict__ dw_tilde,
                                              const T* __restrict__ v_jac_tile,
                                              T* __restrict__ N_lap_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const std::uint32_t chunk_id = static_cast<std::uint32_t>(blockIdx.y);
  const std::uint32_t n_chunks = static_cast<std::uint32_t>(gridDim.y);

  const std::uint32_t tid = static_cast<std::uint32_t>(threadIdx.x);
  const std::uint32_t n_workers = 256u / group_sz;
  const std::uint32_t w_id = tid / group_sz;
  const std::uint32_t lane_c = tid % group_sz;
  const std::size_t bn = B_c * static_cast<std::size_t>(ne);
  const std::size_t D_reg = static_cast<std::size_t>(N_reg) * d_reg;
  const std::size_t D_pool = 2 * D_reg;

  extern __shared__ unsigned char smem_raw[];
  T* s_red = reinterpret_cast<T*>(smem_raw);  // [n_workers, 2, group_sz] when `n_workers > 1`

  const std::uint32_t i_start = chunk_id * n_workers + w_id;
  const std::uint32_t i_stride = n_chunks * n_workers;

  for (std::uint32_t c_base = 0u; c_base < C_tile; c_base += group_sz) {
    const std::uint32_t col = c_base + lane_c;
    const bool active = (col < C_tile);
    const std::uint32_t r = r0 + (active ? (col / d_reg) : 0u);
    T acc0 = T(0);
    T acc1 = T(0);

    if (active) {
      for (std::uint32_t i = i_start; i < ne; i += i_stride) {
        const bool is_up = (ldg_val(d_spins + i) > T(0));
        const std::size_t bi = b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(i);
        const std::size_t p0 = ee_row_ptr[bi];
        const std::size_t p1 = ee_row_ptr[bi + 1];
        const std::uint32_t deg = static_cast<std::uint32_t>(p1 - p0);
        for (std::uint32_t u_idx = 0u; u_idx <= deg; ++u_idx) {
          const std::size_t slot = (u_idx == 0u) ? bi : (bn + p0 + static_cast<std::size_t>(u_idx - 1u));
          const std::size_t s3 = slot * 3;
          const T dw0 = ldg_val(dw_tilde + (s3 + 0) * N_reg + r);
          const T dw1 = ldg_val(dw_tilde + (s3 + 1) * N_reg + r);
          const T dw2 = ldg_val(dw_tilde + (s3 + 2) * N_reg + r);
          const T vj0 = ldg_val(v_jac_tile + (s3 + 0) * C_tile + col);
          const T vj1 = ldg_val(v_jac_tile + (s3 + 1) * C_tile + col);
          const T vj2 = ldg_val(v_jac_tile + (s3 + 2) * C_tile + col);
          const T dot = fir_math::fma_t(dw0, vj0, fir_math::fma_t(dw1, vj1, dw2 * vj2));
          if (is_up) {
            acc0 += dot;
          } else {
            acc1 += dot;
          }
        }
      }
    }

    if (n_workers > 1u) {
      if (active) {
        s_red[(w_id * 2u + 0u) * group_sz + lane_c] = acc0;
        s_red[(w_id * 2u + 1u) * group_sz + lane_c] = acc1;
      }
      __syncthreads();
      if (w_id == 0u && active) {
        acc0 = T(0);
        acc1 = T(0);
        for (std::uint32_t w = 0u; w < n_workers; ++w) {
          acc0 += s_red[(w * 2u + 0u) * group_sz + lane_c];
          acc1 += s_red[(w * 2u + 1u) * group_sz + lane_c];
        }
      }
      __syncthreads();
    }

    if (w_id == 0u && active) {
      const std::size_t gcol0 = static_cast<std::size_t>(r0) * d_reg + col;
      const std::size_t off0 = b * D_pool + gcol0;
      const std::size_t off1 = b * D_pool + D_reg + gcol0;
      if (n_chunks == 1u) {
        N_lap_inout[off0] = fir_math::fma_t(T(2), acc0, N_lap_inout[off0]);
        N_lap_inout[off1] = fir_math::fma_t(T(2), acc1, N_lap_inout[off1]);
      } else {
        if (acc0 != T(0))
          fir_math::atomic_add_t<T>(&N_lap_inout[off0], T(2) * acc0);
        if (acc1 != T(0))
          fir_math::atomic_add_t<T>(&N_lap_inout[off1], T(2) * acc1);
      }
    }
  }
}

/// Tiled `v_jac_tile [3 * S_tot, C_tile]` reverse-CSR gradient + `gZ_buf` on register tile `[r0, r0 + rt)`.
/// Eliminates M1's `add_5p_to_sparse_jet` HBM pass by adding self-only `wt_self * v_g_5p.grad` in registers!
template <typename T>
__global__ void reg_jet_rev_csr_grad_vjac_tile_kernel(std::size_t B_c,
                                                      std::uint32_t ne,
                                                      std::uint32_t N_reg,
                                                      std::uint32_t d_reg,
                                                      std::uint32_t r0,
                                                      std::uint32_t C_tile,
                                                      const std::size_t* __restrict__ ee_row_ptr,
                                                      const int* __restrict__ ee_col_idx,
                                                      const std::size_t* __restrict__ ee_rev_edge,
                                                      const T* __restrict__ d_spins,
                                                      const int* __restrict__ n_sig_in,
                                                      const T* __restrict__ inv_Z_in,
                                                      const T* __restrict__ w_tilde,
                                                      const T* __restrict__ dw_tilde,
                                                      const T* __restrict__ v_val,
                                                      ConstDeviceJetView<T> v_g_5p,
                                                      const T* __restrict__ v_jac_tile,
                                                      T* __restrict__ gZ_out,
                                                      DeviceJetView<T> V_jet) {
  const std::size_t bn = B_c * static_cast<std::size_t>(ne);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= bn * C_tile)
    return;

  const std::size_t be = idx / C_tile;
  const std::uint32_t col = static_cast<std::uint32_t>(idx % C_tile);
  const std::size_t b = be / ne;
  const std::uint32_t e = static_cast<std::uint32_t>(be % ne);
  const std::uint32_t r_loc = col / d_reg;
  const std::uint32_t c = col % d_reg;
  const std::uint32_t r = r0 + r_loc;
  const std::uint32_t D_reg = N_reg * d_reg;
  const std::uint32_t gcol0 = r0 * d_reg + col;
  const std::uint32_t gcol1 = D_reg + gcol0;

  const int n0 = n_sig_in[b * 2 + 0];
  const int n1 = n_sig_in[b * 2 + 1];
  const std::size_t bsr0 = (b * 2 + 0) * N_reg + r;
  const std::size_t bsr1 = (b * 2 + 1) * N_reg + r;
  const T inv_Z0 = (n0 > 0) ? inv_Z_in[bsr0] : T(0);
  const T inv_Z1 = (n1 > 0) ? inv_Z_in[bsr1] : T(0);

  const std::size_t p0 = ee_row_ptr[be];
  const std::size_t p1 = ee_row_ptr[be + 1];
  const std::uint32_t deg = static_cast<std::uint32_t>(p1 - p0);

  T dN0_0 = T(0), dN0_1 = T(0), dN0_2 = T(0);
  T dN1_0 = T(0), dN1_1 = T(0), dN1_2 = T(0);
  T dZ0_0 = T(0), dZ0_1 = T(0), dZ0_2 = T(0);
  T dZ1_0 = T(0), dZ1_1 = T(0), dZ1_2 = T(0);

  for (std::uint32_t u_idx = 0u; u_idx <= deg; ++u_idx) {
    const std::uint32_t i = (u_idx == 0u) ? e : static_cast<std::uint32_t>(ee_col_idx[p0 + u_idx - 1u]);
    const bool is_up = (ldg_val(d_spins + i) > T(0));
    const std::size_t bi = b * static_cast<std::size_t>(ne) + static_cast<std::size_t>(i);
    const std::size_t slot = (u_idx == 0u) ? be : (bn + ee_rev_edge[p0 + u_idx - 1u]);
    const T wt = ldg_val(w_tilde + bi * N_reg + r);
    const T vv = ldg_val(v_val + bi * D_reg + gcol0);
    const std::size_t s3 = slot * 3;
    const T dw0 = ldg_val(dw_tilde + (s3 + 0) * N_reg + r);
    const T dw1 = ldg_val(dw_tilde + (s3 + 1) * N_reg + r);
    const T dw2 = ldg_val(dw_tilde + (s3 + 2) * N_reg + r);
    const T vj0 = ldg_val(v_jac_tile + (s3 + 0) * C_tile + col);
    const T vj1 = ldg_val(v_jac_tile + (s3 + 1) * C_tile + col);
    const T vj2 = ldg_val(v_jac_tile + (s3 + 2) * C_tile + col);
    const T t0 = fir_math::fma_t(dw0, vv, wt * vj0);
    const T t1 = fir_math::fma_t(dw1, vv, wt * vj1);
    const T t2 = fir_math::fma_t(dw2, vv, wt * vj2);

    if (is_up) {
      dZ0_0 += dw0;
      dZ0_1 += dw1;
      dZ0_2 += dw2;
      dN0_0 += t0;
      dN0_1 += t1;
      dN0_2 += t2;
    } else {
      dZ1_0 += dw0;
      dZ1_1 += dw1;
      dZ1_2 += dw2;
      dN1_0 += t0;
      dN1_1 += t1;
      dN1_2 += t2;
    }
  }

  // Add self-only 1e `wt[be, r] * v_g_grad[b, e, 0..2, gcol0]`
  const T wt_self = ldg_val(w_tilde + be * N_reg + r);
  const std::size_t ec_off = static_cast<std::size_t>(e) * D_reg + gcol0;
  const T vg0 = ldg_val(v_g_5p.grad_ptr(b, 0) + ec_off);
  const T vg1 = ldg_val(v_g_5p.grad_ptr(b, 1) + ec_off);
  const T vg2 = ldg_val(v_g_5p.grad_ptr(b, 2) + ec_off);
  if (ldg_val(d_spins + e) > T(0)) {
    dN0_0 = fir_math::fma_t(wt_self, vg0, dN0_0);
    dN0_1 = fir_math::fma_t(wt_self, vg1, dN0_1);
    dN0_2 = fir_math::fma_t(wt_self, vg2, dN0_2);
  } else {
    dN1_0 = fir_math::fma_t(wt_self, vg0, dN1_0);
    dN1_1 = fir_math::fma_t(wt_self, vg1, dN1_1);
    dN1_2 = fir_math::fma_t(wt_self, vg2, dN1_2);
  }

  const T gZ0_0 = (n0 > 0) ? (dZ0_0 * inv_Z0) : T(0);
  const T gZ0_1 = (n0 > 0) ? (dZ0_1 * inv_Z0) : T(0);
  const T gZ0_2 = (n0 > 0) ? (dZ0_2 * inv_Z0) : T(0);
  const T gZ1_0 = (n1 > 0) ? (dZ1_0 * inv_Z1) : T(0);
  const T gZ1_1 = (n1 > 0) ? (dZ1_1 * inv_Z1) : T(0);
  const T gZ1_2 = (n1 > 0) ? (dZ1_2 * inv_Z1) : T(0);

  const std::uint32_t D = 3u * ne;
  const std::uint32_t ec0 = 3u * e;
  if (c == 0u) {
    gZ_out[bsr0 * D + ec0 + 0u] = gZ0_0;
    gZ_out[bsr0 * D + ec0 + 1u] = gZ0_1;
    gZ_out[bsr0 * D + ec0 + 2u] = gZ0_2;
    gZ_out[bsr1 * D + ec0 + 0u] = gZ1_0;
    gZ_out[bsr1 * D + ec0 + 1u] = gZ1_1;
    gZ_out[bsr1 * D + ec0 + 2u] = gZ1_2;
  }

  const T* Vv_b = V_jet.val_ptr(b);
  const T Vv0 = (n0 > 0) ? ldg_val(Vv_b + gcol0) : T(0);
  const T Vv1 = (n1 > 0) ? ldg_val(Vv_b + gcol1) : T(0);

  V_jet.grad_ptr(b, ec0 + 0u)[gcol0] = (n0 > 0) ? fir_math::fma_t(dN0_0, inv_Z0, -gZ0_0 * Vv0) : T(0);
  V_jet.grad_ptr(b, ec0 + 1u)[gcol0] = (n0 > 0) ? fir_math::fma_t(dN0_1, inv_Z0, -gZ0_1 * Vv0) : T(0);
  V_jet.grad_ptr(b, ec0 + 2u)[gcol0] = (n0 > 0) ? fir_math::fma_t(dN0_2, inv_Z0, -gZ0_2 * Vv0) : T(0);
  V_jet.grad_ptr(b, ec0 + 0u)[gcol1] = (n1 > 0) ? fir_math::fma_t(dN1_0, inv_Z1, -gZ1_0 * Vv1) : T(0);
  V_jet.grad_ptr(b, ec0 + 1u)[gcol1] = (n1 > 0) ? fir_math::fma_t(dN1_1, inv_Z1, -gZ1_1 * Vv1) : T(0);
  V_jet.grad_ptr(b, ec0 + 2u)[gcol1] = (n1 > 0) ? fir_math::fma_t(dN1_2, inv_Z1, -gZ1_2 * Vv1) : T(0);
}

/// Finalize `V_jet.lap` via compact global quotient rule (native `T`)!
template <typename T>
__global__ void reg_jet_finalize_lap_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t N_reg,
                                            std::size_t d_reg,
                                            const int* __restrict__ n_sig_in,
                                            const T* __restrict__ inv_Z_in,
                                            const T* __restrict__ Z_lap_in,
                                            const T* __restrict__ N_lap_in,
                                            const T* __restrict__ gZ_in,
                                            DeviceJetView<T> V_jet) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * D_pool)
    return;

  const std::size_t col = idx % D_pool;
  const std::size_t b = idx / D_pool;
  const std::size_t sigma = col / D_reg;
  const std::size_t rem = col % D_reg;
  const std::size_t r = rem / d_reg;
  const std::size_t bsr = (b * 2 + sigma) * N_reg + r;

  if (n_sig_in[b * 2 + sigma] == 0) {
    V_jet.lap_ptr(b)[col] = T(0);
    return;
  }

  const std::size_t D = 3 * ne;
  const T inv_Z = inv_Z_in[bsr];
  const T LZ = Z_lap_in[bsr] * inv_Z;
  const T LN = N_lap_in[idx] * inv_Z;
  const T Vv = V_jet.val_ptr(b)[col];
  const T* gZ_row = gZ_in + bsr * D;

  T cross = T(0);
  for (std::size_t ec = 0; ec < D; ++ec) {
    cross = fir_math::fma_t(gZ_row[ec], V_jet.grad_ptr(b, ec)[col], cross);
  }
  V_jet.lap_ptr(b)[col] = LN - LZ * Vv - T(2) * cross;
}

template <typename T>
__global__ void accum_scaled_scalar_jet_kernel(std::size_t B_c,
                                               std::size_t D,
                                               const T* __restrict__ scale_ptr,
                                               ConstDeviceJetView<T> y_jet,
                                               T* __restrict__ d_log_abs_inout,
                                               T* __restrict__ d_grad_inout,
                                               T* __restrict__ d_lap_inout) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const T sc = *scale_ptr;
  const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
  if (tid == 0) {
    if (d_log_abs_inout != nullptr) {
      d_log_abs_inout[b] = fir_math::fma_t(sc, y_jet.val_ptr(b)[0], d_log_abs_inout[b]);
    }
    if (d_lap_inout != nullptr) {
      d_lap_inout[b] = fir_math::fma_t(sc, y_jet.lap_ptr(b)[0], d_lap_inout[b]);
    }
  }
  if (d_grad_inout != nullptr) {
    for (std::size_t ec = tid; ec < D; ec += blockDim.x) {
      d_grad_inout[b * D + ec] = fir_math::fma_t(sc, y_jet.grad_ptr(b, ec)[0], d_grad_inout[b * D + ec]);
    }
  }
}

template <typename T>
inline void launch_fir_reg_jastrow_jet_accum(CudaContext& ctx,
                                             DeviceArena& arena,
                                             const fir_nbr::ExactCsrGraphs& g,
                                             const net::FirNodusFormerConfig& cfg,
                                             const net::FirNodusFormerWavefunction::Layout& lay,
                                             const T* P,
                                             const T* d_spins,
                                             ConstDeviceJetView<T> g_cur_5p,
                                             const fir_attn::FirSparseJetView<T>& a_sparse,
                                             T* d_log_abs_inout,
                                             T* d_grad_inout,
                                             T* d_lap_inout) {
  if (!lay.reg.enabled || g.B_c == 0)
    return;

  DeviceArenaScope scope(arena);
  const std::size_t B_c = g.B_c;
  const std::size_t ne = g.ne;
  const std::size_t D = 3 * ne;
  const std::size_t bn = B_c * ne;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const T neg_inv_sqrt_dreg = static_cast<T>(-1.0 / std::sqrt(static_cast<double>(d_reg)));

  // Allocate `V_jet` FIRST so ALL temporary `s_sp`, `dA_jac`, `v_g_5p`, and `pool_scope` buffers
  // are cleanly popped and freed BEFORE Step-3 MLP!
  DeviceJetView<T> V_jet = make_device_arena_jet<T>(arena, B_c, D, 1, D_pool);
  {
    DeviceArenaScope pool_scope(arena);
    const std::size_t s_alloc = bn + std::max(g.E_dir_total, g.E_dir_alloc);

    int* n_sig = arena.alloc<int>(B_c * 2);
    T* w_tilde = arena.alloc<T>(bn * N_reg);
    T* lap_w = arena.alloc<T>(bn * N_reg);
    T* dw_tilde = arena.alloc<T>(s_alloc * 3 * N_reg);
    T* inv_Z = arena.alloc<T>(B_c * 2 * N_reg);
    T* Z_lap = arena.alloc<T>(B_c * 2 * N_reg);
    T* N_lap = arena.alloc<T>(B_c * D_pool);
    T* gZ_buf = arena.alloc<T>(B_c * 2 * N_reg * D);

    // Step 1: Fold `k_reg` into `U_gq/U_aq` -> 16x smaller `s_sp [C = N_reg]` -> weights -> FREE `s_sp`!
    {
      DeviceArenaScope s_scope(arena);
      DeviceMatrixView<T> U_gq = make_device_arena_matrix<T>(arena, d_g, N_reg);
      DeviceMatrixView<T> U_aq = make_device_arena_matrix<T>(arena, d_a, N_reg);
      fold_reg_k_into_wgq_waq_kernel<T>
          <<<static_cast<unsigned int>(((d_g + d_a) * N_reg + 255) / 256), 256, 0, ctx.stream()>>>(
              d_g, d_a, N_reg, d_reg, neg_inv_sqrt_dreg, P + lay.reg.w_gq.off_w, P + lay.reg.w_aq.off_w,
              P + lay.reg.off_k_reg, U_gq.data(), U_aq.data());
      FERMINET_CUDA_LAUNCH_CHECK();

      auto s_sp = make_contiguous_sparse_jet<T>(arena, B_c, ne, g.E_dir_total, g.E_dir_alloc, N_reg);
      {
        DeviceArenaScope tmp5p_scope(arena);
        DeviceJetView<T> tmp_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, N_reg);
        fir_attn::launch_sparse_linear_jet<T>(ctx, a_sparse, U_aq, nullptr, s_sp);
        cuda_linear_jet<T>(ctx, g_cur_5p, U_gq, nullptr, tmp_5p);
        fir_attn::launch_add_5p_to_sparse_jet<T>(ctx, tmp_5p, s_sp);
      }

      T* m_reg = arena.alloc<T>(B_c * 2 * N_reg);
      reg_jet_max_shift_folded_kernel<T>
          <<<static_cast<unsigned int>((B_c * 2 * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
              B_c, ne, N_reg, d_spins, s_sp.val, m_reg, n_sig);
      FERMINET_CUDA_LAUNCH_CHECK();

      reg_jet_per_elec_weights_folded_kernel<T>
          <<<static_cast<unsigned int>((bn * N_reg + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, N_reg, g.ee_row_ptr, d_spins, s_sp.val, s_sp.lap, s_sp.jac, m_reg, w_tilde, lap_w, dw_tilde);
      FERMINET_CUDA_LAUNCH_CHECK();
    }  // `s_sp`, `U_gq`, `U_aq`, `m_reg` ALL freed here!

    reg_jet_invZ_Zlap_kernel<T>
        <<<static_cast<unsigned int>((B_c * 2 * N_reg * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            B_c, ne, N_reg, d_spins, n_sig, w_tilde, lap_w, inv_Z, Z_lap);
    FERMINET_CUDA_LAUNCH_CHECK();

    // Step 2: Zero-`v_sp` 1e projections (`bn` rows ONLY — eliminates 100% of `a_sparse.jac @ W_av` GEMMs!)
    DeviceJetView<T> v_g_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, D_reg);
    cuda_linear_jet<T>(ctx, g_cur_5p, ConstDeviceMatrixView<T>(P + lay.reg.w_gv.off_w, d_g, D_reg), nullptr, v_g_5p);

    T* v_vl = arena.alloc<T>(2 * bn * D_reg);
    T* v_val = v_vl;
    T* v_lap = v_vl + bn * D_reg;
    ConstDeviceMatrixView<T> W_av(P + lay.reg.w_av.off_w, d_a, D_reg);
    if (a_sparse.lap == a_sparse.val + bn * d_a) {
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_sparse.val, 2 * bn, d_a), W_av,
                    DeviceMatrixView<T>(v_vl, 2 * bn, D_reg));
    } else {
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_sparse.val, bn, d_a), W_av, DeviceMatrixView<T>(v_val, bn, D_reg));
      blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_sparse.lap, bn, d_a), W_av, DeviceMatrixView<T>(v_lap, bn, D_reg));
    }
    reg_add_vg_to_vl_kernel<T><<<static_cast<unsigned int>((bn * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, D_reg, v_g_5p, v_val, v_lap);
    FERMINET_CUDA_LAUNCH_CHECK();

    // Step 2a: Complete `V_jet.val` + 1e part of `N_lap` (ZERO neighbor loop!)
    reg_jet_val_and_nlap_1e_kernel<T><<<static_cast<unsigned int>((B_c * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, N_reg, d_reg, d_spins, n_sig, inv_Z, w_tilde, lap_w, dw_tilde, v_val, v_lap, v_g_5p, N_lap, V_jet);
    FERMINET_CUDA_LAUNCH_CHECK();

    // Step 2b+2c: Dispatch between deferred-`W_av` (FP64 `ne <= 40` win: -21/-50/-105 ms at w01/w02/w04!)
    // and Zero-`add_5p` tiled `v_jac_tile = a_sparse.jac @ W_av_tile` (`C_tile <= 64`) for all FP32 & FP64 `ne > 40`
    // (beats deferred-`W_av` on all FP32 w01..w20 and avoids L2 thrashing at FP64 w06..w20!).
    const bool use_deferred_wav = (std::is_same_v<T, double> && ne <= 40 && d_a <= D_reg);
    const std::uint32_t ne_u = static_cast<std::uint32_t>(ne);
    const std::uint32_t N_reg_u = static_cast<std::uint32_t>(N_reg);
    const std::uint32_t d_a_u = static_cast<std::uint32_t>(d_a);
    const std::uint32_t d_reg_u = static_cast<std::uint32_t>(d_reg);

    if (use_deferred_wav) {
      // Deferred-`W_av` Laplacian cross-term: split-`sigma` `RT = 16` in 1 single 1.0x pass over `a_sparse.jac`
      {
        DeviceArenaScope alap_scope(arena);
        T* A_lap_cross = arena.alloc<T>(2 * B_c * N_reg * d_a);
        const std::size_t max_i_chunks = (ne <= 16) ? std::size_t{1} : ((ne + 15) / 16);
        const std::size_t target_i_chunks = (256 + 2 * B_c - 1) / (2 * B_c);
        const std::size_t n_i_chunks =
            std::min(std::min<std::size_t>(8, max_i_chunks), std::max<std::size_t>(1, target_i_chunks));
        if (n_i_chunks > 1) {
          FERMINET_CUDA_CHECK(cudaMemsetAsync(A_lap_cross, 0, 2 * B_c * N_reg * d_a * sizeof(T), ctx.stream()));
        }
        const std::uint32_t group_sz = (d_a <= 32) ? 32u : ((d_a <= 64) ? 64u : 256u);
        const std::uint32_t n_workers = 256u / group_sz;
        const std::size_t smem_red = (n_workers > 1u) ? (n_workers * d_a * sizeof(T)) : 0;
        const dim3 grid_lap(static_cast<unsigned int>(B_c), static_cast<unsigned int>(n_i_chunks), 2u);

        std::size_t r0 = 0;
        while (r0 < N_reg) {
          const std::size_t rem = N_reg - r0;
          const std::uint32_t r0_u = static_cast<std::uint32_t>(r0);
          if (rem >= 16) {
            reg_jet_alap_cross_csr_kernel<T, 16><<<grid_lap, 256, smem_red, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, group_sz, g.ee_row_ptr, d_spins, dw_tilde, a_sparse.jac, A_lap_cross);
            FERMINET_CUDA_LAUNCH_CHECK();
            r0 += 16;
          } else if (rem >= 8) {
            reg_jet_alap_cross_csr_kernel<T, 8><<<grid_lap, 256, smem_red, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, group_sz, g.ee_row_ptr, d_spins, dw_tilde, a_sparse.jac, A_lap_cross);
            FERMINET_CUDA_LAUNCH_CHECK();
            r0 += 8;
          } else if (rem >= 4) {
            reg_jet_alap_cross_csr_kernel<T, 4><<<grid_lap, 256, smem_red, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, group_sz, g.ee_row_ptr, d_spins, dw_tilde, a_sparse.jac, A_lap_cross);
            FERMINET_CUDA_LAUNCH_CHECK();
            r0 += 4;
          } else {
            reg_jet_alap_cross_csr_kernel<T, 1><<<grid_lap, 256, smem_red, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, group_sz, g.ee_row_ptr, d_spins, dw_tilde, a_sparse.jac, A_lap_cross);
            FERMINET_CUDA_LAUNCH_CHECK();
            r0 += 1;
          }
        }
        blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * B_c, d_reg, d_a,
                                      T(1), A_lap_cross, N_reg * d_a, static_cast<long long>(d_a),
                                      P + lay.reg.w_av.off_w, D_reg, static_cast<long long>(d_reg), T(1), N_lap, D_reg,
                                      static_cast<long long>(d_reg), N_reg);
      }

      // Deferred-`W_av` reverse-CSR gradient (`dA_jac` -> batched `W_av` -> fused 1e `V_jet.grad` + `gZ_buf`)
      {
        const std::size_t rows_M = 2 * B_c * D;
        const std::size_t bytes_per_reg = rows_M * (d_a + d_reg) * sizeof(T);
        const std::size_t max_rt_grad = (bytes_per_reg * 16 <= (512ULL << 20))
                                            ? std::size_t{16}
                                            : ((bytes_per_reg * 8 <= (512ULL << 20)) ? std::size_t{8} : std::size_t{4});
        const dim3 da_grid(static_cast<unsigned int>((bn * 3 * d_a + 255) / 256), 2u);

        std::size_t r0 = 0;
        while (r0 < N_reg) {
          const std::size_t rem = N_reg - r0;
          const std::size_t rt =
              (max_rt_grad >= 16 && rem >= 16)
                  ? std::size_t{16}
                  : ((max_rt_grad >= 8 && rem >= 8) ? std::size_t{8} : ((rem >= 4) ? std::size_t{4} : std::size_t{1}));
          const std::size_t C_tile = rt * d_reg;
          const std::uint32_t r0_u = static_cast<std::uint32_t>(r0);
          DeviceArenaScope tile_scope(arena);

          T* dA_jac = arena.alloc<T>(rt * rows_M * d_a);
          if (rt == 16) {
            reg_jet_rev_csr_dA_jac_kernel<T, 16><<<da_grid, 256, 0, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, d_spins, n_sig, inv_Z,
                w_tilde, a_sparse.jac, dA_jac);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else if (rt == 8) {
            reg_jet_rev_csr_dA_jac_kernel<T, 8><<<da_grid, 256, 0, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, d_spins, n_sig, inv_Z,
                w_tilde, a_sparse.jac, dA_jac);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else if (rt == 4) {
            reg_jet_rev_csr_dA_jac_kernel<T, 4><<<da_grid, 256, 0, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, d_spins, n_sig, inv_Z,
                w_tilde, a_sparse.jac, dA_jac);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            reg_jet_rev_csr_dA_jac_kernel<T, 1><<<da_grid, 256, 0, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_a_u, r0_u, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, d_spins, n_sig, inv_Z,
                w_tilde, a_sparse.jac, dA_jac);
            FERMINET_CUDA_LAUNCH_CHECK();
          }

          T* dN_a = arena.alloc<T>(rows_M * C_tile);
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, rows_M, d_reg, d_a,
                                        T(1), dA_jac, d_a, static_cast<long long>(rows_M * d_a),
                                        P + lay.reg.w_av.off_w + r0 * d_reg, D_reg, static_cast<long long>(d_reg), T(0),
                                        dN_a, C_tile, static_cast<long long>(d_reg), rt);

          reg_jet_rev_csr_grad_1e_fuse_kernel<T>
              <<<static_cast<unsigned int>((bn * C_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne_u, N_reg_u, d_reg_u, r0_u, static_cast<std::uint32_t>(C_tile), g.ee_row_ptr, g.ee_col_idx,
                  g.ee_rev_edge, d_spins, n_sig, inv_Z, w_tilde, dw_tilde, v_val, v_g_5p, dN_a, gZ_buf, V_jet);
          FERMINET_CUDA_LAUNCH_CHECK();
          r0 += rt;
        }
      }
    } else {
      // Upgraded M1 tiled `v_jac_tile [3 * S_tot, C_tile]`:
      // Zero `add_5p_to_sparse_jet` pass, zero `val/lap` tile GEMMs, reusable `v_jac_tile` buffer!
      // At `ne <= 128`, `dw_tilde (16) + v_jac_tile (128) = 144 cols` strictly fits inside the freed
      // `ha_sp`/`plr_sparse` (`256 cols`) arena slab (0 peak VRAM increase!), halving `a_sparse.jac`
      // reads and moving cuBLAS from `64x64` -> `128x128` (`w14/w20` keep conservative `64` fallback).
      DeviceArenaScope vjac_scope(arena);
      const std::size_t S_tot = bn + g.E_dir_total;
      const std::size_t tile_cols_cap =
          (ne <= 40 && 3 * s_alloc * 256 * sizeof(T) <= (192ULL << 20))
              ? std::size_t{256}
              : ((ne <= 128 && 3 * s_alloc * 128 * sizeof(T) <= (640ULL << 20)) ? std::size_t{128} : std::size_t{64});
      const std::size_t max_rt = std::max<std::size_t>(1, tile_cols_cap / d_reg);
      const std::size_t max_C_tile = std::min(N_reg, max_rt) * d_reg;
      T* v_jac_tile = arena.alloc<T>(3 * s_alloc * max_C_tile);

      const std::size_t max_i_chunks = (ne <= 8) ? std::size_t{1} : ((ne + 7) / 8);
      const std::size_t target_i_chunks = (384 + B_c - 1) / B_c;
      const std::size_t n_i_chunks =
          std::min(std::min<std::size_t>(8, max_i_chunks), std::max<std::size_t>(1, target_i_chunks));
      const dim3 grid_nlap(static_cast<unsigned int>(B_c), static_cast<unsigned int>(n_i_chunks));

      for (std::size_t r0 = 0; r0 < N_reg; r0 += max_rt) {
        const std::size_t rt = std::min(N_reg - r0, max_rt);
        const std::size_t C_tile = rt * d_reg;
        const std::size_t col0 = r0 * d_reg;
        const std::uint32_t r0_u = static_cast<std::uint32_t>(r0);
        const std::uint32_t C_tile_u = static_cast<std::uint32_t>(C_tile);

        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 3 * S_tot, C_tile, d_a, T(1),
                      a_sparse.jac, d_a, P + lay.reg.w_av.off_w + col0, D_reg, T(0), v_jac_tile, C_tile);

        const std::uint32_t group_sz = (C_tile <= 32) ? 32u : ((C_tile <= 64) ? 64u : ((C_tile <= 128) ? 128u : 256u));
        const std::uint32_t n_workers = 256u / group_sz;
        const std::size_t smem_red = (n_workers > 1u) ? (n_workers * 2u * group_sz * sizeof(T)) : 0;
        reg_jet_nlap_vjac_tile_kernel<T><<<grid_nlap, 256, smem_red, ctx.stream()>>>(
            B_c, ne_u, N_reg_u, d_reg_u, r0_u, C_tile_u, group_sz, g.ee_row_ptr, d_spins, dw_tilde, v_jac_tile, N_lap);
        FERMINET_CUDA_LAUNCH_CHECK();

        reg_jet_rev_csr_grad_vjac_tile_kernel<T>
            <<<static_cast<unsigned int>((bn * C_tile + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne_u, N_reg_u, d_reg_u, r0_u, C_tile_u, g.ee_row_ptr, g.ee_col_idx, g.ee_rev_edge, d_spins, n_sig,
                inv_Z, w_tilde, dw_tilde, v_val, v_g_5p, v_jac_tile, gZ_buf, V_jet);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }

    reg_jet_finalize_lap_kernel<T><<<static_cast<unsigned int>((B_c * D_pool + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, ne, N_reg, d_reg, n_sig, inv_Z, Z_lap, N_lap, gZ_buf, V_jet);
    FERMINET_CUDA_LAUNCH_CHECK();
  }  // `pool_scope` ALL freed BEFORE Step-3 MLP!

  // Step 3: Global single-token 2-layer SiLU MLP + `reg_scale` Jet
  DeviceJetView<T> h_pre_jet = make_device_arena_jet<T>(arena, B_c, D, 1, d_mlp);
  DeviceJetView<T> h_jet = make_device_arena_jet<T>(arena, B_c, D, 1, d_mlp);
  DeviceJetView<T> y_jet = make_device_arena_jet<T>(arena, B_c, D, 1, 1);

  cuda_linear_jet<T>(ctx, V_jet, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp),
                     P + lay.reg.mlp_w1.off_b, h_pre_jet);
  cuda_silu_jet<T>(ctx, h_pre_jet, h_jet);
  cuda_linear_jet<T>(ctx, h_jet, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), nullptr, y_jet);

  accum_scaled_scalar_jet_kernel<T><<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
      B_c, D, P + lay.reg.reg_scale.off, y_jet, d_log_abs_inout, d_grad_inout, d_lap_inout);
  FERMINET_CUDA_LAUNCH_CHECK();
}

// -----------------------------------------------------------------------------
// 3c. Register Jastrow Parameter VJP + KFAC (Spec §5.3 & §7.2)
//     Double-factored: ZERO `q_mat`, `v_mat`, `dq`, `dv`! Exact param grad,
//     exact per-walker SPRING `O`, and exact KFAC `(A, G)`!
// -----------------------------------------------------------------------------

/// Write per-walker SPRING `O` for `w_gq` / `w_aq`:
/// `O[b, off_w + m * D_reg + r * d_reg + c] = G_T[(b * N_reg + r) * d_in + m] * k_reg[r * d_reg + c]`.
template <typename T>
__global__ void reg_write_spring_O_q_kernel(std::size_t B_c,
                                            std::size_t d_in,
                                            std::size_t N_reg,
                                            std::size_t d_reg,
                                            std::size_t off_w,
                                            const T* __restrict__ G_T,
                                            const T* __restrict__ k_reg,
                                            DeviceMatrixView<T> spring_dO) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t sz = d_in * D_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * sz)
    return;
  const std::size_t b = idx / sz;
  const std::size_t rem = idx % sz;
  const std::size_t m = rem / D_reg;
  const std::size_t col = rem % D_reg;
  const std::size_t r = col / d_reg;
  spring_dO.row_ptr(b)[off_w + rem] = G_T[(b * N_reg + r) * d_in + m] * ldg_val(k_reg + col);
}

/// Write per-walker SPRING `O` for `w_gv` / `w_av`:
/// `O[b, off_w + m * D_reg + r * d_reg + c] = sum_{sigma=0,1} pool[b, sigma, r, m] * dV[b, sigma, r, c]`.
template <typename T>
__global__ void reg_write_spring_O_v_kernel(std::size_t B_c,
                                            std::size_t d_in,
                                            std::size_t N_reg,
                                            std::size_t d_reg,
                                            std::size_t off_w,
                                            const T* __restrict__ x_pool,
                                            const T* __restrict__ dV_flat,
                                            DeviceMatrixView<T> spring_dO) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t sz = d_in * D_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * sz)
    return;
  const std::size_t b = idx / sz;
  const std::size_t rem = idx % sz;
  const std::size_t m = rem / D_reg;
  const std::size_t col = rem % D_reg;
  const std::size_t r = col / d_reg;
  const std::size_t bs0 = b * 2;
  const std::size_t bs1 = bs0 + 1;
  const T val = fir_math::fma_t(x_pool[(bs0 * N_reg + r) * d_in + m], dV_flat[bs0 * D_reg + col],
                                x_pool[(bs1 * N_reg + r) * d_in + m] * dV_flat[bs1 * D_reg + col]);
  spring_dO.row_ptr(b)[off_w + rem] = val;
}

/// Accumulate weighted parameter gradient `dW[m, r * d_reg + c] += H[r, m] * k_reg[r, c]`.
template <typename T>
__global__ void reg_accum_dW_q_kernel(std::size_t d_in,
                                      std::size_t N_reg,
                                      std::size_t d_reg,
                                      const T* __restrict__ H_mat,
                                      const T* __restrict__ k_reg,
                                      T* __restrict__ dW_acc) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= d_in * D_reg)
    return;
  const std::size_t m = idx / D_reg;
  const std::size_t col = idx % D_reg;
  const std::size_t r = col / d_reg;
  dW_acc[idx] = fir_math::fma_t(H_mat[r * d_in + m], ldg_val(k_reg + col), dW_acc[idx]);
}

/// Scale `dV_flat [B_c, D_pool]` by per-walker weight `w[b]`.
template <typename T>
__global__ void reg_scale_dV_by_walker_kernel(std::size_t B_c,
                                              std::size_t D_pool,
                                              const T* __restrict__ w_ptr,
                                              const T* __restrict__ dV_in,
                                              T* __restrict__ dV_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * D_pool)
    return;
  dV_out[idx] = w_ptr[idx / D_pool] * dV_in[idx];
}

/// Exact KFAC `G` outer-product accumulation for `w_gq` and/or `w_aq`:
/// `G(r1*d_reg + c1, r2*d_reg + c2) += Q_gram(r1, r2) * k_reg[r1, c1] * k_reg[r2, c2]`.
template <typename T>
__global__ void reg_kfac_Gq_kernel(std::size_t N_reg,
                                   std::size_t d_reg,
                                   const T* __restrict__ Q_gram,
                                   const T* __restrict__ k_reg,
                                   DeviceMatrixView<T> G_gq,
                                   DeviceMatrixView<T> G_aq) {
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= D_reg * D_reg)
    return;
  const std::size_t row = idx / D_reg;
  const std::size_t col = idx % D_reg;
  const std::size_t r1 = row / d_reg;
  const std::size_t r2 = col / d_reg;
  const T delta = Q_gram[r1 * N_reg + r2] * ldg_val(k_reg + row) * ldg_val(k_reg + col);
  if (!G_gq.empty())
    G_gq(row, col) += delta;
  if (!G_aq.empty())
    G_aq(row, col) += delta;
}

/// Exact KFAC `G` block accumulation for `w_gv` and/or `w_av`:
/// `G(r1*d_reg + c1, r2*d_reg + c2) += two_inv_bt * sum_{bs=0}^{2*B_c-1} B_gram[bs, r1, r2] * dV[bs, r1, c1] * dV[bs,
/// r2, c2]`. Grid: `(N_reg, N_reg)`, Block: `256` threads; SMEM-tiled over `bs` in chunks of 32 when `d_reg <= 32`!
template <typename T>
__global__ __launch_bounds__(256) void reg_kfac_Gv_kernel(std::size_t B_2,
                                                          std::size_t N_reg,
                                                          std::size_t d_reg,
                                                          T two_inv_bt,
                                                          const T* __restrict__ B_gram,
                                                          const T* __restrict__ dV_flat,
                                                          DeviceMatrixView<T> G_gv,
                                                          DeviceMatrixView<T> G_av) {
  const std::size_t r1 = static_cast<std::size_t>(blockIdx.x);
  const std::size_t r2 = static_cast<std::size_t>(blockIdx.y);
  if (r1 >= N_reg || r2 >= N_reg)
    return;

  const std::size_t tid = static_cast<std::size_t>(threadIdx.x);
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t n2 = N_reg * N_reg;
  const std::size_t dd = d_reg * d_reg;

  if (d_reg <= 32) {
    extern __shared__ unsigned char smem_raw[];
    T* s_bg = reinterpret_cast<T*>(smem_raw);  // [32]
    T* s_v1 = s_bg + 32;                       // [32 * d_reg]
    T* s_v2 = s_v1 + 32 * d_reg;               // [32 * d_reg]

    for (std::size_t idx_base = 0; idx_base < dd; idx_base += 256) {
      const std::size_t idx = idx_base + tid;
      const bool active = (idx < dd);
      const std::size_t c1 = active ? (idx / d_reg) : 0;
      const std::size_t c2 = active ? (idx % d_reg) : 0;
      T acc = T(0);

      for (std::size_t bs0 = 0; bs0 < B_2; bs0 += 32) {
        const std::size_t cnt = (B_2 - bs0 < 32) ? (B_2 - bs0) : 32;
        if (tid < cnt) {
          s_bg[tid] = B_gram[(bs0 + tid) * n2 + r1 * N_reg + r2];
        }
        for (std::size_t j = tid; j < cnt * d_reg; j += 256) {
          const std::size_t t = j / d_reg;
          const std::size_t c = j % d_reg;
          const T* dv_row = dV_flat + (bs0 + t) * D_reg;
          s_v1[j] = dv_row[r1 * d_reg + c];
          s_v2[j] = dv_row[r2 * d_reg + c];
        }
        __syncthreads();

        if (active) {
          for (std::size_t t = 0; t < cnt; ++t) {
            acc = fir_math::fma_t(s_bg[t] * s_v1[t * d_reg + c1], s_v2[t * d_reg + c2], acc);
          }
        }
        __syncthreads();
      }

      if (active) {
        const std::size_t row = r1 * d_reg + c1;
        const std::size_t col = r2 * d_reg + c2;
        const T delta = two_inv_bt * acc;
        if (!G_gv.empty())
          G_gv(row, col) += delta;
        if (!G_av.empty())
          G_av(row, col) += delta;
      }
    }
  } else {
    for (std::size_t idx = tid; idx < dd; idx += 256) {
      const std::size_t c1 = idx / d_reg;
      const std::size_t c2 = idx % d_reg;
      T acc = T(0);
      for (std::size_t bs = 0; bs < B_2; ++bs) {
        const T bg = B_gram[bs * n2 + r1 * N_reg + r2];
        const T* dv_row = dV_flat + bs * D_reg;
        acc = fir_math::fma_t(bg * dv_row[r1 * d_reg + c1], dv_row[r2 * d_reg + c2], acc);
      }
      const std::size_t row = r1 * d_reg + c1;
      const std::size_t col = r2 * d_reg + c2;
      const T delta = two_inv_bt * acc;
      if (!G_gv.empty())
        G_gv(row, col) += delta;
      if (!G_av.empty())
        G_av(row, col) += delta;
    }
  }
}

template <typename T>
struct FirRegVjpCache {
  DeviceMatrixView<T> U_gq;
  DeviceMatrixView<T> U_aq;
  T* beta_spin = nullptr;
  T* g_pool = nullptr;
  T* a_pool = nullptr;
  DeviceMatrixView<T> V_flat;
  DeviceMatrixView<T> h_pre;
  DeviceMatrixView<T> h_act;
  DeviceMatrixView<T> y_reg;
};

template <typename T>
inline FirRegVjpCache<T> launch_fir_reg_forward_for_vjp(CudaContext& ctx,
                                                        DeviceArena& arena,
                                                        std::size_t B_c,
                                                        std::size_t ne,
                                                        const net::FirNodusFormerConfig& cfg,
                                                        const net::FirNodusFormerWavefunction::Layout& lay,
                                                        const T* P,
                                                        const T* d_spins,
                                                        ConstDeviceMatrixView<T> g_cur,
                                                        ConstDeviceMatrixView<T> a_cur,
                                                        T* j_reg_out) {
  FirRegVjpCache<T> cache{};
  if (!lay.reg.enabled || B_c == 0)
    return cache;

  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t R2 = 2 * N_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const T neg_inv_sqrt_dreg = static_cast<T>(-1.0 / std::sqrt(static_cast<double>(d_reg)));

  cache.U_gq = make_device_arena_matrix<T>(arena, d_g, N_reg);
  cache.U_aq = make_device_arena_matrix<T>(arena, d_a, N_reg);
  fold_reg_k_into_wgq_waq_kernel<T>
      <<<static_cast<unsigned int>(((d_g + d_a) * N_reg + 255) / 256), 256, 0, ctx.stream()>>>(
          d_g, d_a, N_reg, d_reg, neg_inv_sqrt_dreg, P + lay.reg.w_gq.off_w, P + lay.reg.w_aq.off_w,
          P + lay.reg.off_k_reg, cache.U_gq.data(), cache.U_aq.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  cache.beta_spin = arena.alloc<T>(B_c * R2 * ne);
  {
    DeviceArenaScope s_scope(arena);
    DeviceMatrixView<T> s_mat = make_device_arena_matrix<T>(arena, B_c * ne, N_reg);
    blas::gemm<T>(ctx, g_cur, cache.U_gq, s_mat);
    blas::gemm<T>(ctx, a_cur, cache.U_aq, s_mat, T(1), T(1));
    reg_folded_softmax_kernel<T><<<static_cast<unsigned int>((B_c * R2 * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        B_c, ne, N_reg, d_spins, s_mat.data(), cache.beta_spin);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  cache.g_pool = arena.alloc<T>(B_c * R2 * d_g);
  cache.a_pool = arena.alloc<T>(B_c * R2 * d_a);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, R2, d_g, ne, T(1),
                                cache.beta_spin, ne, static_cast<long long>(R2 * ne), g_cur.data(), g_cur.ld(),
                                static_cast<long long>(ne * g_cur.ld()), T(0), cache.g_pool, d_g,
                                static_cast<long long>(R2 * d_g), B_c);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, R2, d_a, ne, T(1),
                                cache.beta_spin, ne, static_cast<long long>(R2 * ne), a_cur.data(), a_cur.ld(),
                                static_cast<long long>(ne * a_cur.ld()), T(0), cache.a_pool, d_a,
                                static_cast<long long>(R2 * d_a), B_c);

  cache.V_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * B_c, d_reg, d_g, T(1),
                                cache.g_pool, N_reg * d_g, static_cast<long long>(d_g), P + lay.reg.w_gv.off_w, D_reg,
                                static_cast<long long>(d_reg), T(0), cache.V_flat.data(), D_reg,
                                static_cast<long long>(d_reg), N_reg);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, 2 * B_c, d_reg, d_a, T(1),
                                cache.a_pool, N_reg * d_a, static_cast<long long>(d_a), P + lay.reg.w_av.off_w, D_reg,
                                static_cast<long long>(d_reg), T(1), cache.V_flat.data(), D_reg,
                                static_cast<long long>(d_reg), N_reg);

  cache.h_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  cache.h_act = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  blas::gemm<T>(ctx, cache.V_flat, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp), cache.h_pre);
  reg_bias_silu_kernel<T><<<static_cast<unsigned int>((B_c * d_mlp + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, d_mlp, P + lay.reg.mlp_w1.off_b, cache.h_pre.data(), cache.h_act.data());
  FERMINET_CUDA_LAUNCH_CHECK();

  cache.y_reg = make_device_arena_matrix<T>(arena, B_c, 1);
  blas::gemm<T>(ctx, cache.h_act, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), cache.y_reg);

  reg_scale_primal_and_upstream_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, P + lay.reg.reg_scale.off, cache.y_reg.data(), nullptr, j_reg_out, nullptr, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
  return cache;
}

template <typename T>
inline void launch_fir_reg_vjp_kfac(CudaContext& ctx,
                                    DeviceArena& arena,
                                    std::size_t B_c,
                                    std::size_t B_total,
                                    std::size_t ne,
                                    const net::FirNodusFormerConfig& cfg,
                                    const net::FirNodusFormerWavefunction::Layout& lay,
                                    const T* P,
                                    const T* d_spins,
                                    ConstDeviceMatrixView<T> g_cur,
                                    ConstDeviceMatrixView<T> a_cur,
                                    const FirRegVjpCache<T>& cache,
                                    const T* slater_weights,
                                    DeviceMatrixView<T> dg_cur_inout,
                                    DeviceMatrixView<T> da_cur_inout,
                                    T* eff_grad_acc,
                                    DeviceMatrixView<T> spring_buf,
                                    DeviceKfacStats<T>* kfac_stats,
                                    const T* linear_walker_weights) {
  if (!lay.reg.enabled || B_c == 0)
    return;

  DeviceArenaScope scope(arena);
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t N_reg = lay.reg.num_registers;
  const std::size_t d_reg = lay.reg.register_dim;
  const std::size_t D_reg = N_reg * d_reg;
  const std::size_t R2 = 2 * N_reg;
  const std::size_t D_pool = 2 * D_reg;
  const std::size_t d_mlp = lay.reg.mlp_dim;
  const T neg_inv_sqrt_dreg = static_cast<T>(-1.0 / std::sqrt(static_cast<double>(d_reg)));

  // 1. `reg_scale` (`ScaleShiftDiagonal`, size 1) + `dy_reg`
  DeviceMatrixView<T> dy_reg = make_device_arena_matrix<T>(arena, B_c, 1);
  T* dreg_scale_b = arena.alloc<T>(B_c);
  reg_scale_primal_and_upstream_kernel<T><<<static_cast<unsigned int>((B_c + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, P + lay.reg.reg_scale.off, cache.y_reg.data(), slater_weights, nullptr, dy_reg.data(), dreg_scale_b);
  FERMINET_CUDA_LAUNCH_CHECK();
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dreg_scale_b, lay.reg.reg_scale.off, 1,
                                           linear_walker_weights, eff_grad_acc, spring_buf, kfac_stats,
                                           lay.reg.reg_scale.blk_idx);

  // 2. `mlp_w2` (`DenseKronecker`, `num_tokens = 1`, `has_bias = false`)
  DeviceMatrixView<T> dh = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, 1, cache.h_act, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w2.off_w, d_mlp, 1), dy_reg, dh,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.mlp_w2.off_w, d_mlp, 1) : DeviceMatrixView<T>{},
      nullptr, true, false, kfac_stats, lay.reg.mlp_w2.blk_idx, false, spring_buf, lay.reg.mlp_w2.off_w, 0,
      linear_walker_weights);

  // 3. `SiLU` VJP
  DeviceMatrixView<T> dh_pre = make_device_arena_matrix<T>(arena, B_c, d_mlp);
  cuda_silu_vjp<T>(ctx, cache.h_pre.data(), dh.data(), dh_pre.data(), B_c * d_mlp, false);

  // 4. `mlp_w1` (`DenseKronecker`, `num_tokens = 1`, `has_bias = true`)
  DeviceMatrixView<T> dV_flat = make_device_arena_matrix<T>(arena, B_c, D_pool);
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, 1, cache.V_flat, ConstDeviceMatrixView<T>(P + lay.reg.mlp_w1.off_w, D_pool, d_mlp), dh_pre,
      dV_flat,
      eff_grad_acc ? DeviceMatrixView<T>(eff_grad_acc + lay.reg.mlp_w1.off_w, D_pool, d_mlp) : DeviceMatrixView<T>{},
      eff_grad_acc ? (eff_grad_acc + lay.reg.mlp_w1.off_b) : nullptr, true, false, kfac_stats, lay.reg.mlp_w1.blk_idx,
      true, spring_buf, lay.reg.mlp_w1.off_w, lay.reg.mlp_w1.off_b, linear_walker_weights);

  // 5. Double-factored Pooling VJP -> `w_g`, `w_a`, `ds`, `G_g_T`, `G_a_T`, `dk_reg_b`
  T* w_g = arena.alloc<T>(B_c * R2 * d_g);
  T* w_a = arena.alloc<T>(B_c * R2 * d_a);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, 2 * B_c, d_g, d_reg, T(1),
                                dV_flat.data(), D_reg, static_cast<long long>(d_reg), P + lay.reg.w_gv.off_w, D_reg,
                                static_cast<long long>(d_reg), T(0), w_g, N_reg * d_g, static_cast<long long>(d_g),
                                N_reg);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, 2 * B_c, d_a, d_reg, T(1),
                                dV_flat.data(), D_reg, static_cast<long long>(d_reg), P + lay.reg.w_av.off_w, D_reg,
                                static_cast<long long>(d_reg), T(0), w_a, N_reg * d_a, static_cast<long long>(d_a),
                                N_reg);

  DeviceMatrixView<T> ds = make_device_arena_matrix<T>(arena, B_c * ne, N_reg);
  {
    DeviceArenaScope dot_scope(arena);
    T* dot_dvv_spin = arena.alloc<T>(B_c * R2 * ne);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, R2, ne, d_g, T(1), w_g, d_g,
                                  static_cast<long long>(R2 * d_g), g_cur.data(), g_cur.ld(),
                                  static_cast<long long>(ne * g_cur.ld()), T(0), dot_dvv_spin, ne,
                                  static_cast<long long>(R2 * ne), B_c);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, R2, ne, d_a, T(1), w_a, d_a,
                                  static_cast<long long>(R2 * d_a), a_cur.data(), a_cur.ld(),
                                  static_cast<long long>(ne * a_cur.ld()), T(1), dot_dvv_spin, ne,
                                  static_cast<long long>(R2 * ne), B_c);
    reg_folded_ds_kernel<T><<<static_cast<unsigned int>((B_c * R2 * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
        B_c, ne, N_reg, d_reg, d_spins, cache.V_flat.data(), dV_flat.data(), cache.beta_spin, dot_dvv_spin, ds.data());
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 5a. Exact input gradients `dg_cur_inout` & `da_cur_inout`
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, d_g, R2, T(1),
                                cache.beta_spin, ne, static_cast<long long>(R2 * ne), w_g, d_g,
                                static_cast<long long>(R2 * d_g), T(1), dg_cur_inout.data(), dg_cur_inout.ld(),
                                static_cast<long long>(ne * dg_cur_inout.ld()), B_c);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, ne, d_a, R2, T(1),
                                cache.beta_spin, ne, static_cast<long long>(R2 * ne), w_a, d_a,
                                static_cast<long long>(R2 * d_a), T(1), da_cur_inout.data(), da_cur_inout.ld(),
                                static_cast<long long>(ne * da_cur_inout.ld()), B_c);
  blas::gemm<T>(ctx, ds, cache.U_gq, dg_cur_inout, T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  blas::gemm<T>(ctx, ds, cache.U_aq, da_cur_inout, T(1), T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);

  // 5b. Per-walker `G_g_T [B_c, N_reg, d_g] = (-1/sqrt(d_reg)) ds^T @ g` & `G_a_T [B_c, N_reg, d_a]`
  T* G_g_T = arena.alloc<T>(B_c * N_reg * d_g);
  T* G_a_T = arena.alloc<T>(B_c * N_reg * d_a);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, N_reg, d_g, ne,
                                neg_inv_sqrt_dreg, ds.data(), N_reg, static_cast<long long>(ne * N_reg), g_cur.data(),
                                g_cur.ld(), static_cast<long long>(ne * g_cur.ld()), T(0), G_g_T, d_g,
                                static_cast<long long>(N_reg * d_g), B_c);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, N_reg, d_a, ne,
                                neg_inv_sqrt_dreg, ds.data(), N_reg, static_cast<long long>(ne * N_reg), a_cur.data(),
                                a_cur.ld(), static_cast<long long>(ne * a_cur.ld()), T(0), G_a_T, d_a,
                                static_cast<long long>(N_reg * d_a), B_c);

  // 5c. Exact `dk_reg_b [B_c, N_reg, d_reg] = G_g_T @ W_gq + G_a_T @ W_aq` (strided batched over `N_reg`)
  T* dk_reg_b = arena.alloc<T>(B_c * D_reg);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c, d_reg, d_g, T(1), G_g_T,
                                N_reg * d_g, static_cast<long long>(d_g), P + lay.reg.w_gq.off_w, D_reg,
                                static_cast<long long>(d_reg), T(0), dk_reg_b, D_reg, static_cast<long long>(d_reg),
                                N_reg);
  blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c, d_reg, d_a, T(1), G_a_T,
                                N_reg * d_a, static_cast<long long>(d_a), P + lay.reg.w_aq.off_w, D_reg,
                                static_cast<long long>(d_reg), T(1), dk_reg_b, D_reg, static_cast<long long>(d_reg),
                                N_reg);
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, dk_reg_b, lay.reg.off_k_reg, D_reg, linear_walker_weights,
                                           eff_grad_acc, spring_buf, kfac_stats, lay.reg.blk_k_reg);

  // 6a. Exact SPRING `O` for `w_gq`, `w_aq`, `w_gv`, `w_av`
  if (!spring_buf.empty()) {
    const T* k_reg_ptr = P + lay.reg.off_k_reg;
    reg_write_spring_O_q_kernel<T>
        <<<static_cast<unsigned int>((B_c * d_g * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, d_g, N_reg, d_reg, lay.reg.w_gq.off_w, G_g_T, k_reg_ptr, spring_buf);
    FERMINET_CUDA_LAUNCH_CHECK();
    reg_write_spring_O_q_kernel<T>
        <<<static_cast<unsigned int>((B_c * d_a * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, d_a, N_reg, d_reg, lay.reg.w_aq.off_w, G_a_T, k_reg_ptr, spring_buf);
    FERMINET_CUDA_LAUNCH_CHECK();
    reg_write_spring_O_v_kernel<T>
        <<<static_cast<unsigned int>((B_c * d_g * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, d_g, N_reg, d_reg, lay.reg.w_gv.off_w, cache.g_pool, dV_flat.data(), spring_buf);
    FERMINET_CUDA_LAUNCH_CHECK();
    reg_write_spring_O_v_kernel<T>
        <<<static_cast<unsigned int>((B_c * d_a * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, d_a, N_reg, d_reg, lay.reg.w_av.off_w, cache.a_pool, dV_flat.data(), spring_buf);
    FERMINET_CUDA_LAUNCH_CHECK();
  }

  // 6b. Exact weighted `eff_grad_acc` for `w_gq`, `w_aq`, `w_gv`, `w_av`
  if (eff_grad_acc != nullptr) {
    DeviceArenaScope g_scope(arena);
    const T* w_ptr = (linear_walker_weights != nullptr) ? linear_walker_weights : ctx.ones_ptr<T>(B_c);
    const T* k_reg_ptr = P + lay.reg.off_k_reg;

    T* H_g = arena.alloc<T>(N_reg * d_g);
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, N_reg * d_g, T(1), G_g_T, N_reg * d_g, w_ptr, T(0), H_g);
    reg_accum_dW_q_kernel<T><<<static_cast<unsigned int>((d_g * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
        d_g, N_reg, d_reg, H_g, k_reg_ptr, eff_grad_acc + lay.reg.w_gq.off_w);
    FERMINET_CUDA_LAUNCH_CHECK();

    T* H_a = arena.alloc<T>(N_reg * d_a);
    blas::gemv<T>(ctx, blas::Transpose::kTrans, B_c, N_reg * d_a, T(1), G_a_T, N_reg * d_a, w_ptr, T(0), H_a);
    reg_accum_dW_q_kernel<T><<<static_cast<unsigned int>((d_a * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
        d_a, N_reg, d_reg, H_a, k_reg_ptr, eff_grad_acc + lay.reg.w_aq.off_w);
    FERMINET_CUDA_LAUNCH_CHECK();

    const T* dV_w_ptr = dV_flat.data();
    if (linear_walker_weights != nullptr) {
      T* dV_w = arena.alloc<T>(B_c * D_pool);
      reg_scale_dV_by_walker_kernel<T><<<static_cast<unsigned int>((B_c * D_pool + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, D_pool, linear_walker_weights, dV_flat.data(), dV_w);
      FERMINET_CUDA_LAUNCH_CHECK();
      dV_w_ptr = dV_w;
    }
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, d_g, d_reg, 2 * B_c, T(1),
                                  cache.g_pool, N_reg * d_g, static_cast<long long>(d_g), dV_w_ptr, D_reg,
                                  static_cast<long long>(d_reg), T(1), eff_grad_acc + lay.reg.w_gv.off_w, D_reg,
                                  static_cast<long long>(d_reg), N_reg);
    blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kNoTrans, d_a, d_reg, 2 * B_c, T(1),
                                  cache.a_pool, N_reg * d_a, static_cast<long long>(d_a), dV_w_ptr, D_reg,
                                  static_cast<long long>(d_reg), T(1), eff_grad_acc + lay.reg.w_av.off_w, D_reg,
                                  static_cast<long long>(d_reg), N_reg);
  }

  // 6c. Exact KFAC `(A, G)` for `w_gq`, `w_gv`, `w_aq`, `w_av` (sharing identical `A` and `G` factors!)
  if (kfac_stats != nullptr && B_total > 0 && ne > 0) {
    const bool has_gq =
        (lay.reg.w_gq.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[lay.reg.w_gq.blk_idx].has_kronecker());
    const bool has_gv =
        (lay.reg.w_gv.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[lay.reg.w_gv.blk_idx].has_kronecker());
    const bool has_aq =
        (lay.reg.w_aq.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[lay.reg.w_aq.blk_idx].has_kronecker());
    const bool has_av =
        (lay.reg.w_av.blk_idx < kfac_stats->num_blocks() && (*kfac_stats)[lay.reg.w_av.blk_idx].has_kronecker());

    const double inv_bt_d = 1.0 / static_cast<double>(B_total * ne);
    const T inv_bt = static_cast<T>(inv_bt_d);
    const T two_inv_bt = static_cast<T>(2.0 * inv_bt_d);

    // Shared input Gram `A_g = (1 / (B_total * ne)) * g_cur^T @ g_cur` for `w_gq` & `w_gv`
    if (has_gq && has_gv) {
      DeviceArenaScope ag_scope(arena);
      DeviceMatrixView<T> Ag_tmp = make_device_arena_matrix<T>(arena, d_g, d_g);
      blas::gemm<T>(ctx, g_cur, g_cur, Ag_tmp, inv_bt, T(0), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      blas::axpy<T>(ctx, d_g * d_g, T(1), Ag_tmp.data(), (*kfac_stats)[lay.reg.w_gq.blk_idx].kron[0].A_view().data());
      blas::axpy<T>(ctx, d_g * d_g, T(1), Ag_tmp.data(), (*kfac_stats)[lay.reg.w_gv.blk_idx].kron[0].A_view().data());
    } else if (has_gq) {
      blas::gemm<T>(ctx, g_cur, g_cur, (*kfac_stats)[lay.reg.w_gq.blk_idx].kron[0].A_view(), inv_bt, T(1),
                    blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    } else if (has_gv) {
      blas::gemm<T>(ctx, g_cur, g_cur, (*kfac_stats)[lay.reg.w_gv.blk_idx].kron[0].A_view(), inv_bt, T(1),
                    blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    }

    // Shared input Gram `A_a = (1 / (B_total * ne)) * a_cur^T @ a_cur` for `w_aq` & `w_av`
    if (has_aq && has_av) {
      DeviceArenaScope aa_scope(arena);
      DeviceMatrixView<T> Aa_tmp = make_device_arena_matrix<T>(arena, d_a, d_a);
      blas::gemm<T>(ctx, a_cur, a_cur, Aa_tmp, inv_bt, T(0), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      blas::axpy<T>(ctx, d_a * d_a, T(1), Aa_tmp.data(), (*kfac_stats)[lay.reg.w_aq.blk_idx].kron[0].A_view().data());
      blas::axpy<T>(ctx, d_a * d_a, T(1), Aa_tmp.data(), (*kfac_stats)[lay.reg.w_av.blk_idx].kron[0].A_view().data());
    } else if (has_aq) {
      blas::gemm<T>(ctx, a_cur, a_cur, (*kfac_stats)[lay.reg.w_aq.blk_idx].kron[0].A_view(), inv_bt, T(1),
                    blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    } else if (has_av) {
      blas::gemm<T>(ctx, a_cur, a_cur, (*kfac_stats)[lay.reg.w_av.blk_idx].kron[0].A_view(), inv_bt, T(1),
                    blas::Transpose::kTrans, blas::Transpose::kNoTrans);
    }

    // Shared output Gram `G_q = (2 / (B_total * ne * d_reg)) * (ds^T @ ds) (*) (k_reg k_reg^T)`
    if (has_gq || has_aq) {
      DeviceArenaScope gq_scope(arena);
      DeviceMatrixView<T> Q_gram = make_device_arena_matrix<T>(arena, N_reg, N_reg);
      const T scale_q = static_cast<T>(2.0 * inv_bt_d / static_cast<double>(d_reg));
      blas::gemm<T>(ctx, ds, ds, Q_gram, scale_q, T(0), blas::Transpose::kTrans, blas::Transpose::kNoTrans);
      DeviceMatrixView<T> G_gq = has_gq ? (*kfac_stats)[lay.reg.w_gq.blk_idx].kron[0].G_view() : DeviceMatrixView<T>{};
      DeviceMatrixView<T> G_aq = has_aq ? (*kfac_stats)[lay.reg.w_aq.blk_idx].kron[0].G_view() : DeviceMatrixView<T>{};
      reg_kfac_Gq_kernel<T><<<static_cast<unsigned int>((D_reg * D_reg + 255) / 256), 256, 0, ctx.stream()>>>(
          N_reg, d_reg, Q_gram.data(), P + lay.reg.off_k_reg, G_gq, G_aq);
      FERMINET_CUDA_LAUNCH_CHECK();
    }

    // Shared output Gram `G_v = (2 / (B_total * ne)) * dv^T @ dv` via `B_gram = beta @ beta^T`!
    if (has_gv || has_av) {
      DeviceArenaScope gv_scope(arena);
      T* B_gram = arena.alloc<T>(2 * B_c * N_reg * N_reg);
      blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, N_reg, N_reg, ne, T(1),
                                    cache.beta_spin, ne, static_cast<long long>(N_reg * ne), cache.beta_spin, ne,
                                    static_cast<long long>(N_reg * ne), T(0), B_gram, N_reg,
                                    static_cast<long long>(N_reg * N_reg), 2 * B_c);
      DeviceMatrixView<T> G_gv = has_gv ? (*kfac_stats)[lay.reg.w_gv.blk_idx].kron[0].G_view() : DeviceMatrixView<T>{};
      DeviceMatrixView<T> G_av = has_av ? (*kfac_stats)[lay.reg.w_av.blk_idx].kron[0].G_view() : DeviceMatrixView<T>{};
      const dim3 grid_gv(static_cast<unsigned int>(N_reg), static_cast<unsigned int>(N_reg));
      const std::size_t smem_gv = (d_reg <= 32) ? ((32 + 64 * d_reg) * sizeof(T)) : 0;
      reg_kfac_Gv_kernel<T><<<grid_gv, 256, smem_gv, ctx.stream()>>>(2 * B_c, N_reg, d_reg, two_inv_bt, B_gram,
                                                                     dV_flat.data(), G_gv, G_av);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
}

}  // namespace ferminet::cuda::fir_jas
