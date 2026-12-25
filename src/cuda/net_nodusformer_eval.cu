#include "src/cuda/net_nodusformer_internal.cuh"
#include "src/cuda/net_nodusformer_attn_fast.cuh"
#include "src/cuda/net_nodusformer_jastrow_fast.cuh"
#include "src/cuda/net_nodusformer_se.cuh"
#include "src/cuda/net_nodusformer_valgrad_fast.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_nf;
// O(1) exact inverse mapping `0 <= p < ne * (ne - 1) / 2` -> `(i, j)` with `0 <= i < j < ne`
// (integer-verified FP32 sqrtf with zero FP64 `sqrt(double)` instructions):
__device__ __forceinline__ void unpack_upair_dev(std::size_t p,
                                                 std::size_t ne,
                                                 std::size_t& i_out,
                                                 std::size_t& j_out) {
  nf_attn_fast::unpack_upair_fast_dev(p, ne, i_out, j_out);
}

template <typename T>
__global__ void eval_en_jastrow_valgrad_obc_accum_kernel(std::size_t B_c,
                                                         std::size_t ne,
                                                         std::size_t na,
                                                         const T* __restrict__ en_params,
                                                         const T* __restrict__ d_ae,
                                                         const T* __restrict__ d_r_ae,
                                                         T* __restrict__ d_log_abs_inout,
                                                         T* __restrict__ d_grad_inout) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c || na == 0)
    return;
  constexpr double eps2 =
      net::NodusFormerWavefunction::kEnJastrowAlphaEps * net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  constexpr double kTiny = 1e-30;
  double val_acc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t bi = b * ne + i;
    const T* ae_row = d_ae + bi * na * 3;
    const T* r_row = d_r_ae + bi * na;
    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double cI = static_cast<double>(en_params[I]);
      const double alpI = static_cast<double>(en_params[na + I]);
      const double aI = sqrt(alpI * alpI + eps2);
      const double ca2 = cI * aI * aI;
      const double r = static_cast<double>(r_row[I]);
      const double inv_apr = 1.0 / (aI + r);
      val_acc += ca2 * inv_apr;
      if (d_grad_inout != nullptr && r > kTiny) {
        const double coeff = (-ca2 * inv_apr * inv_apr) / r;
        g0 += coeff * static_cast<double>(ae_row[I * 3 + 0]);
        g1 += coeff * static_cast<double>(ae_row[I * 3 + 1]);
        g2 += coeff * static_cast<double>(ae_row[I * 3 + 2]);
      }
    }
    if (d_grad_inout != nullptr) {
      T* gd = d_grad_inout + (b * ne + i) * 3;
      gd[0] = static_cast<T>(static_cast<double>(gd[0]) + g0);
      gd[1] = static_cast<T>(static_cast<double>(gd[1]) + g1);
      gd[2] = static_cast<T>(static_cast<double>(gd[2]) + g2);
    }
  }
  if (d_log_abs_inout != nullptr) {
    val_acc = warp_sum_nf<double>(val_acc);
    if (lane == 0) {
      d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + val_acc);
    }
  }
}

template <typename T>
__global__ void build_1e_feat_and_rae_primal_kernel(std::size_t B_c,
                                                    detail::GpuFeatureParams fp,
                                                    const T* d_R,
                                                    const T* d_atoms,
                                                    const T* spins,
                                                    T* r_ae_out,
                                                    T* feat_out) {
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t d1 = static_cast<std::size_t>(fp.d1_in);
  const std::size_t d_in = d1 + 1;
  const std::size_t bi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= B_c * ne)
    return;

  const std::size_t i = bi % ne;
  T* dst_row = feat_out + bi * d_in;
  dst_row[d1] = spins[i];
  if (na == 0)
    return;

  const T* ri = d_R + bi * 3;
  const T rix = ri[0], riy = ri[1], riz = ri[2];
  const std::size_t stride_a = nf_atom_feature_dim(fp);
  for (std::size_t I = 0; I < na; ++I) {
    const T* aI = d_atoms + I * 3;
    const T ux = rix - aI[0];
    const T uy = riy - aI[1];
    const T uz = riz - aI[2];
    const double ux_d = static_cast<double>(ux);
    const double uy_d = static_cast<double>(uy);
    const double uz_d = static_cast<double>(uz);
    const double r_d = sqrt(ux_d * ux_d + uy_d * uy_d + uz_d * uz_d);
    const T r = static_cast<T>(r_d);
    if (r_ae_out != nullptr)
      r_ae_out[bi * na + I] = r;
    T* dst = dst_row + I * stride_a;
    if (fp.kind == 0) {
      if (!fp.rescale_inputs) {
        dst[0] = r;
        dst[1] = ux;
        dst[2] = uy;
        dst[3] = uz;
      } else {
        double s_d = 0.0, ds_d = 0.0, d2s_d = 0.0;
        nf_rescale_derivs_dev<double>(r_d, s_d, ds_d, d2s_d);
        dst[0] = static_cast<T>(log1p(r_d));
        dst[1] = static_cast<T>(ux_d * s_d);
        dst[2] = static_cast<T>(uy_d * s_d);
        dst[3] = static_cast<T>(uz_d * s_d);
      }
      if (fp.zora_features)
        nf_zora_features(fp, I, r, ux, uy, uz, dst);
    } else {
      constexpr T k2Pi = static_cast<T>(kTwoPiNf);
      T s_frac[3];
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        s_frac[m] = static_cast<T>(fp.inv_lattice[3 * m + 0]) * ux + static_cast<T>(fp.inv_lattice[3 * m + 1]) * uy +
                    static_cast<T>(fp.inv_lattice[3 * m + 2]) * uz;
      }
      const std::size_t off = fp.include_r_ae ? 1 : 0;
      if (fp.include_r_ae) {
        T a_v[3], b_v[3];
#pragma unroll
        for (int m = 0; m < 3; ++m) {
          T sn = T(0), cs = T(0);
          nf_sincos(k2Pi * s_frac[m], &sn, &cs);
          a_v[m] = T(1) - cs;
          b_v[m] = sn;
        }
        T q = T(0);
#pragma unroll
        for (int m = 0; m < 3; ++m) {
#pragma unroll
          for (int n = 0; n < 3; ++n) {
            q += static_cast<T>(fp.metric[3 * m + n]) * (a_v[m] * a_v[n] + b_v[m] * b_v[n]);
          }
        }
        const T rho = (T(1) / k2Pi) * nf_sqrt(nf_fmax(q, T(0)));
        dst[0] = fp.rescale_inputs ? nf_log1p(rho) : rho;
      }
#pragma unroll
      for (int m = 0; m < 3; ++m) {
        T sn = T(0), cs = T(0);
        nf_sincos(k2Pi * s_frac[m], &sn, &cs);
        dst[off + m] = sn;
        dst[off + 3 + m] = cs;
      }
    }
  }
}

template <typename T, bool CoreRbf = false>
__global__ void build_upair_rbf_primal_kernel(std::size_t B_c,
                                              std::size_t ne,
                                              std::size_t n_upairs,
                                              const T* d_R,
                                              const T* d_spins,
                                              T* pair_f_u_out,
                                              T* pair_d1_u_out = nullptr,
                                              std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t up_tot = idx >> 5;
  if (up_tot >= B_c * n_upairs)
    return;
  const int m = static_cast<int>(idx & 31);
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_offset + (up_tot % n_upairs);
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up, ne, i, j);

  const bool same = (d_spins[i] * d_spins[j] > T(0));
  const int off = same ? 0 : static_cast<int>(kNumRbfPerSpin);
  const int k = m - off;
  if (k < 0 || k >= static_cast<int>(kNumRbfPerSpin)) {
    pair_f_u_out[idx] = T(0);
    return;
  }
  const T* ri = d_R + (b * ne + i) * 3;
  const T* rj = d_R + (b * ne + j) * 3;
  const T vx = rj[0] - ri[0];
  const T vy = rj[1] - ri[1];
  const T vz = rj[2] - ri[2];
  const T u = vx * vx + vy * vy + vz * vz;
  T val = T(0), d1 = T(0);
  eval_rbf_single_dev<T, CoreRbf>(k, u, val, pair_d1_u_out ? &d1 : nullptr, nullptr);
  pair_f_u_out[idx] = val;
  if (pair_d1_u_out != nullptr) {
    pair_d1_u_out[up_tot * kNumRbfPerSpin + static_cast<std::size_t>(k)] = d1;
  }
}

template <typename T>
void launch_build_upair_rbf_primal(CudaContext& ctx,
                                   std::size_t B_c,
                                   std::size_t ne,
                                   std::size_t n_upairs,
                                   const T* d_R,
                                   const T* d_spins,
                                   T* pair_f_u_out,
                                   T* pair_d1_u_out,
                                   std::size_t up_offset,
                                   bool core_rbf) {
  const unsigned int blks = static_cast<unsigned int>((B_c * n_upairs * 32 + 255) / 256);
  if (core_rbf) {
    build_upair_rbf_primal_kernel<T, true>
        <<<blks, 256, 0, ctx.stream()>>>(B_c, ne, n_upairs, d_R, d_spins, pair_f_u_out, pair_d1_u_out, up_offset);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    build_upair_rbf_primal_kernel<T, false>
        <<<blks, 256, 0, ctx.stream()>>>(B_c, ne, n_upairs, d_R, d_spins, pair_f_u_out, pair_d1_u_out, up_offset);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
}

template <typename T>
__global__ void deinterleave_spins_ga_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t ns0,
                                             std::size_t s1,
                                             std::size_t ns1,
                                             std::size_t d_g,
                                             std::size_t d_a,
                                             const T* g_in,
                                             const T* a_in,
                                             T* g_spin_out,
                                             T* a_spin_out) {
  const std::size_t tot_c = d_g + d_a;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * tot_c)
    return;
  const std::size_t c = idx % tot_c;
  const std::size_t bi = idx / tot_c;
  const std::size_t b = bi / ne;
  const std::size_t ig = bi % ne;
  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t dst_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  if (c < d_g) {
    g_spin_out[dst_row * d_g + c] = g_in[bi * d_g + c];
  } else {
    a_spin_out[dst_row * d_a + (c - d_g)] = a_in[bi * d_a + (c - d_g)];
  }
}

template <typename T>
__global__ void fuse_iso_env_plr_primal_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t na,
                                               std::size_t ns0,
                                               std::size_t s1,
                                               std::size_t ns1,
                                               std::size_t k_tot,
                                               std::size_t rank,
                                               bool is_null_env,
                                               const T* pi0,
                                               const T* sig0,
                                               const T* pi1,
                                               const T* sig1,
                                               const T* r_ae_all,
                                               const T* olr_spin,
                                               T* plr_out) {
  const std::size_t mr = k_tot * rank;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * mr)
    return;
  const std::size_t col = idx % mr;
  const std::size_t bi = idx / mr;
  const std::size_t b = bi / ne;
  const std::size_t ig = bi % ne;
  const std::size_t k = col / rank;
  const std::size_t r = col % rank;

  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t src_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const T lv = olr_spin[src_row * mr + col];
  double ev = 1.0;
  if (!is_null_env) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + bi * na;
    ev = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * mr + col;
      ev = fma(static_cast<double>(pi[pm]), exp(-static_cast<double>(sig[pm]) * static_cast<double>(r_ae[I])), ev);
    }
  }
  plr_out[((b * k_tot + k) * ne + ig) * rank + r] = static_cast<T>(static_cast<double>(lv) * ev);
}

template <typename T, typename OutT = T>
__global__ void fuse_iso_env_1e_and_lowrank_A_primal_kernel(std::size_t B_c,
                                                            std::size_t ne,
                                                            std::size_t na,
                                                            std::size_t ns0,
                                                            std::size_t s1,
                                                            std::size_t ns1,
                                                            std::size_t k_tot,
                                                            std::size_t rank,
                                                            bool is_null_env,
                                                            const T* o1_spin,
                                                            const T* bias0,
                                                            const T* bias1,
                                                            const T* pi0,
                                                            const T* sig0,
                                                            const T* pi1,
                                                            const T* sig1,
                                                            const T* r_ae_all,
                                                            const T* plr_in,
                                                            const T* v_mat,
                                                            OutT* full_A_out,
                                                            std::size_t k_offset = 0,
                                                            std::size_t k_full = 0) {
  const std::size_t k_all = (k_full > 0) ? k_full : k_tot;
  const std::size_t m1_tile = k_tot * ne;
  const std::size_t m1_full = k_all * ne;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_tot * ne * ne)
    return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t ig = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;
  const std::size_t k_glob = k_offset + k;

  const std::size_t col_tile = k * ne + j;
  const std::size_t col_full = k_glob * ne + j;
  const bool ch1 = (ns1 > 0 && ig >= s1);
  const std::size_t src_row = ch1 ? (B_c * ns0 + b * ns1 + (ig - s1)) : (b * ns0 + ig);
  const T* bias = ch1 ? bias1 : bias0;
  const OutT lv = static_cast<OutT>(o1_spin[src_row * m1_tile + col_tile]) +
                  (bias != nullptr ? static_cast<OutT>(bias[col_full]) : OutT(0));
  OutT ev = OutT(1);
  if (!is_null_env) {
    const T* pi = ch1 ? pi1 : pi0;
    const T* sig = ch1 ? sig1 : sig0;
    const T* r_ae = r_ae_all + (b * ne + ig) * na;
    ev = OutT(0);
    for (std::size_t I = 0; I < na; ++I) {
      const std::size_t pm = I * m1_full + col_full;
      if constexpr (std::is_same_v<OutT, double>) {
        ev = fma(static_cast<double>(pi[pm]), exp(-static_cast<double>(sig[pm]) * static_cast<double>(r_ae[I])), ev);
      } else {
        ev = nf_fma(pi[pm], nf_exp(-sig[pm] * r_ae[I]), ev);
      }
    }
  }
  OutT acc = lv * ev;
  const T* p_row = plr_in + ((b * k_all + k_glob) * ne + ig) * rank;
  const T* v_k = v_mat + k_glob * rank * ne;
  for (std::size_t r = 0; r < rank; ++r) {
    if constexpr (std::is_same_v<OutT, double>) {
      acc = fma(static_cast<double>(p_row[r]), static_cast<double>(v_k[r * ne + j]), acc);
    } else {
      acc = nf_fma(p_row[r], v_k[r * ne + j], acc);
    }
  }
  full_A_out[idx] = acc;
}

__global__ void scatter_det_primal_tile_kernel(std::size_t B_c,
                                               std::size_t k_tot,
                                               std::size_t k_offset,
                                               std::size_t k_len,
                                               const double* signs_tile,
                                               const double* logdets_tile,
                                               double* signs_out,
                                               double* logdets_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_len)
    return;
  const std::size_t b = idx / k_len;
  const std::size_t kl = idx % k_len;
  const std::size_t dst = b * k_tot + k_offset + kl;
  signs_out[dst] = signs_tile[idx];
  logdets_out[dst] = logdets_tile[idx];
}

__global__ void scatter_det_jet_tile_kernel(std::size_t B_c,
                                            std::size_t k_tot,
                                            std::size_t k_offset,
                                            std::size_t k_len,
                                            std::size_t D,
                                            const double* signs_tile,
                                            const double* logdets_tile,
                                            const double* dlog_tile,
                                            const double* llog_tile,
                                            double* signs_out,
                                            double* logdets_out,
                                            double* dlog_out,
                                            double* llog_out) {
  const std::size_t stride = D + 3;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_len * stride)
    return;
  const std::size_t f = idx % stride;
  const std::size_t m_tile = idx / stride;
  const std::size_t b = m_tile / k_len;
  const std::size_t kl = m_tile % k_len;
  const std::size_t m_dst = b * k_tot + k_offset + kl;
  if (f < D) {
    dlog_out[m_dst * D + f] = dlog_tile[m_tile * D + f];
  } else if (f == D) {
    signs_out[m_dst] = signs_tile[m_tile];
  } else if (f == D + 1) {
    logdets_out[m_dst] = logdets_tile[m_tile];
  } else {
    llog_out[m_dst] = llog_tile[m_tile];
  }
}

// Short bottleneck projections feed a cancellation-sensitive Slater sum.
// Keep a fixed dot-product order and round only once, independent of batch size.
__global__ void bottleneck_orbital_projection(const float* x,
                                              const float* w,
                                              float* y,
                                              std::size_t count,
                                              std::size_t k,
                                              std::size_t n) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  double sum = 0.0;
  for (std::size_t j = 0; j < k; ++j) {
    sum = fma(static_cast<double>(x[(i / n) * k + j]), static_cast<double>(w[j * n + i % n]), sum);
  }
  y[i] = static_cast<float>(sum);
}

template <typename T>
__global__ void build_nj_pctx_upair_primal_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t n_upairs,
                                                  std::size_t d_u,
                                                  const T* pair_f_u,
                                                  const T* u_ctx,
                                                  T* pctx_u_out,
                                                  std::size_t up_offset = 0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  if (idx >= B_c * n_upairs * pair_in)
    return;
  const std::size_t c = idx % pair_in;
  const std::size_t up_tot = idx / pair_in;
  if (c < kPairFeatDim) {
    pctx_u_out[idx] = pair_f_u[up_tot * kPairFeatDim + c];
    return;
  }
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_offset + (up_tot % n_upairs);
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up, ne, i, j);
  if (c < kPairFeatDim + d_u) {
    const std::size_t u_c = c - kPairFeatDim;
    pctx_u_out[idx] = T(0.5) * (u_ctx[(b * ne + i) * d_u + u_c] + u_ctx[(b * ne + j) * d_u + u_c]);
  } else {
    const std::size_t u_c = c - kPairFeatDim - d_u;
    const T diff = u_ctx[(b * ne + i) * d_u + u_c] - u_ctx[(b * ne + j) * d_u + u_c];
    pctx_u_out[idx] = T(0.5) * diff * diff;
  }
}

template <typename T>
__global__ void mb_jastrow_fwd_bwd_valgrad_kernel(std::size_t B_c,
                                                  std::size_t ne,
                                                  std::size_t d_h,
                                                  T* __restrict__ h_inout,
                                                  const T* __restrict__ b1,
                                                  const T* __restrict__ w2,
                                                  T* __restrict__ log_abs_io) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t total = ne * d_h;
  T* h_b = h_inout + b * total;
  double acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < total; idx += 128) {
    const std::size_t c = idx % d_h;
    const T tv = nf_tanh(h_b[idx] + b1[c]);
    const T w2c = w2[c];
    acc += static_cast<double>(w2c) * static_cast<double>(tv);
    h_b[idx] = w2c * (T(1) - tv * tv);
  }
  if (log_abs_io != nullptr) {
    acc = warp_sum_nf<double>(acc);
    __shared__ double s_warp[4];
    if ((tid & 31) == 0)
      s_warp[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
      log_abs_io[b] =
          static_cast<T>(static_cast<double>(log_abs_io[b]) + s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]);
    }
  }
}

template <typename T>
__global__ void pack_dbias_to_upair_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t n_upairs,
                                           std::size_t H,
                                           const T* dB_ordered,
                                           T* d_b_u_all,
                                           std::size_t bias_ld,
                                           std::size_t bias_col0) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_upairs * H)
    return;
  const std::size_t h = idx % H;
  const std::size_t up_tot = idx / H;
  const std::size_t b = up_tot / n_upairs;
  const std::size_t up = up_tot % n_upairs;
  std::size_t i = 0, j = 0;
  unpack_upair_dev(up, ne, i, j);
  const T db_ij = dB_ordered[((b * ne + i) * ne + j) * H + h];
  const T db_ji = dB_ordered[((b * ne + j) * ne + i) * H + h];
  d_b_u_all[up_tot * bias_ld + bias_col0 + h] = db_ij + db_ji;
}

template <typename T>
__global__ void iso_env_atom_vjp_kernel(std::size_t rows,
                                        std::size_t ne,
                                        std::size_t s0,
                                        std::size_t ns,
                                        std::size_t na,
                                        std::size_t channels,
                                        const T* o,
                                        const T* dy,
                                        const T* pi,
                                        const T* sigma,
                                        ConstDeviceJetView<T> rae,
                                        T* radial) {
  const std::size_t pair = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (pair >= rows * na)
    return;
  const std::size_t row = pair / na;
  const std::size_t atom = pair % na;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  const T r = rae.val_ptr(be)[atom];
  const int lane = threadIdx.x & 31;
  T sum = T(0);
  for (std::size_t m = lane; m < channels; m += 32) {
    const T de = dy[row * channels + m] * o[row * channels + m];
    const T sig = sigma[atom * channels + m];
    sum = nf_fma(de, -sig * pi[atom * channels + m] * nf_exp(-sig * r), sum);
  }
  sum = warp_sum_nf(sum);
  if (lane == 0)
    radial[pair] = sum;
}

template <typename T>
__global__ void apply_iso_env_vjp_kernel(std::size_t ne,
                                         std::size_t s0,
                                         std::size_t ns,
                                         std::size_t na,
                                         std::size_t channels,
                                         const T* env,
                                         const T* dy,
                                         T* dx,
                                         ConstDeviceJetView<T> rae,
                                         const T* radial,
                                         T* grad) {
  const std::size_t row = blockIdx.x;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  for (std::size_t m = threadIdx.x; m < channels; m += blockDim.x) {
    dx[row * channels + m] = dy[row * channels + m] * env[row * channels + m];
  }
  if (threadIdx.x < 3 && radial) {
    const T* dr = rae.grad_ptr(be, threadIdx.x);
    T sum = T(0);
    for (std::size_t atom = 0; atom < na; ++atom) {
      sum = nf_fma(radial[row * na + atom], dr[atom], sum);
    }
    grad[be * 3 + threadIdx.x] += sum;
  }
}

// For the first-order coordinate path, evaluate each isotropic
// orbital envelope and its three Cartesian derivatives in the same atom loop.
template <typename T>
__global__ void iso_env_value_and_coord_kernel(std::size_t rows,
                                               std::size_t ne,
                                               std::size_t s0,
                                               std::size_t ns,
                                               std::size_t na,
                                               std::size_t channels,
                                               const T* pi,
                                               const T* sigma,
                                               ConstDeviceJetView<T> rae,
                                               T* value,
                                               T* coord) {
  const std::size_t q = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= rows * channels)
    return;
  const std::size_t row = q / channels;
  const std::size_t m = q % channels;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  const T* r = rae.val_ptr(be);
  const T* dr0 = rae.grad_ptr(be, 0);
  const T* dr1 = rae.grad_ptr(be, 1);
  const T* dr2 = rae.grad_ptr(be, 2);
  T v = T(0), d0 = T(0), d1 = T(0), d2 = T(0);
  for (std::size_t atom = 0; atom < na; ++atom) {
    const std::size_t pm = atom * channels + m;
    const T s = sigma[pm];
    const T weight = pi[pm];
    const T e = nf_exp(-s * r[atom]);
    v = nf_fma(weight, e, v);
    const T radial = (-s * weight) * e;
    d0 = nf_fma(radial, dr0[atom], d0);
    d1 = nf_fma(radial, dr1[atom], d1);
    d2 = nf_fma(radial, dr2[atom], d2);
  }
  value[q] = v;
  const std::size_t base = row * 3 * channels + m;
  coord[base] = d0;
  coord[base + channels] = d1;
  coord[base + 2 * channels] = d2;
}

template <typename T>
__global__ void apply_cached_iso_env_coord_kernel(std::size_t ne,
                                                  std::size_t s0,
                                                  std::size_t ns,
                                                  std::size_t channels,
                                                  const T* o,
                                                  const T* env,
                                                  const T* coord,
                                                  const T* dy,
                                                  T* dx,
                                                  T* grad) {
  const std::size_t row = blockIdx.x;
  const std::size_t be = (row / ns) * ne + s0 + row % ns;
  const std::size_t offset = row * channels;
  const T* v = coord + 3 * offset;
  T d0 = T(0), d1 = T(0), d2 = T(0);
  for (std::size_t m = threadIdx.x; m < channels; m += blockDim.x) {
    const T weight = dy[offset + m] * o[offset + m];
    dx[offset + m] = dy[offset + m] * env[offset + m];
    d0 = nf_fma(weight, v[m], d0);
    d1 = nf_fma(weight, v[channels + m], d1);
    d2 = nf_fma(weight, v[2 * channels + m], d2);
  }
  __shared__ T totals[3][4];
  const int lane = threadIdx.x & 31;
  d0 = warp_sum_nf(d0);
  d1 = warp_sum_nf(d1);
  d2 = warp_sum_nf(d2);
  if (lane == 0) {
    const int warp = threadIdx.x / 32;
    totals[0][warp] = d0;
    totals[1][warp] = d1;
    totals[2][warp] = d2;
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    const T* partial = totals[threadIdx.x];
    grad[3 * be + threadIdx.x] += (partial[0] + partial[1]) + (partial[2] + partial[3]);
  }
}

template <typename T>
void launch_iso_env_coord_vjp(CudaContext& ctx,
                              DeviceArena& arena,
                              std::size_t B_c,
                              std::size_t ne,
                              std::size_t s0,
                              std::size_t ns,
                              std::size_t na,
                              std::size_t channels,
                              bool null_env,
                              const T* o,
                              const T* env,
                              const T* dy,
                              T* dx,
                              const T* pi,
                              const T* sigma,
                              ConstDeviceJetView<T> rae,
                              T* grad) {
  const std::size_t rows = B_c * ns;
  if (null_env) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(dx, dy, rows * channels * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
    return;
  }
  DeviceArenaScope scratch(arena);
  T* radial = nullptr;
  if (na && grad) {
    radial = arena.alloc<T>(rows * na);
    iso_env_atom_vjp_kernel<T><<<static_cast<unsigned int>((rows * na + 3) / 4), 128, 0, ctx.stream()>>>(
        rows, ne, s0, ns, na, channels, o, dy, pi, sigma, rae, radial);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  apply_iso_env_vjp_kernel<T><<<static_cast<unsigned int>(rows), 128, 0, ctx.stream()>>>(ne, s0, ns, na, channels, env,
                                                                                         dy, dx, rae, radial, grad);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
__global__ void nj_dpctx_upair_to_du_kernel(std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t n_upairs,
                                            std::size_t d_u,
                                            const T* u_ctx,
                                            const T* dpctx_u,
                                            T* du_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_u)
    return;
  const std::size_t c = idx % d_u;
  std::size_t rem = idx / d_u;
  const std::size_t i = rem % ne;
  const std::size_t b = rem / ne;
  const std::size_t pair_in = kPairFeatDim + 2 * d_u;
  const T ui = u_ctx[(b * ne + i) * d_u + c];
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j) {
    if (j == i)
      continue;
    const std::size_t a = (i < j) ? i : j;
    const std::size_t b_e = (i < j) ? j : i;
    const std::size_t up = b * n_upairs + upair_index_dev(a, b_e, ne);
    const T uj = u_ctx[(b * ne + j) * d_u + c];
    const T ds = dpctx_u[up * pair_in + kPairFeatDim + c];
    const T dq = dpctx_u[up * pair_in + kPairFeatDim + d_u + c];
    acc += T(0.5) * ds + dq * (ui - uj);
  }
  du_out[idx] = acc;
}

template <typename T>
__global__ void copy_dpctx_pair_f_kernel(std::size_t n_rows, std::size_t pair_in, const T* dpctx, T* d_pair_f) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_rows * kPairFeatDim)
    return;
  const std::size_t r = idx / kPairFeatDim;
  const std::size_t c = idx % kPairFeatDim;
  d_pair_f[idx] = dpctx[r * pair_in + c];
}

// 1-warp-per-(b, i) fused coordinate VJP contraction over unordered pairs (`0 <= a < b_e < ne`):
template <typename T>
__global__ void accum_nf_coord_vjp_upair_warp_kernel(std::size_t B_c,
                                                     std::size_t ne,
                                                     std::size_t n_upairs,
                                                     std::size_t d1_in,
                                                     const T* d_R,
                                                     const T* d_spins,
                                                     const T* d_metric,
                                                     ConstDeviceJetView<T> feat_5p,
                                                     const T* d_feat,
                                                     const T* pair_d1_u,
                                                     const T* d_pair_f_u,
                                                     bool nj_enabled,
                                                     T nj_scale,
                                                     net::PairDamping<T> damping,
                                                     const T* nj_z_u,
                                                     T* grad_r_acc) {
  const std::size_t bi = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (bi >= B_c * ne)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;
  const std::size_t d_in = d1_in + 1;

  T g1e_0 = T(0), g1e_1 = T(0), g1e_2 = T(0);
  if (d1_in > 0 && d_feat != nullptr) {
    const T* df_i = d_feat + bi * d1_in;
    const T* fg0 = feat_5p.grad_ptr(b, 0) + i * d_in;
    const T* fg1 = feat_5p.grad_ptr(b, 1) + i * d_in;
    const T* fg2 = feat_5p.grad_ptr(b, 2) + i * d_in;
    for (std::size_t c = lane; c < d1_in; c += 32) {
      const T df = df_i[c];
      g1e_0 = nf_fma(df, fg0[c], g1e_0);
      g1e_1 = nf_fma(df, fg1[c], g1e_1);
      g1e_2 = nf_fma(df, fg2[c], g1e_2);
    }
  }
  const T s1e_0 = warp_sum_nf<T>(g1e_0);
  const T s1e_1 = warp_sum_nf<T>(g1e_1);
  const T s1e_2 = warp_sum_nf<T>(g1e_2);

  T euc_0 = T(0), euc_1 = T(0), euc_2 = T(0);
  if (n_upairs > 0 && d_pair_f_u != nullptr && pair_d1_u != nullptr) {
    const T* ri = d_R + bi * 3;
    const T rix = ri[0], riy = ri[1], riz = ri[2];
    const T sp_i = d_spins[i];
    for (std::size_t j = lane; j < ne; j += 32) {
      if (j == i)
        continue;
      const std::size_t a = (i < j) ? i : j;
      const std::size_t b_e = (i < j) ? j : i;
      const std::size_t up_tot = b * n_upairs + upair_index_dev(a, b_e, ne);

      const T* rj = d_R + (b * ne + j) * 3;
      const T dx = rix - rj[0];
      const T dy = riy - rj[1];
      const T dz = riz - rj[2];

      const std::size_t off = (sp_i * d_spins[j] > T(0)) ? 0 : kNumRbfPerSpin;
      const T* dpf = d_pair_f_u + up_tot * kPairFeatDim + off;
      const T* d1 = pair_d1_u + up_tot * kNumRbfPerSpin;
      T du_coeff = T(0);
#pragma unroll
      for (std::size_t m = 0; m < kNumRbfPerSpin; ++m) {
        du_coeff = nf_fma(dpf[m], d1[m], du_coeff);
      }

      if (nj_enabled && nj_z_u != nullptr) {
        const T u_sq = dx * dx + dy * dy + dz * dz;
        const auto radial = damping.eval(nj_scale, u_sq);
        const T g1 = radial.first;
        du_coeff = nf_fma(nf_tanh(nj_z_u[up_tot]), g1, du_coeff);
      }

      euc_0 = nf_fma(du_coeff, T(2) * dx, euc_0);
      euc_1 = nf_fma(du_coeff, T(2) * dy, euc_1);
      euc_2 = nf_fma(du_coeff, T(2) * dz, euc_2);
    }
  }

  const T pe0 = warp_sum_nf<T>(euc_0);
  const T pe1 = warp_sum_nf<T>(euc_1);
  const T pe2 = warp_sum_nf<T>(euc_2);

  if (lane == 0) {
    T pm0 = pe0, pm1 = pe1, pm2 = pe2;
    if (d_metric != nullptr) {
      const T* Li = d_metric + bi * 9;
      pm0 = Li[0] * pe0 + Li[3] * pe1 + Li[6] * pe2;
      pm1 = Li[1] * pe0 + Li[4] * pe1 + Li[7] * pe2;
      pm2 = Li[2] * pe0 + Li[5] * pe1 + Li[8] * pe2;
    }
    T* dst = grad_r_acc + bi * 3;
    dst[0] += s1e_0 + pm0;
    dst[1] += s1e_1 + pm1;
    dst[2] += s1e_2 + pm2;
  }
}

}  // namespace

namespace detail_nf {
template <typename T>
void evict_se_cache(const T* d_params) {
  nf_se::evict_se_cache_for_params<T>(d_params);
}
template void evict_se_cache<float>(const float*);
template void evict_se_cache<double>(const double*);
}  // namespace detail_nf

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext& ctx,
                                                DeviceArena& arena,
                                                std::size_t B_c,
                                                const T* d_R_c,
                                                T* d_sign_c,
                                                T* d_log_abs_c,
                                                bool all_states,
                                                std::size_t state_stride) const {
  DeviceArenaScope scope(arena);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const bool use_attn_fwd_fast =
      ((cfg_.qk_dim == 32 && cfg_.heads_dim == 32) || (cfg_.qk_dim == 48 && cfg_.heads_dim == 48) ||
       (cfg_.qk_dim == 64 && cfg_.heads_dim == 64)) &&
      nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);

  const bool env_1e_iso_or_null = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                   lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool env_lr_iso_or_null = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                   lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool fast_iso_orb = env_1e_iso_or_null && env_lr_iso_or_null;

  T* d_ae = (!fast_iso_orb && na > 0) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  DeviceMatrixView<T> g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  const std::size_t M_mats = B_c * k_tot;
  double* signs_k = arena.alloc<double>(M_mats);
  double* logdets_k = arena.alloc<double>(M_mats);
  T* j_mb = (lay_.mbj.enabled && d_log_abs_c != nullptr) ? arena.alloc<T>(B_c) : nullptr;

  {
    DeviceArenaScope pre_jastrow_scope(arena);
    DeviceMatrixView<T> a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

    {
      DeviceArenaScope backbone_scope(arena);
      DeviceMatrixView<T> g0 = (cfg_.num_layers > 0) ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g;
      {
        DeviceArenaScope feat_scope(arena);
        DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
        if (fast_iso_orb) {
          build_1e_feat_and_rae_primal_kernel<T>
              <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec, d_z_scales_.data()), d_R_c, d_atoms_.data(),
                  d_spins_.data(), d_r_ae, feat.data());
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          if (na > 0) {
            detail_nf::launch_build_raw_ae_only<T>(ctx, B_c, ne, na, d_R_c, d_atoms_.data(), d_ae, d_r_ae);
          }
          detail_nf::launch_build_1e_feat_with_spin_primal<T>(
              ctx, B_c, detail::GpuFeatureParams::from_spec(lay_.feat_spec, d_z_scales_.data()), d_ae, d_r_ae,
              d_spins_.data(), feat.data());
        }
        blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
      }

      // Unordered-pair RBFs + single fused projection for ALL attention layers (`pair_f_u` freed immediately!)
      std::size_t h_tot = 0;
      T* b_u_all_ptr = nullptr;
      if (n_upairs > 0 && cfg_.num_layers > 0) {
        h_tot = H * (1 + lay_.dense_attn.size());
        DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(arena, B_c * n_upairs, h_tot);
        {
          DeviceArenaScope rbf_scope(arena);
          DeviceMatrixView<T> pair_f_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
          launch_build_upair_rbf_primal<T>(ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(), pair_f_u.data(), nullptr, 0,
                                           cfg_.use_core_rbf());
          std::size_t packed_h_tot = 0;
          const T* pair_w_cat = detail_nf::build_packed_pair_weights<T>(ctx, arena, lay_, H, P, packed_h_tot);
          blas::gemm<T>(ctx, pair_f_u, ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, packed_h_tot), b_u_all);
        }
        b_u_all_ptr = b_u_all.data();
      }

      // Pack wide `[q_w*inv_sqrt_qk | k_w | v_w]` (L0) & `[q_w*inv_sqrt_qk | k_w | v_w | w_ga]` (dense)
      // to fuse 11 small GEMMs on `g` down to 3 wide GEMMs!
      const std::size_t l0_cols = 2 * d_qk + d_a;
      const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
      T* w_l0_qkv = nullptr;
      if (cfg_.num_layers > 0) {
        const auto& a0 = lay_.attn_l0;
        w_l0_qkv = arena.alloc<T>(d_g * l0_cols);
        detail_nf::launch_pack_qkv_weights<T>(ctx, d_g, d_qk, d_qk, d_a, 0, P + a0.q_w.off_w, inv_sqrt_qk,
                                              P + a0.k_w.off_w, P + a0.v_w.off_w, nullptr, w_l0_qkv);
      }
      std::vector<T*> w_dn_qkvga(lay_.dense_attn.size(), nullptr);
      for (std::size_t d = 0; d < lay_.dense_attn.size(); ++d) {
        const auto& da = lay_.dense_attn[d];
        const auto& dm = lay_.dense_mlp[d];
        w_dn_qkvga[d] = arena.alloc<T>(d_g * dn_cols);
        detail_nf::launch_pack_qkv_weights<T>(ctx, d_g, d_qk, d_qk, d_a, d_a, P + da.q_w.off_w, inv_sqrt_qk,
                                              P + da.k_w.off_w, P + da.v_w.off_w, P + dm.w_ga.off_w, w_dn_qkvga[d]);
      }

      const std::size_t max_qkv_cols = lay_.dense_attn.empty() ? l0_cols : dn_cols;
      T* qkv_buf = (cfg_.num_layers > 0) ? arena.alloc<T>(B_c * ne * max_qkv_cols) : nullptr;
      const bool any_out_proj = (cfg_.num_layers > 0) && (lay_.attn_l0.has_out_proj ||
                                                          std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                                                                      [](const auto& da) { return da.has_out_proj; }));
      DeviceMatrixView<T> tmp_attn_o =
          any_out_proj ? make_device_arena_matrix<T>(arena, B_c * ne, d_a) : DeviceMatrixView<T>{};

      const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
      const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
      const std::size_t smem_attn_p = 4 * ne * sizeof(T);

      std::size_t d_idx = 0;
      for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
        DeviceMatrixView<T> g_in = (t == 0) ? g0 : g;
        const std::size_t n_mlp = lay_.mlp[t].size();
        if (n_mlp == 0 && t == 0) {
          FERMINET_CUDA_CHECK(
              cudaMemcpyAsync(g.data(), g0.data(), g.size() * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
        }
        {
          DeviceArenaScope mlp_scope(arena);
          DeviceMatrixView<T> z = g_in;
          for (std::size_t p = 0; p < n_mlp; ++p) {
            const auto& mr = lay_.mlp[t][p];
            DeviceMatrixView<T> zn = make_device_arena_matrix<T>(arena, B_c * ne, mr.out_dim);
            blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
            if (p + 1 < n_mlp) {
              detail_nf::launch_tanh_bias_nf<T>(ctx, zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
              z = zn;
            } else {
              const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
              const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
              detail_nf::launch_fused_tanh_res_g0_rmsnorm_primal_warp<T>(ctx, g_in.data(), zn.data(), P + mr.off_b,
                                                                         g0.data(), gs_ptr, ns_ptr, nullptr, nullptr,
                                                                         g.data(), B_c * ne, d_g);
            }
          }
        }

        if (t == 0) {
          blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                        DeviceMatrixView<T>(qkv_buf, B_c * ne, l0_cols));
          T* l0_dst = lay_.attn_l0.has_out_proj ? tmp_attn_o.data() : a.data();
          if (use_attn_fwd_fast) {
            nf_valgrad_fast::launch_attn_fwd_smem<T>(
                ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk, qkv_buf + 2 * d_qk, l0_cols,
                l0_cols, l0_cols, b_u_all_ptr, h_tot, 0, l0_dst, false, nullptr, /*bias_head_major=*/false);
          } else {
            detail_nf::launch_biased_attention_primal_strided<T>(
                ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                qkv_buf + 2 * d_qk, b_u_all_ptr, h_tot, 0, l0_dst, false, nullptr, l0_cols, l0_cols, l0_cols);
          }
          if (lay_.attn_l0.has_out_proj) {
            blas::gemm<T>(ctx, tmp_attn_o, ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a), a);
          }
          if (cfg_.use_l0_residual) {
            if (lay_.attn_l0.has_res_proj) {
              blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), a, T(1), T(1));
            } else {
              blas::axpy<T>(ctx, a.size(), T(1), g.data(), a.data());
            }
          }
          if (cfg_.use_layer_norm) {
            detail_nf::launch_rmsnorm_primal_warp<T>(ctx, a.data(), P + lay_.norm_a0.off, a.data(), B_c * ne, d_a);
          }
        } else if (d_idx < lay_.dense_steps.size() && lay_.dense_steps[d_idx] == t) {
          const auto& da = lay_.dense_attn[d_idx];
          blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                        DeviceMatrixView<T>(qkv_buf, B_c * ne, dn_cols));
          if (da.is_dense_v) {
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a, d_a, T(1), a.data(),
                          d_a, P + da.v_w_a.off_w, d_a, T(1), qkv_buf + 2 * d_qk, dn_cols);
          } else {
            blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_qk, d_a, inv_sqrt_qk,
                          a.data(), d_a, P + da.q_w_a.off_w, d_qk, T(1), qkv_buf, dn_cols);
          }
          if (da.has_out_proj) {
            if (use_attn_fwd_fast) {
              nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf,
                                                       qkv_buf + d_qk, qkv_buf + 2 * d_qk, dn_cols, dn_cols, dn_cols,
                                                       b_u_all_ptr, h_tot, (1 + d_idx) * H, tmp_attn_o.data(), false,
                                                       nullptr, /*bias_head_major=*/false);
            } else {
              detail_nf::launch_biased_attention_primal_strided<T>(
                  ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                  qkv_buf + 2 * d_qk, b_u_all_ptr, h_tot, (1 + d_idx) * H, tmp_attn_o.data(), false, nullptr, dn_cols,
                  dn_cols, dn_cols);
            }
            blas::gemm<T>(ctx, tmp_attn_o, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), a, T(1), T(1));
          } else {
            if (use_attn_fwd_fast) {
              nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf,
                                                       qkv_buf + d_qk, qkv_buf + 2 * d_qk, dn_cols, dn_cols, dn_cols,
                                                       b_u_all_ptr, h_tot, (1 + d_idx) * H, a.data(), true, nullptr,
                                                       /*bias_head_major=*/false);
            } else {
              detail_nf::launch_biased_attention_primal_strided<T>(
                  ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_buf, qkv_buf + d_qk,
                  qkv_buf + 2 * d_qk, b_u_all_ptr, h_tot, (1 + d_idx) * H, a.data(), true, nullptr, dn_cols, dn_cols,
                  dn_cols);
            }
          }

          const auto& dm = lay_.dense_mlp[d_idx];
          T* ga_slice = qkv_buf + 2 * d_qk + d_a;
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a, d_a, T(1), a.data(),
                        d_a, P + dm.w_aa.off_w, d_a, T(1), ga_slice, dn_cols);
          const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
          detail_nf::launch_fused_tanh_res_g0_rmsnorm_primal_warp<T>(ctx, a.data(), ga_slice, P + dm.off_b_a, nullptr,
                                                                     nullptr, ns_a, nullptr, nullptr, a.data(),
                                                                     B_c * ne, d_a, dn_cols);
          ++d_idx;
        }
      }
    }  // `backbone_scope` freed before Step 4 Determinants!

    if (j_mb != nullptr) {
      DeviceArenaScope mb_scope(arena);
      const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
      DeviceMatrixView<T> h_mb = make_device_arena_matrix<T>(arena, B_c * ne, d_h);
      blas::gemm<T>(ctx, a, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), h_mb);
      detail_nf::launch_mb_jastrow_sum_primal<T>(ctx, false, B_c, ne, d_h, h_mb.data(), P + lay_.mbj.off_b1,
                                                 P + lay_.mbj.w2.off_w, j_mb);
    }

    ScopedHighPrecisionMatmul hp_guard(ctx);
    const std::size_t n_ch = lay_.active_spin_counts.size();
    if (fast_iso_orb && n_ch >= 1 && n_ch <= 2 && lay_.active_spin_offsets[0] == 0) {
      const std::size_t ns0 = lay_.active_spin_counts[0];
      const std::size_t s1 = (n_ch == 2) ? lay_.active_spin_offsets[1] : ne;
      const std::size_t ns1 = (n_ch == 2) ? lay_.active_spin_counts[1] : 0;
      const std::size_t m1_full = k_tot * ne;
      const std::size_t mr = k_tot * rank;

      T* g_spin = arena.alloc<T>(B_c * ne * d_g);
      T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
      {
        DeviceArenaScope lr_scope(arena);
        T* a_spin = arena.alloc<T>(B_c * ne * d_a);
        deinterleave_spins_ga_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * (d_g + d_a) + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns0, s1, ns1, d_g, d_a, g.data(), a.data(), g_spin, a_spin);
        FERMINET_CUDA_LAUNCH_CHECK();

        T* olr_spin = arena.alloc<T>(B_c * ne * mr);
        const T* olr_w0 = nullptr;
        const T* olr_w1 = nullptr;
        long long olr_stride = -1LL;
        detail_nf::get_eff_olr_ptrs<T>(ctx, arena, cfg_, lay_, P, olr_w0, olr_w1, olr_stride);
        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, mr, d_a,
                                        T(1), a_spin, d_a, static_cast<long long>(B_c * ns0 * d_a), olr_w0, mr,
                                        olr_stride, T(0), olr_spin, mr, static_cast<long long>(B_c * ns0 * mr), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_spin + r_off * d_a, B_c * ns, d_a),
                          ConstDeviceMatrixView<T>(w_lr_ch, d_a, mr),
                          DeviceMatrixView<T>(olr_spin + r_off * mr, B_c * ns, mr));
            r_off += B_c * ns;
          }
        }

        const bool null_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
        const T* lr_pi0 =
            null_lr ? nullptr : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_sig0 =
            null_lr ? nullptr : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_pi1 = (null_lr || n_ch < 2)
                              ? nullptr
                              : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        const T* lr_sig1 = (null_lr || n_ch < 2)
                               ? nullptr
                               : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        fuse_iso_env_plr_primal_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * mr + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, na, ns0, s1, ns1, k_tot, rank, null_lr, lr_pi0, lr_sig0, lr_pi1, lr_sig1, d_r_ae, olr_spin,
                plr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }

      const bool null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
      const T* e1_pi0 = null_1e ? nullptr : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
      const T* e1_sig0 =
          null_1e ? nullptr : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
      const T* e1_pi1 =
          (null_1e || n_ch < 2) ? nullptr : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
      const T* e1_sig1 = (null_1e || n_ch < 2)
                             ? nullptr
                             : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
      const T* b0 = lay_.orbital_1e[0].has_bias ? (P + lay_.orbital_1e[0].off_b) : nullptr;
      const T* b1 = (n_ch == 2 && lay_.orbital_1e[1].has_bias) ? (P + lay_.orbital_1e[1].off_b) : nullptr;

      const T* lv_eff = detail_nf::get_eff_lv_ptr<T>(ctx, arena, cfg_, lay_, P);
      const std::size_t K_tile = (ne > 32 && k_tot > 4) ? 4 : k_tot;
      const bool use_dp_slater = std::is_same_v<T, float> && (ne <= 32);
      for (std::size_t k0 = 0; k0 < k_tot; k0 += K_tile) {
        DeviceArenaScope k_scope(arena);
        const std::size_t k_len = std::min(K_tile, k_tot - k0);
        const std::size_t m1_tile = k_len * ne;
        const std::size_t M_tile = B_c * k_len;
        double* full_A_dp = use_dp_slater ? arena.alloc<double>(M_tile * ne * ne) : nullptr;
        T* full_A_t = use_dp_slater ? nullptr : arena.alloc<T>(M_tile * ne * ne);
        {
          DeviceArenaScope o1_scope(arena);
          T* o1_spin_t = arena.alloc<T>(B_c * ne * m1_tile);
          if (n_ch == 2 && ns0 == ns1 && lay_.orbital_1e[1].off_w >= lay_.orbital_1e[0].off_w) {
            blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, m1_tile,
                                          d_g, T(1), g_spin, d_g, static_cast<long long>(B_c * ns0 * d_g),
                                          P + lay_.orbital_1e[0].off_w + k0 * ne, m1_full,
                                          static_cast<long long>(lay_.orbital_1e[1].off_w - lay_.orbital_1e[0].off_w),
                                          T(0), o1_spin_t, m1_tile, static_cast<long long>(B_c * ns0 * m1_tile), 2);
          } else {
            std::size_t r_off = 0;
            for (std::size_t ch = 0; ch < n_ch; ++ch) {
              const std::size_t ns = lay_.active_spin_counts[ch];
              blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(g_spin + r_off * d_g, B_c * ns, d_g),
                            ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w + k0 * ne, d_g, m1_tile, m1_full),
                            DeviceMatrixView<T>(o1_spin_t + r_off * m1_tile, B_c * ns, m1_tile));
              r_off += B_c * ns;
            }
          }
          if (use_dp_slater) {
            fuse_iso_env_1e_and_lowrank_A_primal_kernel<T, double>
                <<<static_cast<unsigned int>((M_tile * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, na, ns0, s1, ns1, k_len, rank, null_1e, o1_spin_t, b0, b1, e1_pi0, e1_sig0, e1_pi1,
                    e1_sig1, d_r_ae, plr, lv_eff, full_A_dp, k0, k_tot);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            fuse_iso_env_1e_and_lowrank_A_primal_kernel<T, T>
                <<<static_cast<unsigned int>((M_tile * ne * ne + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, na, ns0, s1, ns1, k_len, rank, null_1e, o1_spin_t, b0, b1, e1_pi0, e1_sig0, e1_pi1,
                    e1_sig1, d_r_ae, plr, lv_eff, full_A_t, k0, k_tot);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
        }
        double* signs_t = (k_len == k_tot) ? signs_k : arena.alloc<double>(M_tile);
        double* logdets_t = (k_len == k_tot) ? logdets_k : arena.alloc<double>(M_tile);
        if (use_dp_slater) {
          detail_nf::launch_nf_slogdet_and_inv<double>(ctx, arena, M_tile, ne, full_A_dp, signs_t, logdets_t, nullptr);
        } else {
          detail_nf::launch_nf_slogdet_and_inv<T>(ctx, arena, M_tile, ne, full_A_t, signs_t, logdets_t, nullptr);
        }
        if (k_len < k_tot) {
          scatter_det_primal_tile_kernel<<<static_cast<unsigned int>((M_tile + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, k_tot, k0, k_len, signs_t, logdets_t, signs_k, logdets_k);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    } else {
      T* full_A = arena.alloc<T>(B_c * k_tot * ne * ne);
      {
        DeviceArenaScope orb_scope(arena);
        const T* P_env = detail_nf::build_eff_params_if_needed<T>(ctx, arena, cfg_, lay_, num_params_, P);
        T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
        for (std::size_t ch = 0; ch < n_ch; ++ch) {
          DeviceArenaScope ch_scope(arena);
          const std::size_t ns = lay_.active_spin_counts[ch];
          const std::size_t s0 = lay_.active_spin_offsets[ch];
          const std::size_t m1 = k_tot * ne;
          const std::size_t mr = k_tot * rank;

          DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
          detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_g, g.data(), g_ch.data());
          DeviceMatrixView<T> o1_ch = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          const auto& o1 = lay_.orbital_1e[ch];
          blas::gemm<T>(ctx, g_ch, ConstDeviceMatrixView<T>(P + o1.off_w, d_g, m1), o1_ch);
          DeviceMatrixView<T> env1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env,
                                                             d_kpoints_.data(), d_ae, d_r_ae, env1);
          detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, ne, o1_ch.data(),
                                               o1.has_bias ? (P + o1.off_b) : nullptr, env1.data(), nullptr, full_A);

          DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
          detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_a, a.data(), a_ch.data());
          DeviceMatrixView<T> olr_ch = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          const auto& olr = lay_.orbital_lr[ch];
          blas::gemm<T>(ctx, a_ch, ConstDeviceMatrixView<T>(P_env + olr.off_w, d_a, mr), olr_ch);
          DeviceMatrixView<T> envr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env,
                                                             d_kpoints_.data(), d_ae, d_r_ae, envr);
          detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, rank, olr_ch.data(), nullptr, envr.data(),
                                               nullptr, plr);
        }
        detail_nf::launch_assemble_lowrank_A<T>(ctx, B_c, k_tot, ne, rank, nullptr, plr, P_env + lay_.off_lowrank_v,
                                                full_A);
      }
      detail_nf::launch_nf_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, nullptr);
    }
  }  // `pre_jastrow_scope` freed before Step 5 Jastrow!

  const bool fuse_simple_ee = (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !lay_.jas_spec.pbc_enabled &&
                               n_upairs > 0 && d_log_abs_c != nullptr);
  const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
  T* j_neural = nullptr;
  if (lay_.nj.enabled && n_upairs > 0) {
    j_neural = arena.alloc<T>(B_c);
    DeviceArenaScope nj_scope(arena);
    const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
    const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
    const std::size_t pair_in = kPairFeatDim + 2 * d_u;
    const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
    DeviceMatrixView<T> u_ctx = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
    blas::gemm<T>(ctx, g, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), u_ctx);
    DeviceMatrixView<T> z_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, 1);

    constexpr std::size_t kPairTile = 8192;
    for (std::size_t up0 = 0; up0 < n_upairs; up0 += kPairTile) {
      DeviceArenaScope tile_scope(arena);
      const std::size_t u_len = std::min(kPairTile, n_upairs - up0);
      DeviceMatrixView<T> pair_f_t = make_device_arena_matrix<T>(arena, B_c * u_len, kPairFeatDim);
      launch_build_upair_rbf_primal<T>(ctx, B_c, ne, u_len, d_R_c, d_spins_.data(), pair_f_t.data(), nullptr, up0,
                                       cfg_.use_core_rbf());
      DeviceMatrixView<T> pctx_t = make_device_arena_matrix<T>(arena, B_c * u_len, pair_in);
      build_nj_pctx_upair_primal_kernel<T>
          <<<static_cast<unsigned int>((B_c * u_len * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, u_len, d_u, pair_f_t.data(), u_ctx.data(), pctx_t.data(), up0);
      FERMINET_CUDA_LAUNCH_CHECK();
      DeviceMatrixView<T> h_t = make_device_arena_matrix<T>(arena, B_c * u_len, d_h);
      blas::gemm<T>(ctx, pctx_t, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), h_t);
      detail_nf::launch_tanh_bias_nf<T>(ctx, h_t.data(), P + lay_.nj.off_b1, h_t.data(), B_c * u_len, d_h);
      DeviceMatrixView<T> z_t = (u_len == n_upairs) ? z_u : make_device_arena_matrix<T>(arena, B_c * u_len, 1);
      blas::gemm<T>(ctx, h_t, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), z_t);
      if (u_len < n_upairs) {
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(z_u.data() + up0, n_upairs * sizeof(T), z_t.data(), u_len * sizeof(T),
                                              u_len * sizeof(T), B_c, cudaMemcpyDeviceToDevice, ctx.stream()));
      }
    }
    nf_jastrow_fast::launch_nj_damped_tanh_sum_upair_fast<T>(
        ctx, B_c, ne, n_upairs, static_cast<T>(cfg_.pair_jastrow_scale), damping, d_R_c, z_u.data(), j_neural, nullptr,
        fuse_simple_ee, jp.n_alpha, fuse_simple_ee ? (P + jp.off_ee_par) : nullptr,
        fuse_simple_ee ? (P + jp.off_ee_anti) : nullptr);
  } else if (fuse_simple_ee) {
    j_neural = arena.alloc<T>(B_c);
    nf_jastrow_fast::launch_nj_damped_tanh_sum_upair_fast<T>(
        ctx, B_c, ne, n_upairs, T(0), net::PairDamping<T>(1.0, 0.0), d_R_c, nullptr, j_neural, nullptr, true,
        jp.n_alpha, P + jp.off_ee_par, P + jp.off_ee_anti);
  }

  const T* det_log_w = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
  if (!all_states) {
    const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
    const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
    detail_nf::launch_combine_logsumexp_primal_vjp_warp<T>(ctx, false, B_c, k_tot, cfg_.determinants, ne, signs_k,
                                                           logdets_k, nullptr, nullptr, j_neural, s_scale, nullptr,
                                                           d_sign_c, d_log_abs_c, nullptr, s_idx, det_log_w);
    if (j_mb != nullptr) {
      blas::axpy<T>(ctx, B_c, T(1), j_mb, d_log_abs_c);
    }

    if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && d_log_abs_c != nullptr && !fuse_simple_ee) {
      detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, nullptr, d_log_abs_c, nullptr, nullptr);
    }
    if (lay_.has_en_jastrow && d_log_abs_c != nullptr && na > 0) {
      detail_nf::launch_eval_en_jastrow_primal_accum<T>(ctx, B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, d_log_abs_c);
    }
  } else {
    const bool need_j_extra =
        (d_log_abs_c != nullptr) &&
        (j_mb != nullptr || (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee) ||
         (lay_.has_en_jastrow && na > 0));
    T* j_extra = need_j_extra ? arena.alloc_zero<T>(B_c, ctx.stream()) : nullptr;
    if (j_extra != nullptr) {
      if (j_mb != nullptr) {
        blas::axpy<T>(ctx, B_c, T(1), j_mb, j_extra);
      }
      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, jp, P, d_R_c, nullptr, j_extra, nullptr, nullptr);
      }
      if (lay_.has_en_jastrow && na > 0) {
        detail_nf::launch_eval_en_jastrow_primal_accum<T>(ctx, B_c, ne, na, P + lay_.off_en_jastrow, d_r_ae, j_extra);
      }
    }
    for (std::size_t s = 0; s < lay_.num_states; ++s) {
      const double s_scale = (s < cfg_.state_scale.size()) ? cfg_.state_scale[s] : 0.0;
      T* s_out = (d_sign_c != nullptr) ? (d_sign_c + s * state_stride) : nullptr;
      T* l_out = (d_log_abs_c != nullptr) ? (d_log_abs_c + s * state_stride) : nullptr;
      detail_nf::launch_combine_logsumexp_primal_vjp_warp<T>(ctx, false, B_c, k_tot, cfg_.determinants, ne, signs_k,
                                                             logdets_k, nullptr, j_extra, j_neural, s_scale, nullptr,
                                                             s_out, l_out, nullptr, s, det_log_w);
    }
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_chunk(CudaContext& ctx,
                                           std::size_t B_c,
                                           const T* d_R_c,
                                           T* d_sign_c,
                                           T* d_log_abs_c) const {
  if (B_c == 0)
    return;
  ctx.bind_device();

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone) {
    eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }

  const std::size_t D = 3 * sys_.num_electrons();
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    const auto& bk = log_psi_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx && bk.scale == s_scale) {
      b_idx = b;
      break;
    }
  }

  // Call #1 for a new `(B_c, stream, prec, state)` key: claim free/LRU bucket & warm up arena eagerly!
  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumLogPsiBuckets; ++b) {
      if (log_psi_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (log_psi_buckets_[b].last_use < log_psi_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = log_psi_buckets_[victim];
    // The walker scheduler includes reusable slabs from the main arena. A new
    // graph needs its own storage, which may not fit during an optimizer step.
    const auto bytes_per_walker = this->walker_bytes_[this->Forward][0];
    const auto graph_budget = bk.arena.reusable_bytes() + ctx.free_and_total_vram().first / 2;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      DeviceArenaScope scope(ctx.arena());
      eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c);
      return;
    }
    if (bk.bc != 0 && bk.stream != nullptr && bk.stream != ctx.stream()) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
    }
    if (bk.staging_exec != nullptr) {
      (void)cudaGraphExecDestroy(bk.staging_exec);
      bk.staging_exec = nullptr;
    }
    bk.bc = 0;
    // Warm all optional output paths (`d_sign_c` & `d_log_abs_c` non-null) so later captures
    // never trigger a new `bk.arena` slab `cudaMalloc` inside `cudaStreamBeginCapture`.
    DeviceArenaScope warm_io_scope(ctx.arena());
    T* warm_sign = (d_sign_c != nullptr) ? d_sign_c : ctx.arena().template alloc<T>(B_c);
    T* warm_log = (d_log_abs_c != nullptr) ? d_log_abs_c : ctx.arena().template alloc<T>(B_c);
    eval_log_psi_chunk_impl(ctx, bk.arena, B_c, d_R_c, warm_sign, warm_log);
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++log_psi_lru_tick_;
    return;
  }

  auto& bk = log_psi_buckets_[b_idx];
  bk.last_use = ++log_psi_lru_tick_;

  // Fast path #1: hit one of the zero-copy direct pointer CUDA Graph slots (`0` `cudaMemcpyAsync`!)
  for (int i = 0; i < kNumDirectSlots; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c && slot.l_ptr == d_log_abs_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  // Fast path #2: populate an empty zero-copy direct slot and launch immediately!
  for (int i = 0; i < kNumDirectSlots; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      CudaGraphHandle graph;
      {
        CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
        eval_log_psi_chunk_impl(ctx, bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c);
        graph = cap.finish();
      }
      slot.exec = graph.instantiate();
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  // Fallback path #3 (distinct pointer triple beyond direct slots with identical `B_c`):
  if (bk.staging_exec == nullptr) {
    bk.staging_R.resize(B_c * D, false);
    bk.staging_sign.resize(B_c, false);
    bk.staging_log.resize(B_c, false);
    CudaGraphHandle graph;
    {
      CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
      eval_log_psi_chunk_impl(ctx, bk.arena, B_c, bk.staging_R.data(), bk.staging_sign.data(), bk.staging_log.data());
      graph = cap.finish();
    }
    bk.staging_exec = graph.instantiate();
  }

  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(bk.staging_R.data(), d_R_c, B_c * D * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaGraphLaunch(bk.staging_exec, ctx.stream()));
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_sign_c, bk.staging_sign.data(), B_c * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_log_abs_c, bk.staging_log.data(), B_c * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
}

template <typename T>
void GpuNodusFormer<T>::eval_log_psi_batch(CudaContext& ctx, std::size_t B, const T* d_R, T* d_sign, T* d_log_abs)
    const {
  if (B == 0)
    return;
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t auto_cap =
      (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : this->log_psi_chunk_size_));
  std::size_t chunk = (this->log_psi_chunk_size_ > 0) ? std::min(this->log_psi_chunk_size_, auto_cap) : auto_cap;
  const std::size_t lp_bytes = this->walker_bytes_[this->Forward][0];
  const bool calibrating = (lp_bytes == 0);
  std::size_t reusable = 0;
  for (const auto& b : log_psi_buckets_) {
    if (b.bc == chunk)
      reusable = std::max(reusable, b.arena.reusable_bytes());
  }
  this->walker_chunks(
      ctx, B, chunk, this->Forward, 0,
      [&](std::size_t b0, std::size_t B_c) {
        T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
        if (calibrating || B_c < this->last_chunks_[this->Forward]) {
          DeviceArenaScope tail_scope(ctx.arena());
          eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c);
        } else {
          eval_log_psi_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c);
        }
      },
      reusable);
}

template <typename T>
void GpuNodusFormer<T>::eval_states_log_psi_batch(CudaContext& ctx,
                                                  std::size_t B,
                                                  const T* d_R,
                                                  T* d_sign_s_x_b,
                                                  T* d_log_abs_s_x_b) const {
  if (B == 0)
    return;
  if (lay_.num_states <= 1) {
    eval_log_psi_batch(ctx, B, d_R, d_sign_s_x_b, d_log_abs_s_x_b);
    return;
  }
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t auto_cap =
      (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 80) ? 1024 : this->log_psi_chunk_size_));
  std::size_t chunk = (this->log_psi_chunk_size_ > 0) ? std::min(this->log_psi_chunk_size_, auto_cap) : auto_cap;
  this->walker_chunks(ctx, B, chunk, this->Forward, 1, [&](std::size_t b0, std::size_t B_c) {
    T* s_c = (d_sign_s_x_b != nullptr) ? (d_sign_s_x_b + b0) : nullptr;
    T* l_c = (d_log_abs_s_x_b != nullptr) ? (d_log_abs_s_x_b + b0) : nullptr;
    DeviceArenaScope scope(ctx.arena());
    eval_log_psi_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c,
                            /*all_states=*/true, /*state_stride=*/B);
  });
}

// =============================================================================
// 2. Fast O(1)-Plane Coordinate VJP (`eval_val_grad_batch`) for UNR-MALA / GHMC!
// =============================================================================

template <typename T>
void GpuNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext& ctx,
                                                 DeviceArena& arena,
                                                 std::size_t B_c,
                                                 const T* d_R_c,
                                                 T* d_sign_c,
                                                 T* d_log_abs_c,
                                                 T* d_grad_c,
                                                 const T* d_metric_c) const {
  DeviceArenaScope scope(arena);
  nf_valgrad_fast::VgStageProfiler prof(ctx);
  const std::size_t ne = sys_.num_electrons();
  const std::size_t na = sys_.num_atoms();
  const std::size_t D = 3 * ne;
  const std::size_t npairs = ne * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t d1_in = lay_.feat_spec.d1_in;
  const std::size_t d_in = d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const T inv_sqrt_qk = static_cast<T>(1.0 / std::sqrt(static_cast<double>(cfg_.qk_dim)));
  const T* P = d_params_.data();
  const auto fp = detail::GpuFeatureParams::from_spec(lay_.feat_spec, d_z_scales_.data());
  const std::size_t def_smem = ctx.props().shared_mem_per_block;

  const bool fast_obc = (d_metric_c == nullptr) && (fp.kind == 0);
  const bool env1_iso_or_null = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                 lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
  const bool envr_iso_or_null = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                 lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
  const std::size_t n_ch = lay_.active_spin_counts.size();
  const std::size_t n_tiles_iso = (n_ch >= 1) ? ((B_c * lay_.active_spin_counts[0] + 3) / 4 +
                                                 ((n_ch == 2) ? ((B_c * lay_.active_spin_counts[1] + 3) / 4) : 0))
                                              : 0;
  const bool fast_iso_orb = fast_obc && env1_iso_or_null && envr_iso_or_null && n_ch >= 1 && n_ch <= 2 &&
                            lay_.active_spin_offsets[0] == 0 && n_tiles_iso <= 65535 &&
                            ((16 * na + 4 * k_tot * rank) * sizeof(T) <= def_smem);
  const bool use_fast_coord_vjp = fast_obc && fast_iso_orb && ((7 * ne) * sizeof(T) + 256 <= def_smem);
  const bool fuse_simple_ee_in_coord =
      use_fast_coord_vjp && (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE) && !lay_.jas_spec.pbc_enabled;
  const bool use_attn_fwd_fast = nf_valgrad_fast::can_use_attn_fwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool use_attn_bwd_fast = nf_valgrad_fast::can_use_attn_bwd_smem<T>(ctx, ne, cfg_.qk_dim, cfg_.heads_dim);
  const bool use_bias_hm_fwd = use_attn_fwd_fast;
  const bool use_bias_hm_bwd = use_attn_bwd_fast;
  const bool use_fast_slater_inplace = nf_valgrad_fast::can_use_block_slogdet_invT_inplace<T>(ctx, ne);

  FERMINET_CUDA_CHECK(cudaMemsetAsync(d_grad_c, 0, B_c * D * sizeof(T), ctx.stream()));

  T* d_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na * 3) : nullptr;
  T* d_r_ae = (na > 0) ? arena.alloc<T>(B_c * ne * na) : nullptr;
  DeviceJetView<T> feat_5p;
  DeviceJetView<T> ae_loc_5p;
  DeviceJetView<T> rae_loc_5p;
  const bool use_lean_1e = fast_obc && fast_iso_orb && use_fast_coord_vjp;
  if (!use_lean_1e) {
    feat_5p = make_device_arena_jet<T>(arena, B_c, 3, ne, d_in);
    const auto needs_ae_grad = [](net::EnvelopeKind kind) {
      return kind != net::EnvelopeKind::kNull && kind != net::EnvelopeKind::kIsotropic;
    };
    if (needs_ae_grad(lay_.env_1e_spec.cfg.kind) || needs_ae_grad(lay_.env_lr_spec.cfg.kind)) {
      ae_loc_5p = make_device_arena_jet<T>(arena, B_c * ne, 3, na, 3);
    }
    rae_loc_5p = make_device_arena_jet<T>(arena, B_c * ne, 3, na, 1);
  }
  DeviceMatrixView<T> g0 = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  const auto atom_slots = std::max<std::size_t>(1, na);
  {
    DeviceArenaScope feat_scope(arena);
    DeviceMatrixView<T> feat = make_device_arena_matrix<T>(arena, B_c * ne, d_in);
    if (use_lean_1e) {
      nf_valgrad_fast::build_1e_feat_valgrad_obc_kernel<T>
          <<<static_cast<unsigned int>((B_c * ne * atom_slots + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, ne, na, fp, d_R_c, d_atoms_.data(), d_spins_.data(), feat.data(), d_ae, d_r_ae);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_nf::launch_build_1e_feat_with_spin_5p_jet<T>(ctx, true, B_c, fp, d_R_c, d_atoms_.data(), d_spins_.data(),
                                                          d_metric_c, feat_5p, ae_loc_5p, rae_loc_5p, feat.data(), d_ae,
                                                          d_r_ae);
    }
    blas::gemm<T>(ctx, feat, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d_in, d_g), g0);
  }
  prof.mark("1. 1e_feat + embed");

  std::size_t h_tot = 0;
  const T* pair_w_cat = nullptr;
  T* pair_f_u_ptr = nullptr;
  T* pair_d1_u_ptr = nullptr;
  if (n_upairs > 0) {
    DeviceMatrixView<T> pair_f_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
    pair_d1_u_ptr = arena.alloc<T>(B_c * n_upairs * kNumRbfPerSpin);
    const std::size_t rbf_smem = (4 * ne) * sizeof(T);
    if (rbf_smem <= def_smem && B_c <= 65535) {
      const std::size_t rbf_pb = std::min<std::size_t>(std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
                                                       std::max<std::size_t>(1, (ne + 15) / 16));
      const dim3 rbf_grid(static_cast<unsigned int>(rbf_pb), static_cast<unsigned int>(B_c));
      if (cfg_.use_core_rbf()) {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, true, true><<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c, d_spins_.data(),
            pair_f_u.data(), pair_d1_u_ptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nf_valgrad_fast::valgrad_build_upair_rbf_smem_kernel<T, true, false><<<rbf_grid, 256, rbf_smem, ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), d_R_c, d_spins_.data(),
            pair_f_u.data(), pair_d1_u_ptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      launch_build_upair_rbf_primal<T>(ctx, B_c, ne, n_upairs, d_R_c, d_spins_.data(), pair_f_u.data(), pair_d1_u_ptr,
                                       0, cfg_.use_core_rbf());
    }
    pair_f_u_ptr = pair_f_u.data();
    pair_w_cat = detail_nf::build_packed_pair_weights<T>(ctx, arena, lay_, H, P, h_tot);
  }
  prof.mark("2. upair_rbf + pack_w");

  // Pack wide `[q_w*inv_sqrt_qk | k_w | v_w]` (L0) and `[q_w*inv_sqrt_qk | k_w | v_w | w_ga]` (dense)
  // to fuse 11 skinny GEMMs -> 3 wide GEMMs in BOTH forward AND backward!
  const std::size_t l0_cols = 2 * d_qk + d_a;
  const std::size_t dn_cols = 2 * d_qk + 2 * d_a;
  T* w_l0_qkv = nullptr;
  if (cfg_.num_layers > 0) {
    const auto& a0 = lay_.attn_l0;
    w_l0_qkv = arena.alloc<T>(d_g * l0_cols);
    detail_nf::launch_pack_qkv_weights<T>(ctx, d_g, d_qk, d_qk, d_a, 0, P + a0.q_w.off_w, inv_sqrt_qk, P + a0.k_w.off_w,
                                          P + a0.v_w.off_w, nullptr, w_l0_qkv);
  }
  std::vector<T*> w_dn_qkvga(n_dense, nullptr);
  for (std::size_t d = 0; d < n_dense; ++d) {
    const auto& da = lay_.dense_attn[d];
    const auto& dm = lay_.dense_mlp[d];
    w_dn_qkvga[d] = arena.alloc<T>(d_g * dn_cols);
    detail_nf::launch_pack_qkv_weights<T>(ctx, d_g, d_qk, d_qk, d_a, d_a, P + da.q_w.off_w, inv_sqrt_qk,
                                          P + da.k_w.off_w, P + da.v_w.off_w, P + dm.w_ga.off_w, w_dn_qkvga[d]);
  }

  std::vector<std::vector<DeviceMatrixView<T>>> mlp_y(cfg_.num_layers);
  std::vector<DeviceMatrixView<T>> g_prenorm(cfg_.num_layers), g_post(cfg_.num_layers);

  T* qkv_l0 = nullptr;
  T* p0_probs = nullptr;
  DeviceMatrixView<T> a0_prenorm;
  if (cfg_.num_layers > 0) {
    qkv_l0 = arena.alloc<T>(B_c * ne * l0_cols);
    p0_probs = arena.alloc<T>(B_c * H * npairs);
    a0_prenorm = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  }
  DeviceMatrixView<T> a_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);

  std::vector<T*> qkv_dn(n_dense, nullptr);
  std::vector<T*> dp_probs(n_dense, nullptr);
  std::vector<DeviceMatrixView<T>> dm_tanh(n_dense), da_prenorm(n_dense);
  for (std::size_t d = 0; d < n_dense; ++d) {
    qkv_dn[d] = arena.alloc<T>(B_c * ne * dn_cols);
    dp_probs[d] = arena.alloc<T>(B_c * H * npairs);
    dm_tanh[d] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    da_prenorm[d] = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  }
  for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
    const std::size_t n_mlp = lay_.mlp[t].size();
    mlp_y[t].resize(n_mlp);
    g_prenorm[t] = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
    g_post[t] = cfg_.use_layer_norm ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : g_prenorm[t];
    for (std::size_t p = 0; p < n_mlp; ++p) {
      mlp_y[t][p] = make_device_arena_matrix<T>(arena, B_c * ne, lay_.mlp[t][p].out_dim);
    }
  }

  const unsigned int rn_blks = static_cast<unsigned int>((B_c * ne * 32 + 127) / 128);
  const unsigned int attn_warp_blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
  const std::size_t smem_attn_p = 4 * ne * sizeof(T);

  DeviceMatrixView<T> g_cur = g0;
  {
    DeviceArenaScope fwd_tmp_scope(arena);
    T* b_u_all_ptr = nullptr;
    if (n_upairs > 0 && cfg_.num_layers > 0) {
      if (use_bias_hm_fwd) {
        b_u_all_ptr = arena.alloc<T>(B_c * h_tot * n_upairs);
        blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kTrans, h_tot, n_upairs,
                                      kPairFeatDim, T(1), pair_w_cat, h_tot, 0LL, pair_f_u_ptr, kPairFeatDim,
                                      static_cast<long long>(n_upairs * kPairFeatDim), T(0), b_u_all_ptr, n_upairs,
                                      static_cast<long long>(h_tot * n_upairs), B_c);
      } else {
        DeviceMatrixView<T> b_u_all = make_device_arena_matrix<T>(arena, B_c * n_upairs, h_tot);
        blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(pair_f_u_ptr, B_c * n_upairs, kPairFeatDim),
                      ConstDeviceMatrixView<T>(pair_w_cat, kPairFeatDim, h_tot), b_u_all);
        b_u_all_ptr = b_u_all.data();
      }
    }

    const bool any_out_proj_vg = (cfg_.num_layers > 0) && (lay_.attn_l0.has_out_proj ||
                                                           std::any_of(lay_.dense_attn.begin(), lay_.dense_attn.end(),
                                                                       [](const auto& da) { return da.has_out_proj; }));
    DeviceMatrixView<T> tmp_o_vg =
        any_out_proj_vg ? make_device_arena_matrix<T>(arena, B_c * ne, d_a) : DeviceMatrixView<T>{};

    std::size_t d_idx = 0;
    for (std::size_t t = 0; t < cfg_.num_layers; ++t) {
      const std::size_t n_mlp = lay_.mlp[t].size();
      DeviceMatrixView<T> z = g_cur;
      for (std::size_t p = 0; p < n_mlp; ++p) {
        const auto& mr = lay_.mlp[t][p];
        DeviceMatrixView<T> zn = mlp_y[t][p];
        blas::gemm<T>(ctx, z, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), zn);
        if (p + 1 < n_mlp) {
          if (!nf_valgrad_fast::launch_tanh_bias_vec<T>(ctx, zn.data(), P + mr.off_b, B_c * ne, mr.out_dim)) {
            detail_nf::launch_tanh_bias_nf<T>(ctx, zn.data(), P + mr.off_b, zn.data(), B_c * ne, mr.out_dim);
          }
          z = zn;
        } else {
          const T* gs_ptr = (t > 0) ? (P + lay_.g0_scale[t - 1].off) : nullptr;
          const T* ns_ptr = cfg_.use_layer_norm ? (P + lay_.norm_g[t].off) : nullptr;
          nf_valgrad_fast::launch_fused_tanh_res_g0_rmsnorm<T>(ctx, g_cur.data(), zn.data(), d_g, P + mr.off_b,
                                                               g0.data(), gs_ptr, ns_ptr, zn.data(),
                                                               g_prenorm[t].data(), g_post[t].data(), B_c * ne, d_g);
        }
      }
      g_cur = g_post[t];

      if (t == 0) {
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(w_l0_qkv, d_g, l0_cols),
                      DeviceMatrixView<T>(qkv_l0, B_c * ne, l0_cols));
        T* l0_dst = lay_.attn_l0.has_out_proj ? tmp_o_vg.data() : a0_prenorm.data();
        if (use_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_l0, qkv_l0 + d_qk,
                                                   qkv_l0 + 2 * d_qk, l0_cols, l0_cols, l0_cols, b_u_all_ptr, h_tot, 0,
                                                   l0_dst, false, p0_probs, use_bias_hm_fwd);
        } else {
          detail_nf::launch_biased_attention_primal_strided<T>(
              ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_l0, qkv_l0 + d_qk, qkv_l0 + 2 * d_qk,
              b_u_all_ptr, h_tot, 0, l0_dst, false, p0_probs, l0_cols, l0_cols, l0_cols);
        }
        if (lay_.attn_l0.has_out_proj) {
          blas::gemm<T>(ctx, tmp_o_vg, ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a), a0_prenorm);
        }
        if (cfg_.use_l0_residual) {
          if (lay_.attn_l0.has_res_proj) {
            blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), a0_prenorm,
                          T(1), T(1));
          } else {
            blas::axpy<T>(ctx, a0_prenorm.size(), T(1), g_cur.data(), a0_prenorm.data());
          }
        }
        if (cfg_.use_layer_norm) {
          detail_nf::launch_rmsnorm_primal_warp<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off, a_cur.data(), B_c * ne,
                                                   d_a);
        } else {
          FERMINET_CUDA_CHECK(cudaMemcpyAsync(a_cur.data(), a0_prenorm.data(), a_cur.size() * sizeof(T),
                                              cudaMemcpyDeviceToDevice, ctx.stream()));
        }
      } else if (d_idx < n_dense && lay_.dense_steps[d_idx] == t) {
        const auto& da = lay_.dense_attn[d_idx];
        const auto& dm = lay_.dense_mlp[d_idx];
        T* qkv_d = qkv_dn[d_idx];
        blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(w_dn_qkvga[d_idx], d_g, dn_cols),
                      DeviceMatrixView<T>(qkv_d, B_c * ne, dn_cols));
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a, d_a, T(1),
                        a_cur.data(), d_a, P + da.v_w_a.off_w, d_a, T(1), qkv_d + 2 * d_qk, dn_cols);
        } else {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_qk, d_a, inv_sqrt_qk,
                        a_cur.data(), d_a, P + da.q_w_a.off_w, d_qk, T(1), qkv_d, dn_cols);
        }
        T* dn_dst = da.has_out_proj ? tmp_o_vg.data() : a_cur.data();
        const bool dn_acc = !da.has_out_proj;
        if (use_attn_fwd_fast) {
          nf_valgrad_fast::launch_attn_fwd_smem<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_d, qkv_d + d_qk,
                                                   qkv_d + 2 * d_qk, dn_cols, dn_cols, dn_cols, b_u_all_ptr, h_tot,
                                                   (1 + d_idx) * H, dn_dst, dn_acc, dp_probs[d_idx], use_bias_hm_fwd);
        } else {
          detail_nf::launch_biased_attention_primal_strided<T>(
              ctx, true, smem_attn_p, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_d, qkv_d + d_qk, qkv_d + 2 * d_qk,
              b_u_all_ptr, h_tot, (1 + d_idx) * H, dn_dst, dn_acc, dp_probs[d_idx], dn_cols, dn_cols, dn_cols);
        }
        if (da.has_out_proj) {
          blas::gemm<T>(ctx, tmp_o_vg, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), a_cur, T(1), T(1));
        }

        T* ga_slice = qkv_d + 2 * d_qk + d_a;
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ne, d_a, d_a, T(1), a_cur.data(),
                      d_a, P + dm.w_aa.off_w, d_a, T(1), ga_slice, dn_cols);
        const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d_idx].off) : nullptr;
        nf_valgrad_fast::launch_fused_tanh_res_g0_rmsnorm<T>(ctx, a_cur.data(), ga_slice, dn_cols, P + dm.off_b_a,
                                                             nullptr, nullptr, ns_a, dm_tanh[d_idx].data(),
                                                             da_prenorm[d_idx].data(), a_cur.data(), B_c * ne, d_a);
        ++d_idx;
      }
    }
  }
  prof.mark("3. backbone_fwd (mlp+attn)");

  // Activation-only backward accumulators:
  DeviceMatrixView<T> dg_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> da_cur = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  if (!fast_iso_orb) {
    FERMINET_CUDA_CHECK(cudaMemsetAsync(dg_cur.data(), 0, dg_cur.size() * sizeof(T), ctx.stream()));
    FERMINET_CUDA_CHECK(cudaMemsetAsync(da_cur.data(), 0, da_cur.size() * sizeof(T), ctx.stream()));
  }

  T* d_pair_f_u_ptr = nullptr;
  std::size_t dpf_ld = kPairFeatDim;
  bool d_pair_f_initialized = false;
  DeviceMatrixView<T> nj_z_u;
  T* nj_du_coeff_ptr = nullptr;
  T* j_neural = (lay_.nj.enabled && n_upairs > 0 && d_log_abs_c != nullptr) ? arena.alloc<T>(B_c) : nullptr;
  const net::PairDamping<T> damping(cfg_.pair_jastrow_r0, cfg_.pair_jastrow_cutoff);
  bool dg_cur_initialized = false;

  // Branch A: Neural Pair Jastrow forward + VJP (mega-fused activation+W2+sum+bwd & zero `copy_dpctx_pair_f`!)
  if (n_upairs > 0) {
    if (lay_.nj.enabled) {
      const std::size_t d_u = cfg_.pair_jastrow_ctx_dim;
      const std::size_t d_h = cfg_.pair_jastrow_hidden_dim;
      const std::size_t pair_in = kPairFeatDim + 2 * d_u;
      const std::size_t nj_smem = (2 * d_h + 3 * ne) * sizeof(T);
      const bool use_fast_nj = use_fast_coord_vjp && (nj_smem + 256 <= def_smem) && (B_c <= 65535);
      const std::size_t du_smem = (2 * ne * d_u) * sizeof(T);
      const bool use_fast_du = (du_smem <= def_smem);
      const std::size_t pctx_smem = (ne * d_u) * sizeof(T);
      const bool use_fast_pctx = (pctx_smem <= def_smem) && (B_c <= 65535);

      if (use_fast_nj) {
        nj_du_coeff_ptr = arena.alloc<T>(B_c * n_upairs);
        // Keep `dpctx_u` directly as `d_pair_f_u` with stride `pair_in` (zero copy kernel!).
        DeviceMatrixView<T> dpctx_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, pair_in);
        {
          DeviceArenaScope nj_scope(arena);
          DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nj_u);
          if (use_fast_pctx) {
            const std::size_t pctx_pb = std::min<std::size_t>(std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
                                                              std::max<std::size_t>(1, (ne + 15) / 16));
            const dim3 pctx_grid(static_cast<unsigned int>(pctx_pb), static_cast<unsigned int>(B_c));
            nf_valgrad_fast::valgrad_build_nj_pctx_upair_smem_kernel<T><<<pctx_grid, 256, pctx_smem, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs), static_cast<unsigned int>(d_u),
                pair_f_u_ptr, nj_u.data(), dpctx_u.data());
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            build_nj_pctx_upair_primal_kernel<T>
                <<<static_cast<unsigned int>((B_c * n_upairs * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, n_upairs, d_u, pair_f_u_ptr, nj_u.data(), dpctx_u.data());
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          prof.mark("4a. nj_pctx");
          DeviceMatrixView<T> nj_h_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, dpctx_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), nj_h_u);
          prof.mark("4b. nj_w1_gemm");
          const std::size_t n_pb = std::min<std::size_t>(std::max<std::size_t>(1, (512 + B_c - 1) / B_c),
                                                         std::max<std::size_t>(1, (ne + 15) / 16));
          if (n_pb > 1 && j_neural != nullptr) {
            FERMINET_CUDA_CHECK(cudaMemsetAsync(j_neural, 0, B_c * sizeof(T), ctx.stream()));
          }
          const dim3 nj_grid(static_cast<unsigned int>(n_pb), static_cast<unsigned int>(B_c));
          nf_valgrad_fast::launch_nj_fused_act_w2_sum_bwd_upair<T>(
              ctx, nj_grid, B_c, ne, n_upairs, d_h, static_cast<T>(cfg_.pair_jastrow_scale), damping, d_R_c,
              P + lay_.nj.off_b1, P + lay_.nj.w2.off_w, nj_h_u.data(), j_neural, nj_du_coeff_ptr);
          prof.mark("4c. nj_fused_act_w2_sum_bwd");
          blas::gemm<T>(ctx, nj_h_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), dpctx_u, T(1), T(0),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          prof.mark("4d. nj_w1T_gemm");

          DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          if (use_fast_du) {
            nf_valgrad_fast::nj_dpctx_upair_to_du_smem_kernel<T>
                <<<static_cast<unsigned int>(B_c), 256, du_smem, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs),
                    static_cast<unsigned int>(d_u), nj_u.data(), dpctx_u.data(), du.data());
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            nj_dpctx_upair_to_du_kernel<T>
                <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, n_upairs, d_u, nj_u.data(), dpctx_u.data(), du.data());
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          prof.mark("4e. nj_dpctx_to_du");
          blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), dg_cur, T(1),
                        fast_iso_orb ? T(0) : T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        d_pair_f_u_ptr = dpctx_u.data();
        dpf_ld = pair_in;
        d_pair_f_initialized = true;
        dg_cur_initialized = true;
      } else {
        DeviceMatrixView<T> d_pair_f_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
        nj_z_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, 1);
        {
          DeviceArenaScope nj_scope(arena);
          DeviceMatrixView<T> nj_u = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          blas::gemm<T>(ctx, g_cur, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), nj_u);
          DeviceMatrixView<T> nj_pctx_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, pair_in);
          build_nj_pctx_upair_primal_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * pair_in + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, n_upairs, d_u, pair_f_u_ptr, nj_u.data(), nj_pctx_u.data());
          FERMINET_CUDA_LAUNCH_CHECK();
          DeviceMatrixView<T> nj_h_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, nj_pctx_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), nj_h_u);
          detail_nf::launch_tanh_bias_nf<T>(ctx, nj_h_u.data(), P + lay_.nj.off_b1, nj_h_u.data(), B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, nj_h_u, ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), nj_z_u);
          T* nj_dz_u = arena.alloc<T>(B_c * n_upairs);
          nf_jastrow_fast::launch_nj_damped_tanh_sum_upair_fast<T>(ctx, B_c, ne, n_upairs,
                                                                   static_cast<T>(cfg_.pair_jastrow_scale), damping,
                                                                   d_R_c, nj_z_u.data(), j_neural, nj_dz_u);

          DeviceMatrixView<T> dh_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, d_h);
          blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(nj_dz_u, B_c * n_upairs, 1),
                        ConstDeviceMatrixView<T>(P + lay_.nj.w2.off_w, d_h, 1), dh_u, T(1), T(0),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          cuda_tanh_vjp_from_output<T>(ctx, nj_h_u.data(), dh_u.data(), dh_u.data(), dh_u.size(), false);

          DeviceMatrixView<T> dpctx_u = nj_pctx_u;
          blas::gemm<T>(ctx, dh_u, ConstDeviceMatrixView<T>(P + lay_.nj.w1.off_w, pair_in, d_h), dpctx_u, T(1), T(0),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          copy_dpctx_pair_f_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * kPairFeatDim + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c * n_upairs, pair_in, dpctx_u.data(), d_pair_f_u.data());
          FERMINET_CUDA_LAUNCH_CHECK();

          DeviceMatrixView<T> du = make_device_arena_matrix<T>(arena, B_c * ne, d_u);
          if (use_fast_du) {
            nf_valgrad_fast::nj_dpctx_upair_to_du_smem_kernel<T>
                <<<static_cast<unsigned int>(B_c), 256, du_smem, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(n_upairs),
                    static_cast<unsigned int>(d_u), nj_u.data(), dpctx_u.data(), du.data());
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            nj_dpctx_upair_to_du_kernel<T>
                <<<static_cast<unsigned int>((du.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                    B_c, ne, n_upairs, d_u, nj_u.data(), dpctx_u.data(), du.data());
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          blas::gemm<T>(ctx, du, ConstDeviceMatrixView<T>(P + lay_.nj.w_u.off_w, d_g, d_u), dg_cur, T(1),
                        fast_iso_orb ? T(0) : T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        d_pair_f_u_ptr = d_pair_f_u.data();
        dpf_ld = kPairFeatDim;
        d_pair_f_initialized = true;
        dg_cur_initialized = true;
      }
    } else if (cfg_.num_layers > 0) {
      DeviceMatrixView<T> d_pair_f_u = make_device_arena_matrix<T>(arena, B_c * n_upairs, kPairFeatDim);
      d_pair_f_u_ptr = d_pair_f_u.data();
      dpf_ld = kPairFeatDim;
      d_pair_f_initialized = false;
    }
  }
  prof.mark("4. neural_jastrow fwd+bwd");

  // Branch B: Scoped Determinants + Envelopes forward + VJP
  {
    DeviceArenaScope det_all_scope(arena);
    const std::size_t M_mats = B_c * k_tot;

    if (fast_iso_orb) {
      const std::size_t ns0 = lay_.active_spin_counts[0];
      const std::size_t s1 = (n_ch == 2) ? lay_.active_spin_offsets[1] : ne;
      const std::size_t ns1 = (n_ch == 2) ? lay_.active_spin_counts[1] : 0;
      const std::size_t m1 = k_tot * ne;
      const std::size_t mr = k_tot * rank;
      const bool null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
      const bool null_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull) || (na == 0);
      T* o1_spin = arena.alloc<T>(B_c * ne * m1);
      T* olr_spin = arena.alloc<T>(B_c * ne * mr);
      T* env1_v = (!null_1e) ? arena.alloc<T>(B_c * ne * m1) : nullptr;
      T* env1_coord = (!null_1e) ? arena.alloc<T>(B_c * ne * 3 * m1) : nullptr;
      T* envr_v = (!null_lr) ? arena.alloc<T>(B_c * ne * mr) : nullptr;
      T* envr_coord = (!null_lr) ? arena.alloc<T>(B_c * ne * 3 * mr) : nullptr;
      T* full_A_or_dA = arena.alloc<T>(M_mats * ne * ne);
      const T* olr_w0 = nullptr;
      const T* olr_w1 = nullptr;
      long long olr_stride = -1LL;
      detail_nf::get_eff_olr_ptrs<T>(ctx, arena, cfg_, lay_, P, olr_w0, olr_w1, olr_stride);
      const T* lv_eff = detail_nf::get_eff_lv_ptr<T>(ctx, arena, cfg_, lay_, P);

      {
        DeviceArenaScope orb_fwd_scope(arena);
        T* g_spin = arena.alloc<T>(B_c * ne * d_g);
        T* a_spin = arena.alloc<T>(B_c * ne * d_a);
        deinterleave_spins_ga_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * (d_g + d_a) + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, ne, ns0, s1, ns1, d_g, d_a, g_cur.data(), a_cur.data(), g_spin, a_spin);
        FERMINET_CUDA_LAUNCH_CHECK();

        ScopedHighPrecisionMatmul hp_guard(ctx);
        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, mr, d_a,
                                        T(1), a_spin, d_a, static_cast<long long>(B_c * ns0 * d_a), olr_w0, mr,
                                        olr_stride, T(0), olr_spin, mr, static_cast<long long>(B_c * ns0 * mr), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(a_spin + r_off * d_a, B_c * ns, d_a),
                          ConstDeviceMatrixView<T>(w_lr_ch, d_a, mr),
                          DeviceMatrixView<T>(olr_spin + r_off * mr, B_c * ns, mr));
            r_off += B_c * ns;
          }
        }

        if (n_ch == 2 && ns0 == ns1 && lay_.orbital_1e[1].off_w >= lay_.orbital_1e[0].off_w) {
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kNoTrans, B_c * ns0, m1, d_g,
                                        T(1), g_spin, d_g, static_cast<long long>(B_c * ns0 * d_g),
                                        P + lay_.orbital_1e[0].off_w, m1,
                                        static_cast<long long>(lay_.orbital_1e[1].off_w - lay_.orbital_1e[0].off_w),
                                        T(0), o1_spin, m1, static_cast<long long>(B_c * ns0 * m1), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(g_spin + r_off * d_g, B_c * ns, d_g),
                          ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                          DeviceMatrixView<T>(o1_spin + r_off * m1, B_c * ns, m1));
            r_off += B_c * ns;
          }
        }
        prof.mark("5a1. orb_gemms_fwd");

        T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
        const T* lr_pi0 =
            null_lr ? nullptr : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_sig0 =
            null_lr ? nullptr : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 0, P);
        const T* lr_pi1 = (null_lr || n_ch < 2)
                              ? nullptr
                              : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        const T* lr_sig1 = (null_lr || n_ch < 2)
                               ? nullptr
                               : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_lr_spec, 1, P);
        nf_valgrad_fast::launch_iso_env_lr_fwd<T>(ctx, B_c, ne, na, ns0, s1, ns1, k_tot, rank, null_lr, lr_pi0, lr_sig0,
                                                  lr_pi1, lr_sig1, d_ae, d_r_ae, olr_spin, envr_v, envr_coord, plr);
        prof.mark("5a2. env_lr_fwd");

        const T* e1_pi0 =
            null_1e ? nullptr : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
        const T* e1_sig0 =
            null_1e ? nullptr : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 0, P);
        const T* e1_pi1 = (null_1e || n_ch < 2)
                              ? nullptr
                              : detail_nf::get_eff_iso_pi_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
        const T* e1_sig1 = (null_1e || n_ch < 2)
                               ? nullptr
                               : detail_nf::get_eff_iso_sigma_ptr<T>(ctx, arena, cfg_, lay_.env_1e_spec, 1, P);
        const T* b0 = lay_.orbital_1e[0].has_bias ? (P + lay_.orbital_1e[0].off_b) : nullptr;
        const T* b1 = (n_ch == 2 && lay_.orbital_1e[1].has_bias) ? (P + lay_.orbital_1e[1].off_b) : nullptr;
        nf_valgrad_fast::launch_iso_env_1e_and_lowrank_A<T>(ctx, B_c, ne, na, ns0, s1, ns1, k_tot, rank, null_1e,
                                                            o1_spin, b0, b1, e1_pi0, e1_sig0, e1_pi1, e1_sig1, d_ae,
                                                            d_r_ae, plr, lv_eff, env1_v, env1_coord, full_A_or_dA);
      }
      prof.mark("5a3. env_1e_and_A_fwd");

      const bool use_fused_wk = use_fast_slater_inplace && (rank * (ne | std::size_t{1}) * sizeof(T) <= def_smem);
      double* wk_k = use_fused_wk ? arena.alloc<double>(M_mats) : nullptr;
      const T* det_log_w_vg = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
      {
        DeviceArenaScope inv_scope(arena);
        double* signs_k = arena.alloc<double>(M_mats);
        double* logdets_k = arena.alloc<double>(M_mats);
        const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
        const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
        if (use_fast_slater_inplace) {
          nf_valgrad_fast::launch_block_slogdet_invT_inplace<T>(ctx, M_mats, ne, full_A_or_dA, signs_k, logdets_k);
          prof.mark("5b. slogdet_and_inv");
          if (use_fused_wk) {
            nf_valgrad_fast::compute_logsumexp_weights_kernel<T>
                <<<static_cast<unsigned int>((B_c + 3) / 4), 128, 0, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(k_tot), static_cast<unsigned int>(cfg_.determinants), signs_k,
                    logdets_k, j_neural, s_scale, d_sign_c, d_log_abs_c, wk_k, static_cast<unsigned int>(s_idx),
                    det_log_w_vg);
            FERMINET_CUDA_LAUNCH_CHECK();
          } else {
            nf_valgrad_fast::combine_logsumexp_inplace_scale_kernel<T>
                <<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
                    B_c, static_cast<unsigned int>(k_tot), static_cast<unsigned int>(cfg_.determinants),
                    static_cast<unsigned int>(ne), signs_k, logdets_k, j_neural, s_scale, d_sign_c, d_log_abs_c,
                    full_A_or_dA, static_cast<unsigned int>(s_idx), det_log_w_vg);
            FERMINET_CUDA_LAUNCH_CHECK();
          }
          prof.mark("5c. combine_logsumexp_dA");
        } else {
          T* ainv_k = arena.alloc<T>(M_mats * ne * ne);
          detail_nf::launch_nf_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A_or_dA, signs_k, logdets_k, ainv_k);
          prof.mark("5b. slogdet_and_inv");
          detail_nf::launch_combine_logsumexp_primal_vjp_warp<T>(
              ctx, true, B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, nullptr, j_neural, s_scale,
              nullptr, d_sign_c, d_log_abs_c, full_A_or_dA, s_idx, det_log_w_vg);
          prof.mark("5c. combine_logsumexp_dA");
        }
      }

      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee_in_coord) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P,
                                                     d_R_c, d_metric_c, d_log_abs_c, d_grad_c, nullptr);
      }
      prof.mark("5d. simple_ee_jastrow");

      T* dA = full_A_or_dA;
      T* dP = arena.alloc<T>(B_c * k_tot * ne * rank);
      if (!nf_valgrad_fast::launch_lowrank_dP_smem<T>(ctx, M_mats, k_tot, ne, rank, dA, wk_k, lv_eff, dP)) {
        detail_nf::launch_lowrank_dP<T>(ctx, B_c, k_tot, ne, rank, dA, lv_eff, dP);
      }
      prof.mark("5e. lowrank_dP");

      {
        DeviceArenaScope orb_bwd_scope(arena);
        // Safe in-place reuse of `env1_v` / `envr_v` (never read again after this kernel!).
        T* dX1_spin = (!null_1e && env1_v != nullptr) ? env1_v : arena.alloc<T>(B_c * ne * m1);
        T* dXr_spin = (!null_lr && envr_v != nullptr) ? envr_v : arena.alloc<T>(B_c * ne * mr);
        nf_valgrad_fast::valgrad_cached_iso_orb_bwd_kernel<T, 256>
            <<<static_cast<unsigned int>(B_c * ne), 256, 0, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0), static_cast<unsigned int>(s1),
                static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot), static_cast<unsigned int>(ne),
                null_1e, dA, wk_k, o1_spin, env1_v, env1_coord, dX1_spin, d_grad_c);
        FERMINET_CUDA_LAUNCH_CHECK();
        if (std::is_same_v<T, float> && (rank & 3u) == 0u && mr <= 256u) {
          nf_valgrad_fast::valgrad_cached_iso_orb_bwd_kernel<T, 64>
              <<<static_cast<unsigned int>(B_c * ne), 64, 0, ctx.stream()>>>(
                  B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0), static_cast<unsigned int>(s1),
                  static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot), static_cast<unsigned int>(rank),
                  null_lr, dP, nullptr, olr_spin, envr_v, envr_coord, dXr_spin, d_grad_c);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else {
          nf_valgrad_fast::valgrad_cached_iso_orb_bwd_kernel<T, 128>
              <<<static_cast<unsigned int>(B_c * ne), 128, 0, ctx.stream()>>>(
                  B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0), static_cast<unsigned int>(s1),
                  static_cast<unsigned int>(ns1), static_cast<unsigned int>(k_tot), static_cast<unsigned int>(rank),
                  null_lr, dP, nullptr, olr_spin, envr_v, envr_coord, dXr_spin, d_grad_c);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
        prof.mark("5f1. env_bwd_kernels");

        T* dg_spin = arena.alloc<T>(B_c * ne * d_g);
        T* da_spin = arena.alloc<T>(B_c * ne * d_a);
        if (n_ch == 2 && ns0 == ns1 && lay_.orbital_1e[1].off_w >= lay_.orbital_1e[0].off_w) {
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ns0, d_g, m1,
                                        T(1), dX1_spin, m1, static_cast<long long>(B_c * ns0 * m1),
                                        P + lay_.orbital_1e[0].off_w, m1,
                                        static_cast<long long>(lay_.orbital_1e[1].off_w - lay_.orbital_1e[0].off_w),
                                        T(0), dg_spin, d_g, static_cast<long long>(B_c * ns0 * d_g), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dX1_spin + r_off * m1, B_c * ns, m1),
                          ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1),
                          DeviceMatrixView<T>(dg_spin + r_off * d_g, B_c * ns, d_g), T(1), T(0),
                          blas::Transpose::kNoTrans, blas::Transpose::kTrans);
            r_off += B_c * ns;
          }
        }
        if (n_ch == 2 && ns0 == ns1 && olr_stride >= 0) {
          blas::gemm_strided_batched<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ns0, d_a, mr,
                                        T(1), dXr_spin, mr, static_cast<long long>(B_c * ns0 * mr), olr_w0, mr,
                                        olr_stride, T(0), da_spin, d_a, static_cast<long long>(B_c * ns0 * d_a), 2);
        } else {
          std::size_t r_off = 0;
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            const std::size_t ns = lay_.active_spin_counts[ch];
            const T* w_lr_ch = (ch == 0) ? olr_w0 : olr_w1;
            blas::gemm<T>(ctx, ConstDeviceMatrixView<T>(dXr_spin + r_off * mr, B_c * ns, mr),
                          ConstDeviceMatrixView<T>(w_lr_ch, d_a, mr),
                          DeviceMatrixView<T>(da_spin + r_off * d_a, B_c * ns, d_a), T(1), T(0),
                          blas::Transpose::kNoTrans, blas::Transpose::kTrans);
            r_off += B_c * ns;
          }
        }
        nf_valgrad_fast::interleave_spins_ga_bwd_kernel<T>
            <<<static_cast<unsigned int>((B_c * ne * (d_g + d_a) + 255) / 256), 256, 0, ctx.stream()>>>(
                B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(ns0), static_cast<unsigned int>(s1),
                static_cast<unsigned int>(ns1), static_cast<unsigned int>(d_g), static_cast<unsigned int>(d_a),
                dg_cur_initialized, dg_spin, da_spin, dg_cur.data(), da_cur.data());
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      prof.mark("5f. orb+env_bwd (1e+lr)");
    } else {
      const bool cache_fp64_iso_1e =
          std::is_same_v<T, double> && ne > 108 && lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic;
      const bool cache_fp64_iso_lr =
          std::is_same_v<T, double> && ne > 108 && lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic;
      std::vector<DeviceMatrixView<T>> o1_lin(n_ch), olr_lin(n_ch), env1_v(n_ch), envr_v(n_ch);
      std::vector<T*> env1_coord(n_ch, nullptr), envr_coord(n_ch, nullptr);
      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        const std::size_t ns = lay_.active_spin_counts[ch];
        o1_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * ne);
        if (!env1_iso_or_null || cache_fp64_iso_1e) {
          env1_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * ne);
        }
        if (cache_fp64_iso_1e) {
          env1_coord[ch] = arena.alloc<T>(3 * B_c * ns * k_tot * ne);
        }
        olr_lin[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * rank);
        envr_v[ch] = make_device_arena_matrix<T>(arena, B_c * ns, k_tot * rank);
        if (cache_fp64_iso_lr) {
          envr_coord[ch] = arena.alloc<T>(3 * B_c * ns * k_tot * rank);
        }
      }

      const T* P_env = detail_nf::build_eff_params_if_needed<T>(ctx, arena, cfg_, lay_, num_params_, P);
      T* full_A_or_dA = arena.alloc<T>(M_mats * ne * ne);
      {
        DeviceArenaScope inv_scope(arena);
        T* plr = arena.alloc<T>(B_c * k_tot * ne * rank);
        {
          ScopedHighPrecisionMatmul hp_guard(ctx);
          auto project = [&](DeviceMatrixView<T> x, const T* w, DeviceMatrixView<T> y) {
            if constexpr (std::is_same_v<T, float>) {
              if (cfg_.envelope.kind == net::EnvelopeKind::kBottleneck && x.cols() <= 64) {
                bottleneck_orbital_projection<<<(y.size() + 255) / 256, 256, 0, ctx.stream()>>>(
                    x.data(), w, y.data(), y.size(), x.cols(), y.cols());
                FERMINET_CUDA_LAUNCH_CHECK();
                return;
              }
            }
            blas::gemm<T>(ctx, x, ConstDeviceMatrixView<T>(w, x.cols(), y.cols()), y);
          };
          for (std::size_t ch = 0; ch < n_ch; ++ch) {
            DeviceArenaScope ch_fwd_scope(arena);
            const std::size_t ns = lay_.active_spin_counts[ch];
            const std::size_t s0 = lay_.active_spin_offsets[ch];
            const std::size_t m1 = k_tot * ne;
            const std::size_t mr = k_tot * rank;

            DeviceMatrixView<T> g_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
            detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_g, g_cur.data(), g_ch.data());
            const auto& o1 = lay_.orbital_1e[ch];
            project(g_ch, P + o1.off_w, o1_lin[ch]);
            DeviceMatrixView<T> env1_ch = (!cache_fp64_iso_1e && env1_iso_or_null)
                                              ? make_device_arena_matrix<T>(arena, B_c * ns, m1)
                                              : env1_v[ch];
            if (cache_fp64_iso_1e) {
              const auto& weights = lay_.env_1e_spec.channels[ch];
              const std::size_t rows = B_c * ns;
              iso_env_value_and_coord_kernel<T>
                  <<<static_cast<unsigned int>((env1_ch.size() + 255) / 256), 256, 0, ctx.stream()>>>(
                      rows, ne, s0, ns, na, m1, P_env + weights.off_pi, P_env + weights.off_sigma, rae_loc_5p,
                      env1_ch.data(), env1_coord[ch]);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env,
                                                                 d_kpoints_.data(), d_ae, d_r_ae, env1_ch);
            }
            detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, ne, o1_lin[ch].data(),
                                                 o1.has_bias ? (P + o1.off_b) : nullptr, env1_ch.data(),
                                                 o1_lin[ch].data(), full_A_or_dA);

            DeviceMatrixView<T> a_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
            detail_nf::launch_gather_spin_rows<T>(ctx, B_c, ne, ns, s0, d_a, a_cur.data(), a_ch.data());
            const auto& olr = lay_.orbital_lr[ch];
            project(a_ch, P_env + olr.off_w, olr_lin[ch]);
            if (cache_fp64_iso_lr) {
              const auto& weights = lay_.env_lr_spec.channels[ch];
              const std::size_t rows = B_c * ns;
              iso_env_value_and_coord_kernel<T>
                  <<<static_cast<unsigned int>((envr_v[ch].size() + 255) / 256), 256, 0, ctx.stream()>>>(
                      rows, ne, s0, ns, na, mr, P_env + weights.off_pi, P_env + weights.off_sigma, rae_loc_5p,
                      envr_v[ch].data(), envr_coord[ch]);
              FERMINET_CUDA_LAUNCH_CHECK();
            } else {
              detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env,
                                                                 d_kpoints_.data(), d_ae, d_r_ae, envr_v[ch]);
            }
            detail_nf::launch_scatter_orb_env<T>(ctx, B_c, ne, ns, s0, k_tot, rank, olr_lin[ch].data(), nullptr,
                                                 envr_v[ch].data(), nullptr, plr);
          }
        }
        detail_nf::launch_assemble_lowrank_A<T>(ctx, B_c, k_tot, ne, rank, nullptr, plr, P_env + lay_.off_lowrank_v,
                                                full_A_or_dA);
        prof.mark("5a. orb+env_fwd + assemble_A");

        double* signs_k = arena.alloc<double>(M_mats);
        double* logdets_k = arena.alloc<double>(M_mats);
        const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
        const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
        const T* det_log_w_fb = lay_.has_det_weights ? (P + lay_.off_det_log_weights) : nullptr;
        if (use_fast_slater_inplace) {
          nf_valgrad_fast::launch_block_slogdet_invT_inplace<T>(ctx, M_mats, ne, full_A_or_dA, signs_k, logdets_k);
          prof.mark("5b. slogdet_and_inv");
          nf_valgrad_fast::combine_logsumexp_inplace_scale_kernel<T>
              <<<static_cast<unsigned int>(M_mats), 256, 0, ctx.stream()>>>(
                  B_c, static_cast<unsigned int>(k_tot), static_cast<unsigned int>(cfg_.determinants),
                  static_cast<unsigned int>(ne), signs_k, logdets_k, j_neural, s_scale, d_sign_c, d_log_abs_c,
                  full_A_or_dA, static_cast<unsigned int>(s_idx), det_log_w_fb);
          FERMINET_CUDA_LAUNCH_CHECK();
          prof.mark("5c. combine_logsumexp_dA");
        } else {
          T* ainv_k = arena.alloc<T>(M_mats * ne * ne);
          detail_nf::launch_nf_slogdet_and_inv<T>(ctx, arena, M_mats, ne, full_A_or_dA, signs_k, logdets_k, ainv_k);
          prof.mark("5b. slogdet_and_inv");
          detail_nf::launch_combine_logsumexp_primal_vjp_warp<T>(
              ctx, true, B_c, k_tot, cfg_.determinants, ne, signs_k, logdets_k, ainv_k, nullptr, j_neural, s_scale,
              nullptr, d_sign_c, d_log_abs_c, full_A_or_dA, s_idx, det_log_w_fb);
          prof.mark("5c. combine_logsumexp_dA");
        }
      }

      if (lay_.jas_spec.kind == net::JastrowKind::kSimpleEE && !fuse_simple_ee_in_coord) {
        detail::cuda_eval_jastrow_jet_accum_batch<T>(ctx, B_c, detail::GpuJastrowParams::from_spec(lay_.jas_spec), P,
                                                     d_R_c, d_metric_c, d_log_abs_c, d_grad_c, nullptr);
      }
      prof.mark("5d. simple_ee_jastrow");

      T* dA = full_A_or_dA;
      T* dP = arena.alloc<T>(B_c * k_tot * ne * rank);
      detail_nf::launch_lowrank_dP<T>(ctx, B_c, k_tot, ne, rank, dA, P_env + lay_.off_lowrank_v, dP);
      prof.mark("5e. lowrank_dP");

      for (std::size_t ch = 0; ch < n_ch; ++ch) {
        DeviceArenaScope ch_bwd_scope(arena);
        const std::size_t ns = lay_.active_spin_counts[ch];
        const std::size_t s0 = lay_.active_spin_offsets[ch];
        const std::size_t m1 = k_tot * ne;
        const std::size_t mr = k_tot * rank;

        DeviceMatrixView<T> dY1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        detail_nf::launch_gather_dorb_channel<T>(ctx, B_c, ne, ns, s0, k_tot, ne, dA, dY1.data());
        DeviceMatrixView<T> dX1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
        if (env1_coord[ch] != nullptr) {
          apply_cached_iso_env_coord_kernel<T><<<static_cast<unsigned int>(B_c * ns), 128, 0, ctx.stream()>>>(
              ne, s0, ns, m1, o1_lin[ch].data(), env1_v[ch].data(), env1_coord[ch], dY1.data(), dX1.data(), d_grad_c);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else if (env1_iso_or_null) {
          const bool null_1e = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull);
          const auto& cm1 = lay_.env_1e_spec.channels[ch];
          DeviceMatrixView<T> env1_ch = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          detail::cuda_eval_envelope_channel_primal_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env,
                                                             d_kpoints_.data(), d_ae, d_r_ae, env1_ch);
          launch_iso_env_coord_vjp<T>(ctx, arena, B_c, ne, s0, ns, na, m1, null_1e, o1_lin[ch].data(), env1_ch.data(),
                                      dY1.data(), dX1.data(), null_1e ? nullptr : (P_env + cm1.off_pi),
                                      null_1e ? nullptr : (P_env + cm1.off_sigma), rae_loc_5p, d_grad_c);
        } else {
          DeviceMatrixView<T> dEnv1 = make_device_arena_matrix<T>(arena, B_c * ns, m1);
          cuda_mul_vjp<T>(ctx, o1_lin[ch].data(), env1_v[ch].data(), dY1.data(), dX1.data(), dEnv1.data(), dY1.size(),
                          false);
          detail::cuda_accum_envelope_coord_vjp_batch<T>(ctx, B_c, ne, s0, lay_.env_1e_spec, ch, P_env,
                                                         d_kpoints_.data(), ae_loc_5p, rae_loc_5p, dEnv1, d_grad_c);
        }
        DeviceMatrixView<T> dg_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_g);
        blas::gemm<T>(ctx, dX1, ConstDeviceMatrixView<T>(P + lay_.orbital_1e[ch].off_w, d_g, m1), dg_ch, T(1), T(0),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        detail_nf::launch_scatter_add_spin_dx<T>(ctx, B_c, ne, ns, s0, d_g, dg_ch.data(), dg_cur.data());

        DeviceMatrixView<T> dYr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        detail_nf::launch_gather_dorb_channel<T>(ctx, B_c, ne, ns, s0, k_tot, rank, dP, dYr.data());
        DeviceMatrixView<T> dXr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
        if (envr_coord[ch] != nullptr) {
          apply_cached_iso_env_coord_kernel<T><<<static_cast<unsigned int>(B_c * ns), 128, 0, ctx.stream()>>>(
              ne, s0, ns, mr, olr_lin[ch].data(), envr_v[ch].data(), envr_coord[ch], dYr.data(), dXr.data(), d_grad_c);
          FERMINET_CUDA_LAUNCH_CHECK();
        } else if (envr_iso_or_null) {
          const bool null_lr = (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);
          const auto& cmr = lay_.env_lr_spec.channels[ch];
          launch_iso_env_coord_vjp<T>(ctx, arena, B_c, ne, s0, ns, na, mr, null_lr, olr_lin[ch].data(),
                                      envr_v[ch].data(), dYr.data(), dXr.data(),
                                      null_lr ? nullptr : (P_env + cmr.off_pi),
                                      null_lr ? nullptr : (P_env + cmr.off_sigma), rae_loc_5p, d_grad_c);
        } else {
          DeviceMatrixView<T> dEnvr = make_device_arena_matrix<T>(arena, B_c * ns, mr);
          cuda_mul_vjp<T>(ctx, olr_lin[ch].data(), envr_v[ch].data(), dYr.data(), dXr.data(), dEnvr.data(), dYr.size(),
                          false);
          detail::cuda_accum_envelope_coord_vjp_batch<T>(ctx, B_c, ne, s0, lay_.env_lr_spec, ch, P_env,
                                                         d_kpoints_.data(), ae_loc_5p, rae_loc_5p, dEnvr, d_grad_c);
        }
        DeviceMatrixView<T> da_ch = make_device_arena_matrix<T>(arena, B_c * ns, d_a);
        blas::gemm<T>(ctx, dXr, ConstDeviceMatrixView<T>(P_env + lay_.orbital_lr[ch].off_w, d_a, mr), da_ch, T(1), T(0),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        detail_nf::launch_scatter_add_spin_dx<T>(ctx, B_c, ne, ns, s0, d_a, da_ch.data(), da_cur.data());
      }
      prof.mark("5f. orb+env_bwd (1e+lr)");
    }
  }

  // Branch C: Many-Body Neural Jastrow forward + VJP into `d_log_abs_c` and `da_cur`
  if (lay_.mbj.enabled) {
    DeviceArenaScope mb_scope(arena);
    const std::size_t d_h = cfg_.mb_jastrow_hidden_dim;
    DeviceMatrixView<T> h_mb = make_device_arena_matrix<T>(arena, B_c * ne, d_h);
    blas::gemm<T>(ctx, a_cur, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), h_mb);
    mb_jastrow_fwd_bwd_valgrad_kernel<T><<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(
        B_c, ne, d_h, h_mb.data(), P + lay_.mbj.off_b1, P + lay_.mbj.w2.off_w, d_log_abs_c);
    FERMINET_CUDA_LAUNCH_CHECK();
    blas::gemm<T>(ctx, h_mb, ConstDeviceMatrixView<T>(P + lay_.mbj.w1.off_w, d_a, d_h), da_cur, T(1), T(1),
                  blas::Transpose::kNoTrans, blas::Transpose::kTrans);
  }

  DeviceMatrixView<T> dg0_acc =
      (cfg_.num_layers > 1) ? make_device_arena_matrix<T>(arena, B_c * ne, d_g) : DeviceMatrixView<T>{};
  const std::size_t max_qkv_cols = (n_dense > 0) ? dn_cols : l0_cols;
  T* d_qkvga = (use_attn_bwd_fast && cfg_.num_layers > 0) ? arena.alloc<T>(B_c * ne * max_qkv_cols) : nullptr;
  DeviceMatrixView<T> dQ, dK, dV, dB;
  if (!use_attn_bwd_fast && cfg_.num_layers > 0) {
    dQ = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    dK = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
    dV = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
    dB = make_device_arena_matrix<T>(arena, B_c * npairs, H);
  }
  DeviceMatrixView<T> d_b_u_all = (n_upairs > 0 && cfg_.num_layers > 0)
                                      ? make_device_arena_matrix<T>(arena, B_c * n_upairs, h_tot)
                                      : DeviceMatrixView<T>{};
  DeviceMatrixView<T> d_tmp_a = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
  DeviceMatrixView<T> d_tmp_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);
  DeviceMatrixView<T> dz_g = make_device_arena_matrix<T>(arena, B_c * ne, d_g);

  std::size_t rev_d = n_dense;
  bool dg0_initialized = false;
  for (std::size_t ti = cfg_.num_layers; ti-- > 0;) {
    if (rev_d > 0 && lay_.dense_steps[rev_d - 1] == ti) {
      const std::size_t d = --rev_d;
      const auto& dm = lay_.dense_mlp[d];
      const auto& da = lay_.dense_attn[d];
      const T* ns_a = cfg_.use_layer_norm ? (P + lay_.dense_norm_a[d].off) : nullptr;
      if (use_attn_bwd_fast) {
        T* dz_a_slice = d_qkvga + 2 * d_qk + d_a;
        nf_valgrad_fast::launch_fused_rmsnorm_g0_tanh_vjp<T>(ctx, da_prenorm[d].data(), ns_a, da_cur.data(), nullptr,
                                                             nullptr, false, false, dm_tanh[d].data(), d_tmp_a.data(),
                                                             dz_a_slice, dn_cols, B_c * ne, d_a);
        std::swap(da_cur, d_tmp_a);
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_a, d_a, T(1), dz_a_slice,
                      dn_cols, P + dm.w_aa.off_w, d_a, T(1), da_cur.data(), d_a);

        const T* d_attn_in = da_cur.data();
        if (da.has_out_proj) {
          blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), d_tmp_a, T(1), T(0),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          d_attn_in = d_tmp_a.data();
        }
        const T* qkv_d = qkv_dn[d];
        nf_valgrad_fast::launch_attn_bwd_smem<T>(
            ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_d, qkv_d + d_qk, qkv_d + 2 * d_qk, dn_cols, dn_cols,
            dn_cols, dp_probs[d], d_attn_in, T(1), d_qkvga, d_qkvga + d_qk, d_qkvga + 2 * d_qk, dn_cols, dn_cols,
            dn_cols, (n_upairs > 0) ? d_b_u_all.data() : nullptr, h_tot, (1 + d) * H, use_bias_hm_bwd);
        prof.mark("6. dn_attn_bwd");

        // Single fused wide GEMM: `dg_cur += [dQ_unsc | dK | dV | dz_a] @ [q_w*s | k_w | v_w | w_ga]^T`!
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_g, dn_cols, T(1), d_qkvga,
                      dn_cols, w_dn_qkvga[d], dn_cols, T(1), dg_cur.data(), d_g);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_a, d_a, T(1),
                        d_qkvga + 2 * d_qk, dn_cols, P + da.v_w_a.off_w, d_a, T(1), da_cur.data(), d_a);
        } else {
          blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_a, d_qk, inv_sqrt_qk,
                        d_qkvga, dn_cols, P + da.q_w_a.off_w, d_qk, T(1), da_cur.data(), d_a);
        }
        prof.mark("6. dn_proj_gemms");
      } else {
        if (cfg_.use_layer_norm) {
          detail_nf::launch_rmsnorm_vjp_tokens_warp<T>(ctx, da_prenorm[d].data(), ns_a, da_cur.data(), d_tmp_a.data(),
                                                       nullptr, B_c * ne, d_a);
          std::swap(da_cur, d_tmp_a);
        }
        cuda_tanh_vjp_from_output<T>(ctx, dm_tanh[d].data(), da_cur.data(), d_tmp_a.data(), d_tmp_a.size(), false);
        blas::gemm<T>(ctx, d_tmp_a, ConstDeviceMatrixView<T>(P + dm.w_ga.off_w, d_g, d_a), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, d_tmp_a, ConstDeviceMatrixView<T>(P + dm.w_aa.off_w, d_a, d_a), da_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        const T* d_attn_in = da_cur.data();
        if (da.has_out_proj) {
          blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + da.o_w.off_w, d_a, d_a), d_tmp_a, T(1), T(0),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
          d_attn_in = d_tmp_a.data();
        }

        // Extract compact Q, K, V from packed `qkv_dn[d]` for legacy fallback (`ne > 80`).
        DeviceArenaScope fb_scope(arena);
        DeviceMatrixView<T> q_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> k_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> v_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(q_fb.data(), d_qk * sizeof(T), qkv_dn[d], dn_cols * sizeof(T),
                                              d_qk * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(k_fb.data(), d_qk * sizeof(T), qkv_dn[d] + d_qk, dn_cols * sizeof(T),
                                              d_qk * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(v_fb.data(), d_a * sizeof(T), qkv_dn[d] + 2 * d_qk, dn_cols * sizeof(T),
                                              d_a * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
        detail_nf::launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_fb.data(),
                                                  k_fb.data(), v_fb.data(), dp_probs[d], d_attn_in, inv_sqrt_qk,
                                                  dB.data(), dQ.data(), dK.data(), dV.data());
        blas::gemm<T>(ctx, dQ, ConstDeviceMatrixView<T>(P + da.q_w.off_w, d_g, d_qk), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        if (da.is_dense_v) {
          blas::gemm<T>(ctx, dV, ConstDeviceMatrixView<T>(P + da.v_w_a.off_w, d_a, d_a), da_cur, T(1), T(1),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          blas::gemm<T>(ctx, dQ, ConstDeviceMatrixView<T>(P + da.q_w_a.off_w, d_a, d_qk), da_cur, T(1), T(1),
                        blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        }
        blas::gemm<T>(ctx, dK, ConstDeviceMatrixView<T>(P + da.k_w.off_w, d_g, d_qk), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dV, ConstDeviceMatrixView<T>(P + da.v_w.off_w, d_g, d_a), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        if (n_upairs > 0) {
          pack_dbias_to_upair_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * H + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, n_upairs, H, dB.data(), d_b_u_all.data(), h_tot, (1 + d) * H);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    } else if (ti == 0) {
      if (cfg_.use_layer_norm) {
        nf_valgrad_fast::launch_fused_rmsnorm_g0_tanh_vjp<T>(ctx, a0_prenorm.data(), P + lay_.norm_a0.off,
                                                             da_cur.data(), nullptr, nullptr, false, false, nullptr,
                                                             d_tmp_a.data(), nullptr, d_a, B_c * ne, d_a);
        std::swap(da_cur, d_tmp_a);
      }
      if (cfg_.use_l0_residual) {
        if (lay_.attn_l0.has_res_proj) {
          blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + lay_.attn_l0.res_w.off_w, d_g, d_a), dg_cur, T(1),
                        T(1), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        } else {
          blas::axpy<T>(ctx, dg_cur.size(), T(1), da_cur.data(), dg_cur.data());
        }
      }
      if (lay_.attn_l0.has_out_proj) {
        blas::gemm<T>(ctx, da_cur, ConstDeviceMatrixView<T>(P + lay_.attn_l0.o_w.off_w, d_a, d_a), d_tmp_a, T(1), T(0),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        std::swap(da_cur, d_tmp_a);
      }
      if (use_attn_bwd_fast) {
        nf_valgrad_fast::launch_attn_bwd_smem<T>(
            ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, qkv_l0, qkv_l0 + d_qk, qkv_l0 + 2 * d_qk, l0_cols, l0_cols,
            l0_cols, p0_probs, da_cur.data(), T(1), d_qkvga, d_qkvga + d_qk, d_qkvga + 2 * d_qk, l0_cols, l0_cols,
            l0_cols, (n_upairs > 0) ? d_b_u_all.data() : nullptr, h_tot, 0, use_bias_hm_bwd);
        prof.mark("6. l0_attn_bwd");
        // Single fused wide GEMM: `dg_cur += [dQ_unsc | dK | dV] @ [q_w*s | k_w | v_w]^T`!
        blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * ne, d_g, l0_cols, T(1), d_qkvga,
                      l0_cols, w_l0_qkv, l0_cols, T(1), dg_cur.data(), d_g);
        prof.mark("6. l0_proj_gemm");
      } else {
        DeviceArenaScope fb_scope(arena);
        DeviceMatrixView<T> q_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> k_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_qk);
        DeviceMatrixView<T> v_fb = make_device_arena_matrix<T>(arena, B_c * ne, d_a);
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(q_fb.data(), d_qk * sizeof(T), qkv_l0, l0_cols * sizeof(T),
                                              d_qk * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(k_fb.data(), d_qk * sizeof(T), qkv_l0 + d_qk, l0_cols * sizeof(T),
                                              d_qk * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
        FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(v_fb.data(), d_a * sizeof(T), qkv_l0 + 2 * d_qk, l0_cols * sizeof(T),
                                              d_a * sizeof(T), B_c * ne, cudaMemcpyDeviceToDevice, ctx.stream()));
        detail_nf::launch_biased_attention_vjp<T>(ctx, B_c, ne, H, cfg_.qk_dim, cfg_.heads_dim, q_fb.data(),
                                                  k_fb.data(), v_fb.data(), p0_probs, da_cur.data(), inv_sqrt_qk,
                                                  dB.data(), dQ.data(), dK.data(), dV.data());
        const auto& a0 = lay_.attn_l0;
        blas::gemm<T>(ctx, dQ, ConstDeviceMatrixView<T>(P + a0.q_w.off_w, d_g, d_qk), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dK, ConstDeviceMatrixView<T>(P + a0.k_w.off_w, d_g, d_qk), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        blas::gemm<T>(ctx, dV, ConstDeviceMatrixView<T>(P + a0.v_w.off_w, d_g, d_a), dg_cur, T(1), T(1),
                      blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        if (n_upairs > 0) {
          pack_dbias_to_upair_kernel<T>
              <<<static_cast<unsigned int>((B_c * n_upairs * H + 255) / 256), 256, 0, ctx.stream()>>>(
                  B_c, ne, n_upairs, H, dB.data(), d_b_u_all.data(), h_tot, 0);
          FERMINET_CUDA_LAUNCH_CHECK();
        }
      }
    }

    const std::size_t n_mlp = lay_.mlp[ti].size();
    const T* ns_g = cfg_.use_layer_norm ? (P + lay_.norm_g[ti].off) : nullptr;
    const T* gs_ptr = (ti > 0) ? (P + lay_.g0_scale[ti - 1].off) : nullptr;
    const bool init_dg0 = (ti > 0) && !dg0_initialized;
    if (ti > 0)
      dg0_initialized = true;
    const bool add_dg0 = (ti == 0) && dg0_initialized;

    // Fused RMSNorm VJP + g0_scale VJP (+ final dg0_acc add on ti==0) + last MLP layer tanh VJP!
    // Zero `cudaMemcpyAsync`, zero `cudaMemsetAsync(dg0_acc)`, zero `blas::axpy`!
    nf_valgrad_fast::launch_fused_rmsnorm_g0_tanh_vjp<T>(
        ctx, g_prenorm[ti].data(), ns_g, dg_cur.data(), gs_ptr, (cfg_.num_layers > 1) ? dg0_acc.data() : nullptr,
        init_dg0, add_dg0, (n_mlp > 0) ? mlp_y[ti][n_mlp - 1].data() : nullptr, d_tmp_g.data(),
        (n_mlp > 0) ? dz_g.data() : nullptr, d_g, B_c * ne, d_g);
    std::swap(dg_cur, d_tmp_g);

    if (n_mlp > 0) {
      DeviceArenaScope mlp_bwd_scope(arena);
      DeviceMatrixView<T> dz = dz_g;
      for (std::size_t pi = n_mlp; pi-- > 0;) {
        const auto& mr = lay_.mlp[ti][pi];
        if (pi + 1 < n_mlp) {
          if (!nf_valgrad_fast::launch_tanh_vjp_vec<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.size())) {
            cuda_tanh_vjp_from_output<T>(ctx, mlp_y[ti][pi].data(), dz.data(), dz.data(), dz.size(), false);
          }
        }
        DeviceMatrixView<T> dz_prev = (pi == 0) ? dg_cur : make_device_arena_matrix<T>(arena, B_c * ne, mr.in_dim);
        blas::gemm<T>(ctx, dz, ConstDeviceMatrixView<T>(P + mr.off_w, mr.in_dim, mr.out_dim), dz_prev, T(1),
                      (pi == 0) ? T(1) : T(0), blas::Transpose::kNoTrans, blas::Transpose::kTrans);
        dz = dz_prev;
      }
    }
    prof.mark("6. mlp_bwd_layer");
  }
  prof.mark("6. backbone_bwd (attn+mlp)");

  // Single fused unordered-pair bias VJP GEMM directly into `d_pair_f_u` (with `ldc = dpf_ld`!)
  if (n_upairs > 0 && cfg_.num_layers > 0 && d_pair_f_u_ptr != nullptr) {
    if (use_bias_hm_bwd) {
      blas::gemm_strided_batched<T>(ctx, blas::Transpose::kTrans, blas::Transpose::kTrans, n_upairs, kPairFeatDim,
                                    h_tot, T(1), d_b_u_all.data(), n_upairs, static_cast<long long>(h_tot * n_upairs),
                                    pair_w_cat, h_tot, 0LL, d_pair_f_initialized ? T(1) : T(0), d_pair_f_u_ptr, dpf_ld,
                                    static_cast<long long>(n_upairs * dpf_ld), B_c);
    } else {
      blas::gemm<T>(ctx, blas::Transpose::kNoTrans, blas::Transpose::kTrans, B_c * n_upairs, kPairFeatDim, h_tot, T(1),
                    d_b_u_all.data(), h_tot, pair_w_cat, h_tot, d_pair_f_initialized ? T(1) : T(0), d_pair_f_u_ptr,
                    dpf_ld);
    }
    d_pair_f_initialized = true;
  }

  T* d_feat_ptr = nullptr;
  if (d1_in > 0) {
    DeviceMatrixView<T> d_feat = make_device_arena_matrix<T>(arena, B_c * ne, d1_in);
    blas::gemm<T>(ctx, dg_cur, ConstDeviceMatrixView<T>(P + lay_.embed.off_w, d1_in, d_g, d_g), d_feat, T(1), T(0),
                  blas::Transpose::kNoTrans, blas::Transpose::kTrans);
    d_feat_ptr = d_feat.data();
  }
  prof.mark("7. pair_b_gemm + embed_bwd");

  if (use_fast_coord_vjp && fast_iso_orb) {
    const auto jp = detail::GpuJastrowParams::from_spec(lay_.jas_spec);
    const std::size_t coord_smem = (7 * ne) * sizeof(T);
    nf_valgrad_fast::valgrad_accum_coord_vjp_obc_smem_kernel<T>
        <<<static_cast<unsigned int>(B_c), 256, coord_smem, ctx.stream()>>>(
            B_c, static_cast<unsigned int>(ne), static_cast<unsigned int>(na), static_cast<unsigned int>(n_upairs), fp,
            d_R_c, d_spins_.data(), d_ae, d_r_ae, d_feat_ptr, pair_d1_u_ptr,
            d_pair_f_initialized ? d_pair_f_u_ptr : nullptr, static_cast<unsigned int>(dpf_ld), nj_du_coeff_ptr,
            fuse_simple_ee_in_coord, jp.n_alpha, fuse_simple_ee_in_coord ? (P + jp.off_ee_par) : nullptr,
            fuse_simple_ee_in_coord ? (P + jp.off_ee_anti) : nullptr, d_log_abs_c, d_grad_c);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    accum_nf_coord_vjp_upair_warp_kernel<T><<<rn_blks, 128, 0, ctx.stream()>>>(
        B_c, ne, n_upairs, d1_in, d_R_c, d_spins_.data(), d_metric_c, feat_5p, d_feat_ptr, pair_d1_u_ptr,
        (n_upairs > 0 && d_pair_f_initialized) ? d_pair_f_u_ptr : nullptr, lay_.nj.enabled,
        static_cast<T>(cfg_.pair_jastrow_scale), damping,
        (lay_.nj.enabled && n_upairs > 0 && !nj_z_u.empty()) ? nj_z_u.data() : nullptr, d_grad_c);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (lay_.has_en_jastrow && na > 0) {
    const unsigned int en_blks = static_cast<unsigned int>((B_c * 32 + 127) / 128);
    if (d_metric_c == nullptr) {
      eval_en_jastrow_valgrad_obc_accum_kernel<T><<<en_blks, 128, 0, ctx.stream()>>>(
          B_c, ne, na, P + lay_.off_en_jastrow, d_ae, d_r_ae, d_log_abs_c, d_grad_c);
      FERMINET_CUDA_LAUNCH_CHECK();
    } else {
      detail_nf::launch_eval_en_jastrow_jet_accum<T>(ctx, B_c, ne, na, P + lay_.off_en_jastrow, rae_loc_5p,
                                                     /*has_metric=*/true, d_log_abs_c, d_grad_c, nullptr);
    }
  }
  prof.mark("8. accum_coord_vjp");
}

template <typename T>
void GpuNodusFormer<T>::eval_val_grad_chunk(CudaContext& ctx,
                                            std::size_t B_c,
                                            const T* d_R_c,
                                            T* d_sign_c,
                                            T* d_log_abs_c,
                                            T* d_grad_c,
                                            const T* d_metric_c) const {
  if (d_grad_c == nullptr) {
    eval_log_psi_chunk(ctx, B_c, d_R_c, d_sign_c, d_log_abs_c);
    return;
  }
  if (B_c == 0)
    return;
  ctx.bind_device();

  const bool iso_or_null_envs = (lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                 lay_.env_1e_spec.cfg.kind == net::EnvelopeKind::kNull) &&
                                (lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kIsotropic ||
                                 lay_.env_lr_spec.cfg.kind == net::EnvelopeKind::kNull);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
  if (cap_status != cudaStreamCaptureStatusNone || d_metric_c != nullptr || !iso_or_null_envs ||
      nf_valgrad_fast::profile_vg_enabled()) {
    eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c, d_metric_c);
    return;
  }

  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const double s_scale = (s_idx < cfg_.state_scale.size()) ? cfg_.state_scale[s_idx] : 0.0;
  const MatmulPrecision prec = ctx.matmul_precision();

  int b_idx = -1;
  for (int b = 0; b < kNumValGradBuckets; ++b) {
    const auto& bk = val_grad_buckets_[b];
    if (bk.bc == B_c && bk.stream == ctx.stream() && bk.prec == prec && bk.state == s_idx && bk.scale == s_scale) {
      b_idx = b;
      break;
    }
  }

  if (b_idx < 0) {
    int victim = 0;
    for (int b = 0; b < kNumValGradBuckets; ++b) {
      if (val_grad_buckets_[b].bc == 0) {
        victim = b;
        break;
      }
      if (val_grad_buckets_[b].last_use < val_grad_buckets_[victim].last_use) {
        victim = b;
      }
    }
    auto& bk = val_grad_buckets_[victim];
    const auto bytes_per_walker = this->walker_bytes_[this->Jet][2];
    const auto graph_budget = bk.arena.reusable_bytes() + ctx.free_and_total_vram().first / 2;
    if (bytes_per_walker && B_c > graph_budget / bytes_per_walker) {
      DeviceArenaScope scope(ctx.arena());
      eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c, nullptr);
      return;
    }
    if (bk.bc != 0 && bk.stream != nullptr && bk.stream != ctx.stream()) {
      FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (int i = 0; i < kNumDirectSlots; ++i) {
      if (bk.direct_slots[i].exec != nullptr) {
        (void)cudaGraphExecDestroy(bk.direct_slots[i].exec);
        bk.direct_slots[i].exec = nullptr;
      }
      bk.direct_slots[i].r_ptr = nullptr;
      bk.direct_slots[i].s_ptr = nullptr;
      bk.direct_slots[i].l_ptr = nullptr;
      bk.direct_slots[i].g_ptr = nullptr;
    }
    bk.bc = 0;
    DeviceArenaScope warm_io_scope(ctx.arena());
    T* warm_sign = (d_sign_c != nullptr) ? d_sign_c : ctx.arena().template alloc<T>(B_c);
    T* warm_log = (d_log_abs_c != nullptr) ? d_log_abs_c : ctx.arena().template alloc<T>(B_c);
    eval_val_grad_chunk_impl(ctx, bk.arena, B_c, d_R_c, warm_sign, warm_log, d_grad_c, nullptr);
    bk.stream = ctx.stream();
    bk.prec = prec;
    bk.bc = B_c;
    bk.state = s_idx;
    bk.scale = s_scale;
    bk.last_use = ++val_grad_lru_tick_;
    return;
  }

  auto& bk = val_grad_buckets_[b_idx];
  bk.last_use = ++val_grad_lru_tick_;

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    const auto& slot = bk.direct_slots[i];
    if (slot.exec != nullptr && slot.r_ptr == d_R_c && slot.s_ptr == d_sign_c && slot.l_ptr == d_log_abs_c &&
        slot.g_ptr == d_grad_c) {
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  for (int i = 0; i < kNumDirectSlots - 1; ++i) {
    auto& slot = bk.direct_slots[i];
    if (slot.exec == nullptr) {
      CudaGraphHandle graph;
      {
        CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
        eval_val_grad_chunk_impl(ctx, bk.arena, B_c, d_R_c, d_sign_c, d_log_abs_c, d_grad_c, nullptr);
        graph = cap.finish();
      }
      slot.exec = graph.instantiate();
      slot.r_ptr = d_R_c;
      slot.s_ptr = d_sign_c;
      slot.l_ptr = d_log_abs_c;
      slot.g_ptr = d_grad_c;
      FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
      return;
    }
  }

  // Use the last slot for the rest of the walker chunks. Its graph sees stable
  // I/O addresses even when the caller advances to the next set of walkers.
  auto& slot = bk.direct_slots[kNumDirectSlots - 1];
  DeviceArenaScope staging_scope(bk.arena);
  const std::size_t coords = B_c * sys_.coord_dim();
  T* r = bk.arena.template alloc<T>(2 * coords + 2 * B_c);
  T* grad = r + coords;
  T* sign = grad + coords;
  T* log_abs = sign + B_c;
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(r, d_R_c, coords * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  if (slot.r_ptr == nullptr) {
    // Warm the new arena layout before capture, including both optional outputs.
    eval_val_grad_chunk_impl(ctx, bk.arena, B_c, r, sign, log_abs, grad, nullptr);
    slot.r_ptr = r;
  } else {
    if (slot.exec == nullptr) {
      CudaGraphHandle graph;
      {
        CudaGraphCapture cap(ctx.stream(), cudaStreamCaptureModeThreadLocal);
        eval_val_grad_chunk_impl(ctx, bk.arena, B_c, r, sign, log_abs, grad, nullptr);
        graph = cap.finish();
      }
      slot.exec = graph.instantiate();
    }
    FERMINET_CUDA_CHECK(cudaGraphLaunch(slot.exec, ctx.stream()));
  }
  if (d_sign_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_sign_c, sign, B_c * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (d_log_abs_c != nullptr) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_log_abs_c, log_abs, B_c * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_grad_c, grad, coords * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
}

template <typename T>
void GpuNodusFormer<T>::eval_val_grad_batch(CudaContext& ctx,
                                            std::size_t B,
                                            const T* d_R,
                                            T* d_sign,
                                            T* d_log_abs,
                                            T* d_grad_r,
                                            const T* d_metric_chol_LT) const {
  if (B == 0)
    return;
  if (d_grad_r == nullptr) {
    eval_log_psi_batch(ctx, B, d_R, d_sign, d_log_abs);
    return;
  }
  const std::size_t ne = sys_.num_electrons();
  const std::size_t D = 3 * ne;
  const std::size_t coord_cap = this->coordinate_chunk_size();
  const std::size_t default_coord_cap = (ne >= 48) ? 256 : 1024;
  const std::size_t tuned_cap = (ne >= 250) ? 32 : ((ne >= 150) ? 64 : ((ne >= 80) ? 128 : 1024));
  std::size_t chunk =
      (coord_cap == default_coord_cap) ? tuned_cap : ((coord_cap > 0) ? std::min(coord_cap, tuned_cap) : tuned_cap);
  const unsigned vg_mode = 2 + (d_metric_chol_LT != nullptr);
  const std::size_t vg_bytes = this->walker_bytes_[this->Jet][vg_mode];
  const bool calibrating = (vg_bytes == 0);
  std::size_t reusable = 0;
  for (const auto& b : val_grad_buckets_) {
    if (b.bc == chunk)
      reusable = std::max(reusable, b.arena.reusable_bytes());
  }
  this->walker_chunks(
      ctx, B, chunk, this->Jet, vg_mode,
      [&](std::size_t b0, std::size_t B_c) {
        T* s_c = (d_sign != nullptr) ? (d_sign + b0) : nullptr;
        T* l_c = (d_log_abs != nullptr) ? (d_log_abs + b0) : nullptr;
        T* g_c = d_grad_r + b0 * D;
        const T* m_c = d_metric_chol_LT ? (d_metric_chol_LT + b0 * ne * 9) : nullptr;
        if (calibrating || B_c < this->last_chunks_[this->Jet]) {
          eval_val_grad_chunk_impl(ctx, ctx.arena(), B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
        } else {
          eval_val_grad_chunk(ctx, B_c, d_R + b0 * D, s_c, l_c, g_c, m_c);
        }
      },
      reusable, /*uniform_power_of_two=*/true);
}

template <typename T>
bool GpuNodusFormer<T>::supports_single_electron_batch() const noexcept {
  return nf_se::supports_single_electron_batch(sys_, cfg_, lay_);
}

template <typename T>
void GpuNodusFormer<T>::eval_single_electron_batch(CudaContext& ctx,
                                                   std::size_t B,
                                                   const T* d_R_base,
                                                   std::size_t num_groups,
                                                   std::size_t total_moves,
                                                   const int* d_group_walker,
                                                   const int* d_group_elec,
                                                   const int* d_group_q_offsets,
                                                   const int* d_move_group,
                                                   const T* d_move_pos_3,
                                                   T* d_sign_out,
                                                   T* d_log_abs_out) const {
  auto fallback_fn = [this](CudaContext& c, std::size_t b, const T* r, T* s, T* la) {
    // Calibrate separately so the first fallback and subsequent full forwards
    // use the same GEMM shapes instead of splitting the first batch as 1 + (b-1).
    if (std::is_same_v<T, float> && b > 1 && !this->walker_bytes_[this->Forward][0]) {
      this->eval_log_psi_batch(c, 1, r, s, la);
    }
    this->eval_log_psi_batch(c, b, r, s, la);
  };
  DeviceArenaScope scope(ctx.arena());
  const auto sigma = [&](const net::EnvelopeSpec& spec, std::size_t ch) {
    return detail_nf::get_eff_iso_sigma_ptr(ctx, ctx.arena(), cfg_, spec, ch, d_params_.data());
  };
  const auto pi = [&](const net::EnvelopeSpec& spec, std::size_t ch) {
    return detail_nf::get_eff_iso_pi_ptr(ctx, ctx.arena(), cfg_, spec, ch, d_params_.data());
  };
  const T* olr_w0 = nullptr;
  const T* olr_w1 = nullptr;
  long long olr_stride = -1LL;
  detail_nf::get_eff_olr_ptrs<T>(ctx, ctx.arena(), cfg_, lay_, d_params_.data(), olr_w0, olr_w1, olr_stride);
  const T* lv_eff = detail_nf::get_eff_lv_ptr<T>(ctx, ctx.arena(), cfg_, lay_, d_params_.data());
  nf_se::eval_single_electron_batch_impl<T>(
      ctx, sys_, cfg_, lay_, d_params_.data(), d_atoms_.data(), d_spins_.data(), sigma(lay_.env_1e_spec, 0),
      sigma(lay_.env_1e_spec, 1), sigma(lay_.env_lr_spec, 0), sigma(lay_.env_lr_spec, 1), pi(lay_.env_1e_spec, 0),
      pi(lay_.env_1e_spec, 1), pi(lay_.env_lr_spec, 0), pi(lay_.env_lr_spec, 1), olr_w0, olr_w1, olr_stride, lv_eff,
      checkpoint_stats_, this->active_state(), this->workspace_budget_, fallback_fn, B, d_R_base, num_groups,
      total_moves, d_group_walker, d_group_elec, d_group_q_offsets, d_move_group, d_move_pos_3, d_sign_out,
      d_log_abs_out);
}

#define NF_INSTANTIATE_EVAL(T)                                                                                         \
  template void GpuNodusFormer<T>::eval_log_psi_chunk_impl(CudaContext&, DeviceArena&, std::size_t, const T*, T*, T*,  \
                                                           bool, std::size_t) const;                                   \
  template void GpuNodusFormer<T>::eval_log_psi_chunk(CudaContext&, std::size_t, const T*, T*, T*) const;              \
  template void GpuNodusFormer<T>::eval_log_psi_batch(CudaContext&, std::size_t, const T*, T*, T*) const;              \
  template void GpuNodusFormer<T>::eval_states_log_psi_batch(CudaContext&, std::size_t, const T*, T*, T*) const;       \
  template void GpuNodusFormer<T>::eval_val_grad_chunk_impl(CudaContext&, DeviceArena&, std::size_t, const T*, T*, T*, \
                                                            T*, const T*) const;                                       \
  template void GpuNodusFormer<T>::eval_val_grad_chunk(CudaContext&, std::size_t, const T*, T*, T*, T*, const T*)      \
      const;                                                                                                           \
  template void GpuNodusFormer<T>::eval_val_grad_batch(CudaContext&, std::size_t, const T*, T*, T*, T*, const T*)      \
      const;                                                                                                           \
  template bool GpuNodusFormer<T>::supports_single_electron_batch() const noexcept;                                    \
  template void GpuNodusFormer<T>::eval_single_electron_batch(CudaContext&, std::size_t, const T*, std::size_t,        \
                                                              std::size_t, const int*, const int*, const int*,         \
                                                              const int*, const T*, T*, T*) const;
NF_INSTANTIATE_EVAL(float)
NF_INSTANTIATE_EVAL(double)
#undef NF_INSTANTIATE_EVAL

}  // namespace ferminet::cuda
