#include "src/cuda/net_nodusformer_internal.cuh"
#include "src/cuda/net_nodusformer_slater.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ferminet::cuda {

namespace {
using namespace detail_nf;
// Build ONLY `ae` and `r_ae` (`[B_c * ne * na]`) without `O(N^2)` `ee / r_ee`!
template <typename T>
__global__ void build_raw_ae_only_kernel(std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t na,
                                         const T* R,
                                         const T* atoms,
                                         T* ae_out,
                                         T* r_ae_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * na)
    return;
  const std::size_t I = idx % na;
  const std::size_t bi = idx / na;
  const T* ri = R + bi * 3;
  const T* aI = atoms + I * 3;
  const T ux = ri[0] - aI[0];
  const T uy = ri[1] - aI[1];
  const T uz = ri[2] - aI[2];
  ae_out[idx * 3 + 0] = ux;
  ae_out[idx * 3 + 1] = uy;
  ae_out[idx * 3 + 2] = uz;
  r_ae_out[idx] = nf_sqrt(ux * ux + uy * uy + uz * uz);
}

template <typename T>
__global__ void pack_pair_weights_kernel(const T* P,
                                         PairWeightOffsets offs,
                                         std::size_t n_pair_layers,
                                         std::size_t H,
                                         T* dst_32_x_htot) {
  const std::size_t h_tot = n_pair_layers * H;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= kPairFeatDim * h_tot)
    return;
  const std::size_t m = idx / h_tot;
  const std::size_t col = idx % h_tot;
  const std::size_t l = col / H;
  const std::size_t h = col % H;
  dst_32_x_htot[idx] = P[offs.off[l] + m * H + h];
}

template <typename T>
__device__ __forceinline__ void eval_sigma_eff_dev(T raw_s, T sigma_min, T& s_eff, T* ds_out = nullptr) {
  constexpr T kBeta = static_cast<T>(net::NodusFormerWavefunction::kEnvelopeSigmaSoftplusBeta);
  const T x = kBeta * (raw_s - sigma_min);
  const T abs_x = nf_fabs(x);
  const T sp = nf_fmax(x, T(0)) + nf_log1p(nf_exp(-abs_x));
  s_eff = sigma_min + sp / kBeta;
  if (ds_out != nullptr) {
    if (x >= T(0)) {
      *ds_out = T(1) / (T(1) + nf_exp(-x));
    } else {
      const T ex = nf_exp(x);
      *ds_out = ex / (T(1) + ex);
    }
  }
}

template <typename T>
__global__ void transform_sigma_eff_kernel(std::size_t n,
                                           T sigma_min,
                                           const T* __restrict__ raw_sig,
                                           T* __restrict__ eff_sig_out,
                                           T* __restrict__ dsig_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n)
    return;
  T se = T(0), ds = T(0);
  eval_sigma_eff_dev<T>(raw_sig[idx], sigma_min, se, dsig_out ? &ds : nullptr);
  eff_sig_out[idx] = se;
  if (dsig_out != nullptr)
    dsig_out[idx] = ds;
}

__device__ inline double lr_norm_block_sum_256(double v) {
  constexpr unsigned int kFullMask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(kFullMask, v, off);
  }
  __shared__ double smem[8];
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  if (lane == 0)
    smem[warp] = v;
  __syncthreads();
  double total = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0;
  if (warp == 0) {
    for (int off = 4; off > 0; off >>= 1) {
      total += __shfl_xor_sync(kFullMask, total, off);
    }
    if (lane == 0)
      smem[0] = total;
  }
  __syncthreads();
  const double res = smem[0];
  __syncthreads();
  return res;
}

template <typename T>
__global__ void transform_olr_det_rms_norm_kernel(std::size_t d_a,
                                                  std::size_t k_tot,
                                                  std::size_t rank,
                                                  const T* __restrict__ raw_w,
                                                  T* __restrict__ eff_w_out,
                                                  double* __restrict__ inv_r_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n = d_a * rank;
  if (k >= k_tot || n == 0)
    return;
  const std::size_t mr = k_tot * rank;
  double local_ms = 0.0;
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const double v = static_cast<double>(raw_w[i * mr + k * rank + r]);
    local_ms += v * v;
  }
  const double ms = lr_norm_block_sum_256(local_ms);
  const double inv_r = 1.0 / sqrt(ms / static_cast<double>(n) + net::NodusFormerWavefunction::kLowrankHeadNormEps);
  if (inv_r_out != nullptr && threadIdx.x == 0)
    inv_r_out[k] = inv_r;
  if (eff_w_out == nullptr)
    return;
  const double s = (0.2 / sqrt(static_cast<double>(d_a))) * inv_r;
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    eff_w_out[idx] = static_cast<T>(static_cast<double>(raw_w[idx]) * s);
  }
}

template <typename T>
__global__ void transform_lv_det_rms_norm_kernel(std::size_t k_tot,
                                                 std::size_t rank,
                                                 std::size_t ne,
                                                 const T* __restrict__ raw_v,
                                                 T* __restrict__ eff_v_out,
                                                 double* __restrict__ inv_r_out) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n = rank * ne;
  if (k >= k_tot || n == 0)
    return;
  const T* src = raw_v + k * n;
  double local_ms = 0.0;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    const double v = static_cast<double>(src[j]);
    local_ms += v * v;
  }
  const double ms = lr_norm_block_sum_256(local_ms);
  const double inv_r = 1.0 / sqrt(ms / static_cast<double>(n) + net::NodusFormerWavefunction::kLowrankHeadNormEps);
  if (inv_r_out != nullptr && threadIdx.x == 0)
    inv_r_out[k] = inv_r;
  if (eff_v_out == nullptr)
    return;
  const double s = (1.0 / sqrt(static_cast<double>(rank))) * inv_r;
  T* dst = eff_v_out + k * n;
  for (std::size_t j = threadIdx.x; j < n; j += blockDim.x) {
    dst[j] = static_cast<T>(static_cast<double>(src[j]) * s);
  }
}

template <typename T>
__global__ void apply_lv_det_rms_norm_vjp_per_walker_kernel(std::size_t B_c,
                                                            std::size_t k_tot,
                                                            std::size_t rank,
                                                            std::size_t ne,
                                                            const T* __restrict__ raw_v,
                                                            const double* __restrict__ inv_r_k,
                                                            T* __restrict__ dv_b_inout) {
  const std::size_t bk = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t n = rank * ne;
  if (bk >= B_c * k_tot || n == 0)
    return;
  const std::size_t k = bk % k_tot;
  const T* src = raw_v + k * n;
  T* g = dv_b_inout + bk * n;
  const double inv_r = inv_r_k[k];
  const double s = (1.0 / sqrt(static_cast<double>(rank))) * inv_r;
  double dot = 0.0;
  for (std::size_t j = static_cast<std::size_t>(lane); j < n; j += 32) {
    dot += static_cast<double>(g[j]) * (static_cast<double>(src[j]) * inv_r);
  }
  constexpr unsigned int kFullMask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(kFullMask, dot, off);
  }
  const double c = dot / static_cast<double>(n);
  for (std::size_t j = static_cast<std::size_t>(lane); j < n; j += 32) {
    const double u = static_cast<double>(src[j]) * inv_r;
    g[j] = static_cast<T>(s * (static_cast<double>(g[j]) - c * u));
  }
}

template <typename T>
__global__ void apply_olr_det_rms_norm_vjp_accum_kernel(std::size_t d_a,
                                                        std::size_t k_tot,
                                                        std::size_t rank,
                                                        const T* __restrict__ raw_w,
                                                        const double* __restrict__ inv_r_k,
                                                        const T* __restrict__ g_eff,
                                                        T* __restrict__ g_raw_acc) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x);
  const std::size_t n = d_a * rank;
  if (k >= k_tot || n == 0)
    return;
  const std::size_t mr = k_tot * rank;
  const double inv_r = inv_r_k[k];
  const double s = (0.2 / sqrt(static_cast<double>(d_a))) * inv_r;
  double local_dot = 0.0;
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    local_dot += static_cast<double>(g_eff[idx]) * (static_cast<double>(raw_w[idx]) * inv_r);
  }
  const double dot = lr_norm_block_sum_256(local_dot);
  const double c = dot / static_cast<double>(n);
  for (std::size_t t = threadIdx.x; t < n; t += blockDim.x) {
    const std::size_t i = t / rank;
    const std::size_t r = t % rank;
    const std::size_t idx = i * mr + k * rank + r;
    const double u = static_cast<double>(raw_w[idx]) * inv_r;
    const double proj = s * (static_cast<double>(g_eff[idx]) - c * u);
    g_raw_acc[idx] = static_cast<T>(static_cast<double>(g_raw_acc[idx]) + proj);
  }
}

template <typename T>
__global__ void transform_pi_rms_norm_kernel(std::size_t na,
                                             std::size_t n_cols,
                                             const T* __restrict__ raw_pi,
                                             T* __restrict__ eff_pi_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= n_cols || na == 0)
    return;
  double ms = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double v = static_cast<double>(raw_pi[I * n_cols + m]);
    ms += v * v;
  }
  const double s = 1.0 / sqrt(ms / static_cast<double>(na) + net::NodusFormerWavefunction::kEnvelopePiNormEps);
  for (std::size_t I = 0; I < na; ++I) {
    eff_pi_out[I * n_cols + m] = static_cast<T>(static_cast<double>(raw_pi[I * n_cols + m]) * s);
  }
}

template <typename T>
__global__ void apply_pi_rms_norm_vjp_per_walker_kernel(std::size_t B_c,
                                                        std::size_t na,
                                                        std::size_t n_cols,
                                                        const T* __restrict__ raw_pi,
                                                        T* __restrict__ dpi_b_inout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * n_cols || na == 0)
    return;
  const std::size_t b = idx / n_cols;
  const std::size_t m = idx % n_cols;
  const double inv_na = 1.0 / static_cast<double>(na);
  double ms = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double v = static_cast<double>(raw_pi[I * n_cols + m]);
    ms += v * v;
  }
  const double s = 1.0 / sqrt(ms * inv_na + net::NodusFormerWavefunction::kEnvelopePiNormEps);
  T* base = dpi_b_inout + b * (na * n_cols) + m;
  double dot = 0.0;
  for (std::size_t I = 0; I < na; ++I) {
    const double pi_eff = static_cast<double>(raw_pi[I * n_cols + m]) * s;
    dot += static_cast<double>(base[I * n_cols]) * pi_eff;
  }
  const double c = dot * inv_na;
  for (std::size_t I = 0; I < na; ++I) {
    const double pi_eff = static_cast<double>(raw_pi[I * n_cols + m]) * s;
    const double g_eff = static_cast<double>(base[I * n_cols]);
    base[I * n_cols] = static_cast<T>(s * (g_eff - c * pi_eff));
  }
}

template <typename T>
__global__ void eval_en_jastrow_primal_accum_kernel(std::size_t B_c,
                                                    std::size_t ne,
                                                    std::size_t na,
                                                    const T* __restrict__ en_params,
                                                    const T* __restrict__ d_r_ae,
                                                    T* __restrict__ d_log_abs_inout) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c || d_log_abs_inout == nullptr || na == 0)
    return;
  constexpr double eps2 =
      net::NodusFormerWavefunction::kEnJastrowAlphaEps * net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  double acc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const T* r_row = d_r_ae + (b * ne + i) * na;
    for (std::size_t I = 0; I < na; ++I) {
      const double cI = static_cast<double>(en_params[I]);
      const double alpI = static_cast<double>(en_params[na + I]);
      const double aI = sqrt(alpI * alpI + eps2);
      acc += (cI * aI * aI) / (aI + static_cast<double>(r_row[I]));
    }
  }
  acc = warp_sum_nf<double>(acc);
  if (lane == 0) {
    d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + acc);
  }
}

template <typename T>
__global__ void eval_en_jastrow_jet_accum_kernel(std::size_t B_c,
                                                 std::size_t ne,
                                                 std::size_t na,
                                                 const T* __restrict__ en_params,
                                                 ConstDeviceJetView<T> rae_loc_5p,
                                                 bool has_metric,
                                                 T* __restrict__ d_log_abs_inout,
                                                 T* __restrict__ d_grad_inout,
                                                 T* __restrict__ d_lap_inout) {
  const std::size_t b = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (b >= B_c || na == 0)
    return;
  constexpr double eps2 =
      net::NodusFormerWavefunction::kEnJastrowAlphaEps * net::NodusFormerWavefunction::kEnJastrowAlphaEps;
  constexpr double kTiny = 1e-30;
  double val_acc = 0.0;
  double lap_acc = 0.0;
  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    const std::size_t bi = b * ne + i;
    const T* rv = rae_loc_5p.val_ptr(bi);
    const T* rg0 = rae_loc_5p.grad_ptr(bi, 0);
    const T* rg1 = rae_loc_5p.grad_ptr(bi, 1);
    const T* rg2 = rae_loc_5p.grad_ptr(bi, 2);
    const T* rlp = rae_loc_5p.lap_ptr(bi);
    double gx = 0.0, gy = 0.0, gz = 0.0;
    for (std::size_t I = 0; I < na; ++I) {
      const double cI = static_cast<double>(en_params[I]);
      const double alpI = static_cast<double>(en_params[na + I]);
      const double aI = sqrt(alpI * alpI + eps2);
      const double ca2 = cI * aI * aI;
      const double r = static_cast<double>(rv[I]);
      const double inv_apr = 1.0 / (aI + r);
      val_acc += ca2 * inv_apr;
      if (r > kTiny) {
        const double dr0 = static_cast<double>(rg0[I]);
        const double dr1 = static_cast<double>(rg1[I]);
        const double dr2 = static_cast<double>(rg2[I]);
        const double f1 = -ca2 * inv_apr * inv_apr;
        gx += f1 * dr0;
        gy += f1 * dr1;
        gz += f1 * dr2;
        if (d_lap_inout != nullptr) {
          const double inv_apr3 = inv_apr * inv_apr * inv_apr;
          if (!has_metric) {
            lap_acc += (-2.0 * ca2 * aI * inv_apr3) / r;
          } else {
            const double rl = static_cast<double>(rlp[I]);
            const double gr2 = dr0 * dr0 + dr1 * dr1 + dr2 * dr2;
            lap_acc += -ca2 * inv_apr3 * (aI * rl + (r * rl - 2.0 * gr2));
          }
        }
      }
    }
    if (d_grad_inout != nullptr) {
      T* gd = d_grad_inout + (b * ne + i) * 3;
      gd[0] = static_cast<T>(static_cast<double>(gd[0]) + gx);
      gd[1] = static_cast<T>(static_cast<double>(gd[1]) + gy);
      gd[2] = static_cast<T>(static_cast<double>(gd[2]) + gz);
    }
  }
  if (d_log_abs_inout != nullptr) {
    val_acc = warp_sum_nf<double>(val_acc);
    if (lane == 0) {
      d_log_abs_inout[b] = static_cast<T>(static_cast<double>(d_log_abs_inout[b]) + val_acc);
    }
  }
  if (d_lap_inout != nullptr) {
    lap_acc = warp_sum_nf<double>(lap_acc);
    if (lane == 0) {
      d_lap_inout[b] = static_cast<T>(static_cast<double>(d_lap_inout[b]) + lap_acc);
    }
  }
}

__global__ void shift_raw_logdets_kernel(std::size_t B,
                                         std::size_t K_det,
                                         const double* __restrict__ delta_k,
                                         double* __restrict__ raw_logdets) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * K_det)
    return;
  const double v = raw_logdets[idx];
  if (isfinite(v)) {
    raw_logdets[idx] = v - delta_k[idx % K_det];
  }
}

template <typename T>
__global__ void nf_env_isotropic_primal_kernel(std::size_t B_c,
                                               std::size_t nelec_tot,
                                               std::size_t row_offset,
                                               std::size_t n_el,
                                               std::size_t na,
                                               std::size_t D_out,
                                               const T* __restrict__ pi,
                                               const T* __restrict__ sigma_eff,
                                               const T* __restrict__ d_r_ae_all,
                                               T* __restrict__ env_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t rows = B_c * n_el;
  if (idx >= rows * D_out)
    return;
  const std::size_t r_idx = idx / D_out;
  const std::size_t m = idx % D_out;
  const std::size_t b = r_idx / n_el;
  const std::size_t i = row_offset + (r_idx % n_el);
  const T* r_row = d_r_ae_all + (b * nelec_tot + i) * na;
  T acc = T(0);
  for (std::size_t I = 0; I < na; ++I) {
    const std::size_t pm = I * D_out + m;
    acc = nf_fma(pi[pm], nf_exp(-sigma_eff[pm] * r_row[I]), acc);
  }
  env_out[idx] = acc;
}

template <typename T>
__global__ void nf_env_isotropic_vjp_per_walker_kernel(std::size_t B_c,
                                                       std::size_t nelec_tot,
                                                       std::size_t row_offset,
                                                       std::size_t n_el,
                                                       std::size_t na,
                                                       std::size_t D_out,
                                                       const T* __restrict__ pi,
                                                       const T* __restrict__ sigma_eff,
                                                       const T* __restrict__ dsigma_eff,
                                                       const T* __restrict__ d_r_ae_all,
                                                       const T* __restrict__ dEnv,
                                                       T* __restrict__ dpi_b,
                                                       T* __restrict__ dsig_b) {
  const std::size_t sz = na * D_out;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * sz)
    return;
  const std::size_t b = idx / sz;
  const std::size_t pm = idx % sz;
  const std::size_t I = pm / D_out;
  const std::size_t m = pm % D_out;
  const T pi_v = pi[pm];
  const T sig_v = sigma_eff[pm];
  const T ds_v = (dsigma_eff != nullptr) ? dsigma_eff[pm] : T(1);
  T g_pi = T(0);
  T g_sig = T(0);
  for (std::size_t el = 0; el < n_el; ++el) {
    const std::size_t i = row_offset + el;
    const T r = d_r_ae_all[(b * nelec_tot + i) * na + I];
    const T e = nf_exp(-sig_v * r);
    const T dE = dEnv[(b * n_el + el) * D_out + m];
    g_pi = nf_fma(dE, e, g_pi);
    g_sig = nf_fma(-dE * pi_v, r * e, g_sig);
  }
  dpi_b[idx] = g_pi;
  dsig_b[idx] = g_sig * ds_v;
}

template <typename T>
__global__ void pack_qkv_weights_kernel(std::size_t rows,
                                        std::size_t c0,
                                        std::size_t c1,
                                        std::size_t c2,
                                        std::size_t c3,
                                        const T* w0,
                                        T scale0,
                                        const T* w1,
                                        const T* w2,
                                        const T* w3,
                                        T* dst) {
  const std::size_t total_cols = c0 + c1 + c2 + c3;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * total_cols)
    return;
  const std::size_t r = idx / total_cols;
  const std::size_t c = idx % total_cols;
  if (c < c0) {
    dst[idx] = w0[r * c0 + c] * scale0;
  } else if (c < c0 + c1) {
    dst[idx] = w1[r * c1 + (c - c0)];
  } else if (c < c0 + c1 + c2) {
    dst[idx] = w2[r * c2 + (c - c0 - c1)];
  } else {
    dst[idx] = w3[r * c3 + (c - c0 - c1 - c2)];
  }
}

template <typename T>
__global__ void build_1e_feat_with_spin_primal_kernel(std::size_t B_c,
                                                      detail::GpuFeatureParams fp,
                                                      const T* ae,
                                                      const T* r_ae,
                                                      const T* spins,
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

  const std::size_t stride_a = nf_atom_feature_dim(fp);
  for (std::size_t I = 0; I < na; ++I) {
    const std::size_t idx = bi * na + I;
    const T ux = ae[idx * 3 + 0];
    const T uy = ae[idx * 3 + 1];
    const T uz = ae[idx * 3 + 2];
    T* dst = dst_row + I * stride_a;
    if (fp.kind == 0) {
      const T r = r_ae[idx];
      if (!fp.rescale_inputs) {
        dst[0] = r;
        dst[1] = ux;
        dst[2] = uy;
        dst[3] = uz;
      } else {
        T s = T(0), ds = T(0), d2s = T(0);
        nf_rescale_derivs_dev<T>(r, s, ds, d2s);
        dst[0] = nf_log1p(r);
        dst[1] = ux * s;
        dst[2] = uy * s;
        dst[3] = uz * s;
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

template <typename T>
__global__ void tanh_bias_nf_kernel(const T* lin, const T* bias, T* out, std::size_t rows, std::size_t cols) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  out[idx] = nf_tanh(lin[idx] + bias[idx % cols]);
}

template <typename T>
__global__ void fused_tanh_res_g0_rmsnorm_primal_warp_kernel(const T* x_in,
                                                             const T* z_lin,
                                                             const T* z_bias,
                                                             const T* g0,
                                                             const T* g0_scale,
                                                             const T* norm_scale,
                                                             T* tanh_out,
                                                             T* prenorm_out,
                                                             T* out,
                                                             std::size_t rows,
                                                             std::size_t C,
                                                             std::size_t z_ld = 0) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  const std::size_t base = row * C;
  z_lin += row * (z_ld ? z_ld : C);
  T ms = T(0);
  // Keep each lane's residuals live across the reduction on the default backbone.
  // x_in and out may alias. Preserve the original per-lane FMA order.
  if (C == 256 && norm_scale && !prenorm_out && !tanh_out) {
    T pre[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = lane + 32 * j;
      T v = x_in[base + c] + nf_tanh(z_lin[c] + z_bias[c]);
      if (g0_scale && g0)
        v = nf_fma(g0_scale[c], g0[base + c], v);
      pre[j] = v;
      ms = nf_fma(v, v, ms);
    }
    const T s = nf_rsqrt(warp_sum_nf<T>(ms) / T(256) + T(kRmsNormEps));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = lane + 32 * j;
      out[base + c] = norm_scale[c] * pre[j] * s;
    }
    return;
  }
  for (std::size_t c = lane; c < C; c += 32) {
    const T th = nf_tanh(z_lin[c] + z_bias[c]);
    if (tanh_out != nullptr)
      tanh_out[base + c] = th;
    T pre = x_in[base + c] + th;
    if (g0_scale != nullptr && g0 != nullptr) {
      pre = nf_fma(g0_scale[c], g0[base + c], pre);
    }
    if (prenorm_out != nullptr)
      prenorm_out[base + c] = pre;
    if (norm_scale == nullptr) {
      out[base + c] = pre;
    } else {
      ms = nf_fma(pre, pre, ms);
    }
  }
  if (norm_scale == nullptr)
    return;

  const T s = nf_rsqrt(warp_sum_nf<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
  for (std::size_t c = lane; c < C; c += 32) {
    T pre;
    if (prenorm_out != nullptr) {
      pre = prenorm_out[base + c];
    } else {
      const T th = nf_tanh(z_lin[c] + z_bias[c]);
      pre = x_in[base + c] + th;
      if (g0_scale != nullptr && g0 != nullptr) {
        pre = nf_fma(g0_scale[c], g0[base + c], pre);
      }
    }
    out[base + c] = norm_scale[c] * pre * s;
  }
}

template <typename T>
__global__ void rmsnorm_primal_warp_kernel(const T* X, const T* scale, T* Y, std::size_t rows, std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  const T* xr = X + row * C;
  T* yr = Y + row * C;
  T ms = T(0);
  for (std::size_t c = lane; c < C; c += 32) {
    const T v = xr[c];
    ms = nf_fma(v, v, ms);
  }
  const T s = nf_rsqrt(warp_sum_nf<T>(ms) / static_cast<T>(C) + static_cast<T>(kRmsNormEps));
  for (std::size_t c = lane; c < C; c += 32) {
    yr[c] = scale[c] * xr[c] * s;
  }
}

template <typename T, bool kUpairBias>
__global__ void biased_attention_primal_strided_kernel(std::size_t B_c,
                                                       std::size_t ne,
                                                       std::size_t H,
                                                       std::size_t qk_dim,
                                                       std::size_t v_dim,
                                                       const T* Q,
                                                       const T* K,
                                                       const T* V,
                                                       const T* bias_all,
                                                       std::size_t bias_ld,
                                                       std::size_t bias_col0,
                                                       T* out,
                                                       bool accum_out,
                                                       T* probs_out,
                                                       std::size_t q_ld = 0,
                                                       std::size_t k_ld = 0,
                                                       std::size_t v_ld = 0) {
  __shared__ T s_qi[4][32];
  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);

  const int w = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(w);
  if (idx >= B_c * H * ne)
    return;

  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const std::size_t q_stride = (q_ld > 0) ? q_ld : d_qk;
  const std::size_t k_stride = (k_ld > 0) ? k_ld : d_qk;
  const std::size_t v_stride = (v_ld > 0) ? v_ld : d_v;
  const T* qi_g = Q + (b * ne + i) * q_stride + h * qk_dim;
  if (qk_dim <= 32 && static_cast<std::size_t>(lane) < qk_dim) {
    s_qi[w][lane] = qi_g[lane];
  }
  __syncwarp();

  T* s_w = s_base + static_cast<std::size_t>(w) * ne;
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;
  const std::size_t h_col = bias_col0 + h;

  // One key per lane. Broadcast its probability directly to both output columns,
  // keeping the same max/sum reduction and increasing-j FMA order as below.
  if (kUpairBias && qk_dim == 8 && v_dim == 64 && ne <= 32) {
    const unsigned int n = static_cast<unsigned int>(ne);
    T z = nf_neg_inf<T>();
    if (lane < n) {
      z = T(0);
      if (lane != i && bias_all) {
        const std::size_t j = lane;
        const auto up = upair_index_dev(i < j ? i : j, i < j ? j : i, ne);
        z = bias_all[(b * n_upairs + up) * bias_ld + h_col];
      }
      const T* kj = K + (b * ne + lane) * k_stride + h * 8;
#pragma unroll
      for (int m = 0; m < 8; ++m)
        z = nf_fma(s_qi[w][m], kj[m], z);
    }
    const T max_z = warp_max_nf<T>(z);
    const T e = lane < n ? nf_exp(z - max_z) : T(0);
    const T p = e * (T(1) / warp_sum_nf<T>(e));
    if (probs_out && lane < n)
      probs_out[idx * ne + lane] = p;
    T* oi = out + (b * ne + i) * d_v + h * 64 + lane;
    T lo = accum_out ? oi[0] : T(0);
    T hi = accum_out ? oi[32] : T(0);
    const T* v = V + b * ne * v_stride + h * 64 + lane;
#pragma unroll 4
    for (unsigned int j = 0; j < n; ++j) {
      const T weight = __shfl_sync(kFullMask, p, j);
      lo = nf_fma(weight, v[j * v_stride], lo);
      hi = nf_fma(weight, v[j * v_stride + 32], hi);
    }
    oi[0] = lo;
    oi[32] = hi;
    return;
  }

  T max_z = nf_neg_inf<T>();
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* kj = K + (b * ne + j) * k_stride + h * qk_dim;
    T z = T(0);
    if constexpr (kUpairBias) {
      if (j != i && bias_all != nullptr) {
        const std::size_t a = (i < j) ? i : j;
        const std::size_t b_e = (i < j) ? j : i;
        const std::size_t up = upair_index_dev(a, b_e, ne);
        z = bias_all[(b * n_upairs + up) * bias_ld + h_col];
      }
    } else {
      z = bias_all[((b * ne + i) * ne + j) * bias_ld + h_col];
    }
    if (qk_dim <= 32) {
      for (std::size_t m = 0; m < qk_dim; ++m)
        z = nf_fma(s_qi[w][m], kj[m], z);
    } else {
      for (std::size_t m = 0; m < qk_dim; ++m)
        z = nf_fma(qi_g[m], kj[m], z);
    }
    s_w[j] = z;
    if (z > max_z)
      max_z = z;
  }
  max_z = warp_max_nf<T>(max_z);

  T sum_e = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T e = nf_exp(s_w[j] - max_z);
    s_w[j] = e;
    sum_e += e;
  }
  const T inv_s = T(1) / warp_sum_nf<T>(sum_e);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T p = s_w[j] * inv_s;
    s_w[j] = p;
    if (probs_out != nullptr) {
      probs_out[((b * H + h) * ne + i) * ne + j] = p;
    }
  }
  __syncwarp();

  T* oi = out + (b * ne + i) * d_v + h * v_dim;
  if (v_dim <= 16) {
    const std::size_t sub_id = static_cast<std::size_t>(lane >> 4);
    const std::size_t sub_lane = static_cast<std::size_t>(lane & 15);
    T acc = T(0);
    if (sub_lane < v_dim) {
      for (std::size_t j = sub_id; j < ne; j += 2) {
        acc = nf_fma(s_w[j], V[(b * ne + j) * v_stride + h * v_dim + sub_lane], acc);
      }
    }
    acc += __shfl_xor_sync(kFullMask, acc, 16);
    if (sub_id == 0 && sub_lane < v_dim) {
      oi[sub_lane] = accum_out ? (oi[sub_lane] + acc) : acc;
    }
  } else {
    for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
      T acc = accum_out ? oi[d] : T(0);
      for (std::size_t j = 0; j < ne; ++j) {
        acc = nf_fma(s_w[j], V[(b * ne + j) * v_stride + h * v_dim + d], acc);
      }
      oi[d] = acc;
    }
  }
}

template <typename T>
__global__ void scatter_orb_env_kernel(std::size_t B_c,
                                       std::size_t ne,
                                       std::size_t ns,
                                       std::size_t s0,
                                       std::size_t k_tot,
                                       std::size_t M,
                                       const T* lin_ch,
                                       const T* bias,
                                       const T* env_ch,
                                       T* lin_plus_bias_out,
                                       T* dst_b_k_n_m) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * ns * k_tot * M;
  if (idx >= total)
    return;
  const std::size_t m = idx % M;
  std::size_t rem = idx / M;
  const std::size_t k = rem % k_tot;
  rem /= k_tot;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;

  const std::size_t col = k * M + m;
  const std::size_t src_i = (b * ns + il) * (k_tot * M) + col;
  const T lv = lin_ch[src_i] + (bias ? bias[col] : T(0));
  if (lin_plus_bias_out)
    lin_plus_bias_out[src_i] = lv;
  dst_b_k_n_m[((b * k_tot + k) * ne + (s0 + il)) * M + m] = lv * env_ch[src_i];
}

template <typename T>
__global__ void assemble_lowrank_A_kernel(std::size_t B_c,
                                          std::size_t k_tot,
                                          std::size_t ne,
                                          std::size_t rank,
                                          const T* a1e_opt,
                                          const T* plr,
                                          const T* v_mat,
                                          T* full_A) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = B_c * k_tot * ne * ne;
  if (idx >= total)
    return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;

  T acc = (a1e_opt != nullptr) ? a1e_opt[idx] : full_A[idx];
  const T* p_row = plr + ((b * k_tot + k) * ne + i) * rank;
  const T* v_k = v_mat + k * rank * ne;
  for (std::size_t r = 0; r < rank; ++r) {
    acc = nf_fma(p_row[r], v_k[r * ne + j], acc);
  }
  full_A[idx] = acc;
}

// =============================================================================
// Hybrid Determinant Kernels (`ne <= 32` Multi-Warp Native-T LU + `32 < ne <= 108` Block LU)
// =============================================================================

template <typename T>
__global__ void nf_thread_lu4_only_kernel(std::size_t M_mats,
                                          int N,
                                          const T* __restrict__ A_mats,
                                          double* __restrict__ signs_out,
                                          double* __restrict__ logdets_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= M_mats)
    return;

  const int NN = N * N;
  const T* src = A_mats + m * static_cast<std::size_t>(NN);
  double a[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      a[r][c] = (r < N && c < N) ? static_cast<double>(src[r * N + c]) : ((r == c) ? 1.0 : 0.0);
    }
  }

  double sign = 1.0;
  double logabs = 0.0;
  for (int p = 0; p < N; ++p) {
    int piv_row = p;
    double max_abs = fabs(a[p][p]);
    for (int r = p + 1; r < N; ++r) {
      const double v = fabs(a[r][p]);
      if (v > max_abs) {
        max_abs = v;
        piv_row = r;
      }
    }
    if (!(max_abs > 0.0) || !isfinite(max_abs)) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
      return;
    }
    if (piv_row != p) {
      sign = -sign;
      for (int c = p; c < N; ++c) {
        const double tmp = a[p][c];
        a[p][c] = a[piv_row][c];
        a[piv_row][c] = tmp;
      }
    }
    const double piv = a[p][p];
    if (piv < 0.0)
      sign = -sign;
    logabs += log(fabs(piv));
    const double inv_piv = 1.0 / piv;
    for (int r = p + 1; r < N; ++r) {
      const double f = a[r][p] * inv_piv;
      for (int c = p + 1; c < N; ++c) {
        a[r][c] = fma(-f, a[p][c], a[r][c]);
      }
    }
  }
  signs_out[m] = sign;
  logdets_out[m] = logabs;
}

template <typename T, int kSub, int kMaxN>
__global__ void nf_subwarp_lu_only_kernel(std::size_t M_mats,
                                          int N,
                                          const T* __restrict__ A_mats,
                                          double* __restrict__ signs_out,
                                          double* __restrict__ logdets_out) {
  constexpr int kMatsPerBlk = 128 / kSub;
  constexpr int kStride = kMaxN + 1;
  __shared__ double smem_A[kMatsPerBlk][kMaxN * kStride];
  __shared__ double smem_fac[kMatsPerBlk][kMaxN];

  const int sub_id = static_cast<int>(threadIdx.x) / kSub;
  const int slane = static_cast<int>(threadIdx.x) & (kSub - 1);
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kMatsPerBlk + static_cast<std::size_t>(sub_id);
  const bool active = (m < M_mats);

  const int NN = N * N;
  double* s_A = smem_A[sub_id];
  double* s_fac = smem_fac[sub_id];
  if (active) {
    const T* src = A_mats + m * static_cast<std::size_t>(NN);
    for (int idx = slane; idx < NN; idx += kSub) {
      const int r = idx / N;
      const int c = idx % N;
      s_A[r * kStride + c] = static_cast<double>(src[idx]);
    }
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = !active;
  for (int p = 0; p < N; ++p) {
    double my_abs = (!singular && slane >= p && slane < N) ? fabs(s_A[slane * kStride + p]) : -1.0;
    int my_row = slane;
#pragma unroll
    for (int offset = kSub / 2; offset > 0; offset >>= 1) {
      const double oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!singular && (!(my_abs > 0.0) || !isfinite(my_abs))) {
      singular = true;
      sign = 0.0;
      logabs = -INFINITY;
    }
    if (!singular && my_row != p) {
      sign = -sign;
      if (slane >= p && slane < N) {
        const double ta = s_A[p * kStride + slane];
        s_A[p * kStride + slane] = s_A[my_row * kStride + slane];
        s_A[my_row * kStride + slane] = ta;
      }
    }
    __syncwarp();
    if (!singular) {
      const double piv = s_A[p * kStride + p];
      if (piv < 0.0)
        sign = -sign;
      if (slane == 0)
        logabs += log(fabs(piv));
      if (p + 1 < N) {
        const double inv_piv = 1.0 / piv;
        if (slane > p && slane < N)
          s_fac[slane] = s_A[slane * kStride + p] * inv_piv;
      }
    }
    __syncwarp();
    if (!singular && p + 1 < N) {
      for (int idx = slane; idx < NN; idx += kSub) {
        const int r = idx / N;
        const int c = idx % N;
        if (r > p && c > p) {
          s_A[r * kStride + c] = fma(-s_fac[r], s_A[p * kStride + c], s_A[r * kStride + c]);
        }
      }
    }
    __syncwarp();
  }
  if (active && slane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }
}

template <typename T, int kMaxN, int kWarps>
__global__ void nf_warp_lu_only_kernel(std::size_t M_mats,
                                       int N,
                                       const T* A_mats,
                                       double* signs_out,
                                       double* logdets_out) {
  __shared__ double smem_A[kWarps][kMaxN * kMaxN];
  __shared__ double smem_fac[kWarps][32];

  const int w = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kWarps + static_cast<std::size_t>(w);
  if (m >= M_mats)
    return;

  const int NN = N * N;
  double* s_A = smem_A[w];
  double* s_fac = smem_fac[w];
  const T* src = A_mats + m * static_cast<std::size_t>(NN);
  for (int idx = lane; idx < NN; idx += 32) {
    s_A[idx] = static_cast<double>(src[idx]);
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  for (int p = 0; p < N; ++p) {
    double my_abs = (lane >= p && lane < N) ? fabs(s_A[lane * N + p]) : -1.0;
    int my_row = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const double oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > 0.0) || !isfinite(my_abs)) {
      sign = 0.0;
      logabs = -INFINITY;
      break;
    }
    if (my_row != p) {
      sign = -sign;
      if (lane >= p && lane < N) {
        const double ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[my_row * N + lane];
        s_A[my_row * N + lane] = ta;
      }
      __syncwarp();
    }
    const double piv = s_A[p * N + p];
    if (piv < 0.0)
      sign = -sign;
    if (lane == 0)
      logabs += log(fabs(piv));
    if (p + 1 < N) {
      const double inv_piv = 1.0 / piv;
      if (lane > p && lane < N)
        s_fac[lane] = s_A[lane * N + p] * inv_piv;
      __syncwarp();
      for (int idx = lane; idx < NN; idx += 32) {
        const int r = idx / N;
        const int c = idx % N;
        if (r > p && c > p)
          s_A[idx] = fma(-s_fac[r], s_A[p * N + c], s_A[idx]);
      }
      __syncwarp();
    }
  }
  if (lane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }
}

template <typename T, int kMaxN, int kWarps>
__global__ void nf_warp_lu_inv_kernel(std::size_t M_mats,
                                      int N,
                                      const T* A_mats,
                                      double* signs_out,
                                      double* logdets_out,
                                      T* ainv_typed_out) {
  __shared__ T smem_A[kWarps][kMaxN * kMaxN];
  __shared__ T smem_inv[kWarps][kMaxN * kMaxN];
  __shared__ T smem_fac[kWarps][32];

  const int w = threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * kWarps + static_cast<std::size_t>(w);
  if (m >= M_mats)
    return;

  const int NN = N * N;
  T* s_A = smem_A[w];
  T* s_inv = smem_inv[w];
  T* s_fac = smem_fac[w];

  const T* src = A_mats + m * static_cast<std::size_t>(NN);
  for (int idx = lane; idx < NN; idx += 32) {
    s_A[idx] = src[idx];
    s_inv[idx] = ((idx / N) == (idx % N)) ? T(1) : T(0);
  }
  __syncwarp();

  double sign = 1.0;
  double logabs = 0.0;
  bool singular = false;

  for (int p = 0; p < N; ++p) {
    T my_abs = (lane >= p && lane < N) ? nf_fabs(s_A[lane * N + p]) : T(-1);
    int my_row = lane;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      const T oa = __shfl_xor_sync(kFullMask, my_abs, offset);
      const int orow = __shfl_xor_sync(kFullMask, my_row, offset);
      if (oa > my_abs || (oa == my_abs && orow < my_row)) {
        my_abs = oa;
        my_row = orow;
      }
    }
    if (!(my_abs > T(0))) {
      singular = true;
      sign = 0.0;
      logabs = -INFINITY;
      break;
    }
    if (my_row != p) {
      sign = -sign;
      if (lane < N) {
        const T ta = s_A[p * N + lane];
        s_A[p * N + lane] = s_A[my_row * N + lane];
        s_A[my_row * N + lane] = ta;
        const T ti = s_inv[p * N + lane];
        s_inv[p * N + lane] = s_inv[my_row * N + lane];
        s_inv[my_row * N + lane] = ti;
      }
      __syncwarp();
    }
    const T piv = s_A[p * N + p];
    if (piv < T(0))
      sign = -sign;
    if (lane == 0)
      logabs += static_cast<double>(nf_log(nf_fabs(piv)));
    const T inv_piv = T(1) / piv;
    __syncwarp();

    if (lane < N) {
      s_A[p * N + lane] = (lane == p) ? T(1) : (s_A[p * N + lane] * inv_piv);
      s_inv[p * N + lane] *= inv_piv;
      s_fac[lane] = (lane == p) ? T(0) : s_A[lane * N + p];
    }
    __syncwarp();

    for (int idx = lane; idx < NN; idx += 32) {
      const int r = idx / N;
      if (r != p) {
        const int c = idx % N;
        const T f = s_fac[r];
        s_A[idx] = (c == p) ? T(0) : nf_fma(-f, s_A[p * N + c], s_A[idx]);
        s_inv[idx] = nf_fma(-f, s_inv[p * N + c], s_inv[idx]);
      }
    }
    __syncwarp();
  }

  if (lane == 0) {
    signs_out[m] = sign;
    logdets_out[m] = logabs;
  }

  const std::size_t base_nn = m * static_cast<std::size_t>(NN);
  if (singular) {
    if (ainv_typed_out) {
      for (int idx = lane; idx < NN; idx += 32)
        ainv_typed_out[base_nn + idx] = T(0);
    }
    return;
  }
  if (ainv_typed_out) {
    for (int idx = lane; idx < NN; idx += 32) {
      ainv_typed_out[base_nn + idx] = s_inv[idx];
    }
  }
}

template <typename T>
__global__ void block_slogdet_and_inv_kernel(std::size_t M_mats,
                                             std::size_t N,
                                             const T* A_mats,
                                             double* signs_out,
                                             double* logdets_out,
                                             T* ainv_out) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x);
  if (m >= M_mats)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t nn = N * N;

  extern __shared__ unsigned char smem_raw[];
  double* s_max = reinterpret_cast<double*>(smem_raw);
  int* s_idx = reinterpret_cast<int*>(s_max + 8);
  int* s_sign = s_idx + 8;
  int* s_sing = s_sign + 1;
  int* piv = s_sing + 1;
  T* lu = reinterpret_cast<T*>(smem_raw + 640);
  T* minv = lu + nn;

  const T* src = A_mats + m * nn;
  for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256) {
    lu[i] = src[i];
  }
  __syncthreads();

  double ld = 0.0;
  const bool singular = block_lu_factor_smem<T>(N, lu, piv, s_max, s_idx, s_sign, s_sing, ld);
  if (singular) {
    if (tid == 0) {
      signs_out[m] = 0.0;
      logdets_out[m] = -INFINITY;
    }
    if (ainv_out) {
      T* inv = ainv_out + m * nn;
      for (std::size_t i = static_cast<std::size_t>(tid); i < nn; i += 256)
        inv[i] = T(0);
    }
    return;
  }

  if (tid == 0) {
    signs_out[m] = static_cast<double>(*s_sign);
    logdets_out[m] = ld;
  }
  if (ainv_out) {
    block_lu_invert_smem<T>(N, lu, piv, minv, ainv_out + m * nn);
  }
}

template <typename T>
__global__ void fp64_slogdet_and_inv_fallback_kernel(std::size_t M_mats,
                                                     std::size_t N,
                                                     const T* A_mats,
                                                     double* lu_scratch,
                                                     int* piv_scratch,
                                                     double* signs_out,
                                                     double* logdets_out,
                                                     T* ainv_out) {
  const int lane = threadIdx.x & 31;
  const std::size_t m = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (m >= M_mats)
    return;

  const std::size_t nn = N * N;
  double* lu = lu_scratch + m * nn;
  for (std::size_t i = lane; i < nn; i += 32)
    lu[i] = static_cast<double>(A_mats[m * nn + i]);

  constexpr double min_pivot = std::is_same_v<T, float> ? 1.0e-30 : 1.0e-300;
  slogdet_and_inv_warp(N, lu, piv_scratch + m * N, signs_out + m, logdets_out + m,
                       ainv_out ? ainv_out + m * nn : nullptr, min_pivot);
}

// cuBLAS uses column-major matrices. Transpose explicitly so partial pivoting
// searches the same columns as the native row-major factorization.
__global__ void transpose_slater_matrices(std::size_t n,
                                          const double* src,
                                          double* dst,
                                          const double* signs = nullptr) {
  __shared__ double tile[32][33];
  const std::size_t m = blockIdx.z;
  const std::size_t offset = m * n * n;
  const std::size_t x = blockIdx.x * 32 + threadIdx.x;
  const std::size_t y = blockIdx.y * 32 + threadIdx.y;
  const bool singular = signs && signs[m] == 0.0;
  for (int j = 0; j < 32; j += 8) {
    if (x < n && y + j < n)
      tile[threadIdx.y + j][threadIdx.x] = singular ? 0.0 : src[offset + (y + j) * n + x];
  }
  __syncthreads();
  const std::size_t out_x = blockIdx.y * 32 + threadIdx.x;
  const std::size_t out_y = blockIdx.x * 32 + threadIdx.y;
  for (int j = 0; j < 32; j += 8) {
    if (out_x < n && out_y + j < n)
      dst[offset + (out_y + j) * n + out_x] = tile[threadIdx.x][threadIdx.y + j];
  }
}

__global__ void make_slater_matrix_pointers(std::size_t count,
                                            std::size_t stride,
                                            double* lu,
                                            double** lu_ptrs,
                                            double* inv,
                                            double** inv_ptrs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= count)
    return;
  lu_ptrs[m] = lu + m * stride;
  if (inv_ptrs)
    inv_ptrs[m] = inv + m * stride;
}

__global__ void slater_slogdet_from_lu(std::size_t count,
                                       int n,
                                       const double* lu,
                                       const int* pivots,
                                       const int* info,
                                       double min_pivot,
                                       double* signs,
                                       double* logs) {
  const std::size_t m = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (m >= count)
    return;
  const double* a = lu + m * n * n;
  const int* pivot = pivots + m * n;
  double sign = info[m] == 0 ? 1.0 : 0.0;
  double log_abs = 0.0;
  for (int i = 0; i < n && sign != 0.0; ++i) {
    const double diag = a[static_cast<std::size_t>(i) * n + i];
    const double mag = fabs(diag);
    if (mag == 0.0 || (min_pivot > 0.0 && !(mag >= min_pivot))) {
      sign = 0.0;
      break;
    }
    // cuBLAS returns LAPACK's one-based pivot rows.
    if ((pivot[i] != i + 1) != (diag < 0.0))
      sign = -sign;
    log_abs += log(mag);
  }
  signs[m] = sign;
  logs[m] = sign == 0.0 ? -INFINITY : log_abs;
}

// P*A = L*U, so initialize each right-hand side from P before the two solves.
__global__ void make_slater_inverse_rhs(int n, const int* pivots, const double* signs, int* permutation, double* rhs) {
  const std::size_t m = blockIdx.x;
  int* rows = permutation + m * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    rows[i] = i;
  __syncthreads();
  if (threadIdx.x == 0 && signs[m] != 0.0) {
    for (int i = 0; i < n; ++i) {
      const int pivot_row = pivots[m * n + i] - 1;
      const int previous = rows[i];
      rows[i] = rows[pivot_row];
      rows[pivot_row] = previous;
    }
  }
  __syncthreads();
  const std::size_t nn = static_cast<std::size_t>(n) * n;
  for (std::size_t idx = threadIdx.x; idx < nn; idx += blockDim.x) {
    rhs[m * nn + idx] = rows[idx % n] == static_cast<int>(idx / n) ? 1.0 : 0.0;
  }
}

constexpr int kSlaterPanelWidth = 16;

// One block owns the active tall panel of a column-major Slater matrix.
// Row swaps inside the panel include the previously factored columns.
__global__ void factor_slater_panel(int n, int first, int width, double* factors, int* pivots, int* info) {
  const std::size_t m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int rows = n - first;
  double* matrix = factors + m * n * n;
  extern __shared__ double panel[];
  __shared__ double warp_max[8];
  __shared__ int warp_pivot[8];
  __shared__ int pivot;

  if (tid == 0 && first == 0)
    info[m] = 0;
  for (int i = tid; i < width * rows; i += blockDim.x) {
    panel[i] = matrix[first + i % rows + std::size_t(first + i / rows) * n];
  }
  __syncthreads();
  for (int k = 0; k < width; ++k) {
    double maximum = -1.0;
    int candidate = k;
    for (int r = k + tid; r < rows; r += blockDim.x) {
      const double magnitude = fabs(panel[k * rows + r]);
      if (magnitude > maximum) {
        maximum = magnitude;
        candidate = r;
      }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      const double other = __shfl_down_sync(kFullMask, maximum, offset);
      const int row = __shfl_down_sync(kFullMask, candidate, offset);
      if (other > maximum || (other == maximum && row < candidate)) {
        maximum = other;
        candidate = row;
      }
    }
    if (lane == 0) {
      warp_max[warp] = maximum;
      warp_pivot[warp] = candidate;
    }
    __syncthreads();
    if (tid == 0) {
      maximum = warp_max[0];
      candidate = warp_pivot[0];
      for (int w = 1; w < 8; ++w) {
        if (warp_max[w] > maximum || (warp_max[w] == maximum && warp_pivot[w] < candidate)) {
          maximum = warp_max[w];
          candidate = warp_pivot[w];
        }
      }
      pivot = candidate;
      pivots[m * n + first + k] = first + pivot + 1;
      if (maximum == 0.0 && info[m] == 0)
        info[m] = first + k + 1;
    }
    __syncthreads();
    if (tid < width && pivot != k) {
      const double entry = panel[tid * rows + k];
      panel[tid * rows + k] = panel[tid * rows + pivot];
      panel[tid * rows + pivot] = entry;
    }
    __syncthreads();
    const double diag = panel[k * rows + k];
    if (diag != 0.0) {
      for (int r = k + 1 + tid; r < rows; r += blockDim.x)
        panel[k * rows + r] /= diag;
    }
    __syncthreads();
    const int remaining_rows = rows - k - 1;
    for (int i = tid; i < (width - k - 1) * remaining_rows; i += blockDim.x) {
      const int r = k + 1 + i % remaining_rows;
      const int c = k + 1 + i / remaining_rows;
      panel[c * rows + r] = fma(-panel[k * rows + r], panel[c * rows + k], panel[c * rows + r]);
    }
    __syncthreads();
  }
  for (int i = tid; i < width * rows; i += blockDim.x) {
    matrix[first + i % rows + std::size_t(first + i / rows) * n] = panel[i];
  }
}

// Apply the same pivots to the rest of the matrix and solve L11 * U12 = A12.
__global__ void apply_slater_panel(int n, int first, int width, int column_blocks, double* factors, const int* pivots) {
  const std::size_t m = blockIdx.x / column_blocks;
  const int col = (blockIdx.x % column_blocks) * blockDim.x + threadIdx.x;
  if (col >= n || (col >= first && col < first + width))
    return;
  double* matrix = factors + m * n * n;
  double* column = matrix + std::size_t(col) * n;
  for (int i = 0; i < width; ++i) {
    const int target = pivots[m * n + first + i] - 1;
    const double previous = column[first + i];
    column[first + i] = column[target];
    column[target] = previous;
  }
  if (col >= first + width) {
    double solved[kSlaterPanelWidth];
    for (int i = 0; i < width; ++i) {
      double value = column[first + i];
      for (int k = 0; k < i; ++k) {
        value = fma(-matrix[first + i + std::size_t(first + k) * n], solved[k], value);
      }
      solved[i] = value;
      column[first + i] = value;
    }
  }
}

void blocked_slater_lu(CudaContext& ctx, int n, int matrices, double* lu, int* pivots, int* info) {
  const double minus_one = -1.0, one = 1.0;
  const long long stride = static_cast<long long>(n) * n;
  const int column_blocks = (n + 127) / 128;
  for (int first = 0; first < n; first += kSlaterPanelWidth) {
    const int width = std::min(kSlaterPanelWidth, n - first);
    const int next = first + width;
    const int trailing = n - next;
    const std::size_t panel_bytes = std::size_t(n - first) * width * sizeof(double);
    factor_slater_panel<<<matrices, 256, panel_bytes, ctx.stream()>>>(n, first, width, lu, pivots, info);
    FERMINET_CUDA_LAUNCH_CHECK();
    apply_slater_panel<<<static_cast<unsigned int>(matrices) * column_blocks, 128, 0, ctx.stream()>>>(
        n, first, width, column_blocks, lu, pivots);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (trailing > 0) {
      FERMINET_CUBLAS_CHECK(cublasDgemmStridedBatched(ctx.cublas(), CUBLAS_OP_N, CUBLAS_OP_N, trailing, trailing, width,
                                                      &minus_one, lu + next + std::size_t(first) * n, n, stride,
                                                      lu + first + std::size_t(next) * n, n, stride, &one,
                                                      lu + next + std::size_t(next) * n, n, stride, matrices));
    }
  }
}

void large_fp64_slogdet_inverse(CudaContext& ctx,
                                DeviceArena& arena,
                                std::size_t matrices,
                                std::size_t n,
                                double* row_major_matrices,
                                double* signs,
                                double* logs,
                                double* row_major_inverses,
                                double min_pivot) {
  if (matrices == 0)
    return;
  DeviceArenaScope scratch(arena);
  const std::size_t elements = matrices * n * n;
  // The orbital matrix is dead once transposed. When an inverse is needed,
  // factor in its destination, solve into the original matrix, then transpose back.
  double* lu = row_major_inverses ? row_major_inverses : arena.alloc<double>(elements);
  double* solved = row_major_inverses ? row_major_matrices : nullptr;
  double** lu_ptrs = arena.alloc<double*>(matrices);
  double** inv_ptrs = row_major_inverses ? arena.alloc<double*>(matrices) : nullptr;
  int* pivots = arena.alloc<int>(matrices * n);
  int* info = arena.alloc<int>(matrices);
  const int dim = static_cast<int>(n);

  // Limit grid.z to the portable CUDA maximum. All pointer-array entries name
  // the original packed batch irrespective of the transpose launch subdivision.
  const dim3 block(32, 8);
  const unsigned int tiles = static_cast<unsigned int>((n + 31) / 32);
  auto transpose = [&](const double* src, double* dst, const double* mask) {
    for (std::size_t offset = 0; offset < matrices; offset += 65535) {
      const auto count = static_cast<unsigned int>(std::min<std::size_t>(matrices - offset, 65535));
      transpose_slater_matrices<<<dim3(tiles, tiles, count), block, 0, ctx.stream()>>>(
          n, src + offset * n * n, dst + offset * n * n, mask ? mask + offset : nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  };
  transpose(row_major_matrices, lu, nullptr);
  const auto blocks = static_cast<unsigned int>((matrices + 127) / 128);
  make_slater_matrix_pointers<<<blocks, 128, 0, ctx.stream()>>>(matrices, n * n, lu, lu_ptrs, solved, inv_ptrs);
  FERMINET_CUDA_LAUNCH_CHECK();
  // Keep the panel and block pivot reductions in the device's default shared-memory budget.
  if (n * kSlaterPanelWidth * sizeof(double) + 256 <= ctx.props().shared_mem_per_block) {
    blocked_slater_lu(ctx, dim, static_cast<int>(matrices), lu, pivots, info);
  } else {
    FERMINET_CUBLAS_CHECK(
        cublasDgetrfBatched(ctx.cublas(), dim, lu_ptrs, dim, pivots, info, static_cast<int>(matrices)));
  }
  slater_slogdet_from_lu<<<blocks, 128, 0, ctx.stream()>>>(matrices, dim, lu, pivots, info, min_pivot, signs, logs);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (row_major_inverses) {
    int* permutation = arena.alloc<int>(matrices * n);
    make_slater_inverse_rhs<<<static_cast<unsigned int>(matrices), 256, 0, ctx.stream()>>>(dim, pivots, signs,
                                                                                           permutation, solved);
    FERMINET_CUDA_LAUNCH_CHECK();
    const double one = 1.0;
    FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                             CUBLAS_DIAG_UNIT, dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim,
                                             static_cast<int>(matrices)));
    FERMINET_CUBLAS_CHECK(cublasDtrsmBatched(ctx.cublas(), CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                                             CUBLAS_DIAG_NON_UNIT, dim, dim, &one, lu_ptrs, dim, inv_ptrs, dim,
                                             static_cast<int>(matrices)));
    transpose(solved, row_major_inverses, signs);
  }
}

template <typename T, bool PerMatrix = false>
__global__ void combine_logsumexp_primal_vjp_warp_kernel(std::size_t B_c,
                                                         std::size_t k_tot,
                                                         std::size_t K_det,
                                                         std::size_t ne,
                                                         const double* signs_k,
                                                         const double* logdets_k,
                                                         const T* ainv_k,
                                                         const T* j_simple,
                                                         const T* j_neural,
                                                         double state_scale,
                                                         const T* walker_weights,
                                                         T* sign_out,
                                                         T* log_abs_out,
                                                         T* dA_out,
                                                         std::size_t state_idx = 0,
                                                         const T* det_log_weights = nullptr,
                                                         T* d_det_w_out = nullptr) {
  const std::size_t warp = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const std::size_t b = PerMatrix ? blockIdx.x / k_tot : warp;
  const std::size_t k_idx = PerMatrix ? blockIdx.x % k_tot : 0;
  const int lane = threadIdx.x & 31;
  if (b >= B_c)
    return;

  const std::size_t k_base = state_idx * K_det;
  const std::size_t k0 = b * k_tot + k_base;
  double w_bar = 0.0;
  if (det_log_weights != nullptr && K_det > 0) {
    double w_loc = 0.0;
    for (std::size_t k = lane; k < K_det; k += 32) {
      w_loc += static_cast<double>(det_log_weights[k_base + k]);
    }
    w_bar = warp_sum_nf<double>(w_loc) / static_cast<double>(K_det);
  }
  double loc_max = -INFINITY;
  for (std::size_t k = lane; k < K_det; k += 32) {
    const double raw_ld = logdets_k[k0 + k];
    const double eff_ld = (det_log_weights != nullptr && isfinite(raw_ld))
                              ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                              : raw_ld;
    if (eff_ld > loc_max)
      loc_max = eff_ld;
  }
  const double max_ld = warp_max_nf<double>(loc_max);

  double loc_sum = 0.0;
  if (isfinite(max_ld)) {
    for (std::size_t k = lane; k < K_det; k += 32) {
      const double raw_ld = logdets_k[k0 + k];
      if (isfinite(raw_ld)) {
        const double eff_ld = (det_log_weights != nullptr)
                                  ? (raw_ld + (static_cast<double>(det_log_weights[k_base + k]) - w_bar))
                                  : raw_ld;
        loc_sum += signs_k[k0 + k] * exp(eff_ld - max_ld);
      }
    }
  }
  const double sum_s = warp_sum_nf<double>(loc_sum);

  if (lane == 0 && (!PerMatrix || (threadIdx.x == 0 && k_idx == 0 && blockIdx.y == 0 && blockIdx.z == 0))) {
    const double sgn = (sum_s > 0.0) ? 1.0 : ((sum_s < 0.0) ? -1.0 : 0.0);
    double la = (sum_s == 0.0) ? -INFINITY : (log(fabs(sum_s)) + max_ld);
    if (j_simple)
      la += static_cast<double>(j_simple[b]);
    if (j_neural)
      la += static_cast<double>(j_neural[b]);
    la += state_scale;
    if (sign_out)
      sign_out[b] = static_cast<T>(sgn);
    if (log_abs_out)
      log_abs_out[b] = static_cast<T>(la);
  }

  if constexpr (PerMatrix) {
    // Each block reads and writes a coalesced 32x32 tile of the weighted transpose.
    const double ww = walker_weights ? static_cast<double>(walker_weights[b]) : 1.0;
    const double inv_sum = (sum_s != 0.0 && isfinite(max_ld)) ? (1.0 / sum_s) : 0.0;
    const std::size_t m = blockIdx.x;
    const bool active = k_idx >= k_base && k_idx < k_base + K_det;
    const double eff_ld_m = (active && det_log_weights != nullptr && isfinite(logdets_k[m]))
                                ? (logdets_k[m] + (static_cast<double>(det_log_weights[k_idx]) - w_bar))
                                : logdets_k[m];
    const double wk_unit =
        (active && inv_sum != 0.0 && isfinite(logdets_k[m])) ? (signs_k[m] * exp(eff_ld_m - max_ld) * inv_sum) : 0.0;
    if (d_det_w_out != nullptr && threadIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
      d_det_w_out[m] = (active && inv_sum != 0.0) ? static_cast<T>(wk_unit - 1.0 / static_cast<double>(K_det)) : T(0);
    }
    const double wk = wk_unit * ww;
    const std::size_t row0 = blockIdx.y * 32, col0 = blockIdx.z * 32;
    const T* inverse = ainv_k + m * ne * ne;
    T* adjoint = dA_out + m * ne * ne;
    __shared__ T tile[32][33];
    for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
      if (row0 + row < ne && col0 + lane < ne)
        tile[row][lane] = inverse[(row0 + row) * ne + col0 + lane];
    }
    __syncthreads();
    for (unsigned row = threadIdx.x / 32; row < 32; row += 4) {
      if (col0 + row < ne && row0 + lane < ne)
        adjoint[(col0 + row) * ne + row0 + lane] =
            wk != 0.0 ? static_cast<T>(wk * static_cast<double>(tile[lane][row])) : T(0);
    }
  }
}

template <typename T, bool FirstOrder = false>
__global__ void build_1e_feat_with_spin_5p_jet_kernel(std::size_t B_c,
                                                      detail::GpuFeatureParams fp,
                                                      const T* R,
                                                      const T* atoms,
                                                      const T* spins,
                                                      const T* metric_chol_LT,
                                                      DeviceJetView<T> feat_5p,
                                                      DeviceJetView<T> ae_loc_5p,
                                                      DeviceJetView<T> rae_loc_5p,
                                                      T* feat_primal = nullptr,
                                                      T* ae_primal = nullptr,
                                                      T* rae_primal = nullptr) {
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  const std::size_t na = static_cast<std::size_t>(fp.natoms);
  const std::size_t d1 = static_cast<std::size_t>(fp.d1_in);
  const std::size_t d_in = d1 + 1;
  const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t atom_slots = na > 0 ? na : 1;
  const std::size_t bi = FirstOrder ? index / atom_slots : index;
  const std::size_t first_atom = FirstOrder ? index % atom_slots : 0;
  if (bi >= B_c * ne)
    return;

  const std::size_t b = bi / ne;
  const std::size_t i = bi % ne;

  if (first_atom == 0) {
    if constexpr (FirstOrder) {
      feat_primal[bi * d_in + d1] = spins[i];
    } else {
      feat_5p.val_ptr(b)[i * d_in + d1] = spins[i];
      feat_5p.grad_ptr(b, 0)[i * d_in + d1] = T(0);
      feat_5p.grad_ptr(b, 1)[i * d_in + d1] = T(0);
      feat_5p.grad_ptr(b, 2)[i * d_in + d1] = T(0);
      feat_5p.lap_ptr(b)[i * d_in + d1] = T(0);
    }
  }

  if (na == 0)
    return;

  const T* ri = R + bi * 3;
  T u_grad[3][3];
  if (metric_chol_LT == nullptr) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = (d == a) ? T(1) : T(0);
    }
  } else {
    const T* Li = metric_chol_LT + bi * 9;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
#pragma unroll
      for (int a = 0; a < 3; ++a)
        u_grad[d][a] = Li[3 * a + d];
    }
  }

  const std::size_t atom_feat_dim = nf_atom_feature_dim(fp);
  for (std::size_t I = first_atom; I < (FirstOrder ? first_atom + 1 : na); ++I) {
    const T* aI = atoms + I * 3;
    const T u_val[3] = {ri[0] - aI[0], ri[1] - aI[1], ri[2] - aI[2]};
    T r_val = T(0), r_grad[3]{T(0), T(0), T(0)}, r_lap = T(0);
    T f5[5][8];
    nf_eval_1e_atom_5p_dev<T>(fp, I, u_val, u_grad, r_val, r_grad, r_lap, f5);

    if constexpr (FirstOrder) {
      for (int a = 0; a < 3; ++a)
        ae_primal[(bi * na + I) * 3 + a] = u_val[a];
      rae_primal[bi * na + I] = r_val;
    }

    if (!ae_loc_5p.empty()) {
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        ae_loc_5p.val_ptr(bi)[I * 3 + a] = u_val[a];
        ae_loc_5p.grad_ptr(bi, 0)[I * 3 + a] = u_grad[0][a];
        ae_loc_5p.grad_ptr(bi, 1)[I * 3 + a] = u_grad[1][a];
        ae_loc_5p.grad_ptr(bi, 2)[I * 3 + a] = u_grad[2][a];
        ae_loc_5p.lap_ptr(bi)[I * 3 + a] = T(0);
      }
    }
    if (!rae_loc_5p.empty()) {
      rae_loc_5p.val_ptr(bi)[I] = r_val;
      rae_loc_5p.grad_ptr(bi, 0)[I] = r_grad[0];
      rae_loc_5p.grad_ptr(bi, 1)[I] = r_grad[1];
      rae_loc_5p.grad_ptr(bi, 2)[I] = r_grad[2];
      rae_loc_5p.lap_ptr(bi)[I] = r_lap;
    }

    const std::size_t col0 = i * d_in + I * atom_feat_dim;
    for (std::size_t c = 0; c < atom_feat_dim; ++c) {
      if constexpr (FirstOrder)
        feat_primal[bi * d_in + I * atom_feat_dim + c] = f5[0][c];
      else
        feat_5p.val_ptr(b)[col0 + c] = f5[0][c];
      feat_5p.grad_ptr(b, 0)[col0 + c] = f5[1][c];
      feat_5p.grad_ptr(b, 1)[col0 + c] = f5[2][c];
      feat_5p.grad_ptr(b, 2)[col0 + c] = f5[3][c];
      if constexpr (!FirstOrder)
        feat_5p.lap_ptr(b)[col0 + c] = f5[4][c];
    }
  }
}

template <typename T, bool FromTanh>
__global__ void mb_jastrow_sum_primal_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t d_h,
                                             const T* __restrict__ h_mat,
                                             const T* __restrict__ b1,
                                             const T* __restrict__ w2,
                                             T* __restrict__ j_mb_out) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= B_c)
    return;
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t total = ne * d_h;
  const T* h_b = h_mat + b * total;
  double acc = 0.0;
  for (std::size_t idx = static_cast<std::size_t>(tid); idx < total; idx += 128) {
    const std::size_t c = idx % d_h;
    const T tv = FromTanh ? h_b[idx] : nf_tanh(h_b[idx] + b1[c]);
    acc += static_cast<double>(w2[c]) * static_cast<double>(tv);
  }
  acc = warp_sum_nf<double>(acc);
  __shared__ double s_warp[4];
  if ((tid & 31) == 0)
    s_warp[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    j_mb_out[b] = static_cast<T>(s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]);
  }
}

template <typename T>
__global__ void rmsnorm_vjp_tokens_warp_kernel(const T* X,
                                               const T* scale,
                                               const T* dY,
                                               T* dX,
                                               T* dy_yu_out,
                                               std::size_t rows,
                                               std::size_t C) {
  const std::size_t row = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows || C == 0)
    return;

  const T* xr = X + row * C;
  const T* dyr = dY + row * C;
  T* dxr = dX + row * C;
  T* dsr = dy_yu_out ? (dy_yu_out + row * C) : nullptr;
  const T inv_c = T(1) / static_cast<T>(C);

  T ms = T(0);
  for (std::size_t c = lane; c < C; c += 32) {
    const T xv = xr[c];
    ms = nf_fma(xv, xv, ms);
  }
  const T s = nf_rsqrt(warp_sum_nf<T>(ms) * inv_c + static_cast<T>(kRmsNormEps));

  T dot = T(0);
  for (std::size_t c = lane; c < C; c += 32) {
    const T yu = xr[c] * s;
    const T dy = dyr[c];
    if (dsr)
      dsr[c] = dy * yu;
    dot = nf_fma(dy * scale[c], yu, dot);
  }
  const T coeff = warp_sum_nf<T>(dot) * inv_c;
  for (std::size_t c = lane; c < C; c += 32) {
    const T yu = xr[c] * s;
    dxr[c] = s * (dyr[c] * scale[c] - yu * coeff);
  }
}

template <typename T>
__global__ void reduce_scale_per_walker_kernel(std::size_t B_c,
                                               std::size_t ne,
                                               std::size_t C,
                                               const T* per_token_ds,
                                               T* ds_per_b_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * C)
    return;
  const std::size_t b = idx / C;
  const std::size_t c = idx % C;
  T sum = T(0);
  for (std::size_t i = 0; i < ne; ++i)
    sum += per_token_ds[(b * ne + i) * C + c];
  ds_per_b_out[idx] = sum;
}

template <typename T>
__global__ void g0_scale_vjp_kernel(std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t d_g,
                                    const T* g0,
                                    const T* g0_scale,
                                    const T* dg,
                                    T* dg0_acc,
                                    T* dgs_per_tok) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ne * d_g)
    return;
  const std::size_t c = idx % d_g;
  const T d = dg[idx];
  if (dgs_per_tok)
    dgs_per_tok[idx] = d * g0[idx];
  dg0_acc[idx] = nf_fma(d, g0_scale[c], dg0_acc[idx]);
}

template <typename T>
__device__ T attention_value_dot(const T* d_out, const T* value, std::size_t channels) {
  T dot = T(0);
  if constexpr (std::is_same_v<T, float>) {
    if (channels == 16) {
#pragma unroll
      for (int d = 0; d < 16; d += 4) {
        const float4 v = *reinterpret_cast<const float4*>(value + d);
        dot = nf_fma(d_out[d], v.x, dot);
        dot = nf_fma(d_out[d + 1], v.y, dot);
        dot = nf_fma(d_out[d + 2], v.z, dot);
        dot = nf_fma(d_out[d + 3], v.w, dot);
      }
      return dot;
    }
  }
  for (std::size_t d = 0; d < channels; ++d)
    dot = nf_fma(d_out[d], value[d], dot);
  return dot;
}

// Dynamic-smem warp-collaborative attention VJP (`1` warp per `(b, h, i)`, works for ALL `ne` including 60e/70e!):
template <typename T>
__global__ void biased_attn_vjp_dbias_dq_kernel(std::size_t B_c,
                                                std::size_t ne,
                                                std::size_t H,
                                                std::size_t qk_dim,
                                                std::size_t v_dim,
                                                const T* K,
                                                const T* V,
                                                const T* P_probs,
                                                const T* dOut,
                                                T inv_sqrt_qk,
                                                T* dBias_out,
                                                T* dQ_out) {
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(wid);
  if (idx >= B_c * H * ne)
    return;
  const std::size_t i = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;
  const T* p_row = P_probs + ((b * H + h) * ne + i) * ne;
  const T* doi = dOut + (b * ne + i) * d_v + h * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);
  const std::size_t stride_w = ne + v_dim;
  T* dp_s = s_base + static_cast<std::size_t>(wid) * stride_w;
  T* doi_s = dp_s + ne;

  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    doi_s[d] = doi[d];
  }
  __syncwarp();

  T dot_p_loc = T(0);
  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T* vj = V + (b * ne + j) * d_v + h * v_dim;
    const T dp = attention_value_dot(doi_s, vj, v_dim);
    dp_s[j] = dp;
    dot_p_loc = nf_fma(p_row[j], dp, dot_p_loc);
  }
  const T dot_p = warp_sum_nf<T>(dot_p_loc);

  for (std::size_t j = static_cast<std::size_t>(lane); j < ne; j += 32) {
    const T dz = p_row[j] * (dp_s[j] - dot_p);
    dBias_out[((b * ne + i) * ne + j) * H + h] = dz;
    dp_s[j] = dz * inv_sqrt_qk;
  }
  __syncwarp();

  T* dqi = dQ_out + (b * ne + i) * d_qk + h * qk_dim;
  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T acc = T(0);
    for (std::size_t j = 0; j < ne; ++j) {
      acc = nf_fma(dp_s[j], K[(b * ne + j) * d_qk + h * qk_dim + m], acc);
    }
    dqi[m] = acc;
  }
}

template <typename T>
__global__ void biased_attn_vjp_dk_dv_kernel(std::size_t B_c,
                                             std::size_t ne,
                                             std::size_t H,
                                             std::size_t qk_dim,
                                             std::size_t v_dim,
                                             const T* Q,
                                             const T* P_probs,
                                             const T* dBias,
                                             const T* dOut,
                                             T* dK_out,
                                             T* dV_out) {
  const int wid = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * 4 + static_cast<std::size_t>(wid);
  if (idx >= B_c * H * ne)
    return;
  const std::size_t j = idx % ne;
  std::size_t rem = idx / ne;
  const std::size_t h = rem % H;
  const std::size_t b = rem / H;

  const std::size_t d_qk = H * qk_dim;
  const std::size_t d_v = H * v_dim;

  extern __shared__ unsigned char smem_raw[];
  T* s_base = reinterpret_cast<T*>(smem_raw);
  T* dz_s = s_base + static_cast<std::size_t>(wid) * (2 * ne);
  T* p_s = dz_s + ne;

  for (std::size_t i = static_cast<std::size_t>(lane); i < ne; i += 32) {
    dz_s[i] = dBias[((b * ne + i) * ne + j) * H + h];
    p_s[i] = P_probs[((b * H + h) * ne + i) * ne + j];
  }
  __syncwarp();

  T* dkj = dK_out + (b * ne + j) * d_qk + h * qk_dim;
  for (std::size_t m = static_cast<std::size_t>(lane); m < qk_dim; m += 32) {
    T acc = T(0);
    for (std::size_t i = 0; i < ne; ++i) {
      acc = nf_fma(dz_s[i], Q[(b * ne + i) * d_qk + h * qk_dim + m], acc);
    }
    dkj[m] = acc;
  }
  T* dvj = dV_out + (b * ne + j) * d_v + h * v_dim;
  for (std::size_t d = static_cast<std::size_t>(lane); d < v_dim; d += 32) {
    T acc = T(0);
    for (std::size_t i = 0; i < ne; ++i) {
      acc = nf_fma(p_s[i], dOut[(b * ne + i) * d_v + h * v_dim + d], acc);
    }
    dvj[d] = acc;
  }
}

template <typename T>
__global__ void lowrank_dP_kernel(std::size_t B_c,
                                  std::size_t k_tot,
                                  std::size_t ne,
                                  std::size_t rank,
                                  const T* dA,
                                  const T* v_mat,
                                  T* dP_out) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * k_tot * ne * rank)
    return;
  const std::size_t r = idx % rank;
  std::size_t rem = idx / rank;
  const std::size_t i = rem % ne;
  rem /= ne;
  const std::size_t k = rem % k_tot;
  const std::size_t b = rem / k_tot;

  const T* dAi = dA + ((b * k_tot + k) * ne + i) * ne;
  const T* vkr = v_mat + (k * rank + r) * ne;
  T acc = T(0);
  for (std::size_t j = 0; j < ne; ++j)
    acc = nf_fma(dAi[j], vkr[j], acc);
  dP_out[idx] = acc;
}

template <typename T>
__global__ void gather_dorb_channel_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t ns,
                                           std::size_t s0,
                                           std::size_t k_tot,
                                           std::size_t M,
                                           const T* src_b_k_n_m,
                                           T* dst_bns_km) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t km = k_tot * M;
  if (idx >= B_c * ns * km)
    return;
  const std::size_t col = idx % km;
  std::size_t rem = idx / km;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  const std::size_t k = col / M;
  const std::size_t m = col % M;
  dst_bns_km[idx] = src_b_k_n_m[((b * k_tot + k) * ne + (s0 + il)) * M + m];
}

template <typename T>
__global__ void scatter_add_spin_dx_kernel(std::size_t B_c,
                                           std::size_t ne,
                                           std::size_t ns,
                                           std::size_t s0,
                                           std::size_t C,
                                           const T* src_bns_c,
                                           T* dst_bne_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * C)
    return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  dst_bne_c[(b * ne + (s0 + il)) * C + c] += src_bns_c[idx];
}

template <typename T>
__global__ void gather_spin_rows_kernel(std::size_t B_c,
                                        std::size_t ne,
                                        std::size_t ns,
                                        std::size_t s0,
                                        std::size_t C,
                                        const T* src_bne_c,
                                        T* dst_bns_c) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B_c * ns * C)
    return;
  const std::size_t c = idx % C;
  std::size_t rem = idx / C;
  const std::size_t il = rem % ns;
  const std::size_t b = rem / ns;
  dst_bns_c[idx] = src_bne_c[(b * ne + (s0 + il)) * C + c];
}

template <typename T>
__global__ void scale_matrix_det_cols_kernel(std::size_t rows,
                                             std::size_t K_det,
                                             std::size_t cols_per_det,
                                             const double* scales_k,
                                             T* mat) {
  const std::size_t cols = K_det * cols_per_det;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * cols)
    return;
  const std::size_t col = idx % cols;
  const std::size_t k = col / cols_per_det;
  mat[idx] = static_cast<T>(static_cast<double>(mat[idx]) * scales_k[k]);
}

template <typename T>
__global__ void scale_lowrank_v_det_kernel(std::size_t K_det,
                                           std::size_t elems_per_det,
                                           const double* scales_k,
                                           T* v_mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= K_det * elems_per_det)
    return;
  const std::size_t k = idx / elems_per_det;
  v_mat[idx] = static_cast<T>(static_cast<double>(v_mat[idx]) * scales_k[k]);
}

template <typename T>
__global__ void update_det_log_weights_gauge_kernel(std::size_t K_det,
                                                    const double* alpha_new,
                                                    const double* delta_k,
                                                    double alpha_max_shift,
                                                    double floor_val,
                                                    double pull_val,
                                                    bool hold_alpha_zero,
                                                    const double* vel_scale,
                                                    int mode,
                                                    T* alpha_buf) {
  const std::size_t k = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k >= K_det)
    return;
  if (mode == 0) {
    alpha_buf[k] = static_cast<T>(alpha_new[k]);
  } else if (mode == 1) {
    if (hold_alpha_zero) {
      alpha_buf[k] = T(0);
    } else {
      double ak = static_cast<double>(alpha_buf[k]) + delta_k[k] - alpha_max_shift;
      if (pull_val <= 0.0 && floor_val < 0.0 && ak < floor_val)
        ak = floor_val;
      alpha_buf[k] = static_cast<T>(ak);
    }
  } else if ((mode == 2 || mode == -1) && vel_scale != nullptr && vel_scale[k] != 1.0) {
    alpha_buf[k] = static_cast<T>(static_cast<double>(alpha_buf[k]) * vel_scale[k]);
  } else if (mode == -2 && vel_scale != nullptr && vel_scale[k] != 1.0) {
    const double vs = vel_scale[k];
    alpha_buf[k] = static_cast<T>(static_cast<double>(alpha_buf[k]) * vs * vs);
  }
}

}  // namespace

namespace detail_nf {
template <typename T>
const T* get_eff_iso_sigma_ptr(CudaContext& ctx,
                               DeviceArena& arena,
                               const net::NodusFormerConfig& cfg,
                               const net::EnvelopeSpec& spec,
                               std::size_t ch,
                               const T* P) {
  if (spec.cfg.kind == net::EnvelopeKind::kNull || spec.natoms == 0 || ch >= spec.channels.size()) {
    return nullptr;
  }
  const auto& cm = spec.channels[ch];
  if (!needs_nf_sigma_floor(cfg, spec))
    return P + cm.off_sigma;
  const std::size_t n_inner = (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
  const std::size_t cnt = spec.natoms * n_inner;
  if (cnt == 0)
    return P + cm.off_sigma;
  T* eff = arena.alloc<T>(cnt);
  transform_sigma_eff_kernel<T><<<static_cast<unsigned int>((cnt + 255) / 256), 256, 0, ctx.stream()>>>(
      cnt, static_cast<T>(cfg.envelope_sigma_min), P + cm.off_sigma, eff, nullptr);
  FERMINET_CUDA_LAUNCH_CHECK();
  return eff;
}

template <typename T>
const T* get_eff_iso_pi_ptr(CudaContext& ctx,
                            DeviceArena& arena,
                            const net::NodusFormerConfig& cfg,
                            const net::EnvelopeSpec& spec,
                            std::size_t ch,
                            const T* P) {
  if (spec.cfg.kind == net::EnvelopeKind::kNull || spec.natoms == 0 || ch >= spec.channels.size()) {
    return nullptr;
  }
  const auto& cm = spec.channels[ch];
  if (!needs_nf_pi_norm(cfg, spec))
    return P + cm.off_pi;
  const std::size_t n_inner = (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
  const std::size_t cnt = spec.natoms * n_inner;
  if (cnt == 0)
    return P + cm.off_pi;
  T* eff = arena.alloc<T>(cnt);
  transform_pi_rms_norm_kernel<T><<<static_cast<unsigned int>((n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
      spec.natoms, n_inner, P + cm.off_pi, eff);
  FERMINET_CUDA_LAUNCH_CHECK();
  return eff;
}

template <typename T>
void get_eff_olr_ptrs(CudaContext& ctx,
                      DeviceArena& arena,
                      const net::NodusFormerConfig& cfg,
                      const net::NodusFormerWavefunction::Layout& lay,
                      const T* P,
                      const T*& w0_out,
                      const T*& w1_out,
                      long long& stride_out) {
  const std::size_t n_ch = lay.orbital_lr.size();
  w0_out = nullptr;
  w1_out = nullptr;
  stride_out = -1LL;
  if (n_ch == 0)
    return;
  if (!needs_nf_lr_head_norm(cfg, lay) || lay.many_body_dim == 0) {
    w0_out = P + lay.orbital_lr[0].off_w;
    if (n_ch > 1) {
      w1_out = P + lay.orbital_lr[1].off_w;
      if (lay.orbital_lr[1].off_w >= lay.orbital_lr[0].off_w) {
        stride_out = static_cast<long long>(lay.orbital_lr[1].off_w - lay.orbital_lr[0].off_w);
      }
    }
    return;
  }
  const std::size_t d_a = lay.many_body_dim;
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t sz_ch = d_a * k_tot * rank;
  T* buf = arena.alloc<T>(n_ch * sz_ch);
  for (std::size_t ch = 0; ch < n_ch; ++ch) {
    transform_olr_det_rms_norm_kernel<T><<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
        d_a, k_tot, rank, P + lay.orbital_lr[ch].off_w, buf + ch * sz_ch, nullptr);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  w0_out = buf;
  if (n_ch > 1) {
    w1_out = buf + sz_ch;
    stride_out = static_cast<long long>(sz_ch);
  }
}

template <typename T>
const T* get_eff_lv_ptr(CudaContext& ctx,
                        DeviceArena& arena,
                        const net::NodusFormerConfig& cfg,
                        const net::NodusFormerWavefunction::Layout& lay,
                        const T* P,
                        double** inv_r_out) {
  if (inv_r_out)
    *inv_r_out = nullptr;
  if (!needs_nf_lr_head_norm(cfg, lay))
    return P + lay.off_lowrank_v;
  const std::size_t ne = nf_layout_num_electrons(lay);
  const std::size_t k_tot = lay.k_tot;
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t cnt = k_tot * rank * ne;
  if (cnt == 0)
    return P + lay.off_lowrank_v;
  T* eff = arena.alloc<T>(cnt);
  double* d_inv_r = inv_r_out ? arena.alloc<double>(k_tot) : nullptr;
  transform_lv_det_rms_norm_kernel<T><<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
      k_tot, rank, ne, P + lay.off_lowrank_v, eff, d_inv_r);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (inv_r_out)
    *inv_r_out = d_inv_r;
  return eff;
}

template <typename T>
const T* build_eff_params_if_needed(CudaContext& ctx,
                                    DeviceArena& arena,
                                    const net::NodusFormerConfig& cfg,
                                    const net::NodusFormerWavefunction::Layout& lay,
                                    std::size_t num_params,
                                    const T* P) {
  const bool fs1 = needs_nf_sigma_floor(cfg, lay.env_1e_spec);
  const bool fsr = needs_nf_sigma_floor(cfg, lay.env_lr_spec);
  const bool fp1 = needs_nf_pi_norm(cfg, lay.env_1e_spec);
  const bool fpr = needs_nf_pi_norm(cfg, lay.env_lr_spec);
  const bool flr = needs_nf_lr_head_norm(cfg, lay);
  if (!fs1 && !fsr && !fp1 && !fpr && !flr)
    return P;
  T* P_eff = arena.alloc<T>(num_params);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(P_eff, P, num_params * sizeof(T), cudaMemcpyDeviceToDevice, ctx.stream()));
  const T smin = static_cast<T>(cfg.envelope_sigma_min);
  auto xform_spec = [&](const net::EnvelopeSpec& spec, bool do_sig, bool do_pi) {
    if (!do_sig && !do_pi)
      return;
    for (const auto& cm : spec.channels) {
      const std::size_t n_inner =
          (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : cm.out_dim;
      const std::size_t cnt = spec.natoms * n_inner;
      if (cnt == 0)
        continue;
      if (do_sig) {
        transform_sigma_eff_kernel<T><<<static_cast<unsigned int>((cnt + 255) / 256), 256, 0, ctx.stream()>>>(
            cnt, smin, P + cm.off_sigma, P_eff + cm.off_sigma, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (do_pi) {
        transform_pi_rms_norm_kernel<T><<<static_cast<unsigned int>((n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
            spec.natoms, n_inner, P + cm.off_pi, P_eff + cm.off_pi);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  };
  xform_spec(lay.env_1e_spec, fs1, fp1);
  xform_spec(lay.env_lr_spec, fsr, fpr);
  if (flr) {
    const std::size_t d_a = lay.many_body_dim;
    const std::size_t k_tot = lay.k_tot;
    const std::size_t rank = cfg.lowrank_rank;
    const std::size_t ne = nf_layout_num_electrons(lay);
    if (d_a > 0) {
      for (const auto& olr : lay.orbital_lr) {
        transform_olr_det_rms_norm_kernel<T><<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
            d_a, k_tot, rank, P + olr.off_w, P_eff + olr.off_w, nullptr);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    if (ne > 0) {
      transform_lv_det_rms_norm_kernel<T><<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(
          k_tot, rank, ne, P + lay.off_lowrank_v, P_eff + lay.off_lowrank_v, nullptr);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
  }
  return P_eff;
}

template <typename T>
void eval_nf_envelope_channel_vjp(CudaContext& ctx,
                                  std::size_t B_c,
                                  std::size_t B_total,
                                  std::size_t nelec_tot,
                                  std::size_t row_offset,
                                  const net::NodusFormerConfig& cfg,
                                  const net::EnvelopeSpec& spec,
                                  std::size_t ch_idx,
                                  const T* d_params_raw,
                                  const T* d_kpoints,
                                  const T* d_ae_all,
                                  const T* d_r_ae_all,
                                  ConstDeviceMatrixView<T> X_pre_env,
                                  ConstDeviceMatrixView<T> dY,
                                  DeviceMatrixView<T> dX_out,
                                  T* d_grad_params_acc,
                                  DeviceMatrixView<T> spring_dO,
                                  DeviceKfacStats<T>* kfac_stats,
                                  const T* d_walker_weights) {
  const bool do_sig = needs_nf_sigma_floor(cfg, spec);
  const bool do_pi = needs_nf_pi_norm(cfg, spec);
  if (!do_sig && !do_pi) {
    detail::cuda_eval_envelope_channel_vjp_batch<T>(ctx, B_c, B_total, nelec_tot, row_offset, spec, ch_idx,
                                                    d_params_raw, d_kpoints, d_ae_all, d_r_ae_all, X_pre_env, dY,
                                                    dX_out, d_grad_params_acc, spring_dO, kfac_stats, d_walker_weights);
    return;
  }
  const auto& cm = spec.channels[ch_idx];
  const std::size_t n_el = cm.n_elec_ch;
  const std::size_t D_out = cm.out_dim;
  const std::size_t na = spec.natoms;
  const std::size_t rows = B_c * n_el;
  const std::size_t tot = rows * D_out;
  if (tot == 0)
    return;

  DeviceArenaScope scope(ctx.arena());
  const std::size_t n_inner = (spec.cfg.kind == net::EnvelopeKind::kBottleneck) ? spec.cfg.bottleneck_nenv : D_out;
  const std::size_t sz = na * n_inner;
  const T* sig_eff = d_params_raw + cm.off_sigma;
  T* dsig_eff = nullptr;
  if (do_sig) {
    T* sig_eff_buf = ctx.arena().alloc<T>(sz);
    dsig_eff = ctx.arena().alloc<T>(sz);
    transform_sigma_eff_kernel<T><<<static_cast<unsigned int>((sz + 255) / 256), 256, 0, ctx.stream()>>>(
        sz, static_cast<T>(cfg.envelope_sigma_min), d_params_raw + cm.off_sigma, sig_eff_buf, dsig_eff);
    FERMINET_CUDA_LAUNCH_CHECK();
    sig_eff = sig_eff_buf;
  }
  const T* pi_eff = get_eff_iso_pi_ptr<T>(ctx, ctx.arena(), cfg, spec, ch_idx, d_params_raw);

  auto commit_block = [&](const T* d_per_w, std::size_t off, std::size_t cnt, std::size_t blk_idx) {
    detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, d_per_w, off, cnt, d_walker_weights, d_grad_params_acc,
                                             spring_dO, kfac_stats, blk_idx);
  };

  if (spec.cfg.kind == net::EnvelopeKind::kIsotropic) {
    DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
    nf_env_isotropic_primal_kernel<T><<<static_cast<unsigned int>((tot + 255) / 256), 256, 0, ctx.stream()>>>(
        B_c, nelec_tot, row_offset, n_el, na, D_out, pi_eff, sig_eff, d_r_ae_all, env_mat.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
    cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_mat.data(), dY.data(), dX_out.empty() ? nullptr : dX_out.data(),
                    dEnv.data(), tot, false);
    T* dpi_b = ctx.arena().alloc<T>(B_c * sz);
    T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
    nf_env_isotropic_vjp_per_walker_kernel<T>
        <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, nelec_tot, row_offset, n_el, na, D_out, pi_eff, sig_eff, dsig_eff, d_r_ae_all, dEnv.data(), dpi_b,
            dsig_b);
    FERMINET_CUDA_LAUNCH_CHECK();
    if (do_pi) {
      apply_pi_rms_norm_vjp_per_walker_kernel<T>
          <<<static_cast<unsigned int>((B_c * n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
              B_c, na, n_inner, d_params_raw + cm.off_pi, dpi_b);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
    commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
    return;
  }

  // `kBottleneck`: `bn_mat -> env_mat = bn_mat @ W`
  DeviceMatrixView<T> bn_mat = make_device_arena_matrix<T>(ctx.arena(), rows, n_inner);
  nf_env_isotropic_primal_kernel<T><<<static_cast<unsigned int>((rows * n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, nelec_tot, row_offset, n_el, na, n_inner, pi_eff, sig_eff, d_r_ae_all, bn_mat.data());
  FERMINET_CUDA_LAUNCH_CHECK();
  DeviceMatrixView<T> env_mat = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
  blas::gemm<T>(ctx, bn_mat, ConstDeviceMatrixView<T>(d_params_raw + cm.off_w, n_inner, D_out), env_mat);
  DeviceMatrixView<T> dEnv = make_device_arena_matrix<T>(ctx.arena(), rows, D_out);
  cuda_mul_vjp<T>(ctx, X_pre_env.data(), env_mat.data(), dY.data(), dX_out.empty() ? nullptr : dX_out.data(),
                  dEnv.data(), tot, false);
  DeviceMatrixView<T> dBn = make_device_arena_matrix<T>(ctx.arena(), rows, n_inner);
  DeviceMatrixView<T> dW = (d_grad_params_acc != nullptr)
                               ? DeviceMatrixView<T>(d_grad_params_acc + cm.off_w, n_inner, D_out)
                               : DeviceMatrixView<T>{};
  detail::linear_vjp_chunked<T>(
      ctx, B_c, B_total, n_el, bn_mat, ConstDeviceMatrixView<T>(d_params_raw + cm.off_w, n_inner, D_out), dEnv, dBn, dW,
      nullptr, true, false, kfac_stats, cm.blk_w, false, spring_dO, cm.off_w, 0, d_walker_weights);
  T* dpi_b = ctx.arena().alloc<T>(B_c * sz);
  T* dsig_b = ctx.arena().alloc<T>(B_c * sz);
  nf_env_isotropic_vjp_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * sz + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, nelec_tot, row_offset, n_el, na, n_inner, pi_eff, sig_eff, dsig_eff, d_r_ae_all, dBn.data(), dpi_b,
          dsig_b);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (do_pi) {
    apply_pi_rms_norm_vjp_per_walker_kernel<T>
        <<<static_cast<unsigned int>((B_c * n_inner + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, na, n_inner, d_params_raw + cm.off_pi, dpi_b);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  commit_block(dpi_b, cm.off_pi, sz, cm.blk_pi);
  commit_block(dsig_b, cm.off_sigma, sz, cm.blk_sigma);
}

template <typename T>
void launch_nf_slogdet_and_inv(CudaContext& ctx,
                               DeviceArena& arena,
                               std::size_t M_mats,
                               std::size_t ne,
                               T* full_A,
                               double* signs_k,
                               double* logdets_k,
                               T* ainv_typed_out) {
  if (M_mats == 0)
    return;
  const int n_int = static_cast<int>(ne);
  if (ne <= 32) {
    constexpr int kW32 = 2;
    if (ainv_typed_out == nullptr) {
      if (ne <= 4) {
        nf_thread_lu4_only_kernel<T><<<static_cast<unsigned int>((M_mats + 255) / 256), 256, 0, ctx.stream()>>>(
            M_mats, n_int, full_A, signs_k, logdets_k);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (ne <= 8) {
        nf_subwarp_lu_only_kernel<T, 8, 8><<<static_cast<unsigned int>((M_mats + 15) / 16), 128, 0, ctx.stream()>>>(
            M_mats, n_int, full_A, signs_k, logdets_k);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (ne <= 16) {
        nf_subwarp_lu_only_kernel<T, 16, 16><<<static_cast<unsigned int>((M_mats + 7) / 8), 128, 0, ctx.stream()>>>(
            M_mats, n_int, full_A, signs_k, logdets_k);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nf_warp_lu_only_kernel<T, 32, kW32>
            <<<static_cast<unsigned int>((M_mats + kW32 - 1) / kW32), kW32 * 32, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    } else {
      if (ne <= 8) {
        nf_warp_lu_inv_kernel<T, 8, 4><<<static_cast<unsigned int>((M_mats + 3) / 4), 128, 0, ctx.stream()>>>(
            M_mats, n_int, full_A, signs_k, logdets_k, ainv_typed_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else if (ne <= 16) {
        nf_warp_lu_inv_kernel<T, 16, 4><<<static_cast<unsigned int>((M_mats + 3) / 4), 128, 0, ctx.stream()>>>(
            M_mats, n_int, full_A, signs_k, logdets_k, ainv_typed_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      } else {
        nf_warp_lu_inv_kernel<T, 32, kW32>
            <<<static_cast<unsigned int>((M_mats + kW32 - 1) / kW32), kW32 * 32, 0, ctx.stream()>>>(
                M_mats, n_int, full_A, signs_k, logdets_k, ainv_typed_out);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    return;
  }

  const std::size_t def_smem = ctx.props().shared_mem_per_block;
  const std::size_t max_smem = std::max(def_smem, ctx.props().shared_mem_per_block_optin);
  const std::size_t smem_need = 640 + ((ainv_typed_out != nullptr) ? 2 : 1) * ne * ne * sizeof(T);
  const std::size_t smem_cap_ne = (ainv_typed_out == nullptr) ? 108 : 79;
  if (ne <= smem_cap_ne && smem_need <= max_smem &&
      configure_kernel_smem(ctx, block_slogdet_and_inv_kernel<T>, smem_need, false)) {
    block_slogdet_and_inv_kernel<T><<<static_cast<unsigned int>(M_mats), 256, smem_need, ctx.stream()>>>(
        M_mats, ne, full_A, signs_k, logdets_k, ainv_typed_out);
    FERMINET_CUDA_LAUNCH_CHECK();
    return;
  }

  if constexpr (std::is_same_v<T, double>) {
    large_fp64_slogdet_inverse(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, ainv_typed_out, 1.0e-300);
    return;
  }

  if (ainv_typed_out == nullptr) {
    nf_slater::launch_slogdet_only_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k);
  } else {
    nf_slater::launch_slogdet_and_inv_large<T>(ctx, arena, M_mats, ne, full_A, signs_k, logdets_k, ainv_typed_out);
  }
}

template <typename T>
void launch_biased_attention_vjp(CudaContext& ctx,
                                 std::size_t B_c,
                                 std::size_t ne,
                                 std::size_t H,
                                 std::size_t qk_dim,
                                 std::size_t v_dim,
                                 const T* Q,
                                 const T* K,
                                 const T* V,
                                 const T* P_probs,
                                 const T* dOut,
                                 T inv_sqrt_qk,
                                 T* dBias_out,
                                 T* dQ_out,
                                 T* dK_out,
                                 T* dV_out) {
  const std::size_t bhi = B_c * H * ne;
  if (bhi == 0)
    return;
  const unsigned int blocks = static_cast<unsigned int>((bhi + 3) / 4);
  const std::size_t smem_dq = 4 * (ne + v_dim) * sizeof(T);
  const std::size_t smem_dk = 4 * (2 * ne) * sizeof(T);
  biased_attn_vjp_dbias_dq_kernel<T><<<blocks, 128, smem_dq, ctx.stream()>>>(B_c, ne, H, qk_dim, v_dim, K, V, P_probs,
                                                                             dOut, inv_sqrt_qk, dBias_out, dQ_out);
  FERMINET_CUDA_LAUNCH_CHECK();
  biased_attn_vjp_dk_dv_kernel<T>
      <<<blocks, 128, smem_dk, ctx.stream()>>>(B_c, ne, H, qk_dim, v_dim, Q, P_probs, dBias_out, dOut, dK_out, dV_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void eval_rmsnorm_vjp_helper(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t B_total,
                             std::size_t ne,
                             std::size_t C,
                             const net::NodusFormerWavefunction::ScaleRef& sr,
                             const T* P,
                             ConstDeviceMatrixView<T> X_in,
                             ConstDeviceMatrixView<T> dY,
                             DeviceMatrixView<T> dX_out,
                             const T* d_walker_weights,
                             T* d_grad_params_acc,
                             DeviceMatrixView<T> spring_dO,
                             DeviceKfacStats<T>* kfac_stats) {
  DeviceArenaScope scope(ctx.arena());
  const std::size_t rows = B_c * ne;
  const bool need_param = (d_grad_params_acc != nullptr) || !spring_dO.empty() || (kfac_stats != nullptr);
  T* dy_yu = need_param ? ctx.arena().alloc<T>(rows * C) : nullptr;
  const unsigned int warp_blks = static_cast<unsigned int>((rows * 32 + 127) / 128);
  rmsnorm_vjp_tokens_warp_kernel<T>
      <<<warp_blks, 128, 0, ctx.stream()>>>(X_in.data(), P + sr.off, dY.data(), dX_out.data(), dy_yu, rows, C);
  FERMINET_CUDA_LAUNCH_CHECK();
  if (!need_param)
    return;

  T* ds_b = ctx.arena().alloc<T>(B_c * C);
  reduce_scale_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(B_c, ne, C, dy_yu, ds_b);
  FERMINET_CUDA_LAUNCH_CHECK();
  detail::commit_per_walker_param_block<T>(ctx, B_c, B_total, ds_b, sr.off, C, d_walker_weights, d_grad_params_acc,
                                           spring_dO, kfac_stats, sr.blk_idx);
}

template <typename T>
const T* build_packed_pair_weights(CudaContext& ctx,
                                   DeviceArena& arena,
                                   const net::NodusFormerWavefunction::Layout& lay,
                                   std::size_t H,
                                   const T* P,
                                   std::size_t& h_tot_out) {
  const std::size_t n_pair_layers = 1 + lay.dense_attn.size();
  h_tot_out = n_pair_layers * H;
  if (n_pair_layers == 1) {
    // The single attention layer already stores pair_w contiguously as
    // [kPairFeatDim, H].  Reuse it directly instead of packing an identical
    // copy into the arena on every evaluation.
    h_tot_out = H;
    return P + lay.attn_l0.pair_w.off_w;
  }
  T* pair_w_cat = arena.alloc<T>(kPairFeatDim * h_tot_out);
  if (n_pair_layers <= 16) {
    PairWeightOffsets offs{};
    offs.off[0] = lay.attn_l0.pair_w.off_w;
    for (std::size_t d = 0; d < lay.dense_attn.size(); ++d) {
      offs.off[1 + d] = lay.dense_attn[d].pair_w.off_w;
    }
    const std::size_t n_el = kPairFeatDim * h_tot_out;
    pack_pair_weights_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
        P, offs, n_pair_layers, H, pair_w_cat);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(pair_w_cat, h_tot_out * sizeof(T), P + lay.attn_l0.pair_w.off_w,
                                          H * sizeof(T), H * sizeof(T), kPairFeatDim, cudaMemcpyDeviceToDevice,
                                          ctx.stream()));
    for (std::size_t d = 0; d < lay.dense_attn.size(); ++d) {
      FERMINET_CUDA_CHECK(cudaMemcpy2DAsync(pair_w_cat + (1 + d) * H, h_tot_out * sizeof(T),
                                            P + lay.dense_attn[d].pair_w.off_w, H * sizeof(T), H * sizeof(T),
                                            kPairFeatDim, cudaMemcpyDeviceToDevice, ctx.stream()));
    }
  }
  return pair_w_cat;
}

template <typename T>
void launch_build_raw_ae_only(CudaContext& ctx,
                              std::size_t B_c,
                              std::size_t ne,
                              std::size_t na,
                              const T* R,
                              const T* atoms,
                              T* ae_out,
                              T* r_ae_out) {
  if (B_c == 0 || ne == 0 || na == 0)
    return;
  build_raw_ae_only_kernel<T><<<static_cast<unsigned int>((B_c * ne * na + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, na, R, atoms, ae_out, r_ae_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_build_1e_feat_with_spin_primal(CudaContext& ctx,
                                           std::size_t B_c,
                                           detail::GpuFeatureParams fp,
                                           const T* ae,
                                           const T* r_ae,
                                           const T* spins,
                                           T* feat_out) {
  if (B_c == 0 || fp.nelec == 0)
    return;
  build_1e_feat_with_spin_primal_kernel<T>
      <<<static_cast<unsigned int>((B_c * static_cast<std::size_t>(fp.nelec) + 255) / 256), 256, 0, ctx.stream()>>>(
          B_c, fp, ae, r_ae, spins, feat_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_build_1e_feat_with_spin_5p_jet(CudaContext& ctx,
                                           bool first_order,
                                           std::size_t B_c,
                                           detail::GpuFeatureParams fp,
                                           const T* R,
                                           const T* atoms,
                                           const T* spins,
                                           const T* metric_chol_LT,
                                           DeviceJetView<T> feat_5p,
                                           DeviceJetView<T> ae_loc_5p,
                                           DeviceJetView<T> rae_loc_5p,
                                           T* feat_primal,
                                           T* ae_primal,
                                           T* rae_primal) {
  const std::size_t ne = static_cast<std::size_t>(fp.nelec);
  if (B_c == 0 || ne == 0)
    return;
  const std::size_t atom_slots = std::max<std::size_t>(1, static_cast<std::size_t>(fp.natoms));
  if (first_order) {
    build_1e_feat_with_spin_5p_jet_kernel<T, true>
        <<<static_cast<unsigned int>((B_c * ne * atom_slots + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, fp, R, atoms, spins, metric_chol_LT, feat_5p, ae_loc_5p, rae_loc_5p, feat_primal, ae_primal,
            rae_primal);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    build_1e_feat_with_spin_5p_jet_kernel<T, false>
        <<<static_cast<unsigned int>((B_c * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            B_c, fp, R, atoms, spins, metric_chol_LT, feat_5p, ae_loc_5p, rae_loc_5p, feat_primal, ae_primal,
            rae_primal);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_pack_qkv_weights(CudaContext& ctx,
                             std::size_t rows,
                             std::size_t c0,
                             std::size_t c1,
                             std::size_t c2,
                             std::size_t c3,
                             const T* w0,
                             T scale0,
                             const T* w1,
                             const T* w2,
                             const T* w3,
                             T* dst) {
  const std::size_t cols = c0 + c1 + c2 + c3;
  if (rows == 0 || cols == 0)
    return;
  pack_qkv_weights_kernel<T><<<static_cast<unsigned int>((rows * cols + 255) / 256), 256, 0, ctx.stream()>>>(
      rows, c0, c1, c2, c3, w0, scale0, w1, w2, w3, dst);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_tanh_bias_nf(CudaContext& ctx, const T* lin, const T* bias, T* out, std::size_t rows, std::size_t cols) {
  if (rows == 0 || cols == 0)
    return;
  tanh_bias_nf_kernel<T>
      <<<static_cast<unsigned int>((rows * cols + 255) / 256), 256, 0, ctx.stream()>>>(lin, bias, out, rows, cols);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_fused_tanh_res_g0_rmsnorm_primal_warp(CudaContext& ctx,
                                                  const T* x_in,
                                                  const T* z_lin,
                                                  const T* z_bias,
                                                  const T* g0,
                                                  const T* g0_scale,
                                                  const T* norm_scale,
                                                  T* tanh_out,
                                                  T* prenorm_out,
                                                  T* out,
                                                  std::size_t rows,
                                                  std::size_t C,
                                                  std::size_t z_ld) {
  if (rows == 0 || C == 0)
    return;
  fused_tanh_res_g0_rmsnorm_primal_warp_kernel<T>
      <<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
          x_in, z_lin, z_bias, g0, g0_scale, norm_scale, tanh_out, prenorm_out, out, rows, C, z_ld);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_rmsnorm_primal_warp(CudaContext& ctx, const T* X, const T* scale, T* Y, std::size_t rows, std::size_t C) {
  if (rows == 0 || C == 0)
    return;
  rmsnorm_primal_warp_kernel<T>
      <<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(X, scale, Y, rows, C);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_rmsnorm_vjp_tokens_warp(CudaContext& ctx,
                                    const T* X,
                                    const T* scale,
                                    const T* dY,
                                    T* dX,
                                    T* dy_yu_out,
                                    std::size_t rows,
                                    std::size_t C) {
  if (rows == 0 || C == 0)
    return;
  rmsnorm_vjp_tokens_warp_kernel<T><<<static_cast<unsigned int>((rows * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      X, scale, dY, dX, dy_yu_out, rows, C);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_biased_attention_primal_strided(CudaContext& ctx,
                                            bool upair_bias,
                                            std::size_t smem_bytes,
                                            std::size_t B_c,
                                            std::size_t ne,
                                            std::size_t H,
                                            std::size_t qk_dim,
                                            std::size_t v_dim,
                                            const T* Q,
                                            const T* K,
                                            const T* V,
                                            const T* bias_all,
                                            std::size_t bias_ld,
                                            std::size_t bias_col0,
                                            T* out,
                                            bool accum_out,
                                            T* probs_out,
                                            std::size_t q_ld,
                                            std::size_t k_ld,
                                            std::size_t v_ld) {
  if (B_c == 0 || ne == 0 || H == 0)
    return;
  const unsigned int blks = static_cast<unsigned int>((B_c * H * ne + 3) / 4);
  if (upair_bias) {
    biased_attention_primal_strided_kernel<T, true><<<blks, 128, smem_bytes, ctx.stream()>>>(
        B_c, ne, H, qk_dim, v_dim, Q, K, V, bias_all, bias_ld, bias_col0, out, accum_out, probs_out, q_ld, k_ld, v_ld);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    biased_attention_primal_strided_kernel<T, false><<<blks, 128, smem_bytes, ctx.stream()>>>(
        B_c, ne, H, qk_dim, v_dim, Q, K, V, bias_all, bias_ld, bias_col0, out, accum_out, probs_out, q_ld, k_ld, v_ld);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_scatter_orb_env(CudaContext& ctx,
                            std::size_t B_c,
                            std::size_t ne,
                            std::size_t ns,
                            std::size_t s0,
                            std::size_t k_tot,
                            std::size_t M,
                            const T* lin_ch,
                            const T* bias,
                            const T* env_ch,
                            T* lin_plus_bias_out,
                            T* dst_b_k_n_m) {
  const std::size_t n_el = B_c * ns * k_tot * M;
  if (n_el == 0)
    return;
  scatter_orb_env_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, ns, s0, k_tot, M, lin_ch, bias, env_ch, lin_plus_bias_out, dst_b_k_n_m);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_assemble_lowrank_A(CudaContext& ctx,
                               std::size_t B_c,
                               std::size_t k_tot,
                               std::size_t ne,
                               std::size_t rank,
                               const T* a1e_opt,
                               const T* plr,
                               const T* v_mat,
                               T* full_A) {
  const std::size_t n_el = B_c * k_tot * ne * ne;
  if (n_el == 0)
    return;
  assemble_lowrank_A_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, k_tot, ne, rank, a1e_opt, plr, v_mat, full_A);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_lowrank_dP(CudaContext& ctx,
                       std::size_t B_c,
                       std::size_t k_tot,
                       std::size_t ne,
                       std::size_t rank,
                       const T* dA,
                       const T* v_mat,
                       T* dP_out) {
  const std::size_t n_el = B_c * k_tot * ne * rank;
  if (n_el == 0)
    return;
  lowrank_dP_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(B_c, k_tot, ne, rank,
                                                                                                dA, v_mat, dP_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_gather_dorb_channel(CudaContext& ctx,
                                std::size_t B_c,
                                std::size_t ne,
                                std::size_t ns,
                                std::size_t s0,
                                std::size_t k_tot,
                                std::size_t M,
                                const T* src_b_k_n_m,
                                T* dst_bns_km) {
  const std::size_t n_el = B_c * ns * k_tot * M;
  if (n_el == 0)
    return;
  gather_dorb_channel_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, ns, s0, k_tot, M, src_b_k_n_m, dst_bns_km);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_scatter_add_spin_dx(CudaContext& ctx,
                                std::size_t B_c,
                                std::size_t ne,
                                std::size_t ns,
                                std::size_t s0,
                                std::size_t C,
                                const T* src_bns_c,
                                T* dst_bne_c) {
  const std::size_t n_el = B_c * ns * C;
  if (n_el == 0)
    return;
  scatter_add_spin_dx_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, ns, s0, C, src_bns_c, dst_bne_c);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_gather_spin_rows(CudaContext& ctx,
                             std::size_t B_c,
                             std::size_t ne,
                             std::size_t ns,
                             std::size_t s0,
                             std::size_t C,
                             const T* src_bne_c,
                             T* dst_bns_c) {
  const std::size_t n_el = B_c * ns * C;
  if (n_el == 0)
    return;
  gather_spin_rows_kernel<T><<<static_cast<unsigned int>((n_el + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, ns, s0, C, src_bne_c, dst_bns_c);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void preconfigure_eval_slater_kernels(CudaContext& ctx, std::size_t ne) {
  if (ne > 32 && ne <= 108) {
    const std::size_t max_smem = std::max(ctx.props().shared_mem_per_block, ctx.props().shared_mem_per_block_optin);
    const std::size_t smem_inv = 640 + 2 * ne * ne * sizeof(T);
    const std::size_t smem_only = 640 + ne * ne * sizeof(T);
    const std::size_t smem_det = (ne < 80 && smem_inv <= max_smem) ? smem_inv : smem_only;
    (void)configure_kernel_smem(ctx, block_slogdet_and_inv_kernel<T>, smem_det, false);
  }
}

template <typename T>
void launch_combine_logsumexp_primal_vjp_warp(CudaContext& ctx,
                                              bool per_matrix,
                                              std::size_t B_c,
                                              std::size_t k_tot,
                                              std::size_t K_det,
                                              std::size_t ne,
                                              const double* signs_k,
                                              const double* logdets_k,
                                              const T* ainv_k,
                                              const T* j_simple,
                                              const T* j_neural,
                                              double state_scale,
                                              const T* walker_weights,
                                              T* sign_out,
                                              T* log_abs_out,
                                              T* dA_out,
                                              std::size_t state_idx,
                                              const T* det_log_weights,
                                              T* d_det_w_out) {
  const std::size_t M_mats = B_c * k_tot;
  if (B_c == 0)
    return;
  if (per_matrix) {
    combine_logsumexp_primal_vjp_warp_kernel<T, true>
        <<<dim3(static_cast<unsigned int>(M_mats), static_cast<unsigned int>((ne + 31) / 32),
                static_cast<unsigned int>((ne + 31) / 32)),
           128, 0, ctx.stream()>>>(B_c, k_tot, K_det, ne, signs_k, logdets_k, ainv_k, j_simple, j_neural, state_scale,
                                   walker_weights, sign_out, log_abs_out, dA_out, state_idx, det_log_weights,
                                   d_det_w_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    combine_logsumexp_primal_vjp_warp_kernel<T, false>
        <<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
            B_c, k_tot, K_det, ne, signs_k, logdets_k, ainv_k, j_simple, j_neural, state_scale, walker_weights,
            sign_out, log_abs_out, dA_out, state_idx, det_log_weights, d_det_w_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_eval_en_jastrow_primal_accum(CudaContext& ctx,
                                         std::size_t B_c,
                                         std::size_t ne,
                                         std::size_t na,
                                         const T* en_params,
                                         const T* d_r_ae,
                                         T* d_log_abs_inout) {
  if (B_c == 0 || na == 0)
    return;
  eval_en_jastrow_primal_accum_kernel<T><<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      B_c, ne, na, en_params, d_r_ae, d_log_abs_inout);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_eval_en_jastrow_jet_accum(CudaContext& ctx,
                                      std::size_t B_c,
                                      std::size_t ne,
                                      std::size_t na,
                                      const T* en_params,
                                      ConstDeviceJetView<T> rae_loc_5p,
                                      bool has_metric,
                                      T* d_log_abs_inout,
                                      T* d_grad_inout,
                                      T* d_lap_inout) {
  if (B_c == 0 || na == 0)
    return;
  eval_en_jastrow_jet_accum_kernel<T><<<static_cast<unsigned int>((B_c * 32 + 127) / 128), 128, 0, ctx.stream()>>>(
      B_c, ne, na, en_params, rae_loc_5p, has_metric, d_log_abs_inout, d_grad_inout, d_lap_inout);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_mb_jastrow_sum_primal(CudaContext& ctx,
                                  bool from_tanh,
                                  std::size_t B_c,
                                  std::size_t ne,
                                  std::size_t d_h,
                                  const T* h_mat,
                                  const T* b1,
                                  const T* w2,
                                  T* j_mb_out) {
  if (B_c == 0)
    return;
  if (from_tanh) {
    mb_jastrow_sum_primal_kernel<T, true>
        <<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(B_c, ne, d_h, h_mat, b1, w2, j_mb_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    mb_jastrow_sum_primal_kernel<T, false>
        <<<static_cast<unsigned int>(B_c), 128, 0, ctx.stream()>>>(B_c, ne, d_h, h_mat, b1, w2, j_mb_out);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_transform_olr_det_rms_norm(CudaContext& ctx,
                                       std::size_t d_a,
                                       std::size_t k_tot,
                                       std::size_t rank,
                                       const T* raw_w,
                                       T* eff_w_out,
                                       double* inv_r_out) {
  if (k_tot == 0)
    return;
  transform_olr_det_rms_norm_kernel<T>
      <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(d_a, k_tot, rank, raw_w, eff_w_out, inv_r_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_transform_lv_det_rms_norm(CudaContext& ctx,
                                      std::size_t k_tot,
                                      std::size_t rank,
                                      std::size_t ne,
                                      const T* raw_v,
                                      T* eff_v_out,
                                      double* inv_r_out) {
  if (k_tot == 0)
    return;
  transform_lv_det_rms_norm_kernel<T>
      <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(k_tot, rank, ne, raw_v, eff_v_out, inv_r_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_apply_lv_det_rms_norm_vjp_per_walker(CudaContext& ctx,
                                                 std::size_t B_c,
                                                 std::size_t k_tot,
                                                 std::size_t rank,
                                                 std::size_t ne,
                                                 const T* raw_v,
                                                 const double* inv_r_k,
                                                 T* dv_b_inout) {
  if (B_c == 0 || k_tot == 0)
    return;
  apply_lv_det_rms_norm_vjp_per_walker_kernel<T>
      <<<static_cast<unsigned int>((B_c * k_tot + 3) / 4), 128, 0, ctx.stream()>>>(B_c, k_tot, rank, ne, raw_v, inv_r_k,
                                                                                   dv_b_inout);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_apply_olr_det_rms_norm_vjp_accum(CudaContext& ctx,
                                             std::size_t d_a,
                                             std::size_t k_tot,
                                             std::size_t rank,
                                             const T* raw_w,
                                             const double* inv_r_k,
                                             const T* g_eff,
                                             T* g_raw_acc) {
  if (k_tot == 0)
    return;
  apply_olr_det_rms_norm_vjp_accum_kernel<T>
      <<<static_cast<unsigned int>(k_tot), 256, 0, ctx.stream()>>>(d_a, k_tot, rank, raw_w, inv_r_k, g_eff, g_raw_acc);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_reduce_scale_per_walker(CudaContext& ctx,
                                    std::size_t B_c,
                                    std::size_t ne,
                                    std::size_t C,
                                    const T* per_token_ds,
                                    T* ds_per_b_out) {
  if (B_c == 0 || C == 0)
    return;
  reduce_scale_per_walker_kernel<T><<<static_cast<unsigned int>((B_c * C + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, C, per_token_ds, ds_per_b_out);
  FERMINET_CUDA_LAUNCH_CHECK();
}

template <typename T>
void launch_g0_scale_vjp(CudaContext& ctx,
                         std::size_t B_c,
                         std::size_t ne,
                         std::size_t d_g,
                         const T* g0,
                         const T* g0_scale,
                         const T* dg,
                         T* dg0_acc,
                         T* dgs_per_tok) {
  if (B_c == 0 || ne == 0 || d_g == 0)
    return;
  g0_scale_vjp_kernel<T><<<static_cast<unsigned int>((B_c * ne * d_g + 255) / 256), 256, 0, ctx.stream()>>>(
      B_c, ne, d_g, g0, g0_scale, dg, dg0_acc, dgs_per_tok);
  FERMINET_CUDA_LAUNCH_CHECK();
}

void launch_large_fp64_slogdet_inverse(CudaContext& ctx,
                                       DeviceArena& arena,
                                       std::size_t matrices,
                                       std::size_t n,
                                       double* row_major_matrices,
                                       double* signs,
                                       double* logs,
                                       double* row_major_inverses,
                                       double min_pivot) {
  large_fp64_slogdet_inverse(ctx, arena, matrices, n, row_major_matrices, signs, logs, row_major_inverses, min_pivot);
}

}  // namespace detail_nf

// GpuNodusFormer<T> Constructors, Destructor & Parameter Sync
// =============================================================================

template <typename T>
GpuNodusFormer<T>::GpuNodusFormer(CudaContext& ctx, const net::NodusFormerWavefunction& cpu_wf)
    : sys_(cpu_wf.system()),
      cfg_(cpu_wf.config()),
      lay_(cpu_wf.layout()),
      spins_(cpu_wf.spins()),
      num_params_(cpu_wf.num_params()),
      blocks_(cpu_wf.param_blocks()),
      d_params_(cpu_wf.num_params()),
      d_atoms_(cpu_wf.system().num_atoms() * 3),
      d_spins_(cpu_wf.system().num_electrons()) {
  ctx.bind_device();
  upload_params(ctx, cpu_wf.params_data());

  const std::size_t na = sys_.num_atoms();
  if (na > 0) {
    std::vector<double> h_atoms(na * 3);
    for (std::size_t i = 0; i < na; ++i) {
      h_atoms[3 * i + 0] = sys_.atoms[i].coords[0];
      h_atoms[3 * i + 1] = sys_.atoms[i].coords[1];
      h_atoms[3 * i + 2] = sys_.atoms[i].coords[2];
    }
    detail::upload_fp64_array<T>(ctx, h_atoms.data(), d_atoms_.data(), na * 3);
  }
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
  if (!lay_.feat_spec.z_scale.empty()) {
    d_z_scales_.upload(lay_.feat_spec.z_scale.data(), lay_.feat_spec.z_scale.size(), ctx.stream());
    ctx.synchronize();
  }

  const std::size_t ne = sys_.num_electrons();
  const std::size_t rank = cfg_.lowrank_rank;

  detail_nf::preconfigure_eval_slater_kernels<T>(ctx, ne);
  detail_nf::preconfigure_jet_kernels<T>(ctx, cfg_, ne, rank);

  bool any_dense_v = false;
  bool any_out_proj = lay_.attn_l0.has_out_proj;
  for (const auto& da : lay_.dense_attn) {
    if (da.is_dense_v)
      any_dense_v = true;
    if (da.has_out_proj)
      any_out_proj = true;
  }
  (void)any_out_proj;

  {
    const std::size_t d_a_cfg = lay_.many_body_dim;
    if (d_a_cfg >= 128 && ne >= 2 && (ctx.props().major == 8 && ctx.props().minor >= 6)) {
      // Balance VRAM safety (~180 MiB a_tm cap -> zero OOM even at B=1024 on 22 GiB GPUs) with
      // full SM saturation in Slater (`B_c * k_tot >= SM_count`) & 1e MLP (`B_c * 5 * ne >= 2048`)!
      const bool fast_fp32_dv_c256 = any_dense_v && std::is_same_v<T, float> && (d_a_cfg == 256) && (ne <= 32);
      const std::size_t bytes_per_walker_a =
          ((any_dense_v && !fast_fp32_dv_c256) ? 2ull : 1ull) * ne * (3 * ne + 2) * d_a_cfg * sizeof(T);
      const std::size_t target_bytes =
          std::is_same_v<T, float> ? (200ull * 1024ull * 1024ull) : (200ull * 1024ull * 1024ull);
      std::size_t raw_c = std::max<std::size_t>(1, target_bytes / std::max<std::size_t>(1, bytes_per_walker_a));
      std::size_t pow2 = 1;
      while ((pow2 << 1) <= raw_c)
        pow2 <<= 1;
      const std::size_t max_cap = std::is_same_v<T, float> ? 128 : 64;
      this->jet_chunk_size_ = std::min(pow2, max_cap);
    } else {
      this->jet_chunk_size_ = (ne >= 48) ? 256 : 1024;
    }
  }
  this->vjp_chunk_size_ = (ne >= 48) ? 256 : 1024;
  this->coordinate_chunk_size_ = this->vjp_chunk_size_;
  this->log_psi_chunk_size_ = (ne >= 250) ? 256 : ((ne >= 150) ? 512 : ((ne >= 48) ? 1024 : 4096));
}

template <typename T>
GpuNodusFormer<T>::GpuNodusFormer(CudaContext& ctx, SystemSpec sys, net::NodusFormerConfig cfg, std::uint64_t init_seed)
    : GpuNodusFormer(ctx, net::NodusFormerWavefunction(std::move(sys), std::move(cfg), init_seed)) {}

template <typename T>
void GpuNodusFormer<T>::invalidate_log_psi_graphs() const noexcept {
  for (int b = 0; b < kNumLogPsiBuckets; ++b) {
    auto& bk = log_psi_buckets_[b];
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
    bk.last_use = 0;
  }
  for (int b = 0; b < kNumValGradBuckets; ++b) {
    auto& bk = val_grad_buckets_[b];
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
    bk.last_use = 0;
  }
}

template <typename T>
GpuNodusFormer<T>::~GpuNodusFormer() {
  invalidate_log_psi_graphs();
  detail_nf::destroy_jet_graphs(this);
  if (d_params_.data() != nullptr) {
    detail_nf::evict_se_cache<T>(d_params_.data());
  }
}

template <typename T>
void GpuNodusFormer<T>::upload_params(CudaContext& ctx, const double* h_params) {
  tape_.batch = 0;
  detail::upload_fp64_array<T>(ctx, h_params, d_params_.data(), num_params_);
}

template <typename T>
void GpuNodusFormer<T>::download_params(CudaContext& ctx, double* h_params) const {
  detail::download_fp64_array<T>(ctx, d_params_.data(), h_params, num_params_);
}

template <typename T>
void GpuNodusFormer<T>::set_spins(CudaContext& ctx, std::vector<double> spins) {
  if (spins.size() != sys_.num_electrons()) {
    throw std::invalid_argument("GpuNodusFormer::set_spins: length mismatch");
  }
  tape_.batch = 0;
  spins_ = std::move(spins);
  detail::upload_fp64_array<T>(ctx, spins_.data(), d_spins_.data(), spins_.size());
}

template <typename T>
bool GpuNodusFormer<T>::prepare_tape(CudaContext& ctx, std::size_t batch, const T* R) const {
  ctx.bind_device();
  auto& tape = tape_;
  tape.batch = 0;
  if (batch == 0)
    return false;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone)
    return false;
  if (tape.stream != nullptr && tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t ne = sys_.num_electrons();
  const std::size_t d_in = lay_.feat_spec.d1_in + 1;
  const std::size_t d_g = cfg_.embed_dim;
  const std::size_t d_a = lay_.many_body_dim;
  const std::size_t d_qk = cfg_.num_heads * cfg_.qk_dim;
  const std::size_t H = cfg_.num_heads;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t rank = cfg_.lowrank_rank;
  const std::size_t n_dense = lay_.dense_steps.size();
  const std::size_t n_upairs = (ne * (ne - 1)) / 2;

  const std::size_t g = ne * d_g;
  const std::size_t a = ne * d_a;
  const std::size_t q = ne * d_qk;
  const std::size_t probs = ne * ne * H;
  const std::size_t feature = ne * d_in;
  const std::size_t inv = k_tot * ne * ne;
  const std::size_t plr_width = k_tot * ne * rank;

  std::size_t t_per_walker = 3 * ne + feature + g + inv + 2 + inv + 2 * plr_width;
  for (const auto& mlp : lay_.mlp) {
    t_per_walker += (cfg_.use_layer_norm ? 2 : 1) * g;
    for (const auto& layer : mlp)
      t_per_walker += ne * layer.out_dim;
  }
  if (cfg_.num_layers > 0) {
    // L0: q, k, v, probs, [attn_out if o_w], [attended if LN], post (no input/tanh/pre).
    t_per_walker += 2 * q + probs + (cfg_.use_layer_norm ? 3 : 2) * a + (lay_.attn_l0.has_out_proj ? a : 0);
    // Dense steps: q, k, v, probs, [attn_out if o_w], attended, tanh, [pre if LN], post.
    for (std::size_t d = 0; d < n_dense; ++d) {
      t_per_walker += 2 * q + probs + (cfg_.use_layer_norm ? 5 : 4) * a + (lay_.dense_attn[d].has_out_proj ? a : 0);
    }
  }
  if (lay_.nj.enabled && n_upairs > 0) {
    t_per_walker += ne * cfg_.pair_jastrow_ctx_dim;
  }

  const std::size_t need_bytes =
      (batch * t_per_walker + num_params_) * sizeof(T) + batch * k_tot * sizeof(double) + sizeof(int);
  const std::size_t free_vram = ctx.free_and_total_vram().first;
  const std::size_t avail = free_vram + tape.reusable_bytes();
  constexpr std::size_t kTapeMinHeadroom = 4ULL << 30;
  const bool fits_tape_budget =
      (need_bytes <= avail / 3) ||
      (avail >= 2 * kTapeMinHeadroom && need_bytes <= avail / 2 && need_bytes + kTapeMinHeadroom <= avail);
  if (!fits_tape_budget) {
    tape.release();
    return false;
  }
  if (tape.reusable_bytes() > 0 && need_bytes > free_vram && tape.positions.capacity() < batch * 3 * ne) {
    tape.release();
  }

  tape.layers.resize(lay_.mlp.size());
  for (std::size_t t = 0; t < tape.layers.size(); ++t) {
    auto& layer = tape.layers[t];
    if (cfg_.use_layer_norm) {
      layer.pre.resize(batch * g);
    } else {
      layer.pre = DeviceBuffer<T>{};
    }
    layer.post.resize(batch * g);
    layer.mlp.resize(lay_.mlp[t].size());
    for (std::size_t p = 0; p < layer.mlp.size(); ++p) {
      layer.mlp[p].resize(batch * ne * lay_.mlp[t][p].out_dim);
    }
  }
  tape.attention.resize((cfg_.num_layers > 0) ? (1 + n_dense) : 0);
  for (std::size_t idx = 0; idx < tape.attention.size(); ++idx) {
    auto& att = tape.attention[idx];
    const bool has_op = (idx == 0) ? lay_.attn_l0.has_out_proj : lay_.dense_attn[idx - 1].has_out_proj;
    att.q.resize(batch * q);
    att.k.resize(batch * q);
    att.v.resize(batch * a);
    att.probabilities.resize(batch * probs);
    if (has_op) {
      att.attn_out.resize(batch * a);
    } else {
      att.attn_out = DeviceBuffer<T>{};
    }
    if (idx == 0) {
      if (cfg_.use_layer_norm) {
        att.attended.resize(batch * a);
      } else {
        att.attended = DeviceBuffer<T>{};
      }
      att.tanh = DeviceBuffer<T>{};
      att.pre = DeviceBuffer<T>{};
      att.post.resize(batch * a);
    } else {
      att.attended.resize(batch * a);
      att.tanh.resize(batch * a);
      if (cfg_.use_layer_norm) {
        att.pre.resize(batch * a);
      } else {
        att.pre = DeviceBuffer<T>{};
      }
      att.post.resize(batch * a);
    }
  }
  if (rank > 0) {
    tape.plr.resize(batch * plr_width);
  } else {
    tape.plr = DeviceBuffer<T>{};
  }
  tape.orbitals.resize(lay_.active_spin_counts.size());
  tape.lowrank.resize(lay_.active_spin_counts.size());
  for (std::size_t ch = 0; ch < tape.orbitals.size(); ++ch) {
    const std::size_t ns = lay_.active_spin_counts[ch];
    tape.orbitals[ch].resize(batch * ns * k_tot * ne);
    if (rank > 0) {
      tape.lowrank[ch].resize(batch * ns * k_tot * rank);
    } else {
      tape.lowrank[ch] = DeviceBuffer<T>{};
    }
  }
  if (lay_.nj.enabled && n_upairs > 0) {
    tape.nj_u.resize(batch * ne * cfg_.pair_jastrow_ctx_dim);
  } else {
    tape.nj_u = DeviceBuffer<T>{};
  }
  tape.g0.resize(batch * g);
  tape.features.resize(batch * feature);
  tape.inverse.resize(batch * inv);
  tape.weights.resize(batch * k_tot);
  tape.slater_sign.resize(batch);
  tape.slater_log.resize(batch);
  tape.positions.resize(batch * 3 * ne);
  tape.params.resize(num_params_);
  tape.mismatch.resize(1);
  if (tape.positions.bytes() > 0) {
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(tape.positions.data(), R, tape.positions.bytes(), cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  if (tape.params.bytes() > 0) {
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(tape.params.data(), d_params_.data(), tape.params.bytes(),
                                        cudaMemcpyDeviceToDevice, ctx.stream()));
  }
  tape.stream = ctx.stream();
  tape.precision = ctx.matmul_precision();
  tape.state = this->active_state();
  return true;
}

template <typename T>
bool GpuNodusFormer<T>::matches_tape(CudaContext& ctx, std::size_t batch, const T* R) const {
  ctx.bind_device();
  auto& tape = tape_;
  if (tape.batch != batch || tape.state != this->active_state() || tape.precision != ctx.matmul_precision()) {
    return false;
  }
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  FERMINET_CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
  if (capture != cudaStreamCaptureStatusNone)
    return false;
  if (tape.stream != ctx.stream()) {
    FERMINET_CUDA_CHECK(cudaDeviceSynchronize());
    tape.stream = ctx.stream();
  }
  return detail::tape_inputs_match(ctx, tape.positions, R, tape.params, d_params_.data(), tape.mismatch);
}

template <typename T>

typename GpuNodusFormer<T>::DetDiagnostics GpuNodusFormer<T>::det_diagnostics(CudaContext& ctx) const {
  DetDiagnostics out;
  const std::size_t B = last_raw_logdets_batch_;
  const std::size_t K = cfg_.determinants;
  const std::size_t k_tot = lay_.k_tot;
  const std::size_t s_idx = (this->active_state() < lay_.num_states) ? this->active_state() : 0;
  const std::size_t k_base = s_idx * K;
  out.num_walkers = B;
  out.num_dets = K;
  out.det_log_weights.assign(K, 0.0);
  out.det_mean_probs.assign(K, 0.0);
  out.det_median_logdets.assign(K, -std::numeric_limits<double>::infinity());
  if (B == 0 || K == 0 || last_raw_logdets_.size() < B * k_tot)
    return out;

  std::vector<double> h_ld(B * k_tot);
  std::vector<double> h_sgn(B * k_tot);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ld.data(), last_raw_logdets_.data(), B * k_tot * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_sgn.data(), last_signs_k_.data(), B * k_tot * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  if (lay_.has_det_weights) {
    std::vector<T> h_alpha(K);
    FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_alpha.data(), d_params_.data() + lay_.off_det_log_weights + k_base,
                                        K * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
    ctx.synchronize();
    for (std::size_t k = 0; k < K; ++k)
      out.det_log_weights[k] = static_cast<double>(h_alpha[k]);
  } else {
    ctx.synchronize();
  }

  std::vector<double> mean_p(K, 0.0);
  std::vector<std::vector<double>> raw_vals(K);
  std::vector<std::vector<double>> delta_vals(K);
  for (std::size_t k = 0; k < K; ++k) {
    raw_vals[k].reserve(B);
    delta_vals[k].reserve(B);
  }

  double sum_keff_w = 0.0;
  double sum_sign_cancel = 0.0;
  std::size_t valid_walkers = 0;
  std::vector<double> p_w(K);
  for (std::size_t b = 0; b < B; ++b) {
    const std::size_t k0 = b * k_tot + k_base;
    double max_eff = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < K; ++k) {
      const double ld = h_ld[k0 + k];
      if (std::isfinite(ld)) {
        raw_vals[k].push_back(ld);
        const double eff = ld + out.det_log_weights[k];
        if (eff > max_eff)
          max_eff = eff;
      }
    }
    if (!std::isfinite(max_eff))
      continue;
    double sum_abs = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      const double ld = h_ld[k0 + k];
      if (std::isfinite(ld)) {
        const double d = (ld + out.det_log_weights[k]) - max_eff;
        delta_vals[k].push_back(d);
        p_w[k] = std::exp(d);
        sum_abs += p_w[k];
      } else {
        p_w[k] = 0.0;
      }
    }
    if (!(sum_abs > 0.0))
      continue;
    double sum_p2 = 0.0;
    double signed_sum = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      p_w[k] /= sum_abs;
      mean_p[k] += p_w[k];
      sum_p2 += p_w[k] * p_w[k];
      signed_sum += h_sgn[k0 + k] * p_w[k];
    }
    if (sum_p2 > 0.0)
      sum_keff_w += 1.0 / sum_p2;
    sum_sign_cancel += std::abs(signed_sum);
    ++valid_walkers;
  }

  if (valid_walkers > 0) {
    const double inv_v = 1.0 / static_cast<double>(valid_walkers);
    out.k_eff_walker = sum_keff_w * inv_v;
    out.sign_cancellation = sum_sign_cancel * inv_v;
    double sum_mp2 = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      out.det_mean_probs[k] = mean_p[k] * inv_v;
      sum_mp2 += out.det_mean_probs[k] * out.det_mean_probs[k];
      if (out.det_mean_probs[k] >= 0.01)
        ++out.active_dets;
    }
    out.k_eff_global = (sum_mp2 > 0.0) ? (1.0 / sum_mp2) : 0.0;
  }

  auto median_of = [](std::vector<double>& v) -> double {
    if (v.empty())
      return -std::numeric_limits<double>::infinity();
    const std::size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if ((v.size() & 1u) == 0u) {
      const double lo = *std::max_element(v.begin(), v.begin() + m);
      return 0.5 * (lo + hi);
    }
    return hi;
  };
  double min_med_delta = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    out.det_median_logdets[k] = median_of(raw_vals[k]);
    const double md = median_of(delta_vals[k]);
    if (md < min_med_delta)
      min_med_delta = md;
    if (!std::isfinite(md) || md < -10.0)
      ++out.dead_dets;
  }
  out.min_delta_logdet = std::isfinite(min_med_delta) ? min_med_delta : -1e9;
  return out;
}

template <typename T>
typename GpuNodusFormer<T>::GaugeTransformPlan GpuNodusFormer<T>::compute_det_gauge_plan(CudaContext& ctx,
                                                                                         double floor,
                                                                                         bool hold_alpha_zero,
                                                                                         double pull) const {
  GaugeTransformPlan plan;
  const std::size_t B = last_raw_logdets_batch_;
  const std::size_t K = cfg_.determinants;
  const std::size_t ne = sys_.num_electrons();
  if (lay_.num_states != 1 || K <= 1 || !lay_.has_det_weights || B == 0 || last_raw_logdets_.size() < B * K ||
      ne == 0) {
    return plan;
  }

  std::vector<double> h_ld(B * K);
  std::vector<T> h_alpha(K);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_ld.data(), last_raw_logdets_.data(), B * K * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_alpha.data(), d_params_.data() + lay_.off_det_log_weights, K * sizeof(T),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();

  for (std::size_t k = 0; k < K; ++k) {
    if (!std::isfinite(static_cast<double>(h_alpha[k])))
      return plan;
  }

  std::vector<double> lbar(K, 0.0);
  std::vector<double> vals;
  vals.reserve(B);
  for (std::size_t k = 0; k < K; ++k) {
    vals.clear();
    for (std::size_t b = 0; b < B; ++b) {
      const double v = h_ld[b * K + k];
      if (std::isfinite(v))
        vals.push_back(v);
    }
    if (vals.empty())
      return plan;  // Abort if any det is completely non-finite
    std::sort(vals.begin(), vals.end());
    const std::size_t n = vals.size();
    const std::size_t trim = (n >= 10) ? (n / 10) : 0;
    double acc = 0.0;
    for (std::size_t i = trim; i < n - trim; ++i)
      acc += vals[i];
    lbar[k] = acc / static_cast<double>(n - 2 * trim);
  }

  std::vector<double> lbar_sorted = lbar;
  std::sort(lbar_sorted.begin(), lbar_sorted.end());
  const double mbar = (K % 2 == 1) ? lbar_sorted[K / 2] : 0.5 * (lbar_sorted[K / 2 - 1] + lbar_sorted[K / 2]);
  std::vector<double> alpha_sorted(K);
  for (std::size_t k = 0; k < K; ++k)
    alpha_sorted[k] = static_cast<double>(h_alpha[k]);
  std::sort(alpha_sorted.begin(), alpha_sorted.end());
  const double alpha_med = (K % 2 == 1) ? alpha_sorted[K / 2] : 0.5 * (alpha_sorted[K / 2 - 1] + alpha_sorted[K / 2]);
  double eff_max = -std::numeric_limits<double>::infinity();
  for (std::size_t k = 0; k < K; ++k) {
    eff_max = std::max(eff_max, lbar[k] + static_cast<double>(h_alpha[k]));
  }

  auto is_linear_pi_env = [](const net::EnvelopeSpec& es) -> bool {
    const auto knd = es.cfg.kind;
    return es.natoms > 0 && es.stage == net::EnvelopeApplyStage::kPreDeterminant &&
           (knd == net::EnvelopeKind::kIsotropic || knd == net::EnvelopeKind::kDiagonal ||
            knd == net::EnvelopeKind::kFull);
  };
  plan.scale_env_1e = !detail_nf::needs_nf_pi_norm(cfg_, lay_.env_1e_spec) && is_linear_pi_env(lay_.env_1e_spec) &&
                      lay_.env_1e_spec.channels.size() == lay_.active_spin_counts.size();
  plan.scale_env_lr = !detail_nf::needs_nf_pi_norm(cfg_, lay_.env_lr_spec) && (cfg_.lowrank_rank > 0) &&
                      is_linear_pi_env(lay_.env_lr_spec) &&
                      lay_.env_lr_spec.channels.size() == lay_.active_spin_counts.size();
  plan.scale_lr_heads = !detail_nf::needs_nf_lr_head_norm(cfg_, lay_);
  if (cfg_.lowrank_rank > 0 && !plan.scale_lr_heads && !plan.scale_env_lr) {
    // Low-rank backflow branch has no gauge-scalable factor (`normalize_lowrank_heads` +
    // `normalize_envelope_pi` or non-linear `env_lr`), so `A_k = A_1e + P @ V` cannot be rescaled
    // without changing psi. Abort cleanly with `plan.applied = false`.
    return plan;
  }

  // Downward shrinking (`delta > 0`, `s_k < 1`) is unconditionally safe and allows a single
  // recenter call to collapse large positive scale outliers to the median (`s_k >= 0.25`).
  // Upward amplification (`delta < 0`, `s_k > 1`) in pure gauge mode (`floor == 0`, `!hold_alpha_zero`)
  // is capped smoothly at `|log_s| <= 0.08` and skipped entirely for collapsed/dead dets
  // (`raw_diff < -4.0` or `alpha < alpha_med - 5.0`), leaving them for `det_mitosis`.
  const double max_delta_shrink = static_cast<double>(ne) * std::log(4.0);
  const bool pure_gauge = (!hold_alpha_zero && floor == 0.0);
  const double max_delta_grow =
      pure_gauge ? (0.08 * static_cast<double>(ne)) : (static_cast<double>(ne) * std::log(2.0));
  plan.s_k.resize(K);
  plan.sqrt_s_k.resize(K);
  plan.cbrt_s_k.resize(K);
  plan.delta_k.resize(K);
  plan.alpha_new.resize(K);
  plan.alpha_vel_scale.assign(K, 1.0);
  plan.live_mask.assign(K, 0u);

  for (std::size_t k = 0; k < K; ++k) {
    if ((lbar[k] + static_cast<double>(h_alpha[k])) >= eff_max - 6.0) {
      plan.live_mask[k] = 1u;
    }
    double raw_diff = lbar[k] - mbar;
    if (pure_gauge && raw_diff < 0.0) {
      if (raw_diff < -4.0 || static_cast<double>(h_alpha[k]) < alpha_med - 5.0) {
        raw_diff = 0.0;
      }
    }
    const double delta = std::clamp(raw_diff, -max_delta_grow, max_delta_shrink);
    plan.delta_k[k] = delta;
    const double log_s = -delta / static_cast<double>(ne);
    plan.s_k[k] = std::exp(log_s);
    plan.sqrt_s_k[k] = std::exp(0.5 * log_s);
    plan.cbrt_s_k[k] = std::exp(log_s / 3.0);
  }

  if (hold_alpha_zero) {
    plan.alpha_max_shift = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      plan.alpha_new[k] = 0.0;
      plan.alpha_vel_scale[k] = 0.0;
    }
  } else {
    double amax = -std::numeric_limits<double>::infinity();
    double amean_all = 0.0;
    double amean_live = 0.0;
    std::size_t n_live = 0;
    for (std::size_t k = 0; k < K; ++k) {
      const double ak = static_cast<double>(h_alpha[k]) + plan.delta_k[k];
      plan.alpha_new[k] = ak;
      if (ak > amax)
        amax = ak;
      amean_all += ak;
      if (plan.live_mask[k] != 0u) {
        amean_live += ak;
        ++n_live;
      }
    }
    amean_all /= static_cast<double>(K);
    const double amean = (n_live > 0) ? (amean_live / static_cast<double>(n_live)) : amean_all;
    // When `floor == 0.0` (pure gauge recentering), zero-mean center live `alpha` so dead dets
    // cannot drag healthy weights upward; when `floor < 0.0`, anchor `max(alpha) = 0`.
    const double shift = (floor < 0.0) ? amax : amean;
    plan.alpha_max_shift = shift;
    for (std::size_t k = 0; k < K; ++k) {
      plan.alpha_new[k] -= shift;
    }
    if (floor < 0.0) {
      if (pull > 0.0) {
        double amax2 = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < K; ++k) {
          if (plan.alpha_new[k] < floor) {
            plan.alpha_new[k] += std::min(pull * (floor - plan.alpha_new[k]), 0.05);
            plan.alpha_vel_scale[k] = 1.0 - pull;
          }
          if (plan.alpha_new[k] > amax2)
            amax2 = plan.alpha_new[k];
        }
        for (std::size_t k = 0; k < K; ++k)
          plan.alpha_new[k] -= amax2;
      } else {
        for (std::size_t k = 0; k < K; ++k) {
          if (plan.alpha_new[k] < floor) {
            plan.alpha_new[k] = floor;
            plan.alpha_vel_scale[k] = 0.0;
          }
        }
      }
    }
  }
  plan.floor = floor;
  plan.pull = pull;
  plan.hold_alpha_zero = hold_alpha_zero;
  plan.applied = true;
  return plan;
}

template <typename BufT>
static void apply_det_gauge_impl(CudaContext& ctx,
                                 const SystemSpec& sys,
                                 const net::NodusFormerConfig& cfg,
                                 const net::NodusFormerWavefunction::Layout& lay,
                                 BufT* d_target_params,
                                 const typename GpuNodusFormer<float>::GaugeTransformPlan& plan,
                                 int mode) {
  if (!plan.applied || d_target_params == nullptr || lay.num_states != 1 || !lay.has_det_weights) {
    return;
  }
  const std::size_t K = cfg.determinants;
  const std::size_t ne = sys.num_electrons();
  const std::size_t rank = cfg.lowrank_rank;
  const std::size_t d_g = cfg.embed_dim;
  const std::size_t d_a = lay.many_body_dim;

  std::vector<double> h_s_use = plan.s_k;
  std::vector<double> h_sqrt_s_use = plan.sqrt_s_k;
  std::vector<double> h_cbrt_s_use = plan.cbrt_s_k;
  if (mode < 0) {
    const double exp_p = (mode == -1) ? -1.0 : -2.0;
    for (std::size_t k = 0; k < K; ++k) {
      const double sk = (plan.s_k[k] > 0.0 && std::isfinite(plan.s_k[k])) ? plan.s_k[k] : 1.0;
      h_s_use[k] = std::pow(sk, exp_p);
      h_sqrt_s_use[k] = std::pow(plan.sqrt_s_k[k], exp_p);
      h_cbrt_s_use[k] = std::pow(plan.cbrt_s_k[k], exp_p);
    }
  }
  const bool skip_joint_kron = (mode == -3);

  DeviceArenaScope scope(ctx.arena());
  double* d_s = ctx.arena().alloc<double>(K);
  double* d_sqrt_s = ctx.arena().alloc<double>(K);
  double* d_cbrt_s = ctx.arena().alloc<double>(K);
  double* d_alpha = ctx.arena().alloc<double>(K);
  double* d_delta = ctx.arena().alloc<double>(K);
  double* d_vscale = ctx.arena().alloc<double>(K);

  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_s, h_s_use.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_sqrt_s, h_sqrt_s_use.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_cbrt_s, h_cbrt_s_use.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_alpha, plan.alpha_new.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_delta, plan.delta_k.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_vscale, plan.alpha_vel_scale.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));

  const double* d_orb1e_sc = plan.scale_env_1e ? d_sqrt_s : d_s;
  const double* d_env_lr_sc = plan.scale_lr_heads ? d_cbrt_s : d_s;
  const double* d_lr_sc = plan.scale_env_lr ? d_cbrt_s : d_sqrt_s;

  for (std::size_t ch = 0; ch < lay.active_spin_counts.size(); ++ch) {
    if (plan.scale_env_1e) {
      const std::size_t na = lay.env_1e_spec.natoms;
      const std::size_t sz_pi1 = na * K * ne;
      scale_matrix_det_cols_kernel<BufT><<<static_cast<unsigned int>((sz_pi1 + 255) / 256), 256, 0, ctx.stream()>>>(
          na, K, ne, d_sqrt_s, d_target_params + lay.env_1e_spec.channels[ch].off_pi);
      FERMINET_CUDA_LAUNCH_CHECK();
    }
    if (!skip_joint_kron) {
      const auto& o1 = lay.orbital_1e[ch];
      const std::size_t sz_w1 = d_g * K * ne;
      scale_matrix_det_cols_kernel<BufT><<<static_cast<unsigned int>((sz_w1 + 255) / 256), 256, 0, ctx.stream()>>>(
          d_g, K, ne, d_orb1e_sc, d_target_params + o1.off_w);
      FERMINET_CUDA_LAUNCH_CHECK();
      if (o1.has_bias) {
        scale_matrix_det_cols_kernel<BufT><<<static_cast<unsigned int>((K * ne + 255) / 256), 256, 0, ctx.stream()>>>(
            1, K, ne, d_orb1e_sc, d_target_params + o1.off_b);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
    if (rank > 0) {
      if (plan.scale_env_lr) {
        const std::size_t na = lay.env_lr_spec.natoms;
        const std::size_t sz_pir = na * K * rank;
        scale_matrix_det_cols_kernel<BufT><<<static_cast<unsigned int>((sz_pir + 255) / 256), 256, 0, ctx.stream()>>>(
            na, K, rank, d_env_lr_sc, d_target_params + lay.env_lr_spec.channels[ch].off_pi);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
      if (plan.scale_lr_heads && !skip_joint_kron) {
        const auto& olr = lay.orbital_lr[ch];
        const std::size_t sz_wr = d_a * K * rank;
        scale_matrix_det_cols_kernel<BufT><<<static_cast<unsigned int>((sz_wr + 255) / 256), 256, 0, ctx.stream()>>>(
            d_a, K, rank, d_lr_sc, d_target_params + olr.off_w);
        FERMINET_CUDA_LAUNCH_CHECK();
      }
    }
  }
  if (rank > 0 && plan.scale_lr_heads) {
    const std::size_t sz_v = K * rank * ne;
    scale_lowrank_v_det_kernel<BufT><<<static_cast<unsigned int>((sz_v + 255) / 256), 256, 0, ctx.stream()>>>(
        K, rank * ne, d_lr_sc, d_target_params + lay.off_lowrank_v);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  if (mode == 1) {
    std::vector<double> alpha_ema_new(K, 0.0);
    if (!plan.hold_alpha_zero) {
      std::vector<BufT> h_alpha_ema(K);
      FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_alpha_ema.data(), d_target_params + lay.off_det_log_weights,
                                          K * sizeof(BufT), cudaMemcpyDeviceToHost, ctx.stream()));
      ctx.synchronize();
      double amax = -std::numeric_limits<double>::infinity();
      double amean_all = 0.0;
      double amean_live = 0.0;
      std::size_t n_live = 0;
      bool all_finite = true;
      for (std::size_t k = 0; k < K; ++k) {
        const double ak = static_cast<double>(h_alpha_ema[k]) + plan.delta_k[k];
        if (!std::isfinite(ak)) {
          all_finite = false;
          break;
        }
        alpha_ema_new[k] = ak;
        if (ak > amax)
          amax = ak;
        amean_all += ak;
        if (k < plan.live_mask.size() && plan.live_mask[k] != 0u) {
          amean_live += ak;
          ++n_live;
        }
      }
      if (all_finite && std::isfinite(amax)) {
        amean_all /= static_cast<double>(K);
        const double amean = (n_live > 0) ? (amean_live / static_cast<double>(n_live)) : amean_all;
        // Match `mode == 0` gauge convention: zero-mean center live `alpha` when `floor == 0.0`
        // (preserving exact `alpha - alpha_anchor` and EMA gauge parity); max-anchor when `floor < 0.0`.
        const double shift = (plan.floor < 0.0) ? amax : amean;
        for (std::size_t k = 0; k < K; ++k)
          alpha_ema_new[k] -= shift;
        if (plan.floor < 0.0) {
          if (plan.pull > 0.0) {
            double amax2 = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < K; ++k) {
              if (alpha_ema_new[k] < plan.floor) {
                alpha_ema_new[k] += std::min(plan.pull * (plan.floor - alpha_ema_new[k]), 0.05);
              }
              if (alpha_ema_new[k] > amax2)
                amax2 = alpha_ema_new[k];
            }
            for (std::size_t k = 0; k < K; ++k)
              alpha_ema_new[k] -= amax2;
          } else {
            for (std::size_t k = 0; k < K; ++k) {
              if (alpha_ema_new[k] < plan.floor)
                alpha_ema_new[k] = plan.floor;
            }
          }
        }
      } else {
        for (std::size_t k = 0; k < K; ++k) {
          alpha_ema_new[k] = static_cast<double>(h_alpha_ema[k]);
        }
      }
    }
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_alpha, alpha_ema_new.data(), K * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
    update_det_log_weights_gauge_kernel<BufT><<<static_cast<unsigned int>((K + 255) / 256), 256, 0, ctx.stream()>>>(
        K, d_alpha, d_delta, plan.alpha_max_shift, plan.floor, plan.pull, plan.hold_alpha_zero, d_vscale, /*mode=*/0,
        d_target_params + lay.off_det_log_weights);
    FERMINET_CUDA_LAUNCH_CHECK();
  } else {
    update_det_log_weights_gauge_kernel<BufT><<<static_cast<unsigned int>((K + 255) / 256), 256, 0, ctx.stream()>>>(
        K, d_alpha, d_delta, plan.alpha_max_shift, plan.floor, plan.pull, plan.hold_alpha_zero, d_vscale, mode,
        d_target_params + lay.off_det_log_weights);
    FERMINET_CUDA_LAUNCH_CHECK();
  }
  ctx.synchronize();
}

template <typename T>
void GpuNodusFormer<T>::invalidate_eval_caches() noexcept {
  tape_.batch = 0;
  detail_nf::evict_se_cache<T>(d_params_.data());
}

template <typename T>
void GpuNodusFormer<T>::apply_det_gauge_to_buffer(CudaContext& ctx,
                                                  T* d_target_params,
                                                  const GaugeTransformPlan& plan,
                                                  int mode) const {
  typename GpuNodusFormer<float>::GaugeTransformPlan p;
  p.applied = plan.applied;
  p.scale_env_1e = plan.scale_env_1e;
  p.scale_env_lr = plan.scale_env_lr;
  p.scale_lr_heads = plan.scale_lr_heads;
  p.alpha_max_shift = plan.alpha_max_shift;
  p.floor = plan.floor;
  p.pull = plan.pull;
  p.hold_alpha_zero = plan.hold_alpha_zero;
  p.s_k = plan.s_k;
  p.sqrt_s_k = plan.sqrt_s_k;
  p.cbrt_s_k = plan.cbrt_s_k;
  p.delta_k = plan.delta_k;
  p.alpha_new = plan.alpha_new;
  p.alpha_vel_scale = plan.alpha_vel_scale;
  p.live_mask = plan.live_mask;
  apply_det_gauge_impl<T>(ctx, sys_, cfg_, lay_, d_target_params, p, mode);
}

template <typename T>
void GpuNodusFormer<T>::apply_det_gauge_to_buffer_f64(CudaContext& ctx,
                                                      double* d_target_params,
                                                      const GaugeTransformPlan& plan,
                                                      int mode) const {
  typename GpuNodusFormer<float>::GaugeTransformPlan p;
  p.applied = plan.applied;
  p.scale_env_1e = plan.scale_env_1e;
  p.scale_env_lr = plan.scale_env_lr;
  p.scale_lr_heads = plan.scale_lr_heads;
  p.alpha_max_shift = plan.alpha_max_shift;
  p.floor = plan.floor;
  p.pull = plan.pull;
  p.hold_alpha_zero = plan.hold_alpha_zero;
  p.s_k = plan.s_k;
  p.sqrt_s_k = plan.sqrt_s_k;
  p.cbrt_s_k = plan.cbrt_s_k;
  p.delta_k = plan.delta_k;
  p.alpha_new = plan.alpha_new;
  p.alpha_vel_scale = plan.alpha_vel_scale;
  p.live_mask = plan.live_mask;
  apply_det_gauge_impl<double>(ctx, sys_, cfg_, lay_, d_target_params, p, mode);
}

template <typename T>
typename GpuNodusFormer<T>::GaugeTransformPlan GpuNodusFormer<T>::recenter_det_gauge(CudaContext& ctx,
                                                                                     double floor,
                                                                                     bool hold_alpha_zero,
                                                                                     double pull) {
  GaugeTransformPlan plan = compute_det_gauge_plan(ctx, floor, hold_alpha_zero, pull);
  if (!plan.applied)
    return plan;
  apply_det_gauge_to_buffer(ctx, d_params_.data(), plan, /*mode=*/0);
  const std::size_t B_ld = last_raw_logdets_batch_;
  const std::size_t K_ld = cfg_.determinants;
  if (B_ld > 0 && K_ld > 0 && last_raw_logdets_.size() >= B_ld * K_ld) {
    DeviceArenaScope ld_scope(ctx.arena());
    double* d_delta = ctx.arena().alloc<double>(K_ld);
    FERMINET_CUDA_CHECK(
        cudaMemcpyAsync(d_delta, plan.delta_k.data(), K_ld * sizeof(double), cudaMemcpyHostToDevice, ctx.stream()));
    const std::size_t total_ld = B_ld * K_ld;
    shift_raw_logdets_kernel<<<static_cast<unsigned int>((total_ld + 255) / 256), 256, 0, ctx.stream()>>>(
        B_ld, K_ld, d_delta, last_raw_logdets_.data());
    FERMINET_CUDA_LAUNCH_CHECK();
    ctx.synchronize();
  }
  invalidate_eval_caches();
  return plan;
}

template <typename T>
void GpuNodusFormer<T>::apply_det_mitosis_to_buffer(CudaContext& ctx,
                                                    T* d_target_params,
                                                    const DetMitosisPlan& plan,
                                                    int mode) const {
  if (!plan.applied || d_target_params == nullptr || num_params_ == 0 || lay_.num_states != 1 ||
      !lay_.has_det_weights) {
    return;
  }
  std::vector<T> h_buf(num_params_);
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(h_buf.data(), d_target_params, num_params_ * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  if constexpr (std::is_same_v<T, double>) {
    net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, cfg_, lay_, blocks_, h_buf.data(), plan, mode);
  } else {
    net::NodusFormerWavefunction::apply_det_mitosis_f32(sys_, cfg_, lay_, blocks_, h_buf.data(), plan, mode);
  }
  FERMINET_CUDA_CHECK(
      cudaMemcpyAsync(d_target_params, h_buf.data(), num_params_ * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();
}

template <typename T>
void GpuNodusFormer<T>::apply_det_mitosis_to_buffer_f64(CudaContext& ctx,
                                                        double* d_target_params,
                                                        const DetMitosisPlan& plan,
                                                        int mode) const {
  if (!plan.applied || d_target_params == nullptr || num_params_ == 0 || lay_.num_states != 1 ||
      !lay_.has_det_weights) {
    return;
  }
  std::vector<double> h_buf(num_params_);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(h_buf.data(), d_target_params, num_params_ * sizeof(double),
                                      cudaMemcpyDeviceToHost, ctx.stream()));
  ctx.synchronize();
  net::NodusFormerWavefunction::apply_det_mitosis_f64(sys_, cfg_, lay_, blocks_, h_buf.data(), plan, mode);
  FERMINET_CUDA_CHECK(cudaMemcpyAsync(d_target_params, h_buf.data(), num_params_ * sizeof(double),
                                      cudaMemcpyHostToDevice, ctx.stream()));
  ctx.synchronize();
}

template <typename T>
typename GpuNodusFormer<T>::DetMitosisPlan GpuNodusFormer<T>::mitosis_dead_dets(CudaContext& ctx,
                                                                                double min_prob,
                                                                                double noise_scale,
                                                                                int max_per_event,
                                                                                std::uint64_t rng_seed) {
  DetMitosisPlan plan;
  const std::size_t K = cfg_.determinants;
  if (lay_.num_states != 1 || !lay_.has_det_weights || K < 2)
    return plan;
  const auto diag = det_diagnostics(ctx);
  if (diag.num_walkers == 0 || diag.det_mean_probs.size() != K)
    return plan;
  plan = net::NodusFormerWavefunction::plan_det_mitosis(diag.det_mean_probs, min_prob, noise_scale, max_per_event,
                                                        rng_seed);
  if (!plan.applied)
    return plan;

  apply_det_mitosis_to_buffer(ctx, d_params_.data(), plan, /*mode=*/0);

  // Clear stale pre-mitosis determinant diagnostic cache rather than copying unperturbed
  // parent logdets into perturbed parent/child slots.
  last_raw_logdets_batch_ = 0;
  invalidate_eval_caches();
  return plan;
}

#define NF_INSTANTIATE_BASE(T)                                                                                         \
  template GpuNodusFormer<T>::GpuNodusFormer(CudaContext&, const net::NodusFormerWavefunction&);                       \
  template GpuNodusFormer<T>::GpuNodusFormer(CudaContext&, SystemSpec, net::NodusFormerConfig, std::uint64_t);         \
  template GpuNodusFormer<T>::~GpuNodusFormer();                                                                       \
  template void GpuNodusFormer<T>::invalidate_log_psi_graphs() const noexcept;                                         \
  template void GpuNodusFormer<T>::upload_params(CudaContext&, const double*);                                         \
  template void GpuNodusFormer<T>::download_params(CudaContext&, double*) const;                                       \
  template void GpuNodusFormer<T>::set_spins(CudaContext&, std::vector<double>);                                       \
  template bool GpuNodusFormer<T>::prepare_tape(CudaContext&, std::size_t, const T*) const;                            \
  template bool GpuNodusFormer<T>::matches_tape(CudaContext&, std::size_t, const T*) const;                            \
  template typename GpuNodusFormer<T>::DetDiagnostics GpuNodusFormer<T>::det_diagnostics(CudaContext&) const;          \
  template typename GpuNodusFormer<T>::GaugeTransformPlan GpuNodusFormer<T>::compute_det_gauge_plan(                   \
      CudaContext&, double, bool, double) const;                                                                       \
  template void GpuNodusFormer<T>::invalidate_eval_caches() noexcept;                                                  \
  template void GpuNodusFormer<T>::apply_det_gauge_to_buffer(CudaContext&, T*, const GaugeTransformPlan&, int) const;  \
  template void GpuNodusFormer<T>::apply_det_gauge_to_buffer_f64(CudaContext&, double*, const GaugeTransformPlan&,     \
                                                                 int) const;                                           \
  template typename GpuNodusFormer<T>::GaugeTransformPlan GpuNodusFormer<T>::recenter_det_gauge(CudaContext&, double,  \
                                                                                                bool, double);         \
  template void GpuNodusFormer<T>::apply_det_mitosis_to_buffer(CudaContext&, T*, const DetMitosisPlan&, int) const;    \
  template void GpuNodusFormer<T>::apply_det_mitosis_to_buffer_f64(CudaContext&, double*, const DetMitosisPlan&, int)  \
      const;                                                                                                           \
  template typename GpuNodusFormer<T>::DetMitosisPlan GpuNodusFormer<T>::mitosis_dead_dets(                            \
      CudaContext&, double, double, int, std::uint64_t);                                                               \
  template void detail_nf::launch_build_raw_ae_only<T>(CudaContext&, std::size_t, std::size_t, std::size_t, const T*,  \
                                                       const T*, T*, T*);                                              \
  template void detail_nf::launch_build_1e_feat_with_spin_primal<T>(                                                   \
      CudaContext&, std::size_t, detail::GpuFeatureParams, const T*, const T*, const T*, T*);                          \
  template void detail_nf::launch_build_1e_feat_with_spin_5p_jet<T>(                                                   \
      CudaContext&, bool, std::size_t, detail::GpuFeatureParams, const T*, const T*, const T*, const T*,               \
      DeviceJetView<T>, DeviceJetView<T>, DeviceJetView<T>, T*, T*, T*);                                               \
  template void detail_nf::launch_pack_qkv_weights<T>(CudaContext&, std::size_t, std::size_t, std::size_t,             \
                                                      std::size_t, std::size_t, const T*, T, const T*, const T*,       \
                                                      const T*, T*);                                                   \
  template void detail_nf::launch_tanh_bias_nf<T>(CudaContext&, const T*, const T*, T*, std::size_t, std::size_t);     \
  template void detail_nf::launch_fused_tanh_res_g0_rmsnorm_primal_warp<T>(CudaContext&, const T*, const T*, const T*, \
                                                                           const T*, const T*, const T*, T*, T*, T*,   \
                                                                           std::size_t, std::size_t, std::size_t);     \
  template void detail_nf::launch_rmsnorm_primal_warp<T>(CudaContext&, const T*, const T*, T*, std::size_t,            \
                                                         std::size_t);                                                 \
  template void detail_nf::launch_rmsnorm_vjp_tokens_warp<T>(CudaContext&, const T*, const T*, const T*, T*, T*,       \
                                                             std::size_t, std::size_t);                                \
  template void detail_nf::launch_biased_attention_primal_strided<T>(                                                  \
      CudaContext&, bool, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t, std::size_t, const T*,      \
      const T*, const T*, const T*, std::size_t, std::size_t, T*, bool, T*, std::size_t, std::size_t, std::size_t);    \
  template void detail_nf::launch_biased_attention_vjp<T>(CudaContext&, std::size_t, std::size_t, std::size_t,         \
                                                          std::size_t, std::size_t, const T*, const T*, const T*,      \
                                                          const T*, const T*, T, T*, T*, T*, T*);                      \
  template void detail_nf::launch_scatter_orb_env<T>(CudaContext&, std::size_t, std::size_t, std::size_t, std::size_t, \
                                                     std::size_t, std::size_t, const T*, const T*, const T*, T*, T*);  \
  template void detail_nf::launch_assemble_lowrank_A<T>(CudaContext&, std::size_t, std::size_t, std::size_t,           \
                                                        std::size_t, const T*, const T*, const T*, T*);                \
  template void detail_nf::launch_lowrank_dP<T>(CudaContext&, std::size_t, std::size_t, std::size_t, std::size_t,      \
                                                const T*, const T*, T*);                                               \
  template void detail_nf::launch_gather_dorb_channel<T>(CudaContext&, std::size_t, std::size_t, std::size_t,          \
                                                         std::size_t, std::size_t, std::size_t, const T*, T*);         \
  template void detail_nf::launch_scatter_add_spin_dx<T>(CudaContext&, std::size_t, std::size_t, std::size_t,          \
                                                         std::size_t, std::size_t, const T*, T*);                      \
  template void detail_nf::launch_gather_spin_rows<T>(CudaContext&, std::size_t, std::size_t, std::size_t,             \
                                                      std::size_t, std::size_t, const T*, T*);                         \
  template void detail_nf::preconfigure_eval_slater_kernels<T>(CudaContext&, std::size_t);                             \
  template void detail_nf::launch_nf_slogdet_and_inv<T>(CudaContext&, DeviceArena&, std::size_t, std::size_t, T*,      \
                                                        double*, double*, T*);                                         \
  template void detail_nf::launch_combine_logsumexp_primal_vjp_warp<T>(                                                \
      CudaContext&, bool, std::size_t, std::size_t, std::size_t, std::size_t, const double*, const double*, const T*,  \
      const T*, const T*, double, const T*, T*, T*, T*, std::size_t, const T*, T*);                                    \
  template void detail_nf::launch_eval_en_jastrow_primal_accum<T>(CudaContext&, std::size_t, std::size_t, std::size_t, \
                                                                  const T*, const T*, T*);                             \
  template void detail_nf::launch_eval_en_jastrow_jet_accum<T>(CudaContext&, std::size_t, std::size_t, std::size_t,    \
                                                               const T*, ConstDeviceJetView<T>, bool, T*, T*, T*);     \
  template void detail_nf::launch_mb_jastrow_sum_primal<T>(CudaContext&, bool, std::size_t, std::size_t, std::size_t,  \
                                                           const T*, const T*, const T*, T*);                          \
  template void detail_nf::launch_transform_olr_det_rms_norm<T>(CudaContext&, std::size_t, std::size_t, std::size_t,   \
                                                                const T*, T*, double*);                                \
  template void detail_nf::launch_transform_lv_det_rms_norm<T>(CudaContext&, std::size_t, std::size_t, std::size_t,    \
                                                               const T*, T*, double*);                                 \
  template void detail_nf::launch_apply_lv_det_rms_norm_vjp_per_walker<T>(                                             \
      CudaContext&, std::size_t, std::size_t, std::size_t, std::size_t, const T*, const double*, T*);                  \
  template void detail_nf::launch_apply_olr_det_rms_norm_vjp_accum<T>(                                                 \
      CudaContext&, std::size_t, std::size_t, std::size_t, const T*, const double*, const T*, T*);                     \
  template void detail_nf::eval_nf_envelope_channel_vjp<T>(                                                            \
      CudaContext&, std::size_t, std::size_t, std::size_t, std::size_t, const net::NodusFormerConfig&,                 \
      const net::EnvelopeSpec&, std::size_t, const T*, const T*, const T*, const T*, ConstDeviceMatrixView<T>,         \
      ConstDeviceMatrixView<T>, DeviceMatrixView<T>, T*, DeviceMatrixView<T>, DeviceKfacStats<T>*, const T*);          \
  template void detail_nf::launch_reduce_scale_per_walker<T>(CudaContext&, std::size_t, std::size_t, std::size_t,      \
                                                             const T*, T*);                                            \
  template void detail_nf::launch_g0_scale_vjp<T>(CudaContext&, std::size_t, std::size_t, std::size_t, const T*,       \
                                                  const T*, const T*, T*, T*);                                         \
  template void detail_nf::eval_rmsnorm_vjp_helper<T>(                                                                 \
      CudaContext&, std::size_t, std::size_t, std::size_t, std::size_t, const net::NodusFormerWavefunction::ScaleRef&, \
      const T*, ConstDeviceMatrixView<T>, ConstDeviceMatrixView<T>, DeviceMatrixView<T>, const T*, T*,                 \
      DeviceMatrixView<T>, DeviceKfacStats<T>*);                                                                       \
  template const T* detail_nf::get_eff_iso_sigma_ptr<T>(CudaContext&, DeviceArena&, const net::NodusFormerConfig&,     \
                                                        const net::EnvelopeSpec&, std::size_t, const T*);              \
  template const T* detail_nf::get_eff_iso_pi_ptr<T>(CudaContext&, DeviceArena&, const net::NodusFormerConfig&,        \
                                                     const net::EnvelopeSpec&, std::size_t, const T*);                 \
  template void detail_nf::get_eff_olr_ptrs<T>(CudaContext&, DeviceArena&, const net::NodusFormerConfig&,              \
                                               const net::NodusFormerWavefunction::Layout&, const T*, const T*&,       \
                                               const T*&, long long&);                                                 \
  template const T* detail_nf::get_eff_lv_ptr<T>(CudaContext&, DeviceArena&, const net::NodusFormerConfig&,            \
                                                 const net::NodusFormerWavefunction::Layout&, const T*, double**);     \
  template const T* detail_nf::build_eff_params_if_needed<T>(                                                          \
      CudaContext&, DeviceArena&, const net::NodusFormerConfig&, const net::NodusFormerWavefunction::Layout&,          \
      std::size_t, const T*);                                                                                          \
  template const T* detail_nf::build_packed_pair_weights<T>(                                                           \
      CudaContext&, DeviceArena&, const net::NodusFormerWavefunction::Layout&, std::size_t, const T*, std::size_t&);
NF_INSTANTIATE_BASE(float)
NF_INSTANTIATE_BASE(double)
#undef NF_INSTANTIATE_BASE

}  // namespace ferminet::cuda
